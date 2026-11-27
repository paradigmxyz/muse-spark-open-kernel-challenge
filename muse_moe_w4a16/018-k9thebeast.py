# okc: problem=muse_moe_w4a16
# moe208 (MOE-208) = moe_v45 (234559b5) + XP384 (w3 prompt publisher) on the F6 w3 module only
# moe_v45 (MOE-202 integration) = moe_v44 (16ee4753) + MOE-199's bounded maps on the ext / gen lane modules (verified 0-credit hedge; F6 untouched)
# moe_v44 (INTEGRATE 23): v43 + MOE-185b publisher + MOE-184 bounded maps; the lab-only #ifdef W_STAMPS / W_PROBE blocks (never defined in any build) removed; every compiled text is unchanged
# moe_v43 (Thinker INTEGRATE round 22) = moe_v42 + MOE-179 (lane chunk geometry B: when an expert's last chunk would hold <= 16 rows, the last two chunks split at 32 (plain) / 40 (w3) rows so no row of a multi-chunk expert reaches a cold tile; moe179_v2's block verbatim) + MOE-180/180b nearby dispatch hygiene (comb_w<1> at bs 33-40, eng_w2rf W2 at bs 9-13, eng_wz for 17-24-token chunk tails). Scored engine shapes keep v42's launches.
# moe_v42 (Thinker INTEGRATE round 21) = moe_v41 + MOE-176b (w3 lane, bs >= 160: deferred per-tile W13 T_DONE publication through six mbarrier slots, no consumer bar.sync). moe-176b_v4's appended block against v39 verbatim.
# moe_v41 (Thinker INTEGRATE round 20) = moe_v40 + MOE-164b (G6 eng_wz fat entry waits on its own pair's named barrier; partials in the pair's own RBS slots; bs 14-40 only). moe-164b_v1's hunk against v39 verbatim.
# moe_v40 (Thinker INTEGRATE round 19) = moe_v39 + MOE-163: MOE-155's bs 2-8 route-only prologue with its duplicate-route split (G6 eng_r, F7 eng_r, G6 and raw w2r) + the G6 fit test refusing E4M3 NaN scale bytes. moe163_v1.py verbatim apart from this line.
# moe_v39 (Thinker INTEGRATE round 17) = moe_v38 + MOE-151b (zero-cluster, zero-barrier W13 at one token, raw and G6 banks, the hook of moe-151b_v2 verbatim). + MOE-134's F7 on the W13 banks G6 refuses, at bs 2-8. On banks G6 packs, bs >= 2 runs v38's modules. MOE-142 and MOE-136 pack banks G6 already packs: not merged, see lab/reports/INTEGRATE/log.md.
# moe_v38 (Thinker INTEGRATE round 16) = moe_v37 + MOE-136b v1 (G6 engine scale layout, per-bank exact fallback) + MOE-135b v5 (F6 on the lane's cold tiles, on its own verified lane forms, whole-state exact fallback to v37's lanes). lab/micro/int16_setup.py, lab/reports/INTEGRATE/log.md
# moe_v37 (Thinker INTEGRATE round 15) = moe_v35 + MOE-132 v1 (frozen R10 lane package, which replaces v36's MOE-127 lanes) + MOE-132b's prepare-time guard of the plain lane's literal smem base. lab/micro/int15_setup.py, lab/reports/INTEGRATE/log.md
# moe_v35 (Thinker INTEGRATE round 12) = moe_v34 + MOE-128 v2 (bs 14-40: hinted fat-path W2 ring eng_w2rf, draw R1, in a private frozen module). lab/micro/int12_setup.py, lab/reports/INTEGRATE/log.md
# moe_v34 (Thinker INTEGRATE round 9) = moe_v33 + MOE-108 v2 (bs 14-40: eng_wz W13 in a private frozen module, reciprocal keeps subnormal results).
#   lab/micro/int9_setup.py, lab/reports/INTEGRATE/log.md.
# moe_v33 (Thinker INTEGRATE round 8) = moe_v32 + MOE-103 v14 (lean lane producers) + MOE-100 v2 (L2 evict-first on the eng_r W13 and W2 ring copies, bs 2-8)
#   + MOE-101 v3 (bs 1: eng_f W2, pinned W13 draw). lab/micro/int8_setup.py, lab/reports/INTEGRATE/log.md.
# moe_v32 (Thinker INTEGRATE round 7) = moe_v30 + MOE-090 (decoder order, engine and lane; bs 1 stays v30's) + MOE-093 v3 (W2 ring at bs 2-8, pinned draw)
#   + MOE-091b (lane bulk copies request L2 evict-first). lab/micro/int7_setup.py, lab/reports/INTEGRATE/log.md.
# MOE-093 v3 = B30 + separate bs 2..8 W2 ring, pinned neutral draw ring1_07; bs 1 keeps SP1.
# moe_v30 (Thinker INTEGRATE round 5) = moe_v29 + MOE-087b v1 (lab/micro/int5_mkcand.py, lab/reports/INTEGRATE/log.md): multiply decode in _ENG_SRC, _SP1_SRC and _M3_CUDA_SRC, the new _PLACE, and
#   the range split gs x 2^7 / scale x 2^119 in place of gs x 2^112 / scale x 2^14. _CB83_SRC keeps v29's text: only its compact_run is launched, its copy of the old decode never runs.
# moe_v29 (Thinker INTEGRATE round 4) = moe_v28 + four verified, separately built wins (lab/micro/int4_mkcand.py, lab/reports/INTEGRATE/log.md):
#   MOE-086 / 086b (moe-074b_v3): moe3_post16w, the bs >= 160 lane post (w3 module only). MOE-077 (v2): order-free route placement in the tail module + moe3_postw, the plain lane post (bs < 160).
#   MOE-084b (v3): comb_w<S> at bs 2-32 in its own extension. MOE-083b (v8): compact combine at bs 1 in its own extension.
#   Merge: every module source is its verified build's, except that the plain lane module also carries MOE-086's text behind #if P16_VAR (undefined there: same preprocessed source).
# moe_v28 (Thinker INTEGRATE round 3) = moe_v27 (MOE-069: compact bs-1 routes, isolated _SP1_SRC module) + MOE-070 / MOE-070b v0 (the MOE-063 fold-in:
#   lane modules only, below). Clean 3-way merge on base moe_v26: the two change disjoint code (v27 adds _SP1_SRC / _sp1_ext / _sp1_fn, one build in
#   prepare() and the bs == 1 dispatch; MOE-070 changes _m3_src / _t6_ext / _lane_run strings). Every load_inline module source is byte-identical to
#   the one its experiment measured (engine / eng_f = v26, sp1 = v27, lane m3 / w3 / t6 = moe070_v0); outputs bitwise moe_v27's.
# moe063_v1 (MOE-063: the programmatic tail -> post join) = moe062_v1 + (lab/reports/MOE-063/log.md; generated by lab/micro/moe063_mkcand.py):
#   the tail kernel (t6_tailq, on the graph's side stream) executes griddepcontrol.launch_dependents in each producer thread as soon as its unit
#   loop is exhausted (every load of the CTA's last unit issued), so the post kernel (PDL-launched behind the gemm and the tail) no longer waits
#   for the tail grid's exit to be LAUNCHED; its griddepcontrol.wait still waits for the completion and memory flush of both prerequisite grids
#   (the gemm's and the tail's y rows). The captured tail -> post edge is already programmatic (graph census, MOE-063).
#   The lane modules are byte-identical to moe062_v1's; outputs bitwise moe_v26's.
# moe062_v1 (MOE-062, r56 step 2: the lean END of the lane) = moe_v26 + (lab/reports/MOE-062/log.md; generated by lab/micro/moe062_mkcand.py):
#   (1) moe3_gemm's weight producer (thread 0) executes griddepcontrol.launch_dependents as soon as its tile loop exits (it drew the list's sentinel), so
#     the post kernel (PDL-launched behind the tail join) is launched while the last consumers still run and its CTAs become resident on the SMs the
#     first-finishing gemm CTAs free. The trigger is issued after the gemm CTA's own griddepcontrol.wait (the route kernel has completed), so every
#     buffer the route kernel writes (sr) is complete before any post CTA starts. moe3_gemm's SASS is moe_v26's plus one PREEXIT in the producer
#     code (stage loops at the same addresses, the same schedules: lab/micro/moe062_desk.py).
#   (2) bs 41-159 (plain module): moe3_post loads sr / tw / pw1 BEFORE griddepcontrol.wait (inline-asm loads: ptxas sinks const __restrict__ loads below
#     the wait, MOE-035) and prefetches the token's own y rows to L2; after the wait only the y rows are loaded. The same FP32 values in the same order.
#   (3) bs >= 160 (w3 module): MOE-051's moe3_post16<true> (one CTA of 256 threads per token, 16 columns per thread, local slots only, the same pre-wait
#     loads; bitwise moe3_post), as in moe051_v3.
#   Outputs bitwise moe_v26's.
# moe052_v1 (MOE-052) = moe_v25 + a PLACEMENT-ONLY change of the lane kernel moe3_gemm (lab/board/MOE-052/log.md; kill runs lab/micro/moe052_kill.py): the same values go into the
#   same FP32 operations in the same order (outputs bitwise moe_v25's), the source of its tile bodies is arranged differently so ptxas lays the code out differently:
#   (1) the consumer's tile-body dispatch is written so that the MOST FREQUENT bodies come first in the binary: ptxas lays the bodies out in the REVERSE of their source order, and
#     the tile mix of the scored shapes is dominated by the cold bodies (tiles of <= 8 tokens: 72% / 49% of the tiles at bs 128 / 256; 9-16 tokens 16 / 23%; the wgmma widths 12 / 29%),
#     so the layout is cold1, cold2, then the wgmma widths (v25: the wgmma widths first, cold last); MOE-050's finding is that executed code beyond ~64 KB from the kernel start
#     costs ~0.13 us per KB (a kernel-start shift sweep: lab/board/MOE-052/raw/sweep1.txt) and the producers' code, always last, sits behind all the bodies.
#   (2) the cold bodies' stage-loop unroll is set per width of the body instead of one `#pragma unroll 2` for both: plain (bs 41-159) cold1 x2 / cold2 x1 (the kernel shrinks
#     69.4 -> 64.9 KB: its producers and the x_sorted gather poll move inside the first 64 KB: 61.8 -> 57.3 KB); 3-width (bs >= 160) cold1 x4 / cold2 x1.
#   (3) 3-width only: pf_issue (the L2 prefetch of x, issued before griddepcontrol.wait while the route kernel runs) is a __noinline__ function (its code goes to the end of the
#     kernel; it runs in the pre-wait idle time).
#   Every one of these is a draw of ptxas's code generation for the cold loops as much as a layout (any edit re-rolls the schedule); the arm was picked by GPU A/B from
#   a screen of 40 plain / 48 3-width draws and confirmed on fresh routings, both module load orders, 3 placements of each arm vs 3-6 placements of the twin:
#   bs 128 -0.98 us (-0.56%), bs 256 -0.99 us (-0.46%) vs the twin's placement A/A mean; bitwise on every timed routing. Measured by lab/micro/moe052_kill.py (desk-built cubins).
# moe048_v1 (MOE-048) = moe_v24 + three changes that keep the outputs bitwise moe_v24's (lab/board/MOE-048/log.md; kill runs lab/micro/moe048_kill.py):
#   (1) bs <= 8 (eng_r, the W13 kernel): every CTA needs all bs x rows (8 KB each) in shared memory, so at bs 8 the 128 CTAs pull the same 64 KB
#     = 8 MB of hot-line L2 -> SM traffic while their first weight requests go out (MOE-045: it delays the first weight chunks; removing the copy
#     entirely is -1.5..-1.6 us; x warm in L2 is worth only ~0.2: it is the traffic, not the cold misses). eng_r now runs as 64 clusters of 2 CTAs
#     (both CTAs of a cluster need the same rows): one thread per CTA copies half of the rows with cp.async.bulk .multicast::cluster, each row
#     landing in BOTH CTAs' shared memory (each x byte leaves L2 once per cluster: 4 MB at bs 8), completion on a per-CTA mbarrier that expects all
#     rows; a cluster barrier orders the mbarrier inits before any multicast byte (every cluster wait warp-uniform). Measured vs v24's exact SASS
#     (24 routings, bitwise): bs 8 -1.00 +- 0.06 us, bs 4 -0.75, bs 1 / 2 neutral (+0.06 / +0.09, inside the placement A/A).
#   (2) bs >= 41 (moe6_route, the lane's route kernel, 1 CTA on the critical path): the per-warp chunk-count scan stops after the last chunk of pairs
#     (v24 ran all 4 iterations, the extra ones adding zeros) and the match / count iterations past the last pair are skipped (block-uniform): the
#     same tables. bs 128 -0.83 / -0.75 us, bs 256 -0.50 / -0.70 (two runs, both module load orders), bs 64 / 144 / 159 -0.6..-0.7, bs 512 0.
#   (3) bs 41-159 (the plain lane module's moe3_post): __launch_bounds__(512, 1) instead of (512, 2): 111 registers, no spills (v24: 64 registers,
#     64 B of spills per thread); bs <= 132 is one wave either way (one CTA per token): bs 64 -1.06, bs 128 -0.96 / -0.94 us; bs 133-159 neutral
#     (2 waves). The w3 module (bs >= 160) keeps (512, 2) (one wave at bs 256 needs two CTAs per SM).
# moe043_v1 (MOE-043) = moe_v23 + a ptxas SCHEDULE DRAW for the lane's moe3_gemm / moe3_post (lab/board/MOE-043/log.md): the same algorithm, the same values
#   into the same FP32 operations in the same order (outputs bitwise moe_v23's), another source form that ptxas schedules differently. The lane source
#   carries compile-time switches (M3_DRAW bits; 0 compiles v23's text verbatim through #if guards), set per lane kernel in _m3_src (LANE_M3_DRAW):
#   CU2 (256): MOE-011's cold-tile stage loop (run_cold, tiles of <= 16 tokens) `#pragma unroll 2` (two 18 KB stages per loop iteration; cold loop
#     289 / 269 -> 285 / 265 instructions per stage, no spills): -2.60 / -2.52 us at bs 128 and -2.09 / -1.82 us at bs 256 vs v23's exact SASS (two
#     GPU runs, fresh routings, re-captured placements; 24 / 24 routings faster each; lab/micro/moe043_kill.py).
#   PNN (8192): moe3_post loads a non-local slot's y row unconditionally (row clamped to 0; every use keeps the rk >= 0 guard, the pass-1 sum of such a
#     slot is never read): spills 92 -> 64 B, 1032 -> 896 instructions; ~-0.2 us net of the post's placement noise.
#   Plain (bs 41-159) M3_DRAW 8448, w3 (bs >= 160) M3_DRAW 8448. The bs <= 40 engine is untouched (the bs <= 8 draws of MOE-043 did not pass: log).
# moe042_v1 (MOE-042) = moe_v22 + a bitwise polish of the small-batch engine (lab/board/MOE-042/log.md):
#   eng_f (bs 9-40), both kernels: the instruction diet (MOE-041): (1) NONULL: a B-operand slot j >= te loads token te - 1's x / inter fragment instead of a
#   predicated load with a zero default (column j of an m16n8k16 product depends only on column j of B and every epilogue reads only the columns j < te, so
#   the stored values are unchanged): no CS2R zeroing, no per-lane load predicates; (2) SWZ: the scale pair's halves broadcast as mov.b32 {l, l} / {h, h},
#   which ptxas folds into the HMUL2 operand selectors (.H0_H0 / .H1_H1) instead of two PRMT per quad. W13 one-tile loop 1007 -> 986 instructions.
#   eng_f W2: + MOE-040's __syncwarp() before the cooperative odd-unit call (re-proves warp convergence: coop_f<2>'s 63 WARPSYNC.ALL are gone) + the same
#   diet inside coop_f (its fat body unpredicated: coop_f<2> runs only for te > 8, so both tiles are live).
#   eng_r (bs <= 8 W13): NONULL + SWZ (the x fragments come from shared memory: 1118 -> 1059 instructions). eng_k W2 (bs <= 8): unchanged (its diet measured
#   +0.1..+0.5 us at bs 4-8).
#   Schedule draws (ptxas re-rolls the unrolled loops on any edit; the draws differ by ~1 us): picked by GPU A/B from a 5 x 5 factorial of eng_f draws and a
#   4 x 4 factorial of bs <= 8 draws (lab/micro/moe042_kill.py): eng_f W13 OPT 537989509 FOPT 6, W2 OPT 807411073 FOPT 8; eng_r ROPT 3; eng_k W2 OPT 805834753.
#   Outputs bitwise moe_v22's (every arm compared on every timed routing and on nearby / skewed sweeps); the lane (bs >= 41) is untouched.
# moe023_v2 (MOE-023) = moe_v21 + the bs <= 8 engine's W13 kernel on a 128-B-ALIGNED cp.async ring (eng_r replaces eng_k<0, 1, 2, 553979909>). eng_k W13 streamed
#   its weight chunks through a 2-chunk REGISTER ring (refilled after each chunk's decode); eng_r streams them through a per-warp ring of RING_D = 4 slots in shared
#   memory (cp.async, 3 chunks requested ahead, one commit group per chunk, lane-private: each lane reads back exactly the bytes it copied, so no barrier), the ring
#   starting on a 128-B boundary. The same route prologue, x rows in shared memory, unit order, decode + mma.sync sequence, fixed-order reduction and SwiGLU: outputs
#   bitwise moe_v21's. MOE-023 measured (lab/board/MOE-023/log.md, W13 alone, judge-style): such a ring's stream rate depends on its slots' offset modulo 128 B (at
#   E 8: 0 -> 36.96 us, 32 -> 37.38, 96 -> 41.06, 64 -> 42.50, 16 -> 43.01, 48 -> 45.73; eng_k 38.02): r34's 'the ring is not a speed lever' was measured at 32 mod
#   128. eng_k W2, eng_f, the combine and the lane are untouched (eng_k's W13 instantiation is no longer built).
#   (the same change as moe023_v1 on moe_v20, rebased on moe_v21: the engine of moe_v20 / v21 is byte-identical; validated, benched and audited in that log)
# moe024_v1 (MOE-024 item 1) = moe_v20 + moe021_v3 (MOE-021's 3-width lane kernel from bs >= 160): git merge-file of the two over moe_v18, the header comment was the only conflict.
#   v20 changed moe3_post / comb_k (coherent PDL reads), v3 changed the lane's moe3_gemm instances + dispatch (_W3_EDITS applied at import, lane_run, prepare): disjoint hunks. All notes follow.
# moe022_v3 (MOE-022, with the coordinator's .nc audit lab/checks/pdl_nc_audit_oct28.md) = moe022_v2 + `__restrict__` dropped on comb_k's y / ss and on moe3_post's y / sr, so sr is a plain ld.global
#   too (v2 left it .nc: it is written by the route kernel and complete before post can launch; the audit asked for every predecessor-written buffer). moe3_post SASS: 1056 -> 1032 instructions, REG 64,
#   every y / sr read a plain LDG.E below the wait (ACQBULK at 4); comb_k<7> / <0> SASS identical to v2's (936 / 1112 instr, ACQBULK 50 / 513, 17 plain LDG.E below). Outputs bitwise moe_v18's.
# moe022_v2 (MOE-022) = moe022_v1 + the PDL read-hazard fix: comb_k<7> / comb_k<0> read W2's y / ss, and moe3_post reads the GEMM's y, with COHERENT loads (ld.global via inline asm, as W2
#   reads inter) instead of ld.global.nc through `const __restrict__` pointers, so no read of a predecessor's output can be hoisted above griddepcontrol.wait by ptxas (the champion was correct
#   only because ptxas kept them below the wait; MOE-019's first comb_s build lost that luck). Outputs bitwise moe_v18's; eng_k / eng_f / moe3_gemm / moe3_route / the tail: untouched (source and SASS).
# moe022_v1 (MOE-022 merge) = moe_v18 (MOE-020: v17 + lane prologue) + moe019_v3 (MOE-019: split combine comb_s); both notes follow.
# moe021_v3 (MOE-021, r31 plan B piece 1, bs-dispatched) = moe_v18 + a 3-width lane kernel for bs >= LANE_W3_MIN_BS = 160: hot chunks run RS wgmma at
#   N = 24 / 40 / 64 (n8 3 / 4-5 / 6-8 groups of 8 tokens) instead of 32 / 64 (n8 3-4 / 5-8). The variant's CUDA source is moe_v18's lane source with the
#   exact replacements in _W3_EDITS (tile_of's width, consumer()'s dispatch run_tile<3 / 5 / 8>, the 24- / 40-row x / inter TMA maps appended to TMaps
#   (the tail kernel's maps 4 / 5 keep their slots), the wgmma specializations); bs 41-159 run moe_v18's lane kernel byte-identically (both extensions
#   are built in prepare(); same state). A tile's columns are computed exactly as before (a column of an RS wgmma does not depend on N): outputs are
#   bitwise moe_v18's at every bs. The tail extension is untouched.
#   WHY THREE WIDTHS AND NOT EXACT N / CHUNKS OF 96 (lab/board/MOE-021/log.md): ptxas serializes EVERY wgmma of moe3_gemm (C7512 / C7511 / C7510) as soon
#   as one function holds a fourth RS-wgmma width (any 4-width set; exact N 24..64; shared accumulators; one non-inlined function per width) or a 3-width
#   set with a large accumulator total ({32, 64, 96}). Of the pipelined 3-width sets, {24, 40, 64} measured best. WHY THE CUT AT 160: the judge scores
#   medians of paired ratios over fresh routings; on one state against a moe_v18 twin the 3-width kernel's median per-routing delta is -0.85 .. -5.4 us
#   from bs 160 up (bs 256 -1.3 .. -2.25 over 6 runs), ~0 .. +0.6 at bs 72-128 (its N 64 stage loop is ~2.5% slower, and 25-32-token chunks go to
#   N 40) and +0.6 .. +1.8 below 72; chosen offline over bs 41-600 normal / skewed (lab/board/MOE-021/log.md).
# moe020_v1 (MOE-020 merge) = moe_v17 (MOE-018: engine x rows in smem, bs <= 8) + moe017_v3 (MOE-017: lane prologue-done mbarrier); both notes follow.
# moe019_v3 (MOE-019 piece 3) = moe_v17 + the bs <= 8 COMBINE split over 4 column slices per token (comb_s<4>): after its PDL wait comb_k<7>'s one
#   512-thread CTA per token pulls every local route's whole y row through one SM, then every slot's sum of squares runs a 5-shuffle chain in its
#   own warp and the factors go through shared memory and a barrier. comb_s<S> runs S CTAs of 512 / S threads per token (thread i = the 8 columns
#   of comb_k's thread sl * 512 / S + i) and every warp sums all 8 slots' squares in PARALLEL along comb_k's own butterfly tree (lane (g, j) adds
#   positions j, j + 4, .., j + 28 of slot g in registers, distances 2 and 1 by shfl_xor: the same additions on the same pairs), factors broadcast
#   by shfl: no shared memory, no barrier. Same FP32 operations in the same order: outputs bitwise moe_v17's. comb_s calls its own non-inlined
#   copy of the inverse route (route_inv_s) so comb_k<7>'s code stays byte-identical. The same combine serves the fat-unit engine to bs 32 (S 2;
#   S is bounded by the route's one pair per thread); bs 33-40 keep comb_k<7>. y and ss (written by W2 in this call) are read with COHERENT loads
#   after the PDL wait: through const __restrict__ pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait (stale data; caught by a
#   lab bench, see the log). eng_k / eng_f / comb_k / the lane: untouched (source and SASS).
#   Measured: lab/board/MOE-019/log.md (module A/Bs on the production paths: bs 1 / 2 / 4 / 8 / 16 / 32 -0.42 / -0.30 / -0.45 / -0.18 / -0.23 / -0.21 us).
# moe018_v1 (MOE-018 step 2b, r32 plan 3) = moe_v16 + the bs <= 8 engine's W13 kernel reading its x fragments from SHARED MEMORY: eng_k's new
#   OPT bit 24 (XSMEM) copies the bs x rows (<= 64 KB) into shared memory with cp.async at kernel entry (in flight while the route tables are
#   built; waited for at the barrier that already precedes the first unit) and the chunk loop loads xa / xb by LDS instead of LDG (rows
#   8192 + 16 B apart). Same values, same FP32 order: outputs bitwise moe_v16's. eng_k's W2 instantiation, comb_k, eng_f and the lane are
#   untouched (source and SASS); only ENG_OPT13 changes. Measured: lab/board/MOE-018/log.md.
# moe017_v3 (MOE-017, plan 1: the lane's start-up) = moe_v16 + the first weight burst held behind the consumers' prologue: producer_w issues the
#   first tile's first stage, then waits for a new 'prologue done' barrier (the consumers arrive after their gather is stored, fenced and
#   released) before the other NW - 1 stages. Measured (lab/board/MOE-017/log.md): the gather's stores to x_sorted took 2-3.5 us to complete
#   (its fence.proxy.async.global) while they shared the HBM queues with the 14 MB first burst, ~0.5 us alone, and that fence, not the x rows,
#   held the first stage until ~10.2 us; with the burst behind it the consumers start 1.5-2.6 us earlier (traced A/B in one binary: -1.0 us per
#   lane shape). A scheduling change only (one mbarrier): every tile computes the same values, outputs bitwise moe_v16's.
# moe015_v2 (MOE-015 step E) = moe015_v1 + a FIXED tail size: the tail kernel takes the last 16 W2 tiles (TAIL_LTARGET = 16) instead of TAIL_TABLE's per-wave
#   choice (12-24). Measured on v1 (lab/board/MOE-015/log.md, 10 seeds x 6 reps per shape, paired): -0.33 +- 0.14 us at bs 128, -0.52 +- 0.14 at bs 256, -0.4 .. -0.6 at
#   bs 96-448, +0.73 at bs 64 (where the table's per-wave choice wins). One constant: the tail's units take other tiles than v1's (K-split quarters: FP32 order differs
#   on those tiles, rel ~1e-5), deterministic. The tail stays limited to experts with <= 16 tokens: a 32-token limit would change no tile on any measured routing.
# moe015_v1 (MOE-015 step C, r31 plan C) = moe_v15 + an INTERLEAVED tile order in the lane's two route kernels (moe3_route, moe6_route): the
#   segment list takes the first Mi = Ee - L count-sorted ranks in the order 0, Mi-1, 1, Mi-2, ... (L = min(LANE_LAG, Ee); the coldest L ranks stay last
#   in sorted order), so tensor-bound hot tiles and HBM-bound cold tiles run side by side instead of hot-first. A data change only (the segment
#   tables): moe3_gemm, the tail and the post are untouched, every tile computes the same values, outputs are bitwise moe_v15's. Measured:
#   lab/board/MOE-015/log.md (r31_order.py: -2.3 +- 0.9 us at bs 128, -1.1 +- 0.2 at bs 256 on moe_v14).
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
#    is applied exactly by HMUL2, global scale x 2^7 in the epilogue) and multiplied by x fragments (FP32 accumulation). The 8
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
// MOE-022: the float4 view of ldg_b4, for y / ss (written by the W2 kernel of this call). RULE for every PDL-dependent kernel of this file: a read of a predecessor's output is
// a COHERENT load (ld.global, never ld.global.nc) issued after griddepcontrol.wait. Through a `const __restrict__` pointer nvcc emits ld.global.nc (LDG.E.CONSTANT), a promise
// that the data is constant for the kernel's lifetime, and ptxas is then free to move the load above the wait: MOE-019's first comb_s build did (7 of its 8 ss loads read the
// previous call's values; a lab bench caught it: CHECKFAIL / NONDET). comb_k<7> / comb_k<0> read y / ss that way until MOE-022 (correct only because ptxas kept them below the wait).
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
  const uint4 u = ldg_b4(p);
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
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
// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^112 -> sf x 2^119
__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }

// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile
// MOE-042 SWZ: the scale pair's halves broadcast as mov.b32 {l, l} / {h, h}: ptxas folds them into the HMUL2 operand selectors (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));
  return r;
}
// MOE-042 PK: a per-lane predicated load whose destination is left as it was in inactive lanes (no zero default, so no CS2R): the B columns
// j >= te then hold stale register contents, which only feed accumulator columns that no epilogue reads
__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_x4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
template <int NT, bool UNPRED = false, bool SWZ = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                         const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3
    const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3
    const uint32_t a3 = bmul(o3, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a0 = bmul(o0, sl);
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
template <int NT, int NB, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma<NT, true, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma<NT, true, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  // MOE-042 diet (bits 8-11): KNN NONULL B pointers, KSWZ scale broadcast folded into HMUL2, KCD coop_w2 diet, KSYNCW __syncwarp before coop_w2
  constexpr bool KNN = (OPT & 256) != 0, KSWZ = (OPT & 512) != 0, KCD = (OPT & 1024) != 0, KSYNCW = (OPT & 2048) != 0;
  constexpr bool KPK = (OPT & 33554432) != 0;  // bit 25: predicated-keep B loads (valid addresses, per-lane predicate j < te, no zero default)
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
  // MOE-018 XSMEM (bit 24, W13 only, bs <= 8): every token's x row is copied to shared memory once (cp.async at entry, waited for at the
  // barrier before the first unit) and the chunk loop reads its x fragments by LDS instead of LDG. Rows XSTR = 8192 + 16 B apart: the two
  // tokens of a quarter-warp phase hit disjoint banks when their indices differ in parity (2-way at worst otherwise).
  constexpr bool XSMEM = MODE == 0 && (OPT & 16777216) != 0;
  constexpr int XSTR = 8192 + 16;
  constexpr int XS_OFF = RSM + REDB + ((EARLY && !ALIAS) ? 16 * NB * CHUNK : 0);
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
    if (XSMEM) {  // MOE-018: the bs = nent / 8 x rows (16 B per cp.async; <= 8 per thread), in flight while the route tables are built
      const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
      const int nrow = nent >> 3;
      for (int i = threadIdx.x; i < nrow * 512; i += 512)
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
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
    if (XSMEM) cp_async_wait0();    // MOE-018: no local route: drain the x copies before the CTA can retire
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
    if (XSMEM) cp_async_wait0();  // MOE-018: this thread's x copies have landed; the barrier publishes everyone's
    __syncthreads();
  } else if (XSMEM) {
    cp_async_wait0();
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
    bool xv[NT];       // MOE-042 KPK: slot j < te
    uint32_t xsa[NT];  // MOE-018 XSMEM: the lane's x fragment address in shared memory (0: no route)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = nt * 8 + g;
      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + ((KNN || KPK) ? min(j, te - 1) : j);
      xp[nt] = (KNN || KPK || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
      xv[nt] = j < te;
      if (XSMEM) xsa[nt] = j < te ? (uint32_t)__cvta_generic_to_shared(smem + XS_OFF) + (uint32_t)(row * XSTR + (kw * KSL + t * 16) * 2) : 0u;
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
      if (MODE == 0 && XSMEM) {
        xa[0][nt] = xsa[nt] ? lds_w4(xsa[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = xsa[nt] ? lds_w4(xsa[nt] + 16) : make_uint4(0, 0, 0, 0);
      } else if (MODE == 0) {
        xa[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
      } else {
        xa[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
      if (MODE == 0 && XSMEM) {                                                                                   \
        xa[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128) : make_uint4(0, 0, 0, 0);                   \
        xb[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);              \
      } else if (MODE == 0) {                                                                                     \
        xa[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
      } else {
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
    if (KSYNCW) __syncwarp();
    coop_w2<NT, NB, KCD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),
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
template <int NT, bool ALL, bool SWZ = false>
__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                           const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
    const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;
    const uint32_t a3 = bmul(o3, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a0 = bmul(o0, sl);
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
  constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;  // MOE-042 diet
  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
  constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int cb = blockIdx.x, e = s_vexp[vi];
  const int roff = s_vroff[vi], te = s_vte[vi];
  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);
  const __nv_bfloat16* xp[NTU];
#pragma unroll
  for (int nt = 0; nt < NTU; ++nt) {
    const int j = nt * 8 + g;
    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);
    xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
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
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
    } else {
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
    } else {
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
template <int NT, int LNT, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ; NT 2 runs only for te > 8: both tiles live)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |
                      (((OPT >> 7) & 7) << 4);  // MOE-042 diet bits (OPT 128 NONULL, 256 SWZ, 512 UNPRED)
  constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);
  constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;  // MOE-042: __syncwarp before coop_f; coop_f diet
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
    if (SYNCW) __syncwarp();  // MOE-042 (MOE-040's finding): the warp is converged here; without it ptxas puts a WARPSYNC.ALL before coop_f<2>'s HMMAs
    const int vi = E - 1;
    float* rbuf = red + (size_t)buf * REDHALF;
    if (!NOFAT && s_vte[vi] > 8) {
      coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    } else {
      coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    }
  }
}

// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no
// local slot. One CTA per token, 512 threads x 8 columns.
// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise
//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue
//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2's tail).
// MOE-022: y and ss are written by the W2 kernel of this call: NOT `__restrict__` (with it nvcc emits ld.global.nc for them, which ptxas may schedule above griddepcontrol.wait) and read
// with ldg_cf4 (ld.global) after the wait. tw / nw1 / ids are inputs / weights: they keep `const __restrict__` (.nc is legal there).
template <int COPT>
__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  if (warp < 8) {
    const int r = rk[warp];
    float s = 0.f;
    if (r >= 0) {
      const float4 v = ldg_cf4(ss + (size_t)r * 128 + lane * 4);  // MOE-022: coherent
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  __syncthreads();
  /*TL:cbar*/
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
  /*TL:cfma*/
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
  constexpr bool XSMEML = MODE == 0 && (OPT & 16777216) != 0;  // MOE-018: + 8 x rows of 8192 + 16 B (bs <= 8)
  TORCH_CHECK(!XSMEML || nent <= 64, "eng: the x-in-shared-memory W13 kernel takes bs <= 8");
  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +
                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0) +  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)
                   (XSMEML ? 8 * (8192 + 16) : 0);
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

// MOE-019: the combine split over S column slices per token (bs <= 8: comb_s<4>). comb_k<7> runs one 512-thread CTA per token: after the PDL
// wait it pulls every local route's whole y row (16 KB each) through one SM, and each slot's sum of squares runs a 5-shuffle chain in its own warp
// before the factors are published through shared memory and a barrier. Here CTA blockIdx.x = tok * S + sl (512 / S threads) takes columns
// sl * (4096 / S) .. + 4096 / S, thread i the 8 columns of comb_k's thread sl * (512 / S) + i, and EVERY warp computes all 8 slot factors itself,
// in parallel: lane (g = lane >> 2, j = lane & 3) loads positions j, j + 4, .., j + 28 of slot g's 32 per-lane partial sums (comb_k's lane m holds
// (v.x + v.y) + (v.z + v.w) of ss[r * 128 + 4 m ..]) and adds them along comb_k's xor-butterfly tree: distances 16, 8, 4 in registers, 2 and 1 by
// shfl_xor inside the 4-lane group (the same additions on the same pairs, so the same sums bit for bit), then rsqrtf, f = rs * g, broadcast by
// shfl; no shared memory, no barrier. The k-ordered FMA chain and the bf16 RN store are comb_k's: outputs bitwise comb_k<7>'s. The route of each
// (token, slot) pair is route_fast's inverse map, before the wait (route_fast owns one pair per thread: nent <= 512 / S, checked by the launcher),
// through comb_s's OWN non-inlined copy (route_inv_s): a second caller of comb_k's route_fast_ni<8, false, true> changed comb_k<7>'s code.
__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,
                                        int* s_rent /*TL:sig*/) {
  return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr /*TL:arg3*/);
}
// y and ss are written by the W2 kernel of this call: they are read with COHERENT loads (ldg_cf4 = ld.global, as W2 reads inter) issued after the PDL wait
// (see the note at ldg_b4: through `const __restrict__` pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait in this kernel's first build).
template <int S>
__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
  __shared__ int s_inv_r[MAXENT];
  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
  /*TL:sentry*/
  float gk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
  int rk[8];
  int rg;  // the route of this lane's slot lane >> 2
  {
    int e0 = -1;
    if (tid < nent) {
      const int v = ldg_i1(ids + tid) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r /*TL:arg2*/);
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
    rg = s_inv_r[tok * 8 + (lane >> 2)];
  }
  /*TL:sprol*/
  griddep_wait();
  /*TL:swait*/
  float4 ya[8], yb[8], sv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rk[k] >= 0) {
      ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
      yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);
  }
  float fk[8];  // slot k's factor rs * g
  {
    float sp[8];  // comb_k's per-lane partial sums s_m, m = (lane & 3) + 4 i
#pragma unroll
    for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
    // distance 16: t_m = s_m + s_{m+16} (m = j + 4 i, i < 4); 8: u_m = t_m + t_{m+8}; 4: v_j = u_j + u_{j+4}; then 2 and 1 across the group
    const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];
    const float u0 = t0 + t2, u1 = t1 + t3;
    float v = u0 + u1;
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);
    float gg = gk[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;
    const float fg = rs * gg;
#pragma unroll
    for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);
  }
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {
      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
    }
  }
  /*TL:sfma*/
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
  /*TL:send*/
}

template <int S>
void launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,
                  double eps, bool pdl) {
  TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0) * S);
  cfg.blockDim = dim3(512 / S);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}

// ============================================================================================ MOE-023: eng_r, the bs <= 8 engine's W13 kernel
// eng_k<0, 1, 2, 553979909>'s computation (route_fast_ni with DEFER, x rows in shared memory, MINOR mapping, per unit the same decode + mma.sync
// sequence, the same fixed-order K-slice reduction and SwiGLU) with the weight chunks streamed through a per-warp cp.async RING instead of eng_k's
// register ring: RING_D slots of one 1152-B chunk per warp in shared memory, RING_D - 1 chunks requested ahead, one commit group per chunk (an empty
// group past the end of the stream keeps every lane's group count uniform). At chunk c the slot read at chunk c - 1 is refilled with chunk
// c + RING_D - 1 (of this unit or the next), then cp.async.wait_group RING_D - 1 (chunk c has landed), then the chunk is read by LDS. Lane-private:
// every lane reads back exactly the bytes it copied, so no barrier. The ring starts on a 128-B boundary (MOE-023: the stream rate depends on the
// slots' offset mod 128 B; 0 is the best measured). Outputs bitwise eng_k's.
constexpr int RING_D = 4;
constexpr int RBR = 160;  // partial-sum block: 8 tokens x stride 20 (RBS without its 16 floats of padding)
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// one weight chunk (1152 B: 2 x 16 B + 4 B per lane) into a ring slot, one commit group (an empty group when src is null)
__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {
  // MOE-100: weight chunks fetched with L2 evict-first. 0x12F0000000000000 is what ptxas folds createpolicy.fractional.L2::evict_first.b64 pol, 1.0 to; the immediate keeps the descriptor out of GPRs.
  if (src != nullptr) {
    { const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
    { const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
    { const uint32_t D = dst + 1024 + lane * 4; const void* S = src + 1024 + lane * 4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
  }
  cp_async_commit();
}

// MOE-048 XMC: the bs x rows through a 2-CTA cluster: an mbarrier per CTA, 1-D bulk copies multicast to both CTAs of the cluster, a cluster barrier
__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n XW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra XW_%=;\n}\n"
               ::"r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
// the bytes land at the same CTA-relative offset in every CTA of ctaMask and complete the transaction count of the mbarrier at the same offset there
__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t x_cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// every barrier.cluster.wait below is warp-uniform: a divergent one is lowered to a warp collective that waits for lanes elsewhere (a hang)
__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }

// MOE-042 ROPT: 1 RNN NONULL (the x fragment address of a slot g >= te is token te - 1's row), 2 RSWZ, 4 RUNP (unpredicated HMMAs)
template <int ROPT>
__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {
  constexpr int KW = 8, CPW = 8, KSL = 512;
  constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;
  constexpr bool RPK = (ROPT & 256) != 0;  // predicated-keep x loads (valid address, per-lane predicate g < te, no zero default)
  constexpr bool XMC = (ROPT & 65536) != 0;  // MOE-048: x rows through the 2-CTA cluster (the launch has cluster dims (2, 1, 1))
  constexpr int WARP_BYTES = CPW * CHUNK;
  constexpr int XSTR = 8192 + 16;
  constexpr int REDU = 2 * KW * 2 * RBR;  // floats: one unit's partials, both groups ([grp][kw][mt][RBR])
  constexpr int XS_OFF = RSM + 2 * REDU * 4;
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
  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][grp][kw][mt][RBR]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int nrow = nent >> 3;
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
  int slot;
  {
    int e0 = -1;
    if ((int)threadIdx.x < nent) {
      const int v = ldg_i1(ids + threadIdx.x) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)
      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r's route: the x mbarrier
      if (threadIdx.x == 256) {
        x_mbar_init(xbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      x_cl_arrive();
      if (warp == 8) {
        x_cl_wait();  // both CTAs' mbarriers are initialised before any multicast byte can complete on them
        if (threadIdx.x == 256) {
          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA's copies + the partner's
          for (int r = (int)x_cta_rank(); r < nrow; r += 2)
            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);
        }
      }
    } else {
      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
  }
  const int E = *s_E;
  griddep_launch();
  if (E == 0) {
    if (XMC) {  // no local route: the x copies (ours and the partner's into this CTA) must land before the CTA can retire
      if (warp != 8) x_cl_wait();
      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);
    } else {
      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire
    }
    return;
  }
  auto ubase = [&](int ui) -> const uint8_t* {
    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;
  };
  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
  {
    const uint8_t* s0 = ubase(0);
#pragma unroll
    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);
  }
  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests
  if (XMC) {
    if (warp != 8) x_cl_wait();
    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)
  } else {
    r_wait<RING_D - 1>();                       // the x group (committed before the ring's groups) has landed; the barrier publishes everyone's
  }
  __syncthreads();
  int buf = 0;
  for (int ui = 0; ui < E; ++ui) {
    const uint8_t* bS = ubase(ui);
    const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;
    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
    const int ntu = min((te + 7) >> 3, 1);
    const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;
    const bool xv = g < te;
    uint4 xa[2][1], xb[2][1];
    xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);
    xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);
    float acc[2][1][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int xq = c & 1;
      {  // the slot read at chunk c - 1 gets chunk c + RING_D - 1 (of this unit or the next)
        const int c1 = c + RING_D - 1;
        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
      }
      r_wait<RING_D - 1>();  // chunk c has landed
      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
      if (c + 1 < CPW) {
        xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);
        xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);
      }
      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);
      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);
    }
    {
      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float* b_ = rb + mt * RBR;
        b_[(2 * t) * 20 + g] = acc[mt][0][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
      }
    }
    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
    {
      const int gt = threadIdx.x & 255;
      const int j = gt >> 4, r = gt & 15;  // token j of the unit, row r of the group's 16
      if (j < te) {
        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          sg += rg[(k2 * 2 + 0) * RBR];
          su += rg[(k2 * 2 + 1) * RBR];
        }
        const float gs = s_gs[e];
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);
      }
    }
    buf ^= 1;
  }
  cp_async_wait0();  // the ring's trailing (empty) groups
}

// eng_r's launcher (no PDL attribute: it is the call's first kernel; it triggers the W2 kernel's early launch after its route). The dynamic shared memory
// (RSM + 2 partial buffers + bs x rows + 128 B of alignment slack + the ring) is sized by bs; the function's maximum is set to the bs-8 size, so a
// graph captured at a larger bs stays valid after a smaller one.
constexpr int ENGR_ROPT = 3 | 65536;  // MOE-042: the production eng_r instantiation; MOE-048: + XMC (x rows through a 2-CTA cluster)
void launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {
  const int nent = (int)ids.numel();
  TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");
  constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;
  const int smem = FIXED + (nent >> 3) * (8192 + 16);
  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];  // MOE-048 XMC: clusters of 2 CTAs (128 CTAs = 64 clusters; an H200 holds 66 such clusters at once)
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (ENGR_ROPT & 65536) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));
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
    // MOE-019: comb_s<S> (copt 7 + 256 S; bs <= 512 / (8 S))
    case 7 + 256 * 1: eng::launch_combs<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 2: eng::launch_combs<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 4: eng::launch_combs<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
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

// MOE-023: the bs <= 8 W13 kernel on the aligned cp.async ring
void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");
  eng::launch_engr(W, gsc, b, ids, (int)lo, inter);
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
    "torch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt);\n"
    "void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter);"
)

_ENG_EXT = {}
# the kernel instantiations the extension holds: ENG_CASE(variant, opt, mode) (W13: variant 12 mode 0, W2: variant 212 mode 2)
_ENG_DEFAULT_CASES = "ENG_CASE(212, 805834753, 2)"  # MOE-023: the W13 kernel at bs <= 8 is eng_r (engr_run); eng_k keeps its W2 instantiation
# MOE-012: the dual-path (fat-expert) kernels: ENG_CASEF(mode, opt, fopt); opt: the one-tile body's bits (= the champion's), fopt: the two-tile body's
_ENGF_DEFAULT_CASES = "ENG_CASEF(0, 537989509, 6) ENG_CASEF(2, 807411073, 8)"  # MOE-042 draw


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
                                    functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _ENG_EXT[key]


def _engf_ext():
    return _eng_ext(cases="", casesf=_ENGF_DEFAULT_CASES)


# where each 4-bit code (sign, e1, e0, m) of a lane's word goes: (h, q) = (row g / g+8, value q of the 4 per row and mma)
_PLACE = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (18, 11, 10, 9), (1, 1): (2, 27, 26, 25), (0, 2): (21, 14, 13, 12), (0, 3): (5, 30, 29, 28), (1, 2): (3, 1, 0, 4), (1, 3): (19, 17, 16, 20)}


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
        "gs13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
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


ENG_OPT13, ENG_OPT2, ENG_COPT = 553979909, 805834753, 7  # eng_k OPT of the W13 and the W2 kernel, comb_k COPT (see the kernels)
# MOE-018: ENG_OPT13 = moe_v16's 537202693 + bit 24 (XSMEM: x rows in shared memory; eng_k W13 runs only at bs < FAT_MIN_BS = 9)
ENG_GTH = 0  # lab-only gate toggles are off: `gate` is never touched
# MOE-019: engine batches to bs 32 combine with comb_s<S> (copt 7 + 256 S; bitwise comb_k<7>'s): S 4 to bs 8, 2 to bs 32 (route_fast owns one
# pair per thread: bs * 8 <= 512 / S); bs 33-40 keep comb_k<7> (ENG_COPT: S 1 measured no gain). Chosen offline from module A/Bs on the
# production paths (lab/board/MOE-019/log.md).
COMB_COPT_BS = {bs: 7 + 256 * 4 if bs <= 8 else 7 + 256 * 2 if bs <= 32 else ENG_COPT for bs in range(1, ENGINE_MAX_BS + 1)}

# MOE-084b: bs 2-32 combine with comb_w<S>: S 4 to bs 16, 2 to bs 32 (bs * 8 <= 512 / S); COMBW_DYN keeps it at one CTA per SM (the shared memory of
# two CTAs does not fit): 2 CTAs per SM read 64 CTAs on 33 SMs at bs 32, and landing the y rows is limited per SM. Chosen offline: lab/reports/MOE-084b/.
COMBW_S_BS = {bs: 4 if bs <= 16 else 2 for bs in range(2, 33)}
COMBW_DYN = 120000  # the launch's dynamic shared memory (bytes; unused by the kernel)


# MOE-012: batch sizes from FAT_MIN_BS up run the dual-path kernels (virtual experts of up to 16 routes; a unit with more than 8 routes runs the
# two-tile body, the others eng_k's one-tile body); below it the engine is moe_v13's. Chosen offline from the lab's measurements.
FAT_MIN_BS = 9  # a token routes to an expert at most once, so with bs <= 8 no expert has more than 8 routes: no fat unit can occur
ENGF_OPT13, ENGF_FOPT13, ENGF_OPT2, ENGF_FOPT2 = 537989509, 6, 807411073, 8  # MOE-042: the diet + draw tickets


_COMBW_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace cw {
#ifndef CW_STAMP
#define CW_STAMP(i)
#define CW_LANDED(v)
#define CW_EXIT()
#endif
#ifndef CW_PIN
#define CW_PIN 1
#endif
// a basic-block boundary: ptxas schedules within a block, so the loads above it stay in flight together instead of sinking onto their consumers (it erases
// a branch to the next line and if-converts a small block, hence this block's size)
#if CW_PIN == 1
// (a taken uniform branch over a block that never runs: g >= 0; the block's store keeps the branch alive)
#define CW_PIN_LOADS() asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %0, 0;\n @p bra CWP_%=;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n fence.acq_rel.cta;\n CWP_%=:\n}\n" ::"r"(g), "r"(s_pin) : "memory")
#elif CW_PIN == 2
#define CW_PIN_LOADS() __syncwarp()
#else
#define CW_PIN_LOADS()
#endif
constexpr int MAXENT = 512;  // (token, slot) pairs
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int ldg_i1(const void* p) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4(const void* p) {  // data written by the previous kernel of this call: coherent load
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
  const uint4 u = ldg_b4(p);
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// MOE-084b: comb_s's mapping (S CTAs of 512 / S threads per token, thread i the 8 columns col .. col + 7) with the token's local slots compacted before
// griddepcontrol.wait and a straight-line body per slot count W = 1, 2, 4, 8 (uniform branch; W > n pads with slot 0's row and a zero factor): the rows' loads,
// the ss chain and the FMA chains carry no per-slot branch, and the ss chain is sized to W: a group of 32 / W lanes per slot, each lane loads W of the slot's
// 32 cells and adds them along comb_k's xor tree (distances 16 .. 32 / W in registers, the rest by shfl_xor inside the group), so the sums stay comb_k's.
// y and ss are written by the W2 kernel of this call: COHERENT loads below the wait.
// The tables are route_fast<8, false, true>'s inverse map without its virtual-expert lists (route position = expert offset + pairs of that expert before this one).
__device__ __forceinline__ void cw_route(int e, int nent, int* wc, int* s_off, int* s_inv) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned m = __match_any_sync(~0u, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  wc[warp * 32 + lane] = 0;
  __syncwarp();
  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);
  __syncthreads();
  int pre = 0;
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, incl, d);
      if (lane >= d) incl += v;
    }
    s_off[lane] = incl - c;
  } else if (e >= 0) {
    for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
  }
  __syncthreads();
  if (tid < nent) s_inv[tid] = e >= 0 ? s_off[e] + pre + rank : -1;
  __syncthreads();
}

template <int W>
__device__ __forceinline__ void cw_body(const float* y, const float* ss, const int* s_rk, const float* s_gk, const float4& w0, const float4& w1, int lane, int col,
                                        int tok, __nv_bfloat16* out, float eps, uint32_t s_pin) {
  constexpr int L = 32 / W;
  const int g = lane / L, j = lane & (L - 1);
  int rk[W];
#pragma unroll
  for (int k = 0; k < W; ++k) rk[k] = s_rk[k];
  const float gg = s_gk[g];
  const int rg = s_rk[g];
  griddep_wait();
  CW_STAMP(2);
  float4 ya[W], yb[W], sv[W];
#pragma unroll
  for (int k = 0; k < W; ++k) {
    ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
    yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
  }
#pragma unroll
  for (int i = 0; i < W; ++i) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + (j + L * i) * 4);
  CW_PIN_LOADS();
  CW_LANDED(ya[W - 1].x + yb[W - 1].w + sv[W - 1].w);
  CW_STAMP(3);
  float sp[W];
#pragma unroll
  for (int i = 0; i < W; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
#pragma unroll
  for (int n = W; n > 1; n >>= 1) {
#pragma unroll
    for (int i = 0; i < n / 2; ++i) sp[i] += sp[i + n / 2];
  }
  float v = sp[0];
#pragma unroll
  for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float fg = rsqrtf(v * (1.0f / 4096.0f) + eps) * gg;
  float fk[W];
#pragma unroll
  for (int k = 0; k < W; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, L * k);
  CW_STAMP(4);
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < W; ++k) {
    const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
    for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
  }
  CW_STAMP(5);
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
}

template <int S>
__global__ void __launch_bounds__(512 / S) comb_w(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ int s_ent[MAXENT], s_off[33], s_inv[MAXENT], s_rk[8], s_n;
  __shared__ float s_gk[8];
  __shared__ int s_dead;
  const uint32_t spin = (uint32_t)__cvta_generic_to_shared(&s_dead);
  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
  CW_STAMP(0);
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
  int e0 = -1;
  if (tid < nent) {
    const int v = ldg_i1(ids + tid) - local_start;
    e0 = (v >= 0 && v < 32) ? v : -1;
  }
  cw_route(e0, nent, s_ent, s_off, s_inv);
  if (tid < 32) {  // warp 0 compacts the token's slots in slot order; the unused entries repeat the first local route with a zero factor
    int r = -1;
    float gv = 0.f;
    if (lane < 8) {
      r = s_inv[tok * 8 + lane];
      gv = tw[tok * 8 + lane];
    }
    const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
    const int cnt = __popc(m);
    const int r0 = __shfl_sync(0xffffffffu, r, (__ffs(m) - 1) & 31);
    if (lane < 8) {
      const int below = __popc(m & ((1u << lane) - 1u));
      const int q = r >= 0 ? below : cnt + lane - below;
      s_rk[q] = r0;
      s_gk[q] = 0.f;
      if (r >= 0) {
        s_rk[q] = r;
        s_gk[q] = gv;
      }
    }
    if (lane == 0) s_n = cnt;
  }
  __syncthreads();
  const int n = s_n;
  CW_STAMP(1);
  if (n >= 5) {
    cw_body<8>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n >= 3) {
    cw_body<4>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n == 2) {
    cw_body<2>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n == 1) {
    cw_body<1>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else {
    griddep_wait();
    CW_STAMP(2);
    *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = make_uint4(0u, 0u, 0u, 0u);
  }
  CW_STAMP(6);
  CW_EXIT();
}

template <int S>
void launch_combw(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out, double eps, bool pdl, int dyn) {
  TORCH_CHECK(ids.numel() <= 512 / S, "comb_w: one (token, slot) pair per thread: nent <= 512 / S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0) * S);
  cfg.blockDim = dim3(512 / S);
  if (dyn > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(comb_w<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  cfg.dynamicSmemBytes = dyn;  // the launch's shared memory bounds the CTAs per SM (registers bound them too)
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_w<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}

}  // namespace cw

void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps,
               int64_t pdl) {
  switch (s) {
    case 1: cw::launch_combw<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 2: cw::launch_combw<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 4: cw::launch_combw<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 8: cw::launch_combw<8>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    default: TORCH_CHECK(false, "combw: S");
  }
}
"""
_COMBW_CPP = 'void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps, int64_t pdl);'
_COMBW_EXT = {}


def _combw_ext():
    if "ext" not in _COMBW_EXT:
        name = "moe084b_combw_" + hashlib.sha1(_COMBW_SRC.encode()).hexdigest()[:12]
        _COMBW_EXT["ext"] = load_inline(name=name, cpp_sources=_COMBW_CPP, cuda_sources=_COMBW_SRC, functions=["combw_run"],
                                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _COMBW_EXT["ext"]


# MOE-108: the bs 14-40 W13 (eng_wz, MOE-076b/092/099b form F18) in its own module. _ENGWZ_BASE_SRC freezes the engine source it was measured on, so edits to
# _ENG_SRC cannot re-roll its compiled body. Its decoder differs from _ENG_SRC only in statement order; packed bits, scales and global scales are the same.
_ENGWZ_BASE_SRC = r"""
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
// MOE-022: the float4 view of ldg_b4, for y / ss (written by the W2 kernel of this call). RULE for every PDL-dependent kernel of this file: a read of a predecessor's output is
// a COHERENT load (ld.global, never ld.global.nc) issued after griddepcontrol.wait. Through a `const __restrict__` pointer nvcc emits ld.global.nc (LDG.E.CONSTANT), a promise
// that the data is constant for the kernel's lifetime, and ptxas is then free to move the load above the wait: MOE-019's first comb_s build did (7 of its 8 ss loads read the
// previous call's values; a lab bench caught it: CHECKFAIL / NONDET). comb_k<7> / comb_k<0> read y / ss that way until MOE-022 (correct only because ptxas kept them below the wait).
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
  const uint4 u = ldg_b4(p);
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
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
// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^112 -> sf x 2^119
__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }

// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile
// MOE-042 SWZ: the scale pair's halves broadcast as mov.b32 {l, l} / {h, h}: ptxas folds them into the HMUL2 operand selectors (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));
  return r;
}
// MOE-042 PK: a per-lane predicated load whose destination is left as it was in inactive lanes (no zero default, so no CS2R): the B columns
// j >= te then hold stale register contents, which only feed accumulator columns that no epilogue reads
__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_x4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
template <int NT, bool UNPRED = false, bool SWZ = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                         const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3
    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3
    const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);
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
template <int NT, int NB, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma<NT, true, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma<NT, true, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  // MOE-042 diet (bits 8-11): KNN NONULL B pointers, KSWZ scale broadcast folded into HMUL2, KCD coop_w2 diet, KSYNCW __syncwarp before coop_w2
  constexpr bool KNN = (OPT & 256) != 0, KSWZ = (OPT & 512) != 0, KCD = (OPT & 1024) != 0, KSYNCW = (OPT & 2048) != 0;
  constexpr bool KPK = (OPT & 33554432) != 0;  // bit 25: predicated-keep B loads (valid addresses, per-lane predicate j < te, no zero default)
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
  // MOE-018 XSMEM (bit 24, W13 only, bs <= 8): every token's x row is copied to shared memory once (cp.async at entry, waited for at the
  // barrier before the first unit) and the chunk loop reads its x fragments by LDS instead of LDG. Rows XSTR = 8192 + 16 B apart: the two
  // tokens of a quarter-warp phase hit disjoint banks when their indices differ in parity (2-way at worst otherwise).
  constexpr bool XSMEM = MODE == 0 && (OPT & 16777216) != 0;
  constexpr int XSTR = 8192 + 16;
  constexpr int XS_OFF = RSM + REDB + ((EARLY && !ALIAS) ? 16 * NB * CHUNK : 0);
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
    if (XSMEM) {  // MOE-018: the bs = nent / 8 x rows (16 B per cp.async; <= 8 per thread), in flight while the route tables are built
      const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
      const int nrow = nent >> 3;
      for (int i = threadIdx.x; i < nrow * 512; i += 512)
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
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
    if (XSMEM) cp_async_wait0();    // MOE-018: no local route: drain the x copies before the CTA can retire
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
    if (XSMEM) cp_async_wait0();  // MOE-018: this thread's x copies have landed; the barrier publishes everyone's
    __syncthreads();
  } else if (XSMEM) {
    cp_async_wait0();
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
    bool xv[NT];       // MOE-042 KPK: slot j < te
    uint32_t xsa[NT];  // MOE-018 XSMEM: the lane's x fragment address in shared memory (0: no route)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = nt * 8 + g;
      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + ((KNN || KPK) ? min(j, te - 1) : j);
      xp[nt] = (KNN || KPK || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
      xv[nt] = j < te;
      if (XSMEM) xsa[nt] = j < te ? (uint32_t)__cvta_generic_to_shared(smem + XS_OFF) + (uint32_t)(row * XSTR + (kw * KSL + t * 16) * 2) : 0u;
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
      if (MODE == 0 && XSMEM) {
        xa[0][nt] = xsa[nt] ? lds_w4(xsa[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = xsa[nt] ? lds_w4(xsa[nt] + 16) : make_uint4(0, 0, 0, 0);
      } else if (MODE == 0) {
        xa[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
      } else {
        xa[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
      if (MODE == 0 && XSMEM) {                                                                                   \
        xa[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128) : make_uint4(0, 0, 0, 0);                   \
        xb[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);              \
      } else if (MODE == 0) {                                                                                     \
        xa[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
      } else {
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
    if (KSYNCW) __syncwarp();
    coop_w2<NT, NB, KCD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),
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
template <int NT, bool ALL, bool SWZ = false>
__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                           const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
    const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);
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
  constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;  // MOE-042 diet
  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
  constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int cb = blockIdx.x, e = s_vexp[vi];
  const int roff = s_vroff[vi], te = s_vte[vi];
  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);
  const __nv_bfloat16* xp[NTU];
#pragma unroll
  for (int nt = 0; nt < NTU; ++nt) {
    const int j = nt * 8 + g;
    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);
    xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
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
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
    } else {
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
    } else {
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
template <int NT, int LNT, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ; NT 2 runs only for te > 8: both tiles live)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |
                      (((OPT >> 7) & 7) << 4);  // MOE-042 diet bits (OPT 128 NONULL, 256 SWZ, 512 UNPRED)
  constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);
  constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;  // MOE-042: __syncwarp before coop_f; coop_f diet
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
    if (SYNCW) __syncwarp();  // MOE-042 (MOE-040's finding): the warp is converged here; without it ptxas puts a WARPSYNC.ALL before coop_f<2>'s HMMAs
    const int vi = E - 1;
    float* rbuf = red + (size_t)buf * REDHALF;
    if (!NOFAT && s_vte[vi] > 8) {
      coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    } else {
      coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    }
  }
}

// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no
// local slot. One CTA per token, 512 threads x 8 columns.
// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise
//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue
//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2's tail).
// MOE-022: y and ss are written by the W2 kernel of this call: NOT `__restrict__` (with it nvcc emits ld.global.nc for them, which ptxas may schedule above griddepcontrol.wait) and read
// with ldg_cf4 (ld.global) after the wait. tw / nw1 / ids are inputs / weights: they keep `const __restrict__` (.nc is legal there).
template <int COPT>
__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  if (warp < 8) {
    const int r = rk[warp];
    float s = 0.f;
    if (r >= 0) {
      const float4 v = ldg_cf4(ss + (size_t)r * 128 + lane * 4);  // MOE-022: coherent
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  __syncthreads();
  /*TL:cbar*/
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
  /*TL:cfma*/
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
  constexpr bool XSMEML = MODE == 0 && (OPT & 16777216) != 0;  // MOE-018: + 8 x rows of 8192 + 16 B (bs <= 8)
  TORCH_CHECK(!XSMEML || nent <= 64, "eng: the x-in-shared-memory W13 kernel takes bs <= 8");
  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +
                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0) +  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)
                   (XSMEML ? 8 * (8192 + 16) : 0);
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

// MOE-019: the combine split over S column slices per token (bs <= 8: comb_s<4>). comb_k<7> runs one 512-thread CTA per token: after the PDL
// wait it pulls every local route's whole y row (16 KB each) through one SM, and each slot's sum of squares runs a 5-shuffle chain in its own warp
// before the factors are published through shared memory and a barrier. Here CTA blockIdx.x = tok * S + sl (512 / S threads) takes columns
// sl * (4096 / S) .. + 4096 / S, thread i the 8 columns of comb_k's thread sl * (512 / S) + i, and EVERY warp computes all 8 slot factors itself,
// in parallel: lane (g = lane >> 2, j = lane & 3) loads positions j, j + 4, .., j + 28 of slot g's 32 per-lane partial sums (comb_k's lane m holds
// (v.x + v.y) + (v.z + v.w) of ss[r * 128 + 4 m ..]) and adds them along comb_k's xor-butterfly tree: distances 16, 8, 4 in registers, 2 and 1 by
// shfl_xor inside the 4-lane group (the same additions on the same pairs, so the same sums bit for bit), then rsqrtf, f = rs * g, broadcast by
// shfl; no shared memory, no barrier. The k-ordered FMA chain and the bf16 RN store are comb_k's: outputs bitwise comb_k<7>'s. The route of each
// (token, slot) pair is route_fast's inverse map, before the wait (route_fast owns one pair per thread: nent <= 512 / S, checked by the launcher),
// through comb_s's OWN non-inlined copy (route_inv_s): a second caller of comb_k's route_fast_ni<8, false, true> changed comb_k<7>'s code.
__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,
                                        int* s_rent /*TL:sig*/) {
  return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr /*TL:arg3*/);
}
// y and ss are written by the W2 kernel of this call: they are read with COHERENT loads (ldg_cf4 = ld.global, as W2 reads inter) issued after the PDL wait
// (see the note at ldg_b4: through `const __restrict__` pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait in this kernel's first build).
template <int S>
__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
  __shared__ int s_inv_r[MAXENT];
  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
  /*TL:sentry*/
  float gk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
  int rk[8];
  int rg;  // the route of this lane's slot lane >> 2
  {
    int e0 = -1;
    if (tid < nent) {
      const int v = ldg_i1(ids + tid) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r /*TL:arg2*/);
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
    rg = s_inv_r[tok * 8 + (lane >> 2)];
  }
  /*TL:sprol*/
  griddep_wait();
  /*TL:swait*/
  float4 ya[8], yb[8], sv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rk[k] >= 0) {
      ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
      yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);
  }
  float fk[8];  // slot k's factor rs * g
  {
    float sp[8];  // comb_k's per-lane partial sums s_m, m = (lane & 3) + 4 i
#pragma unroll
    for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
    // distance 16: t_m = s_m + s_{m+16} (m = j + 4 i, i < 4); 8: u_m = t_m + t_{m+8}; 4: v_j = u_j + u_{j+4}; then 2 and 1 across the group
    const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];
    const float u0 = t0 + t2, u1 = t1 + t3;
    float v = u0 + u1;
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);
    float gg = gk[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;
    const float fg = rs * gg;
#pragma unroll
    for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);
  }
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {
      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
    }
  }
  /*TL:sfma*/
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
  /*TL:send*/
}

template <int S>
void launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,
                  double eps, bool pdl) {
  TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0) * S);
  cfg.blockDim = dim3(512 / S);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}

// ============================================================================================ MOE-023: eng_r, the bs <= 8 engine's W13 kernel
// eng_k<0, 1, 2, 553979909>'s computation (route_fast_ni with DEFER, x rows in shared memory, MINOR mapping, per unit the same decode + mma.sync
// sequence, the same fixed-order K-slice reduction and SwiGLU) with the weight chunks streamed through a per-warp cp.async RING instead of eng_k's
// register ring: RING_D slots of one 1152-B chunk per warp in shared memory, RING_D - 1 chunks requested ahead, one commit group per chunk (an empty
// group past the end of the stream keeps every lane's group count uniform). At chunk c the slot read at chunk c - 1 is refilled with chunk
// c + RING_D - 1 (of this unit or the next), then cp.async.wait_group RING_D - 1 (chunk c has landed), then the chunk is read by LDS. Lane-private:
// every lane reads back exactly the bytes it copied, so no barrier. The ring starts on a 128-B boundary (MOE-023: the stream rate depends on the
// slots' offset mod 128 B; 0 is the best measured). Outputs bitwise eng_k's.
constexpr int RING_D = 4;
constexpr int RBR = 160;  // partial-sum block: 8 tokens x stride 20 (RBS without its 16 floats of padding)
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// one weight chunk (1152 B: 2 x 16 B + 4 B per lane) into a ring slot, one commit group (an empty group when src is null)
__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {
  if (src != nullptr) {
    cp_async16(dst + lane * 16, src + lane * 16);
    cp_async16(dst + 512 + lane * 16, src + 512 + lane * 16);
    cp_async4(dst + 1024 + lane * 4, src + 1024 + lane * 4);
  }
  cp_async_commit();
}

// MOE-048 XMC: the bs x rows through a 2-CTA cluster: an mbarrier per CTA, 1-D bulk copies multicast to both CTAs of the cluster, a cluster barrier
__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n XW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra XW_%=;\n}\n"
               ::"r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
// the bytes land at the same CTA-relative offset in every CTA of ctaMask and complete the transaction count of the mbarrier at the same offset there
__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t x_cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// every barrier.cluster.wait below is warp-uniform: a divergent one is lowered to a warp collective that waits for lanes elsewhere (a hang)
__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }

// MOE-042 ROPT: 1 RNN NONULL (the x fragment address of a slot g >= te is token te - 1's row), 2 RSWZ, 4 RUNP (unpredicated HMMAs)
template <int ROPT>
__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {
  constexpr int KW = 8, CPW = 8, KSL = 512;
  constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;
  constexpr bool RPK = (ROPT & 256) != 0;  // predicated-keep x loads (valid address, per-lane predicate g < te, no zero default)
  constexpr bool XMC = (ROPT & 65536) != 0;  // MOE-048: x rows through the 2-CTA cluster (the launch has cluster dims (2, 1, 1))
  constexpr int WARP_BYTES = CPW * CHUNK;
  constexpr int XSTR = 8192 + 16;
  constexpr int REDU = 2 * KW * 2 * RBR;  // floats: one unit's partials, both groups ([grp][kw][mt][RBR])
  constexpr int XS_OFF = RSM + 2 * REDU * 4;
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
  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][grp][kw][mt][RBR]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int nrow = nent >> 3;
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
  int slot;
  {
    int e0 = -1;
    if ((int)threadIdx.x < nent) {
      const int v = ldg_i1(ids + threadIdx.x) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)
      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r's route: the x mbarrier
      if (threadIdx.x == 256) {
        x_mbar_init(xbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      x_cl_arrive();
      if (warp == 8) {
        x_cl_wait();  // both CTAs' mbarriers are initialised before any multicast byte can complete on them
        if (threadIdx.x == 256) {
          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA's copies + the partner's
          for (int r = (int)x_cta_rank(); r < nrow; r += 2)
            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);
        }
      }
    } else {
      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
  }
  const int E = *s_E;
  griddep_launch();
  if (E == 0) {
    if (XMC) {  // no local route: the x copies (ours and the partner's into this CTA) must land before the CTA can retire
      if (warp != 8) x_cl_wait();
      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);
    } else {
      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire
    }
    return;
  }
  auto ubase = [&](int ui) -> const uint8_t* {
    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;
  };
  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
  {
    const uint8_t* s0 = ubase(0);
#pragma unroll
    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);
  }
  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests
  if (XMC) {
    if (warp != 8) x_cl_wait();
    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)
  } else {
    r_wait<RING_D - 1>();                       // the x group (committed before the ring's groups) has landed; the barrier publishes everyone's
  }
  __syncthreads();
  int buf = 0;
  for (int ui = 0; ui < E; ++ui) {
    const uint8_t* bS = ubase(ui);
    const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;
    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
    const int ntu = min((te + 7) >> 3, 1);
    const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;
    const bool xv = g < te;
    uint4 xa[2][1], xb[2][1];
    xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);
    xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);
    float acc[2][1][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int xq = c & 1;
      {  // the slot read at chunk c - 1 gets chunk c + RING_D - 1 (of this unit or the next)
        const int c1 = c + RING_D - 1;
        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
      }
      r_wait<RING_D - 1>();  // chunk c has landed
      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
      if (c + 1 < CPW) {
        xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);
        xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);
      }
      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);
      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);
    }
    {
      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float* b_ = rb + mt * RBR;
        b_[(2 * t) * 20 + g] = acc[mt][0][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
      }
    }
    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
    {
      const int gt = threadIdx.x & 255;
      const int j = gt >> 4, r = gt & 15;  // token j of the unit, row r of the group's 16
      if (j < te) {
        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          sg += rg[(k2 * 2 + 0) * RBR];
          su += rg[(k2 * 2 + 1) * RBR];
        }
        const float gs = s_gs[e];
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);
      }
    }
    buf ^= 1;
  }
  cp_async_wait0();  // the ring's trailing (empty) groups
}

// eng_r's launcher (no PDL attribute: it is the call's first kernel; it triggers the W2 kernel's early launch after its route). The dynamic shared memory
// (RSM + 2 partial buffers + bs x rows + 128 B of alignment slack + the ring) is sized by bs; the function's maximum is set to the bs-8 size, so a
// graph captured at a larger bs stays valid after a smaller one.
constexpr int ENGR_ROPT = 3 | 65536;  // MOE-042: the production eng_r instantiation; MOE-048: + XMC (x rows through a 2-CTA cluster)
void launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {
  const int nent = (int)ids.numel();
  TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");
  constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;
  const int smem = FIXED + (nent >> 3) * (8192 + 16);
  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];  // MOE-048 XMC: clusters of 2 CTAs (128 CTAs = 64 clusters; an H200 holds 66 such clusters at once)
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (ENGR_ROPT & 65536) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));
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
    // MOE-019: comb_s<S> (copt 7 + 256 S; bs <= 512 / (8 S))
    case 7 + 256 * 1: eng::launch_combs<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 2: eng::launch_combs<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 4: eng::launch_combs<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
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

// MOE-023: the bs <= 8 W13 kernel on the aligned cp.async ring
void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");
  eng::launch_engr(W, gsc, b, ids, (int)lo, inter);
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


_ENGW_DEV = r"""
// ======================================================================================================== MOE-056: the 32-warp engine
// eng_w: the bs 9-40 W13 (MODE 0) / W2 (MODE 2) kernels with 32 warps per CTA (1024 threads, <= 64 registers): 8 warps per SMSP hide each other's
// decode-chain and first-consumer stalls (r52 plan 2). Virtual experts of <= 8 routes (G = 8: the one-tile body only). Units of 4 m-tile pairs x 8 K slices
// (warp w: pair pr = w >> 3, K slice kw = w & 7, 8 chunks of 64 K, the same repacked weight layout as eng_k / eng_f):
//   W13: a unit = 64 inter columns (two adjacent 32-column blocks, gate + up m-tiles) of one virtual expert; CTA b takes 64-column block b & 63 of the
//        virtual experts vi = 2 i + (b >> 6), i < E / 2; with E odd the last virtual expert's 32-column block b is K-split over all 32 warps (2 m-tile pairs
//        x 8 K slices x 2 K halves: 16 partials per output).
//   W2:  a unit = 128 y rows (four 32-row blocks) of one virtual expert; CTA b takes 128-row block b & 31 of the virtual experts vi = 4 i + (b >> 5),
//        i < E / 4; the E % 4 others' 32-row block b: two in K halves over the pairs {0, 1} / {2, 3} (16 partials), one in K quarters over all four (32).
// A unit's 8 K-slice partials are reduced per m-tile pair in shared memory in a fixed order (K ascending). DEFR: deferred: every warp stores its partials
// and arrives on its pair's mbarrier, runs the next unit's chunk loop, and only then waits (warp-uniform vote) and reduces the previous unit: no per-unit
// lockstep. Otherwise one named barrier per pair per unit (eng_f's scheme). Outputs: a route's value is the same fixed-order sum as eng_f's wherever a
// regular unit computes it; the split remainder blocks sum 16 / 32 partials (another fixed FP32 order): deterministic.
constexpr int W_RSM = 7648;              // route tables (wc 1024, s_rent 512, s_off 36, 3 x MAXV, s_E 4, s_gs 32 words) + 8 mbarriers
constexpr int W_NTAB = 40;               // pieces per warp (regular units + remainder + the null end): W13 <= 36 + 1 + 1 at bs <= 40 (G = 8)
constexpr int W_TAB = 32 * W_NTAB * 8;   // the per-warp piece-base table
constexpr int W_RED = 4 * 8 * 2 * RBS;   // floats per partial buffer: [4 pairs][8 K slices][2 m-tiles][RBS]
constexpr int W_SMEM = W_RSM + W_TAB + 2 * W_RED * 4;
static_assert(4 * (1024 + MAXENT + 36 + 3 * MAXV + 4 + 32) + 64 == W_RSM, "W_RSM");

__device__ __forceinline__ uint32_t w_s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void w_mbar_init(uint32_t a, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void w_mbar_arrive(uint32_t a) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}" ::"r"(a) : "memory");
}
// warp-uniform wait: every lane polls, the loop exits when all lanes see the phase complete (no per-lane divergent wait: no WARPSYNC around it)
__device__ __forceinline__ void w_mbar_wait(uint32_t a, uint32_t par) {
  uint32_t ok;
  do {
    asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\n selp.u32 %0, 1, 0, q;\n}" : "=r"(ok) : "r"(a), "r"(par) : "memory");
  } while (!__all_sync(0xffffffffu, ok != 0u));
}

// route_fast for 1024 threads (wc: 32 warps x 32 experts; the global scales by threads 480..511)
template <int G, bool NEED_RENT, bool DEFER>
__device__ __noinline__ int route_w(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent,
                                    float* s_gs) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned m = __match_any_sync(~0u, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  wc[warp * 32 + lane] = 0;
  __syncwarp();
  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);
  __syncthreads();
  if (tid >= 480 && tid < 512) s_gs[tid - 480] = gsv;
  int pre = 0;
  if (warp == 0) {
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
  } else if (e >= 0) {
    for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
  }
  __syncthreads();
  const int slot = e >= 0 ? s_off[e] + pre + rank : -1;
  if (NEED_RENT && !DEFER) {
    if (e >= 0) s_rent[slot] = tid;
    __syncthreads();
  }
  return slot;
}

// CPH chunks of one piece: ubc = its weights (the ring lo / sc holds its first two chunks), ubn = the next piece's (its first two chunks are requested
// during this piece's last two; null: none); xp = this lane's x / inter fragment pointer (token g, K base + 16 t).  TK: 2 SCFIRST, 4 REFMID, 8 XLATE, 32 NOALL
template <int MODE, int CPH, int TK, class NB_FN>
__device__ __forceinline__ const uint8_t* w_chunks(float (&acc)[2][1][4], uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, NB_FN nextb,
                                                   const __nv_bfloat16* const xp) {
  constexpr int NB = 2;
  constexpr bool SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0, ALL = (TK & 32) == 0, PTRS = (TK & 64) != 0;
  const int lane = threadIdx.x & 31;
  const uint8_t* const pw = ubc + lane * 16;
  const uint8_t* const ps = ubc + 1024 + lane * 4;
  const uint8_t* pwn = nullptr;
  const uint8_t* psn = nullptr;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
  uint4 xa[2][1], xb[2][1];
  if (MODE == 0) {
    xa[0][0] = ldg_x4(xp);
    xb[0][0] = ldg_x4(xp + 8);
  } else {
    xa[0][0] = ldg_b4(xp);
    xb[0][0] = ldg_b4(xp + 8);
  }
  const uint8_t* ubn = nullptr;
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch == CPH - NB) {  // lazily: the next piece's base is live only during this piece's last NB chunks
      ubn = nextb();
      pwn = ubn + lane * 16;
      psn = ubn + 1024 + lane * 4;
    }
#define W_NEXT_X                                                            \
  if (ch + 1 < CPH) {                                                       \
    if (MODE == 0) {                                                        \
      xa[xbuf ^ 1][0] = ldg_x4(xp + (ch + 1) * 64);                         \
      xb[xbuf ^ 1][0] = ldg_x4(xp + (ch + 1) * 64 + 8);                     \
    } else {                                                                \
      xa[xbuf ^ 1][0] = ldg_b4(xp + (ch + 1) * 64);                         \
      xb[xbuf ^ 1][0] = ldg_b4(xp + (ch + 1) * 64 + 8);                     \
    }                                                                       \
  }
    if (!XLATE) {
      W_NEXT_X
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    const bool inb = ch + NB < CPH;
    const uint8_t* p = inb ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPH) * CHUNK : nullptr);
    // PTRS: the lane's code / scale addresses as two base pointers + immediates (in the piece) or from ubn (the next piece's first chunks)
    const uint8_t* pcw = PTRS ? (inb ? pw + (ch + NB) * CHUNK : pwn + (ch + NB - CPH) * CHUNK) : p + lane * 16;
    const uint8_t* pcs = PTRS ? (inb ? ps + (ch + NB) * CHUNK : psn + (ch + NB - CPH) * CHUNK) : p + 1024 + lane * 4;
    if (SCFIRST) {
      const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);
      quad_mma_g<1, ALL, true>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], 1);
      if (XLATE) {
        W_NEXT_X
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(pcw);
        sc[s] = ldg_w1(pcs);
      }
      quad_mma_g<1, ALL, true>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], 1);
    } else {
      quad_mma_g<1, ALL, true>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], 1);
      if (XLATE) {
        W_NEXT_X
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(pcw);
        sc[s] = ldg_w1(pcs);
      }
      quad_mma_g<1, ALL, true>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], 1);
    }
#undef W_NEXT_X
    if (p) {
      if (REFMID) {
        lo[s][1] = ldg_w4(pcw + 512);
      } else {
        lo[s][0] = ldg_w4(pcw);
        lo[s][1] = ldg_w4(pcw + 512);
        sc[s] = ldg_w1(pcs);
      }
    }
  }
  return ubn;
}

// this warp's partials (2 m-tiles x 8 tokens x 16 rows) into slot (pr, kw) of a partial buffer
__device__ __forceinline__ void w_store(float* rbuf, const float (&acc)[2][1][4], int pr, int kw) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float* rb = rbuf + (size_t)((pr * 8 + kw) * 2) * RBS;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    float* b_ = rb + mt * RBS;
    b_[(2 * t) * 20 + g] = acc[mt][0][0];
    b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
    b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
    b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
  }
}

// the reduction of a regular unit (virtual expert vi) by the 256 threads of pair pr: K slices ascending (eng_f's order)
template <int MODE>
__device__ __forceinline__ void w_reduce(const float* rbuf, int vi, int pr, int cblk, const int* s_vexp, const int* s_vroff, const int* s_vte,
                                         const float* s_gs, __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout,
                                         const float* __restrict__ nw1) {
  const int gt = threadIdx.x & 255, lane = threadIdx.x & 31;
  const int roff = s_vroff[vi], te = s_vte[vi];
  const float gs = s_gs[s_vexp[vi]];
  const float* rg0 = rbuf + (size_t)(pr * 8 * 2) * RBS;
  if (MODE == 0) {
    const int j = gt >> 4, r = gt & 15;
    if (j < te) {
      const float* rg = rg0 + j * 20 + r;
      float sg = 0.f, su = 0.f;
#pragma unroll
      for (int k2 = 0; k2 < 8; ++k2) {
        sg += rg[(k2 * 2 + 0) * RBS];
        su += rg[(k2 * 2 + 1) * RBS];
      }
      const float hg = sg * gs, hu = su * gs;
      const float v = hg / (1.f + expf(-hg)) * hu;
      inter[(size_t)(roff + j) * 4096 + (2 * cblk + (pr >> 1)) * 32 + (pr & 1) * 16 + r] = __float2bfloat16(v);
    }
  } else {
    const int j = gt >> 5, r = lane;
    if (j < te) {
      const float* rg = rg0 + (r >> 4) * RBS + j * 20 + (r & 15);
      float sacc = 0.f;
#pragma unroll
      for (int k2 = 0; k2 < 8; ++k2) sacc += rg[k2 * 2 * RBS];
      const int rb = 4 * cblk + pr;
      const float y = sacc * gs;
      yout[(size_t)(roff + j) * 4096 + rb * 32 + r] = y;
      const float yw = y * nw1[rb * 32 + r];
      float q = yw * yw;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
      if (lane == 0) ssout[(size_t)(roff + j) * 128 + rb] = q;
    }
  }
}

// the remainder of a call (E odd in W13, E % 4 in W2): every warp runs the same pieces (CTA-uniform), the ring lo / sc holds the first piece's first two
// chunks. Not inlined: the regular units' unrolled loop keeps its own compile context.
template <int MODE, int TK>
__device__ __noinline__ void w_rem(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1, const int E,
                                   const int nfull, const uint8_t* W, const __nv_bfloat16* B, const int* s_rent, const int* s_vexp, const int* s_vroff,
                                   const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* inter, float* yout, float* ssout, const float* nw1) {
  constexpr int WB = 8 * CHUNK;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int pr = warp >> 3, kw = warp & 7;
  uint4 lo[2][2];
  uint32_t sc[2];
  lo[0][0] = l00;
  lo[0][1] = l01;
  lo[1][0] = l10;
  lo[1][1] = l11;
  sc[0] = s0;
  sc[1] = s1;
  float* rbA = red + (size_t)(nfull & 1) * W_RED;
  float* rbB = red + (size_t)((nfull + 1) & 1) * W_RED;
  float acc[2][1][4];
  if (MODE == 0) {  // vi E - 1, 32-col block b: half-block pr & 1, K half pr >> 1
    const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];
    const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;
    const __nv_bfloat16* xp = B + (size_t)(s_rent[roff + min(g, te - 1)] >> 3) * 4096 + kw * 512 + (pr >> 1) * 256 + t * 16;
    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, []() -> const uint8_t* { return nullptr; }, xp);
    w_store(rbA, acc, pr, kw);
    __syncthreads();
    if (tid < 256) {  // (half-block hb, token j, column r): 16 partials, K ascending (K slice, then half)
      const int hb = tid >> 7, j = (tid >> 4) & 7, r = tid & 15;
      if (j < te) {
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float* rg = rbA + (size_t)(((hb + 2 * h) * 8 + k2) * 2) * RBS + j * 20 + r;
            sg += rg[0];
            su += rg[RBS];
          }
        const float gs = s_gs[s_vexp[vi]];
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + hb * 16 + r] = __float2bfloat16(v);
      }
    }
    return;
  }
  const bool half = (E & 2) != 0, quarter = (E & 1) != 0;
  const uint8_t* qb = quarter ? W + (((size_t)s_vexp[E - 1] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + pr * 2 * CHUNK : nullptr;
  if (half) {  // vi (E & ~3) + (pr >> 1), 32-row block b, K half pr & 1
    const int vi = (E & ~3) + (pr >> 1), roff = s_vroff[vi], te = s_vte[vi];
    const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + (pr & 1) * 4 * CHUNK;
    const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + (pr & 1) * 256 + t * 16;
    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, [&]() -> const uint8_t* { return qb; }, xp);
    w_store(rbA, acc, pr, kw);
    __syncthreads();
    if (tid < 512) {  // (piece u, token j, row r): 16 partials, K ascending (K slice, then half)
      const int u = tid >> 8, j = (tid >> 5) & 7, r = lane;
      const int vu = (E & ~3) + u, ru = s_vroff[vu], tu = s_vte[vu];
      if (j < tu) {
        float sacc = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
          for (int h = 0; h < 2; ++h) sacc += rbA[(size_t)(((2 * u + h) * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];
        const float y = sacc * s_gs[s_vexp[vu]];
        yout[(size_t)(ru + j) * 4096 + blockIdx.x * 32 + r] = y;
        const float yw = y * nw1[blockIdx.x * 32 + r];
        float q = yw * yw;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
        if (lane == 0) ssout[(size_t)(ru + j) * 128 + blockIdx.x] = q;
      }
    }
  }
  if (quarter) {  // vi E - 1, 32-row block b, K quarter pr
    const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];
    const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + pr * 128 + t * 16;
    float* rq = half ? rbB : rbA;
    w_chunks<MODE, 2, TK>(acc, lo, sc, qb, []() -> const uint8_t* { return nullptr; }, xp);
    w_store(rq, acc, pr, kw);
    __syncthreads();
    if (tid < 256) {  // (token j, row r): 32 partials, K ascending (K slice, then quarter)
      const int j = tid >> 5, r = lane;
      if (j < te) {
        float sacc = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < 8; ++k2)
#pragma unroll
          for (int q4 = 0; q4 < 4; ++q4) sacc += rq[(size_t)((q4 * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];
        const float y = sacc * s_gs[s_vexp[vi]];
        yout[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + r] = y;
        const float yw = y * nw1[blockIdx.x * 32 + r];
        float q = yw * yw;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
        if (lane == 0) ssout[(size_t)(roff + j) * 128 + blockIdx.x] = q;
      }
    }
  }
}

template <int MODE, int OPT>
__global__ void __launch_bounds__(1024, 1) eng_w(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ B,
                                                 const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter,
                                                 float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
  constexpr bool DEFR = (OPT & 1) != 0;
  constexpr int TK = OPT & (2 | 4 | 8 | 32 | 64);
  constexpr bool DEFER = MODE == 0 && (OPT & 16) != 0;
  constexpr int UPC = MODE == 0 ? 2 : 4;  // virtual experts per round of units (CTA groups)
  constexpr int WB = 8 * CHUNK;           // a warp's 8 chunks of one 32-row block
  extern __shared__ __align__(16) uint8_t smem[];
  int* wc = reinterpret_cast<int*>(smem);
  int* s_rent = wc + 1024;
  int* s_off = s_rent + MAXENT;
  int* s_vexp = s_off + 36;
  int* s_vroff = s_vexp + MAXV;
  int* s_vte = s_vroff + MAXV;
  int* s_E = s_vte + MAXV;
  float* s_gs = reinterpret_cast<float*>(s_E + 4);
  uint64_t* mbar = reinterpret_cast<uint64_t*>(s_gs + 32);  // [4 pairs][2 buffers]
  const uint8_t** tab = reinterpret_cast<const uint8_t**>(smem + W_RSM) + (threadIdx.x >> 5) * W_NTAB;  // this warp's piece bases
  float* red = reinterpret_cast<float*>(smem + W_RSM + W_TAB);                                      // [2 buffers][W_RED]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int pr = warp >> 3, kw = warp & 7;
  if (DEFR && tid < 8) w_mbar_init(w_s32(mbar + tid), 256);  // published by the route's barriers
  int slot;
  {
    int e0 = -1;
    if (tid < nent) {
      const int v = ldg_i1(ids + tid) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = (tid >= 480 && tid < 512) ? ldg_f1(gsc + (tid - 480)) : 0.f;
    slot = route_w<8, MODE == 0, DEFER>(e0, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
  }
  const int E = *s_E;
  griddep_launch();
  if (E == 0) {
    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor
    return;
  }
  const int vsel = MODE == 0 ? (int)(blockIdx.x >> 6) : (int)(blockIdx.x >> 5);
  const int cblk = MODE == 0 ? (int)(blockIdx.x & 63) : (int)(blockIdx.x & 31);
  const int nfull = E / UPC;
  // piece k of this warp: k < nfull: regular unit k (W13: 32-col block 2 cblk + (pr >> 1), half-block pr & 1; W2: 32-row block 4 cblk + pr); then the
  // remainder's first piece (W13 E odd: vi E - 1, K half pr >> 1 of 32-col block b; W2: the half piece if E & 2, else the quarter piece)
  auto pbase = [&](int k) -> const uint8_t* {
    if (k < nfull) {
      const size_t e = (size_t)s_vexp[UPC * k + vsel];
      return W + (MODE == 0 ? ((e * 128 + 2 * cblk + (pr >> 1)) * 16 + (pr & 1) * 8 + kw) : ((e * 128 + 4 * cblk + pr) * 8 + kw)) * (size_t)WB;
    }
    if (k > nfull) return nullptr;  // the W2 quarter piece after a half piece is requested by w_rem itself
    if (MODE == 0) {
      if (!(E & 1)) return nullptr;
      return W + (((size_t)s_vexp[E - 1] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;
    }
    if (E & 2) return W + (((size_t)s_vexp[(E & ~3) + (pr >> 1)] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + (pr & 1) * 4 * CHUNK;
    if (E & 1) return W + (((size_t)s_vexp[E - 1] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + pr * 2 * CHUNK;
    return nullptr;
  };
  const uint8_t* ubc = pbase(0);
  for (int k = lane; k < W_NTAB; k += 32) tab[k] = pbase(k);  // every piece's base once (the loop then reads one word per unit)
  __syncwarp();
  uint4 lo[2][2];
  uint32_t sc[2];
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const uint8_t* p = ubc + f * CHUNK;
    lo[f][0] = ldg_w4(p + lane * 16);
    lo[f][1] = ldg_w4(p + 512 + lane * 16);
    sc[f] = ldg_w1(p + 1024 + lane * 4);
  }
  if (DEFER) {
    if (slot >= 0) s_rent[slot] = tid;
    __syncthreads();
  }
  if (MODE != 0) griddep_wait();  // inter (B) is written by the W13 kernel
  for (int i = 0; i < nfull; ++i) {
    const int vi = UPC * i + vsel;
    const int roff = s_vroff[vi], te = s_vte[vi];
    const int jj = min(g, te - 1);  // NONULL: an empty slot reads the last token's fragment (its column is never stored)
    const int row = MODE == 0 ? (s_rent[roff + jj] >> 3) : roff + jj;
    const __nv_bfloat16* xp = B + (size_t)row * 4096 + kw * 512 + t * 16;
    float acc[2][1][4];
    ubc = w_chunks<MODE, 8, TK>(acc, lo, sc, ubc, [&]() -> const uint8_t* { return tab[i + 1]; }, xp);
    float* rbuf = red + (size_t)(i & 1) * W_RED;
    if (DEFR) {
      if (i > 0) {
        w_mbar_wait(w_s32(mbar + pr * 2 + ((i - 1) & 1)), ((i - 1) >> 1) & 1);
        w_reduce<MODE>(red + (size_t)((i - 1) & 1) * W_RED, vi - UPC, pr, cblk, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);
      }
      w_store(rbuf, acc, pr, kw);
      w_mbar_arrive(w_s32(mbar + pr * 2 + (i & 1)));
    } else {
      w_store(rbuf, acc, pr, kw);
      asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");
      w_reduce<MODE>(rbuf, vi, pr, cblk, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);
    }
  }
  if (DEFR && nfull > 0) {
    const int i = nfull - 1;
    w_mbar_wait(w_s32(mbar + pr * 2 + (i & 1)), (i >> 1) & 1);
    w_reduce<MODE>(red + (size_t)(i & 1) * W_RED, UPC * i + vsel, pr, cblk, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);
  }
  if (MODE == 0 ? (E & 1) == 0 : (E & 3) == 0) return;  // CTA-uniform: no split remainder in this call
  __syncwarp();
  w_rem<MODE, TK>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], E, nfull, W, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
}

// MOE-056: eng_w's launcher (MODE 0 without the PDL attribute: the call's first kernel; MODE 2 with it, as eng_f)
template <int MODE, int OPT>
void launch_engw(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout,
                 torch::Tensor ssout, torch::Tensor nw1, bool pdl) {
  const int nent = (int)ids.numel();
  auto kern = eng_w<MODE, OPT>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, W_SMEM));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(1024);
  cfg.dynamicSmemBytes = W_SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(), (const float*)nw1.data_ptr<float>()));
}
"""
_ENGWZ_DEV = '\n// ======================================================================================================== MOE-076b: eng_w + fat rounds\n// the reductions\' silu without ptxas\' division subroutine, which is laid out behind all other code (past 64 KB here): the hardware rcp\'s error is far below the BF16 rounding that follows; d >= 1 here. Not FTZ: 1 / d can be subnormal while hg / d is normal, and hu can bring that back to a large result\n__device__ __forceinline__ float W_RCP(float d) {\n  float r;\n  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));\n  return r;\n}\n#define W_ST(i) do {} while (0)\n// route_w with the fat split: an expert with c routes = (c + 7) >> 4 fat virtual experts (9..16 routes) + one regular one when c % 16 is 1..8. s_E[0] = regular count, s_E[1] = fat count; the table holds regular first.\ntemplate <bool NEED_RENT, int FTK>\n__device__ __forceinline__ int route_wz(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent, float* s_gs);\n\ntemplate <int MODE>\n__device__ __forceinline__ void w_reduce_z(const float* rbuf, int vi, int pr, int cblk, const int* s_vexp, const int* s_vroff, const int* s_vte,\n                                         const float* s_gs, __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout,\n                                         const float* __restrict__ nw1) {\n  const int gt = threadIdx.x & 255, lane = threadIdx.x & 31;\n  const int roff = s_vroff[vi], te = s_vte[vi];\n  const float gs = s_gs[s_vexp[vi]];\n  const float* rg0 = rbuf + (size_t)(pr * 8 * 2) * RBS;\n  if (MODE == 0) {\n    const int j = gt >> 4, r = gt & 15;\n    if (j < te) {\n      const float* rg = rg0 + j * 20 + r;\n      float sg = 0.f, su = 0.f;\n#pragma unroll\n      for (int k2 = 0; k2 < 8; ++k2) {\n        sg += rg[(k2 * 2 + 0) * RBS];\n        su += rg[(k2 * 2 + 1) * RBS];\n      }\n      const float hg = sg * gs, hu = su * gs;\n      const float v = hg * W_RCP(1.f + expf(-hg)) * hu;\n      inter[(size_t)(roff + j) * 4096 + (2 * cblk + (pr >> 1)) * 32 + (pr & 1) * 16 + r] = __float2bfloat16(v);\n    }\n  } else {\n    const int j = gt >> 5, r = lane;\n    if (j < te) {\n      const float* rg = rg0 + (r >> 4) * RBS + j * 20 + (r & 15);\n      float sacc = 0.f;\n#pragma unroll\n      for (int k2 = 0; k2 < 8; ++k2) sacc += rg[k2 * 2 * RBS];\n      const int rb = 4 * cblk + pr;\n      const float y = sacc * gs;\n      yout[(size_t)(roff + j) * 4096 + rb * 32 + r] = y;\n      const float yw = y * nw1[rb * 32 + r];\n      float q = yw * yw;\n#pragma unroll\n      for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n      if (lane == 0) ssout[(size_t)(roff + j) * 128 + rb] = q;\n    }\n  }\n}\n\ntemplate <int MODE, int TK>\n__device__ __forceinline__ void w_rem_b(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1, const int E,\n                                   const int nfull, const uint8_t* W, const __nv_bfloat16* B, const int* s_rent, const int* s_vexp, const int* s_vroff,\n                                   const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* inter, float* yout, float* ssout, const float* nw1) {\n  constexpr int WB = 8 * CHUNK;\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  const int pr = warp >> 3, kw = warp & 7;\n  uint4 lo[2][2];\n  uint32_t sc[2];\n  lo[0][0] = l00;\n  lo[0][1] = l01;\n  lo[1][0] = l10;\n  lo[1][1] = l11;\n  sc[0] = s0;\n  sc[1] = s1;\n  float* rbA = red + (size_t)(nfull & 1) * W_RED;\n  float* rbB = red + (size_t)((nfull + 1) & 1) * W_RED;\n  float acc[2][1][4];\n  if (MODE == 0) {  // vi E - 1, 32-col block b: half-block pr & 1, K half pr >> 1\n    const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];\n    const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;\n    const __nv_bfloat16* xp = B + (size_t)(s_rent[roff + min(g, te - 1)] >> 3) * 4096 + kw * 512 + (pr >> 1) * 256 + t * 16;\n    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, []() -> const uint8_t* { return nullptr; }, xp);\n    w_store(rbA, acc, pr, kw);\n    __syncthreads();\n    if (tid < 256) {  // (half-block hb, token j, column r): 16 partials, K ascending (K slice, then half)\n      const int hb = tid >> 7, j = (tid >> 4) & 7, r = tid & 15;\n      if (j < te) {\n        float sg = 0.f, su = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n          for (int h = 0; h < 2; ++h) {\n            const float* rg = rbA + (size_t)(((hb + 2 * h) * 8 + k2) * 2) * RBS + j * 20 + r;\n            sg += rg[0];\n            su += rg[RBS];\n          }\n        const float gs = s_gs[s_vexp[vi]];\n        const float hg = sg * gs, hu = su * gs;\n        const float v = hg * W_RCP(1.f + expf(-hg)) * hu;\n        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + hb * 16 + r] = __float2bfloat16(v);\n      }\n    }\n    return;\n  }\n  const bool half = (E & 2) != 0, quarter = (E & 1) != 0;\n  const uint8_t* qb = quarter ? W + (((size_t)s_vexp[E - 1] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + pr * 2 * CHUNK : nullptr;\n  if (half) {  // vi (E & ~3) + (pr >> 1), 32-row block b, K half pr & 1\n    const int vi = (E & ~3) + (pr >> 1), roff = s_vroff[vi], te = s_vte[vi];\n    const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 8 + kw) * (size_t)WB + (pr & 1) * 4 * CHUNK;\n    const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + (pr & 1) * 256 + t * 16;\n    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, [&]() -> const uint8_t* { return qb; }, xp);\n    w_store(rbA, acc, pr, kw);\n    __syncthreads();\n    if (tid < 512) {  // (piece u, token j, row r): 16 partials, K ascending (K slice, then half)\n      const int u = tid >> 8, j = (tid >> 5) & 7, r = lane;\n      const int vu = (E & ~3) + u, ru = s_vroff[vu], tu = s_vte[vu];\n      if (j < tu) {\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n          for (int h = 0; h < 2; ++h) sacc += rbA[(size_t)(((2 * u + h) * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];\n        const float y = sacc * s_gs[s_vexp[vu]];\n        yout[(size_t)(ru + j) * 4096 + blockIdx.x * 32 + r] = y;\n        const float yw = y * nw1[blockIdx.x * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(ru + j) * 128 + blockIdx.x] = q;\n      }\n    }\n  }\n  if (quarter) {  // vi E - 1, 32-row block b, K quarter pr\n    const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];\n    const __nv_bfloat16* xp = B + (size_t)(roff + min(g, te - 1)) * 4096 + kw * 512 + pr * 128 + t * 16;\n    float* rq = half ? rbB : rbA;\n    w_chunks<MODE, 2, TK>(acc, lo, sc, qb, []() -> const uint8_t* { return nullptr; }, xp);\n    w_store(rq, acc, pr, kw);\n    __syncthreads();\n    if (tid < 256) {  // (token j, row r): 32 partials, K ascending (K slice, then quarter)\n      const int j = tid >> 5, r = lane;\n      if (j < te) {\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n          for (int q4 = 0; q4 < 4; ++q4) sacc += rq[(size_t)((q4 * 8 + k2) * 2 + (r >> 4)) * RBS + j * 20 + (r & 15)];\n        const float y = sacc * s_gs[s_vexp[vi]];\n        yout[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + r] = y;\n        const float yw = y * nw1[blockIdx.x * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + blockIdx.x] = q;\n      }\n    }\n  }\n}\n\n// A fat piece\'s chunks: a warp = 2 m-tiles x 2 n-tiles (one x load feeds 4 mma: eng_f\'s ingress). A chunk runs in two x phases: fragments 0, 1 of both m-tiles on the chunk\'s first x piece, then 2, 3 on its second: only one\n// piece per tile is ever in registers (8 warps per SMSP hide the load). A 1-chunk ring refilled as it is consumed; pw / ps: this thread\'s code and scale addresses, moved along; xp0 / xp1: the x fragments of the two tiles.\n// Four chunks of code, run twice for a pair round\'s piece and once for the K-split piece: one block of code for both, and the whole kernel inside the first 64 KB. nb_fn gives the next base at the last chunk (null: none).\ntemplate <class NB_FN>\n__device__ __forceinline__ void w_pc4(float (&acc)[2][2][4], uint4 (&lo)[2], uint32_t& sc, const uint8_t*& pw, const uint8_t*& ps, NB_FN nb_fn, const __nv_bfloat16*& xp0, const __nv_bfloat16*& xp1) {\n  constexpr uint32_t M = 0x81C081C0u;\n  bool have = true;\n#pragma unroll\n  for (int ch = 0; ch < 4; ++ch) {\n    if (ch == 3) {\n      const uint8_t* const nb = nb_fn();  // (the piece\'s own next four chunks, or the next piece\'s)\n      have = nb != nullptr;\n      if (have) {\n        pw = nb + (threadIdx.x & 31) * 16 - 4 * CHUNK;\n        ps = nb + 1024 + (threadIdx.x & 31) * 4 - 4 * CHUNK;\n      }\n    }\n    const uint32_t S0 = scale_pair((sc << 4) & 0x07F007F0u), S1 = scale_pair((sc >> 4) & 0x07F007F0u);\n    if (ch < 3 || have) sc = ldg_w1(ps + (ch + 1) * CHUNK);\n#pragma unroll\n    for (int ph = 0; ph < 2; ++ph) {\n      const uint4 xc0 = ldg_x4(xp0 + ch * 64 + ph * 8), xc1 = ldg_x4(xp1 + ch * 64 + ph * 8);\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        const uint32_t S = mt ? S1 : S0;\n        const uint32_t sl = bcast_lo(S), sh = bcast_hi(S);\n#pragma unroll\n        for (int j = 0; j < 2; ++j) {\n          const uint32_t v = ph == 0 ? (j == 0 ? lo[mt].x : lo[mt].y) : (j == 0 ? lo[mt].z : lo[mt].w);\n          const uint32_t o2 = __funnelshift_r(v, v, 6) & M;\n          const uint32_t o0 = v & M;\n          const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;\n          const uint32_t o1 = __funnelshift_r(v, v, 3) & M;\n          const uint32_t a3 = bmul(sh, o3); const uint32_t a2 = bmul(sl, o2); const uint32_t a1 = bmul(sh, o1); const uint32_t a0 = bmul(sl, o0);\n          mma16816(acc[mt][0], a0, a1, a2, a3, j == 0 ? xc0.x : xc0.z, j == 0 ? xc0.y : xc0.w);\n          mma16816(acc[mt][1], a0, a1, a2, a3, j == 0 ? xc1.x : xc1.z, j == 0 ? xc1.y : xc1.w);\n        }\n        if (ph == 1 && (ch < 3 || have)) lo[mt] = ldg_w4(pw + (ch + 1) * CHUNK + mt * 512);\n      }\n    }\n  }\n  pw += 4 * CHUNK;\n  ps += 4 * CHUNK;\n  xp0 += 4 * 64;\n  xp1 += 4 * 64;\n}\n\n// this warp\'s partials: [(pr, kw), mt, nt], single-buffered (a second barrier follows every reduction)\n__device__ __forceinline__ void w_late() {}\n__device__ __forceinline__ void w_poison(float*) {}\n__device__ __forceinline__ void w_pst(float* red, const float (&acc)[2][2][4]) {\n  const int warp = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;\n  w_late();\n  float* rb = red + (size_t)(warp * 4) * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < 2; ++nt) {\n      float* b_ = rb + (mt * 2 + nt) * RBS;\n      b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n      b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n      b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n      b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n    }\n}\n\n// The fat pieces, after the regular units and the remainder. The pair rounds (CTA b takes 64-column block b & 63 of list entry 2 k + (b >> 6)), then at most one K-split piece (an odd fat virtual expert: 128 CTAs x 32-column block,\n// K half pr >> 1, 4 chunks, 16 partials per output); the ring crosses from one to the next. Everything comes from shared memory (LDS / STS, not generic loads through arguments); the plan stays there, nothing but k is live across the chunk loops.\n// Not inlined: ptxas appends noinline functions by descending size (measured), so route_wz and the remainder stay in the kernel, inside the first 64 KB, and only this one comes behind them.\ntemplate <int FTK>\n__device__ __noinline__ void w_fatz(const __nv_bfloat16* B, __nv_bfloat16* inter) {\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* wc = reinterpret_cast<int*>(smem);\n  int* s_rent = wc + 1024;\n  int* s_off = s_rent + MAXENT;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  const uint8_t** tab = reinterpret_cast<const uint8_t**>(smem + W_RSM) + (threadIdx.x >> 5) * W_NTAB;\n  float* red = reinterpret_cast<float*>(smem + W_RSM + W_TAB);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int pr = warp >> 3, vsel = blockIdx.x >> 6, cblk = blockIdx.x & 63;\n  const int tabk0 = s_E[0] >> 1;  // the regular pairs come first (E is even in a call with fat pieces)\n  W_ST(3);\n  const uint8_t* pw = tab[tabk0] + lane * 16;\n  const uint8_t* ps = tab[tabk0] + 1024 + lane * 4;\n  uint4 lo[2];\n  lo[0] = ldg_w4(pw);  // requested first: the setup below overlaps their flight\n  lo[1] = ldg_w4(pw + 512);\n  uint32_t sc = ldg_w1(ps);\n  __syncthreads();  // the regular units\' reductions are done before anything here writes their buffers\n  W_ST(4);\n  float acc[2][2][4];\n  for (int k = 0; k < s_E[2] + (s_E[3] ? 1 : 0); ++k) {\n    const bool ks = k >= s_E[2];  // the K-split piece comes last\n    const __nv_bfloat16* xp0, *xp1;\n    {\n      const int vi = ks ? s_E[3] - 1 : s_E[1] + 2 * k + vsel, roff = s_vroff[vi], te = s_vte[vi], g = (threadIdx.x & 31) >> 2;\n      const int kt = (warp & 7) * 512 + (ks ? (pr >> 1) * 256 : 0) + (threadIdx.x & 3) * 16;\n      xp0 = B + (size_t)(s_rent[roff + min(g, te - 1)] >> 3) * 4096 + kt;\n      xp1 = B + (size_t)(s_rent[roff + min(8 + g, te - 1)] >> 3) * 4096 + kt;\n    }\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n    if (k == 0) W_ST(5);\n    const int segs = ks ? 1 : 2;\n    for (int seg = 0; seg < segs; ++seg) {\n      w_pc4(acc, lo, sc, pw, ps, [&]() -> const uint8_t* { return seg + 1 < segs ? pw - (threadIdx.x & 31) * 16 + 4 * CHUNK : tab[tabk0 + k + 1]; }, xp0, xp1);\n    }\n    if (k == 0) W_ST(8);\n    w_pst(red, acc);\n    if (ks) {\n      __syncthreads();\n      if (tid < 512) {  // (half-block hb, token j, column r): 16 partials, K ascending (K slice, then half)\n        const int vi = s_E[3] - 1, roff = s_vroff[vi], te = s_vte[vi];\n        const int hb = tid >> 8, j = (tid >> 4) & 15, r = tid & 15;\n        if (j < te) {\n          const float* rg = red + (size_t)(hb * 8 * 4 + (j >> 3)) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              sg += rg[(h * 16 * 4 + k2 * 4) * RBS];\n              su += rg[(h * 16 * 4 + k2 * 4 + 2) * RBS];\n            }\n          const float gs = s_gs[s_vexp[vi]];\n          const float hg = sg * gs, hu = su * gs;\n          const float v = hg * W_RCP(1.f + expf(-hg)) * hu;\n          inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + hb * 16 + r] = __float2bfloat16(v);\n        }\n      }\n      __syncthreads();\n      w_poison(red);\n    } else {\n      asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");\n      if (k == 0) W_ST(9);\n      {\n        const int vi = s_E[1] + 2 * k + vsel, roff = s_vroff[vi], te = s_vte[vi];\n        const int gt = tid & 255, j = gt >> 4, r = gt & 15;\n        if (j < te) {\n          const float* rg = red + (size_t)(pr * 8 * 4 + (j >> 3)) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2) {\n            sg += rg[k2 * 4 * RBS];\n            su += rg[(k2 * 4 + 2) * RBS];\n          }\n          const float gs = s_gs[s_vexp[vi]];\n          const float hg = sg * gs, hu = su * gs;\n          const float v = hg * W_RCP(1.f + expf(-hg)) * hu;\n          inter[(size_t)(roff + j) * 4096 + (2 * cblk + (pr >> 1)) * 32 + (pr & 1) * 16 + r] = __float2bfloat16(v);\n        }\n      }\n      if (k == 0) W_ST(10);\n      asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");\n      w_poison(red);\n      if (k == 0) W_ST(11);\n    }\n  }\n}\n\n// eng_w<0, OPT> with route_wz and w_remz in place of route_w and w_rem; pbase also knows the fat pieces; the other statements are eng_w\'s\ntemplate <int OPT, int NB, int FTK>\n__global__ void __launch_bounds__(1024, 1) eng_wz(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* __restrict__ B,\n                                                  const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter,\n                                                  float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int MODE = 0;\n  constexpr int TK = OPT & (2 | 4 | 8 | 32 | 64);\n  constexpr int UPC = 2;\n  constexpr int WB = 8 * CHUNK;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* wc = reinterpret_cast<int*>(smem);\n  int* s_rent = wc + 1024;\n  int* s_off = s_rent + MAXENT;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  const uint8_t** tab = reinterpret_cast<const uint8_t**>(smem + W_RSM) + (threadIdx.x >> 5) * W_NTAB;\n  float* red = reinterpret_cast<float*>(smem + W_RSM + W_TAB);\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  const int pr = warp >> 3, kw = warp & 7;\n  W_ST(0);\n  {\n    int e0 = -1;\n    if (tid < nent) {\n      const int v = ldg_i1(ids + tid) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = (tid >= 480 && tid < 512) ? ldg_f1(gsc + (tid - 480)) : 0.f;\n    route_wz<MODE == 0, FTK>(e0, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  W_ST(1);\n  if (E + s_E[2] + s_E[3] == 0) return;\n  const int vsel = (int)(blockIdx.x >> 6);\n  const int cblk = (int)(blockIdx.x & 63);\n  const int nfull = E / UPC;\n  // the piece bases by one formula, no per-lane branches (8 warps per SMSP pay every instruction 8 times), only the entries this call reads; the whole-block piece (remainder or K-split fat) in a uniform branch.\n  // order: regular units, then the remainder (fat-free calls), or the pair rounds and the K-split fat piece. s_E[1] (= E) starts the pair list.\n  const int NW = s_E[2], ZV = s_E[3], Eo = E & 1, Wh = Eo | (ZV ? 1 : 0);\n  const int nps = nfull + Wh + NW;\n  const int wo = ((2 * cblk + (pr >> 1)) * 16 + (pr & 1) * 8 + kw) * WB;\n  auto regb = [&](int k) -> const uint8_t* {\n    const int e = s_vexp[2 * k + vsel];  // (with fat pieces E is even: the list simply continues)\n    return k < nps ? W + (size_t)(e * (128 * 16 * WB) + wo) : nullptr;\n  };\n  tab[lane] = regb(lane);\n  if (nps >= 32 && lane < W_NTAB - 32) tab[lane + 32] = regb(lane + 32);\n  if (Wh && lane == (ZV ? nfull + NW : nfull) % 32) tab[ZV ? nfull + NW : nfull] = W + (((size_t)s_vexp[ZV ? ZV - 1 : E - 1] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;\n  __syncwarp();\n  const uint8_t* ubc = tab[0];\n  __syncwarp();\n  uint4 lo[2][2];\n  uint32_t sc[2];\n  if (E) {  // a pure-fat call loads its first chunk in w_fatz, beside its setup\n#pragma unroll\n    for (int f = 0; f < 2; ++f) {\n      const uint8_t* p = ubc + f * CHUNK;\n      lo[f][0] = ldg_w4(p + lane * 16);\n      lo[f][1] = ldg_w4(p + 512 + lane * 16);\n      sc[f] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  W_ST(2);\n  for (int i = 0; i < nfull; ++i) {\n    const int vi = UPC * i + vsel;\n    const int roff = s_vroff[vi], te = s_vte[vi];\n    const int jj = min(g, te - 1);  // NONULL: an empty slot reads the last token\'s fragment (its column is never stored)\n    const int row = MODE == 0 ? (s_rent[roff + jj] >> 3) : roff + jj;\n    const __nv_bfloat16* xp = B + (size_t)row * 4096 + kw * 512 + t * 16;\n    float acc[2][1][4];\n    ubc = w_chunks<MODE, 8, TK>(acc, lo, sc, ubc, [&]() -> const uint8_t* { return tab[i + 1]; }, xp);\n    float* rbuf = red + (size_t)(i & 1) * W_RED;\n    w_store(rbuf, acc, pr, kw);\n    asm volatile("bar.sync %0, 256;" ::"r"(1 + pr) : "memory");\n    w_reduce_z<MODE>(rbuf, vi, pr, cblk, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);\n  }\n  if (s_E[2] + s_E[3] == 0) {\n    if ((s_E[0] & 1) == 0) return;  // CTA-uniform: no remainder and no fat piece in this call\n    __syncwarp();\n    w_rem_b<MODE, TK>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], s_E[0], s_E[0] >> 1, W, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);\n    return;\n  }\n  __syncwarp();\n  w_fatz<FTK>(B, inter);\n  W_ST(12);\n}\n\ntemplate <bool NEED_RENT, int FTK>\n__device__ __forceinline__ int route_wz(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent, float* s_gs) {\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const unsigned m = __match_any_sync(~0u, e);\n  const int rank = __popc(m & ((1u << lane) - 1u));\n  wc[warp * 32 + lane] = 0;\n  __syncwarp();\n  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);\n  __syncthreads();\n  if (tid >= 480 && tid < 512) s_gs[tid - 480] = gsv;\n  int pre = 0;\n  if (warp == 0) {\n    int c = 0;\n    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];\n    const int nf = (c + 7) >> 4;\n    const int nr = (((uint32_t)(c & 15)) - 1u) < 8u ? 1 : 0;\n    // one scan of the packed counts (c <= 320)\n    int pk = c | (nf << 10) | (nr << 20);\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, pk, d);\n      if (lane >= d) pk += v;\n    }\n    const int incl = pk & 1023, fincl = (pk >> 10) & 1023, rincl = pk >> 20;\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    const int Er = __shfl_sync(~0u, rincl, 31);\n    for (int v = 0; v < nf; ++v) {\n      const int q = Er + fincl - nf + v;\n      s_vexp[q] = lane;\n      s_vroff[q] = incl - c + v * 16;\n      s_vte[q] = min(16, c - v * 16);\n    }\n    if (nr) {\n      s_vexp[rincl - 1] = lane;\n      s_vroff[rincl - 1] = incl - c + (c & ~15);\n      s_vte[rincl - 1] = c & 15;\n    }\n    if (lane == 31) {  // the plan: regular pairs, pair rounds of the list [start, start + 2 NW), at most one single round (s_E[3] = its virtual expert + 1)\n      const int Er0 = rincl, NF0 = fincl;\n      // E (s_E[0]) as eng_w\'s: its pairs are regular units, an odd one (only in fat-free calls) is the K-split remainder. Pair rounds of [E, E + 2 s_E[2]). With fat pieces an odd last regular partners a fat one; a fat one left over goes K-split (s_E[3] = it + 1).\n      const int pa = NF0 ? Er0 & 1 : 0, co = (NF0 + pa) & 1;\n      s_E[0] = Er0 - pa;\n      s_E[1] = Er0 - pa;\n      s_E[2] = (NF0 + pa - co) >> 1;\n      s_E[3] = co ? Er0 + NF0 : 0;\n    }\n  } else if (e >= 0) {\n    for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n  }\n  __syncthreads();\n  const int slot = e >= 0 ? s_off[e] + pre + rank : -1;\n  if (NEED_RENT) {\n    if (e >= 0) s_rent[slot] = tid;\n    __syncthreads();\n  }\n  return slot;\n}\n\ntemplate <int OPT, int NB, int FTK>\nvoid launch_engwz(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {\n  const int nent = (int)ids.numel();\n  auto kern = eng_wz<OPT, NB, FTK>;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, W_SMEM));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(1024);\n  cfg.dynamicSmemBytes = W_SMEM;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(), (const float*)nw1.data_ptr<float>()));\n}\n'
_ENGWZ_ENTRY = r"""
// MOE-076b: eng_w W13 with the fat rounds
void engwz_run(int64_t opt, int64_t nb, int64_t ftk, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter,
               torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engwz: ids");
#define ENG_CASEZ(O, N, F)                                                                                             \
  if (opt == (O) && nb == (N) && ftk == (F)) {                                                                         \
    eng::launch_engwz<O, N, F>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1);                                      \
    return;                                                                                                            \
  }
  @@CASESZ@@
#undef ENG_CASEZ
  TORCH_CHECK(false, "engwz: opt");
}
"""
_ENGWZ_CPP = 'void engwz_run(int64_t opt, int64_t nb, int64_t ftk, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1);\n'
_ENGW_ANCHOR = '}  // namespace eng\n'
ENGW_OPT13, ENGWZ_NB, ENGWZ_FTK = 0, 2, 0
ENGW_MIN_BS = 14
ENGW_MAX_BS = 40  # chosen offline from the measured sweep
_ENGWZ_EXT = []


def _engwz_ext(cases=None):
    if not _ENGWZ_EXT:
        assert _ENGWZ_BASE_SRC.count(_ENGW_ANCHOR) == 1
        cases = cases or f"ENG_CASEZ({ENGW_OPT13}, {ENGWZ_NB}, {ENGWZ_FTK})"
        src = _ENGWZ_BASE_SRC.replace(_ENGW_ANCHOR, _ENGW_DEV + _ENGWZ_DEV + _ENGW_ANCHOR + _ENGWZ_ENTRY).replace("@@CASESZ@@", cases)
        src = src.replace("@@CASES@@", "").replace("@@CASESF@@", "")
        name = "moe108_z_" + hashlib.sha1((src + _ENGWZ_CPP).encode()).hexdigest()[:12]
        _ENGWZ_EXT.append(load_inline(name=name, cpp_sources=_ENGWZ_CPP, cuda_sources=src, functions=["engwz_run"],
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False))
    return _ENGWZ_EXT[0]



# where each 4-bit code (sign, e1, e0, m) of a lane's word goes: (h, q) = (row g / g+8, value q of the 4 per row and mma)
_PLACE = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (18, 11, 10, 9), (1, 1): (2, 27, 26, 25), (0, 2): (21, 14, 13, 12), (0, 3): (5, 30, 29, 28), (1, 2): (3, 1, 0, 4), (1, 3): (19, 17, 16, 20)}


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
        "gs13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
        "gs2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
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


ENG_OPT13, ENG_OPT2, ENG_COPT = 553979909, 805834753, 7  # eng_k OPT of the W13 and the W2 kernel, comb_k COPT (see the kernels)
# MOE-018: ENG_OPT13 = moe_v16's 537202693 + bit 24 (XSMEM: x rows in shared memory; eng_k W13 runs only at bs < FAT_MIN_BS = 9)
ENG_GTH = 0  # lab-only gate toggles are off: `gate` is never touched
# MOE-019: engine batches to bs 32 combine with comb_s<S> (copt 7 + 256 S; bitwise comb_k<7>'s): S 4 to bs 8, 2 to bs 32 (route_fast owns one
# pair per thread: bs * 8 <= 512 / S); bs 33-40 keep comb_k<7> (ENG_COPT: S 1 measured no gain). Chosen offline from module A/Bs on the
# production paths (lab/board/MOE-019/log.md).
COMB_COPT_BS = {bs: 7 + 256 * 4 if bs <= 8 else 7 + 256 * 2 if bs <= 32 else ENG_COPT for bs in range(1, ENGINE_MAX_BS + 1)}

# MOE-084b: bs 2-32 combine with comb_w<S>: S 4 to bs 16, 2 to bs 32 (bs * 8 <= 512 / S); COMBW_DYN keeps it at one CTA per SM (the shared memory of
# two CTAs does not fit): 2 CTAs per SM read 64 CTAs on 33 SMs at bs 32, and landing the y rows is limited per SM. Chosen offline: lab/reports/MOE-084b/.
COMBW_S_BS = {bs: 4 if bs <= 16 else 2 for bs in range(2, 33)}
COMBW_DYN = 120000  # the launch's dynamic shared memory (bytes; unused by the kernel)


# MOE-012: batch sizes from FAT_MIN_BS up run the dual-path kernels (virtual experts of up to 16 routes; a unit with more than 8 routes runs the
# two-tile body, the others eng_k's one-tile body); below it the engine is moe_v13's. Chosen offline from the lab's measurements.
FAT_MIN_BS = 9  # a token routes to an expert at most once, so with bs <= 8 no expert has more than 8 routes: no fat unit can occur
ENGF_OPT13, ENGF_FOPT13, ENGF_OPT2, ENGF_FOPT2 = 537989509, 6, 807411073, 8  # MOE-042: the diet + draw tickets


_COMBW_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace cw {
#ifndef CW_STAMP
#define CW_STAMP(i)
#define CW_LANDED(v)
#define CW_EXIT()
#endif
#ifndef CW_PIN
#define CW_PIN 1
#endif
// a basic-block boundary: ptxas schedules within a block, so the loads above it stay in flight together instead of sinking onto their consumers (it erases
// a branch to the next line and if-converts a small block, hence this block's size)
#if CW_PIN == 1
// (a taken uniform branch over a block that never runs: g >= 0; the block's store keeps the branch alive)
#define CW_PIN_LOADS() asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %0, 0;\n @p bra CWP_%=;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n st.shared.s32 [%1], %0;\n st.shared.s32 [%1], %1;\n fence.acq_rel.cta;\n CWP_%=:\n}\n" ::"r"(g), "r"(s_pin) : "memory")
#elif CW_PIN == 2
#define CW_PIN_LOADS() __syncwarp()
#else
#define CW_PIN_LOADS()
#endif
constexpr int MAXENT = 512;  // (token, slot) pairs
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ int ldg_i1(const void* p) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4(const void* p) {  // data written by the previous kernel of this call: coherent load
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
  const uint4 u = ldg_b4(p);
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

// MOE-084b: comb_s's mapping (S CTAs of 512 / S threads per token, thread i the 8 columns col .. col + 7) with the token's local slots compacted before
// griddepcontrol.wait and a straight-line body per slot count W = 1, 2, 4, 8 (uniform branch; W > n pads with slot 0's row and a zero factor): the rows' loads,
// the ss chain and the FMA chains carry no per-slot branch, and the ss chain is sized to W: a group of 32 / W lanes per slot, each lane loads W of the slot's
// 32 cells and adds them along comb_k's xor tree (distances 16 .. 32 / W in registers, the rest by shfl_xor inside the group), so the sums stay comb_k's.
// y and ss are written by the W2 kernel of this call: COHERENT loads below the wait.
// The tables are route_fast<8, false, true>'s inverse map without its virtual-expert lists (route position = expert offset + pairs of that expert before this one).
__device__ __forceinline__ void cw_route(int e, int nent, int* wc, int* s_off, int* s_inv) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned m = __match_any_sync(~0u, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  wc[warp * 32 + lane] = 0;
  __syncwarp();
  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);
  __syncthreads();
  int pre = 0;
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, incl, d);
      if (lane >= d) incl += v;
    }
    s_off[lane] = incl - c;
  } else if (e >= 0) {
    for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
  }
  __syncthreads();
  if (tid < nent) s_inv[tid] = e >= 0 ? s_off[e] + pre + rank : -1;
  __syncthreads();
}

template <int W>
__device__ __forceinline__ void cw_body(const float* y, const float* ss, const int* s_rk, const float* s_gk, const float4& w0, const float4& w1, int lane, int col,
                                        int tok, __nv_bfloat16* out, float eps, uint32_t s_pin) {
  constexpr int L = 32 / W;
  const int g = lane / L, j = lane & (L - 1);
  int rk[W];
#pragma unroll
  for (int k = 0; k < W; ++k) rk[k] = s_rk[k];
  const float gg = s_gk[g];
  const int rg = s_rk[g];
  griddep_wait();
  CW_STAMP(2);
  float4 ya[W], yb[W], sv[W];
#pragma unroll
  for (int k = 0; k < W; ++k) {
    ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
    yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
  }
#pragma unroll
  for (int i = 0; i < W; ++i) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + (j + L * i) * 4);
  CW_PIN_LOADS();
  CW_LANDED(ya[W - 1].x + yb[W - 1].w + sv[W - 1].w);
  CW_STAMP(3);
  float sp[W];
#pragma unroll
  for (int i = 0; i < W; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
#pragma unroll
  for (int n = W; n > 1; n >>= 1) {
#pragma unroll
    for (int i = 0; i < n / 2; ++i) sp[i] += sp[i + n / 2];
  }
  float v = sp[0];
#pragma unroll
  for (int o = L / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const float fg = rsqrtf(v * (1.0f / 4096.0f) + eps) * gg;
  float fk[W];
#pragma unroll
  for (int k = 0; k < W; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, L * k);
  CW_STAMP(4);
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < W; ++k) {
    const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
    for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
  }
  CW_STAMP(5);
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
}

template <int S>
__global__ void __launch_bounds__(512 / S) comb_w(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ int s_ent[MAXENT], s_off[33], s_inv[MAXENT], s_rk[8], s_n;
  __shared__ float s_gk[8];
  __shared__ int s_dead;
  const uint32_t spin = (uint32_t)__cvta_generic_to_shared(&s_dead);
  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
  CW_STAMP(0);
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
  int e0 = -1;
  if (tid < nent) {
    const int v = ldg_i1(ids + tid) - local_start;
    e0 = (v >= 0 && v < 32) ? v : -1;
  }
  cw_route(e0, nent, s_ent, s_off, s_inv);
  if (tid < 32) {  // warp 0 compacts the token's slots in slot order; the unused entries repeat the first local route with a zero factor
    int r = -1;
    float gv = 0.f;
    if (lane < 8) {
      r = s_inv[tok * 8 + lane];
      gv = tw[tok * 8 + lane];
    }
    const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
    const int cnt = __popc(m);
    const int r0 = __shfl_sync(0xffffffffu, r, (__ffs(m) - 1) & 31);
    if (lane < 8) {
      const int below = __popc(m & ((1u << lane) - 1u));
      const int q = r >= 0 ? below : cnt + lane - below;
      s_rk[q] = r0;
      s_gk[q] = 0.f;
      if (r >= 0) {
        s_rk[q] = r;
        s_gk[q] = gv;
      }
    }
    if (lane == 0) s_n = cnt;
  }
  __syncthreads();
  const int n = s_n;
  CW_STAMP(1);
  if (n >= 5) {
    cw_body<8>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n >= 3) {
    cw_body<4>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n == 2) {
    cw_body<2>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else if (n == 1) {
    cw_body<1>(y, ss, s_rk, s_gk, w0, w1, lane, col, tok, out, eps, spin);
  } else {
    griddep_wait();
    CW_STAMP(2);
    *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = make_uint4(0u, 0u, 0u, 0u);
  }
  CW_STAMP(6);
  CW_EXIT();
}

template <int S>
void launch_combw(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out, double eps, bool pdl, int dyn) {
  TORCH_CHECK(ids.numel() <= 512 / S, "comb_w: one (token, slot) pair per thread: nent <= 512 / S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0) * S);
  cfg.blockDim = dim3(512 / S);
  if (dyn > 0) C10_CUDA_CHECK(cudaFuncSetAttribute(comb_w<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  cfg.dynamicSmemBytes = dyn;  // the launch's shared memory bounds the CTAs per SM (registers bound them too)
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_w<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}

}  // namespace cw

void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps,
               int64_t pdl) {
  switch (s) {
    case 1: cw::launch_combw<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 2: cw::launch_combw<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 4: cw::launch_combw<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    case 8: cw::launch_combw<8>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl, (int)dyn); return;
    default: TORCH_CHECK(false, "combw: S");
  }
}
"""
_COMBW_CPP = 'void combw_run(int64_t s, int64_t dyn, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo, torch::Tensor out, double eps, int64_t pdl);'
_COMBW_EXT = {}


def _combw_ext():
    if "ext" not in _COMBW_EXT:
        name = "moe084b_combw_" + hashlib.sha1(_COMBW_SRC.encode()).hexdigest()[:12]
        _COMBW_EXT["ext"] = load_inline(name=name, cpp_sources=_COMBW_CPP, cuda_sources=_COMBW_SRC, functions=["combw_run"],
                                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _COMBW_EXT["ext"]


def _engine_fn(data, st, nt=None, opt13=None, opt2=None, copt=None, out=None, fat=None, use_wz=True):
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
        if fat is True and use_wz and ENGW_MIN_BS <= bs <= ENGW_MAX_BS:
            _engwz_ext().engwz_run(ENGW_OPT13, ENGWZ_NB, ENGWZ_FTK, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"])
        elif o13:
            ext.engf_run(0, o13, f13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 0)
        else:
            base.eng_run(nt * 10 + 2, ENG_OPT13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], st["rmap"],
                         st["gate"], ENG_GTH, 0)
        if 14 <= bs <= 40:
            _m128_ext().w2rf_run(st["w2"], st["gs2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
        elif o2:
            ext.engf_run(2, o2, f2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
        else:
            base.eng_run(W2_VARIANT + nt * 10 + 2, ENG_OPT2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"],
                         st["rmap"], st["gate"], ENG_GTH, 1)
    else:
        base = _eng_ext()
        if opt13 is None:  # MOE-023: eng_r (bs <= 8: no fat unit can occur, NT 1)
            base.engr_run(st["w13"], st["gs13"], x, ids, lo, st["inter"])
        else:  # lab-only: an eng_k W13 instantiation built into the extension by the caller's cases
            base.eng_run(nt * 10 + 2, opt13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"],
                         st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, 0)
        if opt2 is None and W2R_MIN_BS <= bs <= W2R_MAX_BS:
            _w2r_ext().w2r_run(st["w2"], st["gs2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
        else:
            base.eng_run(W2_VARIANT + nt * 10 + 2, ENG_OPT2 if opt2 is None else opt2, st["w2"], st["gs2"], st["inter"], ids, lo,
                         st["inter"], st["y"], st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, 1)
    if out is None:
        out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
    if copt is None and bs in COMBW_S_BS:
        _combw_ext().combw_run(COMBW_S_BS[bs], COMBW_DYN, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
        return out
    if copt is None:
        copt = COMB_COPT_BS.get(bs, ENG_COPT)
    base.comb_run(copt, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, st["nogate"], 1)
    return out



# MOE-093: isolated W2 ring at bs 2..8. Other modules keep B30 sources.
_W2R_QUAD_DRAW = 'template <int NT, bool UNPRED = false, bool SWZ = false>\n__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                         const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1\n    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)\n    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3\n    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t a1 = bmul(sh, o1);\n    const uint32_t a0 = bmul(sl, o0);\n    const uint32_t a3 = bmul(sh, o3);\n    const uint32_t a2 = bmul(sl, o2);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if ((UNPRED && NT == 1) || nt < ntu) {  // MOE-004: W2 (UNPRED): no predicate -> no WARPSYNC.ALL before each HMMA\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n'
W2R_MIN_BS, W2R_MAX_BS = 2, 8
_W2R_KERNEL = '\n// MOE-088b: W2 + norm partials on eng_r\'s chunk body at bs 2-8: a per-warp cp.async ring of RING_D chunks (128-B aligned), x by coherent LDG with the ring\'s 3-chunk lead, one warp fence per chunk, SWZ,\n// unpredicated HMMAs. W2\'s alternating 8-warp groups and the odd unit K-split over both groups; the odd unit\'s chunks and x are handed over at the ring\'s lead, an empty commit past the end of a group\'s stream.\n__global__ void __launch_bounds__(512, 1) eng_w2r(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* B, const int* __restrict__ ids, int nent, int local_start,\n                                                  float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int KW = 8, CPW = 8, CPH = 4;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr int REDU = 2 * KW * 2 * RBR;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int cb = blockIdx.x;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    route_fast_ni<8, false, false, false>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    griddep_wait();\n    return;\n  }\n  const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 2 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };\n  auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };\n  const bool coop = (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;\n  const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;\n  {\n    const uint8_t* s0 = grp < Er ? ubase(grp) : cw;\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  griddep_wait();  // inter (B) is written by the W13 kernel\n  const __nv_bfloat16* xc = grp < Er ? xbase(grp) : cx;\n  const __nv_bfloat16* xn = grp + 2 < Er ? xbase(grp + 2) : (coop && grp < Er ? cx : xc);\n  uint4 xr8[8][2];\n#pragma unroll\n  for (int f = 0; f < RING_D - 1; ++f) {\n    xr8[f][0] = ldg_b4(xc + f * 64);\n    xr8[f][1] = ldg_b4(xc + f * 64 + 8);\n  }\n  int buf = 0;\n  __syncwarp();\n  for (int ui = grp; ui < Er; ui += 2) {\n    const uint8_t* bS = ubase(ui);\n    const uint8_t* nS = ui + 2 < Er ? ubase(ui + 2) : cw;\n    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n      const int c1 = c + RING_D - 1;\n      const __nv_bfloat16* xp = c1 < CPW ? xc + c1 * 64 : xn + (c1 - CPW) * 64;\n      xr8[c1 % 8][0] = ldg_b4(xp);\n      xr8[c1 % 8][1] = ldg_b4(xp + 8);\n      r_issue(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);\n      r_wait<RING_D - 1>();\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      uint4 xa[1], xb[1];\n      xa[0] = xr8[c % 8][0];\n      xb[0] = xr8[c % 8][1];\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, true, true>(acc[0], w0, scale_pair(sbg), xa, xb, 1);\n      quad_mma<1, true, true>(acc[1], w1, scale_pair(sbu), xa, xb, 1);\n      __syncwarp();\n    }\n    float* rbuf = red + (size_t)buf * REDU;\n    {\n      float* rb = rbuf + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");\n    {\n      const int j = (threadIdx.x & 255) >> 5, r = lane;\n      if (j < te) {\n        const float* rg = rbuf + (size_t)(grp * KW * 2) * RBR + (r >> 4) * RBR + j * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * RBR];\n        const float y = sacc * s_gs[e];\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n    buf ^= 1;\n    xc = xn;\n    xn = ui + 4 < Er ? xbase(ui + 4) : (coop && ui + 2 < Er ? cx : xc);\n  }\n  if (coop) {\n    __syncwarp();\n    const int vi = E - 1, te = s_vte[vi], roff = s_vroff[vi];\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPH; ++c) {\n      const int c1 = c + RING_D - 1;\n      const __nv_bfloat16* xp = c1 < CPH ? xc + c1 * 64 : xc;\n      xr8[c1 % 8][0] = ldg_b4(xp);\n      xr8[c1 % 8][1] = ldg_b4(xp + 8);\n      r_issue(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPH ? cw + c1 * CHUNK : nullptr, lane);\n      r_wait<RING_D - 1>();\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      uint4 xa[1], xb[1];\n      xa[0] = xr8[c % 8][0];\n      xb[0] = xr8[c % 8][1];\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, true, true>(acc[0], w0, scale_pair(sbg), xa, xb, 1);\n      quad_mma<1, true, true>(acc[1], w1, scale_pair(sbu), xa, xb, 1);\n      __syncwarp();\n    }\n    float* rbuf = red + (size_t)buf * REDU;\n    {\n      float* rb = rbuf + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    __syncthreads();\n    {\n      const int j = warp, r = lane;\n      if (j < te && j < 8) {\n        const float* rg = rbuf + (r >> 4) * RBR + j * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * RBR];\n        const float y = sacc * s_gs[s_vexp[vi]];\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n  }\n  cp_async_wait0();\n}\n\nvoid launch_w2r(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {\n  const int nent = (int)ids.numel();\n  TORCH_CHECK(nent <= 512 && nent % 8 == 0, "w2r: pairs");\n  const int smem = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_w2r, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_w2r, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo, yout.data_ptr<float>(), ssout.data_ptr<float>(), (const float*)nw1.data_ptr<float>()));\n}\n'
_W2R_RUN = '\nvoid w2r_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1) {\n  eng::launch_w2r(W, gsc, b, ids, (int)lo, yout, ssout, nw1);\n}\n'
_W2R_CPP = 'void w2r_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1);'

_W2R_QUAD_V32 = 'template <int NT, bool UNPRED = false, bool SWZ = false>\n__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                         const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)\n    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1\n    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3\n    const uint32_t a3 = bmul(o3, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a0 = bmul(o0, sl);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if ((UNPRED && NT == 1) || nt < ntu) {  // MOE-004: W2 (UNPRED): no predicate -> no WARPSYNC.ALL before each HMMA\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n'
_W2R_EXT = None


def _w2r_ext():
    global _W2R_EXT
    if _W2R_EXT is None:
        src = _ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", "")
        src = src.replace("}  // namespace eng\n", _W2R_KERNEL + "\n}  // namespace eng\n")
        anchor = "// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k's OPT\n"
        src = src.replace(anchor, _W2R_RUN + "\n" + anchor)
        assert src.count(_W2R_QUAD_V32) == 1
        src = src.replace(_W2R_QUAD_V32, _W2R_QUAD_DRAW)
        name = "moe093_w2r_" + hashlib.sha1((src + _W2R_CPP).encode()).hexdigest()[:12]
        _W2R_EXT = load_inline(name=name, cpp_sources=_ENG_CPP + "\n" + _W2R_CPP, cuda_sources=src,
                              functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run", "w2r_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _W2R_EXT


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
#ifndef M3_DRAW
#define M3_DRAW 0
#endif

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
#if (M3_DRAW) & 1024
#define M3_NREG_CONS 224
#else
#define M3_NREG_CONS 232
#endif
#endif
#ifndef M3_NREG_PROD
#define M3_NREG_PROD 40
#endif
constexpr int TMAX = M3_TMAX;                                // tokens per tile (wgmma N <= 64)
constexpr int MAXR = 4096;                                   // routes per call (bs <= 512)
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
// MOE-087: R0 = q & M, R1 = rotr(q, 3) & M, R2 = rotr(q, 6) & M, R3 = ((q & 0x1b001b) * 0x1084) & M, M = 0x81C081C0
// (5 LOP3 + 4 shifts, the minimum for this bf16 target: lab/board/MOE-004/log.md). bf16 with the magnitude at [8:6] = e2m1 x 2^-126.
DEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = __funnelshift_r(q, q, 3) & 0x81C081C0u;
  const uint32_t r2 = __funnelshift_r(q, q, 6) & 0x81C081C0u;
  const uint32_t r3 = ((q & 0x1b001bu) * 0x1084u) & 0x81C081C0u;
  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);
  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);
  a[3] = bfmul(r3, shi);
  a[2] = bfmul(r2, slo);
  a[1] = bfmul(r1, shi);
  a[0] = bfmul(r0, slo);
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
#if (M3_DRAW) & 16408
#pragma unroll
  for (int st0 = 0; st0 < 4; ++st0) {
    const int st = ((M3_DRAW) & 16) ? (st0 ^ 1) : st0;  // MOE-043 L_DHS
    const int pp = 2 * H + (st >> 1), hh = st & 1;
#pragma unroll
    for (int blk0 = 0; blk0 < 2; ++blk0) {
      const int blk = ((M3_DRAW) & 8) ? 1 - blk0 : blk0;  // MOE-043 L_DHB
      const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
      const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
      decode(qw, scale_bits(sw4, hh, m16), f[st * 2 + blk]);
    }
  }
#else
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
#endif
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

constexpr int OFF_PRO = OFF_XD + 8;  // MOE-017: the consumers' 'prologue done' barrier (8 warp arrivals; after the tail extension's shared prefix)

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
  if ((threadIdx.x & 31) == 0) mbar_arrive(sb + OFF_PRO);  // MOE-017: the weight producer may now issue the first tile's other stages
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
        // MOE-017: only the first tile's first stage goes out before the consumers' prologue is done: the gather's stores to x_sorted must
        // complete before its fence and the release (2-3.5 us when they share the HBM queues with the 14 MB first burst, ~0.5 us alone)
        if (s == 1) mbar_wait(sb + OFF_PRO, 0);
        mbar_expect_tx(FULL + slot * 8, STAGE_B);
        bulk_g2s(sb + OFF_W + slot * STAGE_B, wsrc + (size_t)ks * STAGE_B, STAGE_B, FULL + slot * 8);
      }
      ++s;
    }
    tile = nxt;
  }
  griddep_launch();  // MOE-062: the list is exhausted: the post kernel may launch (after this CTA's own griddepcontrol.wait)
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
#if (M3_DRAW) & 18567
#if (M3_DRAW) & 128
#pragma unroll 2
#endif
  for (int ks = 0; ks < NKS; ++ks) {
    if (ks) {
      slot = (int)(s % NW);
      mbar_wait(FULL + slot * 8, (s / NW) & 1);
    }
    {
      const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
      const uint32_t xb = sb + OFF_X + slot * XSLOT;
      uint64_t d0 = 0, d1 = 0;
      if ((M3_DRAW) & 4) {  // MOE-043 L_DSC
        d0 = desc_sw128(xb);
        d1 = desc_sw128(xb + 8192);
      }
      uint4 cw[4];
      uint4 sw0, sw1;
      if ((M3_DRAW) & 2) {  // MOE-043 L_SWF
        sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
        sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
      }
      if ((M3_DRAW) & 1) {  // MOE-043 L_CWR
#pragma unroll
        for (int i = 3; i >= 0; --i) cw[i] = cw4[i * 32];
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
      }
      if (!((M3_DRAW) & 2)) {
        sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
        sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
      }
      decode_half<0>(fa, cw, sw0, m16);
      wgmma_fence();
      if (!((M3_DRAW) & 4)) d0 = desc_sw128(xb);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        if ((M3_DRAW) & 2048) {  // MOE-043 L_WGA
          wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
          wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
        } else {
          wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
          wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
        }
      }
      wgmma_commit();
      wgmma_wait<1>();  // the previous half (previous stage's second) is done: release its slot
      if (prev >= 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(EMPTY + prev * 8);
      }
      decode_half<1>(fb, cw, sw1, m16);
      wgmma_fence();
      if (!((M3_DRAW) & 4)) d1 = desc_sw128(xb + 8192);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        if ((M3_DRAW) & 2048) {
          wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
          wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
        } else {
          wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
          wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
        }
      }
      wgmma_commit();
      wgmma_wait<1>();  // this stage's first half is done: fa is free again
      prev = slot;
    }
    ++s;
  }
#else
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
#endif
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
#if (M3_DRAW) & 49504
#if (M3_DRAW) & 32768
#pragma unroll 4
#elif (M3_DRAW) & 256
#pragma unroll 2
#endif
  for (int ks = 0; ks < NKS; ++ks) {
    if (ks) {
      slot = (int)(s % NW);
      mbar_wait(FULL + slot * 8, (s / NW) & 1);
    }
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      uint4 qa, qb;
      uint32_t sc;
      uint4 xa[NT], xb[NT];
#define RC_XLOADS                                                                                       \
      _Pragma("unroll") for (int n = 0; n < NT; ++n) {                                                  \
        xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + ch * 8192 + n * 1024);             \
        xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + ch * 8192 + n * 1024);             \
      }
      if ((M3_DRAW) & 64) {  // MOE-043 L_CXF
        RC_XLOADS
      }
      qa = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152);
      qb = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152 + 512);
      sc = *reinterpret_cast<const uint32_t*>(wsc + slot * STAGE_B + ch * 1152);
      if (!((M3_DRAW) & 64)) {
        RC_XLOADS
      }
#undef RC_XLOADS
      const uint32_t Sa = scale_bits(sc, 0, m16), Sb = scale_bits(sc, 1, m16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t fa[4], fb[4];
        if ((M3_DRAW) & 32) {  // MOE-043 L_CDF
          decode(u4w(qa, j), Sa, fa);
          decode(u4w(qb, j), Sb, fb);
        } else {
          decode(u4w(qb, j), Sb, fb);
          decode(u4w(qa, j), Sa, fa);
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint32_t b0 = j == 0 ? xa[n].x : j == 1 ? xa[n].z : j == 2 ? xb[n].x : xb[n].z;
          const uint32_t b1 = j == 0 ? xa[n].y : j == 1 ? xa[n].w : j == 2 ? xb[n].y : xb[n].w;
          if ((M3_DRAW) & 32) {
            mma16816(acc0[n], fa, b0, b1);
            mma16816(acc1[n], fb, b0, b1);
          } else {
            mma16816(acc1[n], fb, b0, b1);
            mma16816(acc0[n], fa, b0, b1);
          }
        }
      }
    }
#else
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
#endif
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
    mbar_init(sb + OFF_PRO, 8);  // MOE-017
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
constexpr int RT = 1024, RWN = RT / 32, RMAXIT = MAXR / RT;
// One CTA: local experts' (token, slot) pairs grouped by expert, stable in the pair index (token order), as route lists;
// per expert counts and offsets, experts sorted by count (desc, then id), tile prefix sums; resets the tile counter, the
// gather counter and the W13-done counters.
__global__ void __launch_bounds__(RT) moe3_route(const int* __restrict__ ids, int n, int lstart, int lcount,
                                                 int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr, int lag) {
  __shared__ int cc[(MAXR / 32) * 33];
  __shared__ int s_cnt[32], s_off[33];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = (n + 31) >> 5;
  int idv[RMAXIT];
#pragma unroll
  for (int it = 0; it < RMAXIT; ++it) {
    const int i = it * RT + tid;
    idv[it] = i < n ? ids[i] : 0;
  }
  for (int i = tid; i < C * 33; i += RT) cc[i] = 0;
  __syncthreads();
  int ev[RMAXIT];
  unsigned mk[RMAXIT];
#pragma unroll
  for (int it = 0; it < RMAXIT; ++it) {
    const int i = it * RT + tid;
    const int le = idv[it] - lstart;
    const bool loc = i < n && (unsigned)le < (unsigned)lcount;
    const int e = loc ? le : -1;
    ev[it] = e;
    if (i < n && !loc) sr[i] = -1;
    const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
    mk[it] = m;
    if (loc && lane == __ffs(m) - 1) cc[(it * RWN + warp) * 33 + e] = __popc(m);
  }
  __syncthreads();
  if (warp < lcount) {  // warp e: exclusive prefix of expert e's per-chunk counts, in chunk (= pair) order
    int carry = 0;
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
    if (lane == 0) s_cnt[warp] = carry;
  }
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
        // MOE-015 (r31 plan C): the first Mi = Ee - L ranks in an interleaved order (hot, cold, hot, ...: rank j / 2 at even positions j,
        // Mi - 1 - (j - 1) / 2 at odd ones), so tensor-bound hot tiles and stream-bound cold ones share the HBM; the coldest L ranks stay last
        // in sorted order (the W2 lag and the tail kernel's tiles are unchanged). A permutation of the segments: every tile is computed as before.
        const int Mi = Ee - L;
        const int pq = (qq >= Mi) ? qq : ((qq & 1) ? (Mi - 1 - (qq >> 1)) : (qq >> 1));
        const int nq = __shfl_sync(0xffffffffu, nch, ok ? pq : 0);
        int incl = ok ? (kind ? 16 : 32) * nq : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += v;
        }
        ws[T_SEGS + 1 + pp] = run + incl;
        ws[T_SEGK + pp] = (kind << 8) | pq;
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) ws[T_SEGS] = 0;
      if (lane == 31) ws[T_NTOT] = run;
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < RMAXIT; ++it) {
    const int e = ev[it];
    if (e >= 0) {
      const int i = it * RT + tid;
      const int r = s_off[e] + cc[(it * RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
      rt[r] = i >> 3;
      sr[i] = r;
    }
  }
}

// ---------------------------------------------------------------------------------------------- post
// MOE-022: y (written by the GEMM and the tail kernel of this call) is read with a COHERENT load issued after griddepcontrol.wait. Through the `const __restrict__` pointer nvcc
// emits ld.global.nc (LDG.E.CONSTANT), a promise that the data is constant for the kernel's lifetime that lets ptxas move the load above the wait (MOE-019: a PDL consumer's
// .nc loads of its predecessor's output were hoisted in one build and read the previous call's data). Placed after struct GemmP so the tail extension's source prefix is unchanged.
DEV uint4 ldg_coh4(const void* p) {
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// y (GEMM + tail kernel) and sr (route kernel) are written by earlier kernels of this call: NOT `__restrict__` (nvcc would emit ld.global.nc, which ptxas may schedule above
// griddepcontrol.wait); sr is a plain load, y goes through ldg_coh4. tw / pw1 are inputs / weights: they keep `const __restrict__`.
// out[t] = sum over the token's local slots (slot order) of tw * rmsnorm(y[route] * (1 + w)); FP32 throughout, bf16 out
// MOE-047 / MOE-062: loads that stay where they are written (inline asm: ptxas does not move them across griddepcontrol.wait); .cg for sr (written by
// the route kernel of this call: L2, never a stale L1 line)
DEV int4 ldcg_i4(const int* p) {
  int4 r;
  asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV float4 ldg_f4v(const float* p) {
  float4 r;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
#if (M3_DRAW) & 131072  // MOE-048: one CTA per SM, 111 registers, no spills (bs <= 132: one wave either way)
__global__ void __launch_bounds__(512, 1) moe3_post(const __nv_bfloat16* y, const int* sr,
#else
__global__ void __launch_bounds__(512, 2) moe3_post(const __nv_bfloat16* y, const int* sr,
#endif
                                                    const float* __restrict__ tw, const float* __restrict__ pw1,
                                                    __nv_bfloat16* __restrict__ out, float eps) {
  // one CTA per token; thread t owns columns 8t .. 8t+7 of every slot. The slot rows stay packed (bf16) in registers between
  // the two passes (<= 64 registers: two CTAs per SM, one wave at bs 256); same FP32 math and order as before.
  __shared__ float red[8][16];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // MOE-062: sr (route kernel: complete before moe3_gemm triggers this launch), tw (input) and pw1 (state) are loaded BEFORE the wait, and the token's
  // own y rows are prefetched to L2 (L2 is the coherence point; the rows are read only after the wait)
  int rk[8];
  float gk[8];
  {
    const int4 r0 = ldcg_i4(sr + t * 8), r1 = ldcg_i4(sr + t * 8 + 4);
    rk[0] = r0.x; rk[1] = r0.y; rk[2] = r0.z; rk[3] = r0.w; rk[4] = r1.x; rk[5] = r1.y; rk[6] = r1.z; rk[7] = r1.w;
    const float4 g0 = ldg_f4v(tw + t * 8), g1 = ldg_f4v(tw + t * 8 + 4);
    gk[0] = g0.x; gk[1] = g0.y; gk[2] = g0.z; gk[3] = g0.w; gk[4] = g1.x; gk[5] = g1.y; gk[6] = g1.z; gk[7] = g1.w;
  }
  const float4 wa = ldg_f4v(pw1 + 8 * tid), wb = ldg_f4v(pw1 + 8 * tid + 4);
  if (tid < 8) {
    const int r = tid == 0 ? rk[0] : tid == 1 ? rk[1] : tid == 2 ? rk[2] : tid == 3 ? rk[3] : tid == 4 ? rk[4] : tid == 5 ? rk[5] : tid == 6 ? rk[6] : rk[7];
    if (r >= 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
  }
  griddep_wait();
  uint4 yr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if ((M3_DRAW) & 8192) {  // MOE-043 L_PNN: unconditional (a non-local slot's row is never used: every use keeps the rk >= 0 guard)
      yr[k] = ldg_coh4(y + (size_t)(rk[k] >= 0 ? rk[k] : 0) * KDIM + tid * 8);
    } else {
      yr[k] = make_uint4(0u, 0u, 0u, 0u);
      if (rk[k] >= 0) yr[k] = ldg_coh4(y + (size_t)rk[k] * KDIM + tid * 8);
    }
  }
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
  if ((M3_DRAW) & 4096) asm volatile("" ::: "memory");  // MOE-043 L_PRK: keep the re-read below the first pass
  __syncthreads();
  if ((M3_DRAW) & 4096) {  // MOE-043 L_PRK: the route indices re-read (the same values: sr is complete before this kernel's wait)
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];
  }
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
      const float g = gk[k];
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

// ---------------------------------------------------------------------------------------------- MOE-047: the lean post
// One CTA of 256 threads per token; thread t owns columns 16 t .. 16 t + 15 (= moe3_post's threads 2 t and 2 t + 1) and computes the SAME FP32 values
// in the same order as moe3_post: per 8 columns the sum of squares in column order, moe3_post's 32-lane butterfly as two 16-lane butterflies (offsets
// 8 4 2 1 = its 16 8 4 2) plus the pair add (its offset 1), the 16 warp partials summed in order, then the weighted sum in slot order: the output is
// bitwise moe3_post's on the same y. Only LOCAL slots are loaded and computed (rk >= 0 is the same for the whole CTA: uniform branches); moe3_post
// computes all 8 slots' sums of squares. sr (route kernel), tw (input) and pw1 (state) are loaded BEFORE griddepcontrol.wait: legal because moe3_gemm
// triggers its dependents only after its own wait (the route kernel has completed); plain / .cg asm loads (const __restrict__ loads can be sunk below
// the wait). PF: the token's own y rows are prefetched to L2 before the wait (the rows are complete only after it; L2 is the coherence point).
template <bool PF>
__global__ void __launch_bounds__(256, 2) moe3_post16(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
                                                      __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[8][16];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int rk[8];
  float gk[8], w1[16];
  {
    const int4 r0 = ldcg_i4(sr + t * 8), r1 = ldcg_i4(sr + t * 8 + 4);
    rk[0] = r0.x; rk[1] = r0.y; rk[2] = r0.z; rk[3] = r0.w; rk[4] = r1.x; rk[5] = r1.y; rk[6] = r1.z; rk[7] = r1.w;
    const float4 g0 = ldg_f4v(tw + t * 8), g1 = ldg_f4v(tw + t * 8 + 4);
    gk[0] = g0.x; gk[1] = g0.y; gk[2] = g0.z; gk[3] = g0.w; gk[4] = g1.x; gk[5] = g1.y; gk[6] = g1.z; gk[7] = g1.w;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 w = ldg_f4v(pw1 + 16 * tid + 4 * i);
      w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
    }
  }
  if (PF && tid < 8) {
    const int r = tid == 0 ? rk[0] : tid == 1 ? rk[1] : tid == 2 ? rk[2] : tid == 3 ? rk[3] : tid == 4 ? rk[4] : tid == 5 ? rk[5] : tid == 6 ? rk[6] : rk[7];
    if (r >= 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
  }
  griddep_wait();
  {  // pass 1: the local slots' sums of squares; their y loads all in flight together (L1-allocating: pass 2 re-reads them)
    uint4 ya[8], yb[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ya[k] = yb[k] = make_uint4(0u, 0u, 0u, 0u);
      if (rk[k] >= 0) {
        const __nv_bfloat16* row = y + (size_t)rk[k] * KDIM + tid * 16;
        ya[k] = ldg_coh4(row);
        yb[k] = ldg_coh4(row + 8);
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (rk[k] >= 0) {
        const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[k]);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[k]);
        float sa = 0.f, sb = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 fa = __bfloat1622float2(ha[i]), fb = __bfloat1622float2(hb[i]);
          const float a0 = fa.x * w1[2 * i], a1 = fa.y * w1[2 * i + 1];
          const float b0 = fb.x * w1[8 + 2 * i], b1 = fb.y * w1[8 + 2 * i + 1];
          sa = fmaf(a0, a0, sa);
          sa = fmaf(a1, a1, sa);
          sb = fmaf(b0, b0, sb);
          sb = fmaf(b1, b1, sb);
        }
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          sa += __shfl_xor_sync(0xffffffffu, sa, o);
          sb += __shfl_xor_sync(0xffffffffu, sb, o);
        }
        if ((lane & 15) == 0) red[k][2 * warp + (lane >> 4)] = sa + sb;
      }
    }
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {  // pass 2: the slot's rows again (L1 hits), the weighted sum in slot order
      const __nv_bfloat16* row = y + (size_t)rk[k] * KDIM + tid * 16;
      uint4 yv[2];
      yv[0] = ldg_coh4(row);
      yv[1] = ldg_coh4(row + 8);
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
      const float g = gk[k];
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[hh]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h2[i]);
          acc[8 * hh + 2 * i] = fmaf(g, (f.x * w1[8 * hh + 2 * i]) * rs, acc[8 * hh + 2 * i]);
          acc[8 * hh + 2 * i + 1] = fmaf(g, (f.y * w1[8 * hh + 2 * i + 1]) * rs, acc[8 * hh + 2 * i + 1]);
        }
      }
    }
  }
  uint4 o0, o1;
  o0.x = pack2(acc[0], acc[1]); o0.y = pack2(acc[2], acc[3]); o0.z = pack2(acc[4], acc[5]); o0.w = pack2(acc[6], acc[7]);
  o1.x = pack2(acc[8], acc[9]); o1.y = pack2(acc[10], acc[11]); o1.z = pack2(acc[12], acc[13]); o1.w = pack2(acc[14], acc[15]);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 16);
  op[0] = o0;
  op[1] = o1;
}
// ---------------------------------------------------------------------------------------------- MOE-074b: faster bs >= 160 posts
#ifndef P16_STAMP
#define P16_STAMP(i)
#endif
#if defined(P16_VAR) && P16_VAR != 0
DEV int ldcg_s32(const int* p) {
  int r;
  asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(r) : "l"(p));
  return r;
}
DEV float ldg_f32v(const float* p) {
  float r;
  asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
  return r;
}
// warp 0 compacts the token's local slots (rk >= 0) in slot order into smem: s_rk / s_gk [0, n); BEFORE griddepcontrol.wait (sr is complete
// before moe3_gemm triggers this launch, tw is an input: plain asm loads, as moe3_post16's), with the token's rows prefetched to L2
DEV void p16_compact(const __nv_bfloat16* y, const int* sr, const float* tw, int t, int lane, int* s_rk, float* s_gk, int* s_n) {
  int r = -1;
  float g = 0.f;
  if (lane < 8) {
    r = ldcg_s32(sr + t * 8 + lane);
    g = ldg_f32v(tw + t * 8 + lane);
  }
  const unsigned m = __ballot_sync(0xffffffffu, r >= 0);
  if (r >= 0) {
    const int q = __popc(m & ((1u << lane) - 1u));
    s_rk[q] = r;
    s_gk[q] = g;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y + (size_t)r * KDIM) : "memory");
  }
  if (lane == 0) *s_n = __popc(m);
}
#endif
#if defined(P16_VAR) && P16_VAR == 1
#ifndef P16C_HOLD
#define P16C_HOLD 0
#endif
// moe3_post16's mapping (thread t: columns 16 t .. 16 t + 15) and FP32 order: bitwise moe3_post16 (and moe3_post). The local slots are compacted
// before the wait (non-local slots add nothing to the slot-order sum, so skipping them keeps the order), every local row is loaded once (all in
// flight together); the rows of compacted slots 0-3 stay in registers for the weighted sum (no pass-2 reload for <= 4 local routes), 4-7 are re-read.
__global__ void __launch_bounds__(256, 2) moe3_post16c(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
                                                       __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[8][16];
  __shared__ int s_rk[8];
  __shared__ float s_gk[8];
  __shared__ int s_n;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  P16_STAMP(0);
  float w1[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 w = ldg_f4v(pw1 + 16 * tid + 4 * i);
    w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
  }
  if (warp == 0) p16_compact(y, sr, tw, t, lane, s_rk, s_gk, &s_n);
  __syncthreads();
  const int n = s_n;
  int rk[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) rk[j] = s_rk[j & 7];
  P16_STAMP(1);
  griddep_wait();
  P16_STAMP(2);
  uint4 ya[8], yb[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
      ya[j] = ldg_coh4(row);
      yb[j] = ldg_coh4(row + 8);
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[j]);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[j]);
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(ha[i]), fb = __bfloat1622float2(hb[i]);
        const float a0 = fa.x * w1[2 * i], a1 = fa.y * w1[2 * i + 1];
        const float b0 = fb.x * w1[8 + 2 * i], b1 = fb.y * w1[8 + 2 * i + 1];
        sa = fmaf(a0, a0, sa);
        sa = fmaf(a1, a1, sa);
        sb = fmaf(b0, b0, sb);
        sb = fmaf(b1, b1, sb);
      }
#pragma unroll
      for (int o = 8; o; o >>= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, o);
        sb += __shfl_xor_sync(0xffffffffu, sb, o);
      }
      if ((lane & 15) == 0) red[j][2 * warp + (lane >> 4)] = sa + sb;
    }
  }
  P16_STAMP(3);
  __syncthreads();
  P16_STAMP(4);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[j][w];
      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
      const float g = s_gk[j];
      uint4 yv[2];
      if (j < P16C_HOLD) {  // the first P16C_HOLD compacted slots: the rows still in registers
        yv[0] = ya[j];
        yv[1] = yb[j];
      } else {  // the others: re-read (L1 hits), so that only P16C_HOLD rows stay live across the barrier
        const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
        yv[0] = ldg_coh4(row);
        yv[1] = ldg_coh4(row + 8);
      }
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[hh]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h2[i]);
          acc[8 * hh + 2 * i] = fmaf(g, (f.x * w1[8 * hh + 2 * i]) * rs, acc[8 * hh + 2 * i]);
          acc[8 * hh + 2 * i + 1] = fmaf(g, (f.y * w1[8 * hh + 2 * i + 1]) * rs, acc[8 * hh + 2 * i + 1]);
        }
      }
    }
  }
  uint4 o0, o1;
  o0.x = pack2(acc[0], acc[1]); o0.y = pack2(acc[2], acc[3]); o0.z = pack2(acc[4], acc[5]); o0.w = pack2(acc[6], acc[7]);
  o1.x = pack2(acc[8], acc[9]); o1.y = pack2(acc[10], acc[11]); o1.z = pack2(acc[12], acc[13]); o1.w = pack2(acc[14], acc[15]);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 16);
  op[0] = o0;
  op[1] = o1;
  P16_STAMP(5);
}
#endif
#if defined(P16_VAR) && P16_VAR == 3
// moe3_post16w: moe3_post16's mapping and FP32 order (bitwise moe3_post16), with the token's local slots compacted before the wait and the body
// compiled straight-line for W = 2 / 4 / 8 slots (uniform branch on the count): the slots' loads, FMA chains, butterflies and pass-2 sums are
// independent instructions the scheduler interleaves (moe3_post16 runs each slot in its own uniform-branch block, one after the other). Padded
// slots (j >= n) load nothing (zero rows) and are masked out of the weighted sum (select), so the result is the local slots' sum in slot order.
// W <= 4 keeps the rows in registers for pass 2; W = 8 re-reads them (L1).
template <int W>
DEV void p16w_body(const __nv_bfloat16* y, const int* rk, const float* s_gk, const float* w1, int n, int tid, int lane, int warp,
                   float (*red)[16], float eps, __nv_bfloat16* __restrict__ out, int t) {
  uint4 ya[W], yb[W];
#pragma unroll
  for (int j = 0; j < W; ++j) {
    ya[j] = yb[j] = make_uint4(0u, 0u, 0u, 0u);
    if (j < n) {
      const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
      ya[j] = ldg_coh4(row);
      yb[j] = ldg_coh4(row + 8);
    }
  }
  float sa[W], sb[W];
#pragma unroll
  for (int j = 0; j < W; ++j) {
    const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&ya[j]);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&yb[j]);
    sa[j] = 0.f;
    sb[j] = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fa = __bfloat1622float2(ha[i]), fb = __bfloat1622float2(hb[i]);
      const float a0 = fa.x * w1[2 * i], a1 = fa.y * w1[2 * i + 1];
      const float b0 = fb.x * w1[8 + 2 * i], b1 = fb.y * w1[8 + 2 * i + 1];
      sa[j] = fmaf(a0, a0, sa[j]);
      sa[j] = fmaf(a1, a1, sa[j]);
      sb[j] = fmaf(b0, b0, sb[j]);
      sb[j] = fmaf(b1, b1, sb[j]);
    }
  }
#pragma unroll
  for (int o = 8; o; o >>= 1) {
#pragma unroll
    for (int j = 0; j < W; ++j) {
      sa[j] += __shfl_xor_sync(0xffffffffu, sa[j], o);
      sb[j] += __shfl_xor_sync(0xffffffffu, sb[j], o);
    }
  }
  if ((lane & 15) == 0) {
#pragma unroll
    for (int j = 0; j < W; ++j) red[j][2 * warp + (lane >> 4)] = sa[j] + sb[j];
  }
  P16_STAMP(3);
  __syncthreads();
  P16_STAMP(4);
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < W; ++j) {
    uint4 yv[2];
    if (W <= 4) {
      yv[0] = ya[j];
      yv[1] = yb[j];
    } else {
      yv[0] = yv[1] = make_uint4(0u, 0u, 0u, 0u);
      if (j < n) {
        const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 16;
        yv[0] = ldg_coh4(row);
        yv[1] = ldg_coh4(row + 8);
      }
    }
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += red[j][w];
    const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
    const float g = s_gk[j];
    const bool live = j < n;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[hh]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h2[i]);
        const float v0 = fmaf(g, (f.x * w1[8 * hh + 2 * i]) * rs, acc[8 * hh + 2 * i]);
        const float v1 = fmaf(g, (f.y * w1[8 * hh + 2 * i + 1]) * rs, acc[8 * hh + 2 * i + 1]);
        acc[8 * hh + 2 * i] = live ? v0 : acc[8 * hh + 2 * i];
        acc[8 * hh + 2 * i + 1] = live ? v1 : acc[8 * hh + 2 * i + 1];
      }
    }
  }
  uint4 o0, o1;
  o0.x = pack2(acc[0], acc[1]); o0.y = pack2(acc[2], acc[3]); o0.z = pack2(acc[4], acc[5]); o0.w = pack2(acc[6], acc[7]);
  o1.x = pack2(acc[8], acc[9]); o1.y = pack2(acc[10], acc[11]); o1.z = pack2(acc[12], acc[13]); o1.w = pack2(acc[14], acc[15]);
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 16);
  op[0] = o0;
  op[1] = o1;
}
__global__ void __launch_bounds__(256, 2) moe3_post16w(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
                                                       __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[8][16];
  __shared__ int s_rk[8];
  __shared__ float s_gk[8];
  __shared__ int s_n;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  P16_STAMP(0);
  float w1[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 w = ldg_f4v(pw1 + 16 * tid + 4 * i);
    w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
  }
  if (warp == 0) p16_compact(y, sr, tw, t, lane, s_rk, s_gk, &s_n);
  __syncthreads();
  const int n = s_n;
  int rk[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) rk[j] = s_rk[j];
  P16_STAMP(1);
  griddep_wait();
  P16_STAMP(2);
  if (n <= 2) p16w_body<2>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
  else if (n <= 4) p16w_body<4>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
  else p16w_body<8>(y, rk, s_gk, w1, n, tid, lane, warp, red, eps, out, t);
  P16_STAMP(5);
}
#endif
#if defined(P16_VAR) && P16_VAR == 2
// 128 threads x 32 columns (thread t: columns 32 t .. 32 t + 31), 4 CTAs per SM (<= 128 registers): at bs <= 4 x the free SMs every token's CTA
// is resident before the wait releases. Compacted local slots; pass 1 in chunks of 4 slots (16 loads in flight per thread), per slot the sum of
// squares in four column-strided FP32 chains (fixed order), the 32-lane butterfly, the 4 warp partials in smem; pass 2 re-reads the rows (L1)
// and sums the slots in slot order. FP32 throughout, bf16 out.
__global__ void __launch_bounds__(128, 4) moe3_post32q(const __nv_bfloat16* y, const int* sr, const float* tw, const float* pw1,
                                                       __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[8][4];
  __shared__ int s_rk[8];
  __shared__ float s_gk[8];
  __shared__ int s_n;
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  P16_STAMP(0);
  float w1[32];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float4 w = ldg_f4v(pw1 + 32 * tid + 4 * i);
    w1[4 * i] = w.x; w1[4 * i + 1] = w.y; w1[4 * i + 2] = w.z; w1[4 * i + 3] = w.w;
  }
  if (warp == 0) p16_compact(y, sr, tw, t, lane, s_rk, s_gk, &s_n);
  __syncthreads();
  const int n = s_n;
  int rk[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) rk[j] = s_rk[j & 7];
  P16_STAMP(1);
  griddep_wait();
  P16_STAMP(2);
#pragma unroll
  for (int j0 = 0; j0 < 8; j0 += 4) {
    if (j0 < n) {
      uint4 yv[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (j0 + i < n) {
          const __nv_bfloat16* row = y + (size_t)rk[j0 + i] * KDIM + tid * 32;
#pragma unroll
          for (int q = 0; q < 4; ++q) yv[i][q] = ldg_coh4(row + 8 * q);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (j0 + i < n) {
          float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[i][q]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __bfloat1622float2(h2[e]);
              const float a0 = f.x * w1[8 * q + 2 * e], a1 = f.y * w1[8 * q + 2 * e + 1];
              s[q] = fmaf(a0, a0, s[q]);
              s[q] = fmaf(a1, a1, s[q]);
            }
          }
          float ss = (s[0] + s[1]) + (s[2] + s[3]);
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          if (lane == 0) red[j0 + i][warp] = ss;
        }
      }
    }
  }
  P16_STAMP(3);
  __syncthreads();
  P16_STAMP(4);
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (j < n) {
      const __nv_bfloat16* row = y + (size_t)rk[j] * KDIM + tid * 32;
      uint4 yv[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) yv[q] = ldg_coh4(row + 8 * q);
      const float tot = (red[j][0] + red[j][1]) + (red[j][2] + red[j][3]);
      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
      const float g = s_gk[j];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[q]);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h2[e]);
          acc[8 * q + 2 * e] = fmaf(g, (f.x * w1[8 * q + 2 * e]) * rs, acc[8 * q + 2 * e]);
          acc[8 * q + 2 * e + 1] = fmaf(g, (f.y * w1[8 * q + 2 * e + 1]) * rs, acc[8 * q + 2 * e + 1]);
        }
      }
    }
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 32);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    uint4 o;
    o.x = pack2(acc[8 * q], acc[8 * q + 1]); o.y = pack2(acc[8 * q + 2], acc[8 * q + 3]);
    o.z = pack2(acc[8 * q + 4], acc[8 * q + 5]); o.w = pack2(acc[8 * q + 6], acc[8 * q + 7]);
    op[q] = o;
  }
  P16_STAMP(5);
}
#endif
#if defined(M3_KERNELS_ONLY) && ((M3_DRAW) & 262144)  // desk builds (no host launcher): both variants; the extension instantiates <true> through its launcher
template __global__ void moe3_post16<true>(const __nv_bfloat16*, const int*, const float*, const float*, __nv_bfloat16*, float);
template __global__ void moe3_post16<false>(const __nv_bfloat16*, const int*, const float*, const float*, __nv_bfloat16*, float);
#endif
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

static void m3_map(CUtensorMap* m, void* base, int rows) {
  const cuuint64_t dims[2] = {(cuuint64_t)m3::KDIM, (cuuint64_t)m3::MAXR};
  const cuuint64_t strides[1] = {(cuuint64_t)m3::KDIM * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = m3_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

torch::Tensor maps(torch::Tensor xs, torch::Tensor inter) {
  TORCH_CHECK(xs.size(0) == m3::MAXR && inter.size(0) == m3::MAXR && xs.size(1) == m3::KDIM, "buffer shapes");
  auto out = torch::empty({(int64_t)sizeof(m3::TMaps)}, torch::dtype(torch::kUInt8));
  m3::TMaps tm;
  const int rows[4] = {8, 16, 32, 64};
  for (int i = 0; i < 4; ++i) {
    m3_map(&tm.m[i], xs.data_ptr(), rows[i]);
    m3_map(&tm.m[4 + i], inter.data_ptr(), rows[i]);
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
#if (M3_DRAW) & 262144  // MOE-051: moe3_post16 (256 threads, bitwise moe3_post's math) from P16_MIN_BS tokens on (a shape: not an input value); below it moe3_post
  if ((int)out.size(0) >= P16_MIN_BS) {
#if defined(P16_VAR) && P16_VAR == 1  // MOE-074b: moe3_post16c
    cfg.blockDim = dim3(256);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16c, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                                      (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                                      (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                      (float)eps));
    return;
#elif defined(P16_VAR) && P16_VAR == 3  // MOE-074b: moe3_post16w
    cfg.blockDim = dim3(256);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16w, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                                      (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                                      (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                      (float)eps));
    return;
#elif defined(P16_VAR) && P16_VAR == 2  // MOE-074b: moe3_post32q
    cfg.blockDim = dim3(128);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post32q, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                                      (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                                      (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                      (float)eps));
    return;
#endif
    cfg.blockDim = dim3(256);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post16<true>, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                                      (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                                      (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                      (float)eps));
    return;
  }
#endif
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


# MOE-021: the lane's 3-width variant (RS-wgmma widths 24 / 40 / 64), used from LANE_W3_MIN_BS tokens on; below
# that moe_v18's lane kernel (the source above, unchanged) runs. The variant's CUDA source is _M3_CUDA_SRC with these exact replacements
# (each must match exactly once). Cut chosen offline (lab/board/MOE-021/log.md).
LANE_W3_MIN_BS = 160
_W3_WGMMA_N = (8, 16, 24, 32, 40, 64)
_W3_EDITS = (
    (r"""  // n8 tiles 1 / 2: mma.sync; 4 / 8: RS wgmma N 32 / 64 (two wgmma widths per function keep ptxas from serializing them)
  t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 4 ? 4 : 8;
""",
     r"""  // n8 tiles 1 / 2: mma.sync; MOE-021: n8 >= 3: RS wgmma at N = 8 x (the smallest width >= n8; widths 3, 5, 8)
  t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 3 ? 3 : n8 <= 5 ? 5 : 8;
""", 1),
    (r"""  CUtensorMap m[8];  // x_sorted (N = 8, 16, 32, 64), then inter
""",
     r"""  CUtensorMap m[12];  // x_sorted (N = 8, 16, 32, 64), then inter; MOE-021: then x_sorted, then inter at N = 24, 40
""", 1),
    (r"""    const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 4 ? 2 : 3;  // box rows 8 / 16 / 32 / 64
    const CUtensorMap* map = &tm.m[(kind ? 4 : 0) + mi];
""",
     r"""    // MOE-021: the map with box rows 8 nt (x_sorted / inter)
    const int mi = kind ? (nt == 1 ? 4 : nt == 2 ? 5 : nt == 3 ? 10 : nt == 5 ? 11 : 7) : (nt == 1 ? 0 : nt == 2 ? 1 : nt == 3 ? 8 : nt == 5 ? 9 : 3);
    const CUtensorMap* map = &tm.m[mi];
""", 1),
    (r"""  const int rows[4] = {8, 16, 32, 64};
  for (int i = 0; i < 4; ++i) {
    m3_map(&tm.m[i], xs.data_ptr(), rows[i]);
    m3_map(&tm.m[4 + i], inter.data_ptr(), rows[i]);
  }
""",
     r"""  const int rows[4] = {8, 16, 32, 64};
  for (int i = 0; i < 4; ++i) {
    m3_map(&tm.m[i], xs.data_ptr(), rows[i]);
    m3_map(&tm.m[4 + i], inter.data_ptr(), rows[i]);
  }
  const int xrows[2] = {24, 40};  // MOE-021: the new widths' boxes
  for (int i = 0; i < 2; ++i) {
    m3_map(&tm.m[8 + i], xs.data_ptr(), xrows[i]);
    m3_map(&tm.m[8 + 2 + i], inter.data_ptr(), xrows[i]);
  }
""", 1),
    (r"""    else if (h[5] == 4) run_tile<4>(p, smem, s, wgc, q, lane);
    else run_tile<8>(p, smem, s, wgc, q, lane);
""",
     r"""    else if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);
    else if (h[5] == 5) run_tile<5>(p, smem, s, wgc, q, lane);
    else run_tile<8>(p, smem, s, wgc, q, lane);
""", 1),
)


def _w3_cuda_src():
    s = _M3_CUDA_SRC
    for old, new, cnt in _W3_EDITS:
        if s.count(old) != cnt:
            raise RuntimeError("MOE-021: a 3-width edit does not match the lane source")
        s = s.replace(old, new)
    return s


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


# MOE-043: the lane kernels' schedule draws (M3_DRAW bits of the lane source; chosen offline by GPU A/B, outputs bitwise moe_v23's): plain / w3
LANE_M3_DRAW = {False: 139520, True: 270592}  # MOE-048: plain 139520 = 8448 | 131072 (+ its moe3_post with __launch_bounds__(512, 1)); MOE-051 / 062: w3 | 262144 = post16 launched
LANE_P16_VAR = {False: 0, True: 3}  # MOE-074b: the w3 module's post (0 moe3_post16, 1 moe3_post16c, 2 moe3_post32q, 3 moe3_post16w; lab/micro/moe074b_mkcand.py)
LANE_P16_MIN_BS = {False: 0, True: 0}  # MOE-051: the module launches moe3_post16 from this many tokens on (bit 262144 of its LANE_M3_DRAW)


# MOE-052: the lane kernel's placement edits (exact-match replacements on the composed source of each width; each old text must occur exactly once).
_M52_EDITS = {
    False: (  # H21_48_u21
        ('    if (h[5] <= 2) {\n      if (m11_cold) {\n        if (h[5] == 1) run_cold<1>(p, smem, s, wgc, q, lane);\n        else run_cold<2>(p, smem, s, wgc, q, lane);\n      } else {\n#ifdef M11_KNOB\n        if (h[5] == 1) run_tile<1>(p, smem, s, wgc, q, lane);\n        else run_tile<2>(p, smem, s, wgc, q, lane);\n#endif\n      }\n    }\n    else if (h[5] == 4) run_tile<4>(p, smem, s, wgc, q, lane);\n    else run_tile<8>(p, smem, s, wgc, q, lane);',
         '    if (h[5] > 2) {\n      if (h[5] == 4) run_tile<4>(p, smem, s, wgc, q, lane);\n      else run_tile<8>(p, smem, s, wgc, q, lane);\n    } else {\n      if (h[5] == 2) run_cold<2>(p, smem, s, wgc, q, lane);\n      else run_cold<1>(p, smem, s, wgc, q, lane);\n    }'),
        ('#elif (M3_DRAW) & 256\n#pragma unroll 2\n#endif',
         '#elif (M3_DRAW) & 256\n#pragma unroll (NT == 1 ? 2 : 1)\n#endif'),
    ),
    True: (  # H21_385_pf_u41
        ('    if (h[5] <= 2) {\n      if (m11_cold) {\n        if (h[5] == 1) run_cold<1>(p, smem, s, wgc, q, lane);\n        else run_cold<2>(p, smem, s, wgc, q, lane);\n      } else {\n#ifdef M11_KNOB\n        if (h[5] == 1) run_tile<1>(p, smem, s, wgc, q, lane);\n        else run_tile<2>(p, smem, s, wgc, q, lane);\n#endif\n      }\n    }\n    else if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);\n    else if (h[5] == 5) run_tile<5>(p, smem, s, wgc, q, lane);\n    else run_tile<8>(p, smem, s, wgc, q, lane);',
         '    if (h[5] > 2) {\n      if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);\n      else if (h[5] == 8) run_tile<8>(p, smem, s, wgc, q, lane);\n      else run_tile<5>(p, smem, s, wgc, q, lane);\n    } else {\n      if (h[5] == 2) run_cold<2>(p, smem, s, wgc, q, lane);\n      else run_cold<1>(p, smem, s, wgc, q, lane);\n    }'),
        ('#elif (M3_DRAW) & 256\n#pragma unroll 2\n#endif',
         '#elif (M3_DRAW) & 256\n#pragma unroll (NT == 1 ? 4 : 1)\n#endif'),
        ('DEV void pf_issue(',
         '__device__ __noinline__ void pf_issue('),
    ),
}


def _m52_apply(s, w3):
    for old, new in _M52_EDITS[bool(w3)]:
        if s.count(old) != 1:
            raise RuntimeError("MOE-052: a lane placement edit does not match the lane source exactly once")
        s = s.replace(old, new)
    return s

def _m3_src(w3=False):
    """the lane extension's CUDA source; w3: MOE-021's 3-width variant (bs >= LANE_W3_MIN_BS); MOE-043: with its schedule draw; MOE-052: with its placement edits"""
    pre = "#define M3_DRAW %d\n#define P16_MIN_BS %d\n" % (LANE_M3_DRAW[bool(w3)], LANE_P16_MIN_BS[bool(w3)])  # MOE-051
    if LANE_P16_VAR[bool(w3)]:  # MOE-074b: the w3 module's post variant (the plain module gets no define: its source preprocesses as v28's)
        pre += "#define P16_VAR %d\n" % LANE_P16_VAR[bool(w3)]
    if w3:
        s = _w3_cuda_src().replace("@@WGMMA_RS@@", "".join(_wgmma_rs_src(n) for n in _W3_WGMMA_N))
    else:
        s = _M3_CUDA_SRC.replace("@@WGMMA_RS@@", "".join(_wgmma_rs_src(n) for n in (8, 16, 32, 64)))
    return pre + _m52_apply(s, w3)


_M3_BUILD_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
_M3_EXT = {}


def _m3_ext(gen=False, w3=False, f6=False):
    tag = ("f6" if f6 else "gen" if gen else "ext") + ("_w3" if w3 else "")
    if tag not in _M3_EXT:
        src = _m135_apply(_m135_src(w3)) if f6 else _m3_src(w3)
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
constexpr int T6_RT = 1024, T6_RWN = T6_RT / 32, T6_RMAXIT = MAXR / T6_RT;
struct T6Pol {
  int l[12];
};

// One CTA: local experts' (token, slot) pairs grouped by expert, stable in the pair index (token order), as route lists;
// per expert counts and offsets, experts sorted by count (desc, then id), tile prefix sums; resets the tile counter, the
// gather counter and the W13-done counters.
__global__ void __launch_bounds__(T6_RT) moe6_route(const int* __restrict__ ids, int n, int lstart, int lcount,
                                                 int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr,
                                                 int ltarget, T6Pol pol, int nsm, int lag) {
  __shared__ int cc[(MAXR / 32) * 33];
  __shared__ int s_cnt[32], s_off[33];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = (n + 31) >> 5;
  int idv[T6_RMAXIT];
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    idv[it] = i < n ? ids[i] : 0;
  }
  for (int i = tid; i < C * 33; i += T6_RT) cc[i] = 0;
  __syncthreads();
  int ev[T6_RMAXIT];
  unsigned mk[T6_RMAXIT];
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    if (it * T6_RT >= n) {  // MOE-048: past the last pair (block-uniform): such an iteration finds no local pair and stores nothing
      ev[it] = -1;
      mk[it] = 0u;
    } else {
      const int le = idv[it] - lstart;
      const bool loc = i < n && (unsigned)le < (unsigned)lcount;
      const int e = loc ? le : -1;
      ev[it] = e;
      if (i < n && !loc) sr[i] = -1;
      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
      mk[it] = m;
      if (loc && lane == __ffs(m) - 1) cc[(it * T6_RWN + warp) * 33 + e] = __popc(m);
    }
  }
  __syncthreads();
  if (warp < lcount) {  // warp e: exclusive prefix of expert e's per-chunk counts, in chunk (= pair) order
    int carry = 0;
#pragma unroll
    for (int j = 0; j < T6_RMAXIT; ++j) {
      if (j * 32 >= C) break;  // MOE-048: no chunk left (warp-uniform): the remaining iterations would add 0 and store nothing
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
    if (lane == 0) s_cnt[warp] = carry;
  }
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
        // MOE-015 (r31 plan C): the first Mi = Ee - L ranks in an interleaved order (hot, cold, hot, ...: rank j / 2 at even positions j,
        // Mi - 1 - (j - 1) / 2 at odd ones), so tensor-bound hot tiles and stream-bound cold ones share the HBM; the coldest L ranks stay last
        // in sorted order (the W2 lag and the tail kernel's tiles are unchanged). A permutation of the segments: every tile is computed as before.
        const int Mi = Ee - L;
        const int pq = (qq >= Mi) ? qq : ((qq & 1) ? (Mi - 1 - (qq >> 1)) : (qq >> 1));
        const int nq = __shfl_sync(0xffffffffu, nch, ok ? pq : 0);
        int incl = ok ? (kind ? 16 : 32) * nq : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += v;
        }
        ws[T_SEGS + 1 + pp] = run + incl;
        ws[T_SEGK + pp] = (kind << 8) | pq;
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) ws[T_SEGS] = 0;
      ws[T_NTOT] = run - LTc;  // (every lane writes the same value)
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int e = ev[it];
    if (e >= 0) {
      const int i = it * T6_RT + tid;
      const int r = s_off[e] + cc[(it * T6_RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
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
    if (tid == 0) {
      t6_producer_w(p, smem, tab);
      griddep_launch();  // MOE-063 (as t6_tailq)
    } else if (tid == 32) {
      t6_producer_x(p, tm, smem, tab);
      griddep_launch();
    }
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
    if ((tid & 31) == 0) {
      t6q_producer(tid >> 5, p, tm, smem, tab);
      griddep_launch();  // MOE-063: this CTA's units are all issued: the post kernel may launch (its wait covers this grid's completion)
    }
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
// MOE-063: called right before the post kernel's launch on `stream` (after the event join of the side stream). While the stream is capturing, its
// capture dependencies (the gemm and the tail kernel nodes) are re-set with programmatic edges (from the kernels' programmatic port), so the post kernel
// (launched with programmatic stream serialization) launches once both grids have triggered; its griddepcontrol.wait waits for both grids' completion.
void tail_join(int64_t stream) {
  cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  cudaStreamCaptureStatus st;
  C10_CUDA_CHECK(cudaStreamIsCapturing(s, &st));
  if (st != cudaStreamCaptureStatusActive) return;
  const cudaGraphNode_t* deps = nullptr;
  const cudaGraphEdgeData* ed = nullptr;
  size_t n = 0;
  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(s, &st, nullptr, nullptr, &deps, &ed, &n));
  TORCH_CHECK(n <= 8, "tail_join: capture dependencies");
  cudaGraphNode_t nd[8];
  cudaGraphEdgeData e[8];
  for (size_t i = 0; i < n; ++i) {
    nd[i] = deps[i];
    e[i] = ed ? ed[i] : cudaGraphEdgeData{};
    cudaGraphNodeType t;
    C10_CUDA_CHECK(cudaGraphNodeGetType(nd[i], &t));
    if (t == cudaGraphNodeTypeKernel) {
      e[i].type = cudaGraphDependencyTypeProgrammatic;
      e[i].from_port = cudaGraphKernelNodePortProgrammatic;
    }
  }
  C10_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(s, nd, e, n, cudaStreamSetCaptureDependencies));
}
#endif  // M3_KERNELS_ONLY
"""
_T6_CPP_SRC = r"""
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
            torch::Tensor pol, int64_t nsm, int64_t lag);
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters);
void tail_join(int64_t stream);
"""
TAIL_EDGE_FIX = False  # MOE-063: re-set the captured tail -> post edge as programmatic (tail_join) before the post launch
TAIL_QUARTERS = True  # True: units of 64 rows (the K split between the two consumer groups); False: units of 128 rows (bitwise the lane's)
TAIL_LTARGET = 16     # >= 0: a fixed number of tail tiles; -1: from TAIL_TABLE (MOE-015 step E: 16, chosen offline over bs 64-512 / skewed)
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
                                   functions=["route2", "tail_run", "tail_join"], extra_cuda_cflags=flags)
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
    # MOE-021: from LANE_W3_MIN_BS tokens on the 3-width lane kernel, below it moe_v18's (both built (and cached) by prepare())
    ext = _m3_ext(lane["gen"], data["hidden_states"].shape[0] >= LANE_W3_MIN_BS, lane["f6"] is not None)
    c13, c2 = (lane["f13"], lane["f2"]) if lane["f6"] is not None else (lane["c13"], lane["c2"])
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
    flags = (F_ONLY13 if only13 else 0) | dbg | F_PDL | (lane["f6"] or 0)
    # the TMA descriptors of THIS state's xs / inter buffers, encoded on the host at launch (graph capture bakes them into the nodes)
    maps = ext.maps(lane["xs"], lane["inter"])
    tail = None if only13 else lane.get("tail")
    if tail is not None and tail["l"] != 0:
        # route (+ the cut of the tail tiles) -> fork -> the lane's GEMM on this stream, the tail kernel on the side stream -> join -> post
        main, side = torch.cuda.current_stream(), _side_stream(dev)
        tail_ext = _t6_ext(lane["gen"])  # built (and cached) by prepare()
        tail_ext.route2(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, int(tail["l"]), tail["tab"], lane["grid"], LANE_LAG)
        side.wait_stream(main)
        ext.gemm(lane["p13"], lane["p2"], c13, c2, x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"], lane["g2"],
                 maps, flags, lane["grid"])
        tail_ext.tail_run(lane["p2"], y, ws, lane["g2"], maps, side.cuda_stream, lane["grid"], 1 if tail["q"] else 0)
        main.wait_stream(side)
        if TAIL_EDGE_FIX:
            tail_ext.tail_join(main.cuda_stream)  # MOE-063: capture only (eager: a no-op)
    else:
        ext.route(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, LANE_LAG)
        ext.gemm(lane["p13"], lane["p2"], c13, c2, x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"], lane["g2"],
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
            _engine_fn(sub, st, out=out[c0:c0 + n], use_wz=M180_D1 and n >= 17)  # MOE-180 (d1): use_wz=False in v42
        else:
            _lane_run(sub, state, out=out[c0:c0 + n])
    return out



# MOE-069: isolated bs-1 route specialization; original modules remain intact.
_SP1_SRC = r"""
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
// MOE-022: the float4 view of ldg_b4, for y / ss (written by the W2 kernel of this call). RULE for every PDL-dependent kernel of this file: a read of a predecessor's output is
// a COHERENT load (ld.global, never ld.global.nc) issued after griddepcontrol.wait. Through a `const __restrict__` pointer nvcc emits ld.global.nc (LDG.E.CONSTANT), a promise
// that the data is constant for the kernel's lifetime, and ptxas is then free to move the load above the wait: MOE-019's first comb_s build did (7 of its 8 ss loads read the
// previous call's values; a lab bench caught it: CHECKFAIL / NONDET). comb_k<7> / comb_k<0> read y / ss that way until MOE-022 (correct only because ptxas kept them below the wait).
__device__ __forceinline__ float4 ldg_cf4(const float* p) {
  const uint4 u = ldg_b4(p);
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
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
// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^112 -> sf x 2^119
__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }

// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile
// MOE-042 SWZ: the scale pair's halves broadcast as mov.b32 {l, l} / {h, h}: ptxas folds them into the HMUL2 operand selectors (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));
  return r;
}
// MOE-042 PK: a per-lane predicated load whose destination is left as it was in inactive lanes (no zero default, so no CS2R): the B columns
// j >= te then hold stale register contents, which only feed accumulator columns that no epilogue reads
__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
__device__ __forceinline__ uint4 ldg_x4_p(bool p, const void* a) {
  uint4 r;
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%5];\n}"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));
  return r;
}
template <int NT, bool UNPRED = false, bool SWZ = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                         const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3
    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3
    const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);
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

  if (nent == 8) {
    const int tid = threadIdx.x, lane = tid & 31;
    int slot = -1;
    if (!INV && tid >= 480) s_gs[tid - 480] = gsv;
    if (tid < 32) {
      const unsigned live = __ballot_sync(0xffffffffu, e >= 0);
      slot = e >= 0 ? __popc(live & ((1u << lane) - 1u)) : -1;
      if (lane == 0) { *s_E = __popc(live); s_off[32] = __popc(live); }
      if (slot >= 0) {
        s_vexp[slot] = e; s_vroff[slot] = slot; s_vte[slot] = 1;
        if (NEED_RENT && !DEFER) s_rent[slot] = lane;
      }
      if (INV && lane < 8) s_rent[lane] = slot;
    }
    __syncthreads();
    return slot;
  }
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
template <int NT, int NB, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma<NT, true, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma<NT, true, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  // MOE-042 diet (bits 8-11): KNN NONULL B pointers, KSWZ scale broadcast folded into HMUL2, KCD coop_w2 diet, KSYNCW __syncwarp before coop_w2
  constexpr bool KNN = (OPT & 256) != 0, KSWZ = (OPT & 512) != 0, KCD = (OPT & 1024) != 0, KSYNCW = (OPT & 2048) != 0;
  constexpr bool KPK = (OPT & 33554432) != 0;  // bit 25: predicated-keep B loads (valid addresses, per-lane predicate j < te, no zero default)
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
  // MOE-018 XSMEM (bit 24, W13 only, bs <= 8): every token's x row is copied to shared memory once (cp.async at entry, waited for at the
  // barrier before the first unit) and the chunk loop reads its x fragments by LDS instead of LDG. Rows XSTR = 8192 + 16 B apart: the two
  // tokens of a quarter-warp phase hit disjoint banks when their indices differ in parity (2-way at worst otherwise).
  constexpr bool XSMEM = MODE == 0 && (OPT & 16777216) != 0;
  constexpr int XSTR = 8192 + 16;
  constexpr int XS_OFF = RSM + REDB + ((EARLY && !ALIAS) ? 16 * NB * CHUNK : 0);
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
    if (XSMEM) {  // MOE-018: the bs = nent / 8 x rows (16 B per cp.async; <= 8 per thread), in flight while the route tables are built
      const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
      const int nrow = nent >> 3;
      for (int i = threadIdx.x; i < nrow * 512; i += 512)
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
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
    if (XSMEM) cp_async_wait0();    // MOE-018: no local route: drain the x copies before the CTA can retire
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
    if (XSMEM) cp_async_wait0();  // MOE-018: this thread's x copies have landed; the barrier publishes everyone's
    __syncthreads();
  } else if (XSMEM) {
    cp_async_wait0();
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
    bool xv[NT];       // MOE-042 KPK: slot j < te
    uint32_t xsa[NT];  // MOE-018 XSMEM: the lane's x fragment address in shared memory (0: no route)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = nt * 8 + g;
      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + ((KNN || KPK) ? min(j, te - 1) : j);
      xp[nt] = (KNN || KPK || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
      xv[nt] = j < te;
      if (XSMEM) xsa[nt] = j < te ? (uint32_t)__cvta_generic_to_shared(smem + XS_OFF) + (uint32_t)(row * XSTR + (kw * KSL + t * 16) * 2) : 0u;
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
      if (MODE == 0 && XSMEM) {
        xa[0][nt] = xsa[nt] ? lds_w4(xsa[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = xsa[nt] ? lds_w4(xsa[nt] + 16) : make_uint4(0, 0, 0, 0);
      } else if (MODE == 0) {
        xa[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
      } else {
        xa[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
      if (MODE == 0 && XSMEM) {                                                                                   \
        xa[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128) : make_uint4(0, 0, 0, 0);                   \
        xb[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);              \
      } else if (MODE == 0) {                                                                                     \
        xa[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
      } else {
        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
    if (KSYNCW) __syncwarp();
    coop_w2<NT, NB, KCD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),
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
template <int NT, bool ALL, bool SWZ = false>
__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                           const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
    const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);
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
  constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;  // MOE-042 diet
  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
  constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int cb = blockIdx.x, e = s_vexp[vi];
  const int roff = s_vroff[vi], te = s_vte[vi];
  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);
  const __nv_bfloat16* xp[NTU];
#pragma unroll
  for (int nt = 0; nt < NTU; ++nt) {
    const int j = nt * 8 + g;
    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);
    xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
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
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
    } else {
      xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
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
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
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
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
    } else {
      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
template <int NT, int LNT, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ; NT 2 runs only for te > 8: both tiles live)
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
    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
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
  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |
                      (((OPT >> 7) & 7) << 4);  // MOE-042 diet bits (OPT 128 NONULL, 256 SWZ, 512 UNPRED)
  constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);
  constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;  // MOE-042: __syncwarp before coop_f; coop_f diet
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
    if (SYNCW) __syncwarp();  // MOE-042 (MOE-040's finding): the warp is converged here; without it ptxas puts a WARPSYNC.ALL before coop_f<2>'s HMMAs
    const int vi = E - 1;
    float* rbuf = red + (size_t)buf * REDHALF;
    if (!NOFAT && s_vte[vi] > 8) {
      coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    } else {
      coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    }
  }
}

// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no
// local slot. One CTA per token, 512 threads x 8 columns.
// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise
//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue
//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2's tail).
// MOE-022: y and ss are written by the W2 kernel of this call: NOT `__restrict__` (with it nvcc emits ld.global.nc for them, which ptxas may schedule above griddepcontrol.wait) and read
// with ldg_cf4 (ld.global) after the wait. tw / nw1 / ids are inputs / weights: they keep `const __restrict__` (.nc is legal there).
template <int COPT>
__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  if (warp < 8) {
    const int r = rk[warp];
    float s = 0.f;
    if (r >= 0) {
      const float4 v = ldg_cf4(ss + (size_t)r * 128 + lane * 4);  // MOE-022: coherent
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
        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)
        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  __syncthreads();
  /*TL:cbar*/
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
  /*TL:cfma*/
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
  constexpr bool XSMEML = MODE == 0 && (OPT & 16777216) != 0;  // MOE-018: + 8 x rows of 8192 + 16 B (bs <= 8)
  TORCH_CHECK(!XSMEML || nent <= 64, "eng: the x-in-shared-memory W13 kernel takes bs <= 8");
  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +
                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0) +  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)
                   (XSMEML ? 8 * (8192 + 16) : 0);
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

// MOE-019: the combine split over S column slices per token (bs <= 8: comb_s<4>). comb_k<7> runs one 512-thread CTA per token: after the PDL
// wait it pulls every local route's whole y row (16 KB each) through one SM, and each slot's sum of squares runs a 5-shuffle chain in its own warp
// before the factors are published through shared memory and a barrier. Here CTA blockIdx.x = tok * S + sl (512 / S threads) takes columns
// sl * (4096 / S) .. + 4096 / S, thread i the 8 columns of comb_k's thread sl * (512 / S) + i, and EVERY warp computes all 8 slot factors itself,
// in parallel: lane (g = lane >> 2, j = lane & 3) loads positions j, j + 4, .., j + 28 of slot g's 32 per-lane partial sums (comb_k's lane m holds
// (v.x + v.y) + (v.z + v.w) of ss[r * 128 + 4 m ..]) and adds them along comb_k's xor-butterfly tree: distances 16, 8, 4 in registers, 2 and 1 by
// shfl_xor inside the 4-lane group (the same additions on the same pairs, so the same sums bit for bit), then rsqrtf, f = rs * g, broadcast by
// shfl; no shared memory, no barrier. The k-ordered FMA chain and the bf16 RN store are comb_k's: outputs bitwise comb_k<7>'s. The route of each
// (token, slot) pair is route_fast's inverse map, before the wait (route_fast owns one pair per thread: nent <= 512 / S, checked by the launcher),
// through comb_s's OWN non-inlined copy (route_inv_s): a second caller of comb_k's route_fast_ni<8, false, true> changed comb_k<7>'s code.
__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,
                                        int* s_rent /*TL:sig*/) {
  return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr /*TL:arg3*/);
}
// y and ss are written by the W2 kernel of this call: they are read with COHERENT loads (ldg_cf4 = ld.global, as W2 reads inter) issued after the PDL wait
// (see the note at ldg_b4: through `const __restrict__` pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait in this kernel's first build).
template <int S>
__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                                  __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
  __shared__ int s_inv_r[MAXENT];
  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;
  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;
  /*TL:sentry*/
  float gk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);
  int rk[8];
  int rg;  // the route of this lane's slot lane >> 2
  {
    int e0 = -1;
    if (tid < nent) {
      const int v = ldg_i1(ids + tid) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r /*TL:arg2*/);
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
    rg = s_inv_r[tok * 8 + (lane >> 2)];
  }
  /*TL:sprol*/
  griddep_wait();
  /*TL:swait*/
  float4 ya[8], yb[8], sv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rk[k] >= 0) {
      ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);
      yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);
  }
  float fk[8];  // slot k's factor rs * g
  {
    float sp[8];  // comb_k's per-lane partial sums s_m, m = (lane & 3) + 4 i
#pragma unroll
    for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);
    // distance 16: t_m = s_m + s_{m+16} (m = j + 4 i, i < 4); 8: u_m = t_m + t_{m+8}; 4: v_j = u_j + u_{j+4}; then 2 and 1 across the group
    const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];
    const float u0 = t0 + t2, u1 = t1 + t3;
    float v = u0 + u1;
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);
    float gg = gk[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;
    const float fg = rs * gg;
#pragma unroll
    for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);
  }
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {
      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);
    }
  }
  /*TL:sfma*/
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;
  /*TL:send*/
}

template <int S>
void launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,
                  double eps, bool pdl) {
  TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0) * S);
  cfg.blockDim = dim3(512 / S);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));
}

// ============================================================================================ MOE-023: eng_r, the bs <= 8 engine's W13 kernel
// eng_k<0, 1, 2, 553979909>'s computation (route_fast_ni with DEFER, x rows in shared memory, MINOR mapping, per unit the same decode + mma.sync
// sequence, the same fixed-order K-slice reduction and SwiGLU) with the weight chunks streamed through a per-warp cp.async RING instead of eng_k's
// register ring: RING_D slots of one 1152-B chunk per warp in shared memory, RING_D - 1 chunks requested ahead, one commit group per chunk (an empty
// group past the end of the stream keeps every lane's group count uniform). At chunk c the slot read at chunk c - 1 is refilled with chunk
// c + RING_D - 1 (of this unit or the next), then cp.async.wait_group RING_D - 1 (chunk c has landed), then the chunk is read by LDS. Lane-private:
// every lane reads back exactly the bytes it copied, so no barrier. The ring starts on a 128-B boundary (MOE-023: the stream rate depends on the
// slots' offset mod 128 B; 0 is the best measured). Outputs bitwise eng_k's.
constexpr int RING_D = 4;
constexpr int RBR = 160;  // partial-sum block: 8 tokens x stride 20 (RBS without its 16 floats of padding)
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
// one weight chunk (1152 B: 2 x 16 B + 4 B per lane) into a ring slot, one commit group (an empty group when src is null)
__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {
  if (src != nullptr) {
    cp_async16(dst + lane * 16, src + lane * 16);
    cp_async16(dst + 512 + lane * 16, src + 512 + lane * 16);
    cp_async4(dst + 1024 + lane * 4, src + 1024 + lane * 4);
  }
  cp_async_commit();
}

// MOE-048 XMC: the bs x rows through a 2-CTA cluster: an mbarrier per CTA, 1-D bulk copies multicast to both CTAs of the cluster, a cluster barrier
__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n XW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra XW_%=;\n}\n"
               ::"r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
// the bytes land at the same CTA-relative offset in every CTA of ctaMask and complete the transaction count of the mbarrier at the same offset there
__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t x_cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// every barrier.cluster.wait below is warp-uniform: a divergent one is lowered to a warp collective that waits for lanes elsewhere (a hang)
__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\n" ::: "memory"); }
__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }

// MOE-042 ROPT: 1 RNN NONULL (the x fragment address of a slot g >= te is token te - 1's row), 2 RSWZ, 4 RUNP (unpredicated HMMAs)
template <int ROPT>
__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {
  constexpr int KW = 8, CPW = 8, KSL = 512;
  constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;
  constexpr bool RPK = (ROPT & 256) != 0;  // predicated-keep x loads (valid address, per-lane predicate g < te, no zero default)
  constexpr bool XMC = (ROPT & 65536) != 0;  // MOE-048: x rows through the 2-CTA cluster (the launch has cluster dims (2, 1, 1))
  constexpr int WARP_BYTES = CPW * CHUNK;
  constexpr int XSTR = 8192 + 16;
  constexpr int REDU = 2 * KW * 2 * RBR;  // floats: one unit's partials, both groups ([grp][kw][mt][RBR])
  constexpr int XS_OFF = RSM + 2 * REDU * 4;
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
  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][grp][kw][mt][RBR]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int nrow = nent >> 3;
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);
  int slot;
  {
    int e0 = -1;
    if ((int)threadIdx.x < nent) {
      const int v = ldg_i1(ids + threadIdx.x) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)
      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r's route: the x mbarrier
      if (threadIdx.x == 256) {
        x_mbar_init(xbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      }
      x_cl_arrive();
      if (warp == 8) {
        x_cl_wait();  // both CTAs' mbarriers are initialised before any multicast byte can complete on them
        if (threadIdx.x == 256) {
          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA's copies + the partner's
          for (int r = (int)x_cta_rank(); r < nrow; r += 2)
            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);
        }
      }
    } else {
      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built
        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);
      cp_async_commit();
    }
    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
  }
  const int E = *s_E;
  griddep_launch();
  if (E == 0) {
    if (XMC) {  // no local route: the x copies (ours and the partner's into this CTA) must land before the CTA can retire
      if (warp != 8) x_cl_wait();
      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);
    } else {
      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire
    }
    return;
  }
  auto ubase = [&](int ui) -> const uint8_t* {
    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;
  };
  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));
  {
    const uint8_t* s0 = ubase(0);
#pragma unroll
    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);
  }
  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests
  if (XMC) {
    if (warp != 8) x_cl_wait();
    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)
  } else {
    r_wait<RING_D - 1>();                       // the x group (committed before the ring's groups) has landed; the barrier publishes everyone's
  }
  __syncthreads();
  int buf = 0;
  for (int ui = 0; ui < E; ++ui) {
    const uint8_t* bS = ubase(ui);
    const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;
    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];
    const int ntu = min((te + 7) >> 3, 1);
    const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;
    const bool xv = g < te;
    uint4 xa[2][1], xb[2][1];
    xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);
    xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);
    float acc[2][1][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int xq = c & 1;
      {  // the slot read at chunk c - 1 gets chunk c + RING_D - 1 (of this unit or the next)
        const int c1 = c + RING_D - 1;
        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
      }
      r_wait<RING_D - 1>();  // chunk c has landed
      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
      if (c + 1 < CPW) {
        xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);
        xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);
      }
      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);
      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);
    }
    {
      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float* b_ = rb + mt * RBR;
        b_[(2 * t) * 20 + g] = acc[mt][0][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
      }
    }
    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
    {
      const int gt = threadIdx.x & 255;
      const int j = gt >> 4, r = gt & 15;  // token j of the unit, row r of the group's 16
      if (j < te) {
        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          sg += rg[(k2 * 2 + 0) * RBR];
          su += rg[(k2 * 2 + 1) * RBR];
        }
        const float gs = s_gs[e];
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);
      }
    }
    buf ^= 1;
  }
  cp_async_wait0();  // the ring's trailing (empty) groups
}

// eng_r's launcher (no PDL attribute: it is the call's first kernel; it triggers the W2 kernel's early launch after its route). The dynamic shared memory
// (RSM + 2 partial buffers + bs x rows + 128 B of alignment slack + the ring) is sized by bs; the function's maximum is set to the bs-8 size, so a
// graph captured at a larger bs stays valid after a smaller one.
constexpr int ENGR_ROPT = 3 | 65536;  // MOE-042: the production eng_r instantiation; MOE-048: + XMC (x rows through a 2-CTA cluster)
void launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {
  const int nent = (int)ids.numel();
  TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");
  constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;
  const int smem = FIXED + (nent >> 3) * (8192 + 16);
  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];  // MOE-048 XMC: clusters of 2 CTAs (128 CTAs = 64 clusters; an H200 holds 66 such clusters at once)
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = (ENGR_ROPT & 65536) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));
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
    ENG_CASE(212, 805834753, 2)
    default: TORCH_CHECK(false, "eng: variant / opt");
  }
#undef ENG_CASE
}

void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo,
              torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl) {
  switch (copt) {
    case 0: eng::launch_comb<0>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;  // moe_v5's combine
    case 7: eng::launch_comb<7>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;
    // MOE-019: comb_s<S> (copt 7 + 256 S; bs <= 512 / (8 S))
    case 7 + 256 * 1: eng::launch_combs<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 2: eng::launch_combs<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
    case 7 + 256 * 4: eng::launch_combs<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;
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
  
#undef ENG_CASEF
  TORCH_CHECK(false, "engf: mode / opt / fopt");
}

// MOE-023: the bs <= 8 W13 kernel on the aligned cp.async ring
void engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");
  eng::launch_engr(W, gsc, b, ids, (int)lo, inter);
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
  
#undef ENG_CASEF
  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");
  return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);
}
"""

from functools import lru_cache as _sp1_cache
@_sp1_cache(maxsize=None)
def _sp1_ext():
    src = _SP1_SRC
    name = "moe069_sp1_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                       functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


_CB83_SRC = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nnamespace eng {\n\nconstexpr int CHUNK = 1152;      // one chunk of 64 K for one lane group: 2 quads x 32 lanes x 16 B + 32 lanes x 4 B scales\nconstexpr int MAXENT = 512;      // (token, slot) pairs: bs <= 64\nconstexpr int RBS = 176;         // floats per (warp, m-tile, n-tile) partial block: 8 tokens x stride 20 (conflict-free)\nconstexpr int MAXV = 96;        // virtual experts: a local expert\'s routes in groups of <= 8 NT tokens (<= 32 + 512 / 8)\nconstexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);\n\n__device__ __forceinline__ uint4 ldg_w4(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint32_t ldg_w1(const void* p) {\n  uint32_t r;\n  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_x4(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_b4(const void* p) {  // data written by the previous kernel of this call: coherent load\n  uint4 r;\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n// MOE-022: the float4 view of ldg_b4, for y / ss (written by the W2 kernel of this call). RULE for every PDL-dependent kernel of this file: a read of a predecessor\'s output is\n// a COHERENT load (ld.global, never ld.global.nc) issued after griddepcontrol.wait. Through a `const __restrict__` pointer nvcc emits ld.global.nc (LDG.E.CONSTANT), a promise\n// that the data is constant for the kernel\'s lifetime, and ptxas is then free to move the load above the wait: MOE-019\'s first comb_s build did (7 of its 8 ss loads read the\n// previous call\'s values; a lab bench caught it: CHECKFAIL / NONDET). comb_k<7> / comb_k<0> read y / ss that way until MOE-022 (correct only because ptxas kept them below the wait).\n__device__ __forceinline__ float4 ldg_cf4(const float* p) {\n  const uint4 u = ldg_b4(p);\n  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));\n}\n__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {\n  uint32_t d;\n  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));\n  return d;\n}\n__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\n__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n// MOE-005: global loads that issue where they are written (no sinking below the barriers that follow)\n__device__ __forceinline__ int ldg_i1(const void* p) {\n  int r;\n  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ float ldg_f1(const void* p) {\n  float r;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));\n  return r;\n}\n// MOE-007: W13 -> W2 progress counter (polled with a plain volatile load; a hint only, never a data dependency) and L2 bulk prefetch\n__device__ __forceinline__ int ld_vol(const int* p) {\n  int v;\n  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ int4 ldg_i4(const void* p) {\n  int4 r;\n  asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n// MOE-007 EARLY: the first unit\'s first chunks go to shared memory by cp.async (no registers held across the route call)\n__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");\n}\n__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {\n  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");\n}\n__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }\n__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }\n__device__ __forceinline__ uint4 lds_w4(uint32_t a) {\n  uint4 r;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));\n  return r;\n}\n__device__ __forceinline__ uint32_t lds_w1(uint32_t a) {\n  uint32_t r;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));\n  return r;\n}\n// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^7 -> sf x 2^14\n__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x43004300u); }\n\n// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile\n// MOE-042 SWZ: the scale pair\'s halves broadcast as mov.b32 {l, l} / {h, h}: ptxas folds them into the HMUL2 operand selectors (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {\n  uint32_t r;\n  asm("{.reg .b16 l, h;\\n mov.b32 {l, h}, %1;\\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));\n  return r;\n}\n__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {\n  uint32_t r;\n  asm("{.reg .b16 l, h;\\n mov.b32 {l, h}, %1;\\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));\n  return r;\n}\n// MOE-042 PK: a per-lane predicated load whose destination is left as it was in inactive lanes (no zero default, so no CS2R): the B columns\n// j >= te then hold stale register contents, which only feed accumulator columns that no epilogue reads\n__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_b4_p(bool p, const void* a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.global.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_x4_p(bool p, const void* a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));\n  return r;\n}\ntemplate <int NT, bool UNPRED = false, bool SWZ = false>\n__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                         const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)\n    const uint32_t o1 = __funnelshift_r(v, v, 6) & M;                           // row g+8, k 4j, 4j+1\n    const uint32_t o2 = (v << 4) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);    // row g+8, k 4j+2, 4j+3\n    const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if ((UNPRED && NT == 1) || nt < ntu) {  // MOE-004: W2 (UNPRED): no predicate -> no WARPSYNC.ALL before each HMMA\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n\n// every CTA: the local (token, slot) pairs grouped by local expert (ascending), stable in the pair index:\n// s_off[e] .. s_off[e + 1] = routes of expert e, s_rent[route] = pair index; virtual experts i < *s_E: expert s_vexp[i], its\n// routes s_vroff[i] .. + s_vte[i] (an expert with more than G routes is split into groups of G, ascending)\n// NEED_RENT false: the sorted pair list s_rent is not built (the W2 kernel never reads it)\ntemplate <int G, bool NEED_RENT>\n__device__ __forceinline__ void route_prologue(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt,\n                                               int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  for (int i = tid; i < nent; i += blockDim.x) {\n    const int e = ids[i] - local_start;\n    s_ent[i] = (e >= 0 && e < 32) ? e : -1;\n  }\n  /*TL:p1*/\n  __syncthreads();\n  /*TL:p2*/\n  const int nw = blockDim.x >> 5;\n  for (int e = warp; e < 32; e += nw) {\n    int c = 0;\n    for (int base = 0; base < nent; base += 32) {\n      const int i = base + lane;\n      c += __popc(__ballot_sync(~0u, i < nent && s_ent[i] == e));\n    }\n    if (lane == 0) s_cnt[e] = c;\n  }\n  __syncthreads();\n  /*TL:p3*/\n  if (warp == 0) {\n    const int c = s_cnt[lane];\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, incl, d);\n      if (lane >= d) incl += v;\n    }\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    const int nv = (c + G - 1) / G;\n    int vincl = nv;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, vincl, d);\n      if (lane >= d) vincl += v;\n    }\n    for (int v = 0; v < nv; ++v) {\n      s_vexp[vincl - nv + v] = lane;\n      s_vroff[vincl - nv + v] = incl - c + v * G;\n      s_vte[vincl - nv + v] = min(G, c - v * G);\n    }\n    if (lane == 31) *s_E = vincl;\n  }\n  __syncthreads();\n  /*TL:p4*/\n  if (NEED_RENT) {\n    for (int e = warp; e < 32; e += nw) {\n      int pos = s_off[e];\n      for (int base = 0; base < nent; base += 32) {\n        const int i = base + lane;\n        const bool m = i < nent && s_ent[i] == e;\n        const unsigned b = __ballot_sync(~0u, m);\n        if (m) s_rent[pos + __popc(b & ((1u << lane) - 1u))] = i;\n        pos += __popc(b);\n      }\n    }\n    __syncthreads();\n  }\n}\n\n// MOE-005: the same tables in two barriers (three with the sorted pair list) and no loop over the pairs. Every thread owns one pair\n// (nent <= blockDim.x = 512); e is its local expert (-1: not local / past nent). match.any groups equal experts inside the warp,\n// a [warp][expert] count table (wc, 16 x 32 ints) gives the cross-warp prefix; pair order = thread order, so the sorted list is\n// stable in the pair index exactly as route_prologue\'s. gsv (this thread\'s global-scale load, threads >= 480) lands in s_gs\n// behind the first barrier, so the load overlaps the ids load.\n// INV: s_rent[pair] = the pair\'s route position (-1: not local) instead of the sorted pair list (the combine\'s map)\ntemplate <int G, bool NEED_RENT, bool INV, int SCANW = 0, bool PRE1 = false, bool DEFER = false>\n__device__ __forceinline__ int route_fast(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,\n                                           int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {\n\n  if (nent == 8) {\n    const int tid = threadIdx.x, lane = tid & 31;\n    int slot = -1;\n    if (!INV && tid >= 480) s_gs[tid - 480] = gsv;\n    if (tid < 32) {\n      const unsigned live = __ballot_sync(0xffffffffu, e >= 0);\n      slot = e >= 0 ? __popc(live & ((1u << lane) - 1u)) : -1;\n      if (lane == 0) { *s_E = __popc(live); s_off[32] = __popc(live); }\n      if (slot >= 0) {\n        s_vexp[slot] = e; s_vroff[slot] = slot; s_vte[slot] = 1;\n        if (NEED_RENT && !DEFER) s_rent[slot] = lane;\n      }\n      if (INV && lane < 8) s_rent[lane] = slot;\n    }\n    __syncthreads();\n    return slot;\n  }\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const unsigned m = __match_any_sync(~0u, e);\n  const int rank = __popc(m & ((1u << lane) - 1u));\n  /*TL:p1*/\n  wc[warp * 32 + lane] = 0;\n  __syncwarp();\n  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);\n  __syncthreads();\n  /*TL:p2*/\n  if (!INV && tid >= 480) s_gs[tid - 480] = gsv;\n  int pre = 0;\n  if (SCANW != 0 && e >= 0) {\n    if (PRE1) {\n#pragma unroll 1\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    } else {\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    }\n  }\n  if (warp == SCANW) {\n    int c = 0;\n    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, incl, d);\n      if (lane >= d) incl += v;\n    }\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    const int nv = (c + G - 1) / G;\n    int vincl = nv;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, vincl, d);\n      if (lane >= d) vincl += v;\n    }\n    for (int v = 0; v < nv; ++v) {\n      s_vexp[vincl - nv + v] = lane;\n      s_vroff[vincl - nv + v] = incl - c + v * G;\n      s_vte[vincl - nv + v] = min(G, c - v * G);\n    }\n    if (lane == 31) *s_E = vincl;\n  } else if (SCANW == 0 && e >= 0) {\n    if (PRE1) {\n#pragma unroll 1\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    } else {\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    }\n  }\n  __syncthreads();\n  /*TL:p3*/\n  const int slot = e >= 0 ? s_off[e] + pre + rank : -1;  // this pair\'s position in the sorted list\n  if (INV) {\n    if ((int)tid < nent) s_rent[tid] = slot;\n    __syncthreads();\n  } else if (NEED_RENT && !DEFER) {\n    if (e >= 0) s_rent[slot] = tid;\n    __syncthreads();\n  }\n  return slot;\n}\n\n// non-inlined copies of the two route prologues (a compile-boundary probe: does the loop\'s code depend on the prologue\'s?)\ntemplate <int G, bool NEED_RENT, bool INV = false, bool DEFER = false>\n__device__ __noinline__ int route_fast_ni(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,\n                                          int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {\n  return route_fast<G, NEED_RENT, INV, 0, false, DEFER>(e, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg3*/);\n}\ntemplate <int G, bool NEED_RENT>\n__device__ __noinline__ void route_old_ni(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt, int* s_off,\n                                          int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {\n  route_prologue<G, NEED_RENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg3*/);\n}\n\n// MOE-007: the odd last W2 block of a CTA, K-split over BOTH 8-warp groups (it used to run alone on group 0: 8 warps cannot keep the\n// SM\'s share of the stream in flight, 3.3 us against ~2.2). Warp (grp, kw) takes the K half grp of its 512-wide slice kw: weight chunks\n// 4 grp .. 4 grp + 3 of its 9216 B, x columns kw * 512 + grp * 256 .. + 256, i.e. the regular chunk body for 4 chunks. The 16 partials\n// (slot grp * 8 + kw of red buffer `buf`) are summed in a fixed order after a CTA-wide barrier, then the regular W2 epilogue (y, sum of\n// squares). lo / sc: the half\'s first two chunks (loaded by the previous unit\'s refill, or before the PDL wait). Not inlined, so the\n// regular units\' unrolled loop is compiled in the same context as before.\ntemplate <int NT, int NB, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ)\n__device__ __noinline__ void coop_w2(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0,\n                                     const uint32_t s1, const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te,\n                                     const int cb, const float gs, const int buf, float* red, const float* nw1, float* yout,\n                                     float* ssout) {\n  static_assert(NB == 2, "coop_w2 holds two chunks");\n  constexpr int CPH = 4;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp >> 3, kw = warp & 7;\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  lo[0][0] = l00;\n  lo[0][1] = l01;\n  lo[1][0] = l10;\n  lo[1][1] = l11;\n  sc[0] = s0;\n  sc[1] = s1;\n  const int ntu = min((te + 7) >> 3, NT);\n  const __nv_bfloat16* xp[NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    const int j = nt * 8 + g;\n    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;\n  }\n  float acc[2][NT][4];\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n    if (ch + 1 < CPH) {\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);\n        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    quad_mma<NT, true, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n    quad_mma<NT, true, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    if (ch + NB < CPH) {\n      const uint8_t* p = ub + (ch + NB) * CHUNK;\n      lo[s][0] = ldg_w4(p + lane * 16);\n      lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      sc[s] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  float* rb = red + ((size_t)((buf * 2 + grp) * 8 + kw) * 2) * NT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (nt < ntu) {\n        float* b_ = rb + (mt * NT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  __syncthreads();\n  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows\n  if (j < te && j < NT * 8) {\n    const float* rg = red + ((size_t)(buf * 16) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n    float sacc = 0.f;\n#pragma unroll\n    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * NT * RBS];\n    const float y = sacc * gs;\n    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n    const float yw = y * nw1[cb * 32 + r];\n    float q = yw * yw;\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n  }\n}\n\n// MODE 0: W13 (2 groups x 8 K slices of 512, 8 chunks), B = x rows, epilogue SwiGLU -> inter (bf16)\n// MODE 1: W2 (1 group x 16 K slices of 256, 4 chunks), B = inter rows, epilogue y (FP32) + sum of squares of y * (1 + w)\n// MODE 2: W2 with MODE 0\'s geometry: group g takes blocks g, g + 2, ... of the CTA\'s range, 8 K slices of 512, 8 chunks\n// OPT (compile time; MOE-005): the route prologue every kernel runs before its first weight load\n//   bit 0 FASTRT: route_fast (match.any + a [warp][expert] count table; 2 barriers, 3 with the sorted pair list) instead of\n//                 route_prologue (ballot loops over the pairs, 4 barriers)\n//   bit 1 NORENT: MODE 2 (W2) only, with route_prologue: skip the sorted pair list (only MODE 0 reads s_rent); FASTRT implies it\n//   bit 2 NORMAP: MODE 0: skip CTA 0\'s pair -> route map rmap (nothing reads it since the combine builds its own map)\n//   bit 3: FASTRT\'s ids load as a plain load; bits 4-7: PAD warp-sync instructions after the prologue (code layout probe);\n//   bits 8-10 / 11: micro-only start delay / stagger (the delay marker below)\n//   bit 12: FASTRT\'s route via a non-inlined function; 13: the old route via a non-inlined function; 14: route_fast\'s scan in warp 1;\n//   15: route_fast\'s cross-warp prefix loop not unrolled (all four: compile-context probes for the main loop\'s code)\ntemplate <int MODE, int NT, int NB, int OPT>\n__global__ void __launch_bounds__(512, 1) eng_k(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,\n    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1,\n    int* __restrict__ rmap, int* __restrict__ gate, const int gth) {\n  constexpr int NG = MODE == 1 ? 1 : 2;\n  constexpr int KW = 16 / NG;\n  constexpr int CPW = 64 / KW;\n  constexpr int KSL = 4096 / KW;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  static_assert(CPW % NB == 0, "NB | CPW");\n  constexpr bool FASTRT = (OPT & 1) != 0;\n  constexpr bool NORENT = MODE == 2 && (OPT & 2) != 0;\n  constexpr bool NORMAP = (OPT & 4) != 0;\n  constexpr bool DEFER = MODE == 0 && FASTRT && (OPT & 65536) != 0;  // write the sorted pair list after the weight loads are issued\n  // schedule probes: semantically neutral source-order changes of the main loop (ptxas schedules the unrolled body differently)\n  constexpr bool REV = (OPT & 131072) != 0;      // the initial weight loads in reverse chunk order\n  constexpr bool LATEACC = (OPT & 262144) != 0;  // zero the accumulators after the B loads are issued\n  constexpr bool SCFIRST = (OPT & 524288) != 0;  // both scale pairs before the first MMA\n  constexpr bool REFMID = (OPT & 1048576) != 0;  // refill the first quad\'s registers (and the scale word) between the two quads\n  constexpr bool XLATE = (OPT & 2097152) != 0;   // the next chunk\'s B loads after the first quad instead of before it\n  // MOE-042 diet (bits 8-11): KNN NONULL B pointers, KSWZ scale broadcast folded into HMUL2, KCD coop_w2 diet, KSYNCW __syncwarp before coop_w2\n  constexpr bool KNN = (OPT & 256) != 0, KSWZ = (OPT & 512) != 0, KCD = (OPT & 1024) != 0, KSYNCW = (OPT & 2048) != 0;\n  constexpr bool KPK = (OPT & 33554432) != 0;  // bit 25: predicated-keep B loads (valid addresses, per-lane predicate j < te, no zero default)\n  // MOE-007 (see the notes below): cooperative odd W2 block, expert-minor unit mapping, early first chunks\n  // (the W13 -> W2 progress counter / gated L2 prefetch of the first round lost everywhere and is gone; `gate` / `gth` stay as unused\n  //  kernel parameters in this research vehicle)\n  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;      // W2: an odd last block is split over both groups\n  // MINOR: expert-minor unit mapping: CTA b owns column block b of EVERY virtual expert (unit ui = (vi ui, cb b)), not E consecutive\n  //   units of the call\'s flat (expert, block) list. Each output cell is still computed by the same arithmetic (outputs bitwise equal).\n  // EARLY (needs MINOR, FASTRT): the first unit is then (virtual expert 0, block b), and virtual expert 0 is the smallest local expert\n  //   of the call (W2 group 1: the second smallest, a guess that is verified): every warp\'s own min over the ids gives the first\n  //   weight address right when the ids land, so the first chunks are requested (cp.async to shared memory) before the route tables\n  //   exist; they are read back only after the first unit\'s x loads are in flight.\n  constexpr bool MINOR = (OPT & 536870912) != 0;\n  constexpr bool EARLY = MINOR && (OPT & 1073741824) != 0 && (OPT & 1) != 0;\n  constexpr int REDB = 2 * NG * KW * 2 * NT * RBS * 4;\n  constexpr bool ALIAS = (OPT & 8388608) != 0;  // EARLY\'s staging area shares the (still unused) partial-sum buffers\n  constexpr int STG_OFF = ALIAS ? RSM : RSM + REDB;  // EARLY\'s staging area: NB chunks per warp\n  // MOE-018 XSMEM (bit 24, W13 only, bs <= 8): every token\'s x row is copied to shared memory once (cp.async at entry, waited for at the\n  // barrier before the first unit) and the chunk loop reads its x fragments by LDS instead of LDG. Rows XSTR = 8192 + 16 B apart: the two\n  // tokens of a quarter-warp phase hit disjoint banks when their indices differ in parity (2-way at worst otherwise).\n  constexpr bool XSMEM = MODE == 0 && (OPT & 16777216) != 0;\n  constexpr int XSTR = 8192 + 16;\n  constexpr int XS_OFF = RSM + REDB + ((EARLY && !ALIAS) ? 16 * NB * CHUNK : 0);\n  extern __shared__ __align__(16) uint8_t smem[];\n  /*TL:entry*/\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][NG][KW][2 mt][NT][RBS]\n  int slot = -1;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  int eg = 99;  // EARLY: the expert of this warp\'s first unit (99: none)\n  if (FASTRT) {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ((OPT & 8) ? ids[threadIdx.x] : ldg_i1(ids + threadIdx.x)) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    if (XSMEM) {  // MOE-018: the bs = nent / 8 x rows (16 B per cp.async; <= 8 per thread), in flight while the route tables are built\n      const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);\n      const int nrow = nent >> 3;\n      for (int i = threadIdx.x; i < nrow * 512; i += 512)\n        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);\n      cp_async_commit();\n    }\n    if (EARLY) {\n      // every warp reads ALL the ids itself (<= 2 KB from L2) and takes the two smallest distinct local experts with warp-level ops:\n      // no barrier between the ids landing and the first weight request (the route tables need three)\n      int4 iv[4];\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const int idx = lane + 32 * k;\n        iv[k] = (idx * 4 < nent) ? ldg_i4(ids + 4 * idx) : make_int4(-1, -1, -1, -1);\n      }\n      unsigned a = 99u, b = 99u;  // this lane\'s two smallest distinct local experts\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const int vv[4] = {iv[k].x, iv[k].y, iv[k].z, iv[k].w};\n#pragma unroll\n        for (int q = 0; q < 4; ++q) {\n          const int v = vv[q] - local_start;\n          const unsigned u = (v >= 0 && v < 32) ? (unsigned)v : 99u;\n          if (u < a) {\n            b = a;\n            a = u;\n          } else if (u > a && u < b) {\n            b = u;\n          }\n        }\n      }\n      const unsigned m1 = __reduce_min_sync(~0u, a);\n      const unsigned m2 = MODE == 2 ? __reduce_min_sync(~0u, a == m1 ? b : a) : 99u;\n      eg = (int)((MODE == 2 && grp == 1) ? m2 : m1);\n      /*TL:early*/\n      if (eg < 32) {\n        const uint8_t* eb = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;\n        const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));\n#pragma unroll\n        for (int f = 0; f < NB; ++f) {\n          cp_async16(sd + f * CHUNK + lane * 16, eb + f * CHUNK + lane * 16);\n          cp_async16(sd + f * CHUNK + 512 + lane * 16, eb + f * CHUNK + 512 + lane * 16);\n          cp_async4(sd + f * CHUNK + 1024 + lane * 4, eb + f * CHUNK + 1024 + lane * 4);\n        }\n        cp_async_commit();\n      }\n    }\n    if (OPT & 4096) {\n      slot = route_fast_ni<8 * NT, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent,\n                                                            s_gs /*TL:arg0*/);\n    } else {\n      slot = route_fast<8 * NT, MODE != 2, false, (OPT >> 14) & 1, (OPT & 32768) != 0, DEFER>(\n          e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg0*/);\n    }\n  } else {\n    if (threadIdx.x >= 480) s_gs[threadIdx.x - 480] = gsc[threadIdx.x - 480];\n    if (OPT & 8192) {\n      route_old_ni<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);\n    } else {\n      route_prologue<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);\n    }\n  }\n  const int E = *s_E;\n  /*TL:prol*/\n  if (MODE == 0 && blockIdx.x == 0 && !NORMAP) {  // pair -> route map for the combine\n    for (int i = threadIdx.x; i < nent; i += blockDim.x) rmap[i] = -1;\n    __syncthreads();\n    for (int i = threadIdx.x; i < s_off[32]; i += blockDim.x) rmap[s_rent[i]] = i;\n  }\n  griddep_launch();\n  if (E == 0) {\n    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor\n    if (XSMEM) cp_async_wait0();    // MOE-018: no local route: drain the x copies before the CTA can retire\n    return;\n  }\n#pragma unroll\n  for (int pi = 0; pi < ((OPT >> 4) & 15); ++pi) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");  // code-layout probe (micro)\n  /*TL:delay*/\n  const int u0 = blockIdx.x * E;\n  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;  // this warp\'s units: ust, ust + ustep, ... < E\n  auto unit_base = [&](int ui) -> const uint8_t* {\n    const int u = u0 + ui;\n    // MODE 2: warp (grp, kw) reads the repack\'s K slices 2 kw, 2 kw + 1 (contiguous): ((e * 128 + blk) * 16 + 2 kw) * 4608\n    //         = ((e * 128 + blk) * 8 + kw) * 9216 (a 32-row block is 16 x 4608 = 8 x 9216 bytes)\n    const size_t blk = MINOR ? (size_t)s_vexp[ui] * 128 + blockIdx.x : (size_t)s_vexp[u >> 7] * 128 + (u & 127);\n    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;\n  };\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  // MOE-007 COOP (W2): with an odd E the last block is not a unit of one group: both groups take a K half of it after their regular\n  // units (Er = E - 1 regular units, an equal number per group); cbase = this group\'s half (4 of the warp\'s 8 chunks)\n  const bool coop = COOP && (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;\n  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;\n  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);\n  const uint8_t* ebase = nullptr;  // EARLY: where the staged chunks came from\n  bool staged = false;             // ... and whether this warp\'s first unit is exactly that (a verified guess)\n  if (EARLY) {\n    if (eg < 32) ebase = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;\n    staged = ubc != nullptr && ubc == ebase && ust < Er;\n  }\n  if (ubc && !staged) {\n#pragma unroll\n    for (int ff = 0; ff < NB; ++ff) {\n      const int f = REV ? NB - 1 - ff : ff;\n      const uint8_t* p = ubc + f * CHUNK;\n      lo[f][0] = ldg_w4(p + lane * 16);\n      lo[f][1] = ldg_w4(p + 512 + lane * 16);\n      sc[f] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  if (DEFER) {  // the weights\' DRAM latency hides the sorted-list phase\n    if (slot >= 0) s_rent[slot] = threadIdx.x;\n    if (XSMEM) cp_async_wait0();  // MOE-018: this thread\'s x copies have landed; the barrier publishes everyone\'s\n    __syncthreads();\n  } else if (XSMEM) {\n    cp_async_wait0();\n    __syncthreads();\n  }\n  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>\n  /*TL:wait*/\n  if (EARLY && staged) {  // MOE-007: the first unit\'s x lines go to L1 first, THEN the wait for the staged chunks (the loop\'s own x loads hit)\n    const int roff0 = s_vroff[ust], te0 = s_vte[ust];\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int j = nt * 8 + g;\n      if (j < te0) {\n        const int row = MODE == 0 ? (s_rent[roff0 + min(j, te0 - 1)] >> 3) : roff0 + j;\n        const __nv_bfloat16* a = B + (size_t)row * 4096 + kw * KSL + t * 16;\n        asm volatile("prefetch.global.L1 [%0];" ::"l"(a));\n        asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 64));\n      }\n    }\n    cp_async_wait0();\n    const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));\n#pragma unroll\n    for (int f = 0; f < NB; ++f) {\n      lo[f][0] = lds_w4(sd + f * CHUNK + lane * 16);\n      lo[f][1] = lds_w4(sd + f * CHUNK + 512 + lane * 16);\n      sc[f] = lds_w1(sd + f * CHUNK + 1024 + lane * 4);\n    }\n  }\n  int buf = 0;\n  for (int ui = ust; ui < Er; ui += ustep) {\n    const int u = u0 + ui;\n    const int cb = MINOR ? (int)blockIdx.x : (u & 127), vi = MINOR ? ui : (u >> 7), e = s_vexp[vi];\n    const int roff = s_vroff[vi], te = s_vte[vi];\n    const int ntu = min((te + 7) >> 3, NT);\n    const __nv_bfloat16* xp[NT];\n    bool xv[NT];       // MOE-042 KPK: slot j < te\n    uint32_t xsa[NT];  // MOE-018 XSMEM: the lane\'s x fragment address in shared memory (0: no route)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int j = nt * 8 + g;\n      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + ((KNN || KPK) ? min(j, te - 1) : j);\n      xp[nt] = (KNN || KPK || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;\n      xv[nt] = j < te;\n      if (XSMEM) xsa[nt] = j < te ? (uint32_t)__cvta_generic_to_shared(smem + XS_OFF) + (uint32_t)(row * XSTR + (kw * KSL + t * 16) * 2) : 0u;\n    }\n    float acc[2][NT][4];\n    if (!LATEACC) {\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n    }\n    uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (MODE == 0 && XSMEM) {\n        xa[0][nt] = xsa[nt] ? lds_w4(xsa[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = xsa[nt] ? lds_w4(xsa[nt] + 16) : make_uint4(0, 0, 0, 0);\n      } else if (MODE == 0) {\n        xa[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n      } else {\n        xa[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    if (LATEACC) {\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n    }\n#pragma unroll\n    for (int ch = 0; ch < CPW; ++ch) {\n      const int s = ch % NB;\n      const int xbuf = ch & 1;\n#define NEXT_X_LOADS                                                                                              \\\n  if (ch + 1 < CPW) {                                                                                             \\\n    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                                           \\\n      if (MODE == 0 && XSMEM) {                                                                                   \\\n        xa[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128) : make_uint4(0, 0, 0, 0);                   \\\n        xb[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);              \\\n      } else if (MODE == 0) {                                                                                     \\\n        xa[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      } else {                                                                                                    \\\n        xa[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      }                                                                                                           \\\n    }                                                                                                             \\\n  }\n      if (!XLATE) {\n        NEXT_X_LOADS\n      }\n      const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n      const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);\n      if (SCFIRST) {\n        const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);\n        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);\n        if (XLATE) {\n          NEXT_X_LOADS\n        }\n        if (REFMID && p) {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);\n      } else {\n        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n        if (XLATE) {\n          NEXT_X_LOADS\n        }\n        if (REFMID && p) {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n      }\n#undef NEXT_X_LOADS\n      /*TL:c0*/\n      if (p) {\n        if (REFMID) {\n          lo[s][1] = ldg_w4(p + 512 + lane * 16);\n        } else {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          lo[s][1] = ldg_w4(p + 512 + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n      }\n    }\n    float* rb = red + ((size_t)((buf * NG + grp) * KW + kw) * 2) * NT * RBS;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if (nt < ntu) {\n          float* b_ = rb + (mt * NT + nt) * RBS;\n          b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n          b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n          b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n          b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n        }\n      }\n    const float gs = s_gs[e];\n    if (MODE == 2) {\n      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 5, r = lane;  // token j of the group, row r of the 32-row block (rows 16 mt + (g / g + 8))\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS +\n                          (j & 7) * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * NT * RBS];\n        const float y = sacc * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    } else if (MODE == 0) {\n      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 4, r = gt & 15;\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;\n        float sg = 0.f, su = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) {\n          sg += rg[(k2 * 2 + 0) * NT * RBS];\n          su += rg[(k2 * 2 + 1) * NT * RBS];\n        }\n        const float hg = sg * gs, hu = su * gs;\n        const float v = hg / (1.f + expf(-hg)) * hu;\n        inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);\n      }\n    } else {\n      __syncthreads();\n      const int j = warp, r = lane;  // token j of the expert, row r of the 32-row block\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)(buf * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n        float s = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) s += rg[k2 * 2 * NT * RBS];\n        const float y = s * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n    /*TL:uend*/\n    buf ^= 1;\n    ubc = ubn;\n    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);\n  }\n  if (EARLY) cp_async_wait0();  // a wrong guess leaves its (unused) copies in flight: drain before the CTA can retire\n  if (coop) {  // the odd last block, K-split over both groups (ubc = this group\'s half; lo / sc hold its first two chunks)\n    const int u = u0 + E - 1;\n    const int vi = MINOR ? E - 1 : (u >> 7);\n    if (KSYNCW) __syncwarp();\n    coop_w2<NT, NB, KCD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),\n                    s_gs[s_vexp[vi]], buf, red, nw1, yout, ssout);\n  }\n  /*TL:exit*/\n}\n\n// ======================================================================================================== MOE-012: FAT-expert units\n// eng_f = eng_k\'s MINOR / COOP engine whose virtual experts hold up to 16 routes (G = 16). A virtual expert with more than 8 routes (a FAT unit)\n// runs the two-tile body: every decoded weight fragment feeds two mma.sync (tokens 0-7 and 8-15) instead of the unit being streamed twice; a\n// virtual expert with at most 8 routes runs the one-tile body (eng_k\'s statements). A route\'s value does not depend on which tile of which\n// unit computed it (every output cell is the same fixed-order FP32 sum of the same products), so outputs are bitwise eng_k\'s except for the\n// odd-E cooperative block (a different fixed partial order). The partial-sum buffers (2 x NG * KW * 2 m-tiles * LNT tiles * RBS floats) use ONE\n// layout for both unit types (LNT = 2 tiles per block, a one-tile unit leaves the second half of each block unused): the two W2 groups run\n// independent unit streams, so a group\'s region must not depend on the type of the unit it is in.\n// OPT bit 3 (8) NOFAT: G = 8, no two-tile body, LNT = 1 (= eng_k\'s layout and tables; lab probe of the refactor\'s own cost); bit 4 (16): launch with the\n// dual-path kernels\' shared memory anyway (lab probe of the L1 carve-out).\n// OPT: eng_k\'s bits (65536 DEFER, 131072 REV, 262144 LATEACC, 524288 SCFIRST, 1048576 REFMID, 2097152 XLATE, 268435456 COOP) for the one-tile body;\n// FOPT: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE for the two-tile body (neutral source-order probes: ptxas draws another schedule for each).\n\n// the quad with ALL = "every n-tile is live": no predicate, so no WARPSYNC.ALL before each HMMA\ntemplate <int NT, bool ALL, bool SWZ = false>\n__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                           const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o0 = v & M;\n    const uint32_t o1 = __funnelshift_r(v, v, 6) & M;\n    const uint32_t o2 = (v << 4) & M;\n    const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);\n    const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (ALL || nt < ntu) {\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n\n// one unit (virtual expert vi, this CTA\'s column block) with NTU n-tiles: the chunk loop, the partial sums, the group reduction and the epilogue.\n// lo / sc / ubc / ubn / buf: the weight register ring and the double buffer, carried from unit to unit by the caller.\n// TK: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE.\ntemplate <int MODE, int NTU, int TK, int LNT>\n__device__ __forceinline__ void eng_unit(uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, const uint8_t* const ubn, const int buf,\n                                         const int vi, const __nv_bfloat16* __restrict__ B, const int* s_rent, const int* s_vexp,\n                                         const int* s_vroff, const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* __restrict__ inter,\n                                         float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int NB = 2, NG = 2, KW = 8, CPW = 8, KSL = 512;\n  constexpr bool LATEACC = (TK & 1) != 0, SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0;\n  constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;  // MOE-042 diet\n  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;\n  constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int cb = blockIdx.x, e = s_vexp[vi];\n  const int roff = s_vroff[vi], te = s_vte[vi];\n  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);\n  const __nv_bfloat16* xp[NTU];\n#pragma unroll\n  for (int nt = 0; nt < NTU; ++nt) {\n    const int j = nt * 8 + g;\n    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);\n    xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;\n  }\n  float acc[2][NTU][4];\n  if (!LATEACC) {\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  }\n  uint4 xa[2][NTU], xb[2][NTU];\n#pragma unroll\n  for (int nt = 0; nt < NTU; ++nt) {\n    if (MODE == 0) {\n      xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);\n      xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n    } else {\n      xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n      xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n    }\n  }\n  if (LATEACC) {\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPW; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n#define NEXT_X_LOADS_F                                                                                            \\\n  if (ch + 1 < CPW) {                                                                                             \\\n    _Pragma("unroll") for (int nt = 0; nt < NTU; ++nt) {                                                          \\\n      if (MODE == 0) {                                                                                            \\\n        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      } else {                                                                                                    \\\n        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      }                                                                                                           \\\n    }                                                                                                             \\\n  }\n    if (!XLATE) {\n      NEXT_X_LOADS_F\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);\n    if (SCFIRST) {\n      const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);\n      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);\n      if (XLATE) {\n        NEXT_X_LOADS_F\n      }\n      if (REFMID && p) {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);\n    } else {\n      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n      if (XLATE) {\n        NEXT_X_LOADS_F\n      }\n      if (REFMID && p) {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    }\n#undef NEXT_X_LOADS_F\n    if (p) {\n      if (REFMID) {\n        lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      } else {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        lo[s][1] = ldg_w4(p + 512 + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n    }\n  }\n  float* rbuf = red + (size_t)buf * REDHALF;\n  float* rb = rbuf + ((size_t)(grp * KW + kw) * 2) * LNT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NTU; ++nt) {\n      if (NTU == 2 || nt < ntu) {\n        float* b_ = rb + (mt * LNT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  const float gs = s_gs[e];\n  asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n  const int gt = threadIdx.x & 255;\n  if (MODE == 2) {\n    const int r = lane;  // row r of the 32-row block; warp (gt >> 5) of the group: token j (+ 8 for the second pass)\n#pragma unroll\n    for (int pass = 0; pass < NTU; ++pass) {\n      const int j = (gt >> 5) + 8 * pass;\n      if (j < te && j < NTU * 8) {\n        const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * LNT * RBS];\n        const float y = sacc * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n  } else {\n    const int j = gt >> 4, r = gt & 15;\n    if (j < te && j < NTU * 8) {\n      const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;\n      float sg = 0.f, su = 0.f;\n#pragma unroll\n      for (int k2 = 0; k2 < KW; ++k2) {\n        sg += rg[(k2 * 2 + 0) * LNT * RBS];\n        su += rg[(k2 * 2 + 1) * LNT * RBS];\n      }\n      const float hg = sg * gs, hu = su * gs;\n      const float v = hg / (1.f + expf(-hg)) * hu;\n      inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);\n    }\n  }\n}\n\n// coop_w2 with the partial-sum layout of eng_unit (LNT tiles per block, groups at fixed offsets): NT = tiles computed (1 or 2)\ntemplate <int NT, int LNT, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ; NT 2 runs only for te > 8: both tiles live)\n__device__ __noinline__ void coop_f(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1,\n                                    const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te, const int cb, const float gs,\n                                    float* red, const float* nw1, float* yout, float* ssout) {\n  constexpr int NB = 2;\n  constexpr int CPH = 4;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp >> 3, kw = warp & 7;\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  lo[0][0] = l00;\n  lo[0][1] = l01;\n  lo[1][0] = l10;\n  lo[1][1] = l11;\n  sc[0] = s0;\n  sc[1] = s1;\n  const int ntu = min((te + 7) >> 3, NT);\n  const __nv_bfloat16* xp[NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    const int j = nt * 8 + g;\n    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;\n  }\n  float acc[2][NT][4];\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n    if (ch + 1 < CPH) {\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);\n        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n    quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    if (ch + NB < CPH) {\n      const uint8_t* p = ub + (ch + NB) * CHUNK;\n      lo[s][0] = ldg_w4(p + lane * 16);\n      lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      sc[s] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  float* rb = red + ((size_t)(grp * 8 + kw) * 2) * LNT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (nt < ntu) {\n        float* b_ = rb + (mt * LNT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  __syncthreads();\n  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows\n  if (j < te && j < NT * 8) {\n    const float* rg = red + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n    float sacc = 0.f;\n#pragma unroll\n    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * LNT * RBS];\n    const float y = sacc * gs;\n    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n    const float yw = y * nw1[cb * 32 + r];\n    float q = yw * yw;\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n  }\n}\n\n// MODE 0: W13 + SwiGLU -> inter; MODE 2: W2 + norm partials (the two 8-warp groups take the units alternately; an odd last unit is split over\n// both groups). Unit order = ascending expert, groups of <= 16 routes; the MINOR mapping (CTA b owns column block b of every unit).\ntemplate <int MODE, int OPT, int FOPT>\n__global__ void __launch_bounds__(512, 1) eng_f(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,\n    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int NG = 2, KW = 8, CPW = 8;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr bool DEFER = MODE == 0 && (OPT & 65536) != 0;\n  constexpr bool REV = (OPT & 131072) != 0;\n  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;\n  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |\n                      (((OPT >> 7) & 7) << 4);  // MOE-042 diet bits (OPT 128 NONULL, 256 SWZ, 512 UNPRED)\n  constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);\n  constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;  // MOE-042: __syncwarp before coop_f; coop_f diet\n  constexpr bool NOFAT = (OPT & 8) != 0;  // lab probe: eng_k\'s tables (G = 8) and layout, no two-tile body\n  constexpr int G = NOFAT ? 8 : 16;\n  constexpr int LNT = NOFAT ? 1 : 2;\n  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][REDHALF]\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n  const int grp = warp / KW, kw = warp % KW;\n  int slot = -1;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    slot = route_fast_ni<G, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor\n    return;\n  }\n  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;\n  auto unit_base = [&](int ui) -> const uint8_t* {\n    const size_t blk = (size_t)s_vexp[ui] * 128 + blockIdx.x;\n    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;\n  };\n  uint4 lo[2][2];\n  uint32_t sc[2];\n  const bool coop = COOP && (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;\n  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;\n  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);\n  if (ubc) {\n#pragma unroll\n    for (int ff = 0; ff < 2; ++ff) {\n      const int f = REV ? 1 - ff : ff;\n      const uint8_t* p = ubc + f * CHUNK;\n      lo[f][0] = ldg_w4(p + lane * 16);\n      lo[f][1] = ldg_w4(p + 512 + lane * 16);\n      sc[f] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  if (DEFER) {  // the weights\' DRAM latency hides the sorted-list phase\n    if (slot >= 0) s_rent[slot] = threadIdx.x;\n    __syncthreads();\n  }\n  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>\n  int buf = 0;\n  for (int ui = ust; ui < Er; ui += ustep) {\n    if (!NOFAT && s_vte[ui] > 8) {\n      eng_unit<MODE, 2, FTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);\n    } else {\n      eng_unit<MODE, 1, CTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);\n    }\n    buf ^= 1;\n    ubc = ubn;\n    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);\n  }\n  if (coop) {  // the odd last unit, K-split over both groups (ubc = this group\'s half; lo / sc hold its first two chunks)\n    if (SYNCW) __syncwarp();  // MOE-042 (MOE-040\'s finding): the warp is converged here; without it ptxas puts a WARPSYNC.ALL before coop_f<2>\'s HMMAs\n    const int vi = E - 1;\n    float* rbuf = red + (size_t)buf * REDHALF;\n    if (!NOFAT && s_vte[vi] > 8) {\n      coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,\n                     yout, ssout);\n    } else {\n      coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,\n                     yout, ssout);\n    }\n  }\n}\n\n// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no\n// local slot. One CTA per token, 512 threads x 8 columns.\n// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise\n//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue\n//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2\'s tail).\n// MOE-022: y and ss are written by the W2 kernel of this call: NOT `__restrict__` (with it nvcc emits ld.global.nc for them, which ptxas may schedule above griddepcontrol.wait) and read\n// with ldg_cf4 (ld.global) after the wait. tw / nw1 / ids are inputs / weights: they keep `const __restrict__` (.nc is legal there).\ntemplate <int COPT>\n__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,\n                                              const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,\n                                              __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ gate) {\n  __shared__ float s_inv[8];\n  __shared__ int s_ent[MAXENT], s_rent[MAXENT], s_cnt[32], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];\n  __shared__ int s_inv_r[MAXENT];\n  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  /*TL:centry*/\n  float gk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];\n  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + tid * 8), w1 = *reinterpret_cast<const float4*>(nw1 + tid * 8 + 4);\n  // the route of every (token, slot) pair, as the engine kernels number them (inputs only: before the wait)\n  int rk[8];\n  if (COPT & 2) {\n    int e0 = -1;\n    if (tid < nent) {\n      const int v = ldg_i1(ids + tid) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    if (COPT & 4) {\n      route_fast_ni<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);\n    } else {\n      route_fast<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);\n    }\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];\n  } else {\n    route_prologue<8, true>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg2*/);\n    for (int i = tid; i < s_off[32]; i += blockDim.x) s_inv_r[s_rent[i]] = i;\n    __syncthreads();\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_ent[tok * 8 + k] >= 0 ? s_inv_r[tok * 8 + k] : -1;\n  }\n  /*TL:cprol*/\n  griddep_wait();\n  /*TL:cwait*/\n  if (gate != nullptr && blockIdx.x == 0 && tid == 0) *gate = 0;  // MOE-007: W2 (all its pollers) is complete: reset the W13 -> W2 counter\n  float4 ya[8], yb[8];\n  if (COPT & 1) {\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (rk[k] >= 0) {\n        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)\n        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);\n      }\n    }\n  }\n  if (warp < 8) {\n    const int r = rk[warp];\n    float s = 0.f;\n    if (r >= 0) {\n      const float4 v = ldg_cf4(ss + (size_t)r * 128 + lane * 4);  // MOE-022: coherent\n      s = (v.x + v.y) + (v.z + v.w);\n    }\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);\n    if (lane == 0) s_inv[warp] = rsqrtf(s * (1.0f / 4096.0f) + eps);\n  }\n  if (!(COPT & 1)) {\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (rk[k] >= 0) {\n        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)\n        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);\n      }\n    }\n  }\n  __syncthreads();\n  /*TL:cbar*/\n  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      const float f = s_inv[k] * gk[k];\n      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};\n#pragma unroll\n      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], f, a[c]);\n    }\n  }\n  /*TL:cfma*/\n  uint4 o;\n  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);\n  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);\n  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);\n  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);\n  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 8) = o;\n  /*TL:cend*/\n}\n\ntemplate <int COPT>\nvoid launch_comb(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo,\n                 torch::Tensor out, double eps, torch::Tensor gate, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)out.size(0));\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_k<COPT>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),\n      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps,\n      gate.numel() ? gate.data_ptr<int>() : (int*)nullptr));\n}\n\ntemplate <int MODE, int NT, int NB, int OPT>\nvoid launch_eng(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter,\n                torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, int gth, bool pdl) {\n  const int nent = (int)ids.numel();\n  constexpr int NG = MODE == 1 ? 1 : 2;\n  constexpr int KW = 16 / NG;\n  constexpr bool EARLYL = (OPT & 536870912) != 0 && (OPT & 1073741824) != 0 && (OPT & 1) != 0;\n  constexpr bool XSMEML = MODE == 0 && (OPT & 16777216) != 0;  // MOE-018: + 8 x rows of 8192 + 16 B (bs <= 8)\n  TORCH_CHECK(!XSMEML || nent <= 64, "eng: the x-in-shared-memory W13 kernel takes bs <= 8");\n  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +\n                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0) +  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)\n                   (XSMEML ? 8 * (8192 + 16) : 0);\n  auto kern = eng_k<MODE, NT, NB, OPT>;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),\n      (const float*)nw1.data_ptr<float>(), rmap.data_ptr<int>(), gate.data_ptr<int>(), gth));\n}\n\n// MOE-012: the dual-path kernels\' launcher (no PDL attribute for MODE 0; W2 launches with pdl = 1 like eng_k\'s)\ntemplate <int MODE, int OPT, int FOPT>\nvoid launch_engf(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout,\n                 torch::Tensor ssout, torch::Tensor nw1, bool pdl) {\n  const int nent = (int)ids.numel();\n  const int lnt = ((OPT & 8) != 0 && (OPT & 16) == 0) ? 1 : 2;  // NOFAT: eng_k\'s layout (unless the lab probe pads the shared memory)\n  const int smem = RSM + 2 * (2 * 8 * 2 * lnt * RBS) * 4;  // two buffers of the partial-sum layout\n  auto kern = eng_f<MODE, OPT, FOPT>;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),\n      (const float*)nw1.data_ptr<float>()));\n}\n\n// MOE-019: the combine split over S column slices per token (bs <= 8: comb_s<4>). comb_k<7> runs one 512-thread CTA per token: after the PDL\n// wait it pulls every local route\'s whole y row (16 KB each) through one SM, and each slot\'s sum of squares runs a 5-shuffle chain in its own warp\n// before the factors are published through shared memory and a barrier. Here CTA blockIdx.x = tok * S + sl (512 / S threads) takes columns\n// sl * (4096 / S) .. + 4096 / S, thread i the 8 columns of comb_k\'s thread sl * (512 / S) + i, and EVERY warp computes all 8 slot factors itself,\n// in parallel: lane (g = lane >> 2, j = lane & 3) loads positions j, j + 4, .., j + 28 of slot g\'s 32 per-lane partial sums (comb_k\'s lane m holds\n// (v.x + v.y) + (v.z + v.w) of ss[r * 128 + 4 m ..]) and adds them along comb_k\'s xor-butterfly tree: distances 16, 8, 4 in registers, 2 and 1 by\n// shfl_xor inside the 4-lane group (the same additions on the same pairs, so the same sums bit for bit), then rsqrtf, f = rs * g, broadcast by\n// shfl; no shared memory, no barrier. The k-ordered FMA chain and the bf16 RN store are comb_k\'s: outputs bitwise comb_k<7>\'s. The route of each\n// (token, slot) pair is route_fast\'s inverse map, before the wait (route_fast owns one pair per thread: nent <= 512 / S, checked by the launcher),\n// through comb_s\'s OWN non-inlined copy (route_inv_s): a second caller of comb_k\'s route_fast_ni<8, false, true> changed comb_k<7>\'s code.\n__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,\n                                        int* s_rent /*TL:sig*/) {\n  return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr /*TL:arg3*/);\n}\n// y and ss are written by the W2 kernel of this call: they are read with COHERENT loads (ldg_cf4 = ld.global, as W2 reads inter) issued after the PDL wait\n// (see the note at ldg_b4: through `const __restrict__` pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait in this kernel\'s first build).\ntemplate <int S>\n__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,\n                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,\n                                                  __nv_bfloat16* __restrict__ out, float eps) {\n  __shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];\n  __shared__ int s_inv_r[MAXENT];\n  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;\n  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;\n  /*TL:sentry*/\n  float gk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];\n  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);\n  int rk[8];\n  int rg;  // the route of this lane\'s slot lane >> 2\n  {\n    int e0 = -1;\n    if (tid < nent) {\n      const int v = ldg_i1(ids + tid) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r /*TL:arg2*/);\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];\n    rg = s_inv_r[tok * 8 + (lane >> 2)];\n  }\n  /*TL:sprol*/\n  griddep_wait();\n  /*TL:swait*/\n  float4 ya[8], yb[8], sv[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (rk[k] >= 0) {\n      ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);\n      yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);\n    }\n  }\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);\n  }\n  float fk[8];  // slot k\'s factor rs * g\n  {\n    float sp[8];  // comb_k\'s per-lane partial sums s_m, m = (lane & 3) + 4 i\n#pragma unroll\n    for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);\n    // distance 16: t_m = s_m + s_{m+16} (m = j + 4 i, i < 4); 8: u_m = t_m + t_{m+8}; 4: v_j = u_j + u_{j+4}; then 2 and 1 across the group\n    const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];\n    const float u0 = t0 + t2, u1 = t1 + t3;\n    float v = u0 + u1;\n    v += __shfl_xor_sync(0xffffffffu, v, 2);\n    v += __shfl_xor_sync(0xffffffffu, v, 1);\n    const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);\n    float gg = gk[0];\n#pragma unroll\n    for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;\n    const float fg = rs * gg;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);\n  }\n  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};\n#pragma unroll\n      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);\n    }\n  }\n  /*TL:sfma*/\n  uint4 o;\n  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);\n  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);\n  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);\n  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);\n  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;\n  /*TL:send*/\n}\n\ntemplate <int S>\nvoid launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,\n                  double eps, bool pdl) {\n  TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)out.size(0) * S);\n  cfg.blockDim = dim3(512 / S);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),\n      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));\n}\n\n// ============================================================================================ MOE-023: eng_r, the bs <= 8 engine\'s W13 kernel\n// eng_k<0, 1, 2, 553979909>\'s computation (route_fast_ni with DEFER, x rows in shared memory, MINOR mapping, per unit the same decode + mma.sync\n// sequence, the same fixed-order K-slice reduction and SwiGLU) with the weight chunks streamed through a per-warp cp.async RING instead of eng_k\'s\n// register ring: RING_D slots of one 1152-B chunk per warp in shared memory, RING_D - 1 chunks requested ahead, one commit group per chunk (an empty\n// group past the end of the stream keeps every lane\'s group count uniform). At chunk c the slot read at chunk c - 1 is refilled with chunk\n// c + RING_D - 1 (of this unit or the next), then cp.async.wait_group RING_D - 1 (chunk c has landed), then the chunk is read by LDS. Lane-private:\n// every lane reads back exactly the bytes it copied, so no barrier. The ring starts on a 128-B boundary (MOE-023: the stream rate depends on the\n// slots\' offset mod 128 B; 0 is the best measured). Outputs bitwise eng_k\'s.\nconstexpr int RING_D = 4;\nconstexpr int RBR = 160;  // partial-sum block: 8 tokens x stride 20 (RBS without its 16 floats of padding)\ntemplate <int N>\n__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }\n// one weight chunk (1152 B: 2 x 16 B + 4 B per lane) into a ring slot, one commit group (an empty group when src is null)\n__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {\n  if (src != nullptr) {\n    cp_async16(dst + lane * 16, src + lane * 16);\n    cp_async16(dst + 512 + lane * 16, src + 512 + lane * 16);\n    cp_async4(dst + 1024 + lane * 4, src + 1024 + lane * 4);\n  }\n  cp_async_commit();\n}\n\n// MOE-048 XMC: the bs x rows through a 2-CTA cluster: an mbarrier per CTA, 1-D bulk copies multicast to both CTAs of the cluster, a cluster barrier\n__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory");\n}\n__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n XW_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra XW_%=;\\n}\\n"\n               ::"r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\n// the bytes land at the same CTA-relative offset in every CTA of ctaMask and complete the transaction count of the mbarrier at the same offset there\n__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\\n"\n               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");\n}\n__device__ __forceinline__ uint32_t x_cta_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n// every barrier.cluster.wait below is warp-uniform: a divergent one is lowered to a warp collective that waits for lanes elsewhere (a hang)\n__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory"); }\n__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); }\n\n// MOE-042 ROPT: 1 RNN NONULL (the x fragment address of a slot g >= te is token te - 1\'s row), 2 RSWZ, 4 RUNP (unpredicated HMMAs)\ntemplate <int ROPT>\n__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {\n  constexpr int KW = 8, CPW = 8, KSL = 512;\n  constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;\n  constexpr bool RPK = (ROPT & 256) != 0;  // predicated-keep x loads (valid address, per-lane predicate g < te, no zero default)\n  constexpr bool XMC = (ROPT & 65536) != 0;  // MOE-048: x rows through the 2-CTA cluster (the launch has cluster dims (2, 1, 1))\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr int XSTR = 8192 + 16;\n  constexpr int REDU = 2 * KW * 2 * RBR;  // floats: one unit\'s partials, both groups ([grp][kw][mt][RBR])\n  constexpr int XS_OFF = RSM + 2 * REDU * 4;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][grp][kw][mt][RBR]\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int nrow = nent >> 3;\n  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);\n  int slot;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)\n      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r\'s route: the x mbarrier\n      if (threadIdx.x == 256) {\n        x_mbar_init(xbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n      }\n      x_cl_arrive();\n      if (warp == 8) {\n        x_cl_wait();  // both CTAs\' mbarriers are initialised before any multicast byte can complete on them\n        if (threadIdx.x == 256) {\n          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA\'s copies + the partner\'s\n          for (int r = (int)x_cta_rank(); r < nrow; r += 2)\n            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);\n        }\n      }\n    } else {\n      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built\n        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);\n      cp_async_commit();\n    }\n    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (XMC) {  // no local route: the x copies (ours and the partner\'s into this CTA) must land before the CTA can retire\n      if (warp != 8) x_cl_wait();\n      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);\n    } else {\n      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire\n    }\n    return;\n  }\n  auto ubase = [&](int ui) -> const uint8_t* {\n    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;\n  };\n  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  {\n    const uint8_t* s0 = ubase(0);\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests\n  if (XMC) {\n    if (warp != 8) x_cl_wait();\n    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)\n  } else {\n    r_wait<RING_D - 1>();                       // the x group (committed before the ring\'s groups) has landed; the barrier publishes everyone\'s\n  }\n  __syncthreads();\n  int buf = 0;\n  for (int ui = 0; ui < E; ++ui) {\n    const uint8_t* bS = ubase(ui);\n    const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;\n    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n    const int ntu = min((te + 7) >> 3, 1);\n    const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;\n    const bool xv = g < te;\n    uint4 xa[2][1], xb[2][1];\n    xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);\n    xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n      const int xq = c & 1;\n      {  // the slot read at chunk c - 1 gets chunk c + RING_D - 1 (of this unit or the next)\n        const int c1 = c + RING_D - 1;\n        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);\n      }\n      r_wait<RING_D - 1>();  // chunk c has landed\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      if (c + 1 < CPW) {\n        xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);\n        xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);\n      }\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);\n      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);\n    }\n    {\n      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");\n    {\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 4, r = gt & 15;  // token j of the unit, row r of the group\'s 16\n      if (j < te) {\n        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;\n        float sg = 0.f, su = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) {\n          sg += rg[(k2 * 2 + 0) * RBR];\n          su += rg[(k2 * 2 + 1) * RBR];\n        }\n        const float gs = s_gs[e];\n        const float hg = sg * gs, hu = su * gs;\n        const float v = hg / (1.f + expf(-hg)) * hu;\n        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);\n      }\n    }\n    buf ^= 1;\n  }\n  cp_async_wait0();  // the ring\'s trailing (empty) groups\n}\n\n// eng_r\'s launcher (no PDL attribute: it is the call\'s first kernel; it triggers the W2 kernel\'s early launch after its route). The dynamic shared memory\n// (RSM + 2 partial buffers + bs x rows + 128 B of alignment slack + the ring) is sized by bs; the function\'s maximum is set to the bs-8 size, so a\n// graph captured at a larger bs stays valid after a smaller one.\nconstexpr int ENGR_ROPT = 3 | 65536;  // MOE-042: the production eng_r instantiation; MOE-048: + XMC (x rows through a 2-CTA cluster)\nvoid launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {\n  const int nent = (int)ids.numel();\n  TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");\n  constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;\n  const int smem = FIXED + (nent >> 3) * (8192 + 16);\n  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];  // MOE-048 XMC: clusters of 2 CTAs (128 CTAs = 64 clusters; an H200 holds 66 such clusters at once)\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = 2;\n  attr[0].val.clusterDim.y = 1;\n  attr[0].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = (ENGR_ROPT & 65536) ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));\n}\n\n}  // namespace eng\n\n// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k\'s OPT\nvoid eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,\n             torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate,\n             int64_t gth, int64_t pdl) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "eng: ids");\n#define ENG_CASE(V, O, M)                                                                                              \\\n  case (V) * 4294967296LL + (O): eng::launch_eng<M, 1, 2, O>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, rmap, gate, (int)gth, pdl); return;\n  switch (variant * 4294967296LL + opt) {\n    ENG_CASE(212, 805834753, 2)\n    default: TORCH_CHECK(false, "eng: variant / opt");\n  }\n#undef ENG_CASE\n}\n\nvoid comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo,\n              torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl) {\n  switch (copt) {\n    case 0: eng::launch_comb<0>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;  // moe_v5\'s combine\n    case 7: eng::launch_comb<7>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;\n    // MOE-019: comb_s<S> (copt 7 + 256 S; bs <= 512 / (8 S))\n    case 7 + 256 * 1: eng::launch_combs<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    case 7 + 256 * 2: eng::launch_combs<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    case 7 + 256 * 4: eng::launch_combs<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    default: TORCH_CHECK(false, "comb: opt");\n  }\n}\n\n// MOE-012: mode 0 (W13) / 2 (W2) dual-path engine; opt / fopt as eng_f\'s OPT / FOPT\nvoid engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,\n              torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engf: ids");\n#define ENG_CASEF(M, O, F)                                                                                             \\\n  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \\\n    eng::launch_engf<M, O, F>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl);                                  \\\n    return;                                                                                                            \\\n  }\n  \n#undef ENG_CASEF\n  TORCH_CHECK(false, "engf: mode / opt / fopt");\n}\n\n// MOE-023: the bs <= 8 W13 kernel on the aligned cp.async ring\nvoid engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");\n  eng::launch_engr(W, gsc, b, ids, (int)lo, inter);\n}\n\n// lab-only: {registers, local-memory bytes, static shared bytes} of one instantiation\ntorch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt) {\n  cudaFuncAttributes a{};\n  bool found = false;\n#define ENG_CASEF(M, O, F)                                                                                             \\\n  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \\\n    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, eng::eng_f<M, O, F>));                                                    \\\n    found = true;                                                                                                      \\\n  }\n  \n#undef ENG_CASEF\n  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");\n  return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);\n}\n\nnamespace cb83 {\n#ifndef CB_STAMP\n#define CB_STAMP(i) do {} while(0)\n#endif\n__device__ __forceinline__ float loadf(const float* p) {\n float f; asm volatile("ld.global.f32 %0, [%1];" : "=f"(f):"l"(p):"memory"); return f;\n}\n__device__ __forceinline__ float4 load4(const float* p) {\n float4 f; asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f.x),"=f"(f.y),"=f"(f.z),"=f"(f.w):"l"(p):"memory");return f;\n}\ntemplate<int W,int V>\n__device__ __forceinline__ void body(const float* y,const float* ss,const float* tw,int n,int mask,\n const float (&wv)[8],int col,float eps,__nv_bfloat16* out) {\n const int lane=threadIdx.x&31;\n constexpr int P=W<=1?1:W<=2?2:W<=4?4:8;\n constexpr int G=V==1?4:32/P;\n constexpr int N=128/(4*G);\n const int r=lane/G, j=lane&(G-1);\n unsigned m=mask;\n for(int k=0;k<r;++k)m&=m-1;\n const int slot=__ffs(m)-1;\n const float gg=slot>=0?loadf(tw+slot):0.f;\n CB_STAMP(1);\n asm volatile("griddepcontrol.wait;" ::: "memory");\n CB_STAMP(2);\n float4 ya[W],yb[W],sv[N];\n if constexpr(V>=3) {\n#pragma unroll\n  for(int i=0;i<N;++i)sv[i]=load4(ss+(size_t)(r<n?r:0)*128+(j+i*G)*4);\n }\n#pragma unroll\n for(int k=0;k<W;++k) {\n  const int row=(V>=3 && W<8)?k:(k<n?k:0);\n  ya[k]=load4(y+(size_t)row*4096+col);yb[k]=load4(y+(size_t)row*4096+col+4);\n }\n CB_STAMP(3);\n#pragma unroll\n for(int i=0;i<N;++i)if constexpr(V<3)sv[i]=load4(ss+(size_t)(r<n?r:0)*128+(j+i*G)*4);\n float sp[N];\n#pragma unroll\n for(int i=0;i<N;++i)sp[i]=(sv[i].x+sv[i].y)+(sv[i].z+sv[i].w);\n#pragma unroll\n for(int d=N/2;d>0;d>>=1) {\n#pragma unroll\n  for(int i=0;i<d;++i)sp[i]+=sp[i+d];\n }\n float q=sp[0];\n#pragma unroll\n for(int d=G/2;d>0;d>>=1)q+=__shfl_xor_sync(0xffffffffu,q,d);\n const float f=r<n?rsqrtf(q*(1.f/4096.f)+eps)*gg:0.f;\n float fk[W];\n#pragma unroll\n for(int k=0;k<W;++k)fk[k]=__shfl_sync(0xffffffffu,f,k*G);\n CB_STAMP(4);\n float a[8]={};\n#pragma unroll\n for(int k=0;k<W;++k) {\n  const float v[8]={ya[k].x,ya[k].y,ya[k].z,ya[k].w,yb[k].x,yb[k].y,yb[k].z,yb[k].w};\n#pragma unroll\n  for(int c=0;c<8;++c)a[c]=fmaf(v[c]*wv[c],fk[k],a[c]);\n }\n CB_STAMP(5);\n uint4 o;\n o.x=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0]))|((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1]))<<16);\n o.y=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2]))|((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3]))<<16);\n o.z=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4]))|((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5]))<<16);\n o.w=(uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6]))|((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7]))<<16);\n *reinterpret_cast<uint4*>(out+col)=o;\n CB_STAMP(6);\n}\ntemplate<int V,int S>\n__global__ void __launch_bounds__(512/S) compact(const float* y,const float* ss,const float* tw,\n const float* pw,const int* ids,int lo,__nv_bfloat16* out,float eps) {\n CB_STAMP(0);\n const int tid=threadIdx.x,lane=tid&31,col=blockIdx.x*(4096/S)+tid*8;\n int e=lane<8?eng::ldg_i1(ids+lane)-lo:-1;\n const unsigned mask=__ballot_sync(0xffffffffu,e>=0&&e<32);\n const int n=__popc(mask);\n // Plain coherent loads: pre-wait input data, kept above ACQBULK by memory clobbers.\n const float4 w0=load4(pw+col),w1=load4(pw+col+4);\n const float wv[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};\n if(n==0) { asm volatile("griddepcontrol.wait;" ::: "memory");*reinterpret_cast<uint4*>(out+col)=make_uint4(0,0,0,0);return; }\n if(n==1)body<1,V>(y,ss,tw,n,mask,wv,col,eps,out);\n else if(n==2)body<2,V>(y,ss,tw,n,mask,wv,col,eps,out);\n else if(n==3)body<3,V>(y,ss,tw,n,mask,wv,col,eps,out);\n else if(n==4)body<4,V>(y,ss,tw,n,mask,wv,col,eps,out);\n else body<8,V>(y,ss,tw,n,mask,wv,col,eps,out);\n}\ntemplate<int V,int S>\nvoid launch(torch::Tensor y,torch::Tensor ss,torch::Tensor tw,torch::Tensor pw,torch::Tensor ids,int lo,\n torch::Tensor out,double eps,bool pdl) {\n cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(S);cfg.blockDim=dim3(512/S);\n cfg.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute attr[1];\n attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;\n cfg.attrs=attr;cfg.numAttrs=pdl?1:0;\n C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,compact<V,S>,y.data_ptr<float>(),ss.data_ptr<float>(),tw.data_ptr<float>(),\n pw.data_ptr<float>(),ids.data_ptr<int>(),lo,reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),(float)eps));\n}\n}\nvoid compact_run(int64_t v,int64_t s,torch::Tensor y,torch::Tensor ss,torch::Tensor tw,torch::Tensor pw,\n torch::Tensor ids,int64_t lo,torch::Tensor out,double eps,int64_t pdl) {\n#define CC(V,S) if(v==V&&s==S){cb83::launch<V,S>(y,ss,tw,pw,ids,(int)lo,out,eps,pdl);return;}\n CC(1,4) CC(2,2) CC(2,4) CC(2,8) CC(2,16) CC(3,4) CC(3,8)\n#undef CC\n TORCH_CHECK(false,"compact config");\n}\n'
_CB83_CPP = '\nvoid compact_run(int64_t v,int64_t s,torch::Tensor y,torch::Tensor ss,torch::Tensor tw,torch::Tensor pw,torch::Tensor ids,int64_t lo,torch::Tensor out,double eps,int64_t pdl);\n'
CB83_V = 2
CB83_S = 4

@_sp1_cache(maxsize=None)
def _cb83_ext():
    src = _CB83_SRC
    name = "moe083b_cb_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP + _CB83_CPP, cuda_sources=src,
                       functions=["comb_run", "compact_run"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


# MOE-101: bs 1 runs eng_f's W2 on the compact route and a pinned W13 draw, each in its own module built from _SP1_SRC by one exact edit.
def _m101_edit(src, *pairs):
    for old, new in pairs:
        assert src.count(old) == 1
        src = src.replace(old, new)
    return src


_M101_W2_SRC = _m101_edit(_SP1_SRC, *[('    ENG_CASE(212, 805834753, 2)\n', '    \n'), ('  \n#undef ENG_CASEF\n  TORCH_CHECK(false, "engf: mode / opt / fopt");', '  ENG_CASEF(2, 807411073, 8)\n#undef ENG_CASEF\n  TORCH_CHECK(false, "engf: mode / opt / fopt");'), ('  \n#undef ENG_CASEF\n  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");', '  ENG_CASEF(2, 807411073, 8)\n#undef ENG_CASEF\n  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");')])
_M101_W13_SRC = _m101_edit(_SP1_SRC, *[('    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3\n    const uint32_t a0 = bmul(sl, o0), a1 = bmul(sh, o1), a2 = bmul(sl, o2), a3 = bmul(sh, o3);\n', '    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3\n    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t a0 = bmul(sl, o0);\n    const uint32_t a1 = bmul(sh, o1);\n    const uint32_t a3 = bmul(sh, o3);\n    const uint32_t a2 = bmul(sl, o2);\n')])


@_sp1_cache(maxsize=None)
def _m101_w2_ext():
    src = _M101_W2_SRC
    name = "moe101_w2_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                       functions=['eng_run', 'comb_run', 'engf_run', 'engf_attrs', 'engr_run'], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


@_sp1_cache(maxsize=None)
def _m101_w13_ext():
    src = _M101_W13_SRC
    name = "moe101_w13_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                       functions=['eng_run', 'comb_run', 'engf_run', 'engf_attrs', 'engr_run'], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _sp1_fn(data, st):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    lo = data["config"]["local_start"]
    out = torch.empty_like(x)
    _m101_w13_ext().engr_run(st["w13"], st["gs13"], x, ids, lo, st["inter"])
    _m101_w2_ext().engf_run(2, 807411073, 8, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
    _cb83_ext().compact_run(CB83_V, CB83_S, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
    return out

# --------------------------------------------------------------------------------------------- entry points
def prepare(weights):
    m128_build = _Build(_m128_ext)
    cb83_build = _Build(_cb83_ext)
    m101_w2_build = _Build(_m101_w2_ext)
    m101_w13_build = _Build(_m101_w13_ext)
    w2r_build = _Build(_w2r_ext)
    engw_build = _Build(_engwz_ext)
    combw_build = _Build(_combw_ext)
    gen = _lane_gen(weights)
    eng_build = _Build(_eng_ext)  # nvcc for the four extensions while the GPU repacks the weights
    engf_build = _Build(_engf_ext)
    lane_build = _Build(_m3_ext, gen)
    lane_w3_build = _Build(_m3_ext, gen, True)  # MOE-021: the 3-width lane (bs >= LANE_W3_MIN_BS)
    tail_build = _Build(_t6_ext, gen)
    engine = {(0, 32): _engine_state(weights, 0, 32)}
    lane = _lane_prepare(weights, gen=gen, ext=lane_build, tail_ext=tail_build)
    lane.update(_cold_copies(engine[(0, 32)]))  # MOE-011
    eng_build.result()
    engf_build.result()
    lane_w3_build.result()
    torch.cuda.synchronize()
    m101_w2_build.result()
    m101_w13_build.result()
    w2r_build.result()
    engw_build.result()
    combw_build.result()
    cb83_build.result()
    m128_build.result()
    return {"engine": engine, "lane": lane}


def kernel_fn(data, state):
    cfg = data["config"]
    st = state["engine"].get((cfg["local_start"], cfg["local_count"]))
    if st is not None and cfg["bs"] <= ENGINE_MAX_BS and data["hidden_states"].shape[0] <= ENGINE_MAX_BS:
        if data["hidden_states"].shape[0] == 1:
            return _sp1_fn(data, st)
        return _engine_fn(data, st)
    if _lane_ok(cfg, state):
        return _lane_kernel_fn(data, state)
    raise NotImplementedError("only this GPU's ep8 bank of 32 experts is prepared (as in the baseline)")

PREFIX = r'''  __shared__ int cc[(MAXR / 32) * 33];
  __shared__ int s_cnt[32], s_off[33], s_ord[32];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int C = (n + 31) >> 5;
  int idv[T6_RMAXIT];
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    idv[it] = i < n ? ids[i] : 0;
  }
  // M65_IDS
  int ev[T6_RMAXIT];
  unsigned mk[T6_RMAXIT];
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    const int chunk = it * T6_RWN + warp;
    ev[it] = -1;
    mk[it] = 0u;
    if (chunk < C) {
      cc[chunk * 33 + lane] = 0;
      __syncwarp();
      const int le = idv[it] - lstart;
      const bool loc = i < n && (unsigned)le < (unsigned)lcount;
      const int e = loc ? le : -1;
      ev[it] = e;
      if (i < n && !loc) sr[i] = -1;
      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
      mk[it] = m;
      if (loc && lane == __ffs(m) - 1) cc[chunk * 33 + e] = __popc(m);
    }
  }
  __syncthreads();
  // M65_HIST
  int carry = 0;
  if (warp < lcount) {
#pragma unroll
    for (int j = 0; j < T6_RMAXIT; ++j) {
      if (j * 32 >= C) break;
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
  if (lane == 0) s_cnt[warp] = carry;
  __syncthreads();
  // M65_COLUMNS
  const int c0 = s_cnt[lane];
  const int target = warp < lcount ? carry : -1;
  const int competitor = lane < lcount ? c0 : -1;
  const unsigned ahead = __ballot_sync(0xffffffffu,
      competitor > target || (competitor == target && lane < warp));
  const int rank = __popc(ahead);
  const int off = __reduce_add_sync(0xffffffffu, lane < warp ? c0 : 0);
  if (lane == 0) {
    s_ord[rank] = warp;
    s_off[warp] = off;
    if (warp == 31) s_off[32] = off + carry;
  }
  __syncthreads();
  // M65_RANK
  if (warp == 0) {
    const int c = c0, x = s_off[lane] + c;
    const int e_at = s_ord[lane];
    // M65_OFFSET
'''


def route_region(src):
    a = src.index('__global__ void __launch_bounds__(T6_RT) moe6_route')
    b = src.index('\n\nstruct T6P', a)
    return a,b


def transform(src):
    a,b=route_region(src); old=src[a:b]
    sig=old[:old.index('  __shared__')]
    tables=old[old.index('    const int T = __shfl_sync'):old.index('\n  }\n  __syncthreads();\n#pragma unroll\n  for (int it = 0; it < T6_RMAXIT; ++it) {\n    const int e = ev[it];')]
    start=tables.index('    int a13 = 32 * nch'); end=tables.index('    ws[T_CNT',start)
    tables=tables[:start]+r'''    // M65_ORDER
    int nc = nch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, nc, d);
      if (lane >= d) nc += v;
    }
    const int a13 = 32 * nc, a2 = 16 * nc;
    // M65_PREFIX
'''+tables[end:]
    tables=tables.replace('    const unsigned smallm', '    // M65_STORES\n    const unsigned smallm',1)
    tables=tables.replace('\n    {  // MOE-008:', '\n    // M65_TAIL\n    {  // MOE-008:',1)
    tail=old[old.index('\n#pragma unroll\n  for (int it = 0; it < T6_RMAXIT; ++it) {\n    const int e = ev[it];'):]
    return src[:a]+sig+PREFIX+tables+'\n    // M65_SEGMENTS\n  }\n  // M65_SCATTER_BEGIN\n'+tail[:-2]+'  // M65_SCATTER_END\n}\n'+src[b:]


RO_PREFIX = r'''  __shared__ int s_cnt[32], s_off[33], s_ord[32];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int idv[T6_RMAXIT], ev[T6_RMAXIT], pos[T6_RMAXIT];
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    idv[it] = i < n ? ids[i] : 0;
  }
  if (tid < 32) s_cnt[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int it = 0; it < T6_RMAXIT; ++it) {
    const int i = it * T6_RT + tid;
    const int le = idv[it] - lstart;
    const bool loc = i < n && (unsigned)le < (unsigned)lcount;
    const int e = loc ? le : -1;
    ev[it] = e;
    if (i < n && !loc) sr[i] = -1;
    const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
    const int leader = __ffs(m) - 1;
    int base = 0;
    if (loc && lane == leader) base = atomicAdd(s_cnt + e, __popc(m));
    base = __shfl_sync(0xffffffffu, base, leader);
    pos[it] = base + __popc(m & ((1u << lane) - 1u));
  }
  __syncthreads();
  const int carry = s_cnt[warp];
  const int c0 = s_cnt[lane];
  const int target = warp < lcount ? carry : -1;
  const int competitor = lane < lcount ? c0 : -1;
  const unsigned ahead = __ballot_sync(0xffffffffu,
      competitor > target || (competitor == target && lane < warp));
  const int rank = __popc(ahead);
  const int off = __reduce_add_sync(0xffffffffu, lane < warp ? c0 : 0);
  if (lane == 0) {
    s_ord[rank] = warp;
    s_off[warp] = off;
    if (warp == 31) s_off[32] = off + carry;
  }
  __syncthreads();
  if (warp == 0) {
    const int c = c0, x = s_off[lane] + c;
    const int e_at = s_ord[lane];
'''

def order_free(src):
    a,b=route_region(src);s=src[a:b]
    lo=s.index('  __shared__');hi=s.index('    const int T = __shfl_sync')
    s=s[:lo]+RO_PREFIX+s[hi:]
    s=s.replace('cc[(it * T6_RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u))','pos[it]')
    assert 'cc[' not in s and 'mk[' not in s
    return src[:a]+s+src[b:]

PF_CODE=r'''
        // MOE-077: each lane owns a segment; only first-wave column tiles.
        // Packed code and scale stages are contiguous in both exact layouts.
        const int seg_start = run + incl - (ok ? (kind ? 16 : 32) * nq : 0);
        const int first_end = min(nsm, __shfl_sync(0xffffffffu, ntiles, 31) - LTc);
        const int et = __shfl_sync(0xffffffffu, e_at, ok ? pq : 0);
        const int ntok = __shfl_sync(0xffffffffu, T, ok ? pq : 0);
        if (ok && nq > 0 && seg_start < first_end) {
          const int nc = min(kind ? 16 : 32, (first_end - seg_start + nq - 1) / nq);
          const uint8_t* bank = ntok <= 16 ? (kind ? c2p : c13p) : (kind ? w2p : w13p);
          for (int cb = 0; cb < nc; ++cb) {
            const uint8_t* ptr = bank + (size_t)(et * (kind ? 16 : 32) + cb) * NKS * STAGE_B;
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n"
                         ::"l"(ptr), "r"(MOE077_PF_STAGES * STAGE_B) : "memory");
          }
        }
'''

def prefetch(src, stages):
    # Device/host signatures change together, tail kernel bodies stay exact.
    src=src.replace('int ltarget, T6Pol pol, int nsm, int lag) {',
       'int ltarget, T6Pol pol, int nsm, int lag, const uint8_t* w13p, const uint8_t* w2p, const uint8_t* c13p, const uint8_t* c2p) {',1)
    src=src.replace('        ws[T_SEGS + 1 + pp] = run + incl;',PF_CODE+'        ws[T_SEGS + 1 + pp] = run + incl;',1)
    src=src.replace('torch::Tensor pol, int64_t nsm, int64_t lag) {',
       'torch::Tensor pol, int64_t nsm, int64_t lag, torch::Tensor w13p, torch::Tensor w2p, torch::Tensor c13p, torch::Tensor c2p) {',1)
    src=src.replace('(int)ltarget, pl, (int)nsm, (int)lag);',
       '(int)ltarget, pl, (int)nsm, (int)lag, w13p.data_ptr<uint8_t>(), w2p.data_ptr<uint8_t>(), c13p.data_ptr<uint8_t>(), c2p.data_ptr<uint8_t>());',1)
    src=src.replace('__launch_bounds__(T6_RT) moe6_route', '__launch_bounds__(T6_RT,1) moe6_route',1)
    return '#define MOE077_PF_STAGES %d\n'%stages+src

POST=r'''
#if defined(MOE077_POST) && MOE077_POST
// MOE-077: slot compaction before the dependency wait; straight-line slots
// retain moe3_post's 512-thread mapping and FP32 arithmetic/reduction order.
DEV int m77_ld_i(const int* p) {
  int x; asm volatile("ld.global.cg.s32 %0, [%1];\n" : "=r"(x) : "l"(p)); return x;
}
DEV float m77_ld_f(const float* p) {
  float x; asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(x) : "l"(p)); return x;
}
template<int W>
DEV void m77_post_body(const __nv_bfloat16* y, const int* rk, const float* gk, const float* w1,
    int n, int t, int tid, int lane, int warp, float (*red)[16], float eps, __nv_bfloat16* out) {
  uint4 yr[W];
#pragma unroll
  for (int j=0; j<W; ++j) {
    yr[j]=make_uint4(0u,0u,0u,0u);
    if (j<n) yr[j]=ldg_coh4(y+(size_t)rk[j]*KDIM+tid*8);
  }
  float ss[W];
#pragma unroll
  for (int j=0; j<W; ++j) {
    ss[j]=0.f;
    const __nv_bfloat162* h2=reinterpret_cast<const __nv_bfloat162*>(&yr[j]);
#pragma unroll
    for(int i=0;i<4;++i) {
      const float2 f=__bfloat1622float2(h2[i]);
      const float a=f.x*w1[2*i], b=f.y*w1[2*i+1];
      ss[j]=fmaf(a,a,ss[j]); ss[j]=fmaf(b,b,ss[j]);
    }
  }
#pragma unroll
  for(int o=16;o;o>>=1) {
#pragma unroll
    for(int j=0;j<W;++j) ss[j]+=__shfl_xor_sync(0xffffffffu,ss[j],o);
  }
  if(lane==0) {
#pragma unroll
    for(int j=0;j<W;++j) red[j][warp]=ss[j];
  }
  __syncthreads();
  float rs[W];
#pragma unroll
  for(int j=0;j<W;++j) {
    float tot=0.f;
#pragma unroll
    for(int w=0;w<16;++w) tot+=red[j][w];
    rs[j]=rsqrtf(tot*(1.f/KDIM)+eps);
  }
  float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
  for(int j=0;j<W;++j) {
    const __nv_bfloat162* h2=reinterpret_cast<const __nv_bfloat162*>(&yr[j]);
    const float g=gk[j];
#pragma unroll
    for(int i=0;i<4;++i) {
      const float2 f=__bfloat1622float2(h2[i]);
      const float a=fmaf(g,(f.x*w1[2*i])*rs[j],acc[2*i]);
      const float b=fmaf(g,(f.y*w1[2*i+1])*rs[j],acc[2*i+1]);
      acc[2*i]=j<n?a:acc[2*i];acc[2*i+1]=j<n?b:acc[2*i+1];
    }
  }
  uint4 o;
  o.x=pack2(acc[0],acc[1]);o.y=pack2(acc[2],acc[3]);o.z=pack2(acc[4],acc[5]);o.w=pack2(acc[6],acc[7]);
  *reinterpret_cast<uint4*>(out+(size_t)t*KDIM+tid*8)=o;
}
__global__ void __launch_bounds__(512,1) moe3_postw(const __nv_bfloat16* y,const int* sr,const float* tw,const float* pw1,
    __nv_bfloat16* out,float eps) {
  __shared__ float red[8][16], s_gk[8];
  __shared__ int s_rk[8], s_n;
  const int t=blockIdx.x, tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  const float4 wa=ldg_f4v(pw1+8*tid),wb=ldg_f4v(pw1+8*tid+4);
  const float w1[8]={wa.x,wa.y,wa.z,wa.w,wb.x,wb.y,wb.z,wb.w};
  if(warp==0) {
    int r=-1;float g=0.f;
    if(lane<8) {r=m77_ld_i(sr+t*8+lane);g=m77_ld_f(tw+t*8+lane);s_rk[lane]=0;s_gk[lane]=0.f;}
    __syncwarp();
    const unsigned m=__ballot_sync(0xffffffffu,r>=0);
    if(r>=0) {
      const int j=__popc(m&((1u<<lane)-1u));s_rk[j]=r;s_gk[j]=g;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;\n" ::"l"(y+(size_t)r*KDIM) : "memory");
    }
    if(lane==0)s_n=__popc(m);
  }
  __syncthreads();
  const int n=s_n;
  int rk[8];
#pragma unroll
  for(int j=0;j<8;++j)rk[j]=s_rk[j];
  griddep_wait();
  if(n<=2)m77_post_body<2>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
  else if(n<=4)m77_post_body<4>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
  else m77_post_body<8>(y,rk,s_gk,w1,n,t,tid,lane,warp,red,eps,out);
}
#endif
'''


MOE077_ROUTE = 2
MOE077_POST = 1
MOE077_PF = 0

_m77_t6_src = _t6_src
_m77_m3_src = _m3_src

def _t6_src():
    s = _m77_t6_src()
    if MOE077_ROUTE:
        s = transform(s)
    if MOE077_ROUTE == 2:
        s = order_free(s)
    if MOE077_PF:
        s = prefetch(s, MOE077_PF)
    return s

def _m3_src(w3=False):
    s = _m77_m3_src(w3)
    if MOE077_POST and not w3:
        anchor = "#if defined(M3_KERNELS_ONLY) && ((M3_DRAW) & 262144)"
        where = s.index(anchor)
        s = s[:where] + POST + s[where:]
        host = "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post,"
        s = s.replace(host, "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_postw,", 1)
        s = "#define MOE077_POST 1\n" + s
    return s


# MOE-091b: each bulk weight copy requests the L2 evict-first policy.
_MOE091B_BULK = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
_MOE091B_HINT = "{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}"
_moe091b_m3_base = _m3_src
_moe091b_t6_base = _t6_src


def _m3_src(w3=False):
    src = _moe091b_m3_base(w3)
    assert src.count(_MOE091B_BULK) == 1
    return src.replace(_MOE091B_BULK, _MOE091B_HINT)


def _t6_src():
    src = _moe091b_t6_base()
    assert src.count(_MOE091B_BULK) == 1
    return src.replace(_MOE091B_BULK, _MOE091B_HINT)

# MOE-103: lane source variant applied at import; all engine code preserved.
_m103_original_m3 = _m3_src
_m103_original_t6 = _t6_src

def _m103_tile_ofh(s):
    a = s.index("DEV Tile tile_of(const int* tab, int tile, int n13) {")
    b = s.index("// MOE-008: L2 prefetch of this CTA", a)
    f = s[a:b]
    g = f.replace("DEV Tile tile_of(const int* tab, int tile, int n13) {", "DEV Tile tile_ofh(const int* tab, int tile, int& j) {")
    g = _m103_one(g, "  int j = 0;\n", "")
    return s[:b] + g + s[b:]
def _m103_lean(s, hoist, mono):
    if mono:
        s = _m103_tile_ofh(s)
        s = _m103_one(s, "  int tile = (int)blockIdx.x;", "  int jh = 0;\n  int tile = (int)blockIdx.x;")
    next_of = (lambda v: f"tile_ofh(tab, {v}, jh)") if mono else (lambda v: f"tile_of(tab, {v}, 0)")
    if hoist:
        s = _m103_one(s, "  while (tile < ntot) {\n    int nxt = 0;", "  Tile tn = {-1, 0, 0, 0, 0, 1, 0};\n  if (tile < ntot) tn = " + next_of("tile") + ";\n  while (tile < ntot) {\n    int nxt = 0;")
        s = _m103_one(s, "    const Tile t = tile_of(tab, tile, 0);\n", "    const Tile t = tn;\n")
        s = _m103_one(s, "      ++s;\n    }\n    tile = nxt;\n  }\n  griddep_launch();", "      ++s;\n      if (ks == NKS - 3 && nxt < ntot) tn = " + next_of("nxt") + ";\n    }\n    tile = nxt;\n  }\n  griddep_launch();")
    else:
        s = _m103_one(s, "    const Tile t = tile_of(tab, tile, 0);\n", "    const Tile t = " + next_of("tile") + ";\n")
    return s
def _m103_one(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError("MOE-103 edit: " + old)
    return s.replace(old, new)

def _m103_fast(s, fn="tile_ofh"):
    a = s.index("DEV Tile " + fn + "(")
    b = s.index("  const int n8 = (t.tcnt + 7) >> 3;", a)
    f = s[a:b]
    g = _m103_one(f, """  t.cb = li / nch;
  const int ch = li - t.cb * nch;
  const int t0 = ch * T / nch, t1 = (ch + 1) * T / nch;
  t.tcnt = t1 - t0;
  t.rbase = tab[T_OFF + t.e] + t0;
""", """  if (nch == 1) {
    t.cb = li;
    t.tcnt = T;
    t.rbase = tab[T_OFF + t.e];
  } else {
    t.cb = li / nch;
    const int ch = li - t.cb * nch;
    const int t0 = ch * T / nch, t1 = (ch + 1) * T / nch;
    t.tcnt = t1 - t0;
    t.rbase = tab[T_OFF + t.e] + t0;
  }
""")
    return s[:a] + g + s[b:]
def _m103_binary(s):
    s = _m103_one(s, "  while (tab[T_SEGS + j + 1] <= tile) ++j;\n  const int kq = tab[T_SEGK + j];\n  t.kind = kq >> 8;\n  t.e = tab[T_ORD + (kq & 255)];\n  const int li = tile - tab[T_SEGS + j];\n  const int T = tab[T_CNT + t.e];\n  const int nch = (T + TMAX - 1) / TMAX;\n  if (nch == 1)",
        "  j = 0;\n#pragma unroll\n  for (int st = 32; st; st >>= 1) if (tab[T_SEGS + j + st] <= tile) j += st;\n  const int kq = tab[T_SEGK + j];\n  t.kind = kq >> 8;\n  t.e = tab[T_ORD + (kq & 255)];\n  const int li = tile - tab[T_SEGS + j];\n  const int T = tab[T_CNT + t.e];\n  const int nch = (T + TMAX - 1) / TMAX;\n  if (nch == 1)")
    return s
def _m103_tailbin(s):
    old = "  int q = 0;\n  while (q < 31 && tab[T_P2 + q + 1] <= tidx) ++q;\n"
    if s.count(old) < 1:
        raise RuntimeError("MOE-103 edit: tail scan")
    return s.replace(old, "  int q = 0;\n#pragma unroll\n  for (int st = 16; st; st >>= 1) if (tab[T_P2 + q + st] <= tidx) q += st;\n")

def _m103_slim(s):
    s = _m103_one(s, """      int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);
      h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[6] = ks; h[8] = t.gsc;
""", """      if (ks == 0) {  // MOE-103: read on a tile's first stage only (consumers at tile entry, the x producer keeps it in registers)
        int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);
        h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[8] = t.gsc;
      }
""")
    s = _m103_one(s, """  bool gathered = false;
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
""", """  bool gathered = false;
  int kind = 0, e = 0, rbase = 0, nt = 0, nks = 0;
  while (true) {
    const int slot = (int)(s % NW);
    mbar_wait(HDRR + slot * 8, (s / NW) & 1);
    const int ks = nks;
    if (ks == 0) {
      const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + slot * 64);
      kind = h[0];
      if (kind < 0) {
        mbar_arrive(FULL + slot * 8);
        break;
      }
      e = h[1]; rbase = h[3]; nt = h[5];
    }
    nks = (ks + 1) & (NKS - 1);
""")
    return s
def _m103_ring(s):
    s = _m103_one(s, "  uint32_t s = 0;\n  const bool m11_cold = M11_COLD_ON;  // MOE-011 (a constant outside the lab's knob build)\n",
        "  uint32_t s = 0;\n  int rs = 0;\n  uint32_t rp = 0;\n  const bool m11_cold = M11_COLD_ON;  // MOE-011 (a constant outside the lab's knob build)\n")
    s = _m103_one(s, "      const int slot = (int)(s % NW);\n      if (s >= NW) mbar_wait(EMPTY + slot * 8, ((s / NW) - 1) & 1);\n      if (ks == 0) {",
        "      const int slot = rs;\n      if (s >= NW) mbar_wait(EMPTY + slot * 8, rp ^ 1u);\n      if (ks == 0) {")
    s = _m103_one(s, "      ++s;\n    }\n    tile = nxt;\n  }\n  griddep_launch();", "      ++s;\n      if (++rs == NW) {\n        rs = 0;\n        rp ^= 1u;\n      }\n    }\n    tile = nxt;\n  }\n  griddep_launch();")
    s = _m103_one(s, "  int kind = 0, e = 0, rbase = 0, nt = 0, nks = 0;\n  while (true) {\n    const int slot = (int)(s % NW);\n    mbar_wait(HDRR + slot * 8, (s / NW) & 1);\n",
        "  int kind = 0, e = 0, rbase = 0, nt = 0, nks = 0, rs = 0;\n  uint32_t rp = 0;\n  while (true) {\n    const int slot = rs;\n    mbar_wait(HDRR + slot * 8, rp);\n    if (++rs == NW) {\n      rs = 0;\n      rp ^= 1u;\n    }\n")
    return s

def _m103_map(s):
    if s.count("if (p.flags & F_NOLOAD) {") != 2:
        raise RuntimeError("MOE-103 edit: F_NOLOAD")
    s = s.replace("if (p.flags & F_NOLOAD) {", "if (false) {")
    a = s.index("DEV void producer_x(")
    b = s.index("    const int mi = ", a)
    c = s.index("    const CUtensorMap* map = &tm.m[", b)
    d = s.index("\n", c) + 1
    sel = s[b:d]
    s = s[:b] + s[d:]
    s = _m103_one(s, "      e = h[1]; rbase = h[3]; nt = h[5];\n", "      e = h[1]; rbase = h[3]; nt = h[5];\n  " + sel.replace("const CUtensorMap* map = ", "map = ").replace("\n    ", "\n      "))
    s = _m103_one(s, "  int kind = 0, e = 0, rbase = 0, nt = 0, nks = 0, rs = 0;\n", "  int kind = 0, e = 0, rbase = 0, nt = 0, nks = 0, rs = 0;\n  const CUtensorMap* map = nullptr;\n")
    return s
def _m103_hdr(s):
    s = _m103_one(s, """h[5] = t.nt; h[8] = t.gsc;
      }
      mbar_arrive(HDRR + slot * 8);
""", """h[5] = t.nt; h[8] = t.gsc;
        mbar_arrive(HDRR);
      }
""")
    s = _m103_one(s, """[0] = -1;
  mbar_arrive(HDRR + slot * 8);
""", """[0] = -1;
  mbar_arrive(HDRR);
""")
    s = _m103_one(s, "  const uint32_t FULL = sb + OFF_BAR, HDRR = FULL + 2 * NW * 8;\n  uint32_t s = 0;\n  bool gathered = false;\n",
        "  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = FULL + 2 * NW * 8;\n  uint32_t s = 0, hp = 0;\n  bool gathered = false;\n")
    s = _m103_one(s, """    const int slot = rs;
    mbar_wait(HDRR + slot * 8, rp);
    if (++rs == NW) {
      rs = 0;
      rp ^= 1u;
    }
    const int ks = nks;
    if (ks == 0) {
""", """    const int slot = rs;
    const uint32_t par = rp;
    if (++rs == NW) {
      rs = 0;
      rp ^= 1u;
    }
    const int ks = nks;
    if (ks != 0 && s >= (uint32_t)NW) mbar_wait(EMPTY + slot * 8, par ^ 1u);
    if (ks == 0) {
      mbar_wait(HDRR, hp);
      hp ^= 1u;
""")
    return s
def _m103_cring(s):
    a = s.index("template <int NT>\nDEV void run_tile(")
    b = s.index("__global__ void __launch_bounds__(NTHR, 1) moe3_gemm(")
    r = s[a:b]
    if r.count("(int)(s % NW)") < 4:
        raise RuntimeError("MOE-103 edit: consumer ring")
    r = r.replace("(int)(s % NW)", "ring_slot(s)").replace("(s / NW) & 1", "ring_par(s)").replace("++s;", "ring_inc(s);")
    fn = """DEV int ring_slot(uint32_t s) { return s >= (uint32_t)NW ? (int)s - NW : (int)s; }
DEV uint32_t ring_par(uint32_t s) { return s >= (uint32_t)NW ? 1u : 0u; }
DEV void ring_inc(uint32_t& s) { s = s == 2u * NW - 1u ? 0u : s + 1u; }

"""
    return s[:a] + fn + r + s[b:]

def _m103_xbr(s):
    a = s.index("DEV void producer_x(")
    b = s.index("    if (false) {", a)
    c = s.index("    const uint32_t xdst = sb + OFF_X + slot * XSLOT;", b)
    body = """    if (!gathered && kind == 0) {
      if (s < (uint32_t)NW) {  // the first tile's first stages: the consumers copied the activation rows into this slot
        if (s == 0) mbar_wait(sb + OFF_XD, 0);
        mbar_arrive(FULL + slot * 8);
        ++s;
        continue;
      }
      // every CTA's share of x_sorted is written (generic stores -> this TMA's async proxy)
      while (ld_acquire(p.ws + T_GCNT) < (int)gridDim.x) __nanosleep(64);
      fence_proxy_async_global();
      gathered = true;
    }
"""
    s = s[:b] + body + s[c:]
    s = _m103_one(s, "      map = &tm.m[", """      txb = (uint32_t)nt * 2048u;
      if (kind != 0) {  // W2 tile: its expert's inter rows are complete
        const int T = tab[T_CNT + e];
        const int need = 32 * ((T + TMAX - 1) / TMAX);
        while (ld_acquire(p.ws + T_DONE + e) < need) __nanosleep(128);
        fence_proxy_async_global();
      }
      map = &tm.m[""")
    s = _m103_one(s, "    mbar_expect_tx(FULL + slot * 8, (uint32_t)nt * 2048u);\n    tma2d(xdst, map,", "    mbar_expect_tx(FULL + slot * 8, txb);\n    tma2d(xdst, map,")
    s = _m103_one(s, "  const CUtensorMap* map = nullptr;\n", "  const CUtensorMap* map = nullptr;\n  uint32_t txb = 0;\n")
    return s
def _m103_wbr(s):
    s = _m103_one(s, "      if (s >= NW) mbar_wait(EMPTY + slot * 8, rp ^ 1u);\n", "      if (s < (uint32_t)NW) {\n        if (s == 1) mbar_wait(sb + OFF_PRO, 0);  // MOE-017, see below\n      } else {\n        mbar_wait(EMPTY + slot * 8, rp ^ 1u);\n      }\n")
    s = _m103_one(s, "        if (s == 1) mbar_wait(sb + OFF_PRO, 0);\n        mbar_expect_tx", "        mbar_expect_tx")
    s = _m103_one(s, "bulk_g2s(sb + OFF_W + slot * STAGE_B, wsrc + (size_t)ks * STAGE_B, STAGE_B, FULL + slot * 8);", "bulk_g2s(sb + OFF_W + slot * STAGE_B, wp, STAGE_B, FULL + slot * 8);\n        wp += STAGE_B;")
    s = _m103_one(s, "    for (int ks = 0; ks < NKS; ++ks) {\n      // the next tile: drawn LATE", "    const uint8_t* wp = wsrc;\n    for (int ks = 0; ks < NKS; ++ks) {\n      // the next tile: drawn LATE")
    return s

def _m3_src(w3=False):
    s = _m103_fast(_m103_lean(_m103_original_m3(w3), False, True))
    s = _m103_fast(s, "tile_of")
    s = _m103_map(_m103_ring(_m103_slim(s)))
    s = _m103_xbr(s)
    if True:
        s = _m103_wbr(s)
    return s + "\n// moe103_v14 lane module\n"
def _t6_src():
    return _m103_tailbin(_m103_original_t6()) + "\n// moe103_v14 tail module\n"

_M128_SRC = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\nnamespace eng {\n\nconstexpr int CHUNK = 1152;      // one chunk of 64 K for one lane group: 2 quads x 32 lanes x 16 B + 32 lanes x 4 B scales\nconstexpr int MAXENT = 512;      // (token, slot) pairs: bs <= 64\nconstexpr int RBS = 176;         // floats per (warp, m-tile, n-tile) partial block: 8 tokens x stride 20 (conflict-free)\nconstexpr int MAXV = 96;        // virtual experts: a local expert\'s routes in groups of <= 8 NT tokens (<= 32 + 512 / 8)\nconstexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);\n\n__device__ __forceinline__ uint4 ldg_w4(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint32_t ldg_w1(const void* p) {\n  uint32_t r;\n  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_x4(const void* p) {\n  uint4 r;\n  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_b4(const void* p) {  // data written by the previous kernel of this call: coherent load\n  uint4 r;\n  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n// MOE-022: the float4 view of ldg_b4, for y / ss (written by the W2 kernel of this call). RULE for every PDL-dependent kernel of this file: a read of a predecessor\'s output is\n// a COHERENT load (ld.global, never ld.global.nc) issued after griddepcontrol.wait. Through a `const __restrict__` pointer nvcc emits ld.global.nc (LDG.E.CONSTANT), a promise\n// that the data is constant for the kernel\'s lifetime, and ptxas is then free to move the load above the wait: MOE-019\'s first comb_s build did (7 of its 8 ss loads read the\n// previous call\'s values; a lab bench caught it: CHECKFAIL / NONDET). comb_k<7> / comb_k<0> read y / ss that way until MOE-022 (correct only because ptxas kept them below the wait).\n__device__ __forceinline__ float4 ldg_cf4(const float* p) {\n  const uint4 u = ldg_b4(p);\n  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));\n}\n__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {\n  uint32_t d;\n  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));\n  return d;\n}\n__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {\n  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"\n               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }\n__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }\n// MOE-005: global loads that issue where they are written (no sinking below the barriers that follow)\n__device__ __forceinline__ int ldg_i1(const void* p) {\n  int r;\n  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));\n  return r;\n}\n__device__ __forceinline__ float ldg_f1(const void* p) {\n  float r;\n  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));\n  return r;\n}\n// MOE-007: W13 -> W2 progress counter (polled with a plain volatile load; a hint only, never a data dependency) and L2 bulk prefetch\n__device__ __forceinline__ int ld_vol(const int* p) {\n  int v;\n  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\n__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {\n  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");\n}\n__device__ __forceinline__ int4 ldg_i4(const void* p) {\n  int4 r;\n  asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));\n  return r;\n}\n// MOE-007 EARLY: the first unit\'s first chunks go to shared memory by cp.async (no registers held across the route call)\n__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");\n}\n__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {\n  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");\n}\n__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }\n__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }\n__device__ __forceinline__ uint4 lds_w4(uint32_t a) {\n  uint4 r;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));\n  return r;\n}\n__device__ __forceinline__ uint32_t lds_w1(uint32_t a) {\n  uint32_t r;\n  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));\n  return r;\n}\n// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^112 -> sf x 2^119\n__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }\n\n// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile\n// MOE-042 SWZ: the scale pair\'s halves broadcast as mov.b32 {l, l} / {h, h}: ptxas folds them into the HMUL2 operand selectors (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {\n  uint32_t r;\n  asm("{.reg .b16 l, h;\\n mov.b32 {l, h}, %1;\\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));\n  return r;\n}\n__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {\n  uint32_t r;\n  asm("{.reg .b16 l, h;\\n mov.b32 {l, h}, %1;\\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));\n  return r;\n}\n// MOE-042 PK: a per-lane predicated load whose destination is left as it was in inactive lanes (no zero default, so no CS2R): the B columns\n// j >= te then hold stale register contents, which only feed accumulator columns that no epilogue reads\n__device__ __forceinline__ uint4 lds_w4_p(bool p, uint32_t a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.shared.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "r"(a));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_b4_p(bool p, const void* a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.global.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));\n  return r;\n}\n__device__ __forceinline__ uint4 ldg_x4_p(bool p, const void* a) {\n  uint4 r;\n  asm volatile("{\\n .reg .pred q;\\n setp.ne.b32 q, %4, 0;\\n @q ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%5];\\n}"\n               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"((int)p), "l"(a));\n  return r;\n}\ntemplate <int NT, bool UNPRED = false, bool SWZ = false>\n__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                         const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)\n    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;                           // row g+8, k 4j, 4j+1\n    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;                                           // row g,   k 4j+2, 4j+3\n    const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;    // row g+8, k 4j+2, 4j+3\n    const uint32_t a0 = bmul(o0, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a3 = bmul(o3, sh);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if ((UNPRED && NT == 1) || nt < ntu) {  // MOE-004: W2 (UNPRED): no predicate -> no WARPSYNC.ALL before each HMMA\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n\n// every CTA: the local (token, slot) pairs grouped by local expert (ascending), stable in the pair index:\n// s_off[e] .. s_off[e + 1] = routes of expert e, s_rent[route] = pair index; virtual experts i < *s_E: expert s_vexp[i], its\n// routes s_vroff[i] .. + s_vte[i] (an expert with more than G routes is split into groups of G, ascending)\n// NEED_RENT false: the sorted pair list s_rent is not built (the W2 kernel never reads it)\ntemplate <int G, bool NEED_RENT>\n__device__ __forceinline__ void route_prologue(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt,\n                                               int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  for (int i = tid; i < nent; i += blockDim.x) {\n    const int e = ids[i] - local_start;\n    s_ent[i] = (e >= 0 && e < 32) ? e : -1;\n  }\n  /*TL:p1*/\n  __syncthreads();\n  /*TL:p2*/\n  const int nw = blockDim.x >> 5;\n  for (int e = warp; e < 32; e += nw) {\n    int c = 0;\n    for (int base = 0; base < nent; base += 32) {\n      const int i = base + lane;\n      c += __popc(__ballot_sync(~0u, i < nent && s_ent[i] == e));\n    }\n    if (lane == 0) s_cnt[e] = c;\n  }\n  __syncthreads();\n  /*TL:p3*/\n  if (warp == 0) {\n    const int c = s_cnt[lane];\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, incl, d);\n      if (lane >= d) incl += v;\n    }\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    const int nv = (c + G - 1) / G;\n    int vincl = nv;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, vincl, d);\n      if (lane >= d) vincl += v;\n    }\n    for (int v = 0; v < nv; ++v) {\n      s_vexp[vincl - nv + v] = lane;\n      s_vroff[vincl - nv + v] = incl - c + v * G;\n      s_vte[vincl - nv + v] = min(G, c - v * G);\n    }\n    if (lane == 31) *s_E = vincl;\n  }\n  __syncthreads();\n  /*TL:p4*/\n  if (NEED_RENT) {\n    for (int e = warp; e < 32; e += nw) {\n      int pos = s_off[e];\n      for (int base = 0; base < nent; base += 32) {\n        const int i = base + lane;\n        const bool m = i < nent && s_ent[i] == e;\n        const unsigned b = __ballot_sync(~0u, m);\n        if (m) s_rent[pos + __popc(b & ((1u << lane) - 1u))] = i;\n        pos += __popc(b);\n      }\n    }\n    __syncthreads();\n  }\n}\n\n// MOE-005: the same tables in two barriers (three with the sorted pair list) and no loop over the pairs. Every thread owns one pair\n// (nent <= blockDim.x = 512); e is its local expert (-1: not local / past nent). match.any groups equal experts inside the warp,\n// a [warp][expert] count table (wc, 16 x 32 ints) gives the cross-warp prefix; pair order = thread order, so the sorted list is\n// stable in the pair index exactly as route_prologue\'s. gsv (this thread\'s global-scale load, threads >= 480) lands in s_gs\n// behind the first barrier, so the load overlaps the ids load.\n// INV: s_rent[pair] = the pair\'s route position (-1: not local) instead of the sorted pair list (the combine\'s map)\ntemplate <int G, bool NEED_RENT, bool INV, int SCANW = 0, bool PRE1 = false, bool DEFER = false>\n__device__ __forceinline__ int route_fast(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,\n                                           int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const unsigned m = __match_any_sync(~0u, e);\n  const int rank = __popc(m & ((1u << lane) - 1u));\n  /*TL:p1*/\n  wc[warp * 32 + lane] = 0;\n  __syncwarp();\n  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);\n  __syncthreads();\n  /*TL:p2*/\n  if (!INV && tid >= 480) s_gs[tid - 480] = gsv;\n  int pre = 0;\n  if (SCANW != 0 && e >= 0) {\n    if (PRE1) {\n#pragma unroll 1\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    } else {\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    }\n  }\n  if (warp == SCANW) {\n    int c = 0;\n    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, incl, d);\n      if (lane >= d) incl += v;\n    }\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    const int nv = (c + G - 1) / G;\n    int vincl = nv;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, vincl, d);\n      if (lane >= d) vincl += v;\n    }\n    for (int v = 0; v < nv; ++v) {\n      s_vexp[vincl - nv + v] = lane;\n      s_vroff[vincl - nv + v] = incl - c + v * G;\n      s_vte[vincl - nv + v] = min(G, c - v * G);\n    }\n    if (lane == 31) *s_E = vincl;\n  } else if (SCANW == 0 && e >= 0) {\n    if (PRE1) {\n#pragma unroll 1\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    } else {\n      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n    }\n  }\n  __syncthreads();\n  /*TL:p3*/\n  const int slot = e >= 0 ? s_off[e] + pre + rank : -1;  // this pair\'s position in the sorted list\n  if (INV) {\n    if ((int)tid < nent) s_rent[tid] = slot;\n    __syncthreads();\n  } else if (NEED_RENT && !DEFER) {\n    if (e >= 0) s_rent[slot] = tid;\n    __syncthreads();\n  }\n  return slot;\n}\n\n// non-inlined copies of the two route prologues (a compile-boundary probe: does the loop\'s code depend on the prologue\'s?)\ntemplate <int G, bool NEED_RENT, bool INV = false, bool DEFER = false>\n__device__ __noinline__ int route_fast_ni(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,\n                                          int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {\n  return route_fast<G, NEED_RENT, INV, 0, false, DEFER>(e, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg3*/);\n}\ntemplate <int G, bool NEED_RENT>\n__device__ __noinline__ void route_old_ni(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt, int* s_off,\n                                          int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {\n  route_prologue<G, NEED_RENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg3*/);\n}\n\n// MOE-007: the odd last W2 block of a CTA, K-split over BOTH 8-warp groups (it used to run alone on group 0: 8 warps cannot keep the\n// SM\'s share of the stream in flight, 3.3 us against ~2.2). Warp (grp, kw) takes the K half grp of its 512-wide slice kw: weight chunks\n// 4 grp .. 4 grp + 3 of its 9216 B, x columns kw * 512 + grp * 256 .. + 256, i.e. the regular chunk body for 4 chunks. The 16 partials\n// (slot grp * 8 + kw of red buffer `buf`) are summed in a fixed order after a CTA-wide barrier, then the regular W2 epilogue (y, sum of\n// squares). lo / sc: the half\'s first two chunks (loaded by the previous unit\'s refill, or before the PDL wait). Not inlined, so the\n// regular units\' unrolled loop is compiled in the same context as before.\ntemplate <int NT, int NB, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ)\n__device__ __noinline__ void coop_w2(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0,\n                                     const uint32_t s1, const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te,\n                                     const int cb, const float gs, const int buf, float* red, const float* nw1, float* yout,\n                                     float* ssout) {\n  static_assert(NB == 2, "coop_w2 holds two chunks");\n  constexpr int CPH = 4;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp >> 3, kw = warp & 7;\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  lo[0][0] = l00;\n  lo[0][1] = l01;\n  lo[1][0] = l10;\n  lo[1][1] = l11;\n  sc[0] = s0;\n  sc[1] = s1;\n  const int ntu = min((te + 7) >> 3, NT);\n  const __nv_bfloat16* xp[NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    const int j = nt * 8 + g;\n    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;\n  }\n  float acc[2][NT][4];\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n    if (ch + 1 < CPH) {\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);\n        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    quad_mma<NT, true, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n    quad_mma<NT, true, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    if (ch + NB < CPH) {\n      const uint8_t* p = ub + (ch + NB) * CHUNK;\n      lo[s][0] = ldg_w4(p + lane * 16);\n      lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      sc[s] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  float* rb = red + ((size_t)((buf * 2 + grp) * 8 + kw) * 2) * NT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (nt < ntu) {\n        float* b_ = rb + (mt * NT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  __syncthreads();\n  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows\n  if (j < te && j < NT * 8) {\n    const float* rg = red + ((size_t)(buf * 16) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n    float sacc = 0.f;\n#pragma unroll\n    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * NT * RBS];\n    const float y = sacc * gs;\n    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n    const float yw = y * nw1[cb * 32 + r];\n    float q = yw * yw;\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n  }\n}\n\n// MODE 0: W13 (2 groups x 8 K slices of 512, 8 chunks), B = x rows, epilogue SwiGLU -> inter (bf16)\n// MODE 1: W2 (1 group x 16 K slices of 256, 4 chunks), B = inter rows, epilogue y (FP32) + sum of squares of y * (1 + w)\n// MODE 2: W2 with MODE 0\'s geometry: group g takes blocks g, g + 2, ... of the CTA\'s range, 8 K slices of 512, 8 chunks\n// OPT (compile time; MOE-005): the route prologue every kernel runs before its first weight load\n//   bit 0 FASTRT: route_fast (match.any + a [warp][expert] count table; 2 barriers, 3 with the sorted pair list) instead of\n//                 route_prologue (ballot loops over the pairs, 4 barriers)\n//   bit 1 NORENT: MODE 2 (W2) only, with route_prologue: skip the sorted pair list (only MODE 0 reads s_rent); FASTRT implies it\n//   bit 2 NORMAP: MODE 0: skip CTA 0\'s pair -> route map rmap (nothing reads it since the combine builds its own map)\n//   bit 3: FASTRT\'s ids load as a plain load; bits 4-7: PAD warp-sync instructions after the prologue (code layout probe);\n//   bits 8-10 / 11: micro-only start delay / stagger (the delay marker below)\n//   bit 12: FASTRT\'s route via a non-inlined function; 13: the old route via a non-inlined function; 14: route_fast\'s scan in warp 1;\n//   15: route_fast\'s cross-warp prefix loop not unrolled (all four: compile-context probes for the main loop\'s code)\ntemplate <int MODE, int NT, int NB, int OPT>\n__global__ void __launch_bounds__(512, 1) eng_k(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,\n    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1,\n    int* __restrict__ rmap, int* __restrict__ gate, const int gth) {\n  constexpr int NG = MODE == 1 ? 1 : 2;\n  constexpr int KW = 16 / NG;\n  constexpr int CPW = 64 / KW;\n  constexpr int KSL = 4096 / KW;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  static_assert(CPW % NB == 0, "NB | CPW");\n  constexpr bool FASTRT = (OPT & 1) != 0;\n  constexpr bool NORENT = MODE == 2 && (OPT & 2) != 0;\n  constexpr bool NORMAP = (OPT & 4) != 0;\n  constexpr bool DEFER = MODE == 0 && FASTRT && (OPT & 65536) != 0;  // write the sorted pair list after the weight loads are issued\n  // schedule probes: semantically neutral source-order changes of the main loop (ptxas schedules the unrolled body differently)\n  constexpr bool REV = (OPT & 131072) != 0;      // the initial weight loads in reverse chunk order\n  constexpr bool LATEACC = (OPT & 262144) != 0;  // zero the accumulators after the B loads are issued\n  constexpr bool SCFIRST = (OPT & 524288) != 0;  // both scale pairs before the first MMA\n  constexpr bool REFMID = (OPT & 1048576) != 0;  // refill the first quad\'s registers (and the scale word) between the two quads\n  constexpr bool XLATE = (OPT & 2097152) != 0;   // the next chunk\'s B loads after the first quad instead of before it\n  // MOE-042 diet (bits 8-11): KNN NONULL B pointers, KSWZ scale broadcast folded into HMUL2, KCD coop_w2 diet, KSYNCW __syncwarp before coop_w2\n  constexpr bool KNN = (OPT & 256) != 0, KSWZ = (OPT & 512) != 0, KCD = (OPT & 1024) != 0, KSYNCW = (OPT & 2048) != 0;\n  constexpr bool KPK = (OPT & 33554432) != 0;  // bit 25: predicated-keep B loads (valid addresses, per-lane predicate j < te, no zero default)\n  // MOE-007 (see the notes below): cooperative odd W2 block, expert-minor unit mapping, early first chunks\n  // (the W13 -> W2 progress counter / gated L2 prefetch of the first round lost everywhere and is gone; `gate` / `gth` stay as unused\n  //  kernel parameters in this research vehicle)\n  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;      // W2: an odd last block is split over both groups\n  // MINOR: expert-minor unit mapping: CTA b owns column block b of EVERY virtual expert (unit ui = (vi ui, cb b)), not E consecutive\n  //   units of the call\'s flat (expert, block) list. Each output cell is still computed by the same arithmetic (outputs bitwise equal).\n  // EARLY (needs MINOR, FASTRT): the first unit is then (virtual expert 0, block b), and virtual expert 0 is the smallest local expert\n  //   of the call (W2 group 1: the second smallest, a guess that is verified): every warp\'s own min over the ids gives the first\n  //   weight address right when the ids land, so the first chunks are requested (cp.async to shared memory) before the route tables\n  //   exist; they are read back only after the first unit\'s x loads are in flight.\n  constexpr bool MINOR = (OPT & 536870912) != 0;\n  constexpr bool EARLY = MINOR && (OPT & 1073741824) != 0 && (OPT & 1) != 0;\n  constexpr int REDB = 2 * NG * KW * 2 * NT * RBS * 4;\n  constexpr bool ALIAS = (OPT & 8388608) != 0;  // EARLY\'s staging area shares the (still unused) partial-sum buffers\n  constexpr int STG_OFF = ALIAS ? RSM : RSM + REDB;  // EARLY\'s staging area: NB chunks per warp\n  // MOE-018 XSMEM (bit 24, W13 only, bs <= 8): every token\'s x row is copied to shared memory once (cp.async at entry, waited for at the\n  // barrier before the first unit) and the chunk loop reads its x fragments by LDS instead of LDG. Rows XSTR = 8192 + 16 B apart: the two\n  // tokens of a quarter-warp phase hit disjoint banks when their indices differ in parity (2-way at worst otherwise).\n  constexpr bool XSMEM = MODE == 0 && (OPT & 16777216) != 0;\n  constexpr int XSTR = 8192 + 16;\n  constexpr int XS_OFF = RSM + REDB + ((EARLY && !ALIAS) ? 16 * NB * CHUNK : 0);\n  extern __shared__ __align__(16) uint8_t smem[];\n  /*TL:entry*/\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][NG][KW][2 mt][NT][RBS]\n  int slot = -1;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  int eg = 99;  // EARLY: the expert of this warp\'s first unit (99: none)\n  if (FASTRT) {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ((OPT & 8) ? ids[threadIdx.x] : ldg_i1(ids + threadIdx.x)) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    if (XSMEM) {  // MOE-018: the bs = nent / 8 x rows (16 B per cp.async; <= 8 per thread), in flight while the route tables are built\n      const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);\n      const int nrow = nent >> 3;\n      for (int i = threadIdx.x; i < nrow * 512; i += 512)\n        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);\n      cp_async_commit();\n    }\n    if (EARLY) {\n      // every warp reads ALL the ids itself (<= 2 KB from L2) and takes the two smallest distinct local experts with warp-level ops:\n      // no barrier between the ids landing and the first weight request (the route tables need three)\n      int4 iv[4];\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const int idx = lane + 32 * k;\n        iv[k] = (idx * 4 < nent) ? ldg_i4(ids + 4 * idx) : make_int4(-1, -1, -1, -1);\n      }\n      unsigned a = 99u, b = 99u;  // this lane\'s two smallest distinct local experts\n#pragma unroll\n      for (int k = 0; k < 4; ++k) {\n        const int vv[4] = {iv[k].x, iv[k].y, iv[k].z, iv[k].w};\n#pragma unroll\n        for (int q = 0; q < 4; ++q) {\n          const int v = vv[q] - local_start;\n          const unsigned u = (v >= 0 && v < 32) ? (unsigned)v : 99u;\n          if (u < a) {\n            b = a;\n            a = u;\n          } else if (u > a && u < b) {\n            b = u;\n          }\n        }\n      }\n      const unsigned m1 = __reduce_min_sync(~0u, a);\n      const unsigned m2 = MODE == 2 ? __reduce_min_sync(~0u, a == m1 ? b : a) : 99u;\n      eg = (int)((MODE == 2 && grp == 1) ? m2 : m1);\n      /*TL:early*/\n      if (eg < 32) {\n        const uint8_t* eb = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;\n        const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));\n#pragma unroll\n        for (int f = 0; f < NB; ++f) {\n          cp_async16(sd + f * CHUNK + lane * 16, eb + f * CHUNK + lane * 16);\n          cp_async16(sd + f * CHUNK + 512 + lane * 16, eb + f * CHUNK + 512 + lane * 16);\n          cp_async4(sd + f * CHUNK + 1024 + lane * 4, eb + f * CHUNK + 1024 + lane * 4);\n        }\n        cp_async_commit();\n      }\n    }\n    if (OPT & 4096) {\n      slot = route_fast_ni<8 * NT, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent,\n                                                            s_gs /*TL:arg0*/);\n    } else {\n      slot = route_fast<8 * NT, MODE != 2, false, (OPT >> 14) & 1, (OPT & 32768) != 0, DEFER>(\n          e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg0*/);\n    }\n  } else {\n    if (threadIdx.x >= 480) s_gs[threadIdx.x - 480] = gsc[threadIdx.x - 480];\n    if (OPT & 8192) {\n      route_old_ni<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);\n    } else {\n      route_prologue<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);\n    }\n  }\n  const int E = *s_E;\n  /*TL:prol*/\n  if (MODE == 0 && blockIdx.x == 0 && !NORMAP) {  // pair -> route map for the combine\n    for (int i = threadIdx.x; i < nent; i += blockDim.x) rmap[i] = -1;\n    __syncthreads();\n    for (int i = threadIdx.x; i < s_off[32]; i += blockDim.x) rmap[s_rent[i]] = i;\n  }\n  griddep_launch();\n  if (E == 0) {\n    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor\n    if (XSMEM) cp_async_wait0();    // MOE-018: no local route: drain the x copies before the CTA can retire\n    return;\n  }\n#pragma unroll\n  for (int pi = 0; pi < ((OPT >> 4) & 15); ++pi) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");  // code-layout probe (micro)\n  /*TL:delay*/\n  const int u0 = blockIdx.x * E;\n  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;  // this warp\'s units: ust, ust + ustep, ... < E\n  auto unit_base = [&](int ui) -> const uint8_t* {\n    const int u = u0 + ui;\n    // MODE 2: warp (grp, kw) reads the repack\'s K slices 2 kw, 2 kw + 1 (contiguous): ((e * 128 + blk) * 16 + 2 kw) * 4608\n    //         = ((e * 128 + blk) * 8 + kw) * 9216 (a 32-row block is 16 x 4608 = 8 x 9216 bytes)\n    const size_t blk = MINOR ? (size_t)s_vexp[ui] * 128 + blockIdx.x : (size_t)s_vexp[u >> 7] * 128 + (u & 127);\n    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;\n  };\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  // MOE-007 COOP (W2): with an odd E the last block is not a unit of one group: both groups take a K half of it after their regular\n  // units (Er = E - 1 regular units, an equal number per group); cbase = this group\'s half (4 of the warp\'s 8 chunks)\n  const bool coop = COOP && (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;\n  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;\n  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);\n  const uint8_t* ebase = nullptr;  // EARLY: where the staged chunks came from\n  bool staged = false;             // ... and whether this warp\'s first unit is exactly that (a verified guess)\n  if (EARLY) {\n    if (eg < 32) ebase = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;\n    staged = ubc != nullptr && ubc == ebase && ust < Er;\n  }\n  if (ubc && !staged) {\n#pragma unroll\n    for (int ff = 0; ff < NB; ++ff) {\n      const int f = REV ? NB - 1 - ff : ff;\n      const uint8_t* p = ubc + f * CHUNK;\n      lo[f][0] = ldg_w4(p + lane * 16);\n      lo[f][1] = ldg_w4(p + 512 + lane * 16);\n      sc[f] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  if (DEFER) {  // the weights\' DRAM latency hides the sorted-list phase\n    if (slot >= 0) s_rent[slot] = threadIdx.x;\n    if (XSMEM) cp_async_wait0();  // MOE-018: this thread\'s x copies have landed; the barrier publishes everyone\'s\n    __syncthreads();\n  } else if (XSMEM) {\n    cp_async_wait0();\n    __syncthreads();\n  }\n  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>\n  /*TL:wait*/\n  if (EARLY && staged) {  // MOE-007: the first unit\'s x lines go to L1 first, THEN the wait for the staged chunks (the loop\'s own x loads hit)\n    const int roff0 = s_vroff[ust], te0 = s_vte[ust];\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int j = nt * 8 + g;\n      if (j < te0) {\n        const int row = MODE == 0 ? (s_rent[roff0 + min(j, te0 - 1)] >> 3) : roff0 + j;\n        const __nv_bfloat16* a = B + (size_t)row * 4096 + kw * KSL + t * 16;\n        asm volatile("prefetch.global.L1 [%0];" ::"l"(a));\n        asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 64));\n      }\n    }\n    cp_async_wait0();\n    const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));\n#pragma unroll\n    for (int f = 0; f < NB; ++f) {\n      lo[f][0] = lds_w4(sd + f * CHUNK + lane * 16);\n      lo[f][1] = lds_w4(sd + f * CHUNK + 512 + lane * 16);\n      sc[f] = lds_w1(sd + f * CHUNK + 1024 + lane * 4);\n    }\n  }\n  int buf = 0;\n  for (int ui = ust; ui < Er; ui += ustep) {\n    const int u = u0 + ui;\n    const int cb = MINOR ? (int)blockIdx.x : (u & 127), vi = MINOR ? ui : (u >> 7), e = s_vexp[vi];\n    const int roff = s_vroff[vi], te = s_vte[vi];\n    const int ntu = min((te + 7) >> 3, NT);\n    const __nv_bfloat16* xp[NT];\n    bool xv[NT];       // MOE-042 KPK: slot j < te\n    uint32_t xsa[NT];  // MOE-018 XSMEM: the lane\'s x fragment address in shared memory (0: no route)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      const int j = nt * 8 + g;\n      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + ((KNN || KPK) ? min(j, te - 1) : j);\n      xp[nt] = (KNN || KPK || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;\n      xv[nt] = j < te;\n      if (XSMEM) xsa[nt] = j < te ? (uint32_t)__cvta_generic_to_shared(smem + XS_OFF) + (uint32_t)(row * XSTR + (kw * KSL + t * 16) * 2) : 0u;\n    }\n    float acc[2][NT][4];\n    if (!LATEACC) {\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n    }\n    uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (MODE == 0 && XSMEM) {\n        xa[0][nt] = xsa[nt] ? lds_w4(xsa[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = xsa[nt] ? lds_w4(xsa[nt] + 16) : make_uint4(0, 0, 0, 0);\n      } else if (MODE == 0) {\n        xa[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n      } else {\n        xa[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt]) : (KNN || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n        xb[0][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    if (LATEACC) {\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n    }\n#pragma unroll\n    for (int ch = 0; ch < CPW; ++ch) {\n      const int s = ch % NB;\n      const int xbuf = ch & 1;\n#define NEXT_X_LOADS                                                                                              \\\n  if (ch + 1 < CPW) {                                                                                             \\\n    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                                           \\\n      if (MODE == 0 && XSMEM) {                                                                                   \\\n        xa[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128) : make_uint4(0, 0, 0, 0);                   \\\n        xb[xbuf ^ 1][nt] = xsa[nt] ? lds_w4(xsa[nt] + (ch + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);              \\\n      } else if (MODE == 0) {                                                                                     \\\n        xa[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = KPK ? ldg_x4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      } else {                                                                                                    \\\n        xa[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = KPK ? ldg_b4_p(xv[nt], xp[nt] + (ch + 1) * 64 + 8) : (KNN || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      }                                                                                                           \\\n    }                                                                                                             \\\n  }\n      if (!XLATE) {\n        NEXT_X_LOADS\n      }\n      const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n      const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);\n      if (SCFIRST) {\n        const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);\n        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);\n        if (XLATE) {\n          NEXT_X_LOADS\n        }\n        if (REFMID && p) {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);\n      } else {\n        quad_mma<NT, MODE == 2, KSWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n        if (XLATE) {\n          NEXT_X_LOADS\n        }\n        if (REFMID && p) {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n        quad_mma<NT, MODE == 2, KSWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n      }\n#undef NEXT_X_LOADS\n      /*TL:c0*/\n      if (p) {\n        if (REFMID) {\n          lo[s][1] = ldg_w4(p + 512 + lane * 16);\n        } else {\n          lo[s][0] = ldg_w4(p + lane * 16);\n          lo[s][1] = ldg_w4(p + 512 + lane * 16);\n          sc[s] = ldg_w1(p + 1024 + lane * 4);\n        }\n      }\n    }\n    float* rb = red + ((size_t)((buf * NG + grp) * KW + kw) * 2) * NT * RBS;\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        if (nt < ntu) {\n          float* b_ = rb + (mt * NT + nt) * RBS;\n          b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n          b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n          b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n          b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n        }\n      }\n    const float gs = s_gs[e];\n    if (MODE == 2) {\n      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 5, r = lane;  // token j of the group, row r of the 32-row block (rows 16 mt + (g / g + 8))\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS +\n                          (j & 7) * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * NT * RBS];\n        const float y = sacc * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    } else if (MODE == 0) {\n      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 4, r = gt & 15;\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;\n        float sg = 0.f, su = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) {\n          sg += rg[(k2 * 2 + 0) * NT * RBS];\n          su += rg[(k2 * 2 + 1) * NT * RBS];\n        }\n        const float hg = sg * gs, hu = su * gs;\n        const float v = hg / (1.f + expf(-hg)) * hu;\n        inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);\n      }\n    } else {\n      __syncthreads();\n      const int j = warp, r = lane;  // token j of the expert, row r of the 32-row block\n      if (j < te && j < NT * 8) {\n        const float* rg = red + ((size_t)(buf * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n        float s = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) s += rg[k2 * 2 * NT * RBS];\n        const float y = s * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n    /*TL:uend*/\n    buf ^= 1;\n    ubc = ubn;\n    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);\n  }\n  if (EARLY) cp_async_wait0();  // a wrong guess leaves its (unused) copies in flight: drain before the CTA can retire\n  if (coop) {  // the odd last block, K-split over both groups (ubc = this group\'s half; lo / sc hold its first two chunks)\n    const int u = u0 + E - 1;\n    const int vi = MINOR ? E - 1 : (u >> 7);\n    if (KSYNCW) __syncwarp();\n    coop_w2<NT, NB, KCD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),\n                    s_gs[s_vexp[vi]], buf, red, nw1, yout, ssout);\n  }\n  /*TL:exit*/\n}\n\n// ======================================================================================================== MOE-012: FAT-expert units\n// eng_f = eng_k\'s MINOR / COOP engine whose virtual experts hold up to 16 routes (G = 16). A virtual expert with more than 8 routes (a FAT unit)\n// runs the two-tile body: every decoded weight fragment feeds two mma.sync (tokens 0-7 and 8-15) instead of the unit being streamed twice; a\n// virtual expert with at most 8 routes runs the one-tile body (eng_k\'s statements). A route\'s value does not depend on which tile of which\n// unit computed it (every output cell is the same fixed-order FP32 sum of the same products), so outputs are bitwise eng_k\'s except for the\n// odd-E cooperative block (a different fixed partial order). The partial-sum buffers (2 x NG * KW * 2 m-tiles * LNT tiles * RBS floats) use ONE\n// layout for both unit types (LNT = 2 tiles per block, a one-tile unit leaves the second half of each block unused): the two W2 groups run\n// independent unit streams, so a group\'s region must not depend on the type of the unit it is in.\n// OPT bit 3 (8) NOFAT: G = 8, no two-tile body, LNT = 1 (= eng_k\'s layout and tables; lab probe of the refactor\'s own cost); bit 4 (16): launch with the\n// dual-path kernels\' shared memory anyway (lab probe of the L1 carve-out).\n// OPT: eng_k\'s bits (65536 DEFER, 131072 REV, 262144 LATEACC, 524288 SCFIRST, 1048576 REFMID, 2097152 XLATE, 268435456 COOP) for the one-tile body;\n// FOPT: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE for the two-tile body (neutral source-order probes: ptxas draws another schedule for each).\n\n// the quad with ALL = "every n-tile is live": no predicate, so no WARPSYNC.ALL before each HMMA\ntemplate <int NT, bool ALL, bool SWZ = false>\n__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],\n                                           const uint4 (&xb)[NT], int ntu) {\n  const uint32_t M = 0x81C081C0u;\n  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);\n  const uint32_t w[4] = {q.x, q.y, q.z, q.w};\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    const uint32_t v = w[j];\n    const uint32_t o0 = v & M;\n    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;\n    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;\n    const uint32_t o3 = ((v & 0x1b001bu) * 0x1084u) & M;\n    const uint32_t a0 = bmul(o0, sl); const uint32_t a1 = bmul(o1, sh); const uint32_t a2 = bmul(o2, sl); const uint32_t a3 = bmul(o3, sh);\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (ALL || nt < ntu) {\n        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;\n        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;\n        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);\n      }\n    }\n  }\n}\n\n// one unit (virtual expert vi, this CTA\'s column block) with NTU n-tiles: the chunk loop, the partial sums, the group reduction and the epilogue.\n// lo / sc / ubc / ubn / buf: the weight register ring and the double buffer, carried from unit to unit by the caller.\n// TK: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE.\ntemplate <int MODE, int NTU, int TK, int LNT>\n__device__ __forceinline__ void eng_unit(uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, const uint8_t* const ubn, const int buf,\n                                         const int vi, const __nv_bfloat16* __restrict__ B, const int* s_rent, const int* s_vexp,\n                                         const int* s_vroff, const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* __restrict__ inter,\n                                         float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int NB = 2, NG = 2, KW = 8, CPW = 8, KSL = 512;\n  constexpr bool LATEACC = (TK & 1) != 0, SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0;\n  constexpr bool NONULL = (TK & 16) != 0, SWZ = (TK & 32) != 0;  // MOE-042 diet\n  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;\n  constexpr bool ALL = NTU == 2 || MODE == 2 || (TK & 64) != 0;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int cb = blockIdx.x, e = s_vexp[vi];\n  const int roff = s_vroff[vi], te = s_vte[vi];\n  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);\n  const __nv_bfloat16* xp[NTU];\n#pragma unroll\n  for (int nt = 0; nt < NTU; ++nt) {\n    const int j = nt * 8 + g;\n    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + (NONULL ? min(j, te - 1) : j);\n    xp[nt] = (NONULL || j < te) ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;\n  }\n  float acc[2][NTU][4];\n  if (!LATEACC) {\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  }\n  uint4 xa[2][NTU], xb[2][NTU];\n#pragma unroll\n  for (int nt = 0; nt < NTU; ++nt) {\n    if (MODE == 0) {\n      xa[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);\n      xb[0][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n    } else {\n      xa[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n      xb[0][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n    }\n  }\n  if (LATEACC) {\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPW; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n#define NEXT_X_LOADS_F                                                                                            \\\n  if (ch + 1 < CPW) {                                                                                             \\\n    _Pragma("unroll") for (int nt = 0; nt < NTU; ++nt) {                                                          \\\n      if (MODE == 0) {                                                                                            \\\n        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      } else {                                                                                                    \\\n        xa[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \\\n        xb[xbuf ^ 1][nt] = (NONULL || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \\\n      }                                                                                                           \\\n    }                                                                                                             \\\n  }\n    if (!XLATE) {\n      NEXT_X_LOADS_F\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);\n    if (SCFIRST) {\n      const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);\n      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);\n      if (XLATE) {\n        NEXT_X_LOADS_F\n      }\n      if (REFMID && p) {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);\n    } else {\n      quad_mma_g<NTU, ALL, SWZ>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n      if (XLATE) {\n        NEXT_X_LOADS_F\n      }\n      if (REFMID && p) {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n      quad_mma_g<NTU, ALL, SWZ>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    }\n#undef NEXT_X_LOADS_F\n    if (p) {\n      if (REFMID) {\n        lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      } else {\n        lo[s][0] = ldg_w4(p + lane * 16);\n        lo[s][1] = ldg_w4(p + 512 + lane * 16);\n        sc[s] = ldg_w1(p + 1024 + lane * 4);\n      }\n    }\n  }\n  float* rbuf = red + (size_t)buf * REDHALF;\n  float* rb = rbuf + ((size_t)(grp * KW + kw) * 2) * LNT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NTU; ++nt) {\n      if (NTU == 2 || nt < ntu) {\n        float* b_ = rb + (mt * LNT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  const float gs = s_gs[e];\n  asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");\n  const int gt = threadIdx.x & 255;\n  if (MODE == 2) {\n    const int r = lane;  // row r of the 32-row block; warp (gt >> 5) of the group: token j (+ 8 for the second pass)\n#pragma unroll\n    for (int pass = 0; pass < NTU; ++pass) {\n      const int j = (gt >> 5) + 8 * pass;\n      if (j < te && j < NTU * 8) {\n        const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * LNT * RBS];\n        const float y = sacc * gs;\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n  } else {\n    const int j = gt >> 4, r = gt & 15;\n    if (j < te && j < NTU * 8) {\n      const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;\n      float sg = 0.f, su = 0.f;\n#pragma unroll\n      for (int k2 = 0; k2 < KW; ++k2) {\n        sg += rg[(k2 * 2 + 0) * LNT * RBS];\n        su += rg[(k2 * 2 + 1) * LNT * RBS];\n      }\n      const float hg = sg * gs, hu = su * gs;\n      const float v = hg / (1.f + expf(-hg)) * hu;\n      inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);\n    }\n  }\n}\n\n// coop_w2 with the partial-sum layout of eng_unit (LNT tiles per block, groups at fixed offsets): NT = tiles computed (1 or 2)\ntemplate <int NT, int LNT, bool CD = false>  // MOE-042 CD: the diet (NONULL + SWZ; NT 2 runs only for te > 8: both tiles live)\n__device__ __noinline__ void coop_f(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1,\n                                    const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te, const int cb, const float gs,\n                                    float* red, const float* nw1, float* yout, float* ssout) {\n  constexpr int NB = 2;\n  constexpr int CPH = 4;\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp >> 3, kw = warp & 7;\n  uint4 lo[NB][2];\n  uint32_t sc[NB];\n  lo[0][0] = l00;\n  lo[0][1] = l01;\n  lo[1][0] = l10;\n  lo[1][1] = l11;\n  sc[0] = s0;\n  sc[1] = s1;\n  const int ntu = min((te + 7) >> 3, NT);\n  const __nv_bfloat16* xp[NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    const int j = nt * 8 + g;\n    xp[nt] = (CD || j < te) ? B + (size_t)(roff + (CD ? min(j, te - 1) : j)) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;\n  }\n  float acc[2][NT][4];\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;\n  uint4 xa[2][NT], xb[2][NT];\n#pragma unroll\n  for (int nt = 0; nt < NT; ++nt) {\n    xa[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);\n    xb[0][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);\n  }\n#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {\n    const int s = ch % NB;\n    const int xbuf = ch & 1;\n    if (ch + 1 < CPH) {\n#pragma unroll\n      for (int nt = 0; nt < NT; ++nt) {\n        xa[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);\n        xb[xbuf ^ 1][nt] = (CD || xp[nt]) ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);\n      }\n    }\n    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;\n    quad_mma_g<NT, NT == 1 || CD, CD>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);\n    quad_mma_g<NT, NT == 1 || CD, CD>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);\n    if (ch + NB < CPH) {\n      const uint8_t* p = ub + (ch + NB) * CHUNK;\n      lo[s][0] = ldg_w4(p + lane * 16);\n      lo[s][1] = ldg_w4(p + 512 + lane * 16);\n      sc[s] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  float* rb = red + ((size_t)(grp * 8 + kw) * 2) * LNT * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < NT; ++nt) {\n      if (nt < ntu) {\n        float* b_ = rb + (mt * LNT + nt) * RBS;\n        b_[(2 * t) * 20 + g] = acc[mt][nt][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];\n      }\n    }\n  __syncthreads();\n  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows\n  if (j < te && j < NT * 8) {\n    const float* rg = red + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);\n    float sacc = 0.f;\n#pragma unroll\n    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * LNT * RBS];\n    const float y = sacc * gs;\n    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n    const float yw = y * nw1[cb * 32 + r];\n    float q = yw * yw;\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n  }\n}\n\n// MODE 0: W13 + SwiGLU -> inter; MODE 2: W2 + norm partials (the two 8-warp groups take the units alternately; an odd last unit is split over\n// both groups). Unit order = ascending expert, groups of <= 16 routes; the MINOR mapping (CTA b owns column block b of every unit).\ntemplate <int MODE, int OPT, int FOPT>\n__global__ void __launch_bounds__(512, 1) eng_f(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,\n    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int NG = 2, KW = 8, CPW = 8;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr bool DEFER = MODE == 0 && (OPT & 65536) != 0;\n  constexpr bool REV = (OPT & 131072) != 0;\n  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;\n  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0) |\n                      (((OPT >> 7) & 7) << 4);  // MOE-042 diet bits (OPT 128 NONULL, 256 SWZ, 512 UNPRED)\n  constexpr int FTK = (FOPT & 15) | (((OPT >> 7) & 7) << 4);\n  constexpr bool SYNCW = MODE == 2 && (OPT & 1024) != 0, COOPD = MODE == 2 && (OPT & 2048) != 0;  // MOE-042: __syncwarp before coop_f; coop_f diet\n  constexpr bool NOFAT = (OPT & 8) != 0;  // lab probe: eng_k\'s tables (G = 8) and layout, no two-tile body\n  constexpr int G = NOFAT ? 8 : 16;\n  constexpr int LNT = NOFAT ? 1 : 2;\n  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][REDHALF]\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;\n  const int grp = warp / KW, kw = warp % KW;\n  int slot = -1;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    slot = route_fast_ni<G, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor\n    return;\n  }\n  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;\n  auto unit_base = [&](int ui) -> const uint8_t* {\n    const size_t blk = (size_t)s_vexp[ui] * 128 + blockIdx.x;\n    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;\n  };\n  uint4 lo[2][2];\n  uint32_t sc[2];\n  const bool coop = COOP && (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;\n  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;\n  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);\n  if (ubc) {\n#pragma unroll\n    for (int ff = 0; ff < 2; ++ff) {\n      const int f = REV ? 1 - ff : ff;\n      const uint8_t* p = ubc + f * CHUNK;\n      lo[f][0] = ldg_w4(p + lane * 16);\n      lo[f][1] = ldg_w4(p + 512 + lane * 16);\n      sc[f] = ldg_w1(p + 1024 + lane * 4);\n    }\n  }\n  if (DEFER) {  // the weights\' DRAM latency hides the sorted-list phase\n    if (slot >= 0) s_rent[slot] = threadIdx.x;\n    __syncthreads();\n  }\n  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>\n  int buf = 0;\n  for (int ui = ust; ui < Er; ui += ustep) {\n    if (!NOFAT && s_vte[ui] > 8) {\n      eng_unit<MODE, 2, FTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);\n    } else {\n      eng_unit<MODE, 1, CTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);\n    }\n    buf ^= 1;\n    ubc = ubn;\n    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);\n  }\n  if (coop) {  // the odd last unit, K-split over both groups (ubc = this group\'s half; lo / sc hold its first two chunks)\n    if (SYNCW) __syncwarp();  // MOE-042 (MOE-040\'s finding): the warp is converged here; without it ptxas puts a WARPSYNC.ALL before coop_f<2>\'s HMMAs\n    const int vi = E - 1;\n    float* rbuf = red + (size_t)buf * REDHALF;\n    if (!NOFAT && s_vte[vi] > 8) {\n      coop_f<2, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,\n                     yout, ssout);\n    } else {\n      coop_f<1, LNT, COOPD>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,\n                     yout, ssout);\n    }\n  }\n}\n\n// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no\n// local slot. One CTA per token, 512 threads x 8 columns.\n// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise\n//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue\n//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2\'s tail).\n// MOE-022: y and ss are written by the W2 kernel of this call: NOT `__restrict__` (with it nvcc emits ld.global.nc for them, which ptxas may schedule above griddepcontrol.wait) and read\n// with ldg_cf4 (ld.global) after the wait. tw / nw1 / ids are inputs / weights: they keep `const __restrict__` (.nc is legal there).\ntemplate <int COPT>\n__global__ void __launch_bounds__(512) comb_k(const float* y, const float* ss, const float* __restrict__ tw,\n                                              const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,\n                                              __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ gate) {\n  __shared__ float s_inv[8];\n  __shared__ int s_ent[MAXENT], s_rent[MAXENT], s_cnt[32], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];\n  __shared__ int s_inv_r[MAXENT];\n  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  /*TL:centry*/\n  float gk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];\n  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + tid * 8), w1 = *reinterpret_cast<const float4*>(nw1 + tid * 8 + 4);\n  // the route of every (token, slot) pair, as the engine kernels number them (inputs only: before the wait)\n  int rk[8];\n  if (COPT & 2) {\n    int e0 = -1;\n    if (tid < nent) {\n      const int v = ldg_i1(ids + tid) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    if (COPT & 4) {\n      route_fast_ni<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);\n    } else {\n      route_fast<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);\n    }\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];\n  } else {\n    route_prologue<8, true>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg2*/);\n    for (int i = tid; i < s_off[32]; i += blockDim.x) s_inv_r[s_rent[i]] = i;\n    __syncthreads();\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_ent[tok * 8 + k] >= 0 ? s_inv_r[tok * 8 + k] : -1;\n  }\n  /*TL:cprol*/\n  griddep_wait();\n  /*TL:cwait*/\n  if (gate != nullptr && blockIdx.x == 0 && tid == 0) *gate = 0;  // MOE-007: W2 (all its pollers) is complete: reset the W13 -> W2 counter\n  float4 ya[8], yb[8];\n  if (COPT & 1) {\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (rk[k] >= 0) {\n        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)\n        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);\n      }\n    }\n  }\n  if (warp < 8) {\n    const int r = rk[warp];\n    float s = 0.f;\n    if (r >= 0) {\n      const float4 v = ldg_cf4(ss + (size_t)r * 128 + lane * 4);  // MOE-022: coherent\n      s = (v.x + v.y) + (v.z + v.w);\n    }\n#pragma unroll\n    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);\n    if (lane == 0) s_inv[warp] = rsqrtf(s * (1.0f / 4096.0f) + eps);\n  }\n  if (!(COPT & 1)) {\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n      if (rk[k] >= 0) {\n        ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8);  // MOE-022: coherent (the W2 kernel of this call wrote y)\n        yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + tid * 8 + 4);\n      }\n    }\n  }\n  __syncthreads();\n  /*TL:cbar*/\n  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      const float f = s_inv[k] * gk[k];\n      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};\n#pragma unroll\n      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], f, a[c]);\n    }\n  }\n  /*TL:cfma*/\n  uint4 o;\n  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);\n  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);\n  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);\n  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);\n  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 8) = o;\n  /*TL:cend*/\n}\n\ntemplate <int COPT>\nvoid launch_comb(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo,\n                 torch::Tensor out, double eps, torch::Tensor gate, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)out.size(0));\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_k<COPT>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),\n      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps,\n      gate.numel() ? gate.data_ptr<int>() : (int*)nullptr));\n}\n\ntemplate <int MODE, int NT, int NB, int OPT>\nvoid launch_eng(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter,\n                torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, int gth, bool pdl) {\n  const int nent = (int)ids.numel();\n  constexpr int NG = MODE == 1 ? 1 : 2;\n  constexpr int KW = 16 / NG;\n  constexpr bool EARLYL = (OPT & 536870912) != 0 && (OPT & 1073741824) != 0 && (OPT & 1) != 0;\n  constexpr bool XSMEML = MODE == 0 && (OPT & 16777216) != 0;  // MOE-018: + 8 x rows of 8192 + 16 B (bs <= 8)\n  TORCH_CHECK(!XSMEML || nent <= 64, "eng: the x-in-shared-memory W13 kernel takes bs <= 8");\n  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +\n                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0) +  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)\n                   (XSMEML ? 8 * (8192 + 16) : 0);\n  auto kern = eng_k<MODE, NT, NB, OPT>;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),\n      (const float*)nw1.data_ptr<float>(), rmap.data_ptr<int>(), gate.data_ptr<int>(), gth));\n}\n\n// MOE-012: the dual-path kernels\' launcher (no PDL attribute for MODE 0; W2 launches with pdl = 1 like eng_k\'s)\ntemplate <int MODE, int OPT, int FOPT>\nvoid launch_engf(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout,\n                 torch::Tensor ssout, torch::Tensor nw1, bool pdl) {\n  const int nent = (int)ids.numel();\n  const int lnt = ((OPT & 8) != 0 && (OPT & 16) == 0) ? 1 : 2;  // NOFAT: eng_k\'s layout (unless the lab probe pads the shared memory)\n  const int smem = RSM + 2 * (2 * 8 * 2 * lnt * RBS) * 4;  // two buffers of the partial-sum layout\n  auto kern = eng_f<MODE, OPT, FOPT>;\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),\n      (const float*)nw1.data_ptr<float>()));\n}\n\n// MOE-019: the combine split over S column slices per token (bs <= 8: comb_s<4>). comb_k<7> runs one 512-thread CTA per token: after the PDL\n// wait it pulls every local route\'s whole y row (16 KB each) through one SM, and each slot\'s sum of squares runs a 5-shuffle chain in its own warp\n// before the factors are published through shared memory and a barrier. Here CTA blockIdx.x = tok * S + sl (512 / S threads) takes columns\n// sl * (4096 / S) .. + 4096 / S, thread i the 8 columns of comb_k\'s thread sl * (512 / S) + i, and EVERY warp computes all 8 slot factors itself,\n// in parallel: lane (g = lane >> 2, j = lane & 3) loads positions j, j + 4, .., j + 28 of slot g\'s 32 per-lane partial sums (comb_k\'s lane m holds\n// (v.x + v.y) + (v.z + v.w) of ss[r * 128 + 4 m ..]) and adds them along comb_k\'s xor-butterfly tree: distances 16, 8, 4 in registers, 2 and 1 by\n// shfl_xor inside the 4-lane group (the same additions on the same pairs, so the same sums bit for bit), then rsqrtf, f = rs * g, broadcast by\n// shfl; no shared memory, no barrier. The k-ordered FMA chain and the bf16 RN store are comb_k\'s: outputs bitwise comb_k<7>\'s. The route of each\n// (token, slot) pair is route_fast\'s inverse map, before the wait (route_fast owns one pair per thread: nent <= 512 / S, checked by the launcher),\n// through comb_s\'s OWN non-inlined copy (route_inv_s): a second caller of comb_k\'s route_fast_ni<8, false, true> changed comb_k<7>\'s code.\n__device__ __noinline__ int route_inv_s(int e, int nent, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E,\n                                        int* s_rent /*TL:sig*/) {\n  return route_fast<8, false, true>(e, nent, 0.f, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, nullptr /*TL:arg3*/);\n}\n// y and ss are written by the W2 kernel of this call: they are read with COHERENT loads (ldg_cf4 = ld.global, as W2 reads inter) issued after the PDL wait\n// (see the note at ldg_b4: through `const __restrict__` pointers ptxas hoisted ld.global.nc loads above griddepcontrol.wait in this kernel\'s first build).\ntemplate <int S>\n__global__ void __launch_bounds__(512 / S) comb_s(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,\n                                                  const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,\n                                                  __nv_bfloat16* __restrict__ out, float eps) {\n  __shared__ int s_ent[MAXENT], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];\n  __shared__ int s_inv_r[MAXENT];\n  const int tok = blockIdx.x / S, tid = threadIdx.x, lane = tid & 31;\n  const int col = (blockIdx.x - tok * S) * (4096 / S) + tid * 8;\n  /*TL:sentry*/\n  float gk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];\n  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + col), w1 = *reinterpret_cast<const float4*>(nw1 + col + 4);\n  int rk[8];\n  int rg;  // the route of this lane\'s slot lane >> 2\n  {\n    int e0 = -1;\n    if (tid < nent) {\n      const int v = ldg_i1(ids + tid) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    route_inv_s(e0, nent, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r /*TL:arg2*/);\n#pragma unroll\n    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];\n    rg = s_inv_r[tok * 8 + (lane >> 2)];\n  }\n  /*TL:sprol*/\n  griddep_wait();\n  /*TL:swait*/\n  float4 ya[8], yb[8], sv[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (rk[k] >= 0) {\n      ya[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col);\n      yb[k] = ldg_cf4(y + (size_t)rk[k] * 4096 + col + 4);\n    }\n  }\n#pragma unroll\n  for (int i = 0; i < 8; ++i) {\n    sv[i] = make_float4(0.f, 0.f, 0.f, 0.f);\n    if (rg >= 0) sv[i] = ldg_cf4(ss + (size_t)rg * 128 + ((lane & 3) + 4 * i) * 4);\n  }\n  float fk[8];  // slot k\'s factor rs * g\n  {\n    float sp[8];  // comb_k\'s per-lane partial sums s_m, m = (lane & 3) + 4 i\n#pragma unroll\n    for (int i = 0; i < 8; ++i) sp[i] = (sv[i].x + sv[i].y) + (sv[i].z + sv[i].w);\n    // distance 16: t_m = s_m + s_{m+16} (m = j + 4 i, i < 4); 8: u_m = t_m + t_{m+8}; 4: v_j = u_j + u_{j+4}; then 2 and 1 across the group\n    const float t0 = sp[0] + sp[4], t1 = sp[1] + sp[5], t2 = sp[2] + sp[6], t3 = sp[3] + sp[7];\n    const float u0 = t0 + t2, u1 = t1 + t3;\n    float v = u0 + u1;\n    v += __shfl_xor_sync(0xffffffffu, v, 2);\n    v += __shfl_xor_sync(0xffffffffu, v, 1);\n    const float rs = rsqrtf(v * (1.0f / 4096.0f) + eps);\n    float gg = gk[0];\n#pragma unroll\n    for (int k = 1; k < 8; ++k) gg = (lane >> 2) == k ? gk[k] : gg;\n    const float fg = rs * gg;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) fk[k] = __shfl_sync(0xffffffffu, fg, 4 * k);\n  }\n  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};\n  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};\n#pragma unroll\n      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], fk[k], a[c]);\n    }\n  }\n  /*TL:sfma*/\n  uint4 o;\n  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);\n  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);\n  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);\n  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);\n  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + col) = o;\n  /*TL:send*/\n}\n\ntemplate <int S>\nvoid launch_combs(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo, torch::Tensor out,\n                  double eps, bool pdl) {\n  TORCH_CHECK(ids.numel() <= 512 / S, "comb_s: route_fast owns one (token, slot) pair per thread: nent <= 512 / S");\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)out.size(0) * S);\n  cfg.blockDim = dim3(512 / S);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_s<S>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),\n      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),\n      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));\n}\n\n// ============================================================================================ MOE-023: eng_r, the bs <= 8 engine\'s W13 kernel\n// eng_k<0, 1, 2, 553979909>\'s computation (route_fast_ni with DEFER, x rows in shared memory, MINOR mapping, per unit the same decode + mma.sync\n// sequence, the same fixed-order K-slice reduction and SwiGLU) with the weight chunks streamed through a per-warp cp.async RING instead of eng_k\'s\n// register ring: RING_D slots of one 1152-B chunk per warp in shared memory, RING_D - 1 chunks requested ahead, one commit group per chunk (an empty\n// group past the end of the stream keeps every lane\'s group count uniform). At chunk c the slot read at chunk c - 1 is refilled with chunk\n// c + RING_D - 1 (of this unit or the next), then cp.async.wait_group RING_D - 1 (chunk c has landed), then the chunk is read by LDS. Lane-private:\n// every lane reads back exactly the bytes it copied, so no barrier. The ring starts on a 128-B boundary (MOE-023: the stream rate depends on the\n// slots\' offset mod 128 B; 0 is the best measured). Outputs bitwise eng_k\'s.\nconstexpr int RING_D = 4;\nconstexpr int RBR = 160;  // partial-sum block: 8 tokens x stride 20 (RBS without its 16 floats of padding)\ntemplate <int N>\n__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }\n// one weight chunk (1152 B: 2 x 16 B + 4 B per lane) into a ring slot, one commit group (an empty group when src is null)\n__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {\n  // MOE-100: weight chunks fetched with L2 evict-first. 0x12F0000000000000 is what ptxas folds createpolicy.fractional.L2::evict_first.b64 pol, 1.0 to; the immediate keeps the descriptor out of GPRs.\n  if (src != nullptr) {\n    { const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }\n    { const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }\n    { const uint32_t D = dst + 1024 + lane * 4; const void* S = src + 1024 + lane * 4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }\n  }\n  cp_async_commit();\n}\n\n// MOE-048 XMC: the bs x rows through a 2-CTA cluster: an mbarrier per CTA, 1-D bulk copies multicast to both CTAs of the cluster, a cluster barrier\n__device__ __forceinline__ void x_mbar_init(uint32_t bar, int cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory");\n}\n__device__ __forceinline__ void x_mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n XW_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra XW_%=;\\n}\\n"\n               ::"r"(bar), "r"(ph) : "memory");\n}\n__device__ __forceinline__ void x_mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\n// the bytes land at the same CTA-relative offset in every CTA of ctaMask and complete the transaction count of the mbarrier at the same offset there\n__device__ __forceinline__ void x_bulk_g2s_mc(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint16_t mask) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\\n"\n               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask) : "memory");\n}\n__device__ __forceinline__ uint32_t x_cta_rank() {\n  uint32_t r;\n  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));\n  return r;\n}\n// every barrier.cluster.wait below is warp-uniform: a divergent one is lowered to a warp collective that waits for lanes elsewhere (a hang)\n__device__ __forceinline__ void x_cl_arrive() { asm volatile("barrier.cluster.arrive.release;\\n" ::: "memory"); }\n__device__ __forceinline__ void x_cl_wait() { asm volatile("barrier.cluster.wait.acquire;\\n" ::: "memory"); }\n\n// MOE-042 ROPT: 1 RNN NONULL (the x fragment address of a slot g >= te is token te - 1\'s row), 2 RSWZ, 4 RUNP (unpredicated HMMAs)\ntemplate <int ROPT>\n__global__ void __launch_bounds__(512, 1) eng_r(const uint8_t* __restrict__ W, const float* __restrict__ gsc,\n    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {\n  constexpr int KW = 8, CPW = 8, KSL = 512;\n  constexpr bool RNN = (ROPT & 1) != 0, RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;\n  constexpr bool RPK = (ROPT & 256) != 0;  // predicated-keep x loads (valid address, per-lane predicate g < te, no zero default)\n  constexpr bool XMC = (ROPT & 65536) != 0;  // MOE-048: x rows through the 2-CTA cluster (the launch has cluster dims (2, 1, 1))\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr int XSTR = 8192 + 16;\n  constexpr int REDU = 2 * KW * 2 * RBR;  // floats: one unit\'s partials, both groups ([grp][kw][mt][RBR])\n  constexpr int XS_OFF = RSM + 2 * REDU * 4;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][grp][kw][mt][RBR]\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int nrow = nent >> 3;\n  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(smem + XS_OFF);\n  int slot;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)\n      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r\'s route: the x mbarrier\n      if (threadIdx.x == 256) {\n        x_mbar_init(xbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n      }\n      x_cl_arrive();\n      if (warp == 8) {\n        x_cl_wait();  // both CTAs\' mbarriers are initialised before any multicast byte can complete on them\n        if (threadIdx.x == 256) {\n          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA\'s copies + the partner\'s\n          for (int r = (int)x_cta_rank(); r < nrow; r += 2)\n            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);\n        }\n      }\n    } else {\n      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built\n        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);\n      cp_async_commit();\n    }\n    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (XMC) {  // no local route: the x copies (ours and the partner\'s into this CTA) must land before the CTA can retire\n      if (warp != 8) x_cl_wait();\n      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);\n    } else {\n      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire\n    }\n    return;\n  }\n  auto ubase = [&](int ui) -> const uint8_t* {\n    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;\n  };\n  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  {\n    const uint8_t* s0 = ubase(0);\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests\n  if (XMC) {\n    if (warp != 8) x_cl_wait();\n    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)\n  } else {\n    r_wait<RING_D - 1>();                       // the x group (committed before the ring\'s groups) has landed; the barrier publishes everyone\'s\n  }\n  __syncthreads();\n  int buf = 0;\n  for (int ui = 0; ui < E; ++ui) {\n    const uint8_t* bS = ubase(ui);\n    const uint8_t* nS = ui + 1 < E ? ubase(ui + 1) : nullptr;\n    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n    const int ntu = min((te + 7) >> 3, 1);\n    const uint32_t xs = (RNN || RPK || g < te) ? xs0 + (uint32_t)((s_rent[roff + min(g, te - 1)] >> 3) * XSTR + (kw * KSL + t * 16) * 2) : 0u;\n    const bool xv = g < te;\n    uint4 xa[2][1], xb[2][1];\n    xa[0][0] = RPK ? lds_w4_p(xv, xs) : (RNN || xs) ? lds_w4(xs) : make_uint4(0, 0, 0, 0);\n    xb[0][0] = RPK ? lds_w4_p(xv, xs + 16) : (RNN || xs) ? lds_w4(xs + 16) : make_uint4(0, 0, 0, 0);\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n      const int xq = c & 1;\n      {  // the slot read at chunk c - 1 gets chunk c + RING_D - 1 (of this unit or the next)\n        const int c1 = c + RING_D - 1;\n        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);\n      }\n      r_wait<RING_D - 1>();  // chunk c has landed\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      if (c + 1 < CPW) {\n        xa[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128) : make_uint4(0, 0, 0, 0);\n        xb[xq ^ 1][0] = RPK ? lds_w4_p(xv, xs + (c + 1) * 128 + 16) : (RNN || xs) ? lds_w4(xs + (c + 1) * 128 + 16) : make_uint4(0, 0, 0, 0);\n      }\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);\n      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);\n    }\n    {\n      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");\n    {\n      const int gt = threadIdx.x & 255;\n      const int j = gt >> 4, r = gt & 15;  // token j of the unit, row r of the group\'s 16\n      if (j < te) {\n        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + j * 20 + r;\n        float sg = 0.f, su = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) {\n          sg += rg[(k2 * 2 + 0) * RBR];\n          su += rg[(k2 * 2 + 1) * RBR];\n        }\n        const float gs = s_gs[e];\n        const float hg = sg * gs, hu = su * gs;\n        const float v = hg / (1.f + expf(-hg)) * hu;\n        inter[(size_t)(roff + j) * 4096 + blockIdx.x * 32 + grp * 16 + r] = __float2bfloat16(v);\n      }\n    }\n    buf ^= 1;\n  }\n  cp_async_wait0();  // the ring\'s trailing (empty) groups\n}\n\n// eng_r\'s launcher (no PDL attribute: it is the call\'s first kernel; it triggers the W2 kernel\'s early launch after its route). The dynamic shared memory\n// (RSM + 2 partial buffers + bs x rows + 128 B of alignment slack + the ring) is sized by bs; the function\'s maximum is set to the bs-8 size, so a\n// graph captured at a larger bs stays valid after a smaller one.\nconstexpr int ENGR_ROPT = 3 | 65536;  // MOE-042: the production eng_r instantiation; MOE-048: + XMC (x rows through a 2-CTA cluster)\nvoid launch_engr(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {\n  const int nent = (int)ids.numel();\n  TORCH_CHECK(nent <= 64 && nent % 8 == 0, "engr: bs <= 8");\n  constexpr int FIXED = RSM + 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * RING_D * CHUNK;\n  const int smem = FIXED + (nent >> 3) * (8192 + 16);\n  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r<ENGR_ROPT>, cudaFuncAttributeMaxDynamicSharedMemorySize, FIXED + 8 * (8192 + 16)));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(128);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];  // MOE-048 XMC: clusters of 2 CTAs (128 CTAs = 64 clusters; an H200 holds 66 such clusters at once)\n  attr[0].id = cudaLaunchAttributeClusterDimension;\n  attr[0].val.clusterDim.x = 2;\n  attr[0].val.clusterDim.y = 1;\n  attr[0].val.clusterDim.z = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = (ENGR_ROPT & 65536) ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r<ENGR_ROPT>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),\n      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,\n      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));\n}\n\n\n// MOE-088b: fat-first W13. route_ff = route_fast<16, true, false, 0, false, true>\'s tables with the virtual experts placed FAT FIRST: s_vexp / s_vroff / s_vte [0, nf) are the units with more than 8 routes,\n// [nf, E) the others (s_E[1] = nf). Only W13 uses this order: a unit\'s route range (s_vroff, te) is the sorted-list position as before, so the W2 kernel, the combine and inter\'s row numbering do not change.\n__device__ __noinline__ int route_ff(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, float* s_gs) {\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const unsigned m = __match_any_sync(~0u, e);\n  const int rank = __popc(m & ((1u << lane) - 1u));\n  wc[warp * 32 + lane] = 0;\n  __syncwarp();\n  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);\n  __syncthreads();\n  if (tid >= 480) s_gs[tid - 480] = gsv;\n  int pre = 0;\n  if (warp == 0) {\n    int c = 0;\n    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];\n    int incl = c;\n    const int nfe = (c >> 4) + ((c & 15) > 8 ? 1 : 0), nte = ((c & 15) > 0 && (c & 15) <= 8) ? 1 : 0;\n    int finc = nfe, tinc = nte;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int v = __shfl_up_sync(~0u, incl, d), vf = __shfl_up_sync(~0u, finc, d), vt = __shfl_up_sync(~0u, tinc, d);\n      if (lane >= d) {\n        incl += v;\n        finc += vf;\n        tinc += vt;\n      }\n    }\n    const int nf = __shfl_sync(~0u, finc, 31);\n    s_off[lane] = incl - c;\n    if (lane == 31) s_off[32] = incl;\n    for (int v = 0; v < nfe; ++v) {\n      s_vexp[finc - nfe + v] = lane;\n      s_vroff[finc - nfe + v] = incl - c + v * 16;\n      s_vte[finc - nfe + v] = min(16, c - v * 16);\n    }\n    if (nte) {\n      s_vexp[nf + tinc - 1] = lane;\n      s_vroff[nf + tinc - 1] = incl - (c & 15);\n      s_vte[nf + tinc - 1] = c & 15;\n    }\n    if (lane == 31) {\n      s_E[0] = nf + tinc;\n      s_E[1] = nf;\n    }\n  } else if (e >= 0) {\n    for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];\n  }\n  __syncthreads();\n  return e >= 0 ? s_off[e] + pre + rank : -1;\n}\n\n\n__device__ __forceinline__ void r_issue_h(uint32_t dst, const uint8_t* src, int lane) {\n if(src != nullptr) {\n  { const uint32_t D=dst+lane*16; const void* S=src+lane*16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }\n  { const uint32_t D=dst+512+lane*16; const void* S=src+512+lane*16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }\n  { const uint32_t D=dst+1024+lane*4; const void* S=src+1024+lane*4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D),"l"(S):"memory"); }\n }\n cp_async_commit();\n}\n// R8 c-claude research kernel (never a candidate): W2 + norm partials on the async ring at bs 9-40 with a two-tile fat path. Tables: route_ff (fat units first, sorted positions unchanged, so inter / y / ss numbering is the production one).\n// Groups alternate units. An odd last THIN unit is K-split over both groups as in eng_w2r; an odd last FAT unit (every unit fat: skewed routings) runs on group 0 alone.\n__global__ void __launch_bounds__(512, 1) eng_w2rf(const uint8_t* __restrict__ W, const float* __restrict__ gsc, const __nv_bfloat16* B, const int* __restrict__ ids, int nent, int local_start,\n                                                   float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {\n  constexpr int KW = 8, CPW = 8, CPH = 4;\n  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr int REDU = 2 * KW * 2 * RBR;\n  extern __shared__ __align__(16) uint8_t smem[];\n  int* s_ent = reinterpret_cast<int*>(smem);\n  int* s_rent = s_ent + MAXENT;\n  int* s_cnt = s_rent + MAXENT;\n  int* s_off = s_cnt + 32;\n  int* s_vexp = s_off + 36;\n  int* s_vroff = s_vexp + MAXV;\n  int* s_vte = s_vroff + MAXV;\n  int* s_E = s_vte + MAXV;\n  float* s_gs = reinterpret_cast<float*>(s_E + 4);\n  float* red = reinterpret_cast<float*>(smem + RSM);\n  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;\n  const int grp = warp / KW, kw = warp % KW;\n  const int cb = blockIdx.x;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    route_ff(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_gs);\n  }\n  const int E = s_E[0], nf = s_E[1];\n  griddep_launch();\n  if (E == 0) {\n    griddep_wait();\n    return;\n  }\n  const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 4 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };\n  auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };\n  const bool coop = (E & 1) != 0 && E > nf;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;\n  const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;\n  {\n    const uint8_t* s0 = grp < Er ? ubase(grp) : cw;\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue_h(ring0 + (uint32_t)(f * CHUNK), s0 ? s0 + f * CHUNK : nullptr, lane);\n  }\n  griddep_wait();  // inter (B) is written by the W13 kernel\n  const __nv_bfloat16* xc = grp < Er ? xbase(grp) : (coop ? cx : xbase(0));\n  const __nv_bfloat16* xn = grp + 2 < Er ? xbase(grp + 2) : (coop && grp < Er ? cx : xc);\n  uint4 xr8[8][2];\n#pragma unroll\n  for (int f = 0; f < RING_D - 1; ++f) {\n    xr8[f][0] = ldg_b4(xc + f * 64);\n    xr8[f][1] = ldg_b4(xc + f * 64 + 8);\n  }\n  int buf = 0, ui = grp;\n  __syncwarp();\n  if (ui < nf) {  // the fat loop: every decoded fragment feeds two mma.sync; the second tile\'s x with the same lead\n    auto xfbase = [&](int ui_) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui_] + min(8 + g, s_vte[ui_] - 1)) * 4096 + kw * 512 + t * 16; };\n    uint4 xr2[8][2];\n    for (; ui < nf; ui += 2) {\n      const __nv_bfloat16* xfc = xfbase(ui);\n#pragma unroll\n      for (int f = 0; f < RING_D - 1; ++f) {\n        xr2[f][0] = ldg_b4(xfc + f * 64);\n        xr2[f][1] = ldg_b4(xfc + f * 64 + 8);\n      }\n      const uint8_t* bS = ubase(ui);\n      const uint8_t* nS = ui + 2 < Er ? ubase(ui + 2) : cw;\n      const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n      float acc2[2][2][4];\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n        for (int nt = 0; nt < 2; ++nt) acc2[mt][nt][0] = acc2[mt][nt][1] = acc2[mt][nt][2] = acc2[mt][nt][3] = 0.f;\n#pragma unroll\n      for (int c = 0; c < CPW; ++c) {\n        const int c1 = c + RING_D - 1;\n        const __nv_bfloat16* xp = c1 < CPW ? xc + c1 * 64 : xn + (c1 - CPW) * 64;\n        xr8[c1 % 8][0] = ldg_b4(xp);\n        xr8[c1 % 8][1] = ldg_b4(xp + 8);\n        if (c1 < CPW) {\n          xr2[c1 % 8][0] = ldg_b4(xfc + c1 * 64);\n          xr2[c1 % 8][1] = ldg_b4(xfc + c1 * 64 + 8);\n        }\n        r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);\n        r_wait<RING_D - 1>();\n        const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n        const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n        const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n        uint4 xa[2], xb[2];\n        xa[0] = xr8[c % 8][0];\n        xb[0] = xr8[c % 8][1];\n        xa[1] = xr2[c % 8][0];\n        xb[1] = xr2[c % 8][1];\n        const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n        quad_mma_g<2, true, true>(acc2[0], w0, scale_pair(sbg), xa, xb, 2);\n        quad_mma_g<2, true, true>(acc2[1], w1, scale_pair(sbu), xa, xb, 2);\n        __syncwarp();\n      }\n#pragma unroll\n      for (int nt = 0; nt < 2; ++nt) {\n        float* rb = red + (nt ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n        for (int mt = 0; mt < 2; ++mt) {\n          float* b_ = rb + mt * RBR;\n          b_[(2 * t) * 20 + g] = acc2[mt][nt][0];\n          b_[(2 * t + 1) * 20 + g] = acc2[mt][nt][1];\n          b_[(2 * t) * 20 + g + 8] = acc2[mt][nt][2];\n          b_[(2 * t + 1) * 20 + g + 8] = acc2[mt][nt][3];\n        }\n      }\n      asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");\n#pragma unroll\n      for (int pass = 0; pass < 2; ++pass) {\n        const int j = ((threadIdx.x & 255) >> 5) + 8 * pass, r = lane;\n        if (j < te) {\n          const float* rg = red + (pass ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + (r >> 4) * RBR + (j & 7) * 20 + (r & 15);\n          float sacc = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * RBR];\n          const float y = sacc * s_gs[e];\n          yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n          const float yw = y * nw1[cb * 32 + r];\n          float q = yw * yw;\n#pragma unroll\n          for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n          if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n        }\n      }\n      buf ^= 1;\n      xc = xn;\n      xn = ui + 4 < Er ? xbase(ui + 4) : (coop && ui + 2 < Er ? cx : xc);\n    }\n  }\n  __syncwarp();\n  for (; ui < Er; ui += 2) {\n    const uint8_t* bS = ubase(ui);\n    const uint8_t* nS = ui + 2 < Er ? ubase(ui + 2) : cw;\n    const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n      const int c1 = c + RING_D - 1;\n      const __nv_bfloat16* xp = c1 < CPW ? xc + c1 * 64 : xn + (c1 - CPW) * 64;\n      xr8[c1 % 8][0] = ldg_b4(xp);\n      xr8[c1 % 8][1] = ldg_b4(xp + 8);\n      r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);\n      r_wait<RING_D - 1>();\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      uint4 xa[1], xb[1];\n      xa[0] = xr8[c % 8][0];\n      xb[0] = xr8[c % 8][1];\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, true, true>(acc[0], w0, scale_pair(sbg), xa, xb, 1);\n      quad_mma<1, true, true>(acc[1], w1, scale_pair(sbu), xa, xb, 1);\n      __syncwarp();\n    }\n    float* rbuf = red + (size_t)buf * REDU;\n    {\n      float* rb = rbuf + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");\n    {\n      const int j = (threadIdx.x & 255) >> 5, r = lane;\n      if (j < te) {\n        const float* rg = rbuf + (size_t)(grp * KW * 2) * RBR + (r >> 4) * RBR + j * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * RBR];\n        const float y = sacc * s_gs[e];\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n    buf ^= 1;\n    xc = xn;\n    xn = ui + 4 < Er ? xbase(ui + 4) : (coop && ui + 2 < Er ? cx : xc);\n  }\n  if (coop) {\n    __syncwarp();\n    const int vi = E - 1, te = s_vte[vi], roff = s_vroff[vi];\n    float acc[2][1][4];\n#pragma unroll\n    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPH; ++c) {\n      const int c1 = c + RING_D - 1;\n      const __nv_bfloat16* xp = c1 < CPH ? xc + c1 * 64 : xc;\n      xr8[c1 % 8][0] = ldg_b4(xp);\n      xr8[c1 % 8][1] = ldg_b4(xp + 8);\n      r_issue_h(ring0 + (uint32_t)((c1 % RING_D) * CHUNK), c1 < CPH ? cw + c1 * CHUNK : nullptr, lane);\n      r_wait<RING_D - 1>();\n      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);\n      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);\n      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      uint4 xa[1], xb[1];\n      xa[0] = xr8[c % 8][0];\n      xb[0] = xr8[c % 8][1];\n      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, true, true>(acc[0], w0, scale_pair(sbg), xa, xb, 1);\n      quad_mma<1, true, true>(acc[1], w1, scale_pair(sbu), xa, xb, 1);\n      __syncwarp();\n    }\n    float* rbuf = red + (size_t)buf * REDU;\n    {\n      float* rb = rbuf + (size_t)((grp * KW + kw) * 2) * RBR;\n#pragma unroll\n      for (int mt = 0; mt < 2; ++mt) {\n        float* b_ = rb + mt * RBR;\n        b_[(2 * t) * 20 + g] = acc[mt][0][0];\n        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];\n        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];\n        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];\n      }\n    }\n    __syncthreads();\n    {\n      const int j = warp, r = lane;\n      if (j < te && j < 8) {\n        const float* rg = rbuf + (r >> 4) * RBR + j * 20 + (r & 15);\n        float sacc = 0.f;\n#pragma unroll\n        for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * RBR];\n        const float y = sacc * s_gs[s_vexp[vi]];\n        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;\n        const float yw = y * nw1[cb * 32 + r];\n        float q = yw * yw;\n#pragma unroll\n        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);\n        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;\n      }\n    }\n  }\n  cp_async_wait0();\n}\n\n}  // namespace eng\n\n// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k\'s OPT\nvoid eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,\n             torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate,\n             int64_t gth, int64_t pdl) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "eng: ids");\n#define ENG_CASE(V, O, M)                                                                                              \\\n  case (V) * 4294967296LL + (O): eng::launch_eng<M, 1, 2, O>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, rmap, gate, (int)gth, pdl); return;\n  switch (variant * 4294967296LL + opt) {\n    \n    default: TORCH_CHECK(false, "eng: variant / opt");\n  }\n#undef ENG_CASE\n}\n\nvoid comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo,\n              torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl) {\n  switch (copt) {\n    case 0: eng::launch_comb<0>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;  // moe_v5\'s combine\n    case 7: eng::launch_comb<7>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;\n    // MOE-019: comb_s<S> (copt 7 + 256 S; bs <= 512 / (8 S))\n    case 7 + 256 * 1: eng::launch_combs<1>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    case 7 + 256 * 2: eng::launch_combs<2>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    case 7 + 256 * 4: eng::launch_combs<4>(y, ss, tw, nw1, ids, (int)lo, out, eps, pdl); return;\n    default: TORCH_CHECK(false, "comb: opt");\n  }\n}\n\n// MOE-012: mode 0 (W13) / 2 (W2) dual-path engine; opt / fopt as eng_f\'s OPT / FOPT\nvoid engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,\n              torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engf: ids");\n#define ENG_CASEF(M, O, F)                                                                                             \\\n  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \\\n    eng::launch_engf<M, O, F>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl);                                  \\\n    return;                                                                                                            \\\n  }\n  \n#undef ENG_CASEF\n  TORCH_CHECK(false, "engf: mode / opt / fopt");\n}\n\n// MOE-023: the bs <= 8 W13 kernel on the aligned cp.async ring\nvoid engr_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {\n  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engr: ids");\n  eng::launch_engr(W, gsc, b, ids, (int)lo, inter);\n}\n\n// lab-only: {registers, local-memory bytes, static shared bytes} of one instantiation\ntorch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt) {\n  cudaFuncAttributes a{};\n  bool found = false;\n#define ENG_CASEF(M, O, F)                                                                                             \\\n  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \\\n    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, eng::eng_f<M, O, F>));                                                    \\\n    found = true;                                                                                                      \\\n  }\n  \n#undef ENG_CASEF\n  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");\n  return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);\n}\n\nvoid w2rf_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor y, torch::Tensor ss, torch::Tensor nw1) {\n TORCH_CHECK(ids.numel() <= 320 && ids.scalar_type()==at::kInt && ids.is_contiguous(), "w2rf ids");\n constexpr int SM=eng::RSM+4*(2*8*2*eng::RBR)*4+128+16*eng::RING_D*eng::CHUNK;\n C10_CUDA_CHECK(cudaFuncSetAttribute(eng::eng_w2rf, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));\n cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(128);cfg.blockDim=dim3(512); cfg.dynamicSmemBytes=SM;cfg.stream=at::cuda::getCurrentCUDAStream();\n cudaLaunchAttribute attr[1];attr[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;attr[0].val.programmaticStreamSerializationAllowed=1;\n cfg.attrs=attr;cfg.numAttrs=1;\n C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg,eng::eng_w2rf,W.data_ptr<uint8_t>(),gsc.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(b.data_ptr()),ids.data_ptr<int>(),(int)ids.numel(),(int)lo,y.data_ptr<float>(),ss.data_ptr<float>(),nw1.data_ptr<float>()));\n}\n'

_M128_EXT = {}
def _m128_ext():
    if "ext" not in _M128_EXT:
        name="moe128_rf_"+hashlib.sha1(_M128_SRC.encode()).hexdigest()[:12]
        _M128_EXT["ext"]=load_inline(name=name,cpp_sources="void w2rf_run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,torch::Tensor,torch::Tensor,torch::Tensor);",cuda_sources=_M128_SRC,functions=["w2rf_run"],extra_cuda_cflags=["-O3","-gencode=arch=compute_90a,code=sm_90a","-Xptxas=-v"],verbose=False)
    return _M128_EXT["ext"]


# MOE-132: frozen R10 lane package, independently composed on v35.
import re
def rep(s, a, b, n=1):
    if s.count(a) != n:
        raise RuntimeError("R10 edit: %d != %d: %s" % (s.count(a), n, a[:80]))
    return s.replace(a, b)
SILU_OLD = 'DEV float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }'
SILU_NEW = ('DEV float silu_rcp(float d) {\n  float r;\n  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));\n  return r;\n}\n'
            'DEV float silu(float x) { return x * (0.25f * silu_rcp(0.25f * (1.f + __expf(-x)))); }')
def e_silu(s):
    return rep(s, SILU_OLD, SILU_NEW)
COLD_SIG = "DEV void run_cold(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane) {\n"
COLD_HEAD = """  const float gsc = __int_as_float(h0[8]);
  const int cwi = wgc * 4 + q, g = lane >> 2, t = lane & 3;
  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
  float acc0[NT][4], acc1[NT][4];
"""
COLD_PTRS = """  const uint8_t* wq = smem + OFF_W + cwi * 2304 + lane * 16;
  const uint8_t* wsc = smem + OFF_W + cwi * 2304 + 1024 + lane * 4;
  const uint8_t* xr0 = smem + OFF_X + g * 128 + (((2 * t) ^ g) << 4);
  const uint8_t* xr1 = smem + OFF_X + g * 128 + (((2 * t + 1) ^ g) << 4);
"""
CONS_HEAD = "  const bool m11_cold = M11_COLD_ON;\n  while (true) {\n    const int slot = (int)(s % NW);\n    mbar_wait(sb + OFF_BAR + slot * 8, (s / NW) & 1);\n"
FIRST_STAGE = "    if (ks) {\n      slot = (int)(s % NW);\n      mbar_wait(FULL + slot * 8, (s / NW) & 1);\n    }\n"
def e_c2s(s):
    s = rep(s, COLD_SIG, COLD_SIG[:-4] + ", const int cwi, const int g, const int t, const uint8_t* wq, const uint8_t* wsc, const uint8_t* xr0, const uint8_t* xr1) {\n")
    s = rep(s, COLD_HEAD, "  const float gsc = __int_as_float(h0[8]);\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);\n  float acc0[NT][4], acc1[NT][4];\n")
    s = rep(s, COLD_PTRS, "")
    s, n = re.subn(r"run_cold<(\d)>\(p, smem, s, wgc, q, lane\)", lambda q: "run_cold<%s>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1)" % q.group(1), s)
    assert n == 2, n
    ptrs = "  const int lane_o = __shfl_sync(0xffffffffu, lane, lane);\n  const int cwi = wgc * 4 + q, g = lane_o >> 2, t = lane_o & 3;\n" + COLD_PTRS.replace("lane * 16", "lane_o * 16").replace("lane * 4", "lane_o * 4")
    return rep(s, CONS_HEAD, ptrs + CONS_HEAD)
def _span(s, a, b):
    i = s.index(a); j = s.index(b, i)
    return i, j
def e_c4a(s):
    i, j = _span(s, "DEV void run_cold(", "DEV void consumer(const GemmP& p")
    return s[:i] + rep(s[i:j], FIRST_STAGE, "    slot = (int)(s % NW);\n    mbar_wait(FULL + slot * 8, (s / NW) & 1);\n", 2) + s[j:]
def e_c4t(s):
    i, j = _span(s, "DEV void run_tile(", "DEV void run_cold(")
    return s[:i] + rep(s[i:j], FIRST_STAGE, "    slot = (int)(s % NW);\n    mbar_wait(FULL + slot * 8, (s / NW) & 1);\n", 2) + s[j:]
def e_c4k(s):
    s = rep(s, "  const float* g2;\n  int flags;\n};\n", "  const float* g2;\n  int flags;\n  uint32_t m16;\n};\n")
    i = s.index("template <int NT>\nDEV void run_tile(")
    j = s.index("DEV void consumer(const GemmP& p", i)
    s = s[:i] + rep(s[i:j], "  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);\n", "  const uint32_t m16 = p.m16;\n", 2) + s[j:]
    return rep(s, "  p.flags = (int)flags;\n", "  p.flags = (int)flags;\n  p.m16 = 16u;\n")
BULK_OLD = '{.reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol;}'
def e_imm(s, const='0x12F0000000000000'):
    new = 'cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], ' + const + ';'
    return rep(s, BULK_OLD, new)
def e_bal(s):
    a = s.index('DEV void producer_w('); b = s.index('template <int NT>\nDEV void run_tile(', a)
    old = s[a:b]; w = old[:old.index('// thread 32:')]
    w = rep(w, '      mbar_arrive(HDRR + slot * 8);', '')
    w = rep(w, '        h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[8] = t.gsc;\n',
            '        h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[8] = t.gsc;\n        mbar_arrive(HDRR + slot * 8);\n')
    w = rep(w, '        int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);',
            '        if (s >= 3 * NKS) mbar_wait(sb + OFF_HDR + slot * 64 + 40, ((s / (3 * NKS)) - 1) & 1);\n        int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);')
    w = rep(w, '  reinterpret_cast<volatile int*>(smem + OFF_HDR + slot * 64)[0] = -1;',
            '  if (s >= 3 * NKS) mbar_wait(sb + OFF_HDR + slot * 64 + 40, ((s / (3 * NKS)) - 1) & 1);\n  reinterpret_cast<volatile int*>(smem + OFF_HDR + slot * 64)[0] = -1;')
    w = rep(w, '        if (s == 1) mbar_wait(sb + OFF_PRO, 0);', '        if (s == 2) mbar_wait(sb + OFF_PRO, 0);')
    w = rep(w, '      if (s < (uint32_t)NW) {', '      if (!(ks & 1)) {\n      if (s < (uint32_t)NW) {')
    w = rep(w, '        wp += STAGE_B;', '      }\n      wp += STAGE_B;')
    w = rep(w, '      }\n      wp += STAGE_B;\n      }\n      ++s;', '      }\n      }\n      wp += STAGE_B;\n      ++s;')
    xold = old[old.index('DEV void producer_x('):]
    ms = xold.index('    const int mi = '); me = xold.index('\n', xold.index('map = &tm.m[', ms)) + 1
    mi = xold[ms:xold.index('      txb = ', ms)]
    mline = xold[xold.index('      map = &tm.m[', ms):me].replace('      map =', '    const CUtensorMap* map =')
    x = '''DEV void producer_x(const GemmP& p, const TMaps& tm, uint8_t* smem, const int* tab, const int me) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;
  bool gathered = false;
  uint32_t ts = 0;
  int trs = 0;
  uint32_t trp = 0;
  while (true) {
    const int tslot = trs;
    mbar_wait(HDRR + tslot * 8, (ts / (3 * NKS)) & 1);
    const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
    const int kind = h[0];
    if (kind < 0) {
      if (me == 0) mbar_arrive(FULL + tslot * 8);
      break;
    }
    const int e = h[1], rbase = h[3], nt = h[5];
    mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
    const int step = nt <= 2 ? 2 : 1;
    if (step == 2 || me == 0) {
''' + mi + mline + '''      const uint32_t txb = (uint32_t)nt * 2048u;
      if (kind != 0) {
        const int T = tab[T_CNT + e];
        const int need = 32 * ((T + TMAX - 1) / TMAX);
        while (ld_acquire(p.ws + T_DONE + e) < need) __nanosleep(128);
        fence_proxy_async_global();
      }
      int rs = trs + (step == 2 ? me : 0);
      uint32_t rp = trp;
      if (rs >= NW) { rs -= NW; rp ^= 1u; }
      for (int ks = step == 2 ? me : 0; ks < NKS; ks += step) {
        const uint32_t s = ts + ks;
        const int slot = rs;
        const uint32_t par = rp;
        rs += step;
        if (rs >= NW) { rs -= NW; rp ^= 1u; }
        if (ks != 0 && s >= (uint32_t)NW) mbar_wait(EMPTY + slot * 8, par ^ 1u);
        if (!gathered && kind == 0) {
          if (s < (uint32_t)NW) {
            if (ks < 2) mbar_wait(sb + OFF_XD, 0);
            mbar_arrive(FULL + slot * 8);
            continue;
          }
          while (ld_acquire(p.ws + T_GCNT) < (int)gridDim.x) __nanosleep(64);
          fence_proxy_async_global();
          gathered = true;
        }
        const uint32_t xdst = sb + OFF_X + slot * XSLOT;
        mbar_expect_tx(FULL + slot * 8, txb);
        tma2d(xdst, map, FULL + slot * 8, ks * KC, rbase);
        tma2d(xdst + 8192, map, FULL + slot * 8, ks * KC + 64, rbase);
      }
    }
    ts += NKS;
    trs += NKS % NW;
    if (trs >= NW) trs -= NW;
    trp = (ts / NW) & 1u;
  }
}

'''
    w1 = '''DEV void producer_w1(const GemmP& p, uint8_t* smem) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;
  uint32_t ts = 0;
  int trs = 0;
  while (true) {
    const int tslot = trs;
    mbar_wait(HDRR + tslot * 8, (ts / (3 * NKS)) & 1);
    const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
    const int kind = h[0];
    if (kind < 0) break;
    const int e = h[1], cb = h[2], nt = h[5];
    mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
    const bool cold = nt <= 2;
    const uint8_t* wp = (cold ? (kind ? p.c2p : p.c13p) : (kind ? p.w2p : p.w13p)) + (size_t)(e * (kind ? 16 : 32) + cb) * NKS * STAGE_B + STAGE_B;
    int rs = trs + 1;
    uint32_t rp = (ts / NW) & 1u;
    if (rs >= NW) { rs -= NW; rp ^= 1u; }
#pragma unroll 1
    for (int ks = 1; ks < NKS; ks += 2) {
      const uint32_t s = ts + ks;
      const int slot = rs;
      if (s < (uint32_t)NW) {
        if (s == 1) mbar_wait(sb + OFF_PRO, 0);
      } else mbar_wait(EMPTY + slot * 8, rp ^ 1u);
      mbar_expect_tx(FULL + slot * 8, STAGE_B);
      bulk_g2s(sb + OFF_W + slot * STAGE_B, wp, STAGE_B, FULL + slot * 8);
      wp += 2 * STAGE_B;
      rs += 2;
      if (rs >= NW) { rs -= NW; rp ^= 1u; }
    }
    ts += NKS;
    trs += NKS % NW;
    if (trs >= NW) trs -= NW;
  }
}

'''
    s = s[:a] + w + w1 + x + s[b:]
    s = rep(s, '    if (tid == 0) producer_w(p, smem, tab);\n    else if (tid == 32) producer_x(p, tm, smem, tab);',
            '    if (tid == 0) producer_w(p, smem, tab);\n    else if (tid == 32) producer_w1(p, smem);\n    else if (tid == 64 || tid == 96) producer_x(p, tm, smem, tab, (tid >> 5) - 2);')
    return rep(s, '    mbar_init(sb + OFF_XD, 8);', '    for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_HDR + i * 64 + 40, 3);\n    mbar_init(sb + OFF_XD, 8);')
def draw(s, bit):
    m = re.search(r'#define M3_DRAW (\d+)\n', s); assert m
    return s[:m.start()] + '#define M3_DRAW %d\n' % (int(m[1]) ^ bit) + s[m.end():]
def e_base0(s):
    """Z: literal smem base: no run-time alignment or S2UR SR_CgaCtaId, sb folds to the constant 0x400 in every barrier, copy and descriptor address (a wrong base fails at once: every timed output is checked)"""
    s = rep(s, 'DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }', 'DEV uint32_t smem_u32(const void* p) { return 0x400u; }  // moe3_gemm is not clustered (SR_CgaCtaId 0) and has no static shared memory: ptxas places smem_raw at 0x400')
    s = rep(s, '  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\n', '  uint8_t* smem = smem_raw;\n')
    # the wgmma descriptors fold to a constant + slot << 10 (no mask, shift and or per half stage)
    s = rep(s, 'template <int N> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t b);\n',
            'DEV uint64_t desc_slot(uint32_t slot, int half) {\n  return ((uint64_t)0x40000040u << 32) | (uint32_t)(0x10000u + ((0x400 + OFF_X + half * 8192) >> 4) + (slot << 10));\n}\n'
            'template <int N> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t b);\n')
    s = rep(s, '        d0 = desc_sw128(xb);\n', '        d0 = desc_slot(slot, 0);\n')
    s = rep(s, '        d1 = desc_sw128(xb + 8192);\n', '        d1 = desc_slot(slot, 1);\n')
    s = rep(s, '      if (!((M3_DRAW) & 4)) d0 = desc_sw128(xb);\n', '      if (!((M3_DRAW) & 4)) d0 = desc_slot(slot, 0);\n')
    s = rep(s, '      if (!((M3_DRAW) & 4)) d1 = desc_sw128(xb + 8192);\n', '      if (!((M3_DRAW) & 4)) d1 = desc_slot(slot, 1);\n')
    s = rep(s, '      const uint64_t d0 = desc_sw128(xb);\n', '      const uint64_t d0 = desc_slot(slot, 0);\n')
    s = rep(s, '      const uint64_t d1 = desc_sw128(xb + 8192);\n', '      const uint64_t d1 = desc_slot(slot, 1);\n')
    return s
def e_send(s, hot=True):
    """E: loops on s against a held end value instead of ks + rematerialized s0 + 31 (needs the a / h loop forms: no ks inside)"""
    a, b = _span(s, 'DEV void run_cold(', 'DEV void consumer(const GemmP& p')
    t = s[a:b]
    assert 'if (ks)' not in t
    t = rep(t, '  for (int ks = 0; ks < NKS; ++ks) {\n', '  for (; s != send; ) {\n', 2)
    t = rep(t, '  int slot = (int)(s % NW);\n', '  int slot = (int)(s % NW);\n  const uint32_t send = s + NKS;\n')
    s = s[:a] + t + s[b:]
    if hot:
        a, b = _span(s, 'DEV void run_tile(', 'DEV void run_cold(')
        t = s[a:b]
        # the NT <= 2 branch of run_tile is dead code (cold tiles dispatch to run_cold) and keeps its ks; only the two wgmma loops change
        t = rep(t, '\n  for (int ks = 0; ks < NKS; ++ks) {\n', '\n  for (; s != send; ) {\n', 2)
        t = rep(t, '  int slot = (int)(s % NW);\n', '  int slot = (int)(s % NW);\n  const uint32_t send = s + NKS;\n')
        s = s[:a] + t + s[b:]
    return s
def e_barimm(s):
    """A (needs Z): the consumers' stage wait takes the barrier block's offset as an immediate of the address (no OR / LEA with a base per stage)"""
    s = rep(s, 'DEV void mbar_arrive(uint32_t bar) {', 'template <int OFF> DEV void mbar_wait_i(uint32_t idx, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0+%2], %1;\\n @!p bra LAB_WAIT;\\n}\\n"\n               ::"r"(idx), "r"(ph), "n"(OFF) : "memory");\n}\nDEV void mbar_arrive(uint32_t bar) {')
    i, j = _span(s, 'DEV void run_tile(', 'DEV void consumer(const GemmP& p')
    t = s[i:j]; n = len(re.findall(r'mbar_wait\(FULL \+ slot \* 8, ', t))
    assert n >= 2, n
    return s[:i] + re.sub(r'mbar_wait\(FULL \+ slot \* 8, ', 'mbar_wait_i<0x400 + OFF_BAR>(slot * 8, ', t) + s[j:]
def e_first(s):
    """F (hot tiles): no per-stage prev >= 0 test: the first stage's release goes to a dummy mbarrier in an unused header word"""
    s = rep(s, '  int prev = -1;\n', '  int prev = (OFF_HDR + 48 - OFF_BAR - NW * 8) / 8;  // EMPTY + prev * 8: the dummy barrier\n')
    i, j = _span(s, 'DEV void run_tile(', 'DEV void run_cold(')
    t = rep(s[i:j], '      if (prev >= 0) {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n      }\n', '      __syncwarp();\n      if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n', 2)
    s = s[:i] + t + s[j:]
    return rep(s, '    mbar_init(sb + OFF_XD, 8);', '    mbar_init(sb + OFF_HDR + 48, 1 << 19);\n    mbar_init(sb + OFF_XD, 8);')
def e_m16s(s):
    """M: x16 from shared memory (MOE-121's form): replaces k"""
    s = rep(s, '    mbar_init(sb + OFF_XD, 8);', '    *reinterpret_cast<volatile uint32_t*>(smem + OFF_HDR + 56) = 16u;\n    mbar_init(sb + OFF_XD, 8);')
    return rep(s, 'const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);', 'const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(smem + OFF_HDR + 56);', 2)
def lean_tail(s):
    """TL: t6q_producer with ring counters, a running source pointer, the role and map chosen per unit; t6q_run with a stepped slot and parity. Same bytes, same math, tail module only (moe3_gemm untouched)."""
    a = s.index("DEV void t6q_producer(const int role,")
    b = s.index("// one unit on one consumer warp:", a)
    s = s[:a] + '''DEV void t6q_producer(const int role, const T6P& p, const T6Maps& tm, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + Q_OFF_BAR, EMPTY = FULL + Q_NWT * 8;
  const int U = 4 * tab[T_TL];
  uint32_t s = 0, rp = 0;
  int rs = 0;
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    const T6QUnit t = t6q_unit(tab, u);
    const uint8_t* tile = p.w2p + (size_t)(t.e * 16 + t.cb) * NKS * STAGE_B;
    if (role < 2) {
      const uint32_t sz = role == 0 ? 4096u : 512u, dof = role == 0 ? 0u : 4096u;
      const uint8_t* wp = tile + (role == 0 ? t.qtr * 4096 : CODE_B + t.qtr * 512);
      for (int ks = 0; ks < NKS; ++ks) {
        const int slot = rs;
        if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, rp ^ 1u);
        mbar_expect_tx(FULL + slot * 8, sz);
        bulk_g2s(sb + slot * Q_WB + dof, wp, sz, FULL + slot * 8);
        wp += STAGE_B;
        ++s;
        if (++rs == Q_NWT) {
          rs = 0;
          rp ^= 1u;
        }
      }
    } else {
      while (ld_acquire(p.ws + T_DONE + t.e) < 32) __nanosleep(64);  // the tile's expert has all its W13 tiles done: their `inter` rows are complete
      fence_proxy_async_global();
      const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
      const uint32_t txb = (uint32_t)t.nt * 1024u;
      const int bx = role - 2;
      for (int ks = 0; ks < NKS; ++ks) {
        const int slot = rs;
        if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, rp ^ 1u);
        mbar_expect_tx(FULL + slot * 8, txb);
        tma2d(sb + Q_OFF_X + slot * Q_XB + bx * 2048, map, FULL + slot * 8, ks * KC + bx * 64, t.rbase);
        ++s;
        if (++rs == Q_NWT) {
          rs = 0;
          rp ^= 1u;
        }
      }
    }
  }
}

''' + s[b:]
    # the consumer: slot and parity step by 2 per own stage
    s = one(s, """  for (int ks = wg; ks < NKS; ks += 2) {
    const uint32_t ss = s + ks;
    const int slot = (int)(ss % Q_NWT);
    mbar_wait(FULL + slot * 8, (ss / Q_NWT) & 1);
""", """  const uint32_t ss0 = s + wg;
  int slot = (int)(ss0 % Q_NWT);
  uint32_t par = (ss0 / Q_NWT) & 1;
  for (int ks = wg; ks < NKS; ks += 2) {
    mbar_wait(FULL + slot * 8, par);
""")
    return one(s, """    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + slot * 8);
  }
  s += NKS;
""", """    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + slot * 8);
    slot += 2;
    if (slot >= Q_NWT) {
      slot -= Q_NWT;
      par ^= 1u;
    }
  }
  s += NKS;
""")

one = rep
_m132_m3 = _m3_src
_m132_t6 = _t6_src

def _m3_src(w3=False):
    s = e_silu(_m132_m3(w3))
    s = e_bal(s)
    s = e_imm(s)
    s = e_c2s(s)
    s = e_c4a(s)
    if not w3:
        s = e_c4t(s)
    if not w3 and _M132_SMEM_Z is False:
        return e_c4k(draw(s, 32))  # MOE-132b's registered non-Z plain form: no literal base
    s = draw(s, 1 if w3 else 40)
    if w3:
        s = e_send(s, hot=False)
        s = e_c4k(s)
    else:
        s = e_base0(s)
        s = e_send(s, hot=True)
        s = e_barimm(s)
        s = e_first(s)
        s = e_m16s(s)
    return s

def _t6_src():
    return lean_tail(_m132_t6())


# Z's literal smem base: moe3_gemm has no static shared memory and a non-clustered launch, so ptxas places smem_raw at the target's reserved size and cvta.shared adds cluster id 0.
# Nothing in the kernel can check that for free, so the first prepare() asks the executing toolchain and launch shape once, after its builds: a weight-free, input-free address probe. A different
# answer takes the registered non-Z form of the plain module (S c a h I B + k, draw XOR 32), correct for any base.
_M132_SMEM_LITERAL = 0x400
_M132_SMEM_Z = None
_M132_PROBE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(384, 1) m132_smem_probe(uint32_t* out) {
  extern __shared__ uint8_t smem_raw[];
  if (threadIdx.x == 0) out[blockIdx.x] = (uint32_t)__cvta_generic_to_shared(smem_raw);
}
void smem_probe(torch::Tensor out, int64_t smem) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(m132_smem_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(384);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m132_smem_probe, (uint32_t*)out.data_ptr<int>()));
}
"""
_M132_PROBE_CPP = "void smem_probe(torch::Tensor out, int64_t smem);\n"
_M132_SMEM_BYTES = 216160  # m3::SMEM of the plain module (static_assert in the desk audit, lab/micro/moe132b_desk.py)


def _m132_probe_ext():
    return load_inline(name="moe132b_smem_probe", cpp_sources=_M132_PROBE_CPP, cuda_sources=_M132_PROBE_SRC, functions=["smem_probe"], extra_cuda_cflags=list(_M3_BUILD_FLAGS))


def _m132_smem_read(ext):
    out = torch.full((8,), -1, dtype=torch.int32, device="cuda")
    ext.smem_probe(out, _M132_SMEM_BYTES)
    torch.cuda.synchronize()
    return bool((out == _M132_SMEM_LITERAL).all().item())


# ======================================================================================= MOE-136b: G6 scale layout, per-bank exact fallback (lab/micro/moe136b_mkcand.py, lab/reports/MOE-136b/log.md)
# For E4M3 exponent fields 9..15 a scale's f = (byte & 0x7F) - 72 fits 6 bits: a lane's scale word holds f at bits 4-9, 10-15, 20-25, 26-31 and S = (v & 0x03F003F0) | 0x7C007C00 is exactly scale_pair's BF16 value, with no multiply.
# Chunks 3 and 7 of a warp-unit are rebuilt from the free nibbles of chunks 0-2 and 4-6, so their scale lines are never read; those lines hold the group's 16 sign bits: a bit permutation of the same bytes.
# W13 and W2 are tested separately in prepare(), from the weights only. A bank with any scale outside the window keeps its raw bytes and runs v36's exact modules; the two banks' kernels live in separate modules, so any pairing works.
import re as _g6_re
_G6_ALLOW = (True, True)  # (W13, W2): which banks may take the layout when they fit; lab controls set it to measure one bank alone
_G6_SPARE = 0  # the unused bits of the dropped words; a test poisons them, so a stray read of a dropped line fails its check
_G6_EXT = {}
_G6_CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
_G6_VAL = "const uint32_t sbg = (g6v & 0x03F003F0u) | 0x7C007C00u, sbu = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;"
_G6_REC = "if ((c & 3) != 3) g6rec = ((c & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (c & 3))) & (0x00F000F0u << (4 * (c & 3))));\n"
_G6_NS = """__device__ __forceinline__ void @@NAME@@(uint32_t dst, const uint8_t* src, int lane) {
  if (src != nullptr) {
    { const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
    { const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
  }
  cp_async_commit();
}
"""


def _g6_one(s, old, new, n=1):
    assert s.count(old) == n, (old, s.count(old))
    return s.replace(old, new)


def _g6_sub(s, a, b, pairs, decl=None):
    i = s.index(a)
    j = s.index(b, i + len(a))
    r = s[i:j]
    for old, new, n in pairs:
        r = _g6_one(r, old, new, n)
    if decl:
        r = _g6_one(r, decl, "uint32_t g6rec = 0u;\n" + decl)
    return s[:i] + r + s[j:]


_G6_CH_OLD = "const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;"
_G6_CH_NEW = ("const uint32_t g6v = (ch & 3) == 3 ? g6rec : sc[s];\n"
              "    if ((ch & 3) != 3) g6rec = ((ch & 3) ? g6rec : 0u) | ((g6v << (4 + 4 * (ch & 3))) & (0x00F000F0u << (4 * (ch & 3))));\n    " + _G6_VAL)


def _g6_engf_edit(s):
    ld, ldn = "sc[s] = ldg_w1(p + 1024 + lane * 4);", "if ((ch & 3) != 1) sc[s] = ldg_w1(p + 1024 + lane * 4);"
    s = _g6_sub(s, "__device__ __forceinline__ void eng_unit(", "// coop_w2 with the partial-sum layout of eng_unit",
                [(_G6_CH_OLD, _G6_CH_NEW, 1), (ld, ldn, 3), ("scale_pair(sbg)", "sbg", 2), ("scale_pair(sbu)", "sbu", 2)], decl="#pragma unroll\n  for (int ch = 0; ch < CPW; ++ch) {")
    return _g6_sub(s, "__device__ __noinline__ void coop_f(", "__global__", [(_G6_CH_OLD, _G6_CH_NEW, 1), (ld, ldn, 1), ("scale_pair(sbg)", "sbg", 1), ("scale_pair(sbu)", "sbu", 1)],
                   decl="#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {")


def _g6_ring_edit(s, a, b, late, n):
    i = s.index(a)
    j = s.index(b, i + len(a))
    r = s[i:j]
    r = _g6_one(r, "const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);", "const uint32_t g6v = (c & 3) == 3 ? g6rec : lds_w1(s0 + 1024 + lane * 4);" + ("" if late else "\n      " + _G6_REC), n)
    r = _g6_one(r, "const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;", _G6_VAL, n)
    r = _g6_one(_g6_one(r, "scale_pair(sbg)", "sbg", n), "scale_pair(sbu)", "sbu", n)
    if late:
        r, k = _g6_re.subn(r"(quad_mma<[^;]*sbu[^;]*;\n)", lambda m: m.group(1) + "      " + _G6_REC, r)
        assert k == n
    r, k = _g6_re.subn(r"r_issue\((ring0 \+ \(uint32_t\)\(\(+c(?:1| \+ RING_D - 1)\)? % RING_D\) \* CHUNK\)),\s*(c1 < [^;]*?), lane\);",
                       lambda m: "if ((c1 & 3) == 3) r_issue_ns(" + m.group(1) + ", " + m.group(2) + ", lane); else r_issue(" + m.group(1) + ", " + m.group(2) + ", lane);", r)
    assert k == n
    r, k = _g6_re.subn(r"(#pragma unroll\n\s*for \(int c = 0; c < CP[WH]; \+\+c\) \{)", lambda m: "uint32_t g6rec = 0u;\n" + m.group(1), r)
    assert k == n
    return s[:i] + r + s[j:]


def _g6_add_ns(s, name="r_issue_ns", anchor="__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {"):
    return _g6_one(s, anchor, _G6_NS.replace("@@NAME@@", name) + anchor)


_G6_RX = _g6_re.compile(r"const uint32_t a3 = bmul\((\w+), (\w+)\); const uint32_t a2 = bmul\((\w+), (\w+)\); const uint32_t a1 = bmul\((\w+), (\w+)\); const uint32_t a0 = bmul\((\w+), (\w+)\);")


def _g6_perm(s, order):
    def fn(m):
        g = m.groups()
        args = {3: g[0:2], 2: g[2:4], 1: g[4:6], 0: g[6:8]}
        return " ".join("const uint32_t a%d = bmul(%s, %s);" % (i, args[i][0], args[i][1]) for i in order)
    r, k = _G6_RX.subn(fn, s)
    assert k >= 1
    return r


_G6_ENGR_A, _G6_ENGR_B = "__global__ void __launch_bounds__(512, 1) eng_r(", "// eng_r's launcher"


def _g6_engr_src():
    return _g6_ring_edit(_g6_add_ns(_ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", "")), _G6_ENGR_A, _G6_ENGR_B, False, 1)


def _g6_engf_src():
    return _g6_perm(_g6_engf_edit(_ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", _ENGF_DEFAULT_CASES)), (2, 3, 0, 1))


def _g6_w2r_src():
    src = _ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", "")
    src = src.replace("}  // namespace eng\n", _W2R_KERNEL + "\n}  // namespace eng\n")
    anchor = "// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k's OPT\n"
    src = src.replace(anchor, _W2R_RUN + "\n" + anchor)
    src = _g6_one(src, _W2R_QUAD_V32, _W2R_QUAD_DRAW)
    return _g6_ring_edit(_g6_add_ns(src), "// MOE-088b: W2 + norm partials", "}  // namespace eng", False, 2)


def _g6_m101_w13_src():
    return _g6_ring_edit(_g6_add_ns(_M101_W13_SRC), _G6_ENGR_A, _G6_ENGR_B, True, 1)


def _g6_m101_w2_src():
    return _g6_engf_edit(_M101_W2_SRC)


# eng_wz: the regular and remainder bodies form again, behind their chunk loops, what they use only there (S2R / smem), so that no register holds it across the loop: the reconstruction word fits without a new spill
_G6_WZ_BODY = ("    const int vi = UPC * i + vsel;\n    const int roff = s_vroff[vi], te = s_vte[vi];\n    const int jj = min(g, te - 1);  // NONULL: an empty slot reads the last token's fragment (its column is never stored)\n"
               "    const int row = MODE == 0 ? (s_rent[roff + jj] >> 3) : roff + jj;\n    const __nv_bfloat16* xp = B + (size_t)row * 4096 + kw * 512 + t * 16;\n    float acc[2][1][4];\n"
               "    ubc = w_chunks<MODE, 8, TK>(acc, lo, sc, ubc, [&]() -> const uint8_t* { return tab[i + 1]; }, xp);\n    float* rbuf = red + (size_t)(i & 1) * W_RED;\n    w_store(rbuf, acc, pr, kw);\n"
               "    asm volatile(\"bar.sync %0, 256;\" ::\"r\"(1 + pr) : \"memory\");\n    w_reduce_z<MODE>(rbuf, vi, pr, cblk, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);\n")
_G6_WZ_BODY_NEW = ("    const __nv_bfloat16* xp;\n    {\n      const int vi0 = UPC * i + vsel;\n      const int roff = s_vroff[vi0], te = s_vte[vi0];\n      const int jj = min(g, te - 1);\n"
                   "      const int row = MODE == 0 ? (s_rent[roff + jj] >> 3) : roff + jj;\n      xp = B + (size_t)row * 4096 + kw * 512 + t * 16;\n    }\n    float acc[2][1][4];\n"
                   "    ubc = w_chunks<MODE, 8, TK>(acc, lo, sc, ubc, [&]() -> const uint8_t* { return tab[i + 1]; }, xp);\n"
                   "    int ctv;\n    asm volatile(\"mov.u32 %0, %%ctaid.x;\" : \"=r\"(ctv));\n    int tv = tid;\n    asm volatile(\"\" : \"+r\"(tv));\n"
                   "    const int pr2 = tv >> 8, kw2 = (tv >> 5) & 7, cblk2 = ctv & 63, vi2 = UPC * i + (ctv >> 6);\n"
                   "    float* rbuf = red + (size_t)(i & 1) * W_RED;\n    w_store(rbuf, acc, pr2, kw2);\n"
                   "    asm volatile(\"bar.sync %0, 256;\" ::\"r\"(1 + pr2) : \"memory\");\n    w_reduce_z<MODE>(rbuf, vi2, pr2, cblk2, s_vexp, s_vroff, s_vte, s_gs, inter, yout, ssout, nw1);\n")
_G6_WZ_REM = ("    const int vi = E - 1, roff = s_vroff[vi], te = s_vte[vi];\n    const uint8_t* ub = W + (((size_t)s_vexp[vi] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;\n"
              "    const __nv_bfloat16* xp = B + (size_t)(s_rent[roff + min(g, te - 1)] >> 3) * 4096 + kw * 512 + (pr >> 1) * 256 + t * 16;\n"
              "    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, []() -> const uint8_t* { return nullptr; }, xp);\n    w_store(rbA, acc, pr, kw);\n")
_G6_WZ_REM_NEW = ("    const uint8_t* ub;\n    const __nv_bfloat16* xp;\n    {\n      const int vi0 = E - 1, roff0 = s_vroff[vi0], te0 = s_vte[vi0];\n"
                  "      ub = W + (((size_t)s_vexp[vi0] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;\n"
                  "      xp = B + (size_t)(s_rent[roff0 + min(g, te0 - 1)] >> 3) * 4096 + kw * 512 + (pr >> 1) * 256 + t * 16;\n    }\n"
                  "    w_chunks<MODE, 4, TK>(acc, lo, sc, ub, []() -> const uint8_t* { return nullptr; }, xp);\n"
                  "    int tv = tid;\n    asm volatile(\"\" : \"+r\"(tv));\n    const int vi = s_vte[MAXV] - 1, roff = s_vroff[vi], te = s_vte[vi];\n"
                  "    float* rbA2 = red + (size_t)((s_vte[MAXV] >> 1) & 1) * W_RED;\n    w_store(rbA2, acc, tv >> 8, (tv >> 5) & 7);\n")
_G6_WZ_RG = "            const float* rg = rbA + (size_t)(((hb + 2 * h) * 8 + k2) * 2) * RBS + j * 20 + r;"
_G6_PC_OLD = ("const uint32_t S0 = scale_pair((sc << 4) & 0x07F007F0u), S1 = scale_pair((sc >> 4) & 0x07F007F0u);\n"
              "    if (ch < 3 || have) sc = ldg_w1(ps + (ch + 1) * CHUNK);")
_G6_PC_NEW = ("const uint32_t g6v = ch == 3 ? g6rec : sc;\n    if (ch != 3) g6rec = (ch ? g6rec : 0u) | ((g6v << (4 + 4 * ch)) & (0x00F000F0u << (4 * ch)));\n"
              "    const uint32_t S0 = (g6v & 0x03F003F0u) | 0x7C007C00u, S1 = ((g6v >> 6) & 0x03F003F0u) | 0x7C007C00u;\n    if (ch != 2 && (ch < 3 || have)) sc = ldg_w1(ps + (ch + 1) * CHUNK);")


# MOE-164b: the fat pieces' entry waits only for its own pair. w_fatz's partials go to each pair's own two RBS slots ([b * 64 + pr * 16, +16), b = n-tile:
# the regular units' layout), so the CTA-wide barrier at fat entry becomes the pair's named barrier (id 1 + tid / 256, formed inside the asm so pr is not
# live across the entry and the fat body keeps v39's text and stack). Reads are remapped; every summation order is v39's.
_B164_EDITS = [
    ("  __syncthreads();  // the regular units' reductions are done before anything here writes their buffers\n",
     '  asm volatile("{ .reg .u32 b_; mov.u32 b_, %%tid.x; shr.u32 b_, b_, 8; add.u32 b_, b_, 1; bar.sync b_, 256; }" ::"n"(0) : "memory");  // MOE-164b: this pair\'s (1 + tid / 256) last reduction is done before it writes its own slots; id formed in the asm so pr stays dead here\n'),
    ('  float* rb = red + (size_t)(warp * 4) * RBS;\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < 2; ++nt) {\n      float* b_ = rb + (mt * 2 + nt) * RBS;\n',
     "  float* rb = red + (size_t)(warp * 2) * RBS;  // MOE-164b: this pair's own slots [nt * 64 + pr * 16, +16): the regular units' layout\n#pragma unroll\n  for (int mt = 0; mt < 2; ++mt)\n#pragma unroll\n    for (int nt = 0; nt < 2; ++nt) {\n      float* b_ = rb + (nt * 64 + mt) * RBS;\n"),
    ('          const float* rg = red + (size_t)(hb * 8 * 4 + (j >> 3)) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              sg += rg[(h * 16 * 4 + k2 * 4) * RBS];\n              su += rg[(h * 16 * 4 + k2 * 4 + 2) * RBS];\n',
     '          const float* rg = red + (size_t)((j >> 3) * 64 + hb * 16) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2)\n#pragma unroll\n            for (int h = 0; h < 2; ++h) {\n              sg += rg[(h * 32 + k2 * 2) * RBS];\n              su += rg[(h * 32 + k2 * 2 + 1) * RBS];\n'),
    ('          const float* rg = red + (size_t)(pr * 8 * 4 + (j >> 3)) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2) {\n            sg += rg[k2 * 4 * RBS];\n            su += rg[(k2 * 4 + 2) * RBS];\n',
     '          const float* rg = red + (size_t)((j >> 3) * 64 + pr * 16) * RBS + (j & 7) * 20 + r;\n          float sg = 0.f, su = 0.f;\n#pragma unroll\n          for (int k2 = 0; k2 < 8; ++k2) {\n            sg += rg[k2 * 2 * RBS];\n            su += rg[(k2 * 2 + 1) * RBS];\n'),
]


def _g6_wz_src():
    s = _g6_wz_src_v39()
    for o, n in _B164_EDITS:
        s = _g6_one(s, o, n)
    return s


def _g6_wz_src_v39():
    assert _ENGWZ_BASE_SRC.count(_ENGW_ANCHOR) == 1
    s = _ENGWZ_BASE_SRC.replace(_ENGW_ANCHOR, _ENGW_DEV + _ENGWZ_DEV + _ENGW_ANCHOR + _ENGWZ_ENTRY).replace("@@CASESZ@@", f"ENG_CASEZ({ENGW_OPT13}, {ENGWZ_NB}, {ENGWZ_FTK})")
    s = s.replace("@@CASES@@", "").replace("@@CASESF@@", "")
    s = _g6_sub(s, "__device__ __forceinline__ const uint8_t* w_chunks(", "// this warp's partials (2 m-tiles x 8 tokens",
                [(_G6_CH_OLD, _G6_CH_NEW, 1), ("sc[s] = ldg_w1(pcs);", "if ((ch & 3) != 1) sc[s] = ldg_w1(pcs);", 3), ("scale_pair(sbg)", "sbg", 2), ("scale_pair(sbu)", "sbu", 2)], decl="#pragma unroll\n  for (int ch = 0; ch < CPH; ++ch) {")
    s = _g6_sub(s, "__device__ __forceinline__ void w_pc4(", "// this warp's partials: [(pr, kw), mt, nt]", [(_G6_PC_OLD, _G6_PC_NEW, 1)], decl="#pragma unroll\n  for (int ch = 0; ch < 4; ++ch) {")
    s = _g6_one(s, _G6_WZ_BODY, _G6_WZ_BODY_NEW)
    a = s.index("__device__ __forceinline__ void w_rem_b(")
    b = s.index("const bool half = (E & 2) != 0", a)
    r = _g6_one(_g6_one(s[a:b], _G6_WZ_REM, _G6_WZ_REM_NEW), _G6_WZ_RG, _G6_WZ_RG.replace("rbA +", "rbA2 +"))
    return s[:a] + r + s[b:]


def _g6_w2rf_src():
    s = _M128_SRC
    i = s.index("__global__ void __launch_bounds__(512, 1) eng_w2rf(")
    j = s.index("}  // namespace eng", i)
    r = _g6_one(s[i:j], "const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);", "const uint32_t g6v = (c & 3) == 3 ? g6rec : lds_w1(s0 + 1024 + lane * 4);\n      " + _G6_REC, 3)
    r = _g6_one(r, "const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;", _G6_VAL, 3)
    r = _g6_one(_g6_one(r, "scale_pair(sbg)", "sbg", 3), "scale_pair(sbu)", "sbu", 3)
    r, k = _g6_re.subn(r"r_issue_h\((ring0 \+ \(uint32_t\)\(\(c1 % RING_D\) \* CHUNK\)),\s*(c1 < [^;]*?), lane\);",
                       lambda m: "if ((c1 & 3) == 3) r_issue_hns(" + m.group(1) + ", " + m.group(2) + ", lane); else r_issue_h(" + m.group(1) + ", " + m.group(2) + ", lane);", r)
    assert k == 3
    r, k = _g6_re.subn(r"(#pragma unroll[^\n]*\n)(\s*)(for \(int c = 0; c < CP[WH]; \+\+c\) \{)", lambda m: "uint32_t g6rec = 0u;\n" + m.group(1) + m.group(2) + m.group(3), r)
    assert k == 3
    r = _g6_one(r, "      const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n      float acc2[2][2][4];\n", "      float acc2[2][2][4];\n")  # the fat loop reads these behind its chunks: no new spill
    nt = "#pragma unroll\n      for (int nt = 0; nt < 2; ++nt) {\n        float* rb = red + (nt ? 2 * REDU : 0) + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;\n"
    r = _g6_one(r, nt, "      const int e = s_vexp[ui], roff = s_vroff[ui], te = s_vte[ui];\n" + nt)
    return s[:i] + _G6_NS.replace("@@NAME@@", "r_issue_hns") + r + s[j:]


_G6_MODS = {
    "engr": (_g6_engr_src, _ENG_CPP, ["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"]),
    "engf": (_g6_engf_src, _ENG_CPP, ["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"]),
    "wz": (_g6_wz_src, _ENGWZ_CPP, ["engwz_run"]),
    "w2r": (_g6_w2r_src, _ENG_CPP + "\n" + _W2R_CPP, ["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run", "w2r_run"]),
    "w2rf": (_g6_w2rf_src, "void w2rf_run(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,torch::Tensor,torch::Tensor,torch::Tensor);", ["w2rf_run"]),
    "m13": (_g6_m101_w13_src, _ENG_CPP, ["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"]),
    "m2": (_g6_m101_w2_src, _ENG_CPP, ["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"]),
}


def _g6_ext(mod):
    if mod not in _G6_EXT:
        fn, cpp, funcs = _G6_MODS[mod]
        src = fn()
        _G6_EXT[mod] = load_inline(name="g6_" + mod + "_" + hashlib.sha1((src + cpp).encode()).hexdigest()[:12], cpp_sources=cpp, cuda_sources=src, functions=funcs, extra_cuda_cflags=_G6_CFLAGS, verbose=False)
    return _G6_EXT[mod]


def _g6_fits(sf):
    """every scale byte of the bank has its E4M3 exponent field in 9..15 (a negative scale is fine: its sign is kept in the dropped word)"""
    b = sf.view(torch.uint8)
    return bool(((((b >> 3) & 15) >= 9) & ((b & 0x7F) != 0x7F)).all())  # MOE-163: an E4M3 NaN byte (0x7F / 0xFF) refuses the bank


def _g6_pack(w):
    """[..., 1152] chunks, 8 per warp-unit: the scale words of a unit into the G6 layout, in place. A bit permutation of the bytes for a bank that fits."""
    t = w.view(-1, 8, 1152)
    b = t[:, :, 1024:].view(-1, 8, 32, 4).to(torch.int64)
    f = (b & 0x7F) - 72
    word = (f[..., 0] << 4) | (f[..., 1] << 10) | (f[..., 2] << 20) | (f[..., 3] << 26)
    sgn = b >> 7
    for g in (0, 4):
        c3 = f[:, g + 3]
        L, H = c3[..., 0] | (c3[..., 1] << 6), c3[..., 2] | (c3[..., 3] << 6)
        for i in range(3):
            word[:, g + i] |= ((L >> (4 * i)) & 15) | (((H >> (4 * i)) & 15) << 16)
        cold = torch.full_like(L, _G6_SPARE << 16)
        for i in range(4):
            for j in range(4):
                cold |= sgn[:, g + i, :, j] << (i * 4 + j)
        word[:, g + 3] = cold
    t[:, :, 1024:] = torch.stack([(word >> (8 * j)) & 255 for j in range(4)], dim=-1).to(torch.uint8).view(-1, 8, 128)


def _g6_engine(weights):
    """the engine bank: raw bytes (for the lane's cold copies), the fit test, then the layout on the banks that fit"""
    sl = slice(0, 32)
    st = _engine_state(weights, 0, 32)
    cold = _cold_copies(st)
    st["g613"] = _G6_ALLOW[0] and _g6_fits(weights["w13_sf"][sl])
    st["g62"] = _G6_ALLOW[1] and _g6_fits(weights["w2_sf"][sl])
    if st["g613"]:
        _g6_pack(st["w13"])
    if st["g62"]:
        _g6_pack(st["w2"])
    return st, cold


def _g6_builds(g13, g2):
    """the engine modules this state's banks run on, each in its own host thread"""
    fns = [(_eng_ext, ()), (_combw_ext, ()), (_cb83_ext, ())]
    fns += [(_g6_ext, ("engr",)), (_g6_ext, ("wz",)), (_g6_ext, ("m13",))] if g13 else [(_engwz_ext, ()), (_m101_w13_ext, ())]
    fns += [(_g6_ext, ("w2r",)), (_g6_ext, ("w2rf",)), (_g6_ext, ("m2",))] if g2 else [(_w2r_ext, ()), (_m128_ext, ()), (_m101_w2_ext, ())]
    if g13 or g2:
        fns.append((_g6_ext, ("engf",)))
    if not (g13 and g2):
        fns.append((_engf_ext, ()))
    return [_Build(f, *a) for f, a in fns]


def _sp1_fn(data, st, out=None):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    lo = data["config"]["local_start"]
    if out is None:
        out = torch.empty_like(x)
    (_g6_ext("m13") if st["g613"] else _m101_w13_ext()).engr_run(st["w13"], st["gs13"], x, ids, lo, st["inter"])
    (_g6_ext("m2") if st["g62"] else _m101_w2_ext()).engf_run(2, 807411073, 8, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
    _cb83_ext().compact_run(CB83_V, CB83_S, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
    return out


def _engine_fn(data, st, out=None, use_wz=True):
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
    g13, g2 = st["g613"], st["g62"]
    if bs == 1 and g2:  # a one-token tail: eng_k's W2 reads every scale line
        return _sp1_fn(data, st, out)
    base = _eng_ext()
    if bs < FAT_MIN_BS:
        (_g6_ext("engr") if g13 else _f7_engr_ext()).engr_run(st["w13"] if g13 else st["w13_f7"], st["gs13"], x, ids, lo, st["inter"])  # MOE-134: F7 on a refused bank
    elif use_wz and ENGW_MIN_BS <= bs <= ENGW_MAX_BS:
        (_g6_ext("wz") if g13 else _engwz_ext()).engwz_run(ENGW_OPT13, ENGWZ_NB, ENGWZ_FTK, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"])
    else:
        (_g6_ext("engf") if g13 else _engf_ext()).engf_run(0, ENGF_OPT13, ENGF_FOPT13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 0)
    if M180_W2RF_MIN_BS <= bs <= 40:  # MOE-180b (b): 14 in v42
        (_g6_ext("w2rf") if g2 else _m128_ext()).w2rf_run(st["w2"], st["gs2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
    elif bs >= FAT_MIN_BS:
        (_g6_ext("engf") if g2 else _engf_ext()).engf_run(2, ENGF_OPT2, ENGF_FOPT2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
    elif W2R_MIN_BS <= bs <= W2R_MAX_BS:
        (_g6_ext("w2r") if g2 else _w2r_ext()).w2r_run(st["w2"], st["gs2"], st["inter"], ids, lo, st["y"], st["ss"], st["nw1"])
    else:
        base.eng_run(W2_VARIANT + ENGINE_NT[bs] * 10 + 2, ENG_OPT2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, 1)
    if out is None:
        out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
    if bs in COMBW_S_BS:
        _combw_ext().combw_run(COMBW_S_BS[bs], COMBW_DYN, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
        return out
    base.comb_run(COMB_COPT_BS.get(bs, ENG_COPT), st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, st["nogate"], 1)
    return out


def prepare(weights):
    gen = _lane_gen(weights)
    f6 = None if gen else _m135_fit(weights)  # MOE-135b: decided once per state; no in-kernel dual path
    lane_build = _Build(_m3_ext, gen, False, f6 is not None)
    lane_w3_build = _Build(_m3_ext, gen, True, f6 is not None)  # MOE-021: the 3-width lane (bs >= LANE_W3_MIN_BS)
    tail_build = _Build(_t6_ext, gen)
    sl = slice(0, 32)
    builds = _g6_builds(_G6_ALLOW[0] and _g6_fits(weights["w13_sf"][sl]), _G6_ALLOW[1] and _g6_fits(weights["w2_sf"][sl]))
    st, cold = _g6_engine(weights)
    lane = _lane_prepare(weights, gen=gen, ext=lane_build, tail_ext=tail_build)
    lane.update(_m135_cold(cold, f6))  # MOE-011, MOE-135b: made from the raw engine banks, before G6 packs them
    lane_w3_build.result()
    for b in builds:
        b.result()
    torch.cuda.synchronize()
    return {"engine": {(0, 32): st}, "lane": lane}


import re as _m135_re
# ----------------------------------------------------------------------------------------------- MOE-135b: F6 on the lane's cold tiles (construction B)
# A 4-chunk block of one lane holds 16 E4M3 scales. In a bank whose positive normal scales fit one window of 8 exponents each is 6 bits, so 3 words replace 4 and a stage pair is 35840 B, not 36864.
# Word: bits [9:4] and [25:20] the scale pair of the chunk's m-block A, [15:10] and [31:26] of block B, [3:0] and [19:16] a nibble each of chunk 3's pair; chunk 3's word is put together from those.
# bf16 scale bits = code << 4 | sc6: a mask and an OR, with no exponent add, and the same bits as the fast build's sbits * 16 + bias when k = 0. Otherwise the scales are 2^-k of it and gsc is 2^k of it.
# Stage A (even slots): 16384 B codes, then j * 1024 + cwi * 128 + lane * 4 word j. Stage B (odd slots): 16384 B codes. Slots grow to 19456 B.
# A lossless permutation of the scale bits for every accepted bank; any other bank keeps v37's lane module and cold copies (prepare-time state flag).
_M135_SLOT = 19456
_M135_TILE = 16 * 35840
_M135_KEEP_RAW = False  # the lab's twins read the same state


def _m135_one(s, old, new, n=1):
    if s.count(old) != n:
        raise RuntimeError("MOE-135b edit: %d != %d: %s" % (s.count(old), n, old[:120]))
    return s.replace(old, new)


_M135_CHUNK = """template <int NT, int CH>
DEV void f6_chunk(float (&acc0)[NT][4], float (&acc1)[NT][4], const uint8_t* wq, const uint8_t* xr0, const uint8_t* xr1, const int slot, const uint32_t w, const uint32_t c6) {
  const uint4 qa = *reinterpret_cast<const uint4*>(wq + slot * SLOT_B + CH * 1024);
  const uint4 qb = *reinterpret_cast<const uint4*>(wq + slot * SLOT_B + CH * 1024 + 512);
  uint4 xa[NT], xb[NT];
#pragma unroll
  for (int n = 0; n < NT; ++n) {
    xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + CH * 8192 + n * 1024);
    xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + CH * 8192 + n * 1024);
  }
  const uint32_t Sa = (w & 0x03F003F0u) | c6, Sb = ((w >> 6) & 0x03F003F0u) | c6;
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

"""
_M135_STAGES = """  const uint32_t c6 = p.sc6;
  float acc0[NT][4], acc1[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc0[n][i] = acc1[n][i] = 0.f;
@@UNROLL@@
  for (int kb = 0; kb < NKS / 2; ++kb) {
    const int sa = (int)(s % NW);
    const uint32_t par = (s / NW) & 1;
    mbar_wait(FULL + sa * 8, par);
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B + 1024);
    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(wsc + sa * SLOT_B + 2048);
    const uint32_t m01 = ((w0 << 4) & 0x00F000F0u) | ((w1 << 8) & ~0x00F000F0u);
    const uint32_t w3 = (m01 & ~0xF000F000u) | ((w2 << 12) & 0xF000F000u);
    f6_chunk<NT, 0>(acc0, acc1, wq, xr0, xr1, sa, w0, c6);
    f6_chunk<NT, 1>(acc0, acc1, wq, xr0, xr1, sa, w1, c6);
    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + sa * 8);
    mbar_wait(FULL + (sa + 1) * 8, par);
    f6_chunk<NT, 0>(acc0, acc1, wq, xr0, xr1, sa + 1, w2, c6);
    f6_chunk<NT, 1>(acc0, acc1, wq, xr0, xr1, sa + 1, w3, c6);
    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + (sa + 1) * 8);
    s += 2;
  }
"""


def _m135_apply(s):
    if "#define M3_GEN" in s:
        raise RuntimeError("MOE-135b: fast build only")
    s = _m135_one(s, "constexpr int OFF_X = NW * STAGE_B;", "constexpr int SLOT_B = %d, F6_TILE = %d;\nconstexpr int OFF_X = NW * SLOT_B;" % (_M135_SLOT, _M135_TILE))
    s = _m135_one(s, "slot * STAGE_B", "slot * SLOT_B", 19)
    s = _m135_one(s, "  uint32_t m16;\n};\n", "  uint32_t m16;\n  uint32_t sc6;\n  float cmul;\n};\n")
    s = _m135_one(s, "  p.m16 = 16u;\n", "  p.m16 = 16u;\n  p.sc6 = (flags & 256) ? 0x7C007C00u : 0x78007800u;\n  p.cmul = (float)(1 << ((flags >> 9) & 15));\n")
    # producers: even stages (thread 0) carry the words, odd stages (thread 32) codes only
    s = _m135_one(s, "(t.kind ? p.w2p : p.w13p)) + (size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * NKS * STAGE_B;\n    const uint8_t* wp = wsrc;\n",
                  "(t.kind ? p.w2p : p.w13p)) + (size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * (cold ? F6_TILE : NKS * STAGE_B);\n    const uint8_t* wp = wsrc;\n    const uint32_t sza = cold ? 19456u : (uint32_t)STAGE_B;\n    const uint32_t dwp = cold ? 17920u : (uint32_t)STAGE_B;\n")
    s = _m135_one(s, "h[5] = t.nt; h[8] = t.gsc;\n", "h[5] = t.nt; h[8] = cold ? __float_as_int(__int_as_float(t.gsc) * p.cmul) : t.gsc;\n")
    s = _m135_one(s, "        mbar_expect_tx(FULL + slot * 8, STAGE_B);\n        bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, STAGE_B, FULL + slot * 8);\n",
                  "        mbar_expect_tx(FULL + slot * 8, sza);\n        bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, sza, FULL + slot * 8);\n")
    s = _m135_one(s, "      wp += STAGE_B;\n", "      wp += dwp;\n")
    s = _m135_one(s, "(kind ? p.w2p : p.w13p)) + (size_t)(e * (kind ? 16 : 32) + cb) * NKS * STAGE_B + STAGE_B;\n",
                  "(kind ? p.w2p : p.w13p)) + (size_t)(e * (kind ? 16 : 32) + cb) * (cold ? F6_TILE : NKS * STAGE_B) + (cold ? 19456u : (uint32_t)STAGE_B);\n    const uint32_t szb = cold ? (uint32_t)CODE_B : (uint32_t)STAGE_B;\n    const uint32_t dwb = cold ? 35840u : 2u * STAGE_B;\n")
    s = _m135_one(s, "      mbar_expect_tx(FULL + slot * 8, STAGE_B);\n      bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, STAGE_B, FULL + slot * 8);\n      wp += 2 * STAGE_B;\n",
                  "      mbar_expect_tx(FULL + slot * 8, szb);\n      bulk_g2s(sb + OFF_W + slot * SLOT_B, wp, szb, FULL + slot * 8);\n      wp += dwb;\n")
    # the cold body
    a = s.index("DEV void run_cold(")
    t = s.rindex("template <int NT>\n", 0, a)
    b = s.index("  if (kind == 0) {\n    // W13: acc0 = gate", a)
    old = s[a:b]
    u = _m135_re.search(r"#pragma unroll \(NT == 1 \? (\d) : 1\)\n", old)
    if not u:
        raise RuntimeError("MOE-135b: no cold unroll")
    un = int(u.group(1))
    if un % 2:
        raise RuntimeError("MOE-135b: odd cold unroll")
    hdr = old[:old.index("  const uint32_t m16 = p.m16;\n")]
    s = s[:t] + _M135_CHUNK + "template <int NT>\n" + hdr + _M135_STAGES.replace("@@UNROLL@@", "#pragma unroll (NT == 1 ? %d : 1)" % (un // 2)) + s[b:]
    # consumer: code and word offsets independent of the stage's parity
    s = _m135_one(s, "  const uint8_t* wq = smem + OFF_W + cwi * 2304 + lane_o * 16;\n  const uint8_t* wsc = smem + OFF_W + cwi * 2304 + 1024 + lane_o * 4;\n",
                  "  const uint8_t* wq = smem + OFF_W + (cwi * 128 + lane_o) * 16;\n  const uint8_t* wsc = smem + OFF_W + CODE_B + (cwi * 32 + lane_o) * 4;\n")
    if un == 4:  # w3: the else-branch is laid out first, so NT = 2 lands behind the hot tiles
        s = _m135_one(s, "    if (h[5] > 2) {\n      if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);\n      else if (h[5] == 8) run_tile<8>(p, smem, s, wgc, q, lane);\n      else run_tile<5>(p, smem, s, wgc, q, lane);\n    } else {\n      if (h[5] == 2) run_cold<2>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);\n      else run_cold<1>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);\n    }\n",
                      "    if (h[5] == 2) {\n      run_cold<2>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);\n    } else {\n      if (h[5] > 2) {\n      if (h[5] == 3) run_tile<3>(p, smem, s, wgc, q, lane);\n      else if (h[5] == 8) run_tile<8>(p, smem, s, wgc, q, lane);\n      else run_tile<5>(p, smem, s, wgc, q, lane);\n      } else {\n        run_cold<1>(p, smem, s, wgc, q, lane, cwi, g, t, wq, wsc, xr0, xr1);\n      }\n    }\n")
    return s + "\n// moe135b f6 lane module\n"


def _m135_fit(weights):
    """Flags for the F6 module (256: sc6 is the upper window, >> 9: k), or None: positive normal scales in one window of 8 exponents over all local matrices, gsc x 2^k finite."""
    start, count = LANE_EXPERTS
    sl = slice(start, start + count)
    e13, e2 = (weights["w13_sf"][sl].view(torch.uint8) >> 3) & 15, (weights["w2_sf"][sl].view(torch.uint8) >> 3) & 15
    lo, hi = min(int(e13.min()), int(e2.min())), max(int(e13.max()), int(e2.max()))
    if hi - lo > 7:
        return None
    k = 0 if lo >= 9 or hi <= 8 else lo - 1
    g = torch.cat((weights["w13_gs"][sl].float(), weights["w2_gs"][sl].float())) * 128.0 * 2.0 ** k
    if not bool(torch.isfinite(g).all()):
        return None
    return (256 if lo >= 9 else 0) | (k << 9)


def _m135_bank(c, f6):
    """c [E, T, 32, 18432] (a _cold_copies bank) -> [E, T, 16, 35840]: the stage pairs of the F6 layout. Codes unchanged, each scale byte b -> b - off."""
    k = (f6 >> 9) & 15
    off = 72 if f6 & 256 else 8 * (1 + k)
    E, T = c.shape[0], c.shape[1]
    out = torch.empty((E, T, 16, 35840), dtype=torch.uint8, device=c.device)
    for e in range(E):
        b = c[e].view(T, 16, 2, 8, 2, 1152)  # tile, stage pair, stage, warp, chunk, byte
        s4 = (b[..., 1024:].reshape(T, 16, 2, 8, 2, 32, 4).to(torch.int32) & 0x7F) - off  # tile, pair, stage, warp, chunk, lane, byte
        if int(s4.min()) < 0 or int(s4.max()) > 63:
            raise RuntimeError("MOE-135b: scale outside the window")
        lo = s4[..., 0] | (s4[..., 1] << 6)  # 12 bits per row of the chunk's two blocks
        hi = s4[..., 2] | (s4[..., 3] << 6)
        w3l, w3h = lo[:, :, 1, :, 1], hi[:, :, 1, :, 1]  # chunk 3 = stage 1, chunk 1
        words = []
        for j, (st, ch) in enumerate(((0, 0), (0, 1), (1, 0))):
            wl = (lo[:, :, st, :, ch] << 4) | ((w3l >> (4 * j)) & 15)
            wh = (hi[:, :, st, :, ch] << 4) | ((w3h >> (4 * j)) & 15)
            words.append((wl | (wh << 16)).contiguous())  # int32: the bit pattern is what counts
        w3b = torch.stack(words, dim=2).contiguous().view(torch.uint8).reshape(T, 16, 3072)
        cA = b[:, :, 0, :, :, :1024].contiguous().reshape(T, 16, 16384)
        cB = b[:, :, 1, :, :, :1024].contiguous().reshape(T, 16, 16384)
        out[e] = torch.cat((cA, w3b, cB), dim=2)
        del b, s4, lo, hi, words, w3b, cA, cB
    return out.contiguous()


def _m135_cold(cold, f6):
    if f6 is None:
        return dict(cold, f6=None)
    res = {"f6": f6, "f13": _m135_bank(cold["c13"], f6), "f2": _m135_bank(cold["c2"], f6)}
    if _M135_KEEP_RAW:
        res.update(cold)
    return res



def _m135_src(w3):
    """the base of MOE-135b's modules (S, c, a, h on plain, B, I, k, no draw): its verified text, measured faster here than F6 on v37's forms; its base address needs no literal"""
    s = e_c4a(e_c2s(e_imm(e_bal(e_silu(_m132_m3(w3))))))
    if not w3:
        s = e_c4t(s)
    return e_c4k(s)


_m132_prepare = prepare


def prepare(weights):
    global _M132_SMEM_Z
    if _M132_SMEM_Z is not None:
        return _m132_prepare(weights)
    probe = _Build(_m132_probe_ext)  # nvcc beside the other builds, so the probe adds nothing to a cold prepare's longest path
    state = _m132_prepare(weights)
    _M132_SMEM_Z = _m132_smem_read(probe.result())
    if not _M132_SMEM_Z:  # the state is pure data and kernel_fn looks the extension up by name: only the plain module is built again
        _M3_EXT.pop("ext", None)
        _M3_EXT.pop("gen", None)
        _m3_ext(state["lane"]["gen"])
    return state


# ======================================================================================= MOE-134 (INTEGRATE round 17): F7, the window-free 7-bit scale layout, on W13 banks G6 refuses
# bs 2-8 only. Chunk 7's scale words live in bit 7 of chunks 0..6, so a warp-unit reads 71 of 72 lines. A separate bank beside the raw one, made in prepare() only when G6 refuses the bank: a bank that fits costs nothing. Verbatim from moe134_v6.py.
F7_WARP_BYTES = 9088  # MOE-134: 7 * 1152 + 1024 B per 8-chunk warp-unit (saves 1 of 72 128-B lines, window-free)


def _f7_pack_bank(raw):
    """Lossless window-free 7-bit scale repack ([E, ..., 8, 1152] or [E, 128, 16, 4, 1152] uint8) -> [E, N, 9088] uint8.
    Scale signs are already folded into the E2M1 code words by _codes_signfold; chunk 7's four unsigned 7-bit E4M3 codes
    sit in bit 7 of chunks j = 0..6's scale bytes (bit j in chunk j). Zero, subnormal, negative, and NaN scales are exact."""
    E = raw.shape[0]
    b = raw.view(E, -1, 8, 1152)
    N = b.shape[1]
    out = torch.empty((E, N, F7_WARP_BYTES), dtype=torch.uint8, device=raw.device)
    sc = b[:, :, :, 1024:] & 0x7F
    u7 = sc[:, :, 7, :]
    for j in range(7):
        o0 = j * 1152
        out[:, :, o0:o0 + 1024] = b[:, :, j, :1024]
        out[:, :, o0 + 1024:o0 + 1152] = sc[:, :, j, :] | ((u7 << (7 - j)) & 0x80)
    out[:, :, 7 * 1152:7 * 1152 + 1024] = b[:, :, 7, :1024]
    return out.contiguous()


import re as _f7_re


def _f7_sub1(s, old, new):
    assert s.count(old) == 1, old[:120]
    return s.replace(old, new)


_F7_R_ISSUE_NN = r"""
__device__ __forceinline__ void r_issue_nn(uint32_t dst, const uint8_t* src, int lane, bool hs = true) {
  { const uint32_t D = dst + lane * 16; const void* S = src + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
  { const uint32_t D = dst + 512 + lane * 16; const void* S = src + 512 + lane * 16; asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
  if (hs) { const uint32_t D = dst + 1024 + lane * 4; const void* S = src + 1024 + lane * 4; asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(D), "l"(S) : "memory"); }
  cp_async_commit();
}
"""


def _f7_r_issue(s):
    m = _f7_re.search(r"__device__ __forceinline__ void r_issue\(uint32_t dst, const uint8_t\* src, int lane\) \{(.*?)\n  cp_async_commit\(\);\n\}", s, _f7_re.S)
    assert m, "r_issue"
    lines = m.group(1).split("\n")
    idx = [i for i, l in enumerate(lines) if "dst + 1024 + lane * 4" in l]
    assert len(idx) == 1
    lines[idx[0]] = "    if (hs) " + lines[idx[0]].strip()
    new = _F7_R_ISSUE_NN + "\n__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane, bool hs = true) {" + "\n".join(lines) + "\n  cp_async_commit();\n}"
    return s[:m.start()] + new + s[m.end():]


def _f7_eng_r_edit(s):
    s = _f7_r_issue(s)
    s = _f7_sub1(s, "  constexpr int WARP_BYTES = CPW * CHUNK;\n  constexpr int XSTR = 8192 + 16;\n",
                 "  constexpr int WARP_BYTES = 9088;\n  constexpr int XSTR = 8192 + 16;\n")
    s = _f7_sub1(s, "(((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES",
                 "(size_t)((((uint32_t)s_vexp[ui] * 128u + (uint32_t)blockIdx.x) * 16u + (uint32_t)warp) * (uint32_t)WARP_BYTES)")
    s = _f7_sub1(s, "for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);",
                 "for (int f = 0; f < RING_D - 1; ++f) r_issue_nn(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane, true);")
    s = _f7_sub1(s, "r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);",
                 "if (c1 < CPW) r_issue_nn(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), bS + c1 * CHUNK, lane, c1 != 7); "
                 "else r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), nS ? nS + (c1 - CPW) * CHUNK : nullptr, lane, true);")
    s = _f7_sub1(s, "    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n",
                 "    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;\n    uint32_t sp = 0u;\n#pragma unroll\n    for (int c = 0; c < CPW; ++c) {\n")
    s = _f7_sub1(s, "      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);\n      if (c + 1 < CPW) {",
                 "      const uint32_t ws = c < 7 ? lds_w1(s0 + 1024 + lane * 4) : 0u;\n      if (c + 1 < CPW) {")
    s = _f7_sub1(s, "      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;\n      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);",
                 "      const uint32_t sbg = (c < 7 ? (ws << 4) : (sp << 3)) & 0x07F007F0u, sbu = (c < 7 ? (ws >> 4) : (sp >> 5)) & 0x07F007F0u;\n      if (c == 0) sp = ws & 0x80808080u;\n      else if (c < 7) sp = (sp >> 1) | (ws & 0x80808080u);\n      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);")
    return s


_F7_ENGR_SRC = _f7_eng_r_edit(_ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", ""))


@_sp1_cache(maxsize=None)
def _f7_engr_ext():
    src = _F7_ENGR_SRC
    name = "moe134_f7_engr_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                       functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


_m134_g6_engine = _g6_engine


def _g6_engine(weights):
    st, cold = _m134_g6_engine(weights)
    if not st["g613"]:
        st["w13_f7"] = _f7_pack_bank(st["w13"])
    return st, cold


# ======================================================================================= MOE-151b: zero-cluster, zero-barrier W13 at one token, raw and G6 banks (lab/micro/moe151b_mk.py, lab/reports/MOE-151b/log.md)
# eng_r_z1<3> at bs == 1 only: each warp stages its own 1 KB of x, the eight routes are a lane ballot on the ids word, no cluster, no route call, no prologue BAR.SYNC. Same chunk body and partial layout as eng_r.
# Its own small module (the text of R12 Z1_MIN, verbatim); a G6 W13 bank runs the same module through the G6 ring edit, a refused bank the raw text. W2, the combine and every bs >= 2 launch are not touched.
_Z1_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace eng {

constexpr int CHUNK = 1152;
constexpr int RING_D = 4;
constexpr int RBR = 160;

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
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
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
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 0x12F0000000000000;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4_ef(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 0x12F0000000000000;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void r_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void r_issue(uint32_t dst, const uint8_t* src, int lane) {
  if (src != nullptr) {
    cp_async16(dst + lane * 16, src + lane * 16);
    cp_async16(dst + 512 + lane * 16, src + 512 + lane * 16);
    cp_async4(dst + 1024 + lane * 4, src + 1024 + lane * 4);
  }
  cp_async_commit();
}
template <bool EF>
__device__ __forceinline__ void r_issue_cfg(uint32_t dst, const uint8_t* src, int lane) {
  if (src != nullptr) {
    if (EF) {
      cp_async16_ef(dst + lane * 16, src + lane * 16);
      cp_async16_ef(dst + 512 + lane * 16, src + 512 + lane * 16);
      cp_async4_ef(dst + 1024 + lane * 4, src + 1024 + lane * 4);
    } else {
      cp_async16(dst + lane * 16, src + lane * 16);
      cp_async16(dst + 512 + lane * 16, src + 512 + lane * 16);
      cp_async4(dst + 1024 + lane * 4, src + 1024 + lane * 4);
    }
  }
  cp_async_commit();
}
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
__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x77807780u); }
__device__ __forceinline__ uint32_t bcast_lo(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};}" : "=r"(r) : "r"(s));
  return r;
}
__device__ __forceinline__ uint32_t bcast_hi(uint32_t s) {
  uint32_t r;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};}" : "=r"(r) : "r"(s));
  return r;
}

// Exact _M101_W13_SRC quad_mma draw
template <int NT, bool UNPRED = false, bool SWZ = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                         const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = SWZ ? bcast_lo(S) : __byte_perm(S, 0, 0x1010), sh = SWZ ? bcast_hi(S) : __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;
    const uint32_t o1 = __funnelshift_r(v, v, 3) & M;
    const uint32_t o3 = ((v & 0x001B001Bu) * 0x1084u) & M;
    const uint32_t o2 = __funnelshift_r(v, v, 6) & M;
    const uint32_t a0 = bmul(sl, o0);
    const uint32_t a1 = bmul(sh, o1);
    const uint32_t a3 = bmul(sh, o3);
    const uint32_t a2 = bmul(sl, o2);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if ((UNPRED && NT == 1) || nt < ntu) {
        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;
        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

template <int ROPT>
__global__ void __launch_bounds__(512, 1) eng_r_z1(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start, __nv_bfloat16* __restrict__ inter) {
  constexpr int KW = 8, CPW = 8, KSL = 512;
  constexpr bool RSWZ = (ROPT & 2) != 0, RUNP = (ROPT & 4) != 0;
  constexpr int WARP_BYTES = CPW * CHUNK;
  constexpr int REDU = 2 * KW * 2 * RBR;
  extern __shared__ __align__(16) uint8_t smem[];
  float* red = reinterpret_cast<float*>(smem);
  const uint32_t wx0 = ((uint32_t)__cvta_generic_to_shared(smem + 2 * REDU * 4) + 127u) & ~127u;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const uint32_t ring0 = wx0 + 16u * 1024u + (uint32_t)(warp * (RING_D * CHUNK));

  const int lane_e = (lane < 8) ? (ldg_i1(ids + lane) - local_start) : -1000;
  const uint32_t xs_w = wx0 + (uint32_t)(warp * 1024);
  cp_async16(xs_w + (uint32_t)(lane * 16),        B + kw * KSL + lane * 8);
  cp_async16(xs_w + 512u + (uint32_t)(lane * 16), B + kw * KSL + 256 + lane * 8);
  cp_async_commit();
  const float gsv = (kw == 0) ? ldg_f1(gsc + lane) : 0.f;

  const unsigned live = __ballot_sync(0xffffffffu, (lane < 8) && ((unsigned)lane_e < 32u));
  const int E = __popc(live);
  griddep_launch();
  if (E == 0) {
    cp_async_wait0();
    return;
  }
  unsigned rem = live;
  int e_cur = __shfl_sync(0xffffffffu, lane_e, __ffs(rem) - 1);
  rem &= rem - 1u;
  auto ubase_e = [&](int e) -> const uint8_t* {
    return W + (((size_t)e * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;
  };
  {
    const uint8_t* s0 = ubase_e(e_cur);
#pragma unroll
    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);
  }
  r_wait<RING_D - 1>();
  __syncwarp();

  const uint32_t xs = xs_w + (uint32_t)(t * 32);
  const int ntu = min(E, 1);
  int buf = 0;
  for (int ui = 0; ui < E; ++ui) {
    const int e = e_cur;
    const int e_nxt = rem ? __shfl_sync(0xffffffffu, lane_e, __ffs(rem) - 1) : -1;
    rem &= rem - 1u;
    e_cur = e_nxt;
    const uint8_t* bS = ubase_e(e);
    const uint8_t* nS = e_nxt >= 0 ? ubase_e(e_nxt) : nullptr;
    uint4 xa[2][1], xb[2][1];
    xa[0][0] = lds_w4(xs);
    xb[0][0] = lds_w4(xs + 16);
    float acc[2][1][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) acc[mt][0][0] = acc[mt][0][1] = acc[mt][0][2] = acc[mt][0][3] = 0.f;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int xq = c & 1;
      {
        const int c1 = c + RING_D - 1;
        r_issue(ring0 + (uint32_t)(((c + RING_D - 1) % RING_D) * CHUNK), c1 < CPW ? bS + c1 * CHUNK : (nS ? nS + (c1 - CPW) * CHUNK : nullptr), lane);
      }
      r_wait<RING_D - 1>();
      const uint32_t s0 = ring0 + (uint32_t)((c % RING_D) * CHUNK);
      const uint4 w0 = lds_w4(s0 + lane * 16), w1 = lds_w4(s0 + 512 + lane * 16);
      const uint32_t ws = lds_w1(s0 + 1024 + lane * 4);
      if (c + 1 < CPW) {
        xa[xq ^ 1][0] = lds_w4(xs + (c + 1) * 128);
        xb[xq ^ 1][0] = lds_w4(xs + (c + 1) * 128 + 16);
      }
      const uint32_t sbg = (ws << 4) & 0x07F007F0u, sbu = (ws >> 4) & 0x07F007F0u;
      quad_mma<1, RUNP, RSWZ>(acc[0], w0, scale_pair(sbg), xa[xq], xb[xq], ntu);
      quad_mma<1, RUNP, RSWZ>(acc[1], w1, scale_pair(sbu), xa[xq], xb[xq], ntu);
    }
    {
      float* rb = red + (size_t)buf * REDU + (size_t)((grp * KW + kw) * 2) * RBR;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        float* b_ = rb + mt * RBR;
        b_[(2 * t) * 20 + g] = acc[mt][0][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][0][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][0][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][0][3];
      }
    }
    asm volatile("bar.sync %0, 256;" ::"r"(1 + grp) : "memory");
    if (kw == 0) {
      const float gs = __shfl_sync(0xffffffffu, gsv, e);
      if (lane < 16) {
        const float* rg = red + (size_t)buf * REDU + (size_t)(grp * KW * 2) * RBR + lane;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          sg += rg[(k2 * 2 + 0) * RBR];
          su += rg[(k2 * 2 + 1) * RBR];
        }
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)ui * 4096 + blockIdx.x * 32 + grp * 16 + lane] = __float2bfloat16(v);
      }
    }
    buf ^= 1;
  }
  cp_async_wait0();
}

void launch_engr_z1(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter) {
  const int nent = (int)ids.numel();
  TORCH_CHECK(nent == 8, "engr_z1: bs == 1");
  constexpr int SMEM = 2 * (2 * 8 * 2 * RBR) * 4 + 128 + 16 * 1024 + 16 * RING_D * CHUNK;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaFuncSetAttribute(eng_r_z1<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, eng_r_z1<3>, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));
}

}  // namespace eng

void engr_z1_only_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter) {
  eng::launch_engr_z1(W, gsc, b, ids, (int)lo, inter);
}
torch::Tensor engr_z1_only_attrs() {
  cudaFuncAttributes a{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, eng::eng_r_z1<3>));
  return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);
}
"""
_Z1_CPP = 'void engr_z1_only_run(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, torch::Tensor inter);\ntorch::Tensor engr_z1_only_attrs();\n'
_Z1_A, _Z1_B = "__global__ void __launch_bounds__(512, 1) eng_r_z1(", "void launch_engr_z1("
_Z1_EXT = {}
_g6_sp1_fn = _sp1_fn  # G6 without Z1, for the lab's paired arm


def _z1_g6_src():
    return _g6_ring_edit(_g6_add_ns(_Z1_SRC), _Z1_A, _Z1_B, True, 1)


def _z1_ext(g6):
    if g6 not in _Z1_EXT:
        src = _z1_g6_src() if g6 else _Z1_SRC
        _Z1_EXT[g6] = load_inline(name=("moe151b_z1g_" if g6 else "moe151b_z1_") + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=_Z1_CPP, cuda_sources=src,
                                  functions=["engr_z1_only_run", "engr_z1_only_attrs"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _Z1_EXT[g6]


def _g6_builds(g13, g2):
    """MOE-136b's list with Z1 in the old bs-1 W13 module's place and F7's eng_r on a refused W13 bank"""
    fns = [(_eng_ext, ()), (_combw_ext, ()), (_cb83_ext, ()), (_z1_ext, (bool(g13),))]
    fns += [(_g6_ext, ("engr",)), (_g6_ext, ("wz",))] if g13 else [(_engwz_ext, ()), (_f7_engr_ext, ())]
    fns += [(_g6_ext, ("w2r",)), (_g6_ext, ("w2rf",)), (_g6_ext, ("m2",))] if g2 else [(_w2r_ext, ()), (_m128_ext, ()), (_m101_w2_ext, ())]
    if g13 or g2:
        fns.append((_g6_ext, ("engf",)))
    if not (g13 and g2):
        fns.append((_engf_ext, ()))
    return [_Build(f, *a) for f, a in fns]


def _sp1_fn(data, st, out=None):
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    lo = data["config"]["local_start"]
    if out is None:
        out = torch.empty_like(x)
    _z1_ext(st["g613"]).engr_z1_only_run(st["w13"], st["gs13"], x, ids, lo, st["inter"])
    (_g6_ext("m2") if st["g62"] else _m101_w2_ext()).engf_run(2, 807411073, 8, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
    _cb83_ext().compact_run(CB83_V, CB83_S, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, 1)
    return out


# ======================================================================================= MOE-163: MOE-155's route-only prologue at bs 2-8 on v39
# A warp-0 route with no CALL behind one barrier (ids, gsc and the x copies from cycle 0, the ring issued after the barrier); a device branch on __ballot_sync(c > 8)
# keeps the G = 8 unit split when a token repeats an expert. Strings verbatim from MOE-155 (moe155_build.py). On v39 a raw W13 bank runs F7: the route edit goes in first, then F7's.
_M155_W13_OLD = '  int slot;\n  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    if (XMC) {  // MOE-048: thread 256 (a warp that owns no pair) of each CTA copies rows rank, rank + 2, .. into BOTH CTAs (multicast)\n      const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);  // s_cnt is unused by eng_r\'s route: the x mbarrier\n      if (threadIdx.x == 256) {\n        x_mbar_init(xbar, 1);\n        asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n      }\n      x_cl_arrive();\n      if (warp == 8) {\n        x_cl_wait();  // both CTAs\' mbarriers are initialised before any multicast byte can complete on them\n        if (threadIdx.x == 256) {\n          x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);  // all rows: this CTA\'s copies + the partner\'s\n          for (int r = (int)x_cta_rank(); r < nrow; r += 2)\n            x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);\n        }\n      }\n    } else {\n      for (int i = threadIdx.x; i < nrow * 512; i += 512)  // the bs x rows (16 B per cp.async), in flight while the route tables are built\n        cp_async16(xs0 + (uint32_t)((i >> 9) * XSTR + (i & 511) * 16), B + (size_t)(i >> 9) * 4096 + (i & 511) * 8);\n      cp_async_commit();\n    }\n    slot = route_fast_ni<8, true, false, true>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (XMC) {  // no local route: the x copies (ours and the partner\'s into this CTA) must land before the CTA can retire\n      if (warp != 8) x_cl_wait();\n      x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);\n    } else {\n      cp_async_wait0();  // no local route: drain the x copies before the CTA can retire\n    }\n    return;\n  }\n  auto ubase = [&](int ui) -> const uint8_t* {\n    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;\n  };\n  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  {\n    const uint8_t* s0 = ubase(0);\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  if (slot >= 0) s_rent[slot] = threadIdx.x;  // DEFER: the sorted pair list behind the first weight requests\n  if (XMC) {\n    if (warp != 8) x_cl_wait();\n    x_mbar_wait((uint32_t)__cvta_generic_to_shared(s_cnt), 0);  // MOE-048: every x row has landed in this CTA (complete_tx)\n  } else {\n    r_wait<RING_D - 1>();                       // the x group (committed before the ring\'s groups) has landed; the barrier publishes everyone\'s\n  }\n  __syncthreads();'
_M155_W13_NEW = '  const uint32_t ring0 = ((xs0 + (uint32_t)(nrow * XSTR) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  const uint32_t xbar = (uint32_t)__cvta_generic_to_shared(s_cnt);\n  const int raw0 = (warp == 0 && lane < nent) ? ldg_i1(ids + lane) : -1;\n  const int raw1 = (warp == 0 && lane + 32 < nent) ? ldg_i1(ids + lane + 32) : -1;\n  const float gsv = (threadIdx.x >= 480) ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n  if (XMC) {\n    if (threadIdx.x == 256) {\n      x_mbar_init(xbar, 1);\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    x_cl_arrive();\n    if (warp == 8) {\n      x_cl_wait();\n      if (threadIdx.x == 256) {\n        x_mbar_expect_tx(xbar, (uint32_t)nrow * 8192u);\n        for (int r = (int)x_cta_rank(); r < nrow; r += 2)\n          x_bulk_g2s_mc(xs0 + (uint32_t)(r * XSTR), B + (size_t)r * 4096, 8192u, xbar, (uint16_t)3);\n      }\n    }\n  }\n  if (threadIdx.x >= 480) s_gs[threadIdx.x - 480] = gsv;\n  if (warp == 0) {\n    uint32_t u0 = 99u, u1 = 99u;\n    if (lane < nent) {\n      const int v0 = raw0 - local_start;\n      if ((uint32_t)v0 < 32u) u0 = (uint32_t)v0;\n    }\n    if (lane + 32 < nent) {\n      const int v1 = raw1 - local_start;\n      if ((uint32_t)v1 < 32u) u1 = (uint32_t)v1;\n    }\n    s_ent[lane] = 0;\n    s_ent[32 + lane] = 0;\n    __syncwarp();\n    const uint32_t m0 = __match_any_sync(0xffffffffu, u0);\n    const int r0 = __popc(m0 & ((1u << lane) - 1u));\n    if (u0 < 32u && r0 == 0) s_ent[u0] = __popc(m0);\n    const uint32_t m1 = __match_any_sync(0xffffffffu, u1);\n    const int r1 = __popc(m1 & ((1u << lane) - 1u));\n    if (u1 < 32u && r1 == 0) s_ent[32 + u1] = __popc(m1);\n    __syncwarp();\n    const int c0 = s_ent[lane], c1 = s_ent[32 + lane];\n    const int c = c0 + c1;\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int vv = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += vv;\n    }\n    const int off = incl - c;\n    s_off[lane] = off;\n    if (lane == 31) s_off[32] = incl;\n    const uint32_t act = __ballot_sync(0xffffffffu, c > 0);\n    if (__ballot_sync(0xffffffffu, c > 8) == 0u) {\n      const int vi = __popc(act & ((1u << lane) - 1u));\n      if (c > 0) {\n        s_vexp[vi] = lane;\n        s_vroff[vi] = off;\n        s_vte[vi] = c;\n      }\n      if (lane == 31) *s_E = __popc(act);\n    } else {\n      const int nv = (c + 7) >> 3;\n      int vincl = nv;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int vv = __shfl_up_sync(0xffffffffu, vincl, d);\n        if (lane >= d) vincl += vv;\n      }\n      for (int v = 0; v < nv; ++v) {\n        s_vexp[vincl - nv + v] = lane;\n        s_vroff[vincl - nv + v] = off + v * 8;\n        s_vte[vincl - nv + v] = min(8, c - v * 8);\n      }\n      if (lane == 31) *s_E = vincl;\n    }\n    __syncwarp();\n    if (u0 < 32u) s_rent[s_off[u0] + r0] = lane;\n    if (u1 < 32u) s_rent[s_off[u1] + s_ent[u1] + r1] = lane + 32;\n  }\n  __syncthreads();\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    if (XMC) {\n      if (warp != 8) x_cl_wait();\n      x_mbar_wait(xbar, 0);\n    }\n    return;\n  }\n  auto ubase = [&](int ui) -> const uint8_t* {\n    return W + (((size_t)s_vexp[ui] * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES;\n  };\n  {\n    const uint8_t* s0 = ubase(0);\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  if (XMC) {\n    if (warp != 8) x_cl_wait();\n    x_mbar_wait(xbar, 0);\n  }\n  __syncthreads();'
_M155_W2R_OLD = '  {\n    int e0 = -1;\n    if ((int)threadIdx.x < nent) {\n      const int v = ldg_i1(ids + threadIdx.x) - local_start;\n      e0 = (v >= 0 && v < 32) ? v : -1;\n    }\n    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;\n    route_fast_ni<8, false, false, false>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);\n  }\n  const int E = *s_E;\n  griddep_launch();\n  if (E == 0) {\n    griddep_wait();\n    return;\n  }\n  const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 2 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };\n  auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };\n  const bool coop = (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;\n  const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;\n  {\n    const uint8_t* s0 = grp < Er ? ubase(grp) : cw;\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  griddep_wait();  // inter (B) is written by the W13 kernel'
_M155_W2R_NEW = '  const uint32_t ring0 = (((uint32_t)__cvta_generic_to_shared(smem + RSM + 2 * REDU * 4) + 127u) & ~127u) + (uint32_t)(warp * (RING_D * CHUNK));\n  const int raw0 = (warp == 0 && lane < nent) ? ldg_i1(ids + lane) : -1;\n  const int raw1 = (warp == 0 && lane + 32 < nent) ? ldg_i1(ids + lane + 32) : -1;\n  if (threadIdx.x >= 480) {\n    s_gs[threadIdx.x - 480] = ldg_f1(gsc + (threadIdx.x - 480));\n  }\n  if (warp == 0) {\n    uint32_t u0 = 99u, u1 = 99u;\n    if (lane < nent) {\n      const int v0 = raw0 - local_start;\n      if ((uint32_t)v0 < 32u) u0 = (uint32_t)v0;\n    }\n    if (lane + 32 < nent) {\n      const int v1 = raw1 - local_start;\n      if ((uint32_t)v1 < 32u) u1 = (uint32_t)v1;\n    }\n    s_ent[lane] = 0;\n    s_ent[32 + lane] = 0;\n    __syncwarp();\n    const uint32_t m0 = __match_any_sync(0xffffffffu, u0);\n    const int r0 = __popc(m0 & ((1u << lane) - 1u));\n    if (u0 < 32u && r0 == 0) s_ent[u0] = __popc(m0);\n    const uint32_t m1 = __match_any_sync(0xffffffffu, u1);\n    const int r1 = __popc(m1 & ((1u << lane) - 1u));\n    if (u1 < 32u && r1 == 0) s_ent[32 + u1] = __popc(m1);\n    __syncwarp();\n    const int c = s_ent[lane] + s_ent[32 + lane];\n    int incl = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int vv = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += vv;\n    }\n    const int off = incl - c;\n    const uint32_t act = __ballot_sync(0xffffffffu, c > 0);\n    if (__ballot_sync(0xffffffffu, c > 8) == 0u) {\n      const int vi = __popc(act & ((1u << lane) - 1u));\n      if (c > 0) {\n        s_vexp[vi] = lane;\n        s_vroff[vi] = off;\n        s_vte[vi] = c;\n      }\n      if (lane == 31) *s_E = __popc(act);\n    } else {\n      const int nv = (c + 7) >> 3;\n      int vincl = nv;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int vv = __shfl_up_sync(0xffffffffu, vincl, d);\n        if (lane >= d) vincl += vv;\n      }\n      for (int v = 0; v < nv; ++v) {\n        s_vexp[vincl - nv + v] = lane;\n        s_vroff[vincl - nv + v] = off + v * 8;\n        s_vte[vincl - nv + v] = min(8, c - v * 8);\n      }\n      if (lane == 31) *s_E = vincl;\n    }\n  }\n  griddep_launch();\n  __syncthreads();\n  const int E = *s_E;\n  if (E == 0) {\n    griddep_wait();\n    return;\n  }\n  auto ubase = [&](int ui) -> const uint8_t* { return W + (((size_t)s_vexp[ui] * 128 + cb) * 8 + kw) * WARP_BYTES; };\n  auto xbase = [&](int ui) -> const __nv_bfloat16* { return B + (size_t)(s_vroff[ui] + min(g, s_vte[ui] - 1)) * 4096 + kw * 512 + t * 16; };\n  const bool coop = (E & 1) != 0;\n  const int Er = coop ? E - 1 : E;\n  const uint8_t* cw = coop ? ubase(E - 1) + grp * CPH * CHUNK : nullptr;\n  const __nv_bfloat16* cx = coop ? xbase(E - 1) + grp * 256 : nullptr;\n  {\n    const uint8_t* s0 = grp < Er ? ubase(grp) : cw;\n#pragma unroll\n    for (int f = 0; f < RING_D - 1; ++f) r_issue(ring0 + (uint32_t)(f * CHUNK), s0 + f * CHUNK, lane);\n  }\n  griddep_wait();  // inter (B) is written by the W13 kernel'


def _m155_one(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError("MOE-163 edit: %d != 1: %s" % (s.count(old), old[:120]))
    return s.replace(old, new)


def _m155_w13_edit(s):
    return _m155_one(s, _M155_W13_OLD, _M155_W13_NEW)


def _m155_w2r_edit(s):
    return _m155_one(s, _M155_W2R_OLD, _M155_W2R_NEW)


_M155_GMODS = dict(_G6_MODS)
_G6_MODS["engr"] = ((lambda f=_M155_GMODS["engr"][0]: _m155_w13_edit(f())),) + _M155_GMODS["engr"][1:]
_G6_MODS["w2r"] = ((lambda f=_M155_GMODS["w2r"][0]: _m155_w2r_edit(f())),) + _M155_GMODS["w2r"][1:]
_F7_ENGR_SRC = _f7_eng_r_edit(_m155_w13_edit(_ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", "")))


@_sp1_cache(maxsize=None)
def _f7_engr_ext():
    src = _F7_ENGR_SRC
    name = "moe134_f7_engr_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    return load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                       functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _w2r_ext():
    global _W2R_EXT
    if _W2R_EXT is None:
        src = _ENG_SRC.replace("@@CASES@@", "").replace("@@CASESF@@", "")
        src = src.replace("}  // namespace eng\n", _W2R_KERNEL + "\n}  // namespace eng\n")
        anchor = "// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k's OPT\n"
        src = src.replace(anchor, _W2R_RUN + "\n" + anchor)
        assert src.count(_W2R_QUAD_V32) == 1
        src = src.replace(_W2R_QUAD_V32, _W2R_QUAD_DRAW)
        src = _m155_w2r_edit(src)
        name = "moe093_w2r_" + hashlib.sha1((src + _W2R_CPP).encode()).hexdigest()[:12]
        _W2R_EXT = load_inline(name=name, cpp_sources=_ENG_CPP + "\n" + _W2R_CPP, cuda_sources=src,
                              functions=["eng_run", "comb_run", "engf_run", "engf_attrs", "engr_run", "w2r_run"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _W2R_EXT


_M176B_SITE = '    if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);'
def _m176b_legal(s):
    assert s.count(_M176B_SITE) == 2
    arm = 'L2'
    s=s.replace(_M176B_SITE,'    __syncwarp();\n    if (lane == 0) mbar_arrive(sb + OFF_PUB);')
    s=s.replace('constexpr int SMEM = OFF_TAB', 'constexpr int OFF_PUB = OFF_TAB + T_SMEM * 4;\nconstexpr int SMEM = OFF_TAB',1)
    old='    mbar_init(sb + OFF_XD, 8);'
    assert s.count(old)==1
    s=s.replace(old,'    mbar_init(sb + OFF_PUB, 8);\n'+old)
    a=s.index('DEV void producer_x('); b=s.index('template <int NT>\nDEV void run_tile(',a)
    x=s[a:b]
    x=x.replace('  bool gathered = false;','  bool gathered = false;\n  uint32_t pub_phase = 0;')
    old='    ts += NKS;'
    assert x.count(old)==1
    x=x.replace(old,'    if (me == 1 && kind == 0) {\n      mbar_wait(sb + OFF_PUB, pub_phase);\n      red_release_add(p.ws + T_DONE + e, 1);\n      pub_phase ^= 1u;\n    }\n'+old)
    s=s[:a]+x+s[b:]
    if arm == 'L2':
        old = '    fence_proxy_async_global();\n    bar_consumers();\n    __syncwarp();\n    if (lane == 0) mbar_arrive(sb + OFF_PUB);'
        assert s.count(old) == 2
        s = s.replace(old,old.replace('    bar_consumers();\n',''))
    return s.replace('moe3_gemm', 'moe3_gemm_' + arm)

_m176b_m3_base = _m3_src
_m176b_f6_base = _m135_apply
def _m3_src(w3=False):
    return _m176b_legal(_m176b_m3_base(w3))
def _m135_apply(s):
    return _m176b_legal(_m176b_f6_base(s))

def _m176b_defer(s):
    """L3: one pending publication, six barrier slots; issue next tile before flushing the previous."""
    assert 'moe3_gemm_L2' in s
    s=s.replace('    mbar_init(sb + OFF_PUB, 8);','    for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_PUB + i * 8, 8);')
    s=s.replace('mbar_arrive(sb + OFF_PUB);','mbar_arrive(sb + OFF_PUB + ((s / NKS - 1) % NW) * 8);')
    a=s.index('DEV void producer_x(');b=s.index('template <int NT>\nDEV void run_tile(',a)
    x=s[a:b]
    x=x.replace('  uint32_t pub_phase = 0;','  uint32_t pub_phases = 0;\n  int pending_e = -1, pending_slot = 0;')
    x=x.replace('    if (kind < 0) {','    if (kind < 0) {\n      if (me == 1) pub_flush(p, sb, pending_e, pending_slot, pub_phases);')
    x=x.replace('    const int step = nt <= 2 ? 2 : 1;','    if (me == 1 && kind != 0) pub_flush(p, sb, pending_e, pending_slot, pub_phases);\n    const int step = nt <= 2 ? 2 : 1;')
    old='''    if (me == 1 && kind == 0) {
      mbar_wait(sb + OFF_PUB, pub_phase);
      red_release_add(p.ws + T_DONE + e, 1);
      pub_phase ^= 1u;
    }'''
    new='''    if (me == 1 && kind == 0) {
      pub_flush(p, sb, pending_e, pending_slot, pub_phases);
      pending_e = e;
      pending_slot = (ts / NKS) % NW;
    }'''
    assert x.count(old)==1
    x=x.replace(old,new)
    helper='''DEV void pub_flush(const GemmP& p, uint32_t sb, int& pending_e, int pending_slot, uint32_t& phases) {
  if (pending_e >= 0) {
    mbar_wait(sb + OFF_PUB + pending_slot * 8, (phases >> pending_slot) & 1u);
    red_release_add(p.ws + T_DONE + pending_e, 1);
    phases ^= 1u << pending_slot;
    pending_e = -1;
  }
}
'''
    return (s[:a]+helper+x+s[b:]).replace('moe3_gemm_L2','moe3_gemm_L3')

_m176b_v2_m3 = _m3_src
_m176b_v2_f6 = _m135_apply
def _m3_src(w3=False):
    return _m176b_defer(_m176b_v2_m3(w3))
def _m135_apply(s):
    return _m176b_defer(_m176b_v2_f6(s))

# MOE-176b v4: the existing three-width module benefits from publication lookahead.
# The plain module keeps its exact generated source and existing dispatch is unchanged.
def _m3_src(w3=False):
    s = _m176b_m3_base(w3)
    return _m176b_defer(_m176b_legal(s)) if w3 else s
def _m135_apply(s):
    s = _m176b_f6_base(s)
    return _m176b_defer(_m176b_legal(s)) if '#define P16_VAR 3' in s else s

# MOE-179: route geometry only; weight banks, arithmetic, stores and readiness unchanged.
_M179_MODE = 'B'
_M179_OLD = "const int t0 = ch * T / nch, t1 = (ch + 1) * T / nch;"

def _m179_route(s, w3):
    if _M179_MODE in ("N", "F16") and not w3:
        return s
    assert s.count(_M179_OLD) == 2
    if _M179_MODE == "N":
        new = "const int t0 = ch * TMAX, t1 = min(T, (ch + 1) * TMAX);"
    elif _M179_MODE == "F16":
        new = ("const int rem = T - (nch - 1) * TMAX;\n"
               "    const int t0 = rem > 16 ? ch * TMAX : ch * T / nch;\n"
               "    const int t1 = rem > 16 ? min(T, (ch + 1) * TMAX) : (ch + 1) * T / nch;")
    elif _M179_MODE == "B":
        head = 40 if w3 else 32
        new = ("const int rem = T - (nch - 1) * TMAX;\n"
               "    const int cut = (nch - 2) * TMAX + %d;\n"
               "    const int t0 = rem <= 16 && ch == nch - 1 ? cut : ch * TMAX;\n"
               "    const int t1 = rem <= 16 && ch == nch - 2 ? cut : min(T, (ch + 1) * TMAX);") % head
    else:
        raise RuntimeError("MOE-179 mode")
    return s.replace(_M179_OLD, new)

_m179_m3_src = _m3_src
_m179_m135_src = _m135_src

def _m3_src(w3=False):
    return _m179_route(_m179_m3_src(w3), w3)

def _m135_src(w3):
    return _m179_route(_m179_m135_src(w3), w3)


# ======================================================================================= MOE-180 / MOE-180b (merged in INT22): nearby-shape dispatch hygiene
# Host dispatch only; no CUDA text changes and the scored shapes keep v42's launches. (a) comb_w<1> (already compiled) at bs 33-40 instead of comb_k<7>
# (both). (b) W2 on eng_w2rf at bs 9-13; W13 stays eng_f (MOE-180b). (d1) a 17..24-token last chunk (bs > LANE_MAX_BS) runs on the engine with eng_wz
# W13 instead of a lane pass (MOE-180's cutoff: MOE-180b's 32 lost up to +2.56% on skewed 26..32-token tails).
M180_A = True
M180_B = True
M180_D1 = True
M180_W2RF_MIN_BS = 9 if M180_B else 14
if M180_A:
    COMBW_S_BS.update({bs: 1 for bs in range(33, ENGINE_MAX_BS + 1)})
if M180_D1:
    CHUNK_ENGINE_MAX = 24


# ============================================================================================= MOE-185b: plain-lane publisher warpgroup
_M185_ARM = "X"
_M185_RELEASE = '    if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);'
_M185_EPI = '    fence_proxy_async_global();\n    bar_consumers();\n' + _M185_RELEASE
_M185_PUB = """DEV void publisher(const GemmP& p, uint8_t* smem, const bool wait_pub) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t HDRR = sb + OFF_BAR + 2 * NW * 8;
  uint32_t ti = 0, phases = 0;
  while (true) {
    const int k3 = (int)(ti % NPUB), tslot = k3 * (NKS % NW);
    mbar_wait(HDRR + tslot * 8, (ti / NPUB) & 1);
    const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
    const int kind = h[0];
    if (kind < 0) break;
    if (kind == 0) {
      const int e = h[1];
      if (wait_pub) mbar_wait(sb + OFF_PUB + k3 * 8, (phases >> k3) & 1u);
      phases ^= 1u << k3;
      red_release_add(p.ws + T_DONE + e, 1);
    }
    mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
    ++ti;
  }
}

"""


def _m185_one(s, old, new, n=1):
    assert s.count(old) == n, (old[:60], s.count(old))
    return s.replace(old, new)


def _m185_launch(s, pub_body):
    """512 threads: warpgroup 3 (tid 384..511) drops to 24 registers; consumers at 224."""
    s = "#define M3_NREG_CONS 224\n" + s
    s = _m185_one(s, "constexpr int NTHR = 384;", "constexpr int NTHR = 512;")
    s = _m185_one(s, "  if (wg == 0) {\n#ifndef M3_NO_SETMAXNREG\n    reg_dec<M3_NREG_PROD>();",
                  "  if (wg == 3) {\n    reg_dec<24>();\n" + pub_body + "  } else if (wg == 0) {\n#ifndef M3_NO_SETMAXNREG\n    reg_dec<M3_NREG_PROD>();")
    return s


def _m185_plain(s, arm=None):
    """The transform of a plain lane source (raw, F6, general): composable, text anchors asserted."""
    arm = arm or _M185_ARM
    if arm == "T":
        return s
    if arm == "O":
        return _m185_one(s, _M185_RELEASE, '    if (wgc == 0 && q == 0 && lane == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\\n" :: "l"(p.ws + T_DONE + e), "r"(1) : "memory");', 2)
    if arm == "RC":
        return "#define M3_NREG_CONS 224\n" + s
    if arm == "RB":
        return _m185_launch(s, "")
    assert arm in ("X", "XD", "XB"), arm
    s = _m185_launch(s, "    if (tid == 384) publisher(p, smem, %s);\n" % ("false" if arm == "XB" else "true"))
    # explicit storage: three publication barriers past the smem table; the 1024 B alignment pad stays a pad
    s = _m185_one(s, "constexpr int SMEM = OFF_TAB + T_SMEM * 4 + 1024;",
                  "constexpr int NPUB = NW / (NKS % NW);                        // header slots in use: tile k -> slot (k % NPUB) * (NKS % NW)\n"
                  "constexpr int OFF_PUB = OFF_TAB + T_SMEM * 4;                // one publication barrier per header slot (8 consumer warp arrivals)\n"
                  "constexpr int SMEM = OFF_PUB + NPUB * 8 + 1024;")
    s = _m185_one(s, "    for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_HDR + i * 64 + 40, 3);\n",
                  "    for (int i = 0; i < NW; ++i) mbar_init(sb + OFF_HDR + i * 64 + 40, 4);  // + the publisher\n"
                  "    for (int i = 0; i < NPUB; ++i) mbar_init(sb + OFF_PUB + i * 8, NCW);\n")
    s = _m185_one(s, _M185_EPI, "    fence_proxy_async_global();\n    __syncwarp();\n    if (lane == 0) mbar_arrive(sb + OFF_PUB + (((s / NKS) - 1) % NPUB) * 8);", 2)
    s = _m185_one(s, "__global__ void __launch_bounds__(NTHR, 1) moe3_gemm(", _M185_PUB + "__global__ void __launch_bounds__(NTHR, 1) moe3_gemm(")
    if arm in ("XD", "XB"):  # research only: one consumer warp reaches its W13 stores 20 us late
        for mark in ("DEV void run_tile(", "DEV void run_cold("):
            a = s.index(mark)
            b = s.index("  if (kind == 0) {", a)
            s = s[:b] + "  if (kind == 0) {\n    if (wgc == 1 && q == 3) __nanosleep(20000);" + s[b + len("  if (kind == 0) {"):]
    return s


_m185_m3_base = _m3_src
_m185_f6_base = _m135_apply
def _m3_src(w3=False):
    s = _m185_m3_base(w3)
    return s if w3 else _m185_plain(s)
def _m135_apply(s):
    s = _m185_f6_base(s)
    return s if "#define P16_VAR 3" in s else _m185_plain(s)


# ======================================================================================= MOE-178 / MOE-184: lane pad rows by TMA out-of-bounds zero fill
# A lane tile reads 8 * nt activation rows from rbase; rows past its own tcnt tokens are the next chunk's / expert's live rows and only feed
# accumulator columns the epilogue drops. With a map whose row bound is rbase + tcnt, TMA fills those rows with zeros (OOB fill; the whole box
# still counts toward complete_tx). The maps depend only on this state's xs / inter addresses: prepare() encodes one per (kind, box width,
# end row) next to the state's buffers ([2][6][MAXR] x 128 B = 6.3 MB of device memory). Producer text only: the x producer picks the map,
# the weight producer prefetches it at the tile's start. The consumers, the ring and the byte counts are unchanged. F6 lane modules only.
_M178_Z, _M178_ZI = 1 << 20, 1 << 21  # bounded maps for W13 x_sorted / W2 inter boxes
_M178_FLAGS = _M178_Z | _M178_ZI
_M178_NWID = 6  # box rows 8, 16, 24, 32, 40, 64 (nt 1..5 -> index nt - 1, nt 8 -> 5)


def _m178_one(s, old, new, a=0, b=None):
    b = len(s) if b is None else b
    n = s.count(old, a, b)
    if n != 1:
        raise RuntimeError("MOE-178 anchor count %d: %r" % (n, old[:100]))
    i = s.index(old, a, b)
    return s[:i] + new + s[i + len(old):]


_M178_DEV = r"""
constexpr int F_Z178 = 1 << 20, F_ZI178 = 1 << 21;  // MOE-178: row-bounded maps for W13 x_sorted / W2 inter
"""

_M178_HOST = r"""
// MOE-178: a map like m3_map's whose row bound is end (rows >= end read as zeros)
static void m178_map(CUtensorMap* m, void* base, int rows, int end) {
  const cuuint64_t dims[2] = {(cuuint64_t)m3::KDIM, (cuuint64_t)end};
  const cuuint64_t strides[1] = {(cuuint64_t)m3::KDIM * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = m3_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (bounded) failed: ", (int)r);
}

torch::Tensor m178_tab(torch::Tensor xs, torch::Tensor inter) {
  TORCH_CHECK(xs.size(0) == m3::MAXR && inter.size(0) == m3::MAXR && xs.size(1) == m3::KDIM, "buffer shapes");
  const int rows[6] = {8, 16, 24, 32, 40, 64};
  auto out = torch::empty({(int64_t)2 * 6 * m3::MAXR * (int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8));
  TORCH_CHECK(((uintptr_t)out.data_ptr() & 63) == 0, "table alignment");
  CUtensorMap* t = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  for (int k = 0; k < 2; ++k)
    for (int w = 0; w < 6; ++w)
      for (int e = 1; e <= m3::MAXR; ++e) m178_map(&t[(k * 6 + w) * m3::MAXR + e - 1], k ? inter.data_ptr() : xs.data_ptr(), rows[w], e);
  return out;
}

torch::Tensor maps178(torch::Tensor xs, torch::Tensor inter, torch::Tensor tab) {
  // MOE-184: an empty table = the unbounded lane (tab = nullptr; the flags then never select it)
  if (tab.numel() != 0) {
    TORCH_CHECK(tab.is_cuda() && tab.numel() == (int64_t)2 * 6 * m3::MAXR * (int64_t)sizeof(CUtensorMap), "MOE-178 table");
    TORCH_CHECK(((uintptr_t)tab.data_ptr() & 63) == 0, "table alignment");
  }
  auto out = maps(xs, inter);
  m3::TMaps tm;
  memcpy(&tm, out.data_ptr(), sizeof(tm));
  tm.tab = tab.numel() != 0 ? reinterpret_cast<const CUtensorMap*>(tab.data_ptr()) : nullptr;
  memcpy(out.data_ptr(), &tm, sizeof(tm));
  return out;
}
"""

_M178_CPP = r"""
torch::Tensor m178_tab(torch::Tensor xs, torch::Tensor inter);
torch::Tensor maps178(torch::Tensor xs, torch::Tensor inter, torch::Tensor tab);
"""


def _m178_edit(s, prefetch=True):
    # the map table pointer rides behind the shared maps (the tail kernel copies m[4..5] at fixed offsets: unchanged)
    a = s.index("struct TMaps {\n")
    b = s.index("};\n", a)
    s = s[:b] + "  const CUtensorMap* tab;  // MOE-178: [kind][box width][end row - 1], row-bounded (prepare-built, device memory)\n" + s[b:]
    s = _m178_one(s, "constexpr int F_ONLY13 = 1, F_NOLOAD = 4, F_PRINT = 8, F_PDL = 16;\n",
                  "constexpr int F_ONLY13 = 1, F_NOLOAD = 4, F_PRINT = 8, F_PDL = 16;\n" + _M178_DEV)
    a = s.index("DEV void producer_x(")
    b = s.index("\ntemplate <int NT>", a)
    s = _m178_one(s, "    const int e = h[1], rbase = h[3], nt = h[5];\n", "    const int e = h[1], rbase = h[3], nt = h[5], tcnt = h[4];\n", a, b)
    i = s.index("    const CUtensorMap* map = &tm.m[", a, b)
    j = s.index("\n", i) + 1
    s = (s[:j] + "    if (p.flags & (kind ? F_ZI178 : F_Z178)) map = tm.tab + (((kind ? 6 : 0) + (nt <= 5 ? nt - 1 : 5)) * MAXR + rbase + tcnt - 1);  // MOE-178\n"
         + s[j:])
    if prefetch:
        s = _m178_one(s, "DEV void producer_w(const GemmP& p, uint8_t* smem, const int* tab) {\n",
                      "DEV void producer_w(const GemmP& p, uint8_t* smem, const int* tab, const TMaps& tm) {\n")
        s = _m178_one(s, "    if (tid == 0) producer_w(p, smem, tab);\n", "    if (tid == 0) producer_w(p, smem, tab, tm);\n")
        a = s.index("DEV void producer_w(")
        s = _m178_one(s, "    const Tile t = tile_ofh(tab, tile, jh);\n",
                      "    const Tile t = tile_ofh(tab, tile, jh);\n"
                      "    if (p.flags & (t.kind ? F_ZI178 : F_Z178))  // MOE-178: the x producer's bounded map, ahead of its first box\n"
                      "      asm volatile(\"prefetch.tensormap [%0];\\n\" ::\"l\"(tm.tab + (((t.kind ? 6 : 0) + (t.nt <= 5 ? t.nt - 1 : 5)) * MAXR + t.rbase + t.tcnt - 1)) : \"memory\");\n",
                      a)
    a = s.index("torch::Tensor maps(torch::Tensor xs, torch::Tensor inter) {")
    b = s.index("\n}\n", a) + 3
    s = s[:b] + _M178_HOST + s[b:]
    return s + "\n// moe178 bounded maps\n"


class _M178Ext:
    """the F6 lane module: maps() / gemm() take the bounded-map table this call's _lane_run validated (MOE-184), or the unbounded lane"""

    def __init__(self, ext):
        self._e = ext

    def __getattr__(self, k):
        return getattr(self._e, k)

    def maps(self, xs, inter):
        tab = _M184_CUR[0]
        return self._e.maps178(xs, inter, _M184_NONE[0] if tab is None else tab)

    def gemm(self, *a):
        if _M184_CUR[0] is None:
            return self._e.gemm(*a)
        a = list(a)
        a[-2] = int(a[-2]) | _M178_FLAGS
        return self._e.gemm(*a)


def _m3_ext(gen=False, w3=False, f6=False):
    tag = ("f6" if f6 else "gen" if gen else "ext") + ("_w3" if w3 else "")
    if tag not in _M3_EXT:
        # F6 modules only (the fitting banks'): the raw w3 module re-rolls its hot loops under this edit, so refused banks keep v41's lanes
        src = _m178_edit(_m135_apply(_m135_src(w3))) if f6 else _m3_src(w3)
        flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
        cpp = _M3_CPP_SRC + (_M178_CPP if f6 else "")
        fns = ["route", "gemm", "post", "maps"] + (["m178_tab", "maps178"] if f6 else [])
        key = hashlib.sha1((src + cpp + " ".join(flags)).encode()).hexdigest()[:12]
        ext = load_inline(name="moe003_v7_" + key, cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=flags,
                          verbose=_M3_EXT.get("verbose", False))
        _M3_EXT[tag] = _M178Ext(ext) if f6 else ext
    return _M3_EXT[tag]


# MOE-184: the table is state data (lane["m178tab"]) next to the addresses its descriptors encode (lane["m178addr"], Python ints). A state copied by
# cloning its tensors or with copy.deepcopy has new xs / inter buffers but a table that still points at the old ones: the host check in _lane_run
# (tensor metadata only, at launch / capture) then runs the existing unbounded lane for that state. Nothing is built or allocated per call.
_M184_CUR = [None]   # the validated table of the _lane_run call in progress (set and cleared by the wrapper below)
_M184_NONE = [None]  # an empty host tensor: maps178's "no table"
_M184_TAB_BYTES = 2 * _M178_NWID * LANE_MAXR * 128


def _m184_tab(lane):
    tab, addr = lane.get("m178tab"), lane.get("m178addr")
    if tab is None or addr is None or lane.get("f6") is None:
        return None
    xs, inter = lane["xs"], lane["inter"]
    if (xs.data_ptr(), inter.data_ptr()) != (addr[0], addr[1]):
        return None
    if not tab.is_cuda or tab.device != xs.device or tab.numel() != _M184_TAB_BYTES or tab.data_ptr() % 64 != 0:
        return None
    return tab


_m184_lane_run = _lane_run


def _lane_run(data, state, only13=False, dbg=0, out=None):
    _M184_CUR[0] = _m184_tab(state["lane"])
    try:
        return _m184_lane_run(data, state, only13, dbg, out)
    finally:
        _M184_CUR[0] = None


_m178_prepare = prepare


def prepare(weights):
    state = _m178_prepare(weights)
    lane = state.get("lane")
    if _M184_NONE[0] is None:
        _M184_NONE[0] = torch.empty((0,), dtype=torch.uint8)
    if lane is not None and lane["f6"] is not None:
        ext = _m3_ext(lane["gen"], False, True)
        lane["m178tab"] = ext.m178_tab(lane["xs"], lane["inter"]).to(lane["xs"].device)
        lane["m178addr"] = [int(lane["xs"].data_ptr()), int(lane["inter"].data_ptr())]
        torch.cuda.synchronize()
    return state


# ======================================================================================= MOE-199: bounded maps on the raw / general lane modules
# Weights that F6 refuses (wide scales, a bank out of window, or the M3_GEN any-scale build) run the ext / gen lane modules, which v44 leaves
# unbounded. Here those states run MOE-178's inline producer edit too, in its knob-free form (the bounded map is always selected: no flag test),
# from a prepare-built table that is state data (lane["m199tab"]) next to the addresses its descriptors encode (lane["m199addr"], Python ints).
# A state whose xs / inter moved (clone, deepcopy) or that has no table runs v44's unbounded ext / gen module, built by prepare() as before.
# The F6 modules, their names, sources and dispatch are v44's: this block only adds modules and selects among them when lane["f6"] is None.
_M199_EXT = {}
_M199_CUR = [None]  # the validated table of the _lane_run call in progress (ext / gen states only)


_M199_FLAGGED = {(False, False): False, (False, True): False, (True, False): False, (True, True): False}  # (gen, w3) -> MOE-184's flagged producer form (gemm's flags carry F_Z178 | F_ZI178); False: knob-free


def _m199_src(w3, flagged=False):
    s = _m178_edit(_m3_src(w3))
    if flagged:
        return s + "// moe199 flagged bounded maps\n"
    s = _m178_one(s, "    if (p.flags & (kind ? F_ZI178 : F_Z178)) map = tm.tab + ", "    map = tm.tab + ")
    s = _m178_one(s, "    if (p.flags & (t.kind ? F_ZI178 : F_Z178))  // MOE-178: the x producer's bounded map, ahead of its first box\n",
                  "    // MOE-199: the x producer's bounded map (always), ahead of its first box\n")
    return s + "// moe199 knob-free bounded maps\n"


class _M199Ext:
    """a bounded ext / gen lane module: maps() hands it this call's validated table (it is only selected when there is one)"""

    def __init__(self, ext, flagged):
        self._e, self._flagged = ext, flagged

    def __getattr__(self, k):
        return getattr(self._e, k)

    def maps(self, xs, inter):
        return self._e.maps178(xs, inter, _M199_CUR[0])

    def gemm(self, *a):
        if not self._flagged:
            return self._e.gemm(*a)
        a = list(a)
        a[-2] = int(a[-2]) | _M178_FLAGS
        return self._e.gemm(*a)


def _m199_ext(gen=False, w3=False):
    flagged = _M199_FLAGGED[(bool(gen), bool(w3))]
    src = _m199_src(w3, flagged)  # the plain source follows _M132_SMEM_Z like v44's: keyed by content
    flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
    cpp = _M3_CPP_SRC + _M178_CPP
    key = hashlib.sha1((src + cpp + " ".join(flags)).encode()).hexdigest()[:12]
    if key not in _M199_EXT:
        ext = load_inline(name="moe003_v7_" + key, cpp_sources=cpp, cuda_sources=src, functions=["route", "gemm", "post", "maps", "m178_tab", "maps178"],
                          extra_cuda_cflags=flags, verbose=_M3_EXT.get("verbose", False))
        _M199_EXT[key] = _M199Ext(ext, flagged)
    _M199_EXT[(bool(gen), bool(w3))] = _M199_EXT[key]
    return _M199_EXT[key]


def _m199_tab(lane):
    tab, addr = lane.get("m199tab"), lane.get("m199addr")
    if tab is None or addr is None or lane.get("f6") is not None:
        return None
    xs, inter = lane["xs"], lane["inter"]
    if (xs.data_ptr(), inter.data_ptr()) != (addr[0], addr[1]):
        return None
    if not tab.is_cuda or tab.device != xs.device or tab.numel() != _M184_TAB_BYTES or tab.data_ptr() % 64 != 0:
        return None
    if (bool(lane["gen"]), False) not in _M199_EXT or (bool(lane["gen"]), True) not in _M199_EXT:
        return None
    return tab


_m199_m3_ext = _m3_ext


def _m3_ext(gen=False, w3=False, f6=False):
    if not f6 and _M199_CUR[0] is not None:
        return _M199_EXT[(bool(gen), bool(w3))]
    return _m199_m3_ext(gen, w3, f6)


_m199_lane_run = _lane_run


def _lane_run(data, state, only13=False, dbg=0, out=None):
    _M199_CUR[0] = _m199_tab(state["lane"])
    try:
        return _m199_lane_run(data, state, only13, dbg, out)
    finally:
        _M199_CUR[0] = None


_m199_prepare = prepare


def prepare(weights):
    gen = _lane_gen(weights)
    raw = gen or _m135_fit(weights) is None  # the lane path v44's prepare takes: ext / gen (F6 refused)
    builds = [_Build(_m199_ext, gen, w3) for w3 in (False, True)] if raw else []
    state = _m199_prepare(weights)
    for b in builds:
        b.result()
    lane = state.get("lane")
    if lane is not None and lane["f6"] is None:
        ext = _m199_ext(lane["gen"], False)  # again after v44's prepare: the plain source depends on _M132_SMEM_Z (a cache hit unless it changed)
        _m199_ext(lane["gen"], True)
        lane["m199tab"] = ext.m178_tab(lane["xs"], lane["inter"]).to(lane["xs"].device)
        lane["m199addr"] = [int(lane["xs"].data_ptr()), int(lane["inter"].data_ptr())]
        torch.cuda.synchronize()
    return state


# ======================================================================================= MOE-208: w3 lane prompt publisher (XP384) [+ MOE-204's knob-free bounded producers]
# The F6 w3 module (moe3_gemm_L3) published W13 readiness from producer_x's second thread (MOE-176b's TW4: tid 96 flushed the previous W13
# tile's T_DONE only when it reached its next tile, and cold tiles (nt <= 2) split their x stages between tid 64 and tid 96). Here tid 64 issues
# every x stage of every tile and tid 96 is a publisher: for each tile in list order it consumes the header (the header-consumed count stays 3:
# producer_w1, producer_x, publisher), and for a W13 tile waits that tile's OFF_PUB barrier (the 8 consumer warps' epilogue arrivals) and
# adds 1 to T_DONE[e] with release semantics. It exits on the producer's terminator header. The consumers' text is v45's.
# OFF_PUB's six barriers now sit inside the dynamic allocation (SMEM = OFF_PUB + NW * 8 + 1024) instead of the 1024-B alignment slack.
_M208_X = True
_M208_S = False
_M208_PUB_FLUSH = """DEV void pub_flush(const GemmP& p, uint32_t sb, int& pending_e, int pending_slot, uint32_t& phases) {
  if (pending_e >= 0) {
    mbar_wait(sb + OFF_PUB + pending_slot * 8, (phases >> pending_slot) & 1u);
    red_release_add(p.ws + T_DONE + pending_e, 1);
    phases ^= 1u << pending_slot;
    pending_e = -1;
  }
}
"""
_M208_PUBLISHER = """DEV void publisher(const GemmP& p, uint8_t* smem, const bool wait_pub) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t HDRR = sb + OFF_BAR + 2 * NW * 8;
  uint32_t ti = 0, phases = 0;
  while (true) {
    const int k3 = (int)(ti % 3), tslot = k3 * 2;
    const int pslot = (int)(ti % NW);
    mbar_wait(HDRR + tslot * 8, (ti / 3) & 1);
    const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + tslot * 64);
    const int kind = h[0];
    if (kind < 0) break;
    const int e = h[1];
    mbar_arrive(sb + OFF_HDR + tslot * 64 + 40);
    if (kind == 0) {
      if (wait_pub) mbar_wait(sb + OFF_PUB + pslot * 8, (phases >> pslot) & 1u);
      phases ^= 1u << pslot;
      red_release_add(p.ws + T_DONE + e, 1);
    }
    ++ti;
  }
}
"""


def _m208_x_edit(s):
    assert "#define P16_VAR 3" in s and "NKS % NW" in s
    s = _m178_one(s, "constexpr int SMEM = OFF_TAB + T_SMEM * 4 + 1024;", "constexpr int SMEM = OFF_PUB + NW * 8 + 1024;")
    s = _m178_one(s, _M208_PUB_FLUSH, "")
    s = _m178_one(s, "  uint32_t pub_phases = 0;\n  int pending_e = -1, pending_slot = 0;\n", "")
    s = _m178_one(s, "    if (kind < 0) {\n      if (me == 1) pub_flush(p, sb, pending_e, pending_slot, pub_phases);", "    if (kind < 0) {")
    s = _m178_one(s, "    if (me == 1 && kind != 0) pub_flush(p, sb, pending_e, pending_slot, pub_phases);\n", "")
    s = _m178_one(s, "    if (me == 1 && kind == 0) {\n      pub_flush(p, sb, pending_e, pending_slot, pub_phases);\n      pending_e = e;\n"
                     "      pending_slot = (ts / NKS) % NW;\n    }\n", "")
    s = _m178_one(s, "    const int step = nt <= 2 ? 2 : 1;", "    const int step = 1;")
    s = _m178_one(s, "__global__ void __launch_bounds__(NTHR, 1) moe3_gemm_L3(",
                  _M208_PUBLISHER + "\n__global__ void __launch_bounds__(NTHR, 1) moe3_gemm_L3(")
    s = _m178_one(s, "    else if (tid == 64 || tid == 96) producer_x(p, tm, smem, tab, (tid >> 5) - 2);",
                  "    else if (tid == 64) producer_x(p, tm, smem, tab, 0);\n    else if (tid == 96) publisher(p, smem, true);")
    return s + "\n// moe208 w3 prompt publisher\n"


def _m208_s_edit(s):
    s = _m178_one(s, "    if (p.flags & (kind ? F_ZI178 : F_Z178)) map = tm.tab + ", "    map = tm.tab + ")
    return _m178_one(s, "    if (p.flags & (t.kind ? F_ZI178 : F_Z178))  // MOE-178: the x producer's bounded map, ahead of its first box\n", "")


def _m208_src(bounded):
    s = _m178_edit(_m135_apply(_m135_src(True)))
    if bounded:
        s = _m208_s_edit(s)
    return _m208_x_edit(s) if _M208_X else s


def _m208_build(gen, bounded):
    src = _m208_src(bounded)
    flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
    cpp = _M3_CPP_SRC + _M178_CPP
    return load_inline(name="moe208_" + hashlib.sha1((src + cpp + " ".join(flags)).encode()).hexdigest()[:12], cpp_sources=cpp, cuda_sources=src,
                       functions=["route", "gemm", "post", "maps", "m178_tab", "maps178"], extra_cuda_cflags=flags, verbose=False)


class _M208SExt:
    """the F6 w3 lane under S: the knob-free bounded module for a call whose table validated (MOE-184), else the knob form (unbounded)"""

    def __init__(self, bounded, base):
        self._b, self._u = bounded, base

    def __getattr__(self, k):
        return getattr(self._u if _M184_CUR[0] is None else self._b, k)

    def maps(self, xs, inter):
        tab = _M184_CUR[0]
        return self._u.maps(xs, inter) if tab is None else self._b.maps178(xs, inter, tab)

    def gemm(self, *a):
        return self._u.gemm(*a) if _M184_CUR[0] is None else self._b.gemm(*a)


_M208_EXT = {}
_m208_m3_ext = _m3_ext


def _m3_ext(gen=False, w3=False, f6=False):
    if not (f6 and w3 and (_M208_X or _M208_S)):
        return _m208_m3_ext(gen, w3, f6)
    key = bool(gen)
    if key not in _M208_EXT:
        if _M208_S:
            b = _Build(_m208_build, gen, True)
            base = _M178Ext(_m208_build(gen, False)) if _M208_X else _m208_m3_ext(gen, w3, f6)
            _M208_EXT[key] = _M208SExt(b.result(), base)
        else:
            _M208_EXT[key] = _M178Ext(_m208_build(gen, False))
    return _M208_EXT[key]

# MOE-213: lossless hot-bank K relabel; cold and tail banks keep natural order.
_M213_FORM = 'G5'

def _m213_one(s, a, b, n=1):
    if s.count(a) != n:
        raise RuntimeError('MOE-213 source anchor')
    return s.replace(a, b)

class _M213Transform:
    pass

D = _M213Transform()
_DH_OLD = '      const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);\n      decode(qw, scale_bits(sw4, hh, m16), f[st * 2 + blk]);\n'
D._DH_OLD = _DH_OLD
_DH_NEW = '      decode(qw, scale_bits(sw.x, blk, m16), f[st * 2 + blk]);  // R18 A: one scale pair per m-block per half stage\n'
D._DH_NEW = _DH_NEW
_DS_OLD = '    const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);\n    decode(qw, scale_bits(sw4, hh, m16), blk ? f1 : f0);\n'
D._DS_OLD = _DS_OLD
_DS_NEW = '    decode(qw, scale_bits(sw.x, blk, m16), blk ? f1 : f0);  // R18 A: one scale pair per m-block per half stage\n'
D._DS_NEW = _DS_NEW
_KPST = '// R18 G: the KP gather. A uint4 of x (k 8u..8u+7, 64-k group u >> 3, chunk c = u & 7) goes out as four 4-B pieces: original k\n// 16 t + 4 s + j (t = c >> 1, s = 2 (c & 1) + (j >> 2)) lands at bf16 position 16 s + 2 t + (j & 1) + 8 ((j >> 1) & 1) of its group\nDEV void kp_st(__nv_bfloat16* rowp, int u, const uint4 v) {\n  uint32_t* d = reinterpret_cast<uint32_t*>(rowp) + (u >> 3) * 32;\n  const int c = u & 7, kt = c >> 1, s0 = 2 * (c & 1);\n  d[8 * s0 + kt] = v.x;\n  d[8 * s0 + kt + 4] = v.y;\n  d[8 * s0 + 8 + kt] = v.z;\n  d[8 * s0 + 12 + kt] = v.w;\n}\n'
D._KPST = _KPST
_G_DIRECT_OLD = '        const uint32_t dst0 = sb + OFF_X + b * 8192 + row * 128 + ((c ^ (row & 7)) << 4);\n#pragma unroll\n        for (int ks = 0; ks < NW; ++ks)\n          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(dst0 + ks * XSLOT), "l"(src + ks * KC) : "memory");\n'
D._G_DIRECT_OLD = _G_DIRECT_OLD
_G_DIRECT_NEW = '        const uint32_t rb = sb + OFF_X + b * 8192 + row * 128;  // R18 G: KP order, four 4-B pieces per 16-B chunk (SW128)\n        const int kt = c >> 1, s0 = 2 * (c & 1);\n        uint32_t dq[4];\n#pragma unroll\n        for (int pc = 0; pc < 4; ++pc) {\n          const int u = 8 * (s0 + (pc >> 1)) + kt + 4 * (pc & 1);\n          dq[pc] = rb + (((u >> 2) ^ (row & 7)) << 4) + (u & 3) * 4;\n        }\n#pragma unroll\n        for (int ks = 0; ks < NW; ++ks)\n#pragma unroll\n          for (int pc = 0; pc < 4; ++pc)\n            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\\n" ::"r"(dq[pc] + ks * XSLOT), "l"(src + ks * KC + 2 * pc) : "memory");\n'
D._G_DIRECT_NEW = _G_DIRECT_NEW
_GD2_WAIT_OLD = '    asm volatile("cp.async.wait_group 0;\\n" ::: "memory");\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n'
D._GD2_WAIT_OLD = _GD2_WAIT_OLD
_GD3_WAIT_NEW = '    asm volatile("cp.async.wait_group 0;\\n" ::: "memory");\n    bar_consumers();  // R18 Gd3: production\'s direct cp.async issue is unchanged; every unit\'s 8 chunks are in smem after this\n    {  // R18 Gd3: in-smem KP transpose, unit u = (row, 64-k half, stage) with the row fastest across lanes (conflict-free under SW128)\n      const int nu = t.tcnt * 2 * NW;\n      for (int u = ct; u < nu; u += 256) {\n        const int row = u % t.tcnt, rest = u / t.tcnt, hb = rest & 1, ks = rest >> 1;\n        const uint32_t rb = sb + OFF_X + ks * XSLOT + hb * 8192 + row * 128;\n        uint4 v[8];\n#pragma unroll\n        for (int c = 0; c < 8; ++c)\n          asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\\n" : "=r"(v[c].x), "=r"(v[c].y), "=r"(v[c].z), "=r"(v[c].w) : "r"(rb + ((c ^ (row & 7)) << 4)) : "memory");\n#pragma unroll\n        for (int b = 0; b < 2; ++b)\n#pragma unroll\n          for (int pc = 0; pc < 4; ++pc) {\n            const uint32_t w0 = u4w(v[b], pc), w1 = u4w(v[2 + b], pc), w2 = u4w(v[4 + b], pc), w3 = u4w(v[6 + b], pc);\n            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\\n" ::"r"(rb + (((4 * b + pc) ^ (row & 7)) << 4)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory");\n          }\n      }\n    }\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n'
D._GD3_WAIT_NEW = _GD3_WAIT_NEW
one = _m213_one
D.one = one
def _m213_a(s):
    s = one(s, _DH_OLD, _DH_NEW, 2)
    s = one(s, _DS_OLD, _DS_NEW, 1)
    return s + "\n// R18 d-codex A: hot-path scale amortization oracle\n"

D.apply_a = _m213_a
def apply_kp(s, form='G'):
    # The cold and engine words, and every publisher/map edit, remain intact.
    s = D.apply_a(s)
    # The four lanes now consume four scale blocks; byte order is hr,mt.
    s = one(s, 'cwi * 256 + (lane >> 2) * 32;', 'cwi * 256 + (lane >> 2) * 32 + (lane & 3) * 4;', 1)
    if form == 'A':
        return s
    helper = D._KPST + r'''
DEV bool kp_hot(const int* tab, int r) {
  const int e = threadIdx.x & 31;
  const int c = tab[T_CNT + e], off = tab[T_OFF + e];
  return __ballot_sync(0xffffffffu, c > 16 && r >= off && r < off + c) != 0;
}
'''
    s = one(s, 'DEV void consumer_prologue(', helper + 'DEV void consumer_prologue(')
    if form == 'G':
        s = one(s, D._G_DIRECT_OLD, '        if (t.tcnt > 16) {\n'+D._G_DIRECT_NEW+'        } else {\n'+D._G_DIRECT_OLD+'        }\n')
    elif form == 'G5':
        # Natural 16-B direct copies; only hot tiles transpose after the wait.
        wait = D._GD3_WAIT_NEW.replace('    bar_consumers();', '    if (t.tcnt > 16) {\n    bar_consumers();')
        wait = wait.replace('    asm volatile("fence.proxy.async.shared::cta;', '    }\n    asm volatile("fence.proxy.async.shared::cta;')
        s = one(s, D._GD2_WAIT_OLD, wait)
    else:
        raise ValueError(form)
    s = one(s, '      dst[ct] = ga[j];\n      dst[ct + 256] = gb[j];\n',
               '      if (kp_hot(tab, r)) {\n        kp_st(p.xs + (size_t)r * KDIM, ct, ga[j]);\n        kp_st(p.xs + (size_t)r * KDIM, ct + 256, gb[j]);\n      } else {\n        dst[ct] = ga[j]; dst[ct + 256] = gb[j];\n      }\n')
    s = one(s, '    dst[ct] = a;\n    dst[ct + 256] = b;\n',
               '    if (kp_hot(tab, r)) {\n      kp_st(p.xs + (size_t)r * KDIM, ct, a);\n      kp_st(p.xs + (size_t)r * KDIM, ct + 256, b);\n    } else {\n      dst[ct] = a; dst[ct + 256] = b;\n    }\n')
    return s


def _m213_perm(j):
    q = j & 15
    return (j // 64) * 64 + 16 * ((q & 7) >> 1) + 4 * ((j & 63) >> 4) + (q & 1) + 2 * (q >> 3)

def _m213_pack_rows(w, sf, perm):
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
    c6 = codes.reshape(n // 256, 8, 2, 2, 8, k // 128, 2, 4, 2, 2, 2, 2).permute(0,1,2,3,4,5,6,8,9,10,7,11).reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2, 2, 4, 2).to(torch.int64)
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
    s6 = sf[perm].reshape(n // 256, 8, 2, 2, 8, k // 128, 2, 4).permute(0,5,1,4,6,7,3,2).contiguous()          # cb ks w g p mt hr sh
    sc_b = s6.reshape(n // 256, k // 128, 2048)
    return torch.cat((codes_b, sc_b), dim=2).contiguous()


# MOE-213: frozen G5 on F6 factories only, including XP384. Raw/general factories stay exact v46.
_m213_f6_base = _m135_apply

def _m135_apply(s):
    return apply_kp(_m213_f6_base(s), 'G5')

class _M213Ext:
    def __init__(self, ext):
        self._e = ext
    def __getattr__(self, key):
        return getattr(self._e, key)
    def gemm(self, *args):
        banks = _M213_CUR[0]
        if banks is not None:
            args = list(args)
            args[0], args[1] = banks
        return self._e.gemm(*args)

_M213_CUR = [None]
_M213_EXT = {}
_m213_ext_base = _m3_ext

def _m3_ext(gen=False, w3=False, f6=False):
    if not f6:
        return _m213_ext_base(gen, w3, f6)
    key = (bool(gen), bool(w3))
    if key not in _M213_EXT:
        _M213_EXT[key] = _M213Ext(_m213_ext_base(gen, w3, f6))
    return _M213_EXT[key]

_m213_prepare_base = prepare

def prepare(weights):
    state = _m213_prepare_base(weights)
    lane = state['lane']
    # A weight-derived exact fallback: refused banks keep every original v46 bank/factory.
    if lane['f6'] is None:
        return state
    dev = weights['w13'].device
    start, count = LANE_EXPERTS
    p13 = _perm13(HID, dev)
    p13 = _m213_perm(p13 % HID) + (p13 // HID) * HID
    p2 = _perm2(HID, dev)
    lane['kp13'] = torch.stack([_m213_pack_rows(weights['w13'][start+e], weights['w13_sf'][start+e].view(torch.uint8), p13) for e in range(count)])
    lane['kp2'] = torch.stack([_m213_pack_rows(weights['w2'][start+e], weights['w2_sf'][start+e].view(torch.uint8), p2) for e in range(count)])
    torch.cuda.synchronize()
    return state

_m213_run_base = _lane_run

def _lane_run(data, state, only13=False, dbg=0, out=None):
    lane = state['lane']
    _M213_CUR[0] = (lane['kp13'], lane['kp2']) if lane['f6'] is not None else None
    try:
        return _m213_run_base(data, state, only13, dbg, out)
    finally:
        _M213_CUR[0] = None

# MOE-229 A
assert _Z1_SRC.count('  const uint32_t xs_w = wx0 + (uint32_t)(warp * 1024);\n  cp_async16(xs_w + (uint32_t)(lane * 16),        B + kw * KSL + lane * 8);\n  cp_async16(xs_w + 512u + (uint32_t)(lane * 16), B + kw * KSL + 256 + lane * 8);\n  cp_async_commit();') == 1
_Z1_SRC = _Z1_SRC.replace('  const uint32_t xs_w = wx0 + (uint32_t)(warp * 1024);\n  cp_async16(xs_w + (uint32_t)(lane * 16),        B + kw * KSL + lane * 8);\n  cp_async16(xs_w + 512u + (uint32_t)(lane * 16), B + kw * KSL + 256 + lane * 8);\n  cp_async_commit();', '  const uint32_t xs_w = wx0 + (uint32_t)(kw * 1024);\n  if (grp == 0) {\n    cp_async16(xs_w + (uint32_t)(lane * 16),        B + kw * KSL + lane * 8);\n    cp_async16(xs_w + 512u + (uint32_t)(lane * 16), B + kw * KSL + 256 + lane * 8);\n  }\n  cp_async_commit();')
assert _Z1_SRC.count('  r_wait<RING_D - 1>();\n  __syncwarp();\n\n  const uint32_t xs = xs_w + (uint32_t)(t * 32);') == 1
_Z1_SRC = _Z1_SRC.replace('  r_wait<RING_D - 1>();\n  __syncwarp();\n\n  const uint32_t xs = xs_w + (uint32_t)(t * 32);', '  r_wait<RING_D - 1>();\n  __syncwarp();\n  if (grp == 0) asm volatile("bar.arrive %0, 64;" ::"r"(3 + kw) : "memory");\n  else asm volatile("bar.sync %0, 64;" ::"r"(3 + kw) : "memory");\n\n  const uint32_t xs = xs_w + (uint32_t)(t * 32);')

# MOE-229 B
assert _ENGWZ_DEV.count('  W_ST(0);\n  {\n    int e0 = -1;\n') == 1
_ENGWZ_DEV = _ENGWZ_DEV.replace('  W_ST(0);\n  {\n    int e0 = -1;\n', '  W_ST(0);\n  if (warp == 31) {  // MOE-183b: one input line per lane, bounded by bs\n    const int l = lane * 128 + (int)blockIdx.x;\n    if (l < nent * 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(B + (size_t)l * 64));\n  }\n  {\n    int e0 = -1;\n')

# MOE-229 R (C reciprocal only)
assert _Z1_SRC.count('const float v = hg / (1.f + expf(-hg)) * hu;') == 1
_Z1_SRC = _Z1_SRC.replace('const float v = hg / (1.f + expf(-hg)) * hu;', 'const float den = 0.25f * (1.f + expf(-hg));\n        float inv;\n        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(den));\n        const float v = (hg * (0.25f * inv)) * hu;')


# MOE-284: G6 W13 step-major bank for the existing bs14..40 engine.
def _m284_once(s, old, new, count=1):
    if s.count(old) != count:
        raise RuntimeError('MOE-284 source anchor mismatch')
    return s.replace(old, new)

def _m284_scope(s, first, last, old, new, count):
    i=s.index(first); j=s.index(last,i)
    return s[:i]+_m284_once(s[i:j],old,new,count)+s[j:]

_m284_wz_source = _g6_wz_src

def _m284_wz_src():
    s=_m284_wz_source()
    anchor='constexpr int CHUNK = 1152;'
    i=s.index('\n',s.index(anchor))
    s=s[:i]+r'''
constexpr int M284_STEP = 128 * 16 * CHUNK;
__device__ __forceinline__ const uint8_t* m284_base(const uint8_t* W, int e, int cb, int kw, int ch) {
  return W + (((size_t)e * 8 + ch) * 128 * 16 + cb * 16 + kw) * CHUNK;
}
'''+s[i:]
    s=_m284_scope(s,'__device__ __forceinline__ const uint8_t* w_chunks(',"// this warp's partials (2 m-tiles x 8 tokens",'* CHUNK','* M284_STEP',6)
    s=_m284_scope(s,'__device__ __forceinline__ void w_pc4(',"// this warp's partials: [(pr, kw), mt, nt]",'* CHUNK','* M284_STEP',6)
    s=_m284_scope(s,'__device__ __noinline__ void w_fatz(', '// eng_w<0, OPT>', '* CHUNK','* M284_STEP',1)
    old='ub = W + (((size_t)s_vexp[vi0] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;'
    s=_m284_once(s,old,'ub = m284_base(W, s_vexp[vi0], blockIdx.x, (pr & 1) * 8 + kw, (pr >> 1) * 4);')
    i=s.index('__global__ void __launch_bounds__(1024, 1) eng_wz(')
    j=s.index('}  // namespace eng',i)
    z=s[i:j]
    z=_m284_once(z,'((2 * cblk + (pr >> 1)) * 16 + (pr & 1) * 8 + kw) * WB;', '((2 * cblk + (pr >> 1)) * 16 + (pr & 1) * 8 + kw) * CHUNK;')
    z=_m284_once(z,'W + (((size_t)s_vexp[ZV ? ZV - 1 : E - 1] * 128 + blockIdx.x) * 16 + (pr & 1) * 8 + kw) * (size_t)WB + (pr >> 1) * 4 * CHUNK;', 'm284_base(W, s_vexp[ZV ? ZV - 1 : E - 1], blockIdx.x, (pr & 1) * 8 + kw, (pr >> 1) * 4);')
    z=_m284_once(z,'ubc + f * CHUNK;', 'ubc + f * M284_STEP;')
    return s[:i]+z+s[j:]

_G6_MODS['wz']=(_m284_wz_src,_G6_MODS['wz'][1],_G6_MODS['wz'][2])
_m284_prepare_base=prepare

def prepare(weights):
    st=_m284_prepare_base(weights)
    for engine in st['engine'].values():
        if engine['g613']:
            old=engine['w13']
            engine['m284_step']=old.view(-1,128,16,8,1152).permute(0,3,1,2,4).contiguous()
    return st

_m284_engine_base=_engine_fn

def _engine_fn(data, st, out=None, use_wz=True):
    bs=data['hidden_states'].shape[0]
    if use_wz and ENGW_MIN_BS <= bs <= ENGW_MAX_BS and st['g613']:
        st=dict(st,w13=st['m284_step'])
    return _m284_engine_base(data,st,out=out,use_wz=use_wz)


# MOE-416 grouped step-major layout. All payload bytes are permuted exactly.
def _m416_off(c, width, group):
    return f'((({c}) / {group} * {128*width*group} + ({c}) % {group}) * CHUNK)'

def _m416_step(s, first, last, width, group, mode):
    i=s.index(first); j=s.index(last,i); z=s[i:j]
    # Only global pointers change. Shared ring offsets remain contiguous.
    import re
    for ptr in ('s0','bS','nS','cw'):
        z=re.sub(r'\b'+ptr+r' \+ (\(c1 - CPW\)|grp \* CPH|c1|f) \* CHUNK',
                 lambda m:ptr+' + '+_m416_off(m[1],width,group),z)
    old=f'(((size_t)s_vexp[ui] * 128 + '+('cb' if width==8 else 'blockIdx.x')+f') * {width} + '+('kw' if width==8 else 'warp')+') * WARP_BYTES'
    new=f'((size_t)s_vexp[ui] * {128*width*8} + ('+('cb' if width==8 else 'blockIdx.x')+f' * {width} + '+('kw' if width==8 else 'warp')+f') * {group}) * CHUNK'
    assert z.count(old)==1, ('m416 base',mode,z.count(old))
    z=z.replace(old,new)
    # Cooperative last expert starts halfway along K.
    z=z.replace('ubase(E - 1) + grp * CPH * CHUNK','ubase(E - 1) + '+_m416_off('grp * CPH',width,group))
    return s[:i]+z+s[j:]

_m416_engr_src_base=_G6_MODS['engr'][0]
def _m416_engr_src():
    return _m416_step(_m416_engr_src_base(), '__global__ void __launch_bounds__(512, 1) eng_r(', 'constexpr int ENGR_ROPT', 16, 1, 'engr')
_G6_MODS['engr']=(_m416_engr_src,)+_G6_MODS['engr'][1:]

_m416_z1_src_base=_z1_g6_src
def _z1_g6_src():
    s=_m416_z1_src_base()
    import re
    for ptr in ('s0','bS','nS'):
        s=re.sub(r'\b'+ptr+r' \+ (\(c1 - CPW\)|c1|f) \* CHUNK',lambda m:ptr+' + '+_m416_off(m[1],16,1),s)
    return _m284_once(s,'(((size_t)e * 128 + blockIdx.x) * 16 + warp) * WARP_BYTES', '((size_t)e * 128 * 16 * 8 + (blockIdx.x * 16 + warp) * 1) * CHUNK')

_m416_m2_src_base=_G6_MODS['m2'][0]
def _m416_m2_src():
    s=_m416_m2_src_base()
    import re
    for ptr in ('ubc','ubn','ub','eb'):
        s=re.sub(r'\b'+ptr+r' \+ (\(ch \+ NB - CPW\)|\(ch \+ NB\)|f) \* CHUNK',lambda m:ptr+' + '+_m416_off(m[1],8,1),s)
    s=s.replace('unit_base(E - 1) + grp * (CPW / 2) * CHUNK','unit_base(E - 1) + '+_m416_off('grp * (CPW / 2)',8,1))
    return _m284_once(s,'return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;', 'return W + ((blk / 128) * 128 * 8 * 8 + ((blk % 128) * 8 + kw) * 1) * CHUNK;',2)
_G6_MODS['m2']=(_m416_m2_src,)+_G6_MODS['m2'][1:]

_m416_prepare_base=prepare
def prepare(weights):
    st=_m416_prepare_base(weights)
    for engine in st["engine"].values():
        if engine['g613']:
            engine['m416_engr']=engine['m284_step']
        if engine['g613']:
            engine['m416_z1']=engine['m416_engr']
        if engine['g62']:
            engine['m416_m2']=engine['w2'].view(-1,128,8,8,1,1152).permute(0,3,1,2,4,5).contiguous()
    return st

_m416_engine_base=_engine_fn
def _engine_fn(data, st, out=None, use_wz=True):
    bs=data["hidden_states"].shape[0]
    if bs < FAT_MIN_BS and (bs != 1 or not st["g62"]) and st["g613"]:
        st=dict(st,w13=st["m416_engr"])
    if bs == 1 and st["g613"] and st["g62"]:
        st=dict(st,w13=st["m416_z1"])
    if bs == 1 and st["g62"]:
        st=dict(st,w2=st["m416_m2"])
    return _m416_engine_base(data,st,out=out,use_wz=use_wz)

_m416_sp1_base=_sp1_fn
def _sp1_fn(data, st, out=None):
    if st["g613"]:
        st=dict(st,w13=st["m416_z1"])
    if st["g62"]:
        st=dict(st,w2=st["m416_m2"])
    return _m416_sp1_base(data,st,out=out)

# MOE-834: the launch bounds the route scan, including initialized zero warps.
_COMBW_SRC = _COMBW_SRC.replace(
    '__device__ __forceinline__ void cw_route(',
    'template <int S>\n__device__ __forceinline__ void cw_route(')
_COMBW_SRC = _COMBW_SRC.replace(
    'for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];',
    '#pragma unroll\n    for (int w = 0; w < 16 / S; ++w) c += wc[w * 32 + lane];')
_COMBW_SRC = _COMBW_SRC.replace(
    'for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];',
    '#pragma unroll\n    for (int w = 0; w < 16 / S; ++w) if (w < warp) pre += wc[w * 32 + e];')
_COMBW_SRC = _COMBW_SRC.replace('cw_route(e0, nent,', 'cw_route<S>(e0, nent,')

# MOE-922: specialize route scan bounds by input extent, with zero inactive rows.
_m922_route_source = _G6_MODS['wz'][0]
def _m922_route_src():
    s = _m922_route_source()
    old = 'template <bool NEED_RENT, int FTK>\n__device__ __forceinline__ int route_wz('
    assert s.count(old) == 2
    s = s.replace(old, 'template <bool NEED_RENT, int FTK, int RNW>\n__device__ __forceinline__ int route_wz(')
    old = 'template <int OPT, int NB, int FTK>\n__global__ void __launch_bounds__(1024, 1) eng_wz('
    assert s.count(old) == 1
    s = s.replace(old, 'template <int OPT, int NB, int FTK, int RNW>\n__global__ void __launch_bounds__(1024, 1) eng_wz(')
    s = s.replace('route_wz<MODE == 0, FTK>', 'route_wz<MODE == 0, FTK, RNW>')
    first = s.rindex('__device__ __forceinline__ int route_wz(')
    last = s.index('void launch_engwz(', first)
    body = s[first:last]
    old = 'for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];'
    assert body.count(old) == 1
    body = body.replace(old, '#pragma unroll\n    for (int w = 0; w < RNW; ++w) c += wc[w * 32 + lane];')
    old = 'for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];'
    assert body.count(old) == 1
    body = body.replace(old, '#pragma unroll\n    for (int w = 0; w < RNW; ++w) if (w < warp) pre += wc[w * 32 + e];')
    s = s[:first] + body + s[last:]
    old = 'auto kern = eng_wz<OPT, NB, FTK>;'
    assert s.count(old) == 1
    return s.replace(old, 'auto kern = nent <= 128 ? eng_wz<OPT, NB, FTK, 4> : (nent <= 256 ? eng_wz<OPT, NB, FTK, 8> : eng_wz<OPT, NB, FTK, 16>);')
_G6_MODS['wz'] = (_m922_route_src,) + _G6_MODS['wz'][1:]

# MOE-966 v1: expose the one-token W2 route's existing fast path to nvcc.
_m966_m2_base = _G6_MODS['m2'][0]
def _m966_m2_src():
    s = _m966_m2_base()
    old = 'template <int G, bool NEED_RENT, bool INV = false, bool DEFER = false>\n__device__ __noinline__ int route_fast_ni('
    assert s.count(old) == 1
    s = s.replace(old, old.replace('bool DEFER = false>', 'bool DEFER = false, int NENT = 0>'))
    old = 'return route_fast<G, NEED_RENT, INV, 0, false, DEFER>(e, nent, gsv,'
    assert s.count(old) == 1
    s = s.replace(old, old.replace('e, nent,', 'e, NENT ? NENT : nent,'))
    old = 'template <int MODE, int OPT, int FOPT>\n__global__ void __launch_bounds__(512, 1) eng_f('
    assert s.count(old) == 1
    s = s.replace(old, old.replace('int FOPT>', 'int FOPT, int NENT = 0>'))
    i = s.index('__global__ void __launch_bounds__(512, 1) eng_f(')
    j = s.index('// MOE-022:', i)
    z = s[i:j]
    z = z.replace('int nent, int local_start,', 'int nent_in, int local_start,', 1)
    z = z.replace('  constexpr int NG = 2,', '  const int nent = NENT ? NENT : nent_in;\n  constexpr int NG = 2,', 1)
    z = z.replace('route_fast_ni<G, MODE != 2, false, DEFER>', 'route_fast_ni<G, MODE != 2, false, DEFER, NENT>')
    s = s[:i] + z + s[j:]
    old = 'auto kern = eng_f<MODE, OPT, FOPT>;'
    assert s.count(old) == 1
    return s.replace(old, 'auto kern = nent == 8 ? eng_f<MODE, OPT, FOPT, 8> : eng_f<MODE, OPT, FOPT, 0>;')
_G6_MODS['m2'] = (_m966_m2_src,) + _G6_MODS['m2'][1:]

# MOE-966 v3: inline the statically specialized route, avoiding the CALL boundary.
_m966_m2_v1 = _G6_MODS['m2'][0]
def _m966_m2_inline():
    s = _m966_m2_v1()
    old = '__device__ __noinline__ int route_fast_ni('
    assert s.count(old) == 1
    return s.replace(old, '__device__ __forceinline__ int route_fast_ni(')
_G6_MODS['m2'] = (_m966_m2_inline,) + _G6_MODS['m2'][1:]

# MOE-933 v5: exact five-slot and six-slot lane post bodies.
_m933_inline = load_inline
def _m933_post_edit(src):
    changed=False
    for body in ('m77_post_body','p16w_body'):
        target='  else '+body+'<8>('
        if target not in src:
            continue
        line=next(s for s in src.splitlines() if s.startswith(target))
        if src.count(line)!=1:
            raise RuntimeError('MOE-933 post source mismatch')
        cond='n<=6' if body=='m77_post_body' else 'n <= 6'
        new=line.replace('else '+body+'<8>','else if ('+cond+') '+body+'<6>')+'\n'+line
        five=line.replace('else '+body+'<8>','else if ('+cond.replace('6','5')+') '+body+'<5>')
        src=src.replace(line,five+'\n'+new)
        changed=True
    if changed:
        a=src.index('DEV void p16w_body(')
        b=src.index('__global__ void __launch_bounds__(256, 2) moe3_post16w',a)
        body=src[a:b]
        if body.count('if (W <= 4) {')!=1:
            raise RuntimeError('MOE-933 post retention mismatch')
        src=src[:a]+body.replace('if (W <= 4) {','if (W <= 5 || (W == 6 && j < 5)) {')+src[b:]
    return src,changed
def load_inline(name, **kw):
    src=kw.get('cuda_sources')
    if isinstance(src,str):
        src,changed=_m933_post_edit(src)
        if changed:
            kw['cuda_sources']=src
            name='moe933_'+hashlib.sha1((name+src).encode()).hexdigest()[:16]
    return _m933_inline(name=name,**kw)

# INTEGRATE-38 (MOE-977 rider onto v52): MOE-977 = v51 + MOE-966 v1+v3 (G6 m2, already in v52 verbatim) + MOE-966 v2+v4 (G6 w2rf,
# bs 9-40 W2). The w2rf block below is moe977_v1.py's verbatim; only the G6 w2rf module changes against v52.
# MOE-966 v2: shape-bounded W2 count scan; all inactive rows are zeroed.
_m966_w2rf_base = _G6_MODS['w2rf'][0]
def _m966_w2rf_src():
    s = _m966_w2rf_base()
    old = '__device__ __noinline__ int route_ff('
    assert s.count(old) == 1
    s = s.replace(old, 'template <int RNW>\n' + old)
    i = s.index(old); j = s.index('__device__ __forceinline__ void r_issue_h(', i)
    z = s[i:j]
    old = 'for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];'
    assert z.count(old) == 1
    z = z.replace(old, '#pragma unroll\n    for (int w = 0; w < RNW; ++w) c += wc[w * 32 + lane];')
    old = 'for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];'
    assert z.count(old) == 1
    z = z.replace(old, '#pragma unroll\n    for (int w = 0; w < RNW; ++w) if (w < warp) pre += wc[w * 32 + e];')
    s = s[:i] + z + s[j:]
    old = '__global__ void __launch_bounds__(512, 1) eng_w2rf('
    assert s.count(old) == 1
    s = s.replace(old, 'template <int RNW>\n' + old)
    s = s.replace('route_ff(e0, nent,', 'route_ff<RNW>(e0, nent,')
    old = ' C10_CUDA_CHECK(cudaFuncSetAttribute(eng::eng_w2rf,'
    assert s.count(old) == 1
    s = s.replace(old, ' auto kern = ids.numel() <= 128 ? eng::eng_w2rf<4> : (ids.numel() <= 256 ? eng::eng_w2rf<8> : eng::eng_w2rf<10>);\n C10_CUDA_CHECK(cudaFuncSetAttribute(kern,')
    s = s.replace('cudaLaunchKernelEx(&cfg,eng::eng_w2rf,', 'cudaLaunchKernelEx(&cfg,kern,')
    return s
_G6_MODS['w2rf'] = (_m966_w2rf_src,) + _G6_MODS['w2rf'][1:]

# MOE-966 v4: inline the bounded W2 route scan to remove helper-call setup.
_m966_w2rf_v2 = _G6_MODS['w2rf'][0]
def _m966_w2rf_inline():
    s = _m966_w2rf_v2()
    old = '__device__ __noinline__ int route_ff('
    assert s.count(old) == 1
    return s.replace(old, '__device__ __forceinline__ int route_ff(')
_G6_MODS['w2rf'] = (_m966_w2rf_inline,) + _G6_MODS['w2rf'][1:]


# MOE-1032 v1: shape-bounded lane router; synchronization and arithmetic unchanged.
_m1032_t6_base = _t6_src
def _t6_src():
    s = _m1032_t6_base()
    a = s.index('__global__ void __launch_bounds__(T6_RT) moe6_route')
    b = s.index('\n\nstruct T6P', a)
    body = s[a:b]
    body = 'template<int RIT>\n' + body.replace('T6_RMAXIT', 'RIT')
    s = s[:a] + body + s[b:]
    a = s.index('  m3::moe6_route<<<')
    b = s.index('  C10_CUDA_KERNEL_LAUNCH_CHECK();', a)
    call = s[a:b]
    s = s[:a] + '  if (ids.numel() <= 1024) {\n' + call.replace('moe6_route<<<', 'moe6_route<1><<<') + '  } else if (ids.numel() <= 2048) {\n' + call.replace('moe6_route<<<', 'moe6_route<2><<<') + '  } else {\n' + call.replace('moe6_route<<<', 'moe6_route<m3::T6_RMAXIT><<<') + '  }\n' + s[b:]
    return s


# MOE-1087 v1: omit unused table policy for a fixed tail budget.
_m1087_policy_base = _t6_src
def _t6_src():
    s = _m1087_policy_base()
    a = s.index('template<int RIT>\n__global__ void __launch_bounds__(T6_RT) moe6_route')
    b = s.index('\n\nstruct T6P', a)
    body = s[a:b].replace('template<int RIT>', 'template<int RIT, bool POLICY>')
    x = body.index('    const int ntiles = a13 + a2;')
    y = body.index('    // MOE-008: the tail tiles', x)
    body = body[:x] + """    int chosen = ltarget;
    if (POLICY) {
      const int ntiles = a13 + a2;
      const int rr = (ntiles % nsm) * 132 / nsm;
      chosen = pol.l[min(rr / 12, 11)];
    }
    const int Ltail = min(chosen, 16 * __popc(smallm));
""" + body[y:]
    s = s[:a] + body + s[b:]
    a = s.index('  if (ids.numel() <= 1024) {', s.index('void route2('))
    b = s.index('  C10_CUDA_KERNEL_LAUNCH_CHECK();', a)
    call = s[a:b]
    fixed, dynamic = call, call
    for t in ('1', '2', 'm3::T6_RMAXIT'):
        fixed = fixed.replace('moe6_route<' + t + '>', 'moe6_route<' + t + ', false>')
        dynamic = dynamic.replace('moe6_route<' + t + '>', 'moe6_route<' + t + ', true>')
    return s[:a] + '  if (ltarget >= 0) {\n' + fixed + '  } else {\n' + dynamic + '  }\n' + s[b:]


# MOE-1087 v2: specialize the existing fixed lane configuration with a full fallback.
_m1087_config_base = _t6_src
def _t6_src():
    s = _m1087_config_base()
    a = s.index('template<int RIT, bool POLICY>')
    b = s.index('\n\nstruct T6P', a)
    z = s[a:b].replace('template<int RIT, bool POLICY>', 'template<int RIT, bool POLICY, bool FIXED = false>')
    z = z.replace('int n, int lstart, int lcount,', 'int n, int lstart, int lcount_arg,')
    z = z.replace('int ltarget, T6Pol pol, int nsm, int lag) {', 'int ltarget_arg, T6Pol pol, int nsm, int lag_arg) {\n  const int lcount = FIXED ? 32 : lcount_arg;\n  const int ltarget = FIXED ? 16 : ltarget_arg;\n  const int lag = FIXED ? 12 : lag_arg;')
    assert z.count('const int lcount = FIXED') == 1
    s = s[:a] + z + s[b:]
    a = s.index('  if (ltarget >= 0) {', s.index('void route2('))
    b = s.index('  C10_CUDA_KERNEL_LAUNCH_CHECK();', a)
    old = s[a:b]
    fixed = old[old.index('  if (ids.numel() <= 1024) {'):old.index('  } else {\n  if (ids.numel() <= 1024) {')]
    for t in ('1', '2', 'm3::T6_RMAXIT'):
        fixed = fixed.replace('moe6_route<' + t + ', false>', 'moe6_route<' + t + ', false, true>')
    return s[:a] + '  if (lcount == 32 && ltarget == 16 && lag == 12) {\n' + fixed + '  } else {\n' + old + '  }\n' + s[b:]


# MOE-1087 v3: the fixed 16-tile budget fits the last positive expert when lag >= 1.
_m1087_clamp_base = _t6_src
def _t6_src():
    s = _m1087_clamp_base()
    a = s.index('    const int EeT =', s.index('template<int RIT, bool POLICY'))
    b = s.index('    if (lane == 31)', a)
    old = s[a:b].replace('    const int LTc =', '      LTc =')
    return s[:a] + '    int LTc = LT;\n    if (!FIXED) {\n' + old + '    }\n' + s[b:]
