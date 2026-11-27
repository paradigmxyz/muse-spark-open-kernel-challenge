# okc: problem=muse_decode_layer
# Derived from github.com/vjeux/okc-2026 @ f35a41e (muse_decode_layer.py), Copyright vjeux, Apache-2.0
# (third_party/okc-2026-f35a41e/LICENSE). Changes by booth-algo:
#   - speculative batch-1 length builds disabled
#   - BF16 o/unpooler projections above T=32
#   - sk2 GEMV launch_dependents right after griddepcontrol.wait
#   - T=1 dataflow launch (o, boundary, pooler+router, routing, pre-expert norm) streaming 12-bit weights
#   - public Triton glue replaced by booth-algo CUDA kernels (residual boundaries, routing + pre-expert norm, QK prep, norm-gate); the Triton split-K, atomic-sum glue, attention fallback and Marlin finalize paths closed; the unreached public Triton kernels removed
#   - stack8 (rules-compliant build): every GPU module is built during the run from readable source in this file -- vjeux's public CUDA (attention, bf16_proj) and George Wu's (team GeorgeWu1204) MoE ports of it as CUDA C++ (Apache-2.0 attribution kept in each source), compiled by nvcc through torch.utils.cpp_extension.load with the recorded flags (NVRTC as the fallback); booth-algo's hand-written PTX and Python PTX generators by the toolkit PTX compiler; the CuTe DSL kernels by CuTe DSL. Nothing is compressed or encoded. Where an entry below says 'shipped as PTX', 'compiled by nvcc 13.0 to PTX' or 'embedded verbatim', it names the kernel's origin; its source ships instead
#   - attention at q_len 8 (att7 k5-k9, source edit, booth-algo xc 2026-11-04): P's E4M3 codes by ExpCast (one FFMA on the raw score, then round + saturate to u8; rules update 2026-11-03 allows approximating P's exp2 by bit manipulation and any power-of-two P scale), P stored as 2^(x + 4) and normalized by row sums of the same bytes; overflow tests adjusted to the saturated codes and the shift
#   - attention (att7): the public attention of the attention problem (muse_attention_decode.py, its CUDA source,
#     Copyright vjeux, Apache-2.0; the kernels the decode-layer attention was derived from) ships as readable CUDA
#     source (_ATT7_CU, device code only, comments trimmed, code this build cannot reach removed) and is compiled
#     during the run by nvcc 13.0 through _cu_add; every shape runs its kernels with their own 192-byte Params. Our
#     changes are source edits behind switches the build sets, listed in the text's header and below: deferred
#     P x V^T in the q_len 8 kernels (booth-algo moe-rw), the k4 page-index window and the k0 / k1 / k2 / k4
#     launch_dependents placement and k1 / k2 prologue order (booth-algo wgs-x, stack8 phase 2b).
#   - backend selection pinned per token count: a shape-only table overrides prepare()'s timed choices
#   - dense projections rerouted by a shape-only table: qkv at T = 128 through the public bf16_proj gqx kernel (shipped as PTX above); the fused pooler + router GEMM at T = 128, the fused pooler + router GEMM at T = 256, qkv at T = 256 through fork N (booth-algo muse session), a hand-written PTX GEMM generator embedded verbatim (same weights, FP32 accumulation; the pooler + router GEMM keeps its fused [4608, 8192] FP32-out contract)
#   - residual boundaries above the SM count (T = 256) run two tokens per CTA (one wave); same per-token operations, bitwise the same outputs
#   - programmatic dependent launch for the expert kernel at every token count (its launcher's existing switch; was T <= 32)
#   - routing above the SM count (T = 256) with two CTAs per SM (launch bounds only, same code; bitwise the same outputs)
#   - batch-1 sliding-window attention at q_len 8 through fork N's fused kernel n_slw8_v1 (booth-algo muse session, our own CUDA, readable source _B1N_CU compiled during the run by nvcc 13.0 through _cu_add); every other shape keeps the public attention kernel
#   - dense routes from the booth-algo muse session (forks S and J, our own kernels shipped as PTX, embedded verbatim): the fused pooler + router at T = 8 (fork J); the router at T = 16 / 32 (fork S); qkv at T = 1 and 8 (fork J); qkv at T = 128 through the public gqx kernel with fork J's push epilogue (a PTX edit)
#   - routed experts through George's (team GeorgeWu1204) source-modified ports of the public moe_fused MAIN/WGS (T >= 17: moe_fused<false> below 64 tokens, <true> from 64) and MID (9 <= T <= 16) builds with his s4 dequant precode, compiled by nvcc 13.0 to PTX in place of those public builds' PTX (same instances, launcher and layout); prepare maps the packed code words to the s4 layout (lossless) and checks the kernels against an FP64 product
#   - routed experts at T = 1..4 and T = 5..8 through George's (team GeorgeWu1204) bs1 kernel, a source-modified port of the public moe_fused TINY skinny path (s4 dequant precode, 16 compute + 2 helper warps), compiled by nvcc 13.0 to PTX with the public kernel's programmatic-dependent-launch points restored (our change); its own launcher and scratch; the public TINY / TINY2 PTX kept as its fallback with its -lineinfo debug directives removed (SASS identical)
#   - routed experts at T = 1..4 and T = 5..8 rebuilt on George's (team GeorgeWu1204) bs1 source at 4fd28b3 with his M <= 2 cross-expert unit order + credit warp (quettaflop/muse-challenge @ 8363db2, -DOKC_CW=1 -DOKC_CO=1 -DOKC_XSKIP=1 -DOKC_COROT=1; 16 compute + 2 helper + 1 credit warp, 608 threads), compiled by nvcc 13.0 with our programmatic-dependent-launch points restored; M 3..8 run the same build (his A/B: 0.995-1.007, i.e. neutral)
#   - T=1 front (c12): escape blob and x by bulk copy, a dedicated route warp for the join + top-8 (redux.sync), paced L2 prefetch of pooler slots, bank-conflict-free router rows, epoch-tagged pooled rows polled for the pre-expert norm (fork S, booth-algo muse session)
#   - qkv at T = 256 through a booth-algo hand-written PTX GEMM (split-K 2 with a mid-K exchange of the FP32 partial halves, our own code, embedded verbatim) in place of fork N's split-K 2 kernel
#   - MoE MAIN (WGS) stream-K partition: moe_fused<false> (T < 64, i.e. T = 32 here) splits its stages with its own per-stage cost table (phase A n-tile costs 100, 135, 150, 175, ...; phase B unchanged), measured on this layer's routing; moe_fused<true> (T >= 64) keeps the public table (a source edit of George's port, nvcc 13.0 PTX)
#   - MoE MAIN (WGS) final pass: the public per-token pass (pass 1 sums of squares, pass 2 weighted sum), unchanged, compiled as one __noinline__ device function called after the grid barrier (a source edit of George's port on top of the s32a tables, nvcc 13.0 PTX): the same arithmetic in the same order, bitwise equal output; faster because the pass is instruction-fetch bound after the main loop
#   - MoE MID (9 <= T <= 16) with fork S's p13: the ring refill's source is computed during the unit's math, the compute warps run the CTA's last phase-A units' epilogues and credit their jobs' doneA counters, and the refill is issued by lane 0 of warp 2 (SMSP 2) off SMSP 0 where the helper warp runs (bitwise the same output)
#   - MoE MID (9 <= T <= 16) rebuilt on George's (team GeorgeWu1204) 16-warp + 2-helper MID (quettaflop/muse-challenge @ 4fd28b3: early-release slots, one doneA poller, switch-aware split PADA=2/PADB=1), compiled by nvcc 13.0 with his flags; it supersedes fork S's p12/p13 (its refill and per-job credit structure is George's)
#   - MoE MAIN (WGS) at T >= 17: moe_main rebuilt from George Wu's (team GeorgeWu1204) moe_wgs6.cu (quettaflop/muse-challenge @ 2f54c28) with his seam-release offload (XREP, 608 threads), his 6-bit block-scale fields for the WGS (design/opt/sc6l; host side ported from his sub_v19.py) and his CDRY final pass (dry/real two-pass loop) on; nvcc 13.0 (-DOKC_SC6=1 -DOKC_CDRY)
#   - routed experts at T = 1..8: gm_bs1 rebuilt from George Wu's (team GeorgeWu1204) root moe_bs1co.cu @ 2f54c28 with his 6-bit block-scale fields and his L2 evict_first policy on the two weight-unit TMA loads; our programmatic-dependent-launch points restored
#   - MoE MID (9 <= T <= 16) rebuilt from George Wu's (team GeorgeWu1204) root moe_mid.cu @ 2f54c28 with his 6-bit block-scale fields (-DOKC_SC6=1, the same units as gm_bs1)
#   - g29-layer2: moe_main = SC6+XREP with CDRY on, the register-operand epilogue (EP) on (the phase-B finisher/prefetch BPF was on until booth-algo wgs-x RAB, below, turned it off), and FINX off (-DOKC_CDRY -DOKC_FINX=0; BPF/EP at their defaults). -DOKC_FINX=0 is required: with FINX on, CDRY's grid-barrier wait and per-launch flag zeroing sit in the unreachable #elif and are compiled out. LDG_REV's .nc loads and descending slot walk live inside the now-unused FINX function (fin_wgs2); the CDRY loop keeps the source's __ldcg
#   - size diet (stack8): dead preprocessor branches under each module's build flags removed and comments trimmed (attribution kept); the compiler sees the same tokens (SASS identical to the PTX builds)
#   - attention at T = 1 (att7 k1 / k2, source edit): griddepcontrol.launch_dependents right after the first tile's K / V landing instead of after the P x V loop (booth-algo d1-front 2026-10-31, made in the CUDA source by wgs-x 2026-11-03; same arithmetic)
#   - qkv at T = 1 (fork J's j12 route, our own code): the first two weight stages are issued by thread 0 at kernel entry with the packed-weight address as a PTX immediate, the token-0 partials are reduced through a 576 B area past the ring with one CTA barrier, and the last ring stages skip their (unused) slot release (booth-algo d1-qkv 2026-11-01; same arithmetic, bitwise equal outputs)
#   - MoE MAIN (WGS) split units (booth-algo mid-ncu; our change to George's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX): a phase-A unit split between exactly two CTAs (every range >= 17 stages) settles first/last by a relaxed exchange of the launch tag, the first share's FP32 partials go as launch-tagged 64-bit words that the last share polls and adds (no count atomic, no gpu-scope fence); two gpu-scope fences that followed an acquire + warpgroup barrier removed; same FP32 sum of the two shares
#   - router GEMV first at T = 16 / 32 without its in-kernel split-K reduction (fork S ro16 / ro32 PTX edited by booth-algo glue-tag: plain partial stores), partials summed in a fixed order and the top-8 computed before griddepcontrol.wait by routing + norm module gtr2 (booth-algo glue-tag, our own code, nvcc 13.0 PTX)
#   - boundary 2 at T = 8 (verify 1) on a cluster of 8 CTAs per token with a DSMEM warp-sum exchange (booth-algo glue-tag bndc, our own code, nvcc 13.0 PTX; bitwise nt_boundary_k)
#   - attention at T = 16 / 32 sliding (att7 k0, source edit): griddepcontrol.launch_dependents right after the first tile's K / V landing instead of after the tile loop, as in k1 / k2 (booth-algo kv-k0 2026-11-01, made in the CUDA source by wgs-x 2026-11-03; same arithmetic)
#   - o projection at T = 128 / 256: fork N's BF16 GEMM (embedded above, our own code) with a programmatic-dependent-launch producer (W stages and an L2 prefetch of W before griddepcontrol.wait, the attention output after it), launched with PDL behind the attention instead of cuBLAS; same tiles and arithmetic (booth-algo kv-k0 2026-11-01)
#   - unpooler at T = 128 / 256 (booth-algo tail16): fork N's BF16 GEMM generator (_F2_FN_SRC, booth-algo muse session, our own code) with kv-k0's programmatic-dependent-launch producer (booth-algo, our own code: W k-blocks of the first ring stages before griddepcontrol.wait, x after it, launch_dependents at entry), launched with PDL behind the MoE in place of cuBLAS (T = 128: 64 x 128 tiles, 9-stage ring; T = 256: 128 x 128 tiles, 6-stage ring); BF16 operands, FP32 accumulation, one BF16 rounding, FP64-selftested in prepare (cuBLAS kept on failure)
#   - attention on decode 16 / 32 full layers (att7 k4, the flat kernel, source edit): griddepcontrol.launch_dependents right after griddepcontrol.wait instead of after the tile loop (booth-algo kv-k0 2026-11-01, made in the CUDA source by wgs-x 2026-11-03; same arithmetic)
#   - routing at T = 8 / 128 / 256: nt_route_k with each routing lane's 8 keys sorted once, so every top-8 round reads its head instead of re-scanning (booth-algo glue-tag ftk, our own code, nvcc 13.0 PTX; bitwise nt_route_k / g3_route2_k)
#   - routed experts at T = 1..8, gm_bs1 unit split (booth-algo bs1-bal; our change to George's (team GeorgeWu1204) bs1 port, nvcc 13.0 PTX): with 2 or more experts phase A of experts 0..n-2 keeps its split, and the CTA's A-phase total and total unit count are Bresenham prefixes computed in registers (floor / ceil of their means; the last expert's phase B = floor(B prefix / n)), written branch-free so the per-unit loops stay opcode-identical; the same units and per-unit arithmetic
#   - routed experts at T = 2..8, gm_bs1 epilogue placement (booth-algo moe-rw; a build option of George's (team GeorgeWu1204) bs1 port, nvcc 13.0 PTX): the CTA's last two phase-B epilogues stay with the helper warps (OKC_WSBLK=0) instead of compute warps 2 / 3; the same units and per-unit arithmetic
#   - decode 1 MoE end balance (booth-algo tail16): once fewer than 6 x G phase-A pool units remain, the d1m expert kernel (d1-moe's, our own code) claims one unit per atomic instead of two and claims again only when one unit is left in its queue (its speculation rerun replays 1-unit claims as such), so its CTAs end phase A closer together; the units and the outputs are unchanged
#   - MoE MAIN (WGS) CDRY final pass ybuf reads (booth-algo moe-port: the MoE board entry's change, our edit of George Wu's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX): the 2 x 16 float4 ybuf loads of both final-pass passes go through the read-only path (ld.global.nc) instead of ld.global.cg, after the grid barrier; same values, bitwise equal output
#   - MoE MAIN (WGS) early first x copies (booth-algo wgs-x W1e, our edit of George Wu's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX): the idle releaser warp joins the routing barrier, arrives at the start barrier without waiting, computes its CTA's phase-A stage range warp-parallel and issues the x producer's first 3 bulk copies (after their xready); the x producer starts at stage 3; same copies, bitwise equal output
#   - MoE MAIN (WGS) final pass, one ybuf load per row (booth-algo wgs-x WGS-R1 FC, our edit of George Wu's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX): the final pass keeps each local route's row quads in shared memory (the idle ring) between its sum-of-squares pass and its weighted-sum pass instead of loading the ybuf row twice; same values, bitwise equal output
#   - MoE MAIN (WGS) phase-B split units added straight into ybuf (booth-algo wgs-x RAB, our edit of George Wu's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX, -DWGS_RAB=1 -DIMB_BPF=0): the phase-B epilogue is linear, so each share of a phase-B unit split between CTAs scales its partial sums as the epilogue does and red.adds them into the unit's ybuf rows, zeroed at the start by the releaser warp of the CTA holding the unit's first stage and ordered through a launch-parity counter (ctr[6..7]) and a shared-memory barrier; no fixup exchange, count atomics, finisher wait or finisher prefetch (BPF off); two-share sums are a*w + b*w (deterministic, not bitwise the earlier (a + b)*w)
#   - MoE MAIN (WGS) phase-A split-unit release by the releaser warp (booth-algo wgs-x TREL, our edit of George Wu's (team GeorgeWu1204) WGS port, compiled by nvcc 13.0 to PTX, -DWGS_TREL=1): the warpgroup that finishes a tagged phase-A split unit (NTT <= 4) no longer releases the unit's doneAs word itself with a gpu-scope red.release; it counts itself in shared memory and arrives on an mbarrier, and the releaser warp waits there at the same partial segment of its walk and adds the count with one red.release.gpu (stores, warpgroup barrier, mbarrier arrive / wait, then the release); the same doneAs totals, outputs bitwise equal to the RAB build
#   - qkv at T = 128 / 256 (booth-algo d1-tail): griddepcontrol.launch_dependents after the last weight / x stage issue of the T = 128 gqx kernel (our edit of the attributed PTX derivative of the public bf16_proj gqx kernel, github.com/vjeux/okc-2026 @ f35a41e, Copyright vjeux, Apache-2.0) and at the entry of the T = 256 qkv256_mx kernel (booth-algo, our own generator), and the full-layer attention launched with programmatic dependent launch at T = 128 / 256 too, so the attention can be scheduled before the qkv grid completes; same arithmetic
#   - routed experts at T = 9..32 through booth-algo moe-rw's mx kernel (module mx, our own CUDA, nvcc 13.0 PTX; it streams gm_bs1's SC6 unit copies and reuses, with credit, George Wu's (team GeorgeWu1204) s4 dequant precode, 6-bit scale fields and unit layout) with programmatic-dependent-launch points added by booth-algo wgs-x (griddepcontrol.wait at entry, launch_dependents before its grid barrier); at T = 16 / 32 an early plan (booth-algo wgs-x, our own code): the routing kernel gtr2 (booth-algo glue-tag, our own code) also stores each route's local id tagged with mx's launch generation before it triggers its dependents, and mx builds its schedule and issues its first weight units from those words before its own griddepcontrol.wait; moe_mid / moe_main stay as its fallback (prepare() checks mx, the published words and the early plan against the FP64 product and gtr2's own outputs)
#   - mx early plan fallback fix (booth-algo moe-rw, 2026-11-03): the routing read from p.ids uses __ldcg (coherent) instead of __ldg, whose loads ptxas scheduled above the fallback's griddepcontrol.wait (stale routing, a hang when the 50 us fallback is taken)
#   - routed experts at T = 9..32, mx cold-code warm-up (booth-algo moe-rw, our own code, nvcc 13.0 PTX): while the plan waits for the routing, helper warp 1 runs one dry pass of the producer loop through the same call site on a scratch copy of the shared state in the row-staging area (its weight copies shrunk to 16 bytes into that scratch and waited for), so the loop's instructions are cached when the real pass starts (the judge's L2 flush leaves the code cold); the same units, copies and arithmetic
#   - mx early plan (booth-algo moe-rw, 2026-11-03, host only): prepare's route-word publish selftest left all of mx's route words tagged with the generation of the next mx launch (no mx launch consumed them), so on the first T = 16 / 32 call the CTAs that land before gtr2's new words are visible could take the selftest's synthetic routing (inconsistent schedules: a hang; or wrong routing); the selftest now resets them to the previous generation's tag with no route, so mx ignores them until gtr2's real words land
#   - size diet 2: the public moe_fused TINY / TINY2 builds and (stack8) the moe_mid build are not shipped; below 17 tokens the routed experts fall back to moe_main (WGS) when gm_bs1 / mx are off (route sweep T = 1..257, two seeds: FP64-relative error at most 2.40e-3, within 1.003x of the moe_mid fallback); the unpooler PDL route shares the o projection PDL route's generator code (kv-k0, our own code)
#   - verify-1 sliding (T = 8, batch 1): qkv (fork J's j12 route, our own code) warms the attention's inputs in L2: once a CTA's last weight stage has landed its producer warp issues one 128-byte L2 bulk prefetch per K and V cache row of its 16 keys of the 2048-key window (page-table slice loaded mid-stream), and CTA 0 prefetches the RoPE frequencies, scales and cache slots (booth-algo dense; normal priority; same outputs)
#   - verify-1 sliding (T = 8, batch 1): fork N's n_slw8_v1 triggers griddepcontrol.launch_dependents at kernel entry (was after the attention), and that call's o projection (bf16_proj sk2, its launcher's existing switch) issues 3 of its 4 weight stages before griddepcontrol.wait (was 2) (booth-algo dense; same outputs)
#   - verify-1 sliding (T = 8, batch 1): that call's o projection runs fork J's j12 GEMM (our own code; 8 consumer warps, 32 rows per CTA, both weight stages before griddepcontrol.wait) instead of bf16_proj sk2 (booth-algo dense)
#   - L2::evict_first cache policy on the streamed weight TMAs of the unpooler (T=128/256) and pooler+router (T=256), plus discard.global.L2 of dead intermediates (booth-algo dense, our own code: fork N's generator kernels launched by this file at T = 128 / 256; see the dense worker L-DISC block at the end)
#   - sliding verify attention at T = 128 / 256 (att7 k6; booth-algo wgs-x, host only): launched with programmatic dependent launch behind the qkv kernels, its dynamic shared memory padded to 118,784 B so one CTA lands per SM
#   - decode-32 sliding attention (att7 k0, 256 CTAs; booth-algo wgs-x, host only): its dynamic shared memory padded to 78,848 B so at most two CTAs land per SM
#   - decode 16 / 32 full-layer attention (att7 k4, the flat kernel; source edit, booth-algo wgs-x 2026-11-03): its page-index bulk copies end at the page table's last full 16-byte group and the 1-3 entries after it come with one 4-byte cp.async each, counted on the same mbarrier, so no read passes the table's end (the 16-byte-rounded window could read up to 12 bytes past it when batch x max_pages is not a multiple of 4); the same page indices and arithmetic
#   - decode 1 (T = 1) front: c12's CTA 0 skips its pre-expert norm (booth-algo dense / kn-ship, 2026-11-03): the norm's output expin is read only by the d1m expert kernel, which on its own route (-DD1_RPTAG=1) builds its token row from c12's tagged pooled rows instead, so CTA 0 no longer waits for the last pooler tiles' tags and c12 ends earlier; the layer compiles c12 twice (the shipped kernel and the KN build) and selects the KN build only on that d1m route, every fallback keeps the shipped kernel because expin is still the fallback's expert input; the d1m record is built with -DD1_RPTAG=1 and draw-d1m's chunk-order knob -DD1_LOTC=16 (a ptxas schedule draw that keeps the per-unit loop as fast as the shipped one; same arithmetic)
#   - routing at T = 16 / 32 (gtr2; booth-algo main, 2026-11-03, our own code): warps 0-7 sum the router's 16 split-K logit slices in one load round before their griddepcontrol.wait (thread e = expert e, slices in the same add.f32 order) and hand the sums to the route warp through shared memory, so the expert ids reach mx's early plan 3-6 us sooner; ids and weights are bitwise unchanged
"""Muse Spark decode layer: one CUDA-graph-capturable kernel_fn.

Pipeline (one decode step, T = batch * q_len tokens)
-----------------------------------------------------
1.  qkv projection (cuBLAS, the bf16_proj kernel, or a Triton split-K GEMM --
    prepare() times the three and pins the winner per (T, matrix)).
2.  Attention: the muse_attention_decode entry's fused kernel (QK-norm,
    RoPE, FP8 cache write, split-KV FP8 attention, merge, per-head
    RMSNorm * sigmoid(gate)) for the shapes it supports; otherwise the glue's
    own QK-prep Triton kernel plus SGLang's FA3 (or a Triton split-KV
    attention fallback when SGLang is unavailable).
3.  o projection, then the first residual boundary (residual add, residual
    gate, pre-FFN norm) -- one-program-per-token kernels or parallel
    atomic-sum kernels, per T, timed in prepare().
4.  Pooler + router (bf16_proj's fused launch, its two separate launches, or
    the Triton split-K GEMM), routing (top-8 of biased sigmoid scores), and
    the pre-expert norm.
5.  Experts: the muse_moe_w4a16 entry's NVFP4 kernel (three compile-time
    builds by token count), or SGLang's Marlin NVFP4 path, whichever
    prepare() timed faster per T.
6.  Unpooler, then the second residual boundary (post-FFN norm, next layer's
    pre-attention norm).

Provenance: the attention, MoE and dense kernels are our own team's entries
on this challenge's component boards, copied (not imported). The CUDA sources
(ATT7_CUDA_SRC, MOE_CUDA_SRC, the bfp_* template strings) and the bfp_*
generators are kept verbatim -- they are the tuned, proven kernels. The glue
(boundaries, routing, tuning, launchers) is this file's own code.

Precision: BF16 weights stay BF16 (or bf16_proj's lossless 12-bit encoding
with exact escape correction); NVFP4 experts stay NVFP4; norms apply
(1 + w) formed in FP32 at use; FP8 queries / FP8 KV cache as SGLang;
softmax P in f16, or e4m3 where SGLang's FA3 rounds it to e4m3 too;
FP32 accumulation throughout; activations BF16 wherever SGLang keeps BF16.

Selection: prepare() times each backend per (token count, matrix) and the
expert kernels per token count, on the judge's own GPU with synthetic
activations (it reads only weights, never data), then fixes the choices;
untuned token counts take the next tuned bucket's.

OKC rules: one Python file; the public native CUDA ships as PTX (the PTX runtime at the end of
this file); CUDA-graph capturable (no host syncs
in timed paths -- prepare() and the tuners sync, kernel_fn does not); fresh
inputs each call, no caching across calls (module-level caches hold only
compiled extensions and per-device scratch, never activations).
Safety: every scratch/workspace buffer is followed by sentinel words;
prepare() checks them after the tuner and the attention self-test.
"""

import os
import threading
import types

import torch
import torch.nn.functional as F
import triton
from torch.utils.cpp_extension import load_inline




HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
N_EXPERTS = 256
TOP_K = 8
QKV_ROWS = 2304
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
Q_DIM = NUM_Q_HEADS * HEAD_DIM
ROPE_THETA = 500000.0
ROUTER_MULT = 0.1767766952966369
LOG2E = 1.4426950408889634

_TUNE_LOG = False
FORCE_PBMAX = None
PDL = True
PDL_MAX_T = 32


def _pdl(T):
	return PDL and T <= PDL_MAX_T


DEFAULT_MOE = "agent"
TUNE_MARGIN = 0.95
PIN_PICK = {(1, "un"): "bfp", (8, "un"): "bfp", (8, "o"): "bfp", (32, "o"): "bfp", (32, "pr"): "bfp",
	(128, "qkv"): True, (256, "qkv"): True}
FORCE_GLUEV2 = None


# Attention: fused decode kernel (verbatim CUDA source, own extension).




_WS7 = {}
_NUM_SMS7 = {}


def _workspace7(n_rows, device):
	"""Persistent FP32 accumulators (zero between calls: the last CTA resets"""
	key = str(device)
	ws = _WS7.get(key)
	if ws is None or ws[0].numel() < n_rows * 64:
		n = max(n_rows, 1 << 15)
		ws = tuple(_guarded(t) for t in (
			torch.zeros(n * 64, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.int32, device=device)))
		_WS7[key] = ws
	return ws


def _num_sms7(device):
	key = str(device)
	if key not in _NUM_SMS7:
		_NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
	return _NUM_SMS7[key]


_TUNED7 = {
	(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
	(1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
	}


OKC_FLATCOOP = 1
OKC_PDL = 0
OKC_FLAT1B = 0
OKC_PLAIN8 = 1
OKC_F2 = 0
OKC_S2 = 0
OKC_W0_L1 = 1024
OKC_W0_PR = 1024
OKC_W0_L8 = 1135


def _plan7(B, pairs, L, window, max_pages, P, device):
	"""Launch plan for a shape: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all"""
	sms = _num_sms7(device)
	target = 2 * sms
	if not window and 1 < B <= 512:
		ft = sms if (L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
		return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
	keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
	tiles = max(1, (keys_max + 63) // 64)
	reqs = B * pairs
	if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
		target = sms
	if not window:
		if L == 1 and B == 1 and OKC_FLAT1B:
			return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
		if L == 8:
			n = max(1, min(tiles, ((target * 21) // 22) // reqs))
			return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
	if L == 1 and reqs < 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	if L == 8 and reqs < 16 and OKC_PLAIN8:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if L == 8 and reqs >= 16 and OKC_PLAIN8:
		n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if reqs >= 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	cs = 16
	limit = 2 * sms if L == 1 else sms
	if L == 8 and target == sms:
		limit = (sms * 15) // 16
	while cs > 4 and reqs * cs > limit:
		cs //= 2
	ncl = 1
	while cs * ncl > tiles and ncl > 1:
		ncl -= 1
	while cs * ncl > tiles and cs > 4:
		cs //= 2
	if cs * ncl > tiles or cs < 4:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
	return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))


_CL7 = {}


def _cluster_bufs7(n_ctas, L, device):
	"""sm_80 emulation buffers for the cluster path (unused on sm_90 beyond a"""
	key = str(device)
	need = n_ctas * (L * 16 * 64 + 1024)
	cur = _CL7.get(key)
	if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
		cur = tuple(_guarded(t) for t in (
			torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
			torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)))
		_CL7[key] = cur
	return cur


# Routed-experts kernel for T > 32: copied from our muse_moe_w4a16 entry (same author), own extension.
_MOE = None


_MOE_TINY = None
_MOE_TINY2 = None
_MOE_MID = None
MOE_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
MOE_TINY_DEFINES = ()
MOE_TINY_MAX_M = 4
MOE_TINY2_DEFINES = ()
MOE_TINY2_MAX_M = 8
MOE_MID_DEFINES = ()
MOE_MID_MAX_M = 16


_MA_PRMT_SCALES = True
_MA_SFX_IF_PRMT = ("-DOKC_PRMTSC=1",)


def _ma_scales_prmt_exact(*sfs):
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8)
		if bool(((b < 0x08) | (b > 0x7E)).any()):
			return False
	return True


MOE_HAS_PDL = True


_MA_SFX = ()


_MA_EXTS = {}
_MA_ALT_SRCS = {}
_MA_MAIN_NS = 3
_MA_PDL = False




def _moe_build(defines):
	"""Their own extension builder (lifted verbatim as _ma_ext: flags, DQ7 define, module name), called with the
    build's defines + the weights' suffix, exactly as their kernel_fn calls _ext."""
	ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))
	if MOE_HAS_PDL:
		ext.okc_set_pdl(0)
	return ext


def _moe(M=None):
	"""Their kernel, in the build their kernel_fn would pick for this token count."""
	global _MOE, _MOE_TINY, _MOE_TINY2, _MOE_MID
	if M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:
		if _MOE_TINY is None:
			_MOE_TINY = _moe_build(MOE_TINY_DEFINES)
		return _MOE_TINY
	if M is not None and _moe_tiny2_ok() and M <= MOE_TINY2_MAX_M:
		if _MOE_TINY2 is None:
			_MOE_TINY2 = _moe_build(MOE_TINY2_DEFINES)
		return _MOE_TINY2
	if M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:
		if _MOE_MID is None:
			_MOE_MID = _moe_build(MOE_MID_DEFINES)
		return _MOE_MID
	if _MOE is None:
		_MOE = _moe_build(_main_defines(_MA_SFX) if "_main_defines" in globals() else MOE_DEFINES)
	return _MOE


def _moe_mid():
	global _MOE_MID
	if MOE_MID_DEFINES and _MOE_MID is None:
		_MOE_MID = _moe_build(MOE_MID_DEFINES)
	return _MOE_MID


def _moe_tiny2_ok():
	"""Their kernel_fn's rule: the TINY2 build only with the PRMT scale decode when it is a WGS build."""
	return bool(MOE_TINY2_DEFINES) and (bool(_MA_SFX) or "-DOKC_WGS=1" not in tuple(MOE_TINY2_DEFINES))


def _moe_tiny2():
	global _MOE_TINY2
	if _moe_tiny2_ok() and _MOE_TINY2 is None:
		_MOE_TINY2 = _moe_build(MOE_TINY2_DEFINES)
	return _MOE_TINY2


def _moe_tiny():
	global _MOE_TINY
	if MOE_TINY_DEFINES and _MOE_TINY is None:
		_MOE_TINY = _moe_build(MOE_TINY_DEFINES)
	return _MOE_TINY


_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


DQ7 = True


def _stored_pos():
	pos = {}
	for R in range(4):
		for up in range(2):
			outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
			for b, o in outb.items():
				if DQ7:
					d = (0, 28, 22, 18 if b == 2 else 26)[R]
				elif R == 0:
					d = 0
				elif R == 1:
					d = 6
				elif R == 2:
					d = 10
				else:
					d = 4 if b == 0 else 28
				pos[(R, up, b)] = (o + d) % 32
	assert sorted(pos.values()) == list(range(32))
	return pos


_POS = _stored_pos()


def _pack_codes(codes, rows):
	"""codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words"""
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
	n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
	word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
	for Rg, (h, j0) in enumerate(_REG_HJ):
		for up in range(2):
			code = n[..., h, j0 + up]
			for b in range(4):
				word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)


def _pack_scales(sf, rows):
	"""sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
	s = sf.view(torch.uint8).index_select(0, rows)
	R = s.shape[0]
	nb = R // 16
	s = s.view(nb, 2, 8, 8, 8, 4)
	s = s.permute(0, 3, 2, 5, 4, 1)
	return s.contiguous().view(-1)


def _fat_order(codes, scales):
	"""Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:"""
	nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
	c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
	c = c.view(torch.uint8).view(nub, 16, 32768)
	s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
	return torch.cat([c, s], dim=2).contiguous().view(-1)


def _unit_order(codes, scales):
	"""Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""
	nblk = codes.numel() // (8 * 8 * 32 * 4)
	c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
	s = scales.contiguous().view(nblk, 4096)
	return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
	"""Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):"""
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
	n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
	word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
	for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
		for up in range(2):
			code = n[..., h, q, up]
			for b in range(4):
				word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)


def _wgs_copy(codes, sf, rows):
	"""WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q"""
	wn = _pack_codes_nat(codes, rows)
	R = rows.numel()
	nb, nub = R // 16, R // 256
	w = wn.view(nb, 8, 8, 8, 4, 4)
	w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32)
	w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows)
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
	s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
	return torch.cat([cb, s], dim=3).contiguous().view(-1)


MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
	"-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")


def _main_defines(sfx):
	if not sfx and "-DOKC_WGS=1" in tuple(MOE_DEFINES):
		return MAIN_FALLBACK_DEFINES
	return MOE_DEFINES


def _wgs_on():
	return any("-DOKC_WGS=1" in tuple(d) for d in (MOE_DEFINES, MOE_TINY_DEFINES, MOE_TINY2_DEFINES, MOE_MID_DEFINES))


# The CUDA template strings and their generators below are kept verbatim.
bfp__SK2_DELAY = int(os.environ.get("SK2_DELAY_ESC", "0"))



















bfp_w_rows = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
bfp_COMPRESS = {"qkv_gate", "o", "pooler", "unpooler"}



bfp_TMA_CONFIGS = {
	("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
	("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
	("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
	("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
	("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
	}
bfp_USE_WGM = True
bfp_WGM_SM80_TEST = False


def bfp__tma_nstage(nw, comp, sm90, ks, hl=False):
	chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
	budget = (112 if sm90 else 40) * 1024
	return max(2, min(8, budget // (nw * chunk)))


bfp_TMA_TU = {}


bfp_TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
	("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
	("o", 32): (4, 16, 1, 4)}


def bfp__tma_cfg_items():
	items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(bfp_TMA_CONFIGS.items())]
	items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(bfp_TMA_ALT.items())]
	return items




bfp_GEMM_CONFIGS = {
	("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
	("router", 64): (2, 32, 8),
	("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
	("router", 128): (2, 32, 6),
	("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
	("router", 256): (2, 32, 4),
	}


bfp_DIAG_LAYERS = ()
bfp_GEMM_DIAG = False


def bfp_swizzle_tiles(w, bm):
	"""W [N, K] -> [N/bm][K/64][bm rows x 128 B] with the 128B swizzle (16-byte chunk c of row r at c ^ (r % 8))."""
	n, k = w.shape
	t = w.view(n // bm, bm, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(bm, device=w.device).view(bm, 1)
	p = torch.arange(8, device=w.device).view(1, 8)
	src_c = (p ^ (r % 8)).view(1, 1, bm, 8, 1).expand(t.shape[0], t.shape[1], bm, 8, 8)
	return torch.gather(t, 3, src_c).contiguous()





bfp_GQ_CONFIGS = {
	("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 7),
	}
bfp_USE_GQ = True




def bfp__gq_bn(m):
	return 64 if m <= 64 else 128 if m <= 128 else 256


def bfp__run_gq(x, layer, m, n, k, state):
	nwg, cl, ns = bfp_GQ_CONFIGS[(layer, bfp__gq_bn(m))]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	bfp__get_ext().gq(state["raw"][layer], x, out, m, n, k, bfp__gq_bn(m), nwg, cl, ns)
	return out


bfp_WIDE_CONFIGS = {
	("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
	("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
	("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
	("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
	}


def bfp__wide_key(m):
	return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)






def bfp_pack_fragments(w: torch.Tensor) -> torch.Tensor:
	"""W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8] in mma.m16n8k16 A-fragment order."""
	n, k = w.shape
	t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
	t = t.permute(0, 3, 2, 5, 4, 1, 6)
	return t.contiguous().view(n // 16, k // 16, 32, 8)


def bfp_pack_compressed(w: torch.Tensor):
	"""Lossless 12-bit packing of BF16 W [N, K].  Returns None if the matrix doesn't suit it."""
	n, k = w.shape
	if n % 16 or k % 64:
		return None
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	hi = bits >> 8
	e71 = hi & 0x7F
	hist = torch.bincount(e71.flatten(), minlength=128)
	win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
	base = int(win.argmax())
	o = (e71 - base).clamp(0, 7)
	code = ((hi >> 7) << 3) | o
	dec_hi = ((hi >> 7) << 7) | (base + o)
	dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
	esc = (e71 < base) | (e71 > base + 7)
	n_esc = int(esc.sum())
	if n_esc > n * k // 200:
		return None
	rows, cols = esc.nonzero(as_tuple=True)
	wtrue = w[rows, cols].float()
	wdec = dec[rows, cols].float()
	delta = wtrue - wdec
	if not bool(((wdec + delta) == wtrue).all()):
		return None
	lo_f = bfp_pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
	cd_f = bfp_pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
	nrg, S = n // 16, k // 16
	lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
	cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
	lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
	cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))
	cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
	packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
	order = torch.argsort(rows * k + cols)
	rows, cols, delta = rows[order], cols[order], delta[order]
	rg_idx = rows // 16
	poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
	poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
	return {
		"packed": packed,
		"base4": base * 0x01010101,
		"poff": poff,
		"pk": cols.to(torch.int32).contiguous(),
		"pr": (rows % 16).to(torch.int32).contiguous(),
		"pd": delta.to(torch.float32).contiguous(),
		"n_esc": n_esc,
		}


def bfp_build_patch_table(c, n_cfg, k, splits, rg):
	"""Per-CTA exact-correction table for a (splits, RG) decomposition over the first n_cfg rows:"""
	dev = c["pk"].device
	rows_cta = rg * 16
	nrb = n_cfg // rows_cta
	nunits = k // 64
	poff = c["poff"].long()
	nrg_all = poff.numel() - 1
	rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
	rows = rgi * 16 + c["pr"].long()
	cols = c["pk"].long()
	keep = rows < n_cfg
	rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
	unit = cols // 64
	spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
	k_start = (spl * nunits // splits) * 64
	cta = spl * nrb + rows // rows_cta
	ncta = nrb * splits
	counts = torch.bincount(cta, minlength=ncta)
	pmax = int(counts.max().item()) + 1 if rows.numel() else 1
	pmax += pmax % 2
	order = torch.argsort(cta, stable=True)
	cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
	start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
	start[1:] = torch.cumsum(counts, 0)
	slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
	tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
	tab[:, 0, 0] = counts.to(torch.int32)
	tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
	tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
	return tab.contiguous(), pmax


def bfp_build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
	"""Per-CTA contiguous weight stream for a (splits, RG, WS, KS) decomposition of the first n_cfg rows."""
	dev = src.device
	nw = rg * wsn
	nrb = (n_cfg // 16) // rg
	ar = lambda n: torch.arange(n, device=dev)
	if wsn == 1:
		s_all = (k // 16) // ks
		rb = ar(nrb).view(-1, 1, 1, 1)
		st = ar(s_all).view(1, -1, 1, 1)
		w = ar(nw).view(1, 1, -1, 1)
		rg_idx = rb * rg + w
		if comp:
			u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
			return src[rg_idx, u_idx].contiguous()
		s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
		return src[rg_idx, s_idx].contiguous()
	kc = k // splits
	ns = kc // (16 * wsn)
	nst = ns // ks
	sp = ar(splits).view(-1, 1, 1, 1, 1)
	rb = ar(nrb).view(1, -1, 1, 1, 1)
	st = ar(nst).view(1, 1, -1, 1, 1)
	w = ar(nw).view(1, 1, 1, -1, 1)
	rg_idx = rb * rg + w % rg
	if comp:
		ku = ar(ks // 4).view(1, 1, 1, 1, -1)
		u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
		out = src[rg_idx, u_idx]
	else:
		j = ar(ks).view(1, 1, 1, 1, -1)
		s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
		out = src[rg_idx, s_idx]
	return out.contiguous()


bfp_SK2_CONFIGS = [
	('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
	('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
	('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1),
	('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
	('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
	('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
	('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1),
	('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1),
	('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
	]
bfp_SK2_PICK = {
	('o', 8): 'o8h_r88',
	('o', 16): 'o8h_r88',
	('o', 32): 'o32h_r100',
	('pooler', 8): 'pooler8h_r72',
	('pooler', 16): 'pooler',
	('pooler', 32): 'pooler32_r144',
	('qkv_gate', 8): 'qkv8_r176',
	('qkv_gate', 16): 'qkv16_r176',
	('qkv_gate', 32): 'qkv32_r208',
	('router', 8): 'router',
	('router', 16): 'router',
	('router', 32): 'router',
	('unpooler', 8): 'slice8_r192',
	('unpooler', 16): 'unpooler16h_r100',
	('unpooler', 32): 'unpooler32_r144',
	}
bfp_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
bfp_USE_SK2 = True
bfp_WIDE_BF16 = False


def bfp__sk2_name(layer, m):
	return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]


def bfp__sk2_tokr(m):
	return 8 if m <= 8 else 16 if m <= 16 else 32


def bfp__sk2_geom(cfg, tokr):
	name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
	hl = layer == "router"
	tu = 2048 if hl else 768
	ups = WSK * UPW
	wby = NWR * WSK * UPW * NT * tu
	xby = ups * tokr * 128
	sst = (xby + wby + 1023) // 1024 * 1024
	nst = -(-(bfp_SK2_K[layer] // (ups * 64)) // CL)
	mt = 2 if tokr == 32 else 1
	toks = 16 * mt
	cp = R + 1
	nesc = 4 if not hl else 1
	rp = R + ((40 - (R % 32)) % 32)
	extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
		+ 64 * 8 + 128)
	cap = 200
	tail = name.rsplit("_r", 1)
	if len(tail) == 2 and tail[1].isdigit():
		cap = int(tail[1])
	ring = min(cap * 1024, 232448 - extra)
	nstage = max(2, min(16, nst, ring // sst))
	return hl, nstage




def bfp_sk2_tileunits(w):
	"""W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each"""
	n, k = w.shape
	t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
	return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def bfp_sk2_compress(w):
	"""Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,"""
	n, k = w.shape
	tu = bfp_sk2_tileunits(w)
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
	codes = torch.cat([w0, w1], dim=-1)
	packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
	idx = esc.nonzero()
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


def bfp_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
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


def bfp_sk2_table(comp, n_cfg, R):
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
	order = torch.argsort(cta.long() * 65536 + cols.long())
	cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
	start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
	start[1:] = torch.cumsum(counts, 0)
	slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
	tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
	tab[:, 0, 0] = counts.to(torch.int32)
	tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
	tab[cta, slot, 1] = delta.view(torch.int32)
	return tab.contiguous(), pmax


def bfp_sk2_prepare(weights, state):
	state["sk2"] = {}
	if not (bfp_USE_SK2 and state["sm90"]):
		return
	dev = weights["o"].device
	shared = {}
	for ci, cfg in enumerate(bfp_SK2_CONFIGS):
		name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
		w = weights[layer]
		if layer == "router":
			hi = w.to(torch.bfloat16)
			lo = (w - hi.float()).to(torch.bfloat16)
			T, U = w.shape[0] // 8, w.shape[1] // 64
			tub = torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
				bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
			stream = bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
			tab, pmax, b4 = state["dummy"], 0, 0
		else:
			comp = state.setdefault("sk2_comp", {}).get(layer)
			if comp is None:
				comp = bfp_sk2_compress(w.contiguous())
				state["sk2_comp"][layer] = comp
			if comp is None:
				continue
			lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
			if lkey not in shared:
				shared[lkey] = (bfp_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(bfp_sk2_table(comp, n_rows, R))
			stream, tab, pmax = shared[lkey]
			b4 = comp["base4"]
		state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
	state.pop("sk2_comp", None)


def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
	name = bfp__sk2_name(layer, m)
	ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	ext = bfp__get_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
	return out


def bfp_fused_pooler_router(x, state):
	"""Pooler and router of one decode step in ONE launch (m <= 32, sm_90): x [m, 8192] bf16 ->"""
	m = x.shape[0]
	assert m <= 32 and state.get("sm90") and "pooler" in state["sk2"] and "router" in state["sk2"]
	ci, stream, tab, pmax, b4, n_rows = state["sk2"]["pooler"]
	rstream = state["sk2"]["router"][1]
	if "fused_part" not in state:
		state["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=x.device)
		state["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=x.device)
	out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
	outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	ext = bfp__get_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state["fused_part"], state["fused_cnt"], m, bfp__sk2_tokr(m))
	return out, outr


bfp_SK2_PDL = 0


def bfp__mt_key(m):
	return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8


def bfp_prepare(weights):
	ext = bfp__get_ext()
	dev = weights["qkv_gate"].device
	sm90_ = torch.cuda.get_device_capability()[0] >= 9
	old_paths = not (sm90_ and bfp_USE_SK2)
	state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
	state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
	ws_floats = 0
	for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
		mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
		ws_floats = max(ws_floats, splits * mmax * bfp_w_rows[lname])
	for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
		ws_floats = max(ws_floats, splits * mm * bfp_w_rows[lname])
	state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
	gemm_floats = 0
	for (lname, bn), (nwg, splits, stages) in bfp_GEMM_CONFIGS.items():
		gemm_floats = max(gemm_floats, (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
	for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
		gemm_floats = max(gemm_floats, nz * (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
	state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
	if bfp_GEMM_DIAG:
		state["ws_shared_diag"] = torch.empty(4 * 1024 * 1024, dtype=torch.float32, device=dev)
	for name, w in weights.items():
		if name == "router":
			hi = w.to(torch.bfloat16)
			lo = (w - hi.float()).to(torch.bfloat16)
			state["router_hi_t"] = hi.t().contiguous()
			state["router_lo_t"] = lo.t().contiguous()
			state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()
			src = torch.stack([bfp_pack_fragments(hi), bfp_pack_fragments(lo)], dim=2).contiguous()
			comp, kk = False, w.shape[1]
			c = None
			nrg_r = w.shape[0] // 16
			u_all = w.shape[1] // 64
			t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
			nwg_r = bfp_WIDE_CONFIGS[("router", 128, 1)][0]
			t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
			state["streams"][("router", 0, 4 * nwg_r, 1, 4, w.shape[0])] = t
			for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
				if lname == "router":
					state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
		else:
			w = w.contiguous()
			state["raw"][name] = w
			c = bfp_pack_compressed(w) if name in bfp_COMPRESS else None
			if c is not None:
				src, comp = c["packed"].transpose(0, 1).contiguous(), True
				state["base4"][name] = c["base4"]
				del c["packed"]
			else:
				src, comp = bfp_pack_fragments(w), False
			kk = w.shape[1]
		n = w.shape[0]
		state["comp"][name] = comp
		for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
			if lname != name or not old_paths:
				continue
			n_cfg = 1024 if (name == "unpooler" and mtk <= 1) else n
			key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
			if key not in state["streams"]:
				state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
			ckey = (name, splits, rgc, wsn, ks, n_cfg)
			if ckey not in state["cnt"]:
				state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
			if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
				state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
		if comp and old_paths:
			for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
				if lname != name:
					continue
				n_cfg = 1024 if (name == "unpooler" and mm <= 8) else n
				key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
				if key not in state["streams"]:
					state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
				ckey = (name, splits, rgc, wsn, ks, n_cfg)
				if ckey not in state["cnt"]:
					state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
				if (name, splits, rgc, n_cfg) not in state["tabs"]:
					state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
		for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
			if lname != name or not comp:
				continue
			rgc = 4 * nwg
			key = (name, 0, rgc, 1, 4, n)
			if key not in state["streams"]:
				state["streams"][key] = bfp_build_stream(src, comp, n, kk, splits, rgc, 1, 4)
			if (name, splits, rgc, n) not in state["tabs"]:
				state["tabs"][(name, splits, rgc, n)] = bfp_build_patch_table(c, n, kk, splits, rgc)
			state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
		del src
		state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
	state["sm90"] = sm90_
	state["old_paths"] = old_paths
	bfp_sk2_prepare(weights, state)
	if bfp_GEMM_DIAG and state["sm90"]:
		state["wtile"], state["diag_cnt"] = {}, {}
		for layer in bfp_DIAG_LAYERS:
			state["wtile"][layer] = bfp_swizzle_tiles(state["raw"][layer], 128)
			for a_s in (0, 1):
				for sp_ in sorted({bfp_GEMM_CONFIGS[(layer, 128)][1], bfp_GEMM_CONFIGS[(layer, 256)][1], 1}):
					state["diag_cnt"][(layer, a_s, sp_)] = torch.zeros(bfp_w_rows[layer] // 16, dtype=torch.int32, device=dev)
	bfp__selftest(weights, state)
	bfp__autotune(weights, state)
	torch.cuda.empty_cache()
	return state


bfp_ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
bfp_WIDE_SM80_TEST = False
bfp_ROUTE_ROUTER = [(32, "skinny"), (256, "wide")]


def bfp__route(layer, m, sm90):
	for mmax, r in (bfp_ROUTE_ROUTER if layer == "router" else bfp_ROUTE_BF16):
		if m <= mmax:
			if r == "gemm" and not sm90:
				return "torch"
			if r == "wide" and not (sm90 or bfp_WIDE_SM80_TEST):
				return "torch"
			return r
	return "torch"


def bfp__route_key(layer, m, route):
	if route == "sk2":
		return (layer, route, bfp__sk2_name(layer, m), bfp__sk2_tokr(m))
	if route == "skinny":
		return (layer, route, bfp__mt_key(m))
	if route == "wide":
		return (layer, route) + bfp__wide_key(m)
	return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)


bfp_SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)


def bfp__selftest(weights, state):
	"""Run every custom path once on a random input against an FP64 reference; disable (-> cuBLAS) any path that"""
	state["disabled"] = set()
	g = torch.Generator(device=weights["o"].device)
	g.manual_seed(1234)
	for layer, w in weights.items():
		n, k = w.shape
		for m in bfp_SELFTEST_M:
			nn = 1024 if (layer == "unpooler" and m <= 8) else n
			x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
			ref = x.double() @ w[:nn].double().T
			if layer != "router":
				ref = ref.to(torch.bfloat16).double()
			tol = 2e-5 if layer == "router" else 5e-3
			for ch in bfp__candidates(layer, m, state):
				if ch[0] == "torch":
					continue
				key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
					else bfp__route_key(layer, m, ch[0]))
				try:
					out = bfp__run(ch, x, layer, m, nn, k, state).double()
					torch.cuda.synchronize()
					err = ((out - ref).norm() / ref.norm()).item()
				except RuntimeError:
					err = float("inf")
				if not err < tol:
					state["disabled"].add(key)


def bfp__run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
	splits, rg, wsn, ks = cfg
	mtk = bfp__mt_key(m)
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
	cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
	fn = bfp__get_ext().skinny_tma_a
	if state["comp"][layer]:
		tab, pmax = state["tabs"][(layer, splits, rg, n)]
		fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
			max(mtk, 1), rg, wsn, 1, bfp_w_rows[layer] // 16, ks, dg)
	else:
		fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
			max(mtk, 1), rg, wsn, 0, bfp_w_rows[layer] // 16, ks, dg)
	return out


def bfp__run_wide(x, layer, m, n, k, state):
	tok, nz = bfp__wide_key(m)
	nwg, splits, _ = bfp_WIDE_CONFIGS[(layer, tok, nz)]
	rgc = 4 * nwg
	if layer == "router":
		out = torch.empty((m, n), dtype=torch.float32, device=x.device)
		tab, pmax, b4 = state["dummy"], 0, 0
	else:
		out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
		(tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
	bfp__get_ext().wide(state["streams"][(layer, 0, rgc, 1, 4, n)], x, out, state["mid_ws_shared"],
		state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
	return out


def bfp__run_gemm(x, layer, m, n, k, state):
	bn = 64 if m <= 64 else 128 if m <= 128 else 256
	nwg, splits, _ = bfp_GEMM_CONFIGS[(layer, bn)]
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	w = state["router_cat"] if layer == "router" else state["raw"][layer]
	bfp__get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
		splits, nwg, bn, 0)
	return out


def bfp__run_torch(x, layer, m, n, k, state):
	if layer == "router":
		acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
		acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
		return acc
	return F.linear(x, state["raw"][layer][:n])


def bfp__run(choice, x, layer, m, n, k, state):
	kind = choice[0]
	if kind == "skinny":
		return bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
	if kind == "wide":
		return bfp__run_wide(x, layer, m, n, k, state)
	if kind == "sk2":
		return bfp__run_sk2(x, layer, m, n, k, state)
	if kind == "gemm":
		return bfp__run_gemm(x, layer, m, n, k, state)
	if kind == "gq":
		return bfp__run_gq(x, layer, m, n, k, state)
	return bfp__run_torch(x, layer, m, n, k, state)


def bfp__static_choice(layer, m, state):
	route = bfp__route(layer, m, state["sm90"])
	if not state.get("old_paths", True):
		if route == "skinny":
			route = "sk2" if (bfp__sk2_name(layer, m) in state.get("sk2", {})
				and bfp__route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
		elif route == "wide" and layer != "router" and not bfp_WIDE_BF16:
			route = "torch"
	if route != "torch" and bfp__route_key(layer, m, route) in state.get("disabled", ()):
		route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
			and bfp__route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
	if route == "skinny":
		mtk = bfp__mt_key(m)
		return ("skinny", bfp_TMA_CONFIGS[(layer, mtk)], (layer, mtk))
	return (route,)


def bfp__candidates(layer, m, state):
	"""Implementations worth timing for (layer, m): the static choice, alternative skinny configs, cuBLAS."""
	c = [bfp__static_choice(layer, m, state)]
	if c[0][0] == "skinny" and (layer, m) in bfp_TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
		c.append(("skinny", bfp_TMA_ALT[(layer, m)], ("alt", layer, m)))
	if (c[0][0] == "wide" and layer == "router" and state["sm90"]
		and bfp__route_key(layer, m, "gemm") not in state["disabled"]):
		c.append(("gemm",))
	if (m <= 32 and c[0][0] != "sk2" and bfp__sk2_name(layer, m) in state.get("sk2", {})
		and bfp__route_key(layer, m, "sk2") not in state["disabled"]):
		c.insert(0, ("sk2",))
	if (bfp_USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, bfp__gq_bn(m)) in bfp_GQ_CONFIGS
		and bfp__route_key(layer, m, "gq") not in state["disabled"]):
		c.insert(0, ("gq",))
	if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
		c.append(("torch",))
	return c


bfp_AUTOTUNE = True
bfp_TUNE_M = (1, 16, 32, 8, 128, 256)


def bfp__autotune(weights, state):
	"""Time each candidate as a CUDA graph replay from a cold L2 (a read sweep larger than L2 before every replay,"""
	state["choice"] = {}
	if not bfp_AUTOTUNE:
		return
	dev = weights["o"].device
	flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
	sink = torch.empty(1024, dtype=torch.float32, device=dev)
	g = torch.Generator(device=dev)
	g.manual_seed(4321)
	reps = 24
	for m in bfp_TUNE_M:
		for layer, w in weights.items():
			n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
			k = w.shape[1]
			cands = bfp__candidates(layer, m, state)
			if len(cands) < 2:
				continue
			x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
			graphs = []
			for ch in cands:
				bfp__run(ch, x, layer, m, n, k, state)
				torch.cuda.synchronize()
				gr = torch.cuda.CUDAGraph()
				with torch.cuda.graph(gr):
					bfp__run(ch, x, layer, m, n, k, state)
				graphs.append(gr)
			evs = []
			for r in range(reps):
				order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
				for i in order:
					torch.sum(flush, dim=0, out=sink)
					e0 = torch.cuda.Event(enable_timing=True)
					e1 = torch.cuda.Event(enable_timing=True)
					e0.record()
					graphs[i].replay()
					e1.record()
					evs.append((i, e0, e1))
			torch.cuda.synchronize()
			per = [[] for _ in cands]
			for i, e0, e1 in evs:
				per[i].append(e0.elapsed_time(e1))
			med = [sorted(v)[len(v) // 2] for v in per]
			best = min(range(len(cands)), key=lambda i: med[i])
			state["choice"][(layer, m)] = cands[best]
			state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
			del graphs
	del flush
	torch.cuda.synchronize()


def bfp__nearby_choice(layer, m, state):
	"""An untuned m takes the choice tuned for the scored m of its bucket (1 | 2-8 | 9-16 | 17-32 | 33-128 |"""
	tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
	if not tm:
		return None
	ch = state.get("choice", {}).get((layer, tm))
	if ch is None:
		return None
	if ch[0] == "gq" and (layer, bfp__gq_bn(m)) not in bfp_GQ_CONFIGS:
		return None
	return ch


def bfp_kernel_fn(data, state):
	x = data["x"]
	cfg = data["config"]
	layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
	choice = state.get("choice", {}).get((layer, m)) or bfp__nearby_choice(layer, m, state) or bfp__static_choice(layer, m, state)
	out = bfp__run(choice, x, layer, m, n, k, state)
	if bfp_GEMM_DIAG:
		bfp__diag(x, layer, m, n, k, state, choice)
	return out


def bfp__diag(x, layer, m, n, k, state, choice):
	"""Extra kernels for the judge's per-kernel profile (outputs discarded)."""
	if choice[0] == "skinny" and m == 1 and layer in ("o", "unpooler") and state["comp"][layer]:
		for dg in (1, 2, 3):
			bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2], dg)


def _bfp_prepare(weights, st):
	"""Their prepare() on the five dense matrices, guarded: any failure just disables the backend."""
	st["bfp"] = None
	try:
		w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
		st["bfp"] = bfp_prepare(w5)
	except Exception as ex:
		print("bfp disabled:", repr(ex)[:160], flush=True)


_BFP_LAYER = {"qkv": "qkv_gate", "o": "o", "un": "unpooler", "pool": "pooler", "router": "router"}


BFP_PDL_N = 2
BFP_PDL_O8 = 3
_O8_PRE = [0]


def _bfp_pdl(T):
	"""Their launchers read SK2_PDL (bfp_SK2_PDL once inlined) at every launch: same T rule as this file's glue."""
	global bfp_SK2_PDL
	bfp_SK2_PDL = BFP_PDL_N if _pdl(T) else 0


def _bfp_gemm(st, name, x, m, n, k):
	global bfp_SK2_PDL
	_bfp_pdl(m)
	if name == "o":
		pre, _O8_PRE[0] = _O8_PRE[0], 0
		if pre and m == 8 and _BFD is not None and x.is_contiguous() and _BFD.supports("o", 8):
			return _BFD.gemm("o", x, 8, _pdl(8))
		if pre and m == 8 and bfp_SK2_PDL:
			bfp_SK2_PDL = pre
	return bfp_kernel_fn({"x": x, "config": {"layer": _BFP_LAYER[name], "m": m, "n": n, "k": k}}, st["bfp"])


_MA_MMAX = 384
_MA_EMAX = _MA_MMAX * 8


WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)


def _ma_make_scratch(dev):
	return [torch.zeros(8 + 1024 + _MA_EMAX, dtype=torch.int32, device=dev),
		torch.zeros(_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
		torch.zeros((_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]

SCRATCH_GUARD = 1 << 16
SCRATCH_SENTINEL = 0x5EADBEEF


def _ma_prepare(weights, st):
	dev = weights["w13"].device
	I = H = 4096
	rb = torch.arange(I // 8, device=dev)
	g = torch.arange(8, device=dev)
	rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
	rowsB = torch.arange(H, device=dev)
	wA, sA, wB, sB = [], [], [], []
	for e in range(32):
		wA.append(_pack_codes(weights["w13"][e].view(torch.uint8), rowsA))
		sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
		wB.append(_pack_codes(weights["w2"][e].view(torch.uint8), rowsB))
		sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
	lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
		* 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
	lut = (lut | (lut << 16)).to(torch.int32)
	st["ma_w"] = [torch.cat(wA), torch.cat(sA), weights["w13_gs"].float().contiguous(),
		torch.cat(wB), torch.cat(sB), weights["w2_gs"].float().contiguous(),
		lut.contiguous(), weights["post_expert_norm"].contiguous(),
		torch.cat([_fat_order(x, y) for x, y in zip(wA, sA)]),
		torch.cat([_fat_order(x, y) for x, y in zip(wB, sB)]),
		torch.cat([_unit_order(x, y) for x, y in zip(wA, sA)]),
		torch.cat([_unit_order(x, y) for x, y in zip(wB, sB)])]
	if "_wgs_on" in globals() and _wgs_on():
		st["ma_w"].append(torch.cat([_wgs_copy(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e], rowsA)
			for e in range(32)]))
		st["ma_w"].append(torch.cat([_wgs_copy(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e], rowsB)
			for e in range(32)]))
	st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]


def _to_i32(x64):
	x64 = x64 & 0xFFFFFFFF
	return (x64 - (x64 >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def _repack_q(wp, interleave):
	"""wp uint8 [E, R, 2048] (low nibble = even k) -> int32 [E, R/16, 64, 32, 4] mma-fragment words."""
	E, R, _ = wp.shape
	if interleave:
		wp = wp.view(E, 2, R // 32, 16, 2048).transpose(1, 2).reshape(E, R, 2048)
	x = wp.view(E, R // 16, 16, 256, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
	B3 = x[..., :8, :4]
	B2 = x[..., 8:, :4]
	B1 = x[..., :8, 4:]
	B0 = x[..., 8:, 4:]
	w = ((B0 & 15) | ((B1 & 15) << 4) | ((B2 & 15) << 8) | ((B3 & 15) << 12)
		| ((B0 >> 4) << 16) | ((B1 >> 4) << 20) | ((B2 >> 4) << 24) | ((B3 >> 4) << 28))
	w = _to_i32(w).reshape(E, R // 16, 64, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
	return w


def _repack_s(sf, interleave):
	"""sf uint8 [E, R, 256] -> uint8 [E, R/16, 64, 8, 8]: (g, [rows g kb0..3, rows g+8 kb0..3])."""
	E, R, _ = sf.shape
	if interleave:
		sf = sf.view(E, 2, R // 32, 16, 256).transpose(1, 2).reshape(E, R, 256)
	x = sf.view(E, R // 16, 16, 64, 4).permute(0, 1, 3, 2, 4)
	return torch.cat([x[:, :, :, :8, :], x[:, :, :, 8:, :]], dim=-1).contiguous()








def dense_ng(x, gate, w, T, state=None):
	N, K = w.shape
	if T > 32 or (state is not None and state.get("mm_pick", {}).get((T, "o"), False)):
		xn = torch.empty((T, K), device=x.device, dtype=torch.bfloat16)
		_normgate[(T,)](x, gate, xn, num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
		return dense(xn, w, T, state, "o")
	BN, BK = 64, 128
	BT = 16 if T <= 16 else 32
	S = 1
	P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
	grid = (N // BN, S, triton.cdiv(T, BT))
	_gemm_splitk_ng[grid](x, gate, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return P, S


TUNED_T = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _bucket(T):
	"""The tuned token count whose choices apply to T (the next one at or above it)."""
	for t in TUNED_T:
		if T <= t:
			return t
	return TUNED_T[-1]


BFP_MAX_T = 32


def dense(x, w, T, state=None, name=None):
	"""Returns (partials [S, T, N] fp32, S). The tuner picks cuBLAS or the split-K Triton kernel per"""
	N, K = w.shape
	pick = state.get("mm_pick", {}).get((T, name), False) if state is not None else False
	if pick == "bfp" and T <= BFP_MAX_T and name in _BFP_LAYER and state.get("bfp") is not None:
		return _bfp_gemm(state, name, x, T, N, K).view(1, T, N), 1
	if pick is True or pick == "bfp":
		out = torch.mm(x, w.t(), out_dtype=torch.float32)
		return out.view(1, T, N), 1
	if T > 32:
		out = torch.mm(x, w.t(), out_dtype=torch.float32)
		return out.view(1, T, N), 1
	BN, BK = 64, 128
	BT = 16 if T <= 16 else 32
	tiles = (N // BN) * triton.cdiv(T, BT)
	S = 1
	while tiles * S * 2 <= 600 and K // (S * 2) >= 2 * BK:
		S *= 2
	P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
	grid = (N // BN, S, triton.cdiv(T, BT))
	_gemm_splitk[grid](x, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return P, S



































def _marlin_bank(weights):
	"""The local experts in Marlin's layout (SGLang's own loader step), as baseline.py builds them."""
	from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
	from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
	device = weights["w13"].device
	layer = types.SimpleNamespace(
		quant_config=types.SimpleNamespace(group_size=16),
		moe_runner_config=types.SimpleNamespace(is_gated=True),
		intermediate_size_per_partition=weights["w13"].shape[1] // 2,
		params_dtype=torch.bfloat16,
		w13_weight=weights["w13"].contiguous().clone(),
		w2_weight=weights["w2"].contiguous().clone(),
		w13_weight_scale=weights["w13_sf"].contiguous().clone(),
		w2_weight_scale=weights["w2_sf"].contiguous().clone(),
		w13_weight_scale_2=weights["w13_gs"].contiguous().clone(),
		w2_weight_scale_2=weights["w2_gs"].contiguous().clone(),
		)
	prepare_moe_nvfp4_layer_for_marlin(layer)
	expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
	expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
	return {
		"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
		"w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
		"expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
		"workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
		}


def _marlin_experts(x, topk_weights, topk_ids, state):
	"""MuseSpark1xFp4Experts._marlin_expert_outputs + post-expert-norm finalize (as baseline.py)."""
	from sgl_kernel.scalar_type import scalar_types
	from sglang.kernels.ops.activation.activation import silu_and_mul
	from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
	from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
	bank = state["bank"]
	num_tokens, size_k = x.shape
	size_n = bank["size_n"]
	gemm1_n = 2 * size_n
	local_ids = topk_ids
	mc = state.get("marlin_cfg", {})
	cfgm = mc.get(num_tokens, mc.get(_bucket(num_tokens)))
	if cfgm is None:
		for block_size_m in (8, 16, 32, 48, 64):
			if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
				break
		atomic = False
	else:
		block_size_m, atomic = cfgm
	sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
	cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
	cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
	cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
	cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
	common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
		b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=atomic,
		use_fp32_reduce=True, is_zp_float=False)
	ws = bank["workspace"]
	cache1 = moe_wna16_marlin_gemm(
		x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
		size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
	silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
	y = moe_wna16_marlin_gemm(
		cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
		sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
		size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
	m = torch.empty((num_tokens, size_k), device=x.device, dtype=x.dtype)
	_pexp_norm_sum[(num_tokens,)](y, state["g_postexp"], topk_weights, m, local_ids, TOPK=TOP_K,
		H=size_k, eps=1e-8, BLOCK_H=4096, num_warps=8, num_stages=2)
	return m


def _graph_time(fn, flush, reps=9):
	"""Median graph-replay time with a cold L2. The flush is a READ sweep: zeroing a buffer leaves ~120 MB of"""
	fn()
	torch.cuda.synchronize()
	g = torch.cuda.CUDAGraph()
	with torch.cuda.graph(g):
		fn()
	ts = []
	for _ in range(reps):
		_FLUSH_SINK.copy_(flush.sum())
		a = torch.cuda.Event(enable_timing=True)
		b = torch.cuda.Event(enable_timing=True)
		a.record()
		g.replay()
		b.record()
		torch.cuda.synchronize()
		ts.append(a.elapsed_time(b) * 1000.0)
	ts.sort()
	return ts[len(ts) // 2]


_FLUSH_SINK = None


def _calib_bias(st, dev, g, log=False):
	"""Give the 32 local experts a skewed bias so that synthetic routing matches the judge's busiest-range load:"""
	router = st["pr"][D_EXPERT:].float()
	router = router[:N_EXPERTS] + router[N_EXPERTS:]
	gc = torch.Generator(device=dev).manual_seed(987654321)
	h = torch.randn(512, HIDDEN, generator=gc, device=dev)
	h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
	sc = torch.sigmoid(h.double() @ router.double().T * ROUTER_MULT).float()
	idx = torch.arange(LOCAL_EXPERTS, device=dev).float()

	def stats(shape, delta):
		sel = sc + st["bias"]
		sel[:, :LOCAL_EXPERTS] += delta * shape
		ids = sel.topk(TOP_K, dim=-1).indices
		loc = ids < LOCAL_EXPERTS
		rpt = float(loc.float().sum(-1).mean())
		counts = [torch.unique(ids[i:i + 32][loc[i:i + 32]]).numel() for i in range(0, 512, 32)]
		d32 = sum(counts) / len(counts)
		return rpt, d32

	best = None
	for width in (2.0, 3.0, 4.5, 6.0, 9.0):
		shape = torch.exp(-idx / width)
		lo, hi = 0.0, 3.0
		for _ in range(14):
			mid = 0.5 * (lo + hi)
			if stats(shape, mid)[0] < 1.6:
				lo = mid
			else:
				hi = mid
		rpt, d32 = stats(shape, hi)
		if best is None or abs(d32 - 15.7) < abs(best[3] - 15.7):
			best = (shape, hi, rpt, d32)
	st["bias"][:LOCAL_EXPERTS] += best[1] * best[0]
	if log:
		print(f"calib delta {best[1]:.3f} routes/token {best[2]:.2f} experts@32 {best[3]:.1f}", flush=True)


def _tune(st, log=False):
	"""prepare()-time choice of the post-attention path per token count: the persistent megakernel or the"""
	dev = st["qkv"].device
	global _FLUSH_SINK
	flush = torch.zeros(int(60e6), dtype=torch.float32, device=dev)
	_FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
	g = torch.Generator(device=dev).manual_seed(12345)
	bias0 = st["bias"].clone()
	_calib_bias(st, dev, g, log)
	st["moe_pick"] = {}
	st["gluev2"] = {}
	st["marlin_cfg"] = {}
	st["mm_pick"] = {}
	for T in (1, 2, 4, 8, 16, 32, 64, 128, 256):
		data = {"stream": torch.randn(T, HIDDEN, generator=g, device=dev),
			"local_start": torch.zeros(1, dtype=torch.int32, device=dev)}
		o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		if T <= 4:
			want = max(2, int(round(2.57 * T / 1.0)) if T == 1 else 2 * T)
			for _ in range(40):
				_o, _s, _ids = _after_attention(data, st, o_in, None, T)
				if int(((_ids >= 0) & (_ids < LOCAL_EXPERTS)).sum()) >= min(want, 8 * T):
					break
				data["stream"] = torch.randn(T, HIDDEN, generator=g, device=dev)
				o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		best, bestt, bestv2 = None, 1e30, True
		times, dfltv2 = {}, False
		msg = []
		nloc = ndis = -1
		for name, w, K in (("qkv", st["qkv"], HIDDEN), ("o", st["o"], 1024), ("pr", st["pr"], HIDDEN),
			("un", st["unpool_slice"] if T <= 8 else st["unpool"], D_EXPERT)):
			xd = (torch.randn(T, K, generator=g, device=dev) * 0.1).to(torch.bfloat16)
			if st.get("bfp") is not None:
				st["mm_pick"][(T, name)] = "bfp"
				try:
					if name == "pr":
						t_bfp = _graph_time(lambda: (_bfp_gemm(st, "pool", xd, T, D_EXPERT, HIDDEN),
							_bfp_gemm(st, "router", xd, T, N_EXPERTS, HIDDEN)),
							flush, reps=5)
					else:
						nn = w.shape[0]
						t_bfp = _graph_time(lambda: _bfp_gemm(st, name, xd, T, nn, K), flush, reps=5)
				except Exception:
					t_bfp = 1e30
			else:
				t_bfp = 1e30
			st["mm_pick"][(T, name)] = False
			try:
				t_tri = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
			except Exception:
				t_tri = 1e30
			st["mm_pick"][(T, name)] = True
			try:
				t_mm = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
			except Exception:
				t_mm = 1e30
			t_bfpf = 1e30
			if name == "pr" and T <= 32 and st.get("bfp") is not None and "bfp_fused_pooler_router" in globals():
				try:
					t_bfpf = _graph_time(lambda: bfp_fused_pooler_router(xd, st["bfp"]), flush, reps=5)
				except Exception:
					t_bfpf = 1e30
			opts = {False: t_tri, True: t_mm, "bfp": t_bfp, "bfpf": t_bfpf}
			bestp = min(opts, key=lambda p: opts[p])
			st["mm_pick"][(T, name)] = bestp
			if log:
				msg.append(f"{name}{ {False: 'T', True: 'M', 'bfp': 'B', 'bfpf': 'F'}[bestp] }:{opts[bestp]:.0f}")
		if st["bank"] is not None and T <= 384:
			xm = (torch.randn(T, D_EXPERT, generator=g, device=dev) * 0.1).to(torch.bfloat16)
			raw = torch.randint(0, N_EXPERTS, (T, 8), generator=g, device=dev, dtype=torch.int32)
			mids = torch.where(raw < LOCAL_EXPERTS, raw, torch.full_like(raw, -1)).contiguous()
			mwt = torch.full((T, 8), 0.125, device=dev)
			bestm, bestmt = None, 1e30
			for bs in (8, 16, 32, 48, 64):
				for atomic in (False, True):
					st["marlin_cfg"][T] = (bs, atomic)
					try:
						tm = _graph_time(lambda: _marlin_experts(xm, mwt, mids, st), flush, reps=5)
					except Exception:
						continue
					if tm < bestmt:
						bestm, bestmt = (bs, atomic), tm
			if bestm is not None:
				st["marlin_cfg"][T] = bestm
				if log:
					msg.append(f"mcfg{bestm[0]}{'a' if bestm[1] else ''}:{bestmt:.0f}")
			else:
				st["marlin_cfg"].pop(T, None)
		cands = [c for c in ("marlin", "agent") if (c != "marlin" or st["bank"] is not None)
			and (c != "agent" or st["ma_ok"])]
		for moe in cands:
			if moe == "marlin" and st["bank"] is None:
				continue
			if moe == "agent" and not st["ma_ok"]:
				continue
			st["moe_pick"][T] = moe
			for v2 in (True, False):
				st["gluev2"][T] = v2
				try:
					t = _graph_time(lambda: _after_attention(data, st, o_in, None, T), flush)
				except Exception as ex:
					if log:
						msg.append(f"{moe[:3]}{2 if v2 else 1}:X{repr(ex)[:40]}")
					continue
				if log:
					msg.append(f"{moe[:3]}{2 if v2 else 1}:{t:.0f}")
					if nloc < 0:
						_o, _s, _ids = _after_attention(data, st, o_in, None, T)
						loc = _ids[(_ids >= 0) & (_ids < LOCAL_EXPERTS)]
						nloc, ndis = int(loc.numel()), int(torch.unique(loc).numel())
				if t < times.get(moe, 1e30):
					times[moe] = t
					if moe == DEFAULT_MOE:
						dfltv2 = v2
				if t < bestt:
					best, bestt, bestv2 = moe, t, v2
		if (DEFAULT_MOE in times and best is not None and best != DEFAULT_MOE
			and times[best] > TUNE_MARGIN * times[DEFAULT_MOE]):
			best, bestv2 = DEFAULT_MOE, dfltv2
		st["moe_pick"][T] = best if best is not None else DEFAULT_MOE
		st["gluev2"][T] = bestv2
		if log:
			print(f"T{T}/{nloc}r{ndis}e " + " ".join(msg), flush=True)
	st["bias"].copy_(bias0)
	st["pbmax"] = 0 if FORCE_PBMAX is None else FORCE_PBMAX
	if log:
		print("tune: pbmax", st["pbmax"], "moe", st["moe_pick"], "gluev2", st["gluev2"], flush=True)
	del flush


def prepare(weights):
	dev = weights["qkv_gate"].device
	router = weights["router"].float()
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	st = {}
	st["qkv"] = weights["qkv_gate"].contiguous()
	st["o"] = weights["o"].contiguous()
	st["pr"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
	st["unpool"] = weights["unpooler"].contiguous()
	st["unpool_slice"] = weights["unpooler"][:1024].contiguous()
	st["gate1"] = weights["attn_residual_gate"].contiguous()
	st["gate2"] = weights["ffn_residual_gate"].contiguous()
	st["g_preffn"] = weights["pre_ffn_norm"].contiguous()
	st["g_preexp"] = weights["pre_expert_norm"].contiguous()
	st["g_postexp"] = weights["post_expert_norm"].contiguous()
	st["g_postffn"] = weights["post_ffn_norm"].contiguous()
	st["g_next"] = weights["next_pre_attn_norm"].contiguous()
	st["bias"] = weights["router_bias"].float().contiguous()
	st["w13q"] = _repack_q(weights["w13"].view(torch.uint8), True)
	st["w13s"] = _repack_s(weights["w13_sf"].view(torch.uint8), True)
	st["gs13"] = weights["w13_gs"].float().contiguous()
	st["w2q"] = _repack_q(weights["w2"].view(torch.uint8), False)
	st["w2s"] = _repack_s(weights["w2_sf"].view(torch.uint8), False)
	st["gs2"] = weights["w2_gs"].float().contiguous()
	st["invf0"] = torch.zeros(32, device=dev)
	st["invf"] = (1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=dev).float() / HEAD_DIM))).contiguous()
	errs = []

	def _build(fn):
		try:
			fn()
		except Exception as ex:
			errs.append(ex)

	global _MA_SFX
	_MA_SFX = _MA_SFX_IF_PRMT if (_MA_PRMT_SCALES and _ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])) else ()
	ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid)]
	for th in ths:
		th.start()
	for th in ths:
		th.join()
	if errs:
		raise errs[0]
	_ma_prepare(weights, st)
	_bfp_prepare(weights, st)
	st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
	st["fa3"] = None
	st["bank"] = None
	st["att_ok"] = True
	st["ma_ok"] = True
	st["pbmax"] = 2
	st["moe_pick"] = {}
	try:
		from sgl_kernel.flash_attn import flash_attn_with_kvcache
		st["fa3"] = flash_attn_with_kvcache
		st["bank"] = _marlin_bank(weights)
	except Exception as ex:
		print("fallback (no sgl_kernel/sglang):", repr(ex)[:200])
	try:
		_tune(st, log=_TUNE_LOG)
	except Exception as ex:
		print("tune failed:", repr(ex)[:200], flush=True)
		st["pbmax"] = 2
		st["moe_pick"] = {}
		st["gluev2"] = {}
		st["marlin_cfg"] = {}
		st["mm_pick"] = {}
	for k, v in PIN_PICK.items():
		st.setdefault("mm_pick", {})[k] = v
	torch.cuda.synchronize()
	if st.get("att_ok"):
		_attn_selftest(st)
	_check_guards()
	return st


def _attn_cfg(B, L, sliding):
	BM = 16 if L == 1 else 64
	if sliding:
		nsplit = max(1, min(32, 264 // B))
	else:
		nsplit = max(1, min(132, 528 // B))
	return BM, nsplit


_INV_FREQ_CACHE = {}


def _inv_freq(theta, device):
	key = (float(theta), str(device))
	t = _INV_FREQ_CACHE.get(key)
	if t is None:
		if theta:
			t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
		else:
			t = torch.zeros(32, device=device)
		_INV_FREQ_CACHE[key] = t.float().contiguous()
	return t


def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
	qkv = data["qkv"]
	device = qkv.device
	pairs = hkv // 2
	window = cfg["window"]
	page_table = data["page_table"]
	out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
	plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
	tuned = _TUNED7.get((B, L, bool(window), pairs))
	if tuned and not override:
		override = tuned
	if override:
		plan = dict(plan, **override)
		if "cs" in override and override["cs"] > 1:
			plan["flat"] = 0
			if "ncl" not in override:
				plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
			plan["n_splits"] = plan["cs"] * plan["ncl"]
			if "nc" not in override:
				plan["nc"] = max(1, min(plan["ncl"], 4))
		elif "n_splits" in override and "nc" not in override:
			plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
	n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
	if flat:
		coop = int(plan.get("coop", int(OKC_FLATCOOP and L == 8 and
			n_splits * pairs <= 2 * _num_sms7(device))))
	else:
		coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
			int(n_splits * B * pairs <= 2 * _num_sms7(device))))
	w0 = int(plan.get("w0", (OKC_W0_L1 if L == 1 else OKC_W0_L8) if (flat and (coop or L == 1)) else
		(OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
	use_pdl = OKC_PDL if pdl is None else bool(pdl)
	tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
	if flat or cs <= 1:
		cs, ncl = 0, 1
	ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
	n_ctas = n_splits * (1 if flat else B) * pairs
	scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
	scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	(_mod or _att7()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
		data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
		ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
		dbg, cs, ncl, scratch, bar, tma)
	return out


def _supported7(cfg):
	P = cfg["page_size"]
	return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
		and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
		and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

ATT_HAS_PDL = True


_GUARDS = []
_GUARDED_IDS = set()


def _guarded(t):
	nbytes = t.numel() * t.element_size()
	words = (nbytes + 3) // 4
	full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
	full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
	v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
	_GUARDS.append((full, words))
	_GUARDED_IDS.add(id(v))
	return v


def _check_guards():
	torch.cuda.synchronize()
	for full, words in _GUARDS:
		bad = int((full[words:] != SCRATCH_SENTINEL).sum())
		if bad:
			raise RuntimeError(f"a component kernel wrote {bad} words past a {words * 4}-byte buffer")


def _attn_selftest(st):
	"""Run the attention kernel once per plan family on synthetic inputs (problem constants, no data), so its"""
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4242)
	nq = st["qkv"].shape[0]
	for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1),
		(0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1),
		(0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1),
		(2048, 1, 4, 3000, 64), (0, 8, 4, 3000, 64)):
		cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P, window=window,
			rope_theta=ROPE_THETA if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		if not _supported7(cfg):
			continue
		seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
		per = (ctx + L + P - 1) // P
		pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
		pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
		loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
		kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
		vc = torch.zeros_like(kc)
		qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		_decode_attention7({"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc, "v_cache": vc,
			"page_table": pt, "k_scale": one, "v_scale": one}, st, qkv)

def _att_fits7(data, cfg):
	"""The attention entry's launcher host-checks these sizes (32-bit index math, OKC_OFF32) and raises otherwise;"""
	kc, vc = data["k_cache"], data["v_cache"]
	rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
	return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
		and data["page_table"].numel() < (1 << 31)
		and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
		and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)


def _kernel_fn_fa3(data, state):
	st2 = dict(state)
	st2["att_ok"] = False
	return kernel_fn(data, st2)


def kernel_fn(data, state):
	cfg = data["config"]
	B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
	agent_attn = state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
	if agent_attn:
		qpick = state.get("mm_pick", {}).get((T, "qkv"), True)
		if qpick == "bfp" and T <= BFP_MAX_T and state.get("bfp") is not None:
			kv = _kvw_ptrs(data, cfg, T)
			_O8_PRE[0] = BFP_PDL_O8 if kv is not None else 0
			qkv = _bfp_gemm(state, "qkv", data["attn_input"], T, state["qkv"].shape[0], HIDDEN, kv=kv)
		elif qpick is True or qpick == "bfp":
			qkv = torch.mm(data["attn_input"], state["qkv"].t())
		else:
			Pq, Sq = dense(data["attn_input"], state["qkv"], T)
			qkv = Pq[0] if Sq == 1 else Pq.sum(0)
			qkv = qkv.to(torch.bfloat16)
		try:
			o_in = _decode_attention7(data, state, qkv)
		except RuntimeError:
			return _kernel_fn_fa3(data, state)
		return _after_attention(data, state, o_in, None, T)
	dev = data["attn_input"].device
	x = data["attn_input"]
	sliding = cfg["window"] > 0
	use_fa3 = state["fa3"] is not None
	P, S = dense(x, state["qkv"], T)
	q = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
	q8 = torch.empty((T, Q_DIM), device=dev, dtype=torch.uint8)
	gate = torch.empty((T, 1024), device=dev, dtype=torch.float32)
	kc = data["k_cache"].view(torch.uint8)
	vc = data["v_cache"].view(torch.uint8)
	_qk_prep[(T,)](P, S, T, data["positions"], data["cache_loc"], state["invf"], kc, vc,
		data["k_scale"], data["v_scale"], q, q8, gate, cfg["qk_scale_factor"],
		ROPE=bool(cfg["rope_theta"]), num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_fa3:
		descale = {}
		if cfg["kv_scale"] != 1.0:
			descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, 2),
				v_descale=data["v_scale"].reshape(1, 1).expand(B, 2))
		window = cfg["window"]
		out = state["fa3"](q=q8.view(torch.float8_e4m3fn).view(T, 16, 64), k_cache=data["k_cache"],
			v_cache=data["v_cache"], page_table=data["page_table"],
			cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
			max_seqlen_q=L, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
			window_size=(window - 1, 0) if window else (-1, -1),
			scheduler_metadata=data["scheduler_metadata"], **descale)
		if isinstance(out, tuple):
			out = out[0]
		o_in = out.reshape(T, 1024)
	else:
		BM, NS = _attn_cfg(B, L, sliding)
		acc = torch.empty((B * 2 * NS * BM, 64), device=dev, dtype=torch.float32)
		ml = torch.empty((B * 2 * NS * BM, 2), device=dev, dtype=torch.float32)
		pt = data["page_table"]
		_attn_split[(B, NS)](q, kc, vc, pt, data["seq_lens"], data["k_scale"], acc, ml,
			pt.stride(0), cfg["page_size"], cfg["window"], cfg["sm_scale"],
			L=L, NSPLIT=NS, BM=BM, BN=64, SLIDING=sliding, num_warps=4, num_stages=3)
		o_in = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
		_attn_combine[(T, 16)](acc, ml, gate, data["v_scale"], o_in, L=L, NSPLIT=NS, BM=BM,
			SB=min(64, triton.next_power_of_2(NS)), NORMGATE=False, num_warps=4)
	return _after_attention(data, state, o_in, gate, T)


def _pick_expert_backend(pick, marlin_available, agent_available):
	"""The expert-backend fallback, factored out of _after_attention: Marlin"""
	if pick == "marlin" and not marlin_available:
		pick = "agent"
	if pick != "marlin" and not agent_available:
		pick = "marlin"
	if pick == "marlin" and not marlin_available:
		pick = "agent"
	return pick


def _after_attention(data, state, o_in, gate, T):
	"""o projection onwards: residual boundary, router, experts, unpooler, final boundary."""
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	gv = state.get("gluev2", {})
	v2 = gv.get(T, gv.get(_bucket(T), False)) if FORCE_GLUEV2 is None else FORCE_GLUEV2
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if v2:
		a_out = torch.empty((T, HIDDEN), **f32)
		sums = torch.zeros((T, 4), **f32)
		BN, BT, BK = 64, (16 if T <= 16 else 32), 128
		_gemm_o[(HIDDEN // BN, triton.cdiv(T, BT))](
			o_in, gate, state["o"], a_out, sums, data["stream"], state["gate1"], state["gate1"], T, HIDDEN,
			K=1024, BN=BN, BT=BT, BK=BK, NORMGATE=gate is not None, num_warps=4, num_stages=3)
		BC1 = 2048
		_bnd1_apply[(T, HIDDEN // BC1)](a_out, sums, data["stream"], state["gate1"], state["gate1"], state["g_preffn"],
			s1, h, N=HIDDEN, BC=BC1, num_warps=8)
	else:
		if gate is None:
			P, S = dense(o_in, state["o"], T, state, "o")
		else:
			P, S = dense_ng(o_in, gate, state["o"], T, state)
		_boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
			num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	mmp = state.get("mm_pick", {})
	ppick = mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False))
	if ppick == "bfpf" and T <= 32 and state.get("bfp") is not None:
		_bfp_pdl(T)
		P, S = bfp_fused_pooler_router(h, state["bfp"]), -1
	elif ppick == "bfp" and state.get("bfp") is not None:
		pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
		logits = _bfp_gemm(state, "router", h, T, N_EXPERTS, HIDDEN)
		P, S = (pooled, logits), -1
	else:
		P, S = dense(h, state["pr"], T, state, "pr")
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
		marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
	use_marlin = moe == "marlin"
	use_ma = moe == "agent"
	if not (use_marlin or use_ma):
		raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	if S == -1:
		pooled, logits = P
		_route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
			data["local_start"], lids, PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	elif v2:
		pool = torch.empty((T, D_EXPERT), **f32)
		psum = torch.zeros((T,), **f32)
		BCR = 1024
		_route_a[(T, D_EXPERT // BCR)](P, S, T, state["bias"], ids, wts, data["local_start"], lids, pool, psum,
			BC=BCR, num_warps=8)
		_route_b[(T, D_EXPERT // BCR)](pool, psum, state["g_preexp"], xm, BC=BCR,
			PERMUTED=not (use_marlin or use_ma), num_warps=8)
	else:
		_route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
			PERMUTED=not (use_marlin or use_ma), num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
				state["nsm"])
	elif use_marlin:
		m = _marlin_experts(xm, wts, lids, state)
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if v2:
		fbuf = torch.zeros((T, HIDDEN), **f32)
		sums2 = torch.zeros((T, 4), **f32)
		BC2 = 1024
		_bnd2_sums[(T, HIDDEN // BC2)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], fbuf, sums2,
			BC=BC2, num_warps=8)
		_bnd2_apply[(T, HIDDEN // BC2)](fbuf, sums2, s1, state["gate2"], state["gate2"], state["g_next"], s2, out,
			N=HIDDEN, BC=BC2, num_warps=8)
	else:
		_boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
			s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return out, s2, ids


_s1_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	if name in ("o", "un") and T > BFP_MAX_T:
		return torch.mm(x, w.t()).view(1, T, w.shape[0]), 1
	return _s1_previous_dense(x, w, T, state, name)






"""T=1 front in one persistent launch (booth-algo): o projection, residual boundary 1, FP32 router + top-8 +
local ids, pooler, pre-expert RMSNorm. 132 CTAs x 320 threads: 8 consumer warps, a producer warp that requests every
weight slot by bulk copy into a 6-slot ring, and a route warp.

Weights: o and pooler stream in the 12-bit lossless scheme of the public base (github.com/vjeux/okc-2026 @ f35a41e,
`bfp_sk2_compress`, Copyright vjeux, Apache-2.0): per matrix one 8-value window of the top 7 exponent bits; each
BF16 weight is its low byte plus a 4-bit code (sign, window offset); the few weights outside the window decode to the
clamped value and are corrected exactly (FP32 delta * x[k] added to the row sum before the BF16 rounding, from a
per-CTA escape blob). The packing is ours: a 16-row x 1024-K slot is 16 KiB of low bytes then 8 KiB of codes, each
lane's 16 elements of one mma step contiguous, decoded in registers into the mma A fragment. The FP32 router rows
stream as 32 KiB slots. Arithmetic and its order follow V23 (GEMV, boundary, `_v8r` router order, CBRoute top-8
selection, CBVectorRMSNorm).

Schedule (fork S revisions, 2026-10-29): the escape blob and slot 0 are requested before the PDL wait and x first
after it; then the o tiles, then router rows and pooler slots with at most 2 in flight (1 while the CTA waits at
join 1). While the producer waits for a ring slot that held a router row or pooler slot, it prefetches later slots
of this call to L2 (one every _c12_PFNS ns, at most _c12_PFAH slots ahead). Join 1 is a counter (NSM per call) and
polling. The route warp waits on named barrier 2 for the consumers' non-blocking arrive after their logits stores,
fences (fence.acq_rel.gpu, made cumulative through the barrier, as join 1 for the `a` rows of threads 1-15) and does
join 2's atomic; the last arriver's route warp runs the top-8 with redux.sync (the same selection: largest score +
bias, ties to the lowest expert id). Router rows are read without bank conflicts (lanes 4-7 of each quarter-warp
read their high 16-byte half first). The pooled rows go out as 32-bit words tag << 16 | BF16 bits (st.relaxed.gpu),
tag = (call index + 1) mod 65536, call index from the join-1 counter; CTA 0 (one pooler tile) reloads them
(ld.relaxed.gpu) until all 4096 carry this call's tag, then runs the pre-expert norm. Every word is rewritten in
every call and consecutive tags differ, so a word with this call's tag holds this call's value.
Outputs: s1 [1, 8192] FP32, expert input [1, 4096] BF16, top-8 weights FP32, ids, local ids.
"""
import operator as _c12_operator
import torch as _c12_torch
import cutlass as _c12_cutlass
import cutlass.cute as _c12_cute
import cuda.bindings.driver as _c12_cuda
from cutlass import Float32 as _c12_F32, Int32 as _c12_I32, Int64 as _c12_I64
from cutlass.cute.runtime import make_ptr as _c12_make_ptr

_c12_HIDDEN, _c12_ATT, _c12_DEXP, _c12_NE = 8192, 1024, 4096, 256
_c12_WARPS = 8
_c12_CONSUMERS = 32 * _c12_WARPS
_c12_THREADS = _c12_CONSUMERS + 64
_c12_SLOT = 32768
_c12_NSLOT = 6
_c12_INFLIGHT = 2
_c12_PFNS = 700
_c12_PFAH = 8
_c12_O_TILES, _c12_P_TILES = _c12_HIDDEN // 16, _c12_DEXP // 16
_c12_P_SLOTS = _c12_HIDDEN // 1024
_c12_BULK = ('cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes '
	'[{$r0}], [{$r1}], {$r2}, [{$r3}];')
_c12_PFL2 = 'cp.async.bulk.prefetch.L2.global [{$r0}], {$r1};'
_c12_KEY = ('{ .reg .pred p, z; .reg .b32 u, n;\n mov.b32 u, {$r0};\n setp.eq.f32 z, {$r0}, 0f00000000;\n'
	' selp.b32 u, 0, u, z;\n setp.lt.s32 p, u, 0;\n not.b32 n, u;\n or.b32 u, u, 0x80000000;\n'
	' selp.b32 {$w0}, n, u, p;\n}')
_c12_TAG = '{ .reg .b16 h; .reg .b32 u;\n cvt.rn.bf16.f32 h, {$r0};\n cvt.u32.u16 u, h;\n or.b32 {$w0}, u, {$r1};\n}'
_c12_UNTAG = '{ .reg .b32 t;\n shl.b32 t, {$r0}, 16;\n mov.b32 {$w0}, t;\n}'
_c12_LD_ACQ64 = 'ld.acquire.gpu.global.u64 {$w0}, [{$r0}];'
_c12_LD_VOL_S = 'ld.volatile.shared.u32 {$w0}, [{$r0}];'
_c12_ST_VOL_S = 'st.volatile.shared.u32 [{$r0}], {$r1};'
_c12_CSLOT = 24576
_c12_EROWS = 96
_c12_EOFF = 100
_c12_ECAP = 124
_c12_EWORDS = _c12_EOFF + 2 * _c12_ECAP
_c12_DEC = ('{ .reg .b32 e, o, he, ho, t0, t1, x;\n'
	'and.b32 e, {$r0}, 0x0F0F0F0F;\n shr.b32 o, {$r0}, 4;\n and.b32 o, o, 0x0F0F0F0F;\n'
	'and.b32 x, e, 0x08080808;\n shl.b32 x, x, 4;\n and.b32 he, e, 0x07070707;\n'
	'add.u32 he, he, {$r3};\n or.b32 he, he, x;\n'
	'and.b32 x, o, 0x08080808;\n shl.b32 x, x, 4;\n and.b32 ho, o, 0x07070707;\n'
	'add.u32 ho, ho, {$r3};\n or.b32 ho, ho, x;\n'
	'prmt.b32 t0, he, ho, 0x5140;\n prmt.b32 t1, he, ho, 0x7362;\n'
	'prmt.b32 {$w0}, {$r1}, t0, 0x5140;\n prmt.b32 {$w1}, {$r1}, t0, 0x7362;\n'
	'prmt.b32 {$w2}, {$r2}, t1, 0x5140;\n prmt.b32 {$w3}, {$r2}, t1, 0x7362;\n}')
_c12_ST_RLX = 'st.relaxed.gpu.global.b32 [{$r0}], {$r1};'
_c12_LD_RLX4 = 'ld.relaxed.gpu.global.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];'


@_c12_cute.jit
def _c12_cbar():
	_c12_cute.arch.barrier(barrier_id=1, number_of_threads=_c12_CONSUMERS)


@_c12_cute.jit
def _c12_bf(x: _c12_F32):
	return _c12_F32(_c12_cutlass.BFloat16(x))


@_c12_cute.jit
def _c12_mg_sum(v: _c12_F32, scratch: _c12_cute.Tensor):
	"""V23 `_mg_sum` on the consumer named barrier."""
	tid = _c12_cute.arch.thread_idx()[0]
	lane, warp = (tid % 32, tid // 32)
	v = _c12_cute.arch.warp_reduction_sum(v)
	if lane == 0:
		scratch[warp] = v
	_c12_cbar()
	v = _c12_F32(0.0)
	if lane < _c12_WARPS:
		v = scratch[lane]
	v = _c12_cute.arch.warp_reduction_sum(v)
	_c12_cbar()
	return v


@_c12_cute.jit
def _c12_cb_block_sum(value: _c12_F32, scratch: _c12_cute.Tensor):
	"""V23 `_bound__cb_block_sum` on the consumer named barrier."""
	tid = _c12_cute.arch.thread_idx()[0]
	lane, warp = (tid % 32, tid // 32)
	value = _c12_cute.arch.warp_reduction(value, _c12_operator.add)
	if lane == 0:
		scratch[warp] = value
	_c12_cbar()
	partial = _c12_F32(0.0)
	if lane < _c12_WARPS:
		partial = scratch[lane]
	return _c12_cute.arch.warp_reduction(partial, _c12_operator.add)


@_c12_cute.jit
def _c12_vmatrix(t: _c12_cute.Tensor, width: _c12_cutlass.Constexpr[int]):
	return _c12_cute.make_tensor(t.iterator, _c12_cute.make_layout((1, width), stride=(width, 1)))


@_c12_cute.jit
def _c12_vcopy(t: _c12_cute.Tensor, tid: _c12_I32, width: _c12_cutlass.Constexpr[int],
	threads: _c12_cutlass.Constexpr[int], l2_only: _c12_cutlass.Constexpr[bool]):
	"""V23 `_mg_vcopy` (thread tid holds elements 8 tid + j + 8 threads r); l2_only = ld.global.cg."""
	if _c12_cutlass.const_expr(l2_only):
		atom = _c12_cute.make_copy_atom(_c12_cute.nvgpu.CopyG2ROp(), t.element_type, num_bits_per_copy=128,
			load_cache_mode=_c12_cute.nvgpu.LoadCacheMode.GLOBAL)
	else:
		atom = _c12_cute.make_copy_atom(_c12_cute.nvgpu.CopyUniversalOp(), t.element_type, num_bits_per_copy=128)
	tv = _c12_cute.make_layout(((threads, 1), (8, width // (threads * 8))), stride=((8, 1), (1, threads * 8)))
	cp = _c12_cute.make_tiled_copy(atom, tv, (1, width)).get_slice(tid)
	src = cp.partition_S(_c12_vmatrix(t, width))
	reg = _c12_cute.make_fragment_like(src)
	_c12_cute.copy(atom, src, reg)
	return reg


@_c12_cute.jit
def _c12_vstore(reg: _c12_cute.Tensor, t: _c12_cute.Tensor, tid: _c12_I32, width: _c12_cutlass.Constexpr[int],
	threads: _c12_cutlass.Constexpr[int]):
	"""V23 `_mg_vstore` (also used for shared-memory destinations)."""
	atom = _c12_cute.make_copy_atom(_c12_cute.nvgpu.CopyUniversalOp(), t.element_type, num_bits_per_copy=128)
	tv = _c12_cute.make_layout(((threads, 1), (8, width // (threads * 8))), stride=((8, 1), (1, threads * 8)))
	cp = _c12_cute.make_tiled_copy(atom, tv, (1, width)).get_slice(tid)
	dst = cp.partition_D(_c12_vmatrix(t, width))
	out = _c12_cute.make_fragment_like(dst)
	for j in _c12_cutlass.range_constexpr(_c12_cute.size(out)):
		out[j] = reg[j].to(t.element_type)
	_c12_cute.copy(atom, out, dst)


@_c12_cute.jit
def _c12_boundary_tail(rs: _c12_cute.Tensor, ra: _c12_cute.Tensor, rb: _c12_cute.Tensor, rg: _c12_cute.Tensor,
	branch: _c12_cute.Tensor, scratch: _c12_cute.Tensor, out_s: _c12_cute.Tensor,
	write_out: _c12_cutlass.Boolean):
	"""V23 `_mg_boundary(..., WIDTH=8192, POST=False)` after its first four loads; returns the"""
	tid = _c12_cute.arch.thread_idx()[0]
	vals = _c12_cute.make_fragment_like(rs, _c12_F32)
	vals.fill(0.0)
	br = _c12_vcopy(branch, tid, 8192, 256, True)
	for j in _c12_cutlass.range_constexpr(_c12_cute.size(vals)):
		vals[j] = _c12_F32(br[j])
	ss = (vals.load() * vals.load()).reduce(_c12_cute.ReductionOp.ADD, 0.0, 0)
	inv = _c12_cute.math.rsqrt(_c12_mg_sum(ss, scratch) / 8192.0 + 1e-08)
	for j in _c12_cutlass.range_constexpr(_c12_cute.size(vals)):
		rs[j] = ra[j] * rs[j] + rb[j] * _c12_bf(vals[j] * inv)
	if write_out:
		_c12_vstore(rs, out_s, tid, 8192, 256)
	ss = (rs.load() * rs.load()).reduce(_c12_cute.ReductionOp.ADD, 0.0, 0)
	inv = _c12_cute.math.rsqrt(_c12_mg_sum(ss, scratch) / 8192.0 + 1e-05)
	for j in _c12_cutlass.range_constexpr(_c12_cute.size(vals)):
		vals[j] = rs[j] * inv * _c12_F32(rg[j])
	return vals


@_c12_cute.jit
def _c12_fma(a: _c12_F32, b: _c12_F32, c: _c12_F32):
	"""V23 `_v8r_fma`."""
	return _c12_cute.arch.inline_ptx('fma.rn.f32 {$w0}, {$r0}, {$r1}, {$r2};', write_only_types=[_c12_F32],
		read_only_args=[a, b, c])


@_c12_cute.jit
def _c12_second_row(bid: _c12_I32, NSM: _c12_cutlass.Constexpr[int]):
	L: _c12_cutlass.Constexpr[int] = 2 * NSM - _c12_P_TILES
	skip: _c12_cutlass.Constexpr[int] = 2 * NSM - _c12_NE
	return _c12_cutlass.select_(bid < L, NSM + bid, NSM + bid - skip)


@_c12_cute.jit
def _c12_n_rows(bid: _c12_I32, NSM: _c12_cutlass.Constexpr[int]):
	L: _c12_cutlass.Constexpr[int] = 2 * NSM - _c12_P_TILES
	skip: _c12_cutlass.Constexpr[int] = 2 * NSM - _c12_NE
	return 1 + _c12_cutlass.select_((bid < L) | (bid >= L + skip), _c12_I32(1), _c12_I32(0))


@_c12_cute.jit
def _c12_prefetch(qq: _c12_I32, bid: _c12_I32, n_o: _c12_I32, n_r: _c12_I32, mWo: _c12_cute.Tensor,
	mWr: _c12_cute.Tensor, mWp: _c12_cute.Tensor, NSM: _c12_cutlass.Constexpr[int]):
	"""cp.async.bulk.prefetch.L2 of slot qq (same source and size as _c12_issue)."""
	src = (mWo.iterator + (bid + NSM * qq) * _c12_CSLOT).toint()
	nbytes = _c12_I32(_c12_CSLOT)
	if qq >= n_o:
		rr = qq - n_o
		row = _c12_cutlass.select_(rr == 0, bid, _c12_second_row(bid, NSM))
		src = (mWr.iterator + row * _c12_SLOT).toint()
		nbytes = _c12_I32(_c12_SLOT)
		if rr >= n_r:
			pp = rr - n_r
			ptile = bid + (pp // _c12_P_SLOTS) * (_c12_P_TILES - NSM)
			src = (mWp.iterator + (ptile * _c12_P_SLOTS + pp % _c12_P_SLOTS) * _c12_CSLOT).toint()
			nbytes = _c12_I32(_c12_CSLOT)
	_c12_cute.arch.inline_ptx(_c12_PFL2, read_only_args=[src, nbytes])


@_c12_cute.jit
def _c12_issue(qq: _c12_I32, bid: _c12_I32, n_o: _c12_I32, n_r: _c12_I32, mWo: _c12_cute.Tensor,
	mWr: _c12_cute.Tensor, mWp: _c12_cute.Tensor, full: _c12_cute.Pointer, ring_base: _c12_I32,
	NSM: _c12_cutlass.Constexpr[int], NSLOT: _c12_cutlass.Constexpr[int]):
	s = qq % NSLOT
	src = (mWo.iterator + (bid + NSM * qq) * _c12_CSLOT).toint()
	nbytes = _c12_I32(_c12_CSLOT)
	if qq >= n_o:
		rr = qq - n_o
		row = _c12_cutlass.select_(rr == 0, bid, _c12_second_row(bid, NSM))
		src = (mWr.iterator + row * _c12_SLOT).toint()
		nbytes = _c12_I32(_c12_SLOT)
		if rr >= n_r:
			pp = rr - n_r
			ptile = bid + (pp // _c12_P_SLOTS) * (_c12_P_TILES - NSM)
			src = (mWp.iterator + (ptile * _c12_P_SLOTS + pp % _c12_P_SLOTS) * _c12_CSLOT).toint()
			nbytes = _c12_I32(_c12_CSLOT)
	_c12_cute.arch.mbarrier_arrive_and_expect_tx(full + s, nbytes)
	_c12_cute.arch.inline_ptx(_c12_BULK, read_only_args=[ring_base + s * _c12_SLOT, src, nbytes,
		_c12_I32((full + s).toint())])


@_c12_cute.jit
def _c12_warp_step_c(tiled_mma: _c12_cute.TiledMma, acc: _c12_cute.Tensor, ringU: _c12_cute.Tensor, s: _c12_I32,
	i: _c12_cutlass.Constexpr[int], sXv: _c12_cute.Tensor, k0: _c12_I32, lane: _c12_I32,
	warp: _c12_I32, rX: _c12_cute.Tensor, b4: _c12_I32):
	"""`_c12_warp_step` on a 12-bit slot: 16 low bytes + 8 code bytes per lane, decoded to the same 16 BF16"""
	U32 = _c12_cutlass.Uint32
	unit = (warp * 4 + i) * 32 + lane
	wbase = s * (_c12_SLOT // 4)
	rL = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(4), U32)
	rC = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(2), U32)
	_c12_cute.autovec_copy(_c12_cute.make_tensor(ringU.iterator + _c12_cute.assume(wbase + unit * 4, divby=4),
		_c12_cute.make_layout(4)), rL)
	_c12_cute.autovec_copy(_c12_cute.make_tensor(ringU.iterator + _c12_cute.assume(wbase + 4096 + unit * 2, divby=2),
		_c12_cute.make_layout(2)), rC)
	rWu = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), U32)
	for hh in _c12_cutlass.range_constexpr(2):
		w0, w1, w2, w3 = _c12_cute.arch.inline_ptx(_c12_DEC, write_only_types=[U32, U32, U32, U32],
			read_only_args=[rC[hh], rL[2 * hh], rL[2 * hh + 1], U32(b4)])
		rWu[4 * hh] = w0
		rWu[4 * hh + 1] = w1
		rWu[4 * hh + 2] = w2
		rWu[4 * hh + 3] = w3
	rW = _c12_cute.recast_tensor(rWu, _c12_cutlass.BFloat16)
	if lane < 4:
		src = _c12_cute.make_tensor(sXv.iterator + _c12_cute.assume(k0, divby=8), _c12_cute.make_layout(8))
		_c12_cute.autovec_copy(src, rX[(None, 0), 0])
	a_perm = _c12_cute.make_layout(((2, 2, 2), 1, 2), stride=((1, 8, 2), 16, 4))
	b_perm = _c12_cute.make_layout(((2, 2), (1, 1), 2), stride=((1, 2), (0, 8), 4))
	A = _c12_cute.composition(rW, a_perm)
	B = _c12_cute.composition(rX, b_perm)
	C = acc[None, None, (None, 0)]
	_c12_cute.gemm(tiled_mma, C, A, B[None, (None, 0), None], C)


@_c12_cute.jit
def _c12_tile_reduce_e(sP: _c12_cute.Tensor, buf: _c12_I32, tid: _c12_I32, out: _c12_cute.Tensor, row0: _c12_I32,
	sE: _c12_cute.Tensor, sEf: _c12_cute.Tensor, lrow0: _c12_I32, sXv: _c12_cute.Tensor):
	"""`_c12_tile_reduce` + this row's escape corrections (k order, fma) before the BF16 rounding."""
	if tid < 16:
		sSum = _c12_cute.group_modes(sP[None, None, None, buf], 0, 2)
		total = _c12_F32(sSum[tid, None].load().reduce(_c12_cute.ReductionOp.ADD, 0.0, reduction_profile=0))
		lr = lrow0 + tid
		for e in _c12_cutlass.range(sE[lr], sE[lr + 1], unroll=1):
			total = _c12_fma(sEf[_c12_EOFF + _c12_ECAP + e], _c12_F32(sXv[sE[_c12_EOFF + e]]), total)
		out[row0 + tid] = total.to(_c12_cutlass.BFloat16)


@_c12_cute.jit
def _c12_tile_reduce_t(sP: _c12_cute.Tensor, buf: _c12_I32, tid: _c12_I32, row0: _c12_I32, sE: _c12_cute.Tensor,
	sEf: _c12_cute.Tensor, lrow0: _c12_I32, sXv: _c12_cute.Tensor, mPT: _c12_cute.Tensor,
	tag: _c12_I32):
	"""_c12_tile_reduce_e for a pooler tile: the row's BF16 value goes out as the word tag << 16 | BF16 bits."""
	if tid < 16:
		sSum = _c12_cute.group_modes(sP[None, None, None, buf], 0, 2)
		total = _c12_F32(sSum[tid, None].load().reduce(_c12_cute.ReductionOp.ADD, 0.0, reduction_profile=0))
		lr = lrow0 + tid
		for e in _c12_cutlass.range(sE[lr], sE[lr + 1], unroll=1):
			total = _c12_fma(sEf[_c12_EOFF + _c12_ECAP + e], _c12_F32(sXv[sE[_c12_EOFF + e]]), total)
		word = _c12_cute.arch.inline_ptx(_c12_TAG, write_only_types=[_c12_I32], read_only_args=[total, tag << 16])
		_c12_cute.arch.inline_ptx(_c12_ST_RLX, read_only_args=[(mPT.iterator + row0 + tid).toint(), word])


@_c12_cute.jit
def _c12_norm_poll(mPT: _c12_cute.Tensor, tag: _c12_I32, rgn: _c12_cute.Tensor, mOut: _c12_cute.Tensor,
	scratch: _c12_cute.Tensor, sFlag: _c12_cute.Tensor, tid: _c12_I32):
	"""The pre-expert RMSNorm (V23 CBVectorRMSNorm, c12b's thread layout, order and roundings) on the tagged"""
	done = _c12_I32(0)
	while done == 0:
		if tid == 0:
			sFlag[0] = _c12_I32(0)
		_c12_cbar()
		rx = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(16), _c12_I32)
		for q4 in _c12_cutlass.range_constexpr(4):
			w0, w1, w2, w3 = _c12_cute.arch.inline_ptx(
				_c12_LD_RLX4, write_only_types=[_c12_I32, _c12_I32, _c12_I32, _c12_I32],
				read_only_args=[(mPT.iterator + (2048 * (q4 // 2) + 8 * tid + 4 * (q4 % 2))).toint()])
			rx[4 * q4] = w0
			rx[4 * q4 + 1] = w1
			rx[4 * q4 + 2] = w2
			rx[4 * q4 + 3] = w3
		bad = _c12_I32(0)
		for i in _c12_cutlass.range_constexpr(_c12_cute.size(rx)):
			bad = bad | _c12_cutlass.select_(((rx[i] >> 16) & 0xFFFF) == tag, _c12_I32(0), _c12_I32(1))
		if bad != 0:
			sFlag[0] = _c12_I32(1)
		_c12_cbar()
		done = _c12_cutlass.select_(sFlag[0] == 0, _c12_I32(1), _c12_I32(0))
		_c12_cbar()
		if done != 0:
			vals = _c12_cute.make_fragment_like(rx, _c12_F32)
			ss = _c12_F32(0.0)
			for i in _c12_cutlass.range_constexpr(_c12_cute.size(rx)):
				value = _c12_cute.arch.inline_ptx(_c12_UNTAG, write_only_types=[_c12_F32], read_only_args=[rx[i]])
				vals[i] = value
				ss = ss + value * value
			ss = _c12_cb_block_sum(ss, scratch)
			rstd = _c12_cute.math.rsqrt(ss / 4096 + _c12_F32(1e-05), fastmath=True)
			ro = _c12_cute.make_fragment_like(vals, _c12_F32)
			for i in _c12_cutlass.range_constexpr(_c12_cute.size(ro)):
				ro[i] = _c12_F32(_c12_cutlass.BFloat16(vals[i] * rstd * _c12_F32(rgn[i])))
			_c12_vstore(ro, mOut, tid, 4096, 256)


@_c12_cute.jit
def _c12_tile_out(tiled_mma: _c12_cute.TiledMma, acc: _c12_cute.Tensor, sP: _c12_cute.Tensor, buf: _c12_I32,
	warp: _c12_I32, lane: _c12_I32):
	tCsP = tiled_mma.get_slice(lane).partition_C(_c12_cute.local_tile(sP[None, None, warp, buf], (16, 8), (0, 0)))
	_c12_cute.autovec_copy(acc[None, None, (0, 0)], tCsP[None, None, 0])


@_c12_cute.jit
def _c12_route_fast(mLogits: _c12_cute.Tensor, rbias: _c12_cute.Tensor, start: _c12_I32,
	mW: _c12_cute.Tensor, mIds: _c12_cute.Tensor, mLocal: _c12_cute.Tensor, lane: _c12_I32):
	"""V23 CBRoute top-8 for one token (one warp) and the local ids: every pick is the largest score + bias, ties to"""
	U32 = _c12_cutlass.Uint32
	cg = _c12_cute.make_copy_atom(_c12_cute.nvgpu.CopyG2ROp(), _c12_F32, num_bits_per_copy=32,
		load_cache_mode=_c12_cute.nvgpu.LoadCacheMode.GLOBAL)
	rl = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), _c12_F32)
	_c12_cute.copy(cg, _c12_cute.make_tensor(mLogits.iterator + lane, _c12_cute.make_layout(8, stride=32)), rl)
	scores = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), _c12_F32)
	keys = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), U32)
	for i in _c12_cutlass.range_constexpr(8):
		z = rl[i] * 0.1767766952966369
		score = 1.0 / (1.0 + _c12_cute.math.exp2(-z * 1.4426950408889634, fastmath=True))
		scores[i] = score
		keys[i] = _c12_cute.arch.inline_ptx(_c12_KEY, write_only_types=[U32], read_only_args=[score + rbias[i]])
	denominator = _c12_F32(0.0)
	output_score = _c12_F32(0.0)
	output_id = _c12_I32(0)
	for pick in _c12_cutlass.range_constexpr(8):
		bk = U32(0)
		bi = _c12_I32(0)
		for i in _c12_cutlass.range_constexpr(8):
			gt = keys[i] > bk
			bi = _c12_cutlass.select_(gt, _c12_I32(i), bi)
			bk = _c12_cutlass.select_(gt, keys[i], bk)
		m = _c12_cute.arch.warp_redux_sync(bk, "umax")
		cand = _c12_cutlass.select_(bk == m, U32(lane + 32 * bi), U32(0xFFFFFFFF))
		win = _c12_I32(_c12_cute.arch.warp_redux_sync(cand, "umin"))
		iw = win // 32
		w = scores[0]
		for i in _c12_cutlass.range_constexpr(1, 8):
			w = _c12_cutlass.select_(iw == i, scores[i], w)
		selected_score = _c12_cute.arch.shuffle_sync(w, win % 32)
		denominator = denominator + selected_score
		output_id = _c12_cutlass.select_(lane == pick, win, output_id)
		output_score = _c12_cutlass.select_(lane == pick, selected_score, output_score)
		for i in _c12_cutlass.range_constexpr(8):
			keys[i] = _c12_cutlass.select_(lane + 32 * i == win, U32(0), keys[i])
	wv = output_score * (1.0 / (denominator + 1e-15))
	lv = (output_id - start + 256) % 256
	loc = _c12_cutlass.select_(lv < 32, lv, _c12_I32(-1))
	if lane < 8:
		mIds[lane] = output_id
		mW[lane] = wv
		mLocal[lane] = loc


@_c12_cute.kernel
def _c12_kernel(mWo: _c12_cute.Tensor, mWr: _c12_cute.Tensor, mWp: _c12_cute.Tensor, mX: _c12_cute.Tensor,
	mS: _c12_cute.Tensor, mAlpha: _c12_cute.Tensor, mBeta: _c12_cute.Tensor, mGain: _c12_cute.Tensor,
	mBias: _c12_cute.Tensor, mPreExp: _c12_cute.Tensor, mStart: _c12_cute.Tensor,
	mA: _c12_cute.Tensor, mS1: _c12_cute.Tensor, mLogits: _c12_cute.Tensor, mW: _c12_cute.Tensor,
	mIds: _c12_cute.Tensor, mLocal: _c12_cute.Tensor, mExpIn: _c12_cute.Tensor, mCtr: _c12_cute.Tensor,
	mEsc: _c12_cute.Tensor, mPT: _c12_cute.Tensor, b4o: _c12_I32, b4p: _c12_I32,
	NSM: _c12_cutlass.Constexpr[int], KN: _c12_cutlass.Constexpr[int]):
	NSLOT = _c12_NSLOT
	tid = _c12_cute.arch.thread_idx()[0]
	bid = _c12_cute.arch.block_idx()[0]
	lane = tid % 32
	warp = tid // 32
	smem = _c12_cutlass.memory.SmemAllocator()
	full = smem.allocate_array(_c12_I64, NSLOT, byte_alignment=8)
	empty = smem.allocate_array(_c12_I64, NSLOT, byte_alignment=8)
	xb = smem.allocate_array(_c12_I64, 2, byte_alignment=8)
	ring = smem.allocate_tensor(_c12_cutlass.Uint8, _c12_cute.make_layout(NSLOT * _c12_SLOT), byte_alignment=128)
	uni = smem.allocate_tensor(_c12_cutlass.Uint8, _c12_cute.make_layout(32768), byte_alignment=128)
	sX32 = _c12_cute.make_tensor(_c12_cute.recast_ptr(uni.iterator, dtype=_c12_F32), _c12_cute.make_layout(8192))
	sV = _c12_cute.make_tensor(_c12_cute.recast_ptr(uni.iterator, dtype=_c12_cutlass.BFloat16),
		_c12_cute.make_layout(8192))
	sP = _c12_cute.make_tensor(_c12_cute.recast_ptr(uni.iterator + 16384, dtype=_c12_F32),
		_c12_cute.make_layout((16, 8, 8, 2), stride=(1, 20, 160, 1280)))
	scratch = smem.allocate_tensor(_c12_F32, _c12_cute.make_layout(_c12_WARPS), byte_alignment=16)
	sJoin = smem.allocate_tensor(_c12_I32, _c12_cute.make_layout(4), byte_alignment=16)
	sRP = smem.allocate_tensor(_c12_F32, _c12_cute.make_layout(16), byte_alignment=16)
	sE = smem.allocate_tensor(_c12_I32, _c12_cute.make_layout(_c12_EWORDS), byte_alignment=16)
	sEf = _c12_cute.make_tensor(_c12_cute.recast_ptr(sE.iterator, dtype=_c12_F32), _c12_cute.make_layout(_c12_EWORDS))
	join_addr = _c12_I32(sJoin.iterator.toint())

	n_o = (_c12_O_TILES - bid + NSM - 1) // NSM
	n_r = _c12_n_rows(bid, NSM)
	n_p = 1 + _c12_cutlass.select_(bid >= 2 * NSM - _c12_P_TILES, _c12_I32(1), _c12_I32(0))
	n_slots = n_o + n_r + _c12_P_SLOTS * n_p
	ring_base = _c12_I32(ring.iterator.toint())

	if tid == 0:
		for j in _c12_cutlass.range_constexpr(NSLOT):
			_c12_cute.arch.mbarrier_init(full + j, 1)
			_c12_cute.arch.mbarrier_init(empty + j, _c12_CONSUMERS)
		_c12_cute.arch.mbarrier_init(xb, 1)
		_c12_cute.arch.mbarrier_init(xb + 1, 1)
		sJoin[0] = _c12_I32(0)
	_c12_cute.arch.mbarrier_init_fence()
	_c12_cute.arch.barrier()

	if warp == _c12_WARPS:
		if lane == 0:
			_c12_cute.arch.mbarrier_arrive_and_expect_tx(xb, _c12_EWORDS * 4)
			_c12_cute.arch.inline_ptx(_c12_BULK, read_only_args=[
				_c12_I32(sE.iterator.toint()), (mEsc.iterator + bid * _c12_EWORDS).toint(),
				_c12_I32(_c12_EWORDS * 4), _c12_I32(xb.toint())])
			pf = _c12_I32(0)
			last = _c12_cute.arch.globaltimer()
			for qq in _c12_cutlass.range(n_slots, unroll=1):
				if qq == 1:
					_c12_cute.arch.griddepcontrol_wait()
					_c12_cute.arch.mbarrier_arrive_and_expect_tx(xb + 1, _c12_ATT * 2)
					_c12_cute.arch.inline_ptx(_c12_BULK, read_only_args=[
						_c12_I32(uni.iterator.toint()), mX.iterator.toint(), _c12_I32(_c12_ATT * 2),
						_c12_I32((xb + 1).toint())])
				if qq >= NSLOT:
					if qq - NSLOT >= n_o:
						ok = _c12_cutlass.select_(_c12_cute.arch.mbarrier_test_wait(empty + qq % NSLOT, (qq // NSLOT - 1) % 2),
							_c12_I32(1), _c12_I32(0))
						while ok == 0:
							now = _c12_cute.arch.globaltimer()
							if (pf < n_slots) & (pf < qq + _c12_PFAH) & (now - last >= _c12_PFNS):
								_c12_prefetch(pf, bid, n_o, n_r, mWo, mWr, mWp, NSM)
								pf = pf + 1
								last = now
							ok = _c12_cutlass.select_(_c12_cute.arch.mbarrier_test_wait(empty + qq % NSLOT, (qq // NSLOT - 1) % 2),
								_c12_I32(1), _c12_I32(0))
					_c12_cute.arch.mbarrier_wait(empty + qq % NSLOT, (qq // NSLOT - 1) % 2)
				if qq >= n_o:
					lim = _c12_I32(_c12_INFLIGHT)
					if _c12_cute.arch.inline_ptx(_c12_LD_VOL_S, write_only_types=[_c12_I32],
						read_only_args=[join_addr]) != 0:
						lim = _c12_I32(1)
					if qq >= lim:
						qk = qq - lim
						_c12_cute.arch.mbarrier_wait(full + qk % NSLOT, (qk // NSLOT) % 2)
				_c12_issue(qq, bid, n_o, n_r, mWo, mWr, mWp, full, ring_base, NSM, NSLOT)
				pf = _c12_cutlass.select_(pf > qq, pf, qq + 1)
	elif warp == _c12_WARPS + 1:
		rbias9 = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), _c12_F32)
		_c12_cute.autovec_copy(_c12_cute.make_tensor(mBias.iterator + lane, _c12_cute.make_layout(8, stride=32)), rbias9)
		start9 = mStart[0]
		_c12_cute.arch.barrier(barrier_id=2, number_of_threads=_c12_CONSUMERS + 32)
		_c12_cute.arch.fence_acq_rel_gpu()
		last9 = _c12_I32(0)
		if lane == 0:
			old9 = _c12_cute.arch.atomic_add((mCtr.iterator + 1).llvm_ptr, _c12_I64(1), sem="acq_rel", scope="gpu")
			last9 = _c12_cutlass.select_(old9 % NSM == NSM - 1, _c12_I32(1), _c12_I32(0))
		last9 = _c12_cute.arch.shuffle_sync(last9, 0)
		if last9 != 0:
			_c12_cute.arch.fence_acq_rel_gpu()
			_c12_route_fast(mLogits, rbias9, start9, mW, mIds, mLocal, lane)
		_c12_cute.arch.griddepcontrol_launch_dependents()
	else:
		rs = _c12_vcopy(mS, tid, 8192, 256, False)
		ra = _c12_vcopy(mAlpha, tid, 8192, 256, False)
		rb = _c12_vcopy(mBeta, tid, 8192, 256, False)
		rg = _c12_vcopy(mGain, tid, 8192, 256, False)
		rgn = _c12_vcopy(mPreExp, tid, 4096, 256, False)
		_c12_cute.arch.griddepcontrol_wait()
		_c12_cute.arch.mbarrier_wait(xb + 1, 0)
		_c12_cute.arch.mbarrier_wait(xb, 0)
		_c12_cbar()

		tiled_mma = _c12_cute.make_tiled_mma(_c12_cute.nvgpu.warp.MmaF16BF16Op(_c12_cutlass.BFloat16, _c12_F32,
			(16, 8, 16)))
		acc = _c12_cute.logical_divide(tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 8))),
			(None, None, 1))
		rX = _c12_cute.make_rmem_tensor(((8, 1), 1), _c12_cutlass.BFloat16)
		rX.fill(0.0)
		ringU = _c12_cute.make_tensor(_c12_cute.recast_ptr(ring.iterator, dtype=_c12_cutlass.Uint32),
			_c12_cute.make_layout(NSLOT * _c12_SLOT // 4))

		q = _c12_I32(0)
		for t in _c12_cutlass.range(n_o, unroll=1):
			s = q % NSLOT
			_c12_cute.arch.mbarrier_wait(full + s, (q // NSLOT) % 2)
			acc.fill(0.0)
			for i in _c12_cutlass.range_constexpr(4):
				_c12_warp_step_c(tiled_mma, acc, ringU, s, i, sV, 8 * lane + 256 * i + 32 * warp, lane, warp, rX, b4o)
			_c12_cute.arch.mbarrier_arrive(empty + s)
			_c12_tile_out(tiled_mma, acc, sP, t % 2, warp, lane)
			_c12_cbar()
			_c12_tile_reduce_e(sP, t % 2, tid, mA, (bid + NSM * t) * 16, sE, sEf, t * 16, sV)
			q = q + 1

		_c12_cbar()
		if tid == 0:
			_c12_cute.arch.inline_ptx(_c12_ST_VOL_S, read_only_args=[join_addr, _c12_I32(1)])
			ctr_addr = mCtr.iterator.toint()
			old = _c12_cute.arch.atomic_add(mCtr.iterator.llvm_ptr, _c12_I64(1), sem="acq_rel", scope="gpu")
			target = old - old % NSM + NSM
			seen = old + 1
			while seen < target:
				seen = _c12_cute.arch.inline_ptx(_c12_LD_ACQ64, write_only_types=[_c12_I64], read_only_args=[ctr_addr])
			sJoin[2] = _c12_I32((old // NSM + 1) % 65536)
		_c12_cbar()
		vals = _c12_boundary_tail(rs, ra, rb, rg, mA, scratch, mS1, tid // 2 == bid)
		_c12_vstore(vals, sX32, tid, 8192, 256)
		_c12_cbar()

		hsw = (lane >> 2) & 1
		xh = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(32), _c12_F32)
		ringFF = _c12_cute.make_tensor(_c12_cute.recast_ptr(ring.iterator, dtype=_c12_F32),
			_c12_cute.make_layout(NSLOT * _c12_SLOT // 4))
		for step in _c12_cutlass.range_constexpr(4):
			xb0 = 1024 * warp + 256 * step + 8 * lane
			xa4 = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(4), _c12_F32)
			xb4 = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(4), _c12_F32)
			_c12_cute.autovec_copy(_c12_cute.make_tensor(sX32.iterator + _c12_cute.assume(xb0 + 4 * hsw, divby=4),
				_c12_cute.make_layout(4)), xa4)
			_c12_cute.autovec_copy(_c12_cute.make_tensor(sX32.iterator + _c12_cute.assume(xb0 + 4 - 4 * hsw, divby=4),
				_c12_cute.make_layout(4)), xb4)
			for jj in _c12_cutlass.range_constexpr(4):
				xh[jj + 8 * step] = _c12_cutlass.select_(hsw == 1, xb4[jj], xa4[jj])
				xh[jj + 4 + 8 * step] = _c12_cutlass.select_(hsw == 1, xa4[jj], xb4[jj])
		for rr in _c12_cutlass.range(n_r, unroll=1):
			s = q % NSLOT
			_c12_cute.arch.mbarrier_wait(full + s, (q // NSLOT) % 2)
			racc = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(8), _c12_F32)
			racc.fill(0.0)
			for step in _c12_cutlass.range_constexpr(4):
				wb = s * (_c12_SLOT // 4) + 1024 * warp + 256 * step + 8 * lane
				ra4 = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(4), _c12_F32)
				rb4 = _c12_cute.make_rmem_tensor(_c12_cute.make_layout(4), _c12_F32)
				_c12_cute.autovec_copy(_c12_cute.make_tensor(ringFF.iterator + _c12_cute.assume(wb + 4 * hsw, divby=4),
					_c12_cute.make_layout(4)), ra4)
				_c12_cute.autovec_copy(_c12_cute.make_tensor(ringFF.iterator + _c12_cute.assume(wb + 4 - 4 * hsw, divby=4),
					_c12_cute.make_layout(4)), rb4)
				for jj in _c12_cutlass.range_constexpr(4):
					w_lo = _c12_cutlass.select_(hsw == 1, rb4[jj], ra4[jj])
					w_hi = _c12_cutlass.select_(hsw == 1, ra4[jj], rb4[jj])
					racc[jj] = _c12_fma(w_lo, xh[jj + 8 * step], racc[jj])
					racc[jj + 4] = _c12_fma(w_hi, xh[jj + 4 + 8 * step], racc[jj + 4])
			_c12_cute.arch.mbarrier_arrive(empty + s)
			value = _c12_F32(0.0)
			for j in _c12_cutlass.range_constexpr(8):
				value += racc[j]
			value = _c12_cute.arch.warp_reduction_sum(value)
			if lane == 0:
				sRP[rr * 8 + warp] = value
			q = q + 1
		_c12_cbar()
		if tid < n_r:
			logit = _c12_F32(0.0)
			for sp in _c12_cutlass.range_constexpr(8):
				logit += sRP[tid * 8 + sp]
			mLogits[_c12_cutlass.select_(tid == 0, bid, _c12_second_row(bid, NSM))] = logit
		for j in _c12_cutlass.range_constexpr(_c12_cute.size(vals)):
			vals[j] = _c12_bf(vals[j])
		_c12_cbar()
		_c12_vstore(vals, sV, tid, 8192, 256)
		_c12_cbar()
		_c12_cute.arch.barrier_arrive(barrier_id=2, number_of_threads=_c12_CONSUMERS + 32)
		if tid == 0:
			_c12_cute.arch.inline_ptx(_c12_ST_VOL_S, read_only_args=[join_addr, _c12_I32(0)])

		for pt in _c12_cutlass.range(n_p, unroll=1):
			acc.fill(0.0)
			buf = (n_o + pt) % 2
			for j in _c12_cutlass.range_constexpr(_c12_P_SLOTS):
				s = q % NSLOT
				_c12_cute.arch.mbarrier_wait(full + s, (q // NSLOT) % 2)
				for i in _c12_cutlass.range_constexpr(4):
					_c12_warp_step_c(tiled_mma, acc, ringU, s, i, sV, 8 * lane + 256 * (4 * j + i) + 32 * warp, lane,
						warp, rX, b4p)
				_c12_cute.arch.mbarrier_arrive(empty + s)
				q = q + 1
			_c12_tile_out(tiled_mma, acc, sP, buf, warp, lane)
			_c12_cbar()
			_c12_tile_reduce_t(sP, buf, tid, (bid + pt * (_c12_P_TILES - NSM)) * 16, sE, sEf, 64 + 16 * pt, sV, mPT,
				sJoin[2])

		if _c12_cutlass.const_expr(KN == 0):   # KN (K16): d1m builds the token row itself
			if bid == 0:
				_c12_norm_poll(mPT, sJoin[2], rgn, mExpIn, scratch,
					_c12_cute.make_tensor(sJoin.iterator + 3, _c12_cute.make_layout(1)), tid)


@_c12_cute.jit
def _c12_launch(wo: _c12_cute.Pointer, wr: _c12_cute.Pointer, wp: _c12_cute.Pointer, x: _c12_cute.Pointer,
	s: _c12_cute.Pointer, alpha: _c12_cute.Pointer, beta: _c12_cute.Pointer, gain: _c12_cute.Pointer,
	bias: _c12_cute.Pointer, preexp: _c12_cute.Pointer, start: _c12_cute.Pointer, a: _c12_cute.Pointer,
	s1: _c12_cute.Pointer, logits: _c12_cute.Pointer, w: _c12_cute.Pointer, ids: _c12_cute.Pointer,
	local: _c12_cute.Pointer, expin: _c12_cute.Pointer, ctr: _c12_cute.Pointer, esc: _c12_cute.Pointer,
	ptag: _c12_cute.Pointer, b4o: _c12_I32, b4p: _c12_I32, stream: _c12_cuda.CUstream,
	NSM: _c12_cutlass.Constexpr[int], KN: _c12_cutlass.Constexpr[int]):
	L = _c12_cute.make_layout
	T = _c12_cute.make_tensor
	_c12_kernel(T(wo, L(_c12_HIDDEN * _c12_ATT * 3 // 2)), T(wr, L(_c12_NE * _c12_HIDDEN * 4)),
		T(wp, L(_c12_DEXP * _c12_HIDDEN * 3 // 2)), T(x, L(_c12_ATT)), T(s, L(_c12_HIDDEN)),
		T(alpha, L(_c12_HIDDEN)), T(beta, L(_c12_HIDDEN)), T(gain, L(_c12_HIDDEN)), T(bias, L(_c12_NE)),
		T(preexp, L(_c12_DEXP)), T(start, L(1)), T(a, L(_c12_HIDDEN)), T(s1, L(_c12_HIDDEN)),
		T(logits, L(_c12_NE)), T(w, L(8)), T(ids, L(8)), T(local, L(8)), T(expin, L(_c12_DEXP)),
		T(ctr, L(4)), T(esc, L(NSM * _c12_EWORDS)), T(ptag, L(_c12_DEXP)), b4o, b4p, NSM, KN).launch(
		grid=[NSM, 1, 1], block=[_c12_THREADS, 1, 1], stream=stream, use_pdl=True)


_c12_DTYPES = ('u8', 'u8', 'u8', 'bf16', 'f32', 'f32', 'f32', 'bf16', 'f32', 'bf16', 'i32', 'bf16', 'f32', 'f32',
	'f32', 'i32', 'i32', 'bf16', 'i64', 'i32', 'i32')
_c12_CUTE = {'u8': _c12_cutlass.Uint8, 'bf16': _c12_cutlass.BFloat16, 'f32': _c12_cutlass.Float32,
	'i32': _c12_cutlass.Int32, 'i64': _c12_cutlass.Int64}
_c12_COMPILED = {}


def _c12_ptr(dtype, value):
	return _c12_make_ptr(dtype, value, _c12_cute.AddressSpace.gmem, assumed_align=16)


def _c12_compress(w):
	"""BF16 W [N, K] -> (slots uint8 [N/16 * K/1024 * CSLOT], base4, escapes (rows, cols, delta FP32)), or None.
    Window choice and code/escape rule as the public `bfp_sk2_compress` (vjeux f35a41e, Apache-2.0); packing ours:
    slot (16-row tile t, K block j) = low bytes [warp 8][step 4][lane 32][16] then codes [warp][step][lane][8 B],
    lane = 4 g + q and element j = 8 r + v of W[16 t + g + 8 r, 1024 j + 256 step + 32 warp + 8 q + v]."""
	n, k = w.shape
	assert w.dtype == _c12_torch.bfloat16 and w.is_contiguous() and n % 16 == 0 and k % 1024 == 0
	bits = w.view(_c12_torch.int16).to(_c12_torch.int32) & 0xFFFF
	e71 = (bits >> 8) & 0x7F
	sign = bits >> 15
	hist = _c12_torch.bincount(e71.flatten(), minlength=128)
	base = int(_c12_torch.stack([hist[b:b + 8].sum() for b in range(121)]).argmax())
	o = (e71 - base).clamp(0, 7)
	code = (sign << 3) | o
	esc = (e71 < base) | (e71 > base + 7)
	dec = (((sign << 15) | ((base + o) << 8) | (bits & 0xFF)) & 0xFFFF).to(_c12_torch.int32)
	dec = _c12_torch.where(dec >= 32768, dec - 65536, dec).to(_c12_torch.int16).view(_c12_torch.bfloat16).float()
	rows, cols = esc.nonzero(as_tuple=True)
	delta = (w.float() - dec)[rows, cols].contiguous()
	if not bool((dec[rows, cols] + delta == w.float()[rows, cols]).all()):
		return None
	assert bool((dec[~esc] == w.float()[~esc]).all())

	def perm(t):
		v = t.reshape(n // 16, 2, 8, k // 1024, 4, 8, 4, 8)
		return v.permute(0, 3, 5, 4, 2, 6, 1, 7).reshape(n // 16, k // 1024, 8, 4, 32, 16)
	low = perm(bits & 0xFF).to(_c12_torch.uint8)
	c = perm(code).to(_c12_torch.uint8)
	codes = c[..., 0::2] | (c[..., 1::2] << 4)
	slots = _c12_torch.cat([low.reshape(n // 16, k // 1024, 16384), codes.reshape(n // 16, k // 1024, 8192)], -1)
	return slots.contiguous().view(-1), base * 0x01010101, (rows, cols, delta)


def _c12_escape_blob(esc_o, esc_p, nsm, device):
	"""Per-CTA escape blob [nsm, EWORDS] int32 (offsets of 96 local rows: o tiles bid + nsm t -> rows 16 t + r,"""
	blob = _c12_torch.zeros(nsm, _c12_EWORDS, dtype=_c12_torch.int32)
	ents = [[] for _ in range(nsm)]
	for (rows, cols, delta), is_o in ((esc_o, True), (esc_p, False)):
		for r, kk, d in zip(rows.tolist(), cols.tolist(), delta.view(_c12_torch.int32).tolist()):
			tile = r // 16
			if is_o:
				cta, lrow = tile % nsm, 16 * (tile // nsm) + r % 16
			else:
				pt = 0 if tile < nsm else 1
				cta, lrow = tile - pt * (_c12_P_TILES - nsm), 64 + 16 * pt + r % 16
			ents[cta].append((lrow, kk, d))
	for cta, e in enumerate(ents):
		if len(e) > _c12_ECAP:
			return None
		e.sort()
		counts = [0] * (_c12_EROWS + 1)
		for lrow, _, _ in e:
			counts[lrow + 1] += 1
		for i in range(_c12_EROWS):
			counts[i + 1] += counts[i]
		blob[cta, :_c12_EROWS + 1] = _c12_torch.tensor(counts, dtype=_c12_torch.int32)
		for j, (_, kk, d) in enumerate(e):
			blob[cta, _c12_EOFF + j] = kk
			blob[cta, _c12_EOFF + _c12_ECAP + j] = d
	return blob.to(device).contiguous()


class _c12_T1:
	"""Prepared T1 state + callable: 12-bit o/pooler slots + per-CTA escape blobs; the FP32 router, its bias"""

	def __init__(self, o, pooler, router, router_bias, alpha, beta, pre_ffn_eff, pre_expert_eff):
		device = o.device
		assert o.shape == (_c12_HIDDEN, _c12_ATT) and pooler.shape == (_c12_DEXP, _c12_HIDDEN)
		for t, shape, dt in ((router, (_c12_NE, _c12_HIDDEN), _c12_torch.float32),
			(router_bias, (_c12_NE,), _c12_torch.float32),
			(alpha, (_c12_HIDDEN,), _c12_torch.float32), (beta, (_c12_HIDDEN,), _c12_torch.float32),
			(pre_ffn_eff, (_c12_HIDDEN,), _c12_torch.bfloat16),
			(pre_expert_eff, (_c12_DEXP,), _c12_torch.bfloat16)):
			assert tuple(t.shape) == shape and t.dtype == dt and t.is_contiguous() and t.data_ptr() % 16 == 0
		co, cp = _c12_compress(o.contiguous()), _c12_compress(pooler.contiguous())
		if co is None or cp is None:
			raise ValueError('weights not 12-bit compressible')
		self.wo, self.b4o, esc_o = co
		self.wp, self.b4p, esc_p = cp
		self.router, self.bias, self.alpha, self.beta = router, router_bias, alpha, beta
		self.gain, self.preexp = pre_ffn_eff, pre_expert_eff
		self.nsm = _c12_torch.cuda.get_device_properties(device).multi_processor_count
		nsm = self.nsm
		assert nsm <= _c12_P_TILES <= 2 * nsm and _c12_O_TILES <= 4 * nsm and nsm <= _c12_NE <= 2 * nsm
		assert (2 * nsm - _c12_P_TILES) + (2 * nsm - _c12_NE) <= nsm
		self.esc = _c12_escape_blob(esc_o, esc_p, nsm, device)
		if self.esc is None:
			raise ValueError('too many escapes for one CTA')
		self.n_escapes = (int(esc_o[0].numel()), int(esc_p[0].numel()))
		self._build()

	def _build(self):
		"""The join counters and tagged pooled words (both persist across calls) and the compiled launch."""
		device = self.wo.device
		self.ctr = _c12_torch.zeros(4, dtype=_c12_torch.int64, device=device)
		self.ptag = _c12_torch.zeros(_c12_DEXP, dtype=_c12_torch.int32, device=device)
		if self.nsm not in _c12_COMPILED:
			ptrs = [_c12_ptr(_c12_CUTE[d], 16) for d in _c12_DTYPES]
			_c12_COMPILED[self.nsm] = _c12_cute.compile(_c12_launch, *ptrs, _c12_I32(0), _c12_I32(0),
				_c12_cuda.CUstream(0), self.nsm, 0)
		self.fn = _c12_COMPILED[self.nsm]

	@staticmethod
	def eligible(attn, stream, local_start):
		return (attn.shape == (1, _c12_ATT) and attn.dtype == _c12_torch.bfloat16 and attn.is_contiguous()
			and stream.shape == (1, _c12_HIDDEN) and stream.dtype == _c12_torch.float32 and stream.is_contiguous()
			and local_start.dtype == _c12_torch.int32 and local_start.numel() == 1
			and attn.data_ptr() % 16 == 0 and stream.data_ptr() % 16 == 0 and local_start.data_ptr() % 4 == 0)

	def __call__(self, attn, stream, local_start):
		dev = attn.device
		E = _c12_torch.empty
		a = E((1, _c12_HIDDEN), device=dev, dtype=_c12_torch.bfloat16)
		s1 = E((1, _c12_HIDDEN), device=dev, dtype=_c12_torch.float32)
		logits = E((1, _c12_NE), device=dev, dtype=_c12_torch.float32)
		w = E((1, 8), device=dev, dtype=_c12_torch.float32)
		ids = E((1, 8), device=dev, dtype=_c12_torch.int32)
		local = E((1, 8), device=dev, dtype=_c12_torch.int32)
		expin = E((1, _c12_DEXP), device=dev, dtype=_c12_torch.bfloat16)
		tensors = (self.wo, self.router, self.wp, attn, stream, self.alpha, self.beta, self.gain, self.bias,
			self.preexp, local_start, a, s1, logits, w, ids, local, expin, self.ctr, self.esc, self.ptag)
		ptrs = [_c12_ptr(_c12_CUTE[d], t.data_ptr()) for d, t in zip(_c12_DTYPES, tensors)]
		self.fn(*ptrs, _c12_I32(self.b4o), _c12_I32(self.b4p),
			_c12_cuda.CUstream(_c12_torch.cuda.current_stream().cuda_stream))
		return s1, expin, w, ids, local, None


def _c12_after_attention(data, state, o_in, gate, T):
	"""o projection onwards: residual boundary, router, experts, unpooler, final boundary."""
	if not (T == 1 and gate is None and (state.get('c12_t1') is not None) and _c12_T1.eligible(o_in, data['stream'], data['local_start'])):
		return _c12_previous_after_attention(data, state, o_in, gate, T)
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	gv = state.get('gluev2', {})
	v2 = gv.get(T, gv.get(_bucket(T), False)) if FORCE_GLUEV2 is None else FORCE_GLUEV2
	_C12V_ARM[0] = 0
	s1, xm, wts, ids, lids, _c12_fold = state['c12_t1'](o_in, data['stream'], data['local_start'])
	moe = _pick_expert_backend(state['moe_pick'].get(T, state['moe_pick'].get(_bucket(T), 'agent')), marlin_available=state['bank'] is not None, agent_available=state['ma_ok'])
	use_marlin = moe == 'marlin'
	use_ma = moe == 'agent'
	if not (use_marlin or use_ma):
		raise RuntimeError("no expert backend: neither the moe agent's kernel nor SGLang's Marlin is available")
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state['ma_w'], state['ma_scratch'], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state['nsm'])
	elif use_marlin:
		m = _marlin_experts(xm, wts, lids, state)
	wu = state['unpool_slice'] if T <= 8 else state['unpool']
	P, S = dense(m, wu, T, state, 'un')
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if v2:
		fbuf = torch.zeros((T, HIDDEN), **f32)
		sums2 = torch.zeros((T, 4), **f32)
		BC2 = 1024
		_bnd2_sums[T, HIDDEN // BC2](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], fbuf, sums2, BC=BC2, num_warps=8)
		_bnd2_apply[T, HIDDEN // BC2](fbuf, sums2, s1, state['gate2'], state['gate2'], state['g_next'], s2, out, N=HIDDEN, BC=BC2, num_warps=8)
	else:
		_boundary2[T,](P, S, T, nu, s1, state['gate2'], state['gate2'], state['g_postffn'], state['g_next'], s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return (out, s2, ids)

_c12_previous_after_attention = _after_attention
_after_attention = _c12_after_attention

_c12_previous_prepare = prepare


def prepare(weights):
	state = _c12_previous_prepare(weights)
	state['c12_t1'] = _c12_prepare_t1(weights)
	return state
_NT_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define NT_DI __device__ __forceinline__
typedef __nv_bfloat16 nt_bf16;
NT_DI float nt_mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NT_DI float nt_add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NT_DI float nt_fma(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
NT_DI float nt_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
NT_DI float nt_ex2(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
NT_DI float nt_rsqrt(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
NT_DI float nt_sqrt(float a) { float r; asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
NT_DI float nt_max(float a, float b) { float r; asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
#define NT_C(x) __uint_as_float(x##u)
#define NT_ONE NT_C(0x3F800000)
#define NT_LOG2E NT_C(0x3FB8AA3B)
#define NT_NLOG2E NT_C(0xBFB8AA3B)
NT_DI void nt_pdl_entry() {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
NT_DI float nt_bf2f(uint32_t h) { return __uint_as_float(h << 16); }
NT_DI void nt_unpack8(uint4 v, float (&o)[8]) {
	o[0] = nt_bf2f(v.x & 0xFFFFu); o[1] = nt_bf2f(v.x >> 16); o[2] = nt_bf2f(v.y & 0xFFFFu); o[3] = nt_bf2f(v.y >> 16);
	o[4] = nt_bf2f(v.z & 0xFFFFu); o[5] = nt_bf2f(v.z >> 16); o[6] = nt_bf2f(v.w & 0xFFFFu); o[7] = nt_bf2f(v.w >> 16);
}
NT_DI void nt_ldw8(const nt_bf16* p, float (&o)[8]) { nt_unpack8(__ldg(reinterpret_cast<const uint4*>(p)), o); }
NT_DI void nt_ld8(const nt_bf16* p, float (&o)[8]) { nt_unpack8(*reinterpret_cast<const uint4*>(p), o); }
NT_DI void nt_ld8(const float* p, float (&o)[8]) {
	const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
NT_DI void nt_ldw8f(const float* p, float* o) {
	const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
NT_DI uint32_t nt_pk(float lo, float hi) {
	__nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
NT_DI void nt_st8(nt_bf16* p, const float* v) {
	*reinterpret_cast<uint4*>(p) = make_uint4(nt_pk(v[0], v[1]), nt_pk(v[2], v[3]), nt_pk(v[4], v[5]), nt_pk(v[6], v[7]));
}
NT_DI void nt_st8(float* p, const float* v) {
	reinterpret_cast<float4*>(p)[0] = make_float4(v[0], v[1], v[2], v[3]);
	reinterpret_cast<float4*>(p)[1] = make_float4(v[4], v[5], v[6], v[7]);
}
NT_DI void nt_gate(float wr, float& alpha, float& beta) {
	float w = nt_div(wr, NT_C(0x3E99999A));
	beta = nt_div(NT_ONE, nt_add(nt_ex2(nt_mul(w, NT_NLOG2E)), NT_ONE));
	float sm = nt_div(NT_ONE, nt_add(nt_ex2(nt_mul(w, NT_LOG2E)), NT_ONE));
	alpha = nt_sqrt(nt_max(nt_mul(nt_add(beta, NT_ONE), sm), NT_C(0x3A83126F)));
}
NT_DI float nt_sq16(const float (&x)[16]) {
	float p[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) p[k] = nt_fma(x[2 * k], x[2 * k], nt_mul(x[2 * k + 1], x[2 * k + 1]));
	return nt_add(nt_add(nt_add(p[0], p[1]), nt_add(p[2], p[3])), nt_add(nt_add(p[4], p[5]), nt_add(p[6], p[7])));
}
NT_DI float nt_warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = nt_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
template <int NW> NT_DI float nt_cross_warp(float* red, int lane) {
	float u = red[lane & (NW - 1)];
#pragma unroll
	for (int o = NW / 2; o > 0; o >>= 1) u = nt_add(u, __shfl_xor_sync(0xFFFFFFFFu, u, o));
	return u;
}
__global__ void __launch_bounds__(512) nt_gate_ab_k(const nt_bf16* __restrict__ gate, float* ab) {
	const int e = blockIdx.x * 512 + threadIdx.x;
	float a, b;
	nt_gate(nt_bf2f(reinterpret_cast<const unsigned short*>(gate)[e]), a, b);
	ab[e] = a;
	ab[8192 + e] = b;
}
template <typename PT, bool B2, bool AB, bool CO>
__global__ void __launch_bounds__(512, 1) nt_boundary_k(const PT* P, int S, int T, int NU, const float* sin,
		const nt_bf16* __restrict__ gate, const float* __restrict__ ab, const nt_bf16* __restrict__ gpost,
		const nt_bf16* __restrict__ gain, float* sout, nt_bf16* hout) {
	__shared__ float red[2][16];
	__shared__ __align__(16) float stg[CO ? 16 : 1][CO ? 256 : 4];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	float al[16], be[16], st[16];
	uint4 gwp[2], gpp[2];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const int e0 = r * 4096 + tid * 8;
		gwp[r] = __ldg(reinterpret_cast<const uint4*>(gain + e0));
		if (B2) gpp[r] = __ldg(reinterpret_cast<const uint4*>(gpost + e0));
		nt_ld8(sin + (size_t)t * 8192 + e0, *reinterpret_cast<float(*)[8]>(st + r * 8));
		if (AB) {
			nt_ldw8f(ab + e0, al + r * 8);
			nt_ldw8f(ab + 8192 + e0, be + r * 8);
		} else {
			float w[8];
			nt_ldw8(gate + e0, w);
#pragma unroll
			for (int j = 0; j < 8; ++j) nt_gate(w[j], al[r * 8 + j], be[r * 8 + j]);
		}
	}
	nt_pdl_entry();
	const int ld = B2 ? NU : 8192;
	float x[16];
#pragma unroll
	for (int i = 0; i < 16; ++i) x[i] = 0.0f;
	for (int s = 0; s < S; ++s) {
		const PT* base = P + ((size_t)s * T + t) * ld;
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			const int e0 = r * 4096 + tid * 8;
			float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			if (!B2 || e0 < NU) nt_ld8(base + e0, p);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = nt_add(x[r * 8 + j], p[j]);
		}
	}
	if (B2) {
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float q[8];
			nt_unpack8(gpp[r], q);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = nt_mul(nt_add(q[j], NT_ONE), x[r * 8 + j]);
		}
	}
	float v = nt_warp_sum(nt_sq16(x));
	if (lane == 0) red[0][warp] = v;
	__syncthreads();
	const float r1 = nt_rsqrt(nt_add(nt_div(nt_cross_warp<16>(red[0], lane), NT_C(0x46000000)), NT_C(0x322BCC77)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
#pragma unroll
		for (int j = 0; j < 8; ++j)
			x[r * 8 + j] = nt_fma(al[r * 8 + j], st[r * 8 + j], nt_mul(be[r * 8 + j], nt_mul(x[r * 8 + j], r1)));
		float* row = sout + (size_t)t * 8192 + r * 4096;
		if (CO) {
			float* w = stg[warp];
			reinterpret_cast<float4*>(w + lane * 8)[0] = make_float4(x[r * 8], x[r * 8 + 1], x[r * 8 + 2], x[r * 8 + 3]);
			reinterpret_cast<float4*>(w + lane * 8)[1] = make_float4(x[r * 8 + 4], x[r * 8 + 5], x[r * 8 + 6], x[r * 8 + 7]);
			__syncwarp();
			const float4 a = reinterpret_cast<const float4*>(w)[lane], b = reinterpret_cast<const float4*>(w)[32 + lane];
			__syncwarp();
			reinterpret_cast<float4*>(row + warp * 256)[lane] = a;
			reinterpret_cast<float4*>(row + warp * 256)[32 + lane] = b;
		} else {
			nt_st8(row + tid * 8, x + r * 8);
		}
	}
	v = nt_warp_sum(nt_sq16(x));
	if (lane == 0) red[1][warp] = v;
	__syncthreads();
	const float r2 = nt_rsqrt(nt_add(nt_div(nt_cross_warp<16>(red[1], lane), NT_C(0x46000000)), NT_C(0x3727C5AC)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		float g[8];
		nt_unpack8(gwp[r], g);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[r * 8 + j] = nt_mul(nt_mul(x[r * 8 + j], r2), nt_add(g[j], NT_ONE));
		nt_st8(hout + (size_t)t * 8192 + r * 4096 + tid * 8, x + r * 8);
	}
}
NT_DI uint32_t nt_key(float f) {
	if (f == 0.0f) f = 0.0f;
	uint32_t u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
template <bool SPLIT>
__global__ void __launch_bounds__(288, 1) nt_route_k(const void* Pv, const float* L, int S, int T,
		const float* __restrict__ bias, const nt_bf16* __restrict__ gpre, int* ids, float* wts, nt_bf16* xout,
		const int* __restrict__ ls, int* lids) {
	__shared__ float red[8];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	if (warp < 8) {
		float g1[16];
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float g[8];
			nt_ldw8(gpre + r * 2048 + tid * 8, g);
#pragma unroll
			for (int j = 0; j < 8; ++j) g1[r * 8 + j] = nt_add(g[j], NT_ONE);
		}
		nt_pdl_entry();
		float x[16];
		if (SPLIT) {
			const nt_bf16* pooled = reinterpret_cast<const nt_bf16*>(Pv) + (size_t)t * 4096;
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				float p[8];
				nt_ld8(pooled + r * 2048 + tid * 8, p);
#pragma unroll
				for (int j = 0; j < 8; ++j) x[r * 8 + j] = p[j];
			}
		} else {
#pragma unroll
			for (int i = 0; i < 16; ++i) x[i] = 0.0f;
			for (int s = 0; s < S; ++s) {
				const float* b = reinterpret_cast<const float*>(Pv) + ((size_t)s * T + t) * 4608;
#pragma unroll
				for (int r = 0; r < 2; ++r) {
					float p[8];
					nt_ld8(b + r * 2048 + tid * 8, p);
#pragma unroll
					for (int j = 0; j < 8; ++j) x[r * 8 + j] = nt_add(x[r * 8 + j], p[j]);
				}
			}
		}
		float v = nt_warp_sum(nt_sq16(x));
		if (lane == 0) red[warp] = v;
		asm volatile("bar.sync 1, 256;" ::: "memory");
		const float rs = nt_rsqrt(nt_add(nt_div(nt_cross_warp<8>(red, lane), NT_C(0x45800000)), NT_C(0x3727C5AC)));
#pragma unroll
		for (int i = 0; i < 16; ++i) x[i] = nt_mul(g1[i], nt_mul(rs, x[i]));
#pragma unroll
		for (int r = 0; r < 2; ++r) nt_st8(xout + (size_t)t * 4096 + r * 2048 + tid * 8, x + r * 8);
		return;
	}
	float bv[8];
	{
		float4 a = __ldg(reinterpret_cast<const float4*>(bias) + lane * 2);
		float4 b = __ldg(reinterpret_cast<const float4*>(bias) + lane * 2 + 1);
		bv[0] = a.x; bv[1] = a.y; bv[2] = a.z; bv[3] = a.w; bv[4] = b.x; bv[5] = b.y; bv[6] = b.z; bv[7] = b.w;
	}
	const int lsv = __ldg(ls);
	nt_pdl_entry();
	float lg[8];
	if (SPLIT) {
		nt_ld8(L + (size_t)t * 256 + lane * 8, lg);
	} else {
#pragma unroll
		for (int j = 0; j < 8; ++j) lg[j] = 0.0f;
		for (int s = 0; s < S; ++s) {
			const float* b = reinterpret_cast<const float*>(Pv) + ((size_t)s * T + t) * 4608;
			float hi[8], lo[8];
			nt_ld8(b + 4096 + lane * 8, hi);
			nt_ld8(b + 4352 + lane * 8, lo);
#pragma unroll
			for (int j = 0; j < 8; ++j) lg[j] = nt_add(lg[j], nt_add(hi[j], lo[j]));
		}
	}
	float sc[8];
	uint32_t key[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		sc[j] = nt_div(NT_ONE, nt_add(nt_ex2(nt_mul(nt_mul(lg[j], NT_C(0xBE3504F3)), NT_LOG2E)), NT_ONE));
		key[j] = nt_key(nt_add(sc[j], bv[j]));
	}
	uint32_t bk = 0; int bj = 0;
#pragma unroll
	for (int j = 0; j < 8; ++j) if (key[j] > bk) { bk = key[j]; bj = j; }
	int myid = 0; float myw = 0.0f;
#pragma unroll
	for (int k = 0; k < 8; ++k) {
		const uint32_t m = __reduce_max_sync(0xFFFFFFFFu, bk);
		const uint32_t win = __reduce_min_sync(0xFFFFFFFFu, bk == m ? (uint32_t)(lane * 8 + bj) : 0xFFFFFFFFu);
		const int owner = (int)(win >> 3), jw = (int)(win & 7);
		float w = sc[0];
#pragma unroll
		for (int j = 1; j < 8; ++j) w = jw == j ? sc[j] : w;
		w = __shfl_sync(0xFFFFFFFFu, w, owner);
		if (lane == k) { myid = (int)win; myw = w; }
		if (lane == owner) {
#pragma unroll
			for (int j = 0; j < 8; ++j) if (j == jw) key[j] = 0u;
			bk = 0; bj = 0;
#pragma unroll
			for (int j = 0; j < 8; ++j) if (key[j] > bk) { bk = key[j]; bj = j; }
		}
	}
	float sum = nt_add(myw, __shfl_xor_sync(0xFFFFFFFFu, myw, 4));
	sum = nt_add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 2));
	sum = nt_add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 1));
	if (lane < 8) {
		ids[t * 8 + lane] = myid;
		wts[t * 8 + lane] = nt_div(myw, nt_add(sum, NT_C(0x26901D7D)));
		const int lid = (myid - lsv + 256) % 256;
		lids[t * 8 + lane] = lid < 32 ? lid : -1;
	}
}
// rmsnorm per 64-wide head of x (BF16 [T, 1024]) * sigmoid(gate) (FP32 [T, 1024]) -> BF16. 128 threads:
__global__ void __launch_bounds__(128) nt_normgate_k(const nt_bf16* X, const float* G, nt_bf16* out) {
	const int t = blockIdx.x, tid = threadIdx.x;
	nt_pdl_entry();
	const size_t o = (size_t)t * 1024 + (tid >> 3) * 64 + (tid & 7) * 8;
	float x[8], g[8];
	nt_ld8(X + o, x);
	nt_ld8(G + o, g);
	float p0 = nt_fma(x[0], x[0], nt_mul(x[1], x[1])), p1 = nt_fma(x[2], x[2], nt_mul(x[3], x[3]));
	float p2 = nt_fma(x[4], x[4], nt_mul(x[5], x[5])), p3 = nt_fma(x[6], x[6], nt_mul(x[7], x[7]));
	float v = nt_add(nt_add(p0, p1), nt_add(p2, p3));
	v = nt_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
	v = nt_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
	v = nt_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
	const float r = nt_rsqrt(nt_add(nt_div(v, NT_C(0x42800000)), NT_C(0x3727C5AC)));
#pragma unroll
	for (int j = 0; j < 8; ++j)
		x[j] = nt_mul(nt_mul(x[j], r), nt_div(NT_ONE, nt_add(nt_ex2(nt_mul(g[j], NT_NLOG2E)), NT_ONE)));
	nt_st8(out + o, x);
}
NT_DI int nt_e4m3(float x) {
	x = fminf(fmaxf(x, -448.0f), 448.0f);
	const int sign = (__float_as_int(x) >> 24) & 0x80;
	const float a = fabsf(x);
	const int sub = __float2int_rz(fmaf(a, 512.0f, 0.5f));
	const int ab = __float_as_int(a);
	int r = (ab + 0x7FFFF + ((ab >> 20) & 1)) & 0x7FF00000;
	int nrm = min(((((r >> 23) - 120)) << 3) | ((r >> 20) & 7), 0x7E);
	return (a < 0.015625f ? sub : nrm) | sign;
}
__global__ void __launch_bounds__(128) nt_qk_prep_k(const float* P, int S, int T, const void* pos, int pos64,
		const void* loc, int loc64, const float* __restrict__ invf, uint8_t* kc, uint8_t* vc, const float* ks,
		const float* vs, nt_bf16* q, uint8_t* q8, float* gout, float qk_factor, int rope) {
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	nt_pdl_entry();
	const float* b0 = P + (size_t)t * 2304;
	const size_t sstride = (size_t)T * 2304;
	const long long lc = loc64 ? reinterpret_cast<const long long*>(loc)[t] : reinterpret_cast<const int*>(loc)[t];
	const float ps = pos64 ? (float)reinterpret_cast<const long long*>(pos)[t] : (float)reinterpret_cast<const int*>(pos)[t];
	const float kinv = nt_div(NT_ONE, *ks), vinv = nt_div(NT_ONE, *vs);
	float c = 1.0f, sn = 0.0f;
	if (rope) { const float ang = nt_mul(ps, invf[lane]); c = cosf(ang); sn = sinf(ang); }
	for (int h = warp; h < 18; h += 4) {
		const int off = h < 16 ? h * 64 : 1024 + (h - 16) * 64;
		float e = 0.0f, o = 0.0f;
		for (int s = 0; s < S; ++s) {
			const float2 v2 = __ldcg(reinterpret_cast<const float2*>(b0 + s * sstride + off) + lane);
			e = nt_add(e, v2.x); o = nt_add(o, v2.y);
		}
		float ss = nt_fma(e, e, nt_mul(o, o));
#pragma unroll
		for (int m = 16; m > 0; m >>= 1) ss = nt_add(ss, __shfl_xor_sync(0xFFFFFFFFu, ss, m));
		const float rr = nt_rsqrt(nt_add(nt_div(ss, NT_C(0x42800000)), NT_C(0x3727C5AC)));
		e = nt_mul(e, rr); o = nt_mul(o, rr);
		if (rope) {
			const float e2 = nt_fma(e, c, -nt_mul(o, sn)), o2 = nt_fma(o, c, nt_mul(e, sn));
			e = e2; o = o2;
		}
		if (h < 16) {
			const size_t qo = (size_t)t * 1024 + h * 64 + 2 * lane;
			*reinterpret_cast<uint32_t*>(q + qo) = nt_pk(nt_mul(e, qk_factor), nt_mul(o, qk_factor));
			q8[qo] = (uint8_t)nt_e4m3(e); q8[qo + 1] = (uint8_t)nt_e4m3(o);
		} else {
			const size_t ko = (size_t)lc * 128 + (h - 16) * 64 + 2 * lane;
			kc[ko] = (uint8_t)nt_e4m3(nt_mul(e, kinv)); kc[ko + 1] = (uint8_t)nt_e4m3(nt_mul(o, kinv));
		}
	}
	{
		float v = 0.0f;
		for (int s = 0; s < S; ++s) v = nt_add(v, __ldcg(b0 + s * sstride + 1152 + tid));
		vc[(size_t)lc * 128 + tid] = (uint8_t)nt_e4m3(nt_mul(v, vinv));
	}
	for (int i = tid; i < 1024; i += 128) {
		float g = 0.0f;
		for (int s = 0; s < S; ++s) g = nt_add(g, __ldcg(b0 + s * sstride + 1280 + i));
		gout[(size_t)t * 1024 + i] = g;
	}
}
template <typename K, typename... A>
static void nt_launch(K kern, int grid, int block, bool pdl, A... args) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(grid);
	cfg.blockDim = dim3(block);
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
	cfg.attrs = at;
	cfg.numAttrs = 1;
	C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, args...));
}
#define NT_CHK(c) TORCH_CHECK(c, #c)
#define NT_BF(x) reinterpret_cast<const nt_bf16*>((x).data_ptr())
template <typename PT, bool B2, bool AB, bool CO>
static void nt_boundary_go(const PT* p, int S, int T, int NU, const float* si, const nt_bf16* g, const float* ab,
													 const nt_bf16* gp, const nt_bf16* gn, float* so, nt_bf16* ho, bool pdl) {
	nt_launch(nt_boundary_k<PT, B2, AB, CO>, T, 512, pdl, p, S, T, NU, si, g, ab, gp, gn, so, ho);
}
template <typename PT, bool B2>
static void nt_boundary_sel(const PT* p, int S, int T, int NU, const float* si, const nt_bf16* g, const float* ab,
														const nt_bf16* gp, const nt_bf16* gn, float* so, nt_bf16* ho, bool pdl, bool use_ab,
														bool co) {
	if (use_ab) {
		if (co) nt_boundary_go<PT, B2, true, true>(p, S, T, NU, si, g, ab, gp, gn, so, ho, pdl);
		else nt_boundary_go<PT, B2, true, false>(p, S, T, NU, si, g, ab, gp, gn, so, ho, pdl);
	} else {
		if (co) nt_boundary_go<PT, B2, false, true>(p, S, T, NU, si, g, ab, gp, gn, so, ho, pdl);
		else nt_boundary_go<PT, B2, false, false>(p, S, T, NU, si, g, ab, gp, gn, so, ho, pdl);
	}
}
void nt_boundary(torch::Tensor P, int64_t S, int64_t T, int64_t NU, torch::Tensor sin, torch::Tensor gate,
								 torch::Tensor ab, torch::Tensor gpost, torch::Tensor gain, torch::Tensor sout, torch::Tensor hout,
								 int64_t b2, int64_t use_ab, int64_t co, int64_t pdl) {
	NT_CHK(P.is_cuda() && P.is_contiguous() && sin.is_contiguous() && sout.is_contiguous() && hout.is_contiguous());
	NT_CHK(S >= 1 && T >= 1 && NU % 8 == 0 && NU >= 8 && NU <= 8192 && (b2 || NU == 8192));
	NT_CHK(P.numel() >= S * T * NU && sin.numel() >= T * 8192 && sout.numel() >= T * 8192 && hout.numel() >= T * 8192);
	NT_CHK(sin.scalar_type() == at::kFloat && sout.scalar_type() == at::kFloat && hout.scalar_type() == at::kBFloat16);
	NT_CHK(gate.scalar_type() == at::kBFloat16 && gain.scalar_type() == at::kBFloat16 && gpost.scalar_type() == at::kBFloat16);
	NT_CHK(!use_ab || (ab.scalar_type() == at::kFloat && ab.is_contiguous() && ab.numel() == 2 * 8192));
	const bool bf = P.scalar_type() == at::kBFloat16;
	NT_CHK(bf || P.scalar_type() == at::kFloat);
	const float* si = sin.data_ptr<float>();
	const float* abp = use_ab ? ab.data_ptr<float>() : nullptr;
	float* so = sout.data_ptr<float>();
	nt_bf16* ho = reinterpret_cast<nt_bf16*>(hout.data_ptr());
	if (bf) {
		const nt_bf16* p = NT_BF(P);
		if (b2) nt_boundary_sel<nt_bf16, true>(p, S, T, NU, si, NT_BF(gate), abp, NT_BF(gpost), NT_BF(gain), so, ho, pdl, use_ab, co);
		else nt_boundary_sel<nt_bf16, false>(p, S, T, NU, si, NT_BF(gate), abp, NT_BF(gpost), NT_BF(gain), so, ho, pdl, use_ab, co);
	} else {
		const float* p = P.data_ptr<float>();
		if (b2) nt_boundary_sel<float, true>(p, S, T, NU, si, NT_BF(gate), abp, NT_BF(gpost), NT_BF(gain), so, ho, pdl, use_ab, co);
		else nt_boundary_sel<float, false>(p, S, T, NU, si, NT_BF(gate), abp, NT_BF(gpost), NT_BF(gain), so, ho, pdl, use_ab, co);
	}
}
void nt_gate_ab(torch::Tensor gate, torch::Tensor ab) {
	NT_CHK(gate.scalar_type() == at::kBFloat16 && gate.is_contiguous() && gate.numel() == 8192);
	NT_CHK(ab.scalar_type() == at::kFloat && ab.is_contiguous() && ab.numel() == 2 * 8192);
	nt_launch(nt_gate_ab_k, 16, 512, false, NT_BF(gate), ab.data_ptr<float>());
}
void nt_route(torch::Tensor P, torch::Tensor L, int64_t S, int64_t T, int64_t split, torch::Tensor bias,
							torch::Tensor gpre, torch::Tensor ids, torch::Tensor wts, torch::Tensor xout, torch::Tensor ls,
							torch::Tensor lids, int64_t pdl) {
	NT_CHK(P.is_contiguous() && L.is_contiguous() && ids.is_contiguous() && wts.is_contiguous() && xout.is_contiguous());
	NT_CHK(lids.is_contiguous() && bias.numel() == 256 && gpre.numel() == 4096 && T >= 1);
	NT_CHK(ids.scalar_type() == at::kInt && lids.scalar_type() == at::kInt && ls.scalar_type() == at::kInt);
	NT_CHK(wts.scalar_type() == at::kFloat && xout.scalar_type() == at::kBFloat16 && bias.scalar_type() == at::kFloat);
	NT_CHK(gpre.scalar_type() == at::kBFloat16 && ids.numel() >= T * 8 && xout.numel() >= T * 4096);
	if (split) {
		NT_CHK(P.scalar_type() == at::kBFloat16 && P.numel() >= T * 4096);
		NT_CHK(L.scalar_type() == at::kFloat && L.numel() >= T * 256);
		nt_launch(nt_route_k<true>, (int)T, 288, pdl != 0, (const void*)P.data_ptr(), L.data_ptr<float>(), 1, (int)T,
							bias.data_ptr<float>(), NT_BF(gpre), ids.data_ptr<int>(), wts.data_ptr<float>(),
							reinterpret_cast<nt_bf16*>(xout.data_ptr()), ls.data_ptr<int>(), lids.data_ptr<int>());
	} else {
		NT_CHK(P.scalar_type() == at::kFloat && S >= 1 && P.numel() >= S * T * 4608);
		nt_launch(nt_route_k<false>, (int)T, 288, pdl != 0, (const void*)P.data_ptr(), P.data_ptr<float>(), (int)S,
							(int)T, bias.data_ptr<float>(), NT_BF(gpre), ids.data_ptr<int>(), wts.data_ptr<float>(),
							reinterpret_cast<nt_bf16*>(xout.data_ptr()), ls.data_ptr<int>(), lids.data_ptr<int>());
	}
}
void nt_normgate(torch::Tensor X, torch::Tensor G, torch::Tensor out, int64_t T, int64_t pdl) {
	NT_CHK(X.is_contiguous() && G.is_contiguous() && out.is_contiguous() && X.numel() >= T * 1024);
	NT_CHK(X.scalar_type() == at::kBFloat16 && G.scalar_type() == at::kFloat && out.scalar_type() == at::kBFloat16);
	nt_launch(nt_normgate_k, (int)T, 128, pdl != 0, NT_BF(X), G.data_ptr<float>(),
						reinterpret_cast<nt_bf16*>(out.data_ptr()));
}
void nt_qk_prep(torch::Tensor P, int64_t S, int64_t T, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf,
								torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor q,
								torch::Tensor q8, torch::Tensor g, double qk_factor, int64_t rope, int64_t pdl) {
	NT_CHK(P.scalar_type() == at::kFloat && P.is_contiguous() && P.numel() >= S * T * 2304);
	NT_CHK(q.is_contiguous() && q8.is_contiguous() && g.is_contiguous() && kc.is_contiguous() && vc.is_contiguous());
	NT_CHK(pos.element_size() == 4 || pos.element_size() == 8);
	NT_CHK(loc.element_size() == 4 || loc.element_size() == 8);
	nt_launch(nt_qk_prep_k, (int)T, 128, pdl != 0, (const float*)P.data_ptr<float>(), (int)S, (int)T,
						(const void*)pos.data_ptr(), (int)(pos.element_size() == 8), (const void*)loc.data_ptr(),
						(int)(loc.element_size() == 8), invf.data_ptr<float>(), reinterpret_cast<uint8_t*>(kc.data_ptr()),
						reinterpret_cast<uint8_t*>(vc.data_ptr()), ks.data_ptr<float>(), vs.data_ptr<float>(),
						reinterpret_cast<nt_bf16*>(q.data_ptr()), reinterpret_cast<uint8_t*>(q8.data_ptr()),
						g.data_ptr<float>(), (float)qk_factor, (int)rope);
}
"""
_NT_CPP_SRC = r"""
void nt_boundary(torch::Tensor P, int64_t S, int64_t T, int64_t NU, torch::Tensor sin, torch::Tensor gate,
                 torch::Tensor ab, torch::Tensor gpost, torch::Tensor gain, torch::Tensor sout, torch::Tensor hout,
                 int64_t b2, int64_t use_ab, int64_t co, int64_t pdl);
void nt_gate_ab(torch::Tensor gate, torch::Tensor ab);
void nt_route(torch::Tensor P, torch::Tensor L, int64_t S, int64_t T, int64_t split, torch::Tensor bias,
              torch::Tensor gpre, torch::Tensor ids, torch::Tensor wts, torch::Tensor xout, torch::Tensor ls,
              torch::Tensor lids, int64_t pdl);
void nt_normgate(torch::Tensor X, torch::Tensor G, torch::Tensor out, int64_t T, int64_t pdl);
void nt_qk_prep(torch::Tensor P, int64_t S, int64_t T, torch::Tensor pos, torch::Tensor loc, torch::Tensor invf,
                torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs, torch::Tensor q,
                torch::Tensor q8, torch::Tensor g, double qk_factor, int64_t rope, int64_t pdl);
"""
_NT_EXT = None
_NT_ERR = None
_NT_LOCK = threading.Lock()
_NT_PDL_BIG = True


def _nt_ext():
	"""Our glue extension, built once (prepare() starts the build next to the base's own nvcc builds)."""
	global _NT_EXT, _NT_ERR
	if _NT_EXT is None:
		with _NT_LOCK:
			if _NT_ERR is not None:
				raise _NT_ERR
			if _NT_EXT is None:
				import hashlib as _nt_hashlib
				tag = _nt_hashlib.sha256((_NT_CPP_SRC + _NT_CUDA_SRC).encode()).hexdigest()[:12]
				try:
					_NT_EXT = load_inline(name=f"nt_glue_{tag}_90a", cpp_sources="#include <torch/extension.h>\n" + _NT_CPP_SRC,
						cuda_sources=_NT_CUDA_SRC,
						functions=["nt_boundary", "nt_gate_ab", "nt_route", "nt_normgate", "nt_qk_prep"],
						extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
						verbose=False)
				except Exception as ex:
					_NT_ERR = ex
					raise
	return _NT_EXT


def _nt_pdl(T, launch_pdl):
	return bool(launch_pdl) or (_NT_PDL_BIG and PDL)


class _NtKernel:
	"""`kernel[grid](*args, **kw)` call-site compatible stand-in for a replaced Triton kernel."""

	def __init__(self, name, fn):
		self.__name__, self._fn = name, fn

	def __getitem__(self, grid):
		return lambda *a, **kw: self._fn(*a, **kw)


class _NtGone:
	"""A public Triton kernel whose every path is closed in this build: launching it is an error."""

	def __init__(self, name):
		self.__name__ = name

	def __getitem__(self, grid):
		raise RuntimeError(f"{self.__name__}: public Triton kernel removed from this build")

	def __call__(self, *a, **kw):
		raise RuntimeError(f"{self.__name__}: public Triton kernel removed from this build")


_NT_AB = {}
_NT_USE_AB = True
_NT_CO = True


def _nt_ab(gate):
	"""alpha / beta of a residual gate, cached per weight tensor; None while a graph is being captured (no"""
	if not _NT_USE_AB:
		return None
	key = (gate.data_ptr(), str(gate.device), gate._version)
	ab = _NT_AB.get(key)
	if ab is None and not torch.cuda.is_current_stream_capturing():
		ab = torch.empty((2, HIDDEN), device=gate.device, dtype=torch.float32)
		_nt_ext().nt_gate_ab(gate.contiguous(), ab)
		_NT_AB[key] = ab
	return ab


def _nt_boundary1(P, S, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL=False, launch_pdl=False, **_):
	ab = _nt_ab(A1)
	_nt_ext().nt_boundary(P, S, T, HIDDEN, STREAM, A1, A1 if ab is None else ab, A1, G, S1OUT, HOUT, 0,
		int(ab is not None), int(_NT_CO), int(_nt_pdl(T, launch_pdl)))


def _nt_boundary2(P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=False, launch_pdl=False, **_):
	ab = _nt_ab(A2)
	_nt_ext().nt_boundary(P, S, T, NU, S1, A2, A2 if ab is None else ab, GPOST, GNEXT, SOUT, HOUT, 1,
		int(ab is not None), int(_NT_CO), int(_nt_pdl(T, launch_pdl)))


def _nt_route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=False, USE_PDL=False,
	launch_pdl=False, **_):
	if PERMUTED:
		raise RuntimeError("_route_split: the permuted FP16 layout is not offered (no expert backend reads it)")
	T = IDS.shape[0]
	_nt_ext().nt_route(POOLED, LOGITS, 1, T, 1, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, int(_nt_pdl(T, launch_pdl)))


def _nt_route(P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=False, USE_PDL=False, launch_pdl=False, **_):
	if PERMUTED:
		raise RuntimeError("_route: the permuted FP16 layout is not offered (no expert backend reads it)")
	_nt_ext().nt_route(P, P, S, T, 0, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, int(_nt_pdl(T, launch_pdl)))


def _nt_qk_prep(P, S, T, POS, LOC, INVF, KC, VC, KS, VS, QOUT, Q8OUT, GOUT, qk_factor, ROPE=True, USE_PDL=False,
	launch_pdl=False, **_):
	_nt_ext().nt_qk_prep(P, S, T, POS, LOC, INVF, KC, VC, KS, VS, QOUT, Q8OUT, GOUT, float(qk_factor), int(bool(ROPE)),
		int(bool(launch_pdl)))


def _nt_normgate(X, G, OUT, USE_PDL=False, launch_pdl=False, **_):
	_nt_ext().nt_normgate(X, G, OUT, X.shape[0], int(bool(launch_pdl)))


_boundary1 = _NtKernel("_boundary1", _nt_boundary1)
_boundary2 = _NtKernel("_boundary2", _nt_boundary2)
_route_split = _NtKernel("_route_split", _nt_route_split)
_route = _NtKernel("_route", _nt_route)
_qk_prep = _NtKernel("_qk_prep", _nt_qk_prep)
_normgate = _NtKernel("_normgate", _nt_normgate)
_gemm_splitk = _NtGone("_gemm_splitk")
_gemm_splitk_ng = _NtGone("_gemm_splitk_ng")
_f32_to_e4m3 = _NtGone("_f32_to_e4m3")
_attn_split = _NtGone("_attn_split")
_attn_combine = _NtGone("_attn_combine")
_gemm_o = _NtGone("_gemm_o")
_bnd1_apply = _NtGone("_bnd1_apply")
_route_a = _NtGone("_route_a")
_route_b = _NtGone("_route_b")
_bnd2_sums = _NtGone("_bnd2_sums")
_bnd2_apply = _NtGone("_bnd2_apply")
_gate_ab = _NtGone("_gate_ab")
_pexp_norm_sum = _NtGone("_pexp_norm_sum")
FORCE_GLUEV2 = False


def _marlin_bank(weights):
	"""Marlin is never picked over the moe agent's kernel (TUNE_MARGIN); its finalize was a Triton kernel."""
	return None


_nt_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	"""dense() with its Triton split-K branch (T <= 32, pick neither cuBLAS nor bf16_proj) run as cuBLAS with"""
	pick = state.get("mm_pick", {}).get((T, name), False) if state is not None else False
	if T <= BFP_MAX_T and pick is not True and pick != "bfp":
		return torch.mm(x, w.t(), out_dtype=torch.float32).view(1, T, w.shape[0]), 1
	return _nt_previous_dense(x, w, T, state, name)


def dense_ng(x, gate, w, T, state=None):
	"""rmsnorm_per_64(x) * sigmoid(gate) (our kernel), then dense(): the base's T > 32 route at every T."""
	xn = torch.empty((T, w.shape[1]), device=x.device, dtype=torch.bfloat16)
	_normgate[(T,)](x, gate, xn, num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return dense(xn, w, T, state, "o")


_nt_previous_prepare = prepare


def prepare(weights):
	th = threading.Thread(target=lambda: _nt_ext() if _NT_ERR is None else None)
	th.start()
	try:
		state = _nt_previous_prepare(weights)
	finally:
		th.join()
	_nt_ext()
	_nt_ab(state["gate1"])
	_nt_ab(state["gate2"])
	return state


# builds, bf16_proj) ship as PTX: nvcc 13.0 compiled each from the UNMODIFIED public source (github.com/vjeux/okc-2026
# @ f35a41e, Copyright vjeux, Apache-2.0) with the flags recorded in _px_BUNDLE["flags"]; our only code change in them is
# are ported to Python below with the same grids, blocks, dynamic shared memory, function attributes, occupancy
# checks, programmatic-serialization launch attribute and parameters (by-value Params packed at the offsets a compile-time probe of the same source printed). ----
import ctypes as _px_ct
import struct as _px_struct
import time as _px_time
from cuda.bindings import driver as _px_cu

_px_BUNDLE = {'nvcc_version': '13.0', 'blobs': {'row': 'row'}, 'tables': {'bfp': {'1,8,4,1,8,1,6,True,False,2,1,bf16,True,True': 'k0', '1,16,4,1,8,1,5,True,False,2,1,bf16,False,True': 'k2', '2,32,4,1,8,1,3,True,False,2,1,bf16,False,True': 'k4', '2,32,2,2,2,2,3,True,False,1,1,bf16,False,False': 'k6', '1,8,4,1,4,1,4,True,False,2,1,bf16,True,False': 'k7', '1,16,4,1,4,1,4,True,False,2,1,bf16,False,False': 'k9', '1,16,4,1,8,1,5,True,False,2,1,bf16,True,False': 'k10', '1,16,4,1,8,1,5,True,False,2,1,bf16,False,False': 'k11', '2,32,2,2,2,2,5,True,False,1,1,bf16,True,False': 'k12', '2,32,2,2,2,2,5,True,False,1,1,bf16,False,False': 'k13', '1,8,1,2,2,4,3,True,False,1,1,bf16,True,False': 'k14', '1,16,3,1,4,2,5,True,False,1,1,bf16,False,False': 'k16', '2,32,3,1,4,2,4,True,False,1,1,bf16,False,False': 'k18', '1,8,3,1,4,2,6,True,False,1,1,bf16,True,False': 'k19', '1,8,1,1,8,1,6,False,True,4,3,f32,True,False': 'k20', '1,16,1,1,8,1,6,False,True,4,3,f32,False,False': 'k22', '2,32,1,1,8,1,4,False,True,4,3,f32,False,False': 'k24', '1,8,1,1,8,2,4,True,False,2,1,bf16,True,False': 'k25', '1,16,4,1,4,1,5,True,False,2,1,bf16,False,False': 'k27', '2,32,4,2,2,2,3,True,False,1,1,bf16,False,False': 'k29'}, 'att7': {'1,False,1': 'k0', '1,False,3': 'k1', '1,False,5': 'k2', '1,False,7': 'k3', '1,True,0': 'k4', '8,False,1': 'k5', '8,False,3': 'k6', '8,False,5': 'k7', '8,False,7': 'k8', '8,True,0': 'k9'}, 'moe_main': {'True': 'k0', 'False': 'k1'}, 'pub_gqx': {'128,1,8,3': 'k0'}, 'gm_bs1': {'bs1': 'k0'}, 'd1m': {'d1m': 'k0', 'd1c': 'k1'}, 'tk': {'t1': 'k0'}, 'row': {'t16': 'gt_row16', 't32': 'gt_row32'}, 'gtr2': {'route': 'k0'}, 'bndc': {'b2c8': 'k0'}, 'ftk': {'rs': 'k0', 'rp1': 'k1', 'rp2': 'k2'}, 'mx': {'mx': 'k0'}}, 'layout': {'att7': {'fields': [('qkv', 'ptr'), ('seq_lens', 'ptr'), ('cache_loc', 'ptr'), ('k_cache', 'ptr'), ('v_cache', 'ptr'), ('page_table', 'ptr'), ('k_scale', 'ptr'), ('v_scale', 'ptr'), ('inv_freq', 'ptr'), ('out', 'ptr'), ('ws_acc', 'ptr'), ('ws_l', 'ptr'), ('ws_cnt', 'ptr'), ('B', 'i32'), ('Hq', 'i32'), ('Hkv', 'i32'), ('P', 'i32'), ('max_pages', 'i32'), ('window', 'i32'), ('rope', 'i32'), ('n_splits', 'i32'), ('flat', 'i32'), ('nc', 'i32'), ('dbg', 'ptr'), ('cs', 'i32'), ('ncl', 'i32'), ('ld_qkv', 'i32'), ('row_bytes', 'i32'), ('scale_log2', 'f32'), ('coop', 'i32'), ('lp', 'i32'), ('lrb', 'i32'), ('off32', 'i32'), ('ns_magic', 'u32')], 'values': {'smem_1_0': 58368, 'smem_1_1': 62464, 'smem_8_0': 94208, 'smem_8_1': 114688, 'ntx_1_0': 128, 'ntx_1_1': 256, 'ntx_8_0': 256, 'ntx_8_1': 384, 'OKC_TMA': 0, 'OKC_COOP': 1, 'OKC_UNEV': 0, 'OKC_TCHUNK': 1, 'OKC_COOPGUARD': 1, 'OKC_MAGICDIV': 1, 'OKC_OFF32': 1, 'OKC_CLSM': 0, 'OKC_SM90': 1, 'off_qkv': 0, 'off_seq_lens': 8, 'off_cache_loc': 16, 'off_k_cache': 24, 'off_v_cache': 32, 'off_page_table': 40, 'off_k_scale': 48, 'off_v_scale': 56, 'off_inv_freq': 64, 'off_out': 72, 'off_ws_acc': 80, 'off_ws_l': 88, 'off_ws_cnt': 96, 'off_B': 104, 'off_Hq': 108, 'off_Hkv': 112, 'off_P': 116, 'off_max_pages': 120, 'off_window': 124, 'off_rope': 128, 'off_n_splits': 132, 'off_flat': 136, 'off_nc': 140, 'off_dbg': 144, 'off_cs': 152, 'off_ncl': 156, 'off_ld_qkv': 160, 'off_row_bytes': 164, 'off_scale_log2': 168, 'off_coop': 172, 'off_lp': 176, 'off_lrb': 180, 'off_off32': 184, 'off_ns_magic': 188, 'sizeof_Params': 192, 'alignof_Params': 64}}, 'moe_main': {'fields': [['wA', 'ptr'], ['sA', 'ptr'], ['gsA', 'ptr'], ['wB', 'ptr'], ['sB', 'ptr'], ['gsB', 'ptr'], ['lut', 'ptr'], ['normw', 'ptr'], ['wAf', 'ptr'], ['wBf', 'ptr'], ['wAu', 'ptr'], ['wBu', 'ptr'], ['wAn', 'ptr'], ['wBn', 'ptr'], ['wAs', 'ptr'], ['wBs', 'ptr'], ['xA', 'ptr'], ['xB', 'ptr'], ['xready', 'ptr'], ['doneAs', 'ptr'], ['zero', 'u32'], ['x', 'ptr'], ['topk_ids', 'ptr'], ['topk_w', 'ptr'], ['M', 'i32'], ['lo', 'i32'], ['nloc', 'i32'], ['ctr', 'ptr'], ['doneA', 'ptr'], ['inter', 'ptr'], ['ybuf', 'ptr'], ['ss', 'ptr'], ['ss1', 'ptr'], ['out', 'ptr'], ['dbg', 'ptr']], 'values': {'sizeof_Params': 272, 'alignof_Params': 8, 'off_wA': 0, 'size_wA': 8, 'off_sA': 8, 'size_sA': 8, 'off_gsA': 16, 'size_gsA': 8, 'off_wB': 24, 'size_wB': 8, 'off_sB': 32, 'size_sB': 8, 'off_gsB': 40, 'size_gsB': 8, 'off_lut': 48, 'size_lut': 8, 'off_normw': 56, 'size_normw': 8, 'off_wAf': 64, 'size_wAf': 8, 'off_wBf': 72, 'size_wBf': 8, 'off_wAu': 80, 'size_wAu': 8, 'off_wBu': 88, 'size_wBu': 8, 'off_wAn': 96, 'size_wAn': 8, 'off_wBn': 104, 'size_wBn': 8, 'off_wAs': 112, 'size_wAs': 8, 'off_wBs': 120, 'size_wBs': 8, 'off_xA': 128, 'size_xA': 8, 'off_xB': 136, 'size_xB': 8, 'off_xready': 144, 'size_xready': 8, 'off_doneAs': 152, 'size_doneAs': 8, 'off_zero': 160, 'size_zero': 4, 'off_x': 168, 'size_x': 8, 'off_topk_ids': 176, 'size_topk_ids': 8, 'off_topk_w': 184, 'size_topk_w': 8, 'off_M': 192, 'size_M': 4, 'off_lo': 196, 'size_lo': 4, 'off_nloc': 200, 'size_nloc': 4, 'off_ctr': 208, 'size_ctr': 8, 'off_doneA': 216, 'size_doneA': 8, 'off_inter': 224, 'size_inter': 8, 'off_ybuf': 232, 'size_ybuf': 8, 'off_ss': 240, 'size_ss': 8, 'off_ss1': 248, 'size_ss1': 8, 'off_out': 256, 'size_out': 8, 'off_dbg': 264, 'size_dbg': 8, 'smem': 231168, 'NTL': 608, 'BIGM': 64, 'EMAX': 3072, 'HD': 4096, 'WGS': 1, 'WGS_SLOTS': 160, 'WGS_FIXW': 4096, 'WGS_XROWS': 3776, 'WGS_FIXF': 5246336, 'S4': 1}}, 'gm_bs1': {'fields': [['wAu', 'ptr'], ['wBu', 'ptr'], ['gsA', 'ptr'], ['gsB', 'ptr'], ['normw', 'ptr'], ['x', 'ptr'], ['topk_ids', 'ptr'], ['topk_w', 'ptr'], ['ctr', 'ptr'], ['doneA', 'ptr'], ['inter', 'ptr'], ['ybuf', 'ptr'], ['ss', 'ptr'], ['ss1', 'ptr'], ['out', 'ptr'], ['dbg', 'ptr'], ['M', 'i32'], ['lo', 'i32'], ['nloc', 'i32'], ['zero', 'u32']], 'values': {'sizeof_Params': 144, 'alignof_Params': 8, 'off_wAu': 0, 'size_wAu': 8, 'off_wBu': 8, 'size_wBu': 8, 'off_gsA': 16, 'size_gsA': 8, 'off_gsB': 24, 'size_gsB': 8, 'off_normw': 32, 'size_normw': 8, 'off_x': 40, 'size_x': 8, 'off_topk_ids': 48, 'size_topk_ids': 8, 'off_topk_w': 56, 'size_topk_w': 8, 'off_ctr': 64, 'size_ctr': 8, 'off_doneA': 72, 'size_doneA': 8, 'off_inter': 80, 'size_inter': 8, 'off_ybuf': 88, 'size_ybuf': 8, 'off_ss': 96, 'size_ss': 8, 'off_ss1': 104, 'size_ss1': 8, 'off_out': 112, 'size_out': 8, 'off_dbg': 120, 'size_dbg': 8, 'off_M': 128, 'size_M': 4, 'off_lo': 132, 'size_lo': 4, 'off_nloc': 136, 'size_nloc': 4, 'off_zero': 140, 'size_zero': 4, 'sizeof_Smem': 37712, 'NTL': 608, 'NT': 512, 'NW': 16, 'NH': 2, 'EMAX': 64, 'JMAX': 41, 'HD': 4096, 'ID': 4096, 'MMAX': 8, 'UNIT_BYTES': 35840, 'NS': 3, 'S4': 1, 'PRMTSC': 1, 'RB_A': 512, 'RB_B': 256, 'smem': 145280}}, 'd1m': {'fields': [['wAu', 'ptr'], ['wBu', 'ptr'], ['gsA', 'ptr'], ['gsB', 'ptr'], ['normw', 'ptr'], ['x', 'ptr'], ['ids', 'ptr'], ['tw', 'ptr'], ['ctl', 'ptr'], ['inter', 'ptr'], ['ybuf', 'ptr'], ['ssp', 'ptr'], ['out', 'ptr'], ['dbg', 'ptr'], ['lo', 'i32'], ['nloc', 'i32'], ['zero', 'u32'], ['spec_check', 'i32'], ['late', 'i32'], ['use_ptag', 'i32'], ['ptag', 'ptr'], ['pctr', 'ptr'], ['pgain', 'ptr'], ['split', 'i32']], 'values': {'sizeof_Params': 168, 'alignof_Params': 8, 'off_wAu': 0, 'size_wAu': 8, 'off_wBu': 8, 'size_wBu': 8, 'off_gsA': 16, 'size_gsA': 8, 'off_gsB': 24, 'size_gsB': 8, 'off_normw': 32, 'size_normw': 8, 'off_x': 40, 'size_x': 8, 'off_ids': 48, 'size_ids': 8, 'off_tw': 56, 'size_tw': 8, 'off_ctl': 64, 'size_ctl': 8, 'off_inter': 72, 'size_inter': 8, 'off_ybuf': 80, 'size_ybuf': 8, 'off_ssp': 88, 'size_ssp': 8, 'off_out': 96, 'size_out': 8, 'off_dbg': 104, 'size_dbg': 8, 'off_lo': 112, 'size_lo': 4, 'off_nloc': 116, 'size_nloc': 4, 'off_zero': 120, 'size_zero': 4, 'off_spec_check': 124, 'size_spec_check': 4, 'off_late': 128, 'size_late': 4, 'off_use_ptag': 132, 'size_use_ptag': 4, 'off_ptag': 136, 'size_ptag': 8, 'off_pctr': 144, 'size_pctr': 8, 'off_pgain': 152, 'size_pgain': 8, 'off_split': 160, 'size_split': 4, 'sizeof_Smem': 38816, 'NTHR': 640, 'NS': 3, 'UNIT_BYTES': 35840, 'NRB': 4, 'smem': 146432}}, 'tk': {'fields': [['m', 'ptr'], ['urows', 'ptr'], ['s1', 'ptr'], ['ab2', 'ptr'], ['gpost', 'ptr'], ['gnext', 'ptr'], ['fw', 'ptr'], ['pw', 'ptr'], ['gen', 'ptr'], ['s2', 'ptr'], ['hid', 'ptr'], ['ybuf', 'ptr'], ['ssw', 'ptr'], ['lids', 'ptr'], ['wts', 'ptr'], ['G', 'ptr'], ['u12', 'ptr'], ['u12b', 'ptr'], ['base4', 'ptr'], ['tailb', 'ptr'], ['usk', 'ptr'], ['pwk', 'ptr'], ['dbg', 'ptr']], 'values': {'sizeof_Params': 184, 'alignof_Params': 8, 'off_m': 0, 'size_m': 8, 'off_urows': 8, 'size_urows': 8, 'off_s1': 16, 'size_s1': 8, 'off_ab2': 24, 'size_ab2': 8, 'off_gpost': 32, 'size_gpost': 8, 'off_gnext': 40, 'size_gnext': 8, 'off_fw': 48, 'size_fw': 8, 'off_pw': 56, 'size_pw': 8, 'off_gen': 64, 'size_gen': 8, 'off_s2': 72, 'size_s2': 8, 'off_hid': 80, 'size_hid': 8, 'off_ybuf': 88, 'size_ybuf': 8, 'off_ssw': 96, 'size_ssw': 8, 'off_lids': 104, 'size_lids': 8, 'off_wts': 112, 'size_wts': 8, 'off_G': 120, 'size_G': 8, 'off_u12': 128, 'size_u12': 8, 'off_u12b': 136, 'size_u12b': 8, 'off_base4': 144, 'size_base4': 8, 'off_tailb': 152, 'size_tailb': 8, 'off_usk': 160, 'size_usk': 8, 'off_pwk': 168, 'size_pwk': 8, 'off_dbg': 176, 'size_dbg': 8, 'NT': 512, 'smem': 83488, 'SPLIT': 1, 'REPL': 1}}, 'row': {'fields': [], 'values': {}}, 'gtr2': {'fields': [['pooled', 'ptr'], ['logits', 'ptr'], ['bias', 'ptr'], ['gpre', 'ptr'], ['ids', 'ptr'], ['wts', 'ptr'], ['xout', 'ptr'], ['ls', 'ptr'], ['lids', 'ptr'], ['pub', 'ptr'], ['genp', 'ptr']], 'values': {'sizeof_Params': 88, 'alignof_Params': 8, 'off_pooled': 0, 'size_pooled': 8, 'off_logits': 8, 'size_logits': 8, 'off_bias': 16, 'size_bias': 8, 'off_gpre': 24, 'size_gpre': 8, 'off_ids': 32, 'size_ids': 8, 'off_wts': 40, 'size_wts': 8, 'off_xout': 48, 'size_xout': 8, 'off_ls': 56, 'size_ls': 8, 'off_lids': 64, 'size_lids': 8, 'off_pub': 72, 'size_pub': 8, 'off_genp': 80, 'size_genp': 8}}, 'bndc': {'fields': [['P', 'ptr'], ['sin', 'ptr'], ['ab', 'ptr'], ['gpost', 'ptr'], ['gain', 'ptr'], ['sout', 'ptr'], ['hout', 'ptr'], ['NU', 'ptr'], ['dbg', 'ptr']], 'values': {'sizeof_Params': 72, 'alignof_Params': 8, 'off_P': 0, 'size_P': 8, 'off_sin': 8, 'size_sin': 8, 'off_ab': 16, 'size_ab': 8, 'off_gpost': 24, 'size_gpost': 8, 'off_gain': 32, 'size_gain': 8, 'off_sout': 40, 'size_sout': 8, 'off_hout': 48, 'size_hout': 8, 'off_NU': 56, 'size_NU': 8, 'off_dbg': 64, 'size_dbg': 8}}, 'ftk': {'fields': [['P', 'ptr'], ['L', 'ptr'], ['bias', 'ptr'], ['gpre', 'ptr'], ['ids', 'ptr'], ['wts', 'ptr'], ['xout', 'ptr'], ['ls', 'ptr'], ['lids', 'ptr'], ['S', 'ptr'], ['T', 'ptr']], 'values': {'sizeof_Params': 88, 'alignof_Params': 8, 'off_P': 0, 'size_P': 8, 'off_L': 8, 'size_L': 8, 'off_bias': 16, 'size_bias': 8, 'off_gpre': 24, 'size_gpre': 8, 'off_ids': 32, 'size_ids': 8, 'off_wts': 40, 'size_wts': 8, 'off_xout': 48, 'size_xout': 8, 'off_ls': 56, 'size_ls': 8, 'off_lids': 64, 'size_lids': 8, 'off_S': 72, 'size_S': 8, 'off_T': 80, 'size_T': 8}}, 'mx': {'fields': [['wAu', 'ptr'], ['wBu', 'ptr'], ['gsA', 'ptr'], ['gsB', 'ptr'], ['normw', 'ptr'], ['x', 'ptr'], ['ids', 'ptr'], ['tw', 'ptr'], ['ctr', 'ptr'], ['doneA', 'ptr'], ['pool', 'ptr'], ['inter', 'ptr'], ['ybuf', 'ptr'], ['ss0', 'ptr'], ['ss1', 'ptr'], ['out', 'ptr'], ['dbg', 'ptr'], ['M', 'i32'], ['lo', 'i32'], ['nloc', 'i32'], ['zero', 'i32'], ['pub', 'ptr'], ['early', 'i32']], 'values': {'sizeof_Params': 168, 'alignof_Params': 8, 'sizeof_Smem': 38960, 'off_wAu': 0, 'off_wBu': 8, 'off_gsA': 16, 'off_gsB': 24, 'off_normw': 32, 'off_x': 40, 'off_ids': 48, 'off_tw': 56, 'off_ctr': 64, 'off_doneA': 72, 'off_pool': 80, 'off_inter': 88, 'off_ybuf': 96, 'off_ss0': 104, 'off_ss1': 112, 'off_out': 120, 'off_dbg': 128, 'off_M': 136, 'off_lo': 140, 'off_nloc': 144, 'off_zero': 148, 'off_pub': 152, 'off_early': 160, 'smem': 212224, 'NTL': 640, 'EMAX': 256, 'JMAX': 64, 'MMAX': 32, 'NS': 3, 'UNIT_BYTES': 35840, 'HD': 4096, 'ID': 4096, 'TPJ': 16, 'SSP': 1, 'size_wAu': 8, 'size_wBu': 8, 'size_gsA': 8, 'size_gsB': 8, 'size_normw': 8, 'size_x': 8, 'size_ids': 8, 'size_tw': 8, 'size_ctr': 8, 'size_doneA': 8, 'size_pool': 8, 'size_inter': 8, 'size_ybuf': 8, 'size_ss0': 8, 'size_ss1': 8, 'size_out': 8, 'size_dbg': 8, 'size_M': 4, 'size_lo': 4, 'size_nloc': 4, 'size_zero': 4, 'size_pub': 8, 'size_early': 4}}}, 'defines': {'bfp': None, 'att7': None, 'moe_main': ['-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1', '-DOKC_PRMTSC=1'], 'pub_gqx': None, 'gm_bs1': None, 'd1m': None, 'tk': None, 'row': None, 'gtr2': None, 'bndc': None, 'ftk': None, 'mx': None}, 'pubproj': {'sha': 'c1dd241c0c08b42fddfa7bc9656d0f596b59bb13005c50c0db4418d9f2f1dc7e', 'gqx_configs': {'qkv_gate|128': [1, 3, 8]}}}
_px_STATS = {"compiler": {}, "compile_s": {}, "load_s": {}, "helper": None}
_px_LOCK = threading.Lock()
_px_HLOCK = threading.Lock()
_px_PLOCK = threading.Lock()
_px_MODS = {}
_px_A = _px_cu.CUfunction_attribute
_px_D = _px_cu.CUdevice_attribute
PTX_COMPILER = os.environ.get("OKC_PTX_COMPILER", "auto")

_px_PTXC_SRC = r"""
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nvPTXCompiler.h>
#include <stdexcept>
#include <string>
#include <vector>
namespace py = pybind11;
static py::bytes okc_ptx_to_cubin(const std::string& ptx, const std::vector<std::string>& options) {
  std::string out, log;
  int status = 0;
  {
    py::gil_scoped_release nogil;
    nvPTXCompilerHandle h = nullptr;
    if (nvPTXCompilerCreate(&h, ptx.size(), ptx.c_str()) != NVPTXCOMPILE_SUCCESS) {
      status = 1;
    } else {
      std::vector<const char*> o;
      for (const auto& s : options) o.push_back(s.c_str());
      if (nvPTXCompilerCompile(h, (int)o.size(), o.data()) != NVPTXCOMPILE_SUCCESS) {
        size_t n = 0;
        nvPTXCompilerGetErrorLogSize(h, &n);
        log.assign(n, '\0');
        if (n) nvPTXCompilerGetErrorLog(h, &log[0]);
        status = 2;
      } else {
        size_t n = 0;
        nvPTXCompilerGetCompiledProgramSize(h, &n);
        out.assign(n, '\0');
        nvPTXCompilerGetCompiledProgram(h, &out[0]);
      }
      nvPTXCompilerDestroy(&h);
    }
  }
  if (status) throw std::runtime_error("nvPTXCompiler failed (" + std::to_string(status) + "): " + log);
  return py::bytes(out);
}
static std::string okc_ptxc_version() {
  unsigned ma = 0, mi = 0;
  nvPTXCompilerGetVersion(&ma, &mi);
  return std::to_string(ma) + "." + std::to_string(mi);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ptx_to_cubin", &okc_ptx_to_cubin);
  m.def("version", &okc_ptxc_version);
}
"""
_px_PTXC = None
_px_CUBINS = {}
_px_POOL = None


def _px_ok(r, what="driver call"):
	err = r[0]
	if err != _px_cu.CUresult.CUDA_SUCCESS:
		raise RuntimeError(f"ptx: {what} failed: CUDA driver error {err}")
	return r[1] if len(r) > 1 else None


def _px_helper():
	"""The PTX-compiler helper module (built once), or False when the toolkit library or a host compiler is missing."""
	global _px_PTXC
	with _px_HLOCK:
		if _px_PTXC is None:
			_px_PTXC = False
			t0 = _px_time.perf_counter()
			try:
				if PTX_COMPILER == "driver":
					raise RuntimeError("OKC_PTX_COMPILER=driver")
				from torch.utils.cpp_extension import CUDA_HOME, load_inline as _px_load_inline
				home = os.environ.get("CUDA_HOME") or CUDA_HOME or "/usr/local/cuda"
				libdir = next(d for d in (os.path.join(home, "lib64"), os.path.join(home, "lib"),
					os.path.join(home, "targets", "x86_64-linux", "lib"))
					if os.path.exists(os.path.join(d, "libnvptxcompiler_static.a")))
				mod = _px_load_inline(name="okc_decode_ptxc_v1", cpp_sources=_px_PTXC_SRC, functions=None,
					extra_include_paths=[os.path.join(home, "include")],
					extra_ldflags=["-L" + libdir, "-lnvptxcompiler_static", "-lpthread"],
					with_cuda=False, no_implicit_headers=True, verbose=False)
				_px_PTXC = (mod, home, mod.version())
				_px_STATS["helper"] = dict(home=home, version=_px_PTXC[2], build_s=_px_time.perf_counter() - t0)
			except Exception as ex:
				_px_STATS["helper"] = dict(error=repr(ex)[:300], build_s=_px_time.perf_counter() - t0)
	return _px_PTXC


def _px_ptx(name):
	if name == "row":
		return _row_ptx(_RO16_PTX, _RO32_PTX).encode()
	return _PTX_TXT[_px_BUNDLE["blobs"][name]].encode()


_px_CU = {}
_CU_LIBS = []


def _cu_add(name, cu, kernels, flags):
	"""Register a CUDA module: kernels = [expr, ...] (short names k0, k1, ...) or {short name: expr}, C++ kernel names."""
	if isinstance(kernels, dict):
		short, exprs = list(kernels), list(kernels.values())
	else:
		short, exprs = [f"k{i}" for i in range(len(kernels))], list(kernels)
	_px_CU[name] = (cu, tuple(exprs), tuple(flags), tuple(short))


def _cu_handles(name):
	"""The CUfunction handles of a CUDA module, in its kernels order (built and loaded on first use)."""
	return _px_module(name).handles


def _cu_getter(kernels):
	"""Host function appended to a module's text: each kernel's CUfunction, so the driver-API launchers keep working."""
	out = ['#include <cuda_runtime.h>', 'extern "C" int okc_mod_fns(void** out) {', '  cudaFunction_t f;']
	for i, k in enumerate(kernels):
		out.append(f'  if (cudaGetFuncBySymbol(&f, (const void*)&{k}) != cudaSuccess) return {i + 1};')
		out.append(f'  out[{i}] = (void*)f;')
	return "\n".join(out + ['  return 0;', '}']) + "\n"


def _cu_build(name):
	"""Plain CUDA source compiled at run time via torch.utils.cpp_extension.load (same mechanism as load_inline), without torch headers in the TU."""
	import hashlib
	import torch.utils.cpp_extension as _ce
	cu, kernels, flags = _px_CU[name][:3]
	import threading
	src = (cu + "\n" + _cu_getter(kernels)).encode()
	full = "okc_cu_%s_%s" % (name, hashlib.sha256(src + "\0".join(flags).encode()).hexdigest()[:16])
	bdir = _ce._get_build_directory(full, verbose=False)
	path = os.path.join(bdir, name + ".cu")
	if not (os.path.isfile(path) and os.path.getsize(path) == len(src)):
		tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
		with open(tmp, "wb") as fh:
			fh.write(src)
		os.replace(tmp, path)
	_ce.load(name=full, sources=[path], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", *flags],
		build_directory=bdir, is_python_module=False, verbose=False)
	return os.path.join(bdir, full + ".so")


_CU_RTC_HEADERS = {
	"stdint.h": ("#pragma once\ntypedef signed char int8_t; typedef short int16_t; typedef int int32_t; typedef long int64_t;\n"
	"typedef unsigned char uint8_t; typedef unsigned short uint16_t; typedef unsigned int uint32_t;\n"
	"typedef unsigned long uint64_t; typedef long intptr_t; typedef unsigned long uintptr_t;\n"),
	"type_traits": "#pragma once\n", "cuda_runtime.h": "#pragma once\n"}


def _cu_nvrtc_lib():
	import glob
	import sys
	try:
		from torch.utils.cpp_extension import CUDA_HOME
	except Exception:
		CUDA_HOME = None
	cands = sorted(glob.glob(os.path.join(CUDA_HOME, "lib64", "libnvrtc.so*"))) if CUDA_HOME else []
	for p in sys.path:
		cands += sorted(glob.glob(os.path.join(p, "nvidia", "cu13", "lib", "libnvrtc.so.13")))
	for p in cands:
		try:
			lib = _px_ct.CDLL(p)
		except OSError:
			continue
		ma, mi = _px_ct.c_int(), _px_ct.c_int()
		lib.nvrtcVersion(_px_ct.byref(ma), _px_ct.byref(mi))
		if ma.value != 13:
			continue
		lib.nvrtcGetErrorString.restype = _px_ct.c_char_p
		for d in [os.path.join(os.path.dirname(os.path.dirname(p)), "include")] + (
			[os.path.join(CUDA_HOME, "include")] if CUDA_HOME else []):
			if os.path.exists(os.path.join(d, "cuda_bf16.h")):
				return lib, d
		return lib, None
	raise RuntimeError("no NVRTC 13 library")


def _cu_nvrtc(name):
	"""Fallback when nvcc cannot build a module: NVRTC 13 from the same text, then the toolkit PTX compiler (or the driver JIT)."""
	cu, kernels, flags = _px_CU[name][:3]
	lib, inc = _cu_nvrtc_lib()
	opts = ["-arch=sm_90a"] + [f for f in flags if f not in ("--expt-relaxed-constexpr",)]
	if "--expt-relaxed-constexpr" in flags:
		opts.append("-default-device")
	if inc:
		opts.append("-I" + inc)
	prog = _px_ct.c_void_p()
	hn = (_px_ct.c_char_p * len(_CU_RTC_HEADERS))(*[k.encode() for k in _CU_RTC_HEADERS])
	hs = (_px_ct.c_char_p * len(_CU_RTC_HEADERS))(*[v.encode() for v in _CU_RTC_HEADERS.values()])

	def ok(rc, what):
		if rc:
			n = _px_ct.c_size_t()
			lib.nvrtcGetProgramLogSize(prog, _px_ct.byref(n))
			log = _px_ct.create_string_buffer(max(1, n.value))
			lib.nvrtcGetProgramLog(prog, log)
			raise RuntimeError(f"NVRTC {what}: {lib.nvrtcGetErrorString(rc).decode()} {log.value.decode()[-600:]}")

	ok(lib.nvrtcCreateProgram(_px_ct.byref(prog), cu.encode(), (name + ".cu").encode(), len(_CU_RTC_HEADERS), hs, hn), "create")
	try:
		for k in kernels:
			ok(lib.nvrtcAddNameExpression(prog, ("&" + k).encode()), "name " + k)
		arr = (_px_ct.c_char_p * len(opts))(*[o.encode() for o in opts])
		ok(lib.nvrtcCompileProgram(prog, len(opts), arr), "compile")
		n = _px_ct.c_size_t()
		ok(lib.nvrtcGetPTXSize(prog, _px_ct.byref(n)), "ptx size")
		buf = _px_ct.create_string_buffer(n.value)
		ok(lib.nvrtcGetPTX(prog, buf), "ptx")
		names = []
		for k in kernels:
			p = _px_ct.c_char_p()
			ok(lib.nvrtcGetLoweredName(prog, ("&" + k).encode(), _px_ct.byref(p)), "lowered " + k)
			names.append(p.value.decode())
	finally:
		lib.nvrtcDestroyProgram(_px_ct.byref(prog))
	ptx = buf.value.decode()
	h = _px_helper()
	image = h[0].ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"]) if h else ptx.encode() + b"\0"
	return {"image": image, "names": names}


def _cu_compile(name):
	"""Runs in the prefetch pool: build one CUDA module (nvcc; NVRTC if nvcc fails)."""
	t0 = _px_time.perf_counter()
	try:
		res = {"so": _cu_build(name), "how": "nvcc via torch.utils.cpp_extension.load"}
	except Exception as ex:
		try:
			res = _cu_nvrtc(name)
		except Exception as ex2:
			raise RuntimeError(f"{name}: nvcc build failed ({ex!r:.300}); NVRTC fallback failed ({ex2!r:.300})")
		res["how"] = "NVRTC fallback (nvcc: %s)" % repr(ex)[:160]
	_px_STATS["compile_s"][name] = _px_time.perf_counter() - t0
	return res


def _cu_load(name, res):
	"""In the calling thread (device current): (module or None, kernel handles in short-name order, how)."""
	kernels = _px_CU[name][1]
	if "so" in res:
		lib = _px_ct.CDLL(res["so"])
		_CU_LIBS.append(lib)
		out = (_px_ct.c_void_p * len(kernels))()
		rc = lib.okc_mod_fns(out)
		if rc:
			raise RuntimeError(f"{name}: cudaGetFuncBySymbol failed for {kernels[rc - 1]}")
		return None, [_px_cu.CUfunction(int(x)) for x in out], res["how"]
	mod = _px_ok(_px_cu.cuModuleLoadData(res["image"]), f"cuModuleLoadData({name})")
	return mod, [_px_ok(_px_cu.cuModuleGetFunction(mod, s.encode())) for s in res["names"]], res["how"]


def _row_edit(src, newname):
	"""fork S's router GEMV with its split-K reduction moved out: no in-kernel clear, no grid barrier, no red.add; each CTA"""
	import re
	lines = src.split("\n")
	ent = [i for i, l in enumerate(lines) if l.startswith(".visible .entry ")]
	assert len(ent) == 1
	lines[ent[0]] = re.sub(r"\.entry \w+\(", f".entry {newname}(", lines[ent[0]])
	h0, h1 = lines.index("HELPER:"), lines.index("H_END:")
	assert lines[h1 + 1].strip() == "ret;" and lines[h1 + 2] == "CONSUMER:"
	body = lines[h0 + 1:h1 + 2]
	assert sum("griddepcontrol.wait" in l for l in body) == 1 and sum("red.release.gpu" in l for l in body) == 1
	lines[h0:h1 + 2] = ["HELPER:", "\tgriddepcontrol.wait;", "\tgriddepcontrol.launch_dependents;", "\tret;"]
	txt = "\n".join(lines)
	lz = "\tLZ: mbarrier.try_wait.parity.shared::cta.b64 %p0, [%sb+128], 0;\n\t@!%p0 bra LZ;\n"
	assert txt.count(lz) == 1
	txt = txt.replace(lz, "")
	a = "\tadd.u32 %t0, %tok0, %trow;\n"
	assert txt.count(a) == 1
	txt = txt.replace(a, a + "\tmad.lo.u32 %t0, %ks, %m, %t0;\n")
	assert txt.count("red.relaxed.gpu.global.add.v4.f32") in (2, 4)
	txt = txt.replace("red.relaxed.gpu.global.add.v4.f32", "st.global.v4.f32")
	assert not re.search(r"\bred\.", txt) and "gcnt]" not in txt.split("CONSUMER:")[1]
	return txt


def _row_ptx(ro16, ro32):
	ea, eb = _row_edit(ro16, "gt_row16"), _row_edit(ro32, "gt_row32")
	hdr = ".version 8.1\n.target sm_90a\n.address_size 64\n\n.extern .shared .align 1024 .b8 smem[];\n"
	assert ea.startswith(hdr) and eb.startswith(hdr)
	return ("// glue-tag row: fork S's router GEMV (booth-algo, our own PTX) with the split-K reduction moved to the consumer\n"
		+ ea + "\n" + eb[len(hdr):])


def _px_compile(name):
	if name in _px_CU:
		return _cu_compile(name)
	t0 = _px_time.perf_counter()
	h = _px_helper()
	image, how = None, "driver JIT"
	if h:
		try:
			image = h[0].ptx_to_cubin(_px_ptx(name).decode(), ["--gpu-name=sm_90a", "-O3"])
			how = f"toolkit nvPTXCompiler {h[2]} ({h[1]})"
		except RuntimeError as ex:
			how = "driver JIT (nvPTXCompiler: " + str(ex)[:200] + ")"
	_px_STATS["compile_s"][name] = _px_time.perf_counter() - t0
	return image, how


def _px_prefetch(names=None):
	"""Start compiling every shipped module (CPU only) in parallel; _px_Module waits for its own."""
	global _px_POOL
	import concurrent.futures as _cf
	with _px_PLOCK:
		if _px_POOL is None:
			_px_POOL = _cf.ThreadPoolExecutor(max_workers=len(_px_BUNDLE["blobs"]) + len(_px_CU))
		for n in names or (list(_px_CU) + [b for b in _px_BUNDLE["blobs"] if b not in _px_CU]):
			if n not in _px_CUBINS:
				_px_CUBINS[n] = _px_POOL.submit(_px_compile, n)


class _px_Module:
	"""One public module: its cubin (toolkit nvPTXCompiler) or PTX (driver JIT), loaded in the primary context."""

	def __init__(self, name, dev):
		self.name = name
		_px_ok(_px_cu.cuInit(0))
		self.cdev = _px_ok(_px_cu.cuDeviceGet(dev))
		ctx = _px_ok(_px_cu.cuCtxGetCurrent())
		if ctx is None or int(ctx) == 0:
			_px_ok(_px_cu.cuCtxSetCurrent(_px_ok(_px_cu.cuDevicePrimaryCtxRetain(self.cdev))))
		_px_prefetch([name])
		res = _px_CUBINS[name].result()
		t1 = _px_time.perf_counter()
		self.handles = None
		if isinstance(res, dict):
			self.mod, self.handles, how = _cu_load(name, res)
		else:
			image, how = res
			if image is None:
				image = _px_ptx(name) + b"\0"
			self.mod = _px_ok(_px_cu.cuModuleLoadData(image), f"cuModuleLoadData({name})")
		_px_STATS["compiler"][name] = how
		_px_STATS["load_s"][name] = _px_time.perf_counter() - t1
		self.optin = _px_ok(_px_cu.cuDeviceGetAttribute(_px_D.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, self.cdev))
		self.nsm = _px_ok(_px_cu.cuDeviceGetAttribute(_px_D.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, self.cdev))
		self.table = _px_BUNDLE["tables"].get(name, {})
		self.fns = {}
		self.attr_done = set()

	def fn(self, targs):
		key = ",".join(str(v) for v in targs)
		f = self.fns.get(key)
		if f is None:
			short = self.table.get(key)
			if short is None:
				raise RuntimeError(f"ptx: {self.name} has no instance <{key}> (pruned: unreachable on sm_90)")
			if self.handles is not None:
				f = self.fns[key] = self.handles[_px_CU[self.name][3].index(short)]
			else:
				f = self.fns[key] = _px_ok(_px_cu.cuModuleGetFunction(self.mod, short.encode()))
		return f

	def max_dyn_smem(self, f, key, value=None):
		if key in self.attr_done:
			return
		if value is None:
			value = self.optin - _px_ok(_px_cu.cuFuncGetAttribute(_px_A.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f))
		_px_ok(_px_cu.cuFuncSetAttribute(f, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(value)))
		self.attr_done.add(key)

	def occupancy(self, f, threads, smem):
		return _px_ok(_px_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(f, int(threads), int(smem)))


def _px_module(name):
	dev = torch.cuda.current_device()
	key = (dev, name)
	m = _px_MODS.get(key)
	if m is None:
		with _px_LOCK:
			m = _px_MODS.get(key)
			if m is None:
				m = _px_MODS[key] = _px_Module(name, dev)
	return m


def _px_tmap(ptr, dims, strides, box):
	"""cuTensorMapEncodeTiled (BF16, 128B swizzle, L2 256B, no OOB fill) into a 64-byte-aligned host copy."""
	T = _px_cu
	m = _px_ok(T.cuTensorMapEncodeTiled(
		T.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, len(dims), ptr,
		[T.cuuint64_t(d) for d in dims], [T.cuuint64_t(s) for s in strides], [T.cuuint32_t(b) for b in box],
		[T.cuuint32_t(1) for _ in dims], T.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
		T.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, T.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
		T.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE), "cuTensorMapEncodeTiled")
	buf = (_px_ct.c_uint8 * 192)()
	addr = (_px_ct.addressof(buf) + 63) & ~63
	_px_ct.memmove(addr, m.getPtr(), 128)
	return ("tmap", (buf, addr))


def _px_launch(f, grid, block, smem, args, cluster=1, pdl=False):
	"""cuLaunchKernelEx on torch's current stream. args: [(kind, value)], kind u64 | i32 | u32 | tmap | blob."""
	hold = []
	arr = (_px_ct.c_void_p * len(args))()
	for i, (kind, v) in enumerate(args):
		if kind in ("tmap", "blob"):
			hold.append(v[0])
			arr[i] = v[1]
			continue
		c = {"u64": _px_ct.c_uint64, "i32": _px_ct.c_int32, "u32": _px_ct.c_uint32}[kind](v)
		hold.append(c)
		arr[i] = _px_ct.addressof(c)
	cfg = _px_cu.CUlaunchConfig()
	cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = (int(g) for g in grid)
	cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = int(block), 1, 1
	cfg.sharedMemBytes = int(smem)
	cfg.hStream = _px_cu.CUstream(torch.cuda.current_stream().cuda_stream)
	attrs = []
	if cluster > 1:
		a = _px_cu.CUlaunchAttribute()
		a.id = _px_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
		a.value.clusterDim.x, a.value.clusterDim.y, a.value.clusterDim.z = int(cluster), 1, 1
		attrs.append(a)
	if pdl:
		a = _px_cu.CUlaunchAttribute()
		a.id = _px_cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
		a.value.programmaticStreamSerializationAllowed = 1
		attrs.append(a)
	cfg.attrs = attrs
	cfg.numAttrs = len(attrs)
	_px_ok(_px_cu.cuLaunchKernelEx(cfg, f, _px_ct.addressof(arr), 0), "cuLaunchKernelEx")
	del hold


def _px_params(layout, values):
	"""The kernel's by-value Params: zeroed, each field written at the probe's offset."""
	lv = layout["values"]
	size = lv["sizeof_Params"]
	al = max(64, int(lv.get("alignof_Params", 64)))
	buf = (_px_ct.c_uint8 * (size + al))()
	base = (_px_ct.addressof(buf) + al - 1) & ~(al - 1)
	o0 = base - _px_ct.addressof(buf)
	for name, kind in layout["fields"]:
		v = values.get(name)
		if v is None:
			continue
		off = o0 + lv["off_" + name]
		if kind == "ptr":
			_px_struct.pack_into("<Q", buf, off, int(v))
		elif kind == "i32":
			_px_struct.pack_into("<i", buf, off, int(v))
		elif kind == "u32":
			_px_struct.pack_into("<I", buf, off, int(v) & 0xFFFFFFFF)
		elif kind == "f32":
			_px_struct.pack_into("<f", buf, off, float(v))
		elif kind == "tmap":
			_px_ct.memmove(base + lv["off_" + name], v, 128)
	return ("blob", (buf, base))


class _px_BfpExt:
	def __init__(self):
		self.m = _px_module("bfp")
		self.sk2_pdl = 0

	def sk2_set_pdl(self, n):
		self.sk2_pdl = int(n)

	def _sk2_targs(self, ci, tokr, M, fuse):
		cfg = bfp_SK2_CONFIGS[ci]
		name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
		hl, nstage = bfp__sk2_geom(cfg, tokr)
		mt = 2 if tokr == 32 else 1
		if fuse:
			comp, hlk, cl, ot = True, False, 1, "bf16"
			nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
		else:
			comp, hlk, cl, ot = not hl, hl, CL, ("f32" if hl else "bf16")
			nacc = 1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC
		pk = tokr == 8 or M < tokr
		return (mt, tokr, NT, NWR, WSK, UPW, nstage, comp, hlk, nacc, cl, ot, pk, bool(fuse))

	def _launch_sk2(self, targs, Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg, wsr=0, outr=0, part=0, rcnt=0):
		MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OT, PK, FUSE = targs
		NW = NWR * WSK
		R = NWR * NT * 8
		UPS = WSK * UPW
		TU = 768 if COMP else (2048 if HL else 1024)
		WBY = NW * UPW * NT * TU
		XBY = UPS * TOKR * 128
		SST = ((XBY + WBY) + 1023) & ~1023
		TOKS = 16 * MT
		RP = R + ((40 - (R % 32)) % 32)
		CP = R + 1
		NESC = (4 if NSTAGE >= 4 else NSTAGE) if COMP else 1
		smem = (1024 + NSTAGE * SST + 16 * NSTAGE + 32 + NESC * ((TOKS * CP + 3) & ~3) * 4
			+ ((CL - 1) * WSK * TOKS * RP * 4 if CL > 1 else 0) + pmax * 8 + 128)
		f = self.m.fn(targs)
		self.m.max_dyn_smem(f, targs)
		xm = _px_tmap(x.data_ptr(), (64, M, K // 64), (K * 2, 128), (64, M if PK else TOKR, UPS))
		pdl = self.sk2_pdl
		args = [xm, ("u64", Ws.data_ptr()), ("u64", x.data_ptr()), ("u64", out.data_ptr()), ("u64", ptab.data_ptr()),
			("i32", pmax), ("u32", base4), ("i32", M), ("i32", N), ("i32", K), ("i32", dg), ("u64", dbg),
			("u64", wsr), ("u64", outr), ("u64", part), ("u64", rcnt)]
		block = (NW + 1 + NESC) * 32
		if CL > 1 or pdl > 0:
			_px_launch(f, (N // R * CL, 1, 1), block, smem, args + [("i32", pdl)], cluster=CL, pdl=pdl > 0)
		else:
			_px_launch(f, (N // R, 1, 1), block, smem, args + [("i32", 0)])

	def sk2(self, Ws, x, out, ptab, pmax, base4, M, N, K, cfg, tokr, dg, dbgt):
		dbg = dbgt.data_ptr() if dbgt.numel() >= 8192 + 3 * 1024 else 0
		if not (0 <= cfg < len(bfp_SK2_CONFIGS) and tokr in (8, 16, 32)
			and bfp_SK2_PICK.get((bfp_SK2_CONFIGS[cfg][1], tokr)) == bfp_SK2_CONFIGS[cfg][0]):
			raise RuntimeError("sk2: no config")
		self._launch_sk2(self._sk2_targs(cfg, tokr, M, False), Ws, x, out, ptab, int(pmax), int(base4), int(M), int(N),
			int(K), int(dg), dbg)

	def sk2f(self, Ws, Wsr, x, out, outr, ptab, pmax, base4, part, rcnt, M, tokr):
		ci = next((i for i, c in enumerate(bfp_SK2_CONFIGS) if c[0] == "pooler"), None)
		if ci is None or tokr not in (8, 16, 32):
			raise RuntimeError("sk2f: no config")
		self._launch_sk2(self._sk2_targs(ci, tokr, M, True), Ws, x, out, ptab, int(pmax), int(base4), int(M), 4096, 8192,
			0, 0, Wsr.data_ptr(), outr.data_ptr(), part.data_ptr(), rcnt.data_ptr())

	def _pruned(self, *a):
		raise RuntimeError("bf16_proj: this kernel is not shipped (only sk2 runs on sm_90 in this file)")

	skinny_tma_a = gq = wide = gemm90 = _pruned


bfp__ext = None


def bfp__get_ext():
	global bfp__ext
	if bfp__ext is None:
		bfp__ext = _px_BfpExt()
	return bfp__ext


bfp_USE_GQ = False
_px_prev_bfp__static_choice = bfp__static_choice


def bfp__static_choice(layer, m, state):
	ch = _px_prev_bfp__static_choice(layer, m, state)
	return ch if ch[0] in ("sk2", "torch") else ("torch",)


class _px_MoeExt:
	def __init__(self, name):
		self.name = name
		self.m = _px_module(name)
		self.lay = _px_BUNDLE["layout"][name]
		self.v = self.lay["values"]
		self.pdl = 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		V = self.v
		EMAX, HD = V["EMAX"], V["HD"]
		p = dict(wA=w[0].data_ptr(), sA=w[1].data_ptr(), gsA=w[2].data_ptr(), wB=w[3].data_ptr(), sB=w[4].data_ptr(),
			gsB=w[5].data_ptr(), lut=w[6].data_ptr(), normw=w[7].data_ptr(), wAf=w[8].data_ptr(),
			wBf=w[9].data_ptr(), wAu=w[10].data_ptr(), wBu=w[11].data_ptr())
		if len(w) > 13:
			p.update(wAn=w[12].data_ptr(), wBn=w[13].data_ptr())
		else:
			p.update(wAn=p["wAf"], wBn=p["wBf"])
		if V["WGS"]:
			if not len(w) > 13:
				raise RuntimeError("OKC_WGS needs the WGS weight copies (w[12], w[13])")
			if scratch[1].numel() < EMAX + EMAX * HD + V["WGS_FIXF"]:
				raise RuntimeError("OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])")
			p.update(wAs=w[12].data_ptr(), wBs=w[13].data_ptr())
		p.update(zero=0, x=x.data_ptr(), topk_ids=ids.data_ptr(), topk_w=tw.data_ptr(), M=x.size(0), lo=lo, nloc=nloc)
		if V["WGS"] and (ids.data_ptr() & 15 or not ids.is_contiguous()):
			raise RuntimeError("topk_ids must be 16 B aligned and contiguous")
		ib = scratch[0].data_ptr()
		if scratch[0].numel() < 8 + 1024 + EMAX:
			raise RuntimeError("scratch[0] needs the second ss copy")
		ss = scratch[1].data_ptr()
		ybuf = ss + 4 * EMAX
		inter = scratch[2].data_ptr()
		p.update(ctr=ib, doneA=ib + 4 * 8, ss=ss, ss1=ib + 4 * (8 + 1024), ybuf=ybuf, inter=inter)
		if V["WGS"]:
			if scratch[2].numel() < (EMAX + 2 * V["WGS_XROWS"]) * HD:
				raise RuntimeError("OKC_WGS needs xA / xB after inter (scratch[2])")
			xA = inter + 2 * EMAX * HD
			p.update(xA=xA, xB=xA + 2 * V["WGS_XROWS"] * HD, xready=ib + 4 * (8 + 512),
				doneAs=ybuf + 4 * (EMAX * HD + 2 * V["WGS_SLOTS"] * 4 * V["WGS_FIXW"]) + 4 * (2 * V["WGS_SLOTS"] * 4))
		p.update(out=out.data_ptr(), dbg=scratch[3].data_ptr() if len(scratch) > 3 else 0)
		sm = V["smem"]
		big = p["M"] >= V["BIGM"]
		f = self.m.fn((big,))
		for b in (False, True):   # the C++'s one-time cudaFuncSetAttribute on both instances (those shipped)
			if ",".join([str(b)]) in self.m.table:
				self.m.max_dyn_smem(self.m.fn((b,)), ("moe", b), sm)
		_px_launch(f, (int(grid), 1, 1), V["NTL"], sm, [_px_params(self.lay, p)], pdl=bool(self.pdl))


class _px_MoeUnavailable:
	"""A moe build this file does not ship (block scales outside the PRMT decode's range): the tuner's timing of the"""

	def okc_set_pdl(self, on):
		pass

	def okc_run(self, *a):
		raise RuntimeError("moe: build not shipped for these weights")


def _ma_ext(defines=None):
	defines = tuple(MOE_DEFINES if defines is None else defines)
	if DQ7 and "-DOKC_DQ7=1" not in defines:
		defines = defines + ("-DOKC_DQ7=1",)
	if defines not in _MA_EXTS:
		want = set(defines) - {"-DOKC_DQ7=1"}
		name = next((m for m, d in _px_BUNDLE["defines"].items() if d is not None and set(d) - {"-DOKC_DQ7=1"} == want),
			None)
		_MA_EXTS[defines] = _px_MoeExt(name) if name is not None else _px_MoeUnavailable()
		_MA_EXTS[defines].okc_set_pdl(1 if _MA_PDL else 0)
	return _MA_EXTS[defines]


# github.com/vjeux/okc-2026 @ f35a41e muse_bf16_proj.py (Copyright vjeux, Apache-2.0), unmodified TU, shipped as PTX:
# The launchers port its C++ host code (launch_gqx; rk) with the same smem, attributes, tensor maps, cluster and args.
class _px_PubExt:
	def __init__(self):
		self.pp = _px_BUNDLE.get("pubproj") or {}
		self.mods = {}

	def _m(self, name):
		m = self.mods.get(name)
		if m is None:
			if name not in _px_BUNDLE["blobs"] and name not in _px_CU:
				raise RuntimeError(f"ptx: public module {name} is not shipped in this file")
			m = self.mods[name] = _px_module(name)
		return m

	def gqx(self, W, x, out, M, N, K, bn, nwg, cl, nstage):
		lines = {tuple(v) + (int(k.split("|")[1]),) for k, v in self.pp.get("gqx_configs", {}).items()}
		if (int(nwg), int(cl), int(nstage), int(bn)) not in lines:
			raise RuntimeError("gqx: no config")
		BN, NWG, NSTAGE, CL = int(bn), int(nwg), int(nstage), int(cl)
		BM = NWG * 64
		ST = BM * 128 + BN * 128
		smem = 1024 + NSTAGE * ST + 16 * NSTAGE + 16 + ((BN // 8) * NWG * 128 * 16 if CL > 1 else 0)
		m = self._m("pub_gqx")
		f = m.fn((BN, NWG, NSTAGE, CL))
		if ("gqx", BN, NWG, NSTAGE, CL) not in m.attr_done:
			_px_ok(_px_cu.cuFuncSetAttribute(f, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem)))
			if CL > 8:
				_px_ok(_px_cu.cuFuncSetAttribute(f, _px_A.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1))
			m.attr_done.add(("gqx", BN, NWG, NSTAGE, CL))
		mW = _px_tmap(W.data_ptr(), (W.size(1), W.size(0)), (W.size(1) * 2,), (64, BM))
		mX = _px_tmap(x.data_ptr(), (int(K), int(M)), (int(K) * 2,), (64, int(M) if M < BN else BN))
		_px_launch(f, (N // BM * CL, 1, 1), NWG * 128 + 32, smem,
			[mW, mX, ("u64", out.data_ptr()), ("i32", M), ("i32", N), ("i32", K)], cluster=CL)

_px_PUB = None


def _px_pub():
	global _px_PUB
	if _px_PUB is None:
		_px_PUB = _px_PubExt()
	return _px_PUB


class _px_Att7Ext:
	def __init__(self):
		self.m = _px_module("att7")
		self.lay = _px_BUNDLE["layout"]["att7"]
		self.v = self.lay["values"]
		self.sets = {}
		self.major = _px_ok(_px_cu.cuDeviceGetAttribute(_px_D.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.m.cdev))

	def _set(self, L):
		s = self.sets.get(L)
		if s is None:
			V, m = self.v, self.m
			sm_n, sm_f = V[f"smem_{L}_0"], V[f"smem_{L}_1"]
			ntx_n, ntx_f = V[f"ntx_{L}_0"], V[f"ntx_{L}_1"]
			k = {mode: m.fn((L, False, mode)) for mode in (1, 3, 5, 7)}
			k["flat"] = m.fn((L, True, 0))
			for mode in (1, 3, 5, 7):
				m.max_dyn_smem(k[mode], (L, mode), sm_n)
			m.max_dyn_smem(k["flat"], (L, "flat"), sm_f)
			s = self.sets[L] = dict(k=k, sm_n=sm_n, sm_f=sm_f, ntx_n=ntx_n, ntx_f=ntx_f,
				occ_c=m.occupancy(k[3], ntx_n, sm_n), occ_c1=m.occupancy(k[7], ntx_n, sm_n),
				occ_f=m.occupancy(k["flat"], ntx_f, sm_f), nsm=m.nsm)
		return s

	def run(self, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, ws_acc, ws_l,
		ws_cnt, B, L, Hq, Hkv, P, window, rope, n_splits, flat, nc, scale_log2, dbg, cs, ncl, scratch, bar, tma):
		V = self.v
		if not (P > 0 and (P & (P - 1)) == 0):
			raise RuntimeError("page size must be a power of two")
		if k_cache.numel() // (Hkv * 64) >= (1 << 31):
			raise RuntimeError("cache rows must fit in 31 bits")
		if n_splits > 1024 and V["OKC_MAGICDIV"]:
			raise RuntimeError("OKC_MAGICDIV: n_splits <= 1024")
		row_bytes = Hkv * 64
		if row_bytes & (row_bytes - 1):
			raise RuntimeError("Hkv * 64 must be a power of two")
		if V["OKC_OFF32"] and ws_acc.numel() >= (1 << 31):
			raise RuntimeError("OKC_OFF32: workspace too large")
		if B * (Hkv // 2) > 4096:
			raise RuntimeError("at most 4096 (request, kv pair) slots in the counter workspace")
		if V["OKC_OFF32"] and (qkv.numel() >= (1 << 31) or out.numel() >= (1 << 31) or page_table.numel() >= (1 << 31)):
			raise RuntimeError("OKC_OFF32: qkv / out / page table too large")
		p = dict(qkv=qkv.data_ptr(), seq_lens=seq_lens.data_ptr(), cache_loc=cache_loc.data_ptr(),
			k_cache=k_cache.data_ptr(), v_cache=v_cache.data_ptr(), page_table=page_table.data_ptr(),
			k_scale=k_scale.data_ptr(), v_scale=v_scale.data_ptr(), inv_freq=inv_freq.data_ptr(),
			out=out.data_ptr(), ws_acc=ws_acc.data_ptr(), ws_l=ws_l.data_ptr(), ws_cnt=ws_cnt.data_ptr(),
			B=B, Hq=Hq, Hkv=Hkv, P=P, lp=(P - 1).bit_length(), max_pages=page_table.size(1), window=window,
			rope=rope, n_splits=n_splits, flat=flat, nc=nc,
			ns_magic=(((1 << 32) + n_splits - 1) // n_splits) if 2 <= n_splits <= 1024 else 0,
			dbg=dbg.data_ptr() if dbg is not None else 0, cs=cs, ncl=ncl, scratch=scratch.data_ptr(),
			bar=bar.data_ptr(), ld_qkv=qkv.size(-1), row_bytes=row_bytes, lrb=(row_bytes - 1).bit_length(),
			off32=1 if (k_cache.numel() < (1 << 32) and v_cache.numel() < (1 << 32)) else 0,
			scale_log2=scale_log2)
		grid = (n_splits, 1 if flat else B, Hkv // 2)
		if V["OKC_TMA"] and (tma & 1) and self.major >= 9:
			raise RuntimeError("attention: TMA cache loads are compiled out of this build")
		p["tma"] = 0
		p["coop"] = ((tma >> 1) & 1) if V["OKC_COOP"] else 0
		p["w0"] = ((tma >> 2) & 4095) or 1024
		pdl = bool((tma >> 16) & 1) and self.major >= 9
		s = self._set(L)
		p["pdlf"] = 1 if pdl else 0
		clusters = self.major >= 9
		ctas = grid[0] * grid[1] * grid[2]
		nsm = s["nsm"]
		if p["coop"] and ctas > (s["occ_f"] if flat else s["occ_c"]) * nsm:
			p["coop"] = 0
		p["resident"] = 1 if (flat and grid[1] * grid[2] == 1 and grid[0] == 2 * nsm and s["occ_f"] >= 2) else 0
		p["unev"] = (nsm if (V["OKC_UNEV"] and not flat and p["coop"] and p["w0"] != 1024 and grid[1] * grid[2] == 1
			and nsm < grid[0] <= 2 * nsm) else 0)
		cl = cs > 1 and clusters
		if cl or (not flat and cs > 1):
			raise RuntimeError("attention: cluster plans are not shipped (no scored shape or check uses them)")
		k = s["k"]
		kern = k["flat"] if flat else k[3 if p["coop"] else 1]
		if not flat and not (V["OKC_UNEV"] and p["unev"]):
			kmax = min(window + L - 1, page_table.size(1) * P) if window else page_table.size(1) * P
			if V["OKC_TCHUNK"] and n_splits * 64 >= kmax:
				kern = k[7 if p["coop"] else 5]
		if V["OKC_COOPGUARD"] and p["coop"] and not flat:
			occ_k, plain = (s["occ_c1"], k[5]) if kern is k[7] else (s["occ_c"], k[1])
			if ctas > occ_k * nsm:
				p["coop"], kern = 0, plain
		sm = s["sm_f"] if flat else s["sm_n"]
		pad = _ATT_PAD_MAP.get(B * L, 0) if (not flat and window) else 0
		if pad > sm:
			self.m.max_dyn_smem(kern, ("pad", L, pad, id(kern)), pad)
			sm = pad
		_px_launch(kern, grid, s["ntx_f"] if flat else s["ntx_n"], sm,
			[_px_params(self.lay, p)], pdl=pdl)


_ATT7 = None


def _att7():
	global _ATT7
	if _ATT7 is None:
		_ATT7 = _px_Att7Ext()
	return _ATT7


_px_previous_prepare = prepare


def prepare(weights):
	_px_prefetch()
	return _px_previous_prepare(weights)


_PIN_MM = {(1, 'qkv'): 'bfp', (1, 'o'): 'bfp', (1, 'un'): 'bfp', (1, 'pr'): 'bfpf', (8, 'qkv'): 'bfp', (8, 'o'): 'bfp', (8, 'un'): 'bfp', (8, 'pr'): 'bfpf', (16, 'qkv'): 'bfp', (16, 'o'): 'bfp', (16, 'un'): 'bfp', (16, 'pr'): 'bfp', (32, 'qkv'): 'bfp', (32, 'o'): 'bfp', (32, 'un'): 'bfp', (32, 'pr'): 'bfp', (128, 'qkv'): True, (128, 'o'): True, (128, 'pr'): True, (128, 'un'): True, (256, 'qkv'): True, (256, 'o'): True, (256, 'pr'): True, (256, 'un'): True}
_PIN_MOE = {1: 'agent', 8: 'agent', 16: 'agent', 32: 'agent', 128: 'agent', 256: 'agent'}
_PIN_GLUEV2 = {1: False, 8: False, 16: False, 32: False, 128: False, 256: False}
_PIN_BFP = {('qkv_gate', 1): 'sk2', ('o', 1): 'sk2', ('pooler', 1): 'sk2', ('unpooler', 1): 'sk2', ('router', 1): 'sk2', ('qkv_gate', 8): 'sk2', ('o', 8): 'sk2', ('pooler', 8): 'sk2', ('unpooler', 8): 'sk2', ('router', 8): 'sk2', ('qkv_gate', 16): 'sk2', ('o', 16): 'sk2', ('pooler', 16): 'sk2', ('unpooler', 16): 'sk2', ('router', 16): 'sk2', ('qkv_gate', 32): 'sk2', ('o', 32): 'sk2', ('pooler', 32): 'sk2', ('unpooler', 32): 'sk2', ('router', 32): 'sk2'}
_pin_previous_prepare = prepare


def _pin_bfp_ok(bst, layer, m, kind):
	"""A pinned bf16_proj kernel only where it exists and passed bf16_proj's own selftest on this GPU."""
	if kind == 'torch':
		return True
	if kind == 'sk2' and bfp__sk2_name(layer, m) not in bst.get('sk2', {}):
		return False
	return bfp__route_key(layer, m, kind) not in bst.get('disabled', ())


def prepare(weights):
	state = _pin_previous_prepare(weights)
	bst = state.get('bfp')
	for (T, name), value in _PIN_MM.items():
		if value in ('bfp', 'bfpf') and bst is None:
			continue
		state.setdefault('mm_pick', {})[(T, name)] = value
	for T, value in _PIN_MOE.items():
		state.setdefault('moe_pick', {})[T] = value
	for T, value in _PIN_GLUEV2.items():
		state.setdefault('gluev2', {})[T] = value
	if bst is not None:
		for (layer, m), kind in _PIN_BFP.items():
			if _pin_bfp_ok(bst, layer, m, kind):
				bst.setdefault('choice', {})[(layer, m)] = (kind,)
	return state


#   "gqx"  qkv: the public bf16_proj gqx kernel (github.com/vjeux/okc-2026 @ f35a41e, muse_bf16_proj.py, Copyright vjeux,
#          Apache-2.0), which the base ships as nvcc 13.0 PTX (_px_pub().gqx), at the public GQX_CONFIGS entry for
#          code, embedded verbatim below as _F2_FN_SRC (sha256 9b37d35f...; run as its own module, its PTX compiled by
import hashlib as _f2_hashlib

_F2_ROUTES = {(128, 'pr'): 'fn', (128, 'qkv'): 'gqx', (256, 'pr'): 'fn', (256, 'qkv'): 'fn'}
_F2_FN_SHA = "943fbced70ff1f0acce09e9428b1c3f47be02c47b4f5644d739e147bbc34f623"
_F2_FN_SRC = r'''"""Fork N: BF16 projections for 32 < m <= 256 tokens (verify 16 and verify 32) as hand-written PTX, our own generator."""
import ctypes
import struct
from dataclasses import dataclass

import torch

CONFIGS = {
    (4096, 8192): dict(BN=128, MT=2, NWG=1, NS=8, XO=1),
    (8192, 4096): dict(BN=128, MT=2, NWG=2, NS=6, XO=0),
    (8192, 1024): dict(BN=128, MT=2, NWG=2, NS=6, XO=0),
    (2304, 8192): dict(BW=144, MT=4, NS=8, S=2),
    (4608, 8192): dict(BW=144, MT=4, NS=8),
}

CONFIGS_M128 = {
    (4096, 8192): dict(BW=64, MT=2, NS=12),
    (4608, 8192): dict(BW=72, MT=2, NS=12),
}


def config_for(n, k, m):
  """The tuned config for (N, K) at m tokens, or None (then use cuBLAS / the caller's route)."""
  if 32 < m <= 128:
    return CONFIGS_M128.get((n, k))
  if 128 < m <= 256:
    return CONFIGS.get((n, k))
  return None


@dataclass(frozen=True)
class Cfg:
  N: int
  K: int
  BN: int = 128
  MT: int = 2
  NWG: int = 1
  NS: int = 8
  XO: int = 0
  OUT: str = "bf16"

  @property
  def BM(self): return 64 * self.NWG
  @property
  def KB(self): return self.K // 64
  @property
  def NW(self): return self.N // self.BM
  @property
  def GRID(self): return self.NW * self.MT
  @property
  def WT(self): return self.BM * 128
  @property
  def XT(self): return self.BN * 128
  @property
  def ST(self): return self.WT + self.XT
  @property
  def NACC(self): return self.BN // 2
  @property
  def NC(self): return self.NWG * 128
  @property
  def BAR(self): return self.NS * self.ST
  @property
  def EPI(self): return self.BN * self.BM * (2 if self.OUT == "bf16" else 4)
  @property
  def SMEM(self): return max(self.BAR, self.EPI) + 16 * self.NS + 64 + 1024
  @property
  def THREADS(self): return 128 * (self.NWG + 1)
  @property
  def name(self):
    return f"okc_n256_n{self.N}_k{self.K}_bn{self.BN}_mt{self.MT}_w{self.NWG}_s{self.NS}_o{self.XO}_{self.OUT}"

  def check(self):
    assert self.K % 64 == 0 and self.N % self.BM == 0 and self.NWG in (1, 2) and self.BN in (64, 128, 256)
    assert self.ST % 1024 == 0 and self.OUT in ("bf16", "f32") and self.SMEM <= 232448
    if self.XO:
      assert self.MT == 2 and self.NW % 2 == 0


def _tile_split(c, e, t, wt, mt, tmp):
  """wt = W tile, mt = token tile of the tile index in register t."""
  if not c.XO:
    e(f"div.u32 {wt}, {t}, {c.MT};")
    e(f"rem.u32 {mt}, {t}, {c.MT};")
  else:
    e(f"and.b32 {tmp}, {t}, 1;")
    e(f"shr.u32 {wt}, {t}, 2;")
    e(f"mad.lo.u32 {wt}, {wt}, 2, {tmp};")
    e(f"bfe.u32 {mt}, {t}, 1, 1;")


def _copy_out(c, e, r, lab, esz):
  """[BN tokens][BM rows] tile of esz-byte elements (row bytes RB, 16-byte chunk index XOR (token & 7)) -> 16-byte"""
  RB = c.BM * esz
  NCH = RB // 16
  assert NCH & (NCH - 1) == 0 and NCH >= 8
  r(".b32", "%o0", "%o1", "%o2", "%o3", "%ot", "%otok", "%och", "%oa", "%on", "%ogt")
  r(".b64", "%og")
  r(".pred", "%po")
  e("sub.u32 %ot, %tx, 128;")
  lab("O_LOOP")
  e(f"setp.ge.u32 %po, %ot, {c.BN * NCH};")
  e("@%po bra O_DONE;")
  e(f"shr.u32 %otok, %ot, {NCH.bit_length() - 1};")
  e(f"and.b32 %och, %ot, {NCH - 1};")
  e("add.u32 %ogt, %otok, %mt0;")
  e("setp.ge.u32 %po, %ogt, %m;")
  e("@%po bra O_DONE;")
  e("and.b32 %oa, %otok, 7;")
  e("xor.b32 %oa, %oa, %och;")
  e("shl.b32 %oa, %oa, 4;")
  e(f"mad.lo.u32 %oa, %otok, {RB}, %oa;")
  e("add.u32 %oa, %oa, %sb;")
  e("ld.shared.v4.b32 {%o0, %o1, %o2, %o3}, [%oa];")
  e(f"mul.lo.u32 %on, %tile, {c.BM};")
  e(f"mad.lo.u32 %on, %och, {16 // esz}, %on;")
  e(f"mad.lo.u32 %on, %ogt, {c.N}, %on;")
  e(f"mul.wide.u32 %og, %on, {esz};")
  e("add.u64 %og, %gy, %og;")
  e("st.global.v4.b32 [%og], {%o0, %o1, %o2, %o3};")
  e(f"add.u32 %ot, %ot, {c.NC};")
  e("bra.uni O_LOOP;")
  lab("O_DONE")


def _epi_bf16(c, e, r, lab):
  """Fragment (warp q of warpgroup cw, lane l): rows cw*64 + q*16 + (l>>2) (+8), tokens 8j + 2(l&3) (+1)."""
  RB = c.BM * 2
  for j in range(c.BN // 8):
    r(".b32", f"%x{2 * j}", f"%x{2 * j + 1}")
    e(f"cvt.rn.bf16x2.f32 %x{2 * j}, %d{4 * j + 1}, %d{4 * j};")
    e(f"cvt.rn.bf16x2.f32 %x{2 * j + 1}, %d{4 * j + 3}, %d{4 * j + 2};")
  r(".b32", "%sm_tok", "%sm_ch", "%sm_a", "%sm_t", "%sm_mat")
  e("shr.u32 %sm_mat, %lane, 3;")
  e("and.b32 %sm_tok, %lane, 7;")
  e("shr.u32 %sm_t, %sm_mat, 1;")
  e("mad.lo.u32 %sm_tok, %sm_t, 8, %sm_tok;")
  e("and.b32 %sm_t, %sm_mat, 1;")
  e("mad.lo.u32 %sm_ch, %cw, 8, %sm_t;")
  e("mad.lo.u32 %sm_ch, %eq, 2, %sm_ch;")
  for jj in range(0, c.BN // 8, 2):
    e(f"add.u32 %sm_t, %sm_tok, {jj * 8};")
    e("and.b32 %sm_a, %sm_t, 7;")
    e("xor.b32 %sm_a, %sm_a, %sm_ch;")
    e("shl.b32 %sm_a, %sm_a, 4;")
    e(f"mad.lo.u32 %sm_a, %sm_t, {RB}, %sm_a;")
    e("add.u32 %sm_a, %sm_a, %sb;")
    e(f"stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%sm_a], "
      f"{{%x{2 * jj}, %x{2 * jj + 1}, %x{2 * jj + 2}, %x{2 * jj + 3}}};")
  e(f"bar.sync 1, {c.NC};")
  _copy_out(c, e, r, lab, 2)


@dataclass(frozen=True)
class CfgT:
  """Non-swapped tile: 64 tokens (wgmma M, A = x tile) by BW weight rows (wgmma N, B = W tile), one consumer"""
  N: int
  K: int
  BW: int = 144
  MT: int = 4
  NS: int = 8
  OUT: str = "f32"
  S: int = 1

  @property
  def KB(self): return self.K // 64
  @property
  def NWT(self): return self.N // self.BW
  @property
  def NT(self): return self.NWT * self.MT
  @property
  def GRID(self): return self.NT * self.S
  @property
  def NBH(self): return self.BW // 16
  @property
  def XT(self): return 64 * 128
  @property
  def WT(self): return self.BW * 128
  @property
  def ST(self): return self.XT + self.WT
  @property
  def NACC(self): return self.BW // 2
  @property
  def BAR(self): return self.NS * self.ST
  @property
  def SMEM(self): return self.BAR + 16 * self.NS + 64 + 1024
  @property
  def THREADS(self): return 256
  @property
  def BN(self): return 64
  @property
  def BM(self): return self.BW
  @property
  def name(self):
    return f"okc_n256t_n{self.N}_k{self.K}_bw{self.BW}_mt{self.MT}_s{self.NS}_{self.OUT}_k{self.S}"

  def check(self):
    assert self.K % 64 == 0 and self.N % self.BW == 0 and self.BW % 8 == 0 and 8 <= self.BW <= 256
    assert self.S in (1, 2) and (self.S == 1 or (self.BW % 16 == 0 and self.KB % 2 == 0))
    assert self.ST % 1024 == 0 and self.OUT in ("bf16", "f32") and self.SMEM <= 232448


def gen_t(c: CfgT) -> str:
  """PTX of the tokens-as-M kernel: params (y, m, wmap, xmap). Tile t: W tile t / MT, tokens [(t % MT) * 64, +64);"""
  c.check()
  L, regs = [], {}

  def r(ty, *names):
    for n in names:
      regs[n] = ty

  def e(s):
    L.append("\t" + s)

  def lab(s):
    L.append(s + ":")

  NS, ST, XT = c.NS, c.ST, c.XT
  KB = c.KB // c.S
  FULL, EMPTY = c.BAR, c.BAR + 8 * NS
  r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%tile", "%mt0", "%rank", "%tq")
  r(".b64", "%gy", "%gwm", "%gxm", "%gws", "%gsy")
  r(".pred", "%pp")
  e("mov.u32 %tx, %tid.x;")
  e("shr.u32 %warp, %tx, 5;")
  e("and.b32 %lane, %tx, 31;")
  e("shr.u32 %wg, %tx, 7;")
  e("mov.u32 %cid, %ctaid.x;")
  e("mov.u32 %sraw, smem;")
  e("add.u32 %sb, %sraw, 1023;")
  e("and.b32 %sb, %sb, -1024;")
  e("ld.param.u64 %gy, [p_y];")
  e("cvta.to.global.u64 %gy, %gy;")
  e("ld.param.u32 %m, [p_m];")
  e("mov.b64 %gwm, p_wmap;")
  e("cvta.param.u64 %gwm, %gwm;")
  e("mov.b64 %gxm, p_xmap;")
  e("cvta.param.u64 %gxm, %gxm;")
  e("ld.param.u64 %gws, [p_ws];")
  e("cvta.to.global.u64 %gws, %gws;")
  e("ld.param.u64 %gsy, [p_sync];")
  e("cvta.to.global.u64 %gsy, %gsy;")
  e(f"rem.u32 %tq, %cid, {c.NT};")
  e(f"div.u32 %rank, %cid, {c.NT};")
  e(f"div.u32 %tile, %tq, {c.MT};")
  e(f"rem.u32 %mt0, %tq, {c.MT};")
  e("shl.b32 %mt0, %mt0, 6;")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra INIT_DONE;")
  for s_ in range(NS):
    e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s_}], 1;")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s_}], 128;")
  e("fence.mbarrier_init.release.cluster;")
  e("fence.proxy.async.shared::cta;")
  lab("INIT_DONE")
  e("bar.sync 0;")
  e("setp.ne.u32 %pp, %wg, 0;")
  e("@%pp bra CONSUMER;")

  r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi")
  r(".pred", "%pwait", "%pwrap", "%plast")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra PROD_DONE;")
  e("prefetch.tensormap [%gwm];")
  e("prefetch.tensormap [%gxm];")
  e("mov.u32 %pzero, 0;")
  e(f"mul.lo.u32 %pwr, %tile, {c.KB};")
  e(f"mad.lo.u32 %pwr, %rank, {KB}, %pwr;")
  e(f"mul.lo.u32 %pwr, %pwr, {c.BW};")
  e(f"mul.lo.u32 %pk, %rank, {KB * 64};")
  e("mov.u32 %ps, 0;")
  e("mov.u32 %pph, 1;")
  e("mov.u32 %pi, 0;")
  lab("P_LOOP")
  e("mad.lo.u32 %pfull, %ps, 8, %sb;")
  lab("P_WAIT")
  e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
  e("@!%pwait bra P_WAIT;")
  e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {ST};")
  e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
  e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
    f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
  e(f"add.u32 %pdst, %pdst, {XT};")
  e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
    f"[%pdst], [%gwm, {{%pzero, %pwr}}], [%pfull+{FULL}];")
  e("add.u32 %pk, %pk, 64;")
  e(f"add.u32 %pwr, %pwr, {c.BW};")
  e("add.u32 %ps, %ps, 1;")
  e(f"setp.eq.u32 %pwrap, %ps, {NS};")
  e("@%pwrap mov.u32 %ps, 0;")
  e("@%pwrap xor.b32 %pph, %pph, 1;")
  e("add.u32 %pi, %pi, 1;")
  e(f"setp.lt.u32 %plast, %pi, {KB};")
  e("@%plast bra P_LOOP;")
  lab("PROD_DONE")
  e("ret;")

  lab("CONSUMER")
  NA = c.NACC
  if c.S == 2:
    r(".b32", "%sflag")
    r(".b64", "%gfa", "%gca")
    e(f"mul.wide.u32 %gca, %tq, 4;")
    e("add.u64 %gca, %gsy, %gca;")
    e(f"add.u64 %gfa, %gca, {4 * c.NT};")
    e("ld.relaxed.gpu.global.u32 %sflag, [%gfa];")
  for i in range(NA):
    r(".f32", f"%d{i}")
    e(f"mov.f32 %d{i}, 0f00000000;")
  r(".b32", "%ci", "%cs", "%cph", "%cfull", "%cst", "%ca", "%cb", "%cdh", "%cprev")
  r(".b64", "%da", "%db")
  r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
  e("setp.eq.u32 %pt, %tx, %tx;")
  e("mov.u32 %cdh, 0x40000040;")
  e("mov.u32 %ci, 0;")
  e("mov.u32 %cs, 0;")
  e("mov.u32 %cph, 0;")
  e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
  acc = "{" + ", ".join(f"%d{i}" for i in range(NA)) + "}"
  lab("C_LOOP")
  e("mad.lo.u32 %cfull, %cs, 8, %sb;")
  lab("C_WAIT")
  e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
  e("@!%cwait bra C_WAIT;")
  e(f"mad.lo.u32 %ca, %cs, {ST}, %sb;")
  e(f"add.u32 %cb, %ca, {XT};")
  e("shr.u32 %ca, %ca, 4;")
  e("shr.u32 %cb, %cb, 4;")
  e("or.b32 %ca, %ca, 0x10000;")
  e("or.b32 %cb, %cb, 0x10000;")
  e("wgmma.fence.sync.aligned;")
  for kk in range(4):
    e("mov.b64 %da, {%ca, %cdh};")
    e("mov.b64 %db, {%cb, %cdh};")
    e(f"wgmma.mma_async.sync.aligned.m64n{c.BW}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
    if kk < 3:
      e("add.u32 %ca, %ca, 2;")
      e("add.u32 %cb, %cb, 2;")
  e("wgmma.commit_group.sync.aligned;")
  e("wgmma.wait_group.sync.aligned 1;")
  e("setp.eq.u32 %cfirst, %ci, 0;")
  e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
  e(f"add.u32 %cprev, %cfull, {EMPTY};")
  e("add.u32 %ci, %ci, 1;")
  e("add.u32 %cs, %cs, 1;")
  e(f"setp.eq.u32 %cwrap, %cs, {NS};")
  e("@%cwrap mov.u32 %cs, 0;")
  e("@%cwrap xor.b32 %cph, %cph, 1;")
  e(f"setp.lt.u32 %clast, %ci, {KB};")
  e("@%clast bra C_LOOP;")
  e("wgmma.wait_group.sync.aligned 0;")
  jown = range(c.BW // 8)
  if c.S == 2:
    _rs2_t(c, e, r, lab)
  esz = 4 if c.OUT == "f32" else 2
  r(".b32", "%et", "%ec", "%eq", "%ex0", "%ex1")
  r(".b64", "%ea", "%eb")
  r(".pred", "%pe0", "%pe1")
  e("and.b32 %eq, %warp, 3;")
  e("shr.u32 %et, %lane, 2;")
  e("mad.lo.u32 %et, %eq, 16, %et;")
  e("add.u32 %et, %et, %mt0;")
  e("setp.lt.u32 %pe0, %et, %m;")
  e("add.u32 %ec, %et, 8;")
  e("setp.lt.u32 %pe1, %ec, %m;")
  e("and.b32 %ec, %lane, 3;")
  e("shl.b32 %ec, %ec, 1;")
  e(f"mad.lo.u32 %ec, %tile, {c.BW}, %ec;")
  e(f"mad.lo.u32 %ec, %et, {c.N}, %ec;")
  e(f"mul.wide.u32 %ea, %ec, {esz};")
  e("add.u64 %ea, %gy, %ea;")
  e(f"add.u64 %eb, %ea, {8 * c.N * esz};")
  def stores(js):
    for j in js:
      if c.OUT == "f32":
        e(f"@%pe0 st.global.v2.f32 [%ea+{j * 8 * esz}], {{%d{4 * j}, %d{4 * j + 1}}};")
        e(f"@%pe1 st.global.v2.f32 [%eb+{j * 8 * esz}], {{%d{4 * j + 2}, %d{4 * j + 3}}};")
      else:
        e(f"cvt.rn.bf16x2.f32 %ex0, %d{4 * j + 1}, %d{4 * j};")
        e(f"cvt.rn.bf16x2.f32 %ex1, %d{4 * j + 3}, %d{4 * j + 2};")
        e(f"@%pe0 st.global.b32 [%ea+{j * 8 * esz}], %ex0;")
        e(f"@%pe1 st.global.b32 [%eb+{j * 8 * esz}], %ex1;")
  if c.S == 1:
    stores(jown)
  else:
    r(".pred", "%prk")
    e("setp.ne.u32 %prk, %rank, 0;")
    e("@%prk bra E_RANK1;")
    stores(range(c.NBH))
    e("ret;")
    lab("E_RANK1")
    stores(range(c.NBH, 2 * c.NBH))
  e("ret;")
  head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
          ".extern .shared .align 1024 .b8 smem[];", "",
          f".visible .entry {c.name}(",
          "\t.param .u64 p_y, .param .u32 p_m, .param .u64 p_ws, .param .u64 p_sync,",
          "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_xmap[128]", ")",
          f".maxntid {c.THREADS}, 1, 1", "{"]
  decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
  return "\n".join(head + decl + L + ["}", ""])


def _rs2_t(c, e, r, lab):
  """S = 2 reduce-scatter. Rank 0 owns n8 blocks [0, NBH), rank 1 [NBH, 2 NBH). Each thread stores its other-rank"""
  NBH = c.NBH
  r(".b32", "%rt", "%rz", "%rold")
  r(".b64", "%rp", "%rq")
  r(".pred", "%pr0", "%prl", "%prs")
  r(".f32", "%rv0", "%rv1", "%rv2", "%rv3")
  e("sub.u32 %rt, %tx, 128;")
  e("setp.eq.u32 %pr0, %rank, 0;")
  e("mul.lo.u32 %rz, %tq, 2;")
  e("selp.u32 %rold, 1, 0, %pr0;")
  e("add.u32 %rz, %rz, %rold;")
  e(f"mul.lo.u32 %rz, %rz, {NBH * 128};")
  e("add.u32 %rz, %rz, %rt;")
  e("mul.wide.u32 %rp, %rz, 16;")
  e("add.u64 %rp, %gws, %rp;")
  e("@!%pr0 bra RS_SEND1;")
  for jj in range(NBH):
    j = NBH + jj
    e(f"st.global.v4.f32 [%rp+{jj * 128 * 16}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
  e("bra.uni RS_SENT;")
  lab("RS_SEND1")
  for jj in range(NBH):
    j = jj
    e(f"st.global.v4.f32 [%rp+{jj * 128 * 16}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
  lab("RS_SENT")
  e("bar.sync 1, 128;")
  e("setp.ne.u32 %prs, %rt, 0;")
  e("@%prs bra RS_SYNCED;")
  e("atom.add.acq_rel.gpu.global.u32 %rold, [%gca], 1;")
  e("setp.eq.u32 %prl, %rold, 1;")
  e("@!%prl bra RS_SPIN;")
  e("st.relaxed.gpu.global.u32 [%gca], 0;")
  e("xor.b32 %rold, %sflag, 1;")
  e("st.release.gpu.global.u32 [%gfa], %rold;")
  e("bra.uni RS_SYNCED;")
  lab("RS_SPIN")
  e("ld.acquire.gpu.global.u32 %rold, [%gfa];")
  e("setp.eq.u32 %prl, %rold, %sflag;")
  e("@%prl bra RS_SPIN;")
  lab("RS_SYNCED")
  e("bar.sync 1, 128;")
  e("mul.lo.u32 %rz, %tq, 2;")
  e("add.u32 %rz, %rz, %rank;")
  e(f"mul.lo.u32 %rz, %rz, {NBH * 128};")
  e("add.u32 %rz, %rz, %rt;")
  e("mul.wide.u32 %rq, %rz, 16;")
  e("add.u64 %rq, %gws, %rq;")
  for half in (0, 1):
    tag = f"RS_ADD{half}"
    if half == 0:
      e("@!%pr0 bra RS_ADD1;")
    else:
      lab(tag)
    for jj in range(NBH):
      r(".f32", f"%rw{jj}_0", f"%rw{jj}_1", f"%rw{jj}_2", f"%rw{jj}_3")
      e(f"ld.global.cg.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%rq+{jj * 128 * 16}];")
    for jj in range(NBH):
      j = jj + (0 if half == 0 else NBH)
      for q in range(4):
        e(f"add.f32 %d{4 * j + q}, %d{4 * j + q}, %rw{jj}_{q};")
    if half == 0:
      e("bra.uni RS_DONE;")
  lab("RS_DONE")


COMPILE_LOG = {}


def _helper():  # the PTX-compiler helper: the embedding layer binds its own (_f2_Ptxc) after exec
  raise RuntimeError("no PTX compiler helper bound")


class _Driver:
  def __init__(self):
    lib = ctypes.CDLL("libcuda.so.1")
    vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32

    def fn(name, argtypes):
      f = getattr(lib, name)
      f.restype, f.argtypes = ci, argtypes
      return f
    self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
    self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
    self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
    self.cuFuncGetAttribute = fn("cuFuncGetAttribute", [ctypes.POINTER(ci), ci, vp])
    self.cuLaunchKernel = fn("cuLaunchKernel", [vp, cu, cu, cu, cu, cu, cu, cu, vp, ctypes.POINTER(vp),
                                                ctypes.POINTER(vp)])
    self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64),
                                                                ctypes.POINTER(u64), ctypes.POINTER(u32),
                                                                ctypes.POINTER(u32), ci, ci, ci, ci])
    self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])

  def check(self, r, what):
    if r:
      s = ctypes.c_char_p()
      self.cuGetErrorName(r, ctypes.byref(s))
      raise RuntimeError(f"{what}: CUDA driver error {r} ({(s.value or b'?').decode()})")


_DRV = None


def _drv():
  global _DRV
  if _DRV is None:
    torch.zeros(1, device="cuda")
    _DRV = _Driver()
  return _DRV


class _TensorMap:
  """CUtensorMap for a row-major bf16 [rows, cols] tensor: box [box_rows x 64 cols], 128B swizzle, rows past the"""

  def __init__(self, t, box_rows):
    rows, cols = t.shape
    self._buf = ctypes.create_string_buffer(128 + 64)
    self.addr = (ctypes.addressof(self._buf) + 63) & ~63
    _drv().check(_drv().cuTensorMapEncodeTiled(
        ctypes.c_void_p(self.addr), 9, 2, ctypes.c_void_p(t.data_ptr()), (ctypes.c_uint64 * 2)(cols, rows),
        (ctypes.c_uint64 * 1)(cols * 2), (ctypes.c_uint32 * 2)(64, box_rows), (ctypes.c_uint32 * 2)(1, 1),
        0, 3, 3, 0), "cuTensorMapEncodeTiled")


_FUNCS = {}


def _function(c: Cfg):
  """Compile (once per config and process) and return (CUfunction, registers)."""
  f = _FUNCS.get(c)
  if f is not None:
    return f
  d = _drv()
  if not isinstance(c, CfgT):  # the layer embeds the CfgT (BW) generator only; its _op_gen builds the other shapes
    raise RuntimeError(f"fork N: no generator for {c.name}")
  ptx = gen_t(c)
  try:
    major, minor = torch.cuda.get_device_capability()
    image, info = _helper().ptx_to_cubin(ptx, [f"--gpu-name=sm_{major}{minor}a", "-O3"])
    COMPILE_LOG[c.name] = ("nvPTXCompiler", info)
  except Exception as ex:
    image = ptx.encode() + b"\0"
    COMPILE_LOG[c.name] = ("driver JIT", str(ex)[:300])
  mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
  d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {c.name}")
  d.check(d.cuModuleGetFunction(ctypes.byref(fn), mod, c.name.encode()), f"cuModuleGetFunction {c.name}")
  d.check(d.cuFuncSetAttribute(fn, 8, c.SMEM), "max dynamic smem")
  nr = ctypes.c_int()
  d.cuFuncGetAttribute(ctypes.byref(nr), 4, fn)
  _FUNCS[c] = (fn, mod, nr.value)
  return _FUNCS[c]


class Packed:
  """Prepared weights for one projection: W repacked tile-major (the same BF16 values) plus its TMA map and the"""

  def __init__(self, w, cfg, out_dtypes=("bf16",)):
    self.N, self.K = w.shape
    kind = CfgT if "BW" in cfg else Cfg
    self.cfg = kind(N=self.N, K=self.K, **cfg)
    c = self.cfg
    c.check()
    if getattr(c, "S", 1) > 1:
      nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
      assert nsm >= c.GRID, f"{c.GRID} CTAs need {c.GRID} SMs (one CTA per SM), the device has {nsm}"
    self.w = (w.contiguous().view(self.N // c.BM, c.BM, self.K // 64, 64).permute(0, 2, 1, 3).contiguous()
              .view(-1, 64))
    self.wmap = _TensorMap(self.w, c.BM)
    S = getattr(c, "S", 1)
    self.ws = torch.empty(max(1, (c.NT * 2 * c.NBH * 128 * 4) if S == 2 else 1), dtype=torch.float32,
                          device=w.device)
    self.sync = torch.zeros(2 * max(1, getattr(c, "NT", 1)), dtype=torch.int32, device=w.device)
    self.fn = {}
    for out in out_dtypes:
      cc = kind(**{**c.__dict__, "OUT": out})
      self.fn[out] = (cc,) + _function(cc)


def prepare_weights(w, cfg=None, out_dtypes=("bf16",), m=256):
  """W [N, K] bf16 -> Packed. cfg: dict of Cfg / CfgT fields (default: config_for(N, K, m), i.e. CONFIGS for"""
  assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_cuda
  if cfg is None:
    cfg = config_for(*w.shape, m)
    assert cfg is not None, f"no tuned config for {tuple(w.shape)} at m = {m}"
  return Packed(w, cfg, out_dtypes)


def gemm(x, p: Packed, out=None, out_dtype=torch.bfloat16):
  """y = x @ W^T for x [M, K] bf16 (M <= MT * BN), FP32 accumulate; one kernel launch on the current stream."""
  m, k = x.shape
  c = p.cfg
  assert k == p.K and x.dtype == torch.bfloat16 and m <= c.MT * c.BN and x.is_contiguous()
  key = "bf16" if out_dtype == torch.bfloat16 else "f32"
  cc, fn, _, _ = p.fn[key]
  y = out if out is not None else torch.empty((m, p.N), dtype=out_dtype, device=x.device)
  if m == 0:
    return y
  xmap = _TensorMap(x, c.BN)
  if isinstance(cc, CfgT):
    args = [ctypes.c_uint64(y.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint64(p.ws.data_ptr()),
            ctypes.c_uint64(p.sync.data_ptr())]
  else:
    args = [ctypes.c_uint64(y.data_ptr()), ctypes.c_uint32(m)]
  ptrs = (ctypes.c_void_p * (len(args) + 2))(*[ctypes.addressof(a) for a in args], p.wmap.addr, xmap.addr)
  _drv().check(_drv().cuLaunchKernel(fn, cc.GRID, 1, 1, cc.THREADS, 1, 1, cc.SMEM,
                                     ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None),
               "cuLaunchKernel")
  return y
'''
_F2_FN = None
_F2_STATS = {}


class _f2_Ptxc:
	"""Fork N's PTX -> cubin through this file's toolkit nvPTXCompiler helper (no second helper build)."""

	def ptx_to_cubin(self, ptx, options):
		h = _px_helper()
		if not h:
			raise RuntimeError("no toolkit nvPTXCompiler helper")
		return h[0].ptx_to_cubin(ptx, list(options)), f"okc_decode_ptxc_v1 {h[2]}"


def _f2_fn():
	"""The embedded fork N source, executed once in a private namespace dict (no module object, nothing registered"""
	global _F2_FN
	if _F2_FN is None:
		if _f2_hashlib.sha256(_F2_FN_SRC.encode()).hexdigest() != _F2_FN_SHA:
			raise RuntimeError("fork N source does not match its recorded sha256")
		ns = {"__name__": "okc_decode_f2_forkn_ptx_proj_m256_v2"}
		exec(compile(_F2_FN_SRC, "<fork N ptx_proj_m256_v2.py, sha256 943fbced>", "exec"), ns)
		ns["_helper"] = lambda: _f2_Ptxc()
		_F2_FN = types.SimpleNamespace(prepare_weights=ns["prepare_weights"], gemm=ns["gemm"])
	return _F2_FN


def _f2_gqx(x, W):
	out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
	_px_pub().gqx(W, x, out, x.shape[0], 2304, 8192, 128, 1, 3, 8)
	return out


def _f2_build(st):
	st["f2"] = {}
	for (T, name), kind in sorted(_F2_ROUTES.items()):
		try:
			W = st["qkv"] if name == "qkv" else st["pr"]
			if kind == "gqx" and name == "qkv" and 32 < T <= 128:
				fn = (lambda W: lambda x: _f2_gqx(x, W))(W)
				tol = 5e-3
			elif kind == "fn" and name in ("qkv", "pr") and 32 < T <= 256:
				fk = _f2_fn()
				odt = torch.float32 if name == "pr" else torch.bfloat16
				packed = fk.prepare_weights(W, m=T, out_dtypes=("f32" if name == "pr" else "bf16",))
				fn = (lambda fk, p, odt: lambda x: fk.gemm(x, p, out_dtype=odt))(fk, packed, odt)
				tol = 1e-5 if name == "pr" else 5e-3
			else:
				raise ValueError(f"no route {kind!r} for {name} at T = {T}")
			g = torch.Generator(device=W.device)
			g.manual_seed(20261029 + T)
			x = torch.randn(T, W.shape[1], generator=g, device=W.device).to(torch.bfloat16)
			ref = x.double() @ W.double().t()
			out = fn(x).double()
			torch.cuda.synchronize()
			err = float((out - ref).norm() / ref.norm())
			if not err < tol:
				raise RuntimeError(f"selftest relative L2 {err:.2e} >= {tol:g}")
			st["f2"][(T, name)] = fn
			_F2_STATS[(T, name)] = dict(kind=kind, selftest_rel_l2=err)
		except Exception as ex:
			_F2_STATS[(T, name)] = dict(kind=kind, error=repr(ex)[:300])
	print("f2 routes:", " ".join(f"{t}:{n}:{v['kind']}:" + (f"{v['selftest_rel_l2']:.1e}" if "error" not in v
		else "OFF " + v["error"][:120])
		for (t, n), v in sorted(_F2_STATS.items())), flush=True)


_f2_previous_kernel_fn = kernel_fn


def kernel_fn(data, state):
	cfg = data["config"]
	T = cfg["tokens"]
	fn = state.get("f2", {}).get((T, "qkv"))
	x = data["attn_input"]
	if fn is None or not x.is_contiguous() or not (state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)):
		return _f2_previous_kernel_fn(data, state)
	qkv = fn(x)
	try:
		o_in = _decode_attention7(data, state, qkv)
	except RuntimeError:
		return _kernel_fn_fa3(data, state)
	return _after_attention(data, state, o_in, None, T)


_f2_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	fn = state.get("f2", {}).get((T, name)) if (state is not None and name == "pr") else None
	if fn is not None and x.is_contiguous():
		return fn(x).view(1, T, w.shape[0]), 1
	return _f2_previous_dense(x, w, T, state, name)


_f2_previous_prepare = prepare


def prepare(weights):
	st = _f2_previous_prepare(weights)
	_f2_build(st)
	torch.cuda.synchronize()
	return st


_G3_OPTS = ('b2t', 'pdlm', 'r2')

if "pdl" in _G3_OPTS or "pdlm" in _G3_OPTS:
	PDL_MAX_T = 256
_G3_ATT_PDL_MAX_T = 256 if "pdl" in _G3_OPTS else 32
_QT_ATT_PDL_T = (128, 256)
_QT_ATT_PDL_TS = (128, 256)
_ATT_PAD_MAP = {32: 78848, 128: 118784, 256: 118784}


def _decode_attention7(data, state, qkv):
	"""The base's _decode_attention7 with its PDL rule read from _G3_ATT_PDL_MAX_T (same launcher, same arguments)."""
	cfg = data["config"]
	T = cfg["batch"] * cfg["q_len"]
	pdl = {"pdl": PDL and (T <= _G3_ATT_PDL_MAX_T or (T in _QT_ATT_PDL_T and not cfg["window"])
		or (T in _QT_ATT_PDL_TS and bool(cfg["window"])))} if ATT_HAS_PDL else {}
	out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
		"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
		"k_scale": data["k_scale"], "v_scale": data["v_scale"]}, **pdl)
	return out.view(T, Q_DIM)

_G3_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define G3_DI __device__ __forceinline__
typedef __nv_bfloat16 g3_bf16;
G3_DI float g3_mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
G3_DI float g3_add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
G3_DI float g3_fma(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
G3_DI float g3_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
G3_DI float g3_rsqrt(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
#define G3_C(x) __uint_as_float(x##u)
#define G3_ONE G3_C(0x3F800000)
G3_DI void g3_pdl_entry() {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
G3_DI float g3_bf2f(uint32_t h) { return __uint_as_float(h << 16); }
G3_DI void g3_unpack8(uint4 v, float (&o)[8]) {
	o[0] = g3_bf2f(v.x & 0xFFFFu); o[1] = g3_bf2f(v.x >> 16); o[2] = g3_bf2f(v.y & 0xFFFFu); o[3] = g3_bf2f(v.y >> 16);
	o[4] = g3_bf2f(v.z & 0xFFFFu); o[5] = g3_bf2f(v.z >> 16); o[6] = g3_bf2f(v.w & 0xFFFFu); o[7] = g3_bf2f(v.w >> 16);
}
G3_DI void g3_ld8(const g3_bf16* p, float (&o)[8]) { g3_unpack8(*reinterpret_cast<const uint4*>(p), o); }
G3_DI void g3_ld8(const float* p, float (&o)[8]) {
	const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
G3_DI void g3_ldw8f(const float* p, float* o) {
	const float4 a = __ldg(reinterpret_cast<const float4*>(p)), b = __ldg(reinterpret_cast<const float4*>(p) + 1);
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
G3_DI uint32_t g3_pk(float lo, float hi) {
	__nv_bfloat162 v = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&v); }
G3_DI void g3_st8(g3_bf16* p, const float* v) {
	*reinterpret_cast<uint4*>(p) = make_uint4(g3_pk(v[0], v[1]), g3_pk(v[2], v[3]), g3_pk(v[4], v[5]), g3_pk(v[6], v[7]));
}
G3_DI float g3_sq16(const float (&x)[16]) {
	float p[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) p[k] = g3_fma(x[2 * k], x[2 * k], g3_mul(x[2 * k + 1], x[2 * k + 1]));
	return g3_add(g3_add(g3_add(p[0], p[1]), g3_add(p[2], p[3])), g3_add(g3_add(p[4], p[5]), g3_add(p[6], p[7])));
}
G3_DI float g3_warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = g3_add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
G3_DI float g3_cross16(const float* red, int lane) {
	float u = red[lane & 15];
#pragma unroll
	for (int o = 8; o > 0; o >>= 1) u = g3_add(u, __shfl_xor_sync(0xFFFFFFFFu, u, o));
	return u;
}
G3_DI void g3_cp16(void* smem, const void* gmem) {
	const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem) : "memory");
}
G3_DI void g3_cp_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
template <bool B2>
G3_DI void g3_tail(float (&x)[16], const float (&st)[16], const float (&al)[16], const float (&be)[16],
									 const uint4 (&gwp)[2], const uint4 (&gpp)[2], float (*red)[16], float (*stg)[256], int t, int tid,
									 int lane, int warp, float* sout, g3_bf16* hout) {
	if (B2) {
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float q[8];
			g3_unpack8(gpp[r], q);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = g3_mul(g3_add(q[j], G3_ONE), x[r * 8 + j]);
		}
	}
	float v = g3_warp_sum(g3_sq16(x));
	if (lane == 0) red[0][warp] = v;
	__syncthreads();
	const float r1 = g3_rsqrt(g3_add(g3_div(g3_cross16(red[0], lane), G3_C(0x46000000)), G3_C(0x322BCC77)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
#pragma unroll
		for (int j = 0; j < 8; ++j)
			x[r * 8 + j] = g3_fma(al[r * 8 + j], st[r * 8 + j], g3_mul(be[r * 8 + j], g3_mul(x[r * 8 + j], r1)));
		float* row = sout + (size_t)t * 8192 + r * 4096;
		float* w = stg[warp];
		reinterpret_cast<float4*>(w + lane * 8)[0] = make_float4(x[r * 8], x[r * 8 + 1], x[r * 8 + 2], x[r * 8 + 3]);
		reinterpret_cast<float4*>(w + lane * 8)[1] = make_float4(x[r * 8 + 4], x[r * 8 + 5], x[r * 8 + 6], x[r * 8 + 7]);
		__syncwarp();
		const float4 a = reinterpret_cast<const float4*>(w)[lane], b = reinterpret_cast<const float4*>(w)[32 + lane];
		__syncwarp();
		reinterpret_cast<float4*>(row + warp * 256)[lane] = a;
		reinterpret_cast<float4*>(row + warp * 256)[32 + lane] = b;
	}
	v = g3_warp_sum(g3_sq16(x));
	if (lane == 0) red[1][warp] = v;
	__syncthreads();
	const float r2 = g3_rsqrt(g3_add(g3_div(g3_cross16(red[1], lane), G3_C(0x46000000)), G3_C(0x3727C5AC)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		float g[8];
		g3_unpack8(gwp[r], g);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[r * 8 + j] = g3_mul(g3_mul(x[r * 8 + j], r2), g3_add(g[j], G3_ONE));
		g3_st8(hout + (size_t)t * 8192 + r * 4096 + tid * 8, x + r * 8);
	}
}
template <typename PT, bool B2>
__global__ void __launch_bounds__(512, 1) g3_boundary2t_k(const PT* P, int T, int NU, const float* sin,
		const float* __restrict__ ab, const g3_bf16* __restrict__ gpost, const g3_bf16* __restrict__ gain, float* sout,
		g3_bf16* hout) {
	extern __shared__ __align__(16) unsigned char g3_dyn[];
	__shared__ float red[2][16];
	__shared__ __align__(16) float stg[16][256];
	float* s_st = reinterpret_cast<float*>(g3_dyn);
	PT* s_p = reinterpret_cast<PT*>(g3_dyn + 8192 * sizeof(float));
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int t0 = 2 * blockIdx.x, t1 = t0 + 1;
	const bool two = t1 < T;
	float al[16], be[16], st[16];
	uint4 gwp[2], gpp[2];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const int e0 = r * 4096 + tid * 8;
		gwp[r] = __ldg(reinterpret_cast<const uint4*>(gain + e0));
		if (B2) gpp[r] = __ldg(reinterpret_cast<const uint4*>(gpost + e0));
		g3_ld8(sin + (size_t)t0 * 8192 + e0, *reinterpret_cast<float(*)[8]>(st + r * 8));
		g3_ldw8f(ab + e0, al + r * 8);
		g3_ldw8f(ab + 8192 + e0, be + r * 8);
		if (two) {
			g3_cp16(s_st + e0, sin + (size_t)t1 * 8192 + e0);
			g3_cp16(s_st + e0 + 4, sin + (size_t)t1 * 8192 + e0 + 4);
		}
	}
	g3_pdl_entry();
	const int ld = B2 ? NU : 8192;
	float x[16];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const int e0 = r * 4096 + tid * 8;
		float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		if (!B2 || e0 < NU) g3_ld8(P + (size_t)t0 * ld + e0, p);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[r * 8 + j] = g3_add(0.0f, p[j]);
		if (two && (!B2 || e0 < NU)) {
#pragma unroll
			for (int c = 0; c < (int)(8 * sizeof(PT)) / 16; ++c)
				g3_cp16(reinterpret_cast<unsigned char*>(s_p + e0) + 16 * c,
								reinterpret_cast<const unsigned char*>(P + (size_t)t1 * ld + e0) + 16 * c);
		}
	}
	g3_tail<B2>(x, st, al, be, gwp, gpp, red, stg, t0, tid, lane, warp, sout, hout);
	if (!two) return;
	g3_cp_wait_all();
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const int e0 = r * 4096 + tid * 8;
		g3_ld8(s_st + e0, *reinterpret_cast<float(*)[8]>(st + r * 8));
		float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		if (!B2 || e0 < NU) g3_ld8(s_p + e0, p);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[r * 8 + j] = g3_add(0.0f, p[j]);
	}
	g3_tail<B2>(x, st, al, be, gwp, gpp, red, stg, t1, tid, lane, warp, sout, hout);
}
template <typename PT, bool B2>
static void g3_go(const PT* p, int T, int NU, const float* si, const float* ab, const g3_bf16* gp, const g3_bf16* gn,
									float* so, g3_bf16* ho, bool pdl) {
	const int smem = 8192 * (int)(sizeof(float) + sizeof(PT));
	static bool attr = false;
	if (!attr) {
		C10_CUDA_CHECK(cudaFuncSetAttribute(g3_boundary2t_k<PT, B2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
		attr = true;
	}
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3((T + 1) / 2);
	cfg.blockDim = dim3(512);
	cfg.dynamicSmemBytes = smem;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
	at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
	cfg.attrs = at;
	cfg.numAttrs = 1;
	C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, g3_boundary2t_k<PT, B2>, p, T, NU, si, ab, gp, gn, so, ho));
}
#define G3_CHK(c) TORCH_CHECK(c, #c)
#define G3_BF(x) reinterpret_cast<const g3_bf16*>((x).data_ptr())
void g3_boundary2t(torch::Tensor P, int64_t T, int64_t NU, torch::Tensor sin, torch::Tensor ab, torch::Tensor gpost,
									 torch::Tensor gain, torch::Tensor sout, torch::Tensor hout, int64_t b2, int64_t pdl) {
	G3_CHK(P.is_cuda() && P.is_contiguous() && sin.is_contiguous() && sout.is_contiguous() && hout.is_contiguous());
	G3_CHK(T >= 2 && NU % 8 == 0 && NU >= 8 && NU <= 8192 && (b2 || NU == 8192));
	G3_CHK(P.numel() >= T * NU && sin.numel() >= T * 8192 && sout.numel() >= T * 8192 && hout.numel() >= T * 8192);
	G3_CHK(sin.scalar_type() == at::kFloat && sout.scalar_type() == at::kFloat && hout.scalar_type() == at::kBFloat16);
	G3_CHK(gain.scalar_type() == at::kBFloat16 && gpost.scalar_type() == at::kBFloat16);
	G3_CHK(ab.scalar_type() == at::kFloat && ab.is_contiguous() && ab.numel() == 2 * 8192);
	G3_CHK(gain.is_contiguous() && gpost.is_contiguous());
	const bool bf = P.scalar_type() == at::kBFloat16;
	G3_CHK(bf || P.scalar_type() == at::kFloat);
	const float* si = sin.data_ptr<float>();
	float* so = sout.data_ptr<float>();
	g3_bf16* ho = reinterpret_cast<g3_bf16*>(hout.data_ptr());
	if (bf) {
		if (b2) g3_go<g3_bf16, true>(G3_BF(P), T, NU, si, ab.data_ptr<float>(), G3_BF(gpost), G3_BF(gain), so, ho, pdl);
		else g3_go<g3_bf16, false>(G3_BF(P), T, NU, si, ab.data_ptr<float>(), G3_BF(gpost), G3_BF(gain), so, ho, pdl);
	} else {
		if (b2) g3_go<float, true>(P.data_ptr<float>(), T, NU, si, ab.data_ptr<float>(), G3_BF(gpost), G3_BF(gain), so, ho, pdl);
		else g3_go<float, false>(P.data_ptr<float>(), T, NU, si, ab.data_ptr<float>(), G3_BF(gpost), G3_BF(gain), so, ho, pdl);
	}
}
"""
_G3_RT_A = _NT_CUDA_SRC.index("#define NT_DI __device__ __forceinline__")
_G3_RT_B = _NT_CUDA_SRC.index("// rmsnorm per 64-wide head of x")
_G3_RT_SEG = _NT_CUDA_SRC[_G3_RT_A:_G3_RT_B]
assert _G3_RT_SEG.count("__global__ void __launch_bounds__(288, 1) nt_route_k(") == 1
_G3_RT_SEG = _G3_RT_SEG.replace("__global__ void __launch_bounds__(288, 1) nt_route_k(",
	"__global__ void __launch_bounds__(288, 2) g3_route2_k(", 1)
_G3_CUDA_SRC += "\n// ---- nt_route_k's source from _NT_CUDA_SRC, launch bounds (288, 2) ----\n" + _G3_RT_SEG + r"""
void g3_route2(torch::Tensor P, int64_t S, int64_t T, torch::Tensor bias, torch::Tensor gpre, torch::Tensor ids,
               torch::Tensor wts, torch::Tensor xout, torch::Tensor ls, torch::Tensor lids, int64_t pdl) {
  G3_CHK(P.is_contiguous() && ids.is_contiguous() && wts.is_contiguous() && xout.is_contiguous() && lids.is_contiguous());
  G3_CHK(bias.numel() == 256 && gpre.numel() == 4096 && T >= 1 && S >= 1);
  G3_CHK(ids.scalar_type() == at::kInt && lids.scalar_type() == at::kInt && ls.scalar_type() == at::kInt);
  G3_CHK(wts.scalar_type() == at::kFloat && xout.scalar_type() == at::kBFloat16 && bias.scalar_type() == at::kFloat);
  G3_CHK(gpre.scalar_type() == at::kBFloat16 && ids.numel() >= T * 8 && xout.numel() >= T * 4096);
  G3_CHK(P.scalar_type() == at::kFloat && P.numel() >= S * T * 4608);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)T);
  cfg.blockDim = dim3(288);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, g3_route2_k<false>, (const void*)P.data_ptr(), (const float*)P.data_ptr<float>(),
                                    (int)S, (int)T, (const float*)bias.data_ptr<float>(),
                                    reinterpret_cast<const nt_bf16*>(gpre.data_ptr()), ids.data_ptr<int>(),
                                    wts.data_ptr<float>(), reinterpret_cast<nt_bf16*>(xout.data_ptr()),
                                    (const int*)ls.data_ptr<int>(), lids.data_ptr<int>()));
}
"""
_G3_CPP_SRC = """
void g3_boundary2t(torch::Tensor P, int64_t T, int64_t NU, torch::Tensor sin, torch::Tensor ab, torch::Tensor gpost,
                   torch::Tensor gain, torch::Tensor sout, torch::Tensor hout, int64_t b2, int64_t pdl);
void g3_route2(torch::Tensor P, int64_t S, int64_t T, torch::Tensor bias, torch::Tensor gpre, torch::Tensor ids,
               torch::Tensor wts, torch::Tensor xout, torch::Tensor ls, torch::Tensor lids, int64_t pdl);
"""
_G3_EXT = None
_G3_ERR = None
_G3_LOCK = threading.Lock()


def _g3_ext():
	"""The F3 glue extension, built once (prepare() starts the build next to the base's builds)."""
	global _G3_EXT, _G3_ERR
	if _G3_EXT is None:
		with _G3_LOCK:
			if _G3_ERR is not None:
				raise _G3_ERR
			if _G3_EXT is None:
				import hashlib as _g3_hashlib
				tag = _g3_hashlib.sha256((_G3_CPP_SRC + _G3_CUDA_SRC).encode()).hexdigest()[:12]
				try:
					_G3_EXT = load_inline(name=f"g3_glue_{tag}_90a",
						cpp_sources="#include <torch/extension.h>\n" + _G3_CPP_SRC,
						cuda_sources=_G3_CUDA_SRC, functions=["g3_boundary2t", "g3_route2"],
						extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
						verbose=False)
				except Exception as ex:
					_G3_ERR = ex
					raise
	return _G3_EXT


def _g3_two(P, S, T, ab):
	"""The two-tokens-per-CTA boundary applies: more tokens than SMs, one partial, precomputed alpha / beta."""
	return ("b2t" in _G3_OPTS and ab is not None and S == 1 and T > _num_sms7(P.device) and T <= 2 * _num_sms7(P.device)
		and _G3_EXT is not None)


def _g3_boundary1(P, S, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL=False, launch_pdl=False, **_):
	ab = _nt_ab(A1)
	if _g3_two(P, S, T, ab):
		_g3_ext().g3_boundary2t(P, T, HIDDEN, STREAM, ab, A1, G, S1OUT, HOUT, 0, int(_nt_pdl(T, launch_pdl)))
		return
	_nt_boundary1(P, S, T, STREAM, A1, B1, G, S1OUT, HOUT, USE_PDL=USE_PDL, launch_pdl=launch_pdl)


def _g3_boundary2(P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=False, launch_pdl=False, **_):
	ab = _nt_ab(A2)
	if _g3_two(P, S, T, ab):
		_g3_ext().g3_boundary2t(P, T, NU, S1, ab, GPOST, GNEXT, SOUT, HOUT, 1, int(_nt_pdl(T, launch_pdl)))
		return
	_nt_boundary2(P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=USE_PDL, launch_pdl=launch_pdl)


if "b2t" in _G3_OPTS:
	_boundary1 = _NtKernel("_boundary1", _g3_boundary1)
	_boundary2 = _NtKernel("_boundary2", _g3_boundary2)


def _g3_route(P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=False, USE_PDL=False, launch_pdl=False, **_):
	if ("r2" in _G3_OPTS and not PERMUTED and _G3_EXT is not None and _num_sms7(P.device) < T
		and P.dtype == torch.float32 and P.is_contiguous()):
		_g3_ext().g3_route2(P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, int(_nt_pdl(T, launch_pdl)))
		return
	_nt_route(P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=PERMUTED, USE_PDL=USE_PDL, launch_pdl=launch_pdl)


if "r2" in _G3_OPTS:
	_route = _NtKernel("_route", _g3_route)
_G3_BUILD = "b2t" in _G3_OPTS or "r2" in _G3_OPTS

_g3_previous_prepare = prepare


def prepare(weights):
	th = None
	if _G3_BUILD:
		th = threading.Thread(target=lambda: _g3_ext() if _G3_ERR is None else None)
		th.start()
	try:
		state = _g3_previous_prepare(weights)
	finally:
		if th is not None:
			th.join()
	if _G3_BUILD:
		try:
			_g3_ext()
		except Exception as ex:
			print("g3: extension unavailable:", repr(ex)[:200], flush=True)
	return state


# Batch-1 q_len 8 sliding attention: fork N's n_slw8_v1 (our own CUDA, _B1N_CU, built by _cu_add); its host module okc_b1_sliding_attn.py is embedded verbatim below as _B1_SRC (sha256 in _B1_SHA)
import hashlib as _b1_hashlib

_B1_KINDS = ('t8',)
_B1_SHA = "62fd7df5b6042f8ad9ab26cf05fa5b887714c7fbf8d1911a84fc5ac5e80bf0b9"
_B1_SRC = r'''"""Batch-1 sliding-window attention for the Muse Spark decode layer at q_len 8, booth-algo.

Our own kernel, not derived from the public code: fork N's n_slw8_v1 (CUDA C++, evidence/attention-rank20-20261029:
build/n_kernels_v28hlt.cu from proto/slw8_cuda_v28hlt.py), shipped as readable source in the layer file (_B1N_CU) and
compiled during the run by nvcc through the layer's module loader (_cu_add); this module gets its kernel handle
(_cu_handles). (Fork J's q_len 1 kernel j_slw_d1, which stack7 carried as PTX, is not shipped: the layer routes only
q_len 8 here, _B1_KINDS = ('t8',).)

Each call is one fused launch: QK-norm (RMS), RoPE, FP8 E4M3 quantize and cache write of the step's new key / value,
attention over the 2,048-key window, and the output RMS norm x sigmoid(gate), as the attention problem's
`muse_attention_decode` defines it. Grid: 4 clusters of 16 CTAs (KV head x query-row group); the partials are merged
through distributed shared memory into owner CTAs (st.async + mbarrier). No workspace. Q is an e4m3 hi + lo / 16 pair
carried in the wgmma M padding rows, QK^T by wgmma m64nNk32 e4m3, causal masks inside the 8-token block, PV by wgmma
m64n64k16 f16. No griddepcontrol.wait (qkv is read at entry; always launched without the PDL attribute);
griddepcontrol.launch_dependents at kernel entry (booth-algo dense, 2026-11-03; it was after the attention), so the
PDL-launched o projection lands and preloads its weights while the attention runs.

API (all on the current CUDA device and stream):
  prepare()                    take the kernel's handle and set its launch attributes (from the layer's prepare())
  supports(data) -> str|None   "t8" when the kernel takes this call, else None (use the existing path)
  attention(data, pdl=False)   (q_len, 1024) bf16; also writes the new K / V into k_cache / v_cache; the kernel has
                               no griddepcontrol.wait, so it launches without PDL whatever pdl says
`data` is the attention problem's input dict: config (batch, q_len, window, page_size, num_q_heads, num_kv_heads,
head_dim, rope_theta, sm_scale, qk_scale_factor), qkv (T, >= 2304) bf16 rows [q 1024 | k 128 | v 128 | gate 1024],
seq_lens int32 [B], cache_loc int64 [T], k_cache / v_cache float8_e4m3fn [pages, 1, 2, 64], page_table int32 [B, P],
k_scale / v_scale float32 scalars. CUDA-graph safe after prepare(): no host syncs, no branching on tensor values.
"""
import ctypes

import torch

N_SMEM, N_THREADS = 70656, 256      # n_slw8_v1: sizeof(nslw8::Smem)
N_GRID = 64                         # CTAs (clusters of 16)
LOG2E = 1.4426950408889634

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14
_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4


class _Params(ctypes.Structure):   # nslw8::Params (96 bytes)
  _fields_ = [("qkv", ctypes.c_void_p), ("seq_lens", ctypes.c_void_p), ("cache_loc", ctypes.c_void_p),
              ("kc", ctypes.c_void_p), ("vc", ctypes.c_void_p), ("page_table", ctypes.c_void_p),
              ("k_scale", ctypes.c_void_p), ("v_scale", ctypes.c_void_p), ("inv_freq", ctypes.c_void_p),
              ("out", ctypes.c_void_p), ("scale_log2", ctypes.c_float), ("ld", ctypes.c_int), ("dbg", ctypes.c_void_p)]


assert ctypes.sizeof(_Params) == 96


class _LaunchAttrValue(ctypes.Union):
  _fields_ = [("pad", ctypes.c_char * 64), ("align", ctypes.c_void_p), ("cluster", ctypes.c_uint * 3),
              ("flag", ctypes.c_int)]


class _LaunchAttr(ctypes.Structure):   # CUlaunchAttribute
  _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", _LaunchAttrValue)]


class _LaunchConfig(ctypes.Structure):   # CUlaunchConfig
  _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
              ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
              ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
              ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]


COMPILER = "nvcc 13.0 through the layer's module loader (cpp_extension.load)"
_CU = None
_FUNCS = {}          # CUcontext -> n_slw8_v1
_INV_FREQ = {}       # (device, theta) -> RoPE inverse frequencies


def _cu():
  global _CU
  if _CU is None:
    lib = ctypes.CDLL("libcuda.so.1")
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    sigs = {
        "cuGetErrorString": [i32, ctypes.POINTER(ctypes.c_char_p)],
        "cuCtxGetCurrent": [ctypes.POINTER(vp)],
        "cuFuncSetAttribute": [vp, i32, i32],
        "cuLaunchKernelEx": [ctypes.POINTER(_LaunchConfig), vp, ctypes.POINTER(vp), ctypes.POINTER(vp)],
    }
    for name, argtypes in sigs.items():
      fn = getattr(lib, name)
      fn.restype, fn.argtypes = i32, argtypes
    _CU = lib
  return _CU


def _check(res, what):
  if res:
    msg = ctypes.c_char_p()
    _cu().cuGetErrorString(res, ctypes.byref(msg))
    raise RuntimeError(f"b1attn: {what} failed: CUDA driver error {res} ({(msg.value or b'').decode()})")


def _context():
  ctx = ctypes.c_void_p()
  _check(_cu().cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
  if not ctx.value:
    raise RuntimeError("b1attn: no current CUDA context")
  return ctx.value


def prepare():
  """The kernel's handle in the current context (once), with its launch attributes; outside CUDA graph capture."""
  ctx = _context()
  if ctx not in _FUNCS:
    fn = int(_cu_handles("b1n")[0])
    _check(_cu().cuFuncSetAttribute(fn, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, N_SMEM), "smem")
    _check(_cu().cuFuncSetAttribute(fn, _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1), "cluster")
    _FUNCS[ctx] = fn
  return _FUNCS[ctx]


def _inv_freq(theta, device):
  key = (str(device), float(theta))
  t = _INV_FREQ.get(key)
  if t is None:
    t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
    t = _INV_FREQ[key] = t.float().contiguous()
  return t


def supports(data):
  """'t8' (batch 1, q_len 8) for the shapes this kernel takes, else None."""
  cfg = data["config"]
  qkv = data["qkv"]
  if not (cfg["batch"] == 1 and cfg["q_len"] == 8 and cfg["window"] == 2048 and cfg["page_size"] == 1
          and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
          and cfg["rope_theta"] and qkv.dtype == torch.bfloat16 and qkv.stride(-1) == 1
          and qkv.shape[-1] >= 2304 and data["k_cache"].dtype == torch.float8_e4m3fn
          and data["v_cache"].dtype == torch.float8_e4m3fn and data["page_table"].dtype == torch.int32
          and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
          and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
          and data["page_table"].stride(-1) == 1):
    return None
  return "t8"


def attention(data, pdl=False):
  """One fused launch: (q_len, 1024) bf16 output (rms(attention) * sigmoid(gate)) and the new K / V in the cache.
    The kernel reads qkv at entry (no griddepcontrol.wait), so it always launches without PDL."""
  if supports(data) is None:
    raise ValueError("b1attn: unsupported shape (check supports() first)")
  cfg, qkv = data["config"], data["qkv"]
  fn = prepare()
  L = cfg["q_len"]
  out = torch.empty((L, 1024), dtype=torch.bfloat16, device=qkv.device)
  p = _Params()
  p.qkv, p.seq_lens, p.cache_loc = qkv.data_ptr(), data["seq_lens"].data_ptr(), data["cache_loc"].data_ptr()
  p.kc, p.vc, p.page_table = data["k_cache"].data_ptr(), data["v_cache"].data_ptr(), data["page_table"].data_ptr()
  p.k_scale, p.v_scale = data["k_scale"].data_ptr(), data["v_scale"].data_ptr()
  p.inv_freq = _inv_freq(cfg["rope_theta"], qkv.device).data_ptr()
  p.out = out.data_ptr()
  p.scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
  p.ld = qkv.stride(-2) if qkv.dim() >= 2 else qkv.shape[-1]
  p.dbg = 0
  lc = _LaunchConfig()
  lc.gridDimX, lc.gridDimY, lc.gridDimZ = N_GRID, 1, 1
  lc.blockDimX, lc.blockDimY, lc.blockDimZ = N_THREADS, 1, 1
  lc.sharedMemBytes = N_SMEM
  lc.hStream = torch.cuda.current_stream().cuda_stream
  attrs = (_LaunchAttr * 1)()
  attrs[0].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
  attrs[0].value.cluster[0], attrs[0].value.cluster[1], attrs[0].value.cluster[2] = 16, 1, 1
  lc.attrs = ctypes.cast(attrs, ctypes.POINTER(_LaunchAttr))
  lc.numAttrs = 1
  args = (ctypes.c_void_p * 1)(ctypes.addressof(p))
  _check(_cu().cuLaunchKernelEx(ctypes.byref(lc), fn, args, None), "cuLaunchKernelEx")
  return out
'''
_B1 = None
_B1_ON = set()
_B1_STATS = {}
_B1_TOL = {"t1": 2e-2, "t8": 2.5e-1}


def _b1_mod():
	"""The embedded module, executed once in a private namespace dict that holds the layer's _cu_handles."""
	global _B1
	if _B1 is None:
		if _b1_hashlib.sha256(_B1_SRC.encode()).hexdigest() != _B1_SHA:
			raise RuntimeError("b1 attention source does not match its recorded sha256")
		ns = {"__name__": "okc_decode_b1_sliding_attn", "_cu_handles": _cu_handles}
		exec(compile(_B1_SRC, "<okc_b1_sliding_attn.py, sha256 62fd7df5>", "exec"), ns)
		_B1 = types.SimpleNamespace(prepare=ns["prepare"], supports=ns["supports"], attention=ns["attention"],
			inv_freq=ns["_inv_freq"], compiler=lambda: ns["COMPILER"],
			has_pdl="pdl" in ns["attention"].__code__.co_varnames)
	return _B1


def _b1_args(data, qkv):
	return {"config": data["config"], "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
		"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
		"k_scale": data["k_scale"], "v_scale": data["v_scale"]}


_b1_previous_decode_attention7 = _decode_attention7


def _decode_attention7(data, state, qkv):
	cfg = data["config"]
	if _B1_ON and cfg["batch"] == 1 and cfg["q_len"] in (1, 8):
		d = _b1_args(data, qkv)
		if _B1.supports(d) in _B1_ON:
			if _B1.has_pdl:
				return _B1.attention(d, pdl=bool(PDL and cfg["q_len"] <= _G3_ATT_PDL_MAX_T))
			return _B1.attention(d)
	return _b1_previous_decode_attention7(data, state, qkv)


def _kvw_ptrs(data, cfg, T):
	"""booth-algo dense (2026-11-03): the inputs the batch-1 q_len 8 sliding attention (fork N's n_slw8_v1, route"""
	if not (T == 8 and "t8" in _B1_ON and cfg["batch"] == 1 and cfg["q_len"] == 8 and cfg["window"] == 2048
		and cfg["page_size"] == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
		and cfg["head_dim"] == 64 and cfg["rope_theta"] and data["k_cache"].dtype == torch.float8_e4m3fn
		and data["v_cache"].dtype == torch.float8_e4m3fn and data["page_table"].dtype == torch.int32
		and data["seq_lens"].dtype == torch.int32 and data["cache_loc"].dtype == torch.int64
		and data["k_cache"].is_contiguous() and data["v_cache"].is_contiguous()
		and data["page_table"].stride(-1) == 1):
		return None
	return (data["seq_lens"].data_ptr(), data["page_table"].data_ptr(), data["k_cache"].data_ptr(),
		data["v_cache"].data_ptr(), _B1.inv_freq(cfg["rope_theta"], data["k_cache"].device).data_ptr(),
		data["k_scale"].data_ptr(), data["v_scale"].data_ptr(), data["cache_loc"].data_ptr())


def _b1_build():
	_B1_ON.clear()
	dev = torch.device("cuda")
	for kind in _B1_KINDS:
		try:
			m = _b1_mod()
			L = 1 if kind == "t1" else 8
			ctx, nq = 3000, QKV_ROWS
			cfg = dict(batch=1, q_len=L, tokens=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS,
				head_dim=HEAD_DIM, page_size=1, window=2048, rope_theta=ROPE_THETA,
				qk_scale_factor=5.4730064863875, sm_scale=0.125, kv_scale=1.0)
			m.inv_freq(ROPE_THETA, dev)
			g = torch.Generator(device=dev).manual_seed(20261029 + L)
			seq = torch.full((1,), ctx, dtype=torch.int32, device=dev)
			pt = torch.randperm(ctx + L, generator=g, device=dev).to(torch.int32).view(1, -1)
			pos = seq.long() + torch.arange(L, device=dev)
			loc = pt[0].long()[pos]
			kc = (torch.randn((ctx + L, 1, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
			vc = (torch.randn((ctx + L, 1, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
			qkv = torch.randn(L, nq, generator=g, device=dev).to(torch.bfloat16)
			one = torch.ones((), dtype=torch.float32, device=dev)
			m.prepare()
			outs, caches = [], []
			for use in (True, False):
				k2, v2 = kc.clone(), vc.clone()
				d = {"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": k2, "v_cache": v2,
					"page_table": pt, "k_scale": one, "v_scale": one}
				if use:
					if m.supports(_b1_args(d, qkv)) != kind:
						raise RuntimeError(f"supports() does not take the {kind} self-test shape")
					outs.append(m.attention(_b1_args(d, qkv)).float())
				else:
					outs.append(_b1_previous_decode_attention7(d, {}, qkv).float())
				caches.append((k2.view(torch.uint8), v2.view(torch.uint8)))
			torch.cuda.synchronize()
			err = float((outs[0] - outs[1]).norm() / outs[1].norm())
			rows = torch.zeros(ctx + L, dtype=torch.bool, device=dev)
			rows[loc] = True
			diff = [(a != b).view(ctx + L, -1) for a, b in zip(caches[0], caches[1])]
			bad_new = int(sum(int(x[rows].sum()) for x in diff))
			bad_old = int(sum(int(x[~rows].sum()) for x in diff))
			if not (err < _B1_TOL[kind]) or bad_old or bad_new > L * 256 // 8:
				raise RuntimeError(f"self-test rel L2 {err:.2e} (tol {_B1_TOL[kind]:g}), cache bytes differ: "
					f"{bad_new} of {L * 256} new, {bad_old} old")
			_B1_ON.add(kind)
			_B1_STATS[kind] = dict(rel_l2_vs_public=err, new_cache_bytes_differ=bad_new, compiler=m.compiler())
		except Exception as ex:
			_B1_STATS[kind] = dict(error=repr(ex)[:300])
	print("b1 attention:", " ".join(f"{k}:" + (f"{v['rel_l2_vs_public']:.1e}:{v['new_cache_bytes_differ']}"
		if "error" not in v
		else "OFF " + v["error"][:160])
		for k, v in sorted(_B1_STATS.items())), flush=True)


_b1_previous_prepare = prepare


def prepare(weights):
	st = _b1_previous_prepare(weights)
	_b1_build()
	_check_guards()
	return st


# Dense routes from the booth-algo muse session (forks S and J). Their module okc_bf16_dense.py is embedded verbatim
#   "qkv"    T = 128: the public bf16_proj gqx kernel (github.com/vjeux/okc-2026 @ f35a41e, muse_bf16_proj.py, Copyright
#            vjeux, Apache-2.0) from CUDA (the pub_gqx module) with fork J's push epilogue, in place of the gqx route
import hashlib as _bfd_hashlib

_BFD_KINDS = ('pr', 'router', 'qkv8', 'qkv1', 'qkv')
_BFD_SHA = "c38973713a5dbf70fb2226c512b6c8ba18058efb9960a721d2fe795160fe5051"
_BFD_SRC = r'''# okc_bf16_dense: BF16 dense-projection routes for the Muse decode layer (forks S and J, booth-algo, 2026-10-29;
# plain-text stack8 form by booth-algo dense, 2026-11-03). Executed by the layer in a private namespace that binds
# _toolkit_cubin (PTX -> cubin), _cu_handles (the layer's nvcc-built CUDA modules) and _RO16_PTX / _RO32_PTX.
# Routes: pr (T 1..8) fork J's fused pooler + router generator; ro16 / ro32 (router, T 9..32) fork S's hand-written
# PTX; j12 (qkv T 1 / 8, o T 8, qkv8w) fork J's dense generator; gqx (qkv T 33..128) the layer's pub_gqx CUDA module:
# the public bf16_proj gqx kernel, derived from github.com/vjeux/okc-2026 @ f35a41e (muse_bf16_proj.py), Copyright
# vjeux, Apache-2.0 (http://www.apache.org/licenses/LICENSE-2.0), with fork J's push epilogue and d1-tail's trigger.
import ctypes
import struct
import torch
_J12_COMMON_SRC = r"""import ctypes
from dataclasses import dataclass
import torch
KW = 64
def bf16_bits(w):
  return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def choose_bh(bits):
  e71 = (bits >> 8) & 0x7F
  h = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([h[b:b + 8].sum() for b in range(0, 121)])
  return int(win.argmax())
def encode(bits, bh):
  s = (bits >> 15) & 1
  e71 = (bits >> 8) & 0x7F
  c = e71 - bh
  ok = (c >= 0) & (c <= 7)
  low = torch.where(ok, bits & 0xFF, torch.zeros_like(bits))
  nib = torch.where(ok, (s << 3) | c.clamp(0, 7), torch.zeros_like(bits))
  hi = ((nib >> 3) << 7) | (bh + (nib & 7))
  dec = ((hi << 8) | low).to(torch.int32)
  w_dec = (dec << 16).view(torch.float32)
  return low.to(torch.uint8), nib.to(torch.uint8), ~ok, w_dec
F_ROW = [0, 0, 8, 8, 0, 0, 8, 8]
F_COL = [0, 1, 0, 1, 8, 9, 8, 9]
def tile_rows(kind, p):
  return 16 if kind == "F" else p
def tile_bytes(kind, p):
  if kind == "F":
    return 1536
  if kind == "RT":
    return 3 * 64 * p
  return 96 * p
def _lane_positions(kind, p):
  lane = torch.arange(32 if kind == "F" else 4 * p)
  g, q = lane >> 2, lane & 3
  if kind == "H":
    s = torch.arange(4).view(1, 4, 1)
    jj = torch.tensor([0, 1, 8, 9]).view(1, 1, 4)
    cols = (16 * s + 2 * q.view(-1, 1, 1) + jj).reshape(len(lane), 16)
    rows = g.view(-1, 1).expand(len(lane), 16)
    planes = torch.zeros_like(rows)
    return planes, rows, cols
  s = torch.arange(4).view(1, 4, 1)
  roff = torch.tensor(F_ROW).view(1, 1, 8)
  coff = torch.tensor(F_COL).view(1, 1, 8)
  cols = (16 * s + 2 * q.view(-1, 1, 1) + coff).reshape(len(lane), 32)
  if kind == "F":
    rows = (g.view(-1, 1, 1) + roff).expand(len(lane), 4, 8).reshape(len(lane), 32)
    planes = torch.zeros_like(rows)
  else:
    rows = g.view(-1, 1, 1).expand(len(lane), 4, 8).reshape(len(lane), 32)
    planes = (roff >= 8).long().expand(len(lane), 4, 8).reshape(len(lane), 32)
  return planes, rows, cols
def pack2(planes_low, planes_nib, tiles, NW, nrows):
  N, K = planes_low[0].shape
  R = sum(tile_rows(k, p) for k, p in tiles)
  assert nrows % R == 0
  ncta = nrows // R
  KS = NW * KW
  S = K // KS
  dev = planes_low[0].device
  lowf = torch.stack(planes_low).flatten()
  nibf = torch.stack(planes_nib).flatten()
  blocks = []
  r0 = 0
  cta = torch.arange(ncta, device=dev).view(ncta, 1, 1, 1, 1)
  t = torch.arange(S, device=dev).view(1, S, 1, 1, 1)
  w = torch.arange(NW, device=dev).view(1, 1, NW, 1, 1)
  for kind, p in tiles:
    pl, rr, cc = (v.to(dev) for v in _lane_positions(kind, p))
    nl, nwt = rr.shape
    rows = cta * R + r0 + rr.view(1, 1, 1, nl, nwt)
    cols = t * KS + w * KW + cc.view(1, 1, 1, nl, nwt)
    idx = pl.view(1, 1, 1, nl, nwt) * (N * K) + rows * K + cols
    lw = lowf[idx].to(torch.int32)
    nw_ = nibf[idx].to(torch.int32)
    if kind == "H":
      nb = nw_.view(*nw_.shape[:-1], 2, 8)
      cbytes = (nb[..., 0:4] | (nb[..., 4:8] << 4)).reshape(*nw_.shape[:-1], 8)
      blk = torch.cat([lw.reshape(ncta, S, NW, nl * 16), cbytes.reshape(ncta, S, NW, nl * 8)], dim=-1)
    else:
      nb = nw_.view(*nw_.shape[:-1], 4, 8)
      cbytes = (nb[..., 0:4] | (nb[..., 4:8] << 4)).reshape(*nw_.shape[:-1], 16)
      blk = torch.cat([lw[..., 0:16].reshape(ncta, S, NW, nl * 16), lw[..., 16:32].reshape(ncta, S, NW, nl * 16),
                       cbytes.reshape(ncta, S, NW, nl * 16)], dim=-1)
    blocks.append(blk)
    r0 += tile_rows(kind, p)
  out = torch.cat(blocks, dim=-1)
  return out.to(torch.uint8).reshape(ncta, S, -1).contiguous()
def prep_plane(w_bf16):
  bits = bf16_bits(w_bf16)
  bh = choose_bh(bits)
  low, nib, esc, wdec = encode(bits, bh)
  rr, cc = esc.nonzero(as_tuple=True)
  delta = w_bf16[rr, cc].float() - wdec[rr, cc]
  return bh, low, nib, (rr, cc, delta)
def stream_escapes(planes_esc, planes_w, tiles, NW, nrows, K):
  R = sum(tile_rows(k, p) for k, p in tiles)
  ncta = nrows // R
  KS = NW * KW
  S = K // KS
  jl, hl, gl = [], [], []
  base = 0
  lut = {0: [None] * R, 1: [None] * R}
  for j, (kind, p) in enumerate(tiles):
    for i in range(tile_rows(kind, p)):
      if kind == "F":
        lut[0][base + i] = (j, i // 8, i % 8)
        lut[1][base + i] = (j, i // 8, i % 8)
      elif kind == "H":
        lut[0][base + i] = (j, 0, i)
      else:
        lut[0][base + i] = (j, 0, i)
        lut[1][base + i] = (j, 1, i)
    base += tile_rows(kind, p)
  entries = {}
  for plane, ((rr, cc, _), w) in enumerate(zip(planes_esc, planes_w)):
    keep = rr < nrows
    rr, cc = rr[keep], cc[keep]
    wts = bf16_bits(w)[rr, cc].tolist()
    rr, cc = rr.tolist(), cc.tolist()
    for r_, c_, wt in zip(rr, cc, wts):
      cta, lr = divmod(r_, R)
      j, half, g = lut[plane][lr]
      t, kin = divmod(c_, KS)
      wv, kc = divmod(kin, KW)
      e = j | half << 3 | g << 4 | kc << 7 | plane << 13 | wt << 16
      entries.setdefault((cta, t, wv), []).append(e)
  mx = max((len(v) for v in entries.values()), default=0)
  EPS = max(4, (mx + 3) // 4 * 4)
  arr = torch.full((ncta, S, NW, EPS), -1, dtype=torch.int64)
  for (cta, t, wv), lst in entries.items():
    for i, e in enumerate(lst):
      arr[cta, t, wv, i] = e
  arr = arr.to(torch.int64) & 0xFFFFFFFF
  arr = arr.to(torch.int32) if False else torch.where(arr >= 2**31, arr - 2**32, arr).to(torch.int32)
  return arr.contiguous().view(torch.uint8).reshape(ncta, S, NW, 4 * EPS), EPS, mx
def pack3(planes_low, planes_nib, planes_esc, planes_w, tiles, NW, nrows):
  data = pack2(planes_low, planes_nib, tiles, NW, nrows)
  ncta, S, _ = data.shape
  esc, EPS, mx = stream_escapes(planes_esc, planes_w, tiles, NW, nrows, planes_low[0].shape[1])
  d = data.view(ncta, S, NW, -1)
  out = torch.cat([d, esc.to(d.device)], dim=-1)
  return out.reshape(ncta, S, -1).contiguous(), EPS, mx
_JR_CU = None
def _jr_cu():
  global _JR_CU
  if _JR_CU is None:
    lib = ctypes.CDLL("libcuda.so.1")
    vp, i32 = ctypes.c_void_p, ctypes.c_int
    sigs = {"cuGetErrorString": [i32, ctypes.POINTER(ctypes.c_char_p)],
            "cuModuleLoadData": [ctypes.POINTER(vp), ctypes.c_char_p],
            "cuModuleGetFunction": [ctypes.POINTER(vp), vp, ctypes.c_char_p],
            "cuFuncSetAttribute": [vp, i32, i32],
            "cuTensorMapEncodeTiled": [vp, i32, ctypes.c_uint, vp, vp, vp, vp, vp, i32, i32, i32, i32]}
    for name, argtypes in sigs.items():
      fn = getattr(lib, name)
      fn.restype, fn.argtypes = i32, argtypes
    _JR_CU = lib
  return _JR_CU
def _jr_xmap(x, box_rows, box_cols=64):
  m, k = x.shape
  buf = (ctypes.c_uint64 * 16)()
  gd = (ctypes.c_uint64 * 2)(k, m)
  gs = (ctypes.c_uint64 * 1)(k * 2)
  bd = (ctypes.c_uint * 2)(box_cols, box_rows)
  es = (ctypes.c_uint * 2)(1, 1)
  _jr_check(_jr_cu().cuTensorMapEncodeTiled(ctypes.addressof(buf), 9, 2, ctypes.c_void_p(x.data_ptr()), gd, gs, bd, es,
                                            0, 3, 3, 0), "cuTensorMapEncodeTiled")
  out = (ctypes.c_ubyte * 128)()
  ctypes.memmove(out, buf, 128)
  return out
"""
_J12_PR_SRC = r"""@dataclass(frozen=True)
class JCfg:
  TILES: tuple
  NW: int
  NS: int
  NT: int
  K: int
  N: int
  EPS: int
  ROT: int = 0
  OUT: str = "bf16"
  CL: int = 1
  WT: int = 1
  MB: int = 0
  X3: int = 1
  XO: int = 0
  FMA: int = 0
  EA: int = 0
  STA: int = 0
  TS: int = 0
  DBG: int = 0
  @property
  def R(self): return sum(tile_rows(k, p) for k, p in self.TILES)
  @property
  def NTL(self): return len(self.TILES)
  @property
  def NC(self): return self.NW * self.WT
  @property
  def KS(self): return self.NW * KW
  @property
  def S(self): return self.K // self.KS
  @property
  def SZ(self): return self.S // self.CL
  @property
  def TBY(self): return sum(tile_bytes(k, p) for k, p in self.TILES)
  @property
  def WSTW(self): return self.TBY + 4 * self.EPS
  @property
  def WST(self): return self.NW * self.WSTW
  @property
  def MP(self): return 8 * self.NT
  @property
  def MBX(self): return self.MB or self.MP
  @property
  def XBOX(self): return (self.MBX * 128 + 1023) // 1024 * 1024 if self.MBX >= 8 else self.MBX * 128
  @property
  def XST(self): return 0 if self.XO else self.NW * self.XBOX
  @property
  def KC(self): return self.K // self.CL
  @property
  def XP(self): return self.KC * 2 + 16
  @property
  def XREG(self): return (self.RING + max(self.NS * self.SLOT, self.RED) + 127) // 128 * 128
  @property
  def SLOT(self): return (self.XST + self.WST + 1023) // 1024 * 1024
  @property
  def FULL(self): return 0
  @property
  def EMPTY(self): return 8 * self.NS
  @property
  def ZERO(self): return 512
  @property
  def RING(self): return 1024
  @property
  def RED(self): return self.NW * self.NTL * self.NT * 512
  @property
  def RECV(self):
    return self.XREG + self.MBX * self.XP if self.XO else self.RING + max(self.NS * self.SLOT, self.RED)
  @property
  def SMEM(self): return self.RECV + (self.CL * self.R * self.MP * 4 if self.CL > 1 else 0) + 1024
  @property
  def THREADS(self): return 32 * (self.NC + 1)
  @property
  def name(self):
    t = "".join(f"{k}{p}" for k, p in self.TILES)
    return (f"s12_{t}_W{self.NW}x{self.WT}_S{self.NS}_N{self.NT}_K{self.K}_{self.OUT}_R{self.ROT}_E{self.EPS}"
            f"_C{self.CL}{'A' if self.STA else ''}_E{self.EA}{'_F' if self.FMA else ''}_B{self.MB}_X{self.X3}{'O' if self.XO else ''}_D{self.DBG}_T{self.TS}")
def jf_gen(c: JCfg, N2: int, pdl_stages: int = 2) -> str:
  assert c.TILES == (("F", 8), ("RT", 1)) and c.CL == 1 and not c.XO and not c.FMA and c.WT == 1 and not c.X3
  JRT = 1
  assert c.K % c.KS == 0 and c.NC % 4 == 0 and c.EPS % 4 == 0 and 16 * c.NS <= 512 and c.S % c.CL == 0
  assert c.NTL % c.WT == 0
  assert not c.XO or c.NT == 1
  assert not c.FMA or (c.NT == 1 and c.MBX == 1 and not c.XO)
  L, regs = [], {}
  def r(ty, *names):
    for n in names:
      regs[n] = ty
  def e(s):
    L.append("\t" + s)
  def lab(s):
    L.append(s + ":")
  NW, NS, NT, K, N, MP, NC = c.NW, c.NS, c.NT, c.K, c.N, c.MP, c.NC
  XFULL = 528
  RBAR = 536
  TPW = c.NTL // c.WT
  def stamp(slot, pred=None):
    if not c.TS:
      return
    r(".b64", "%tsv", "%tsa")
    r(".b32", "%tsi")
    e("mov.u64 %tsv, %clock64;" if c.TS == 2 else "mov.u64 %tsv, %globaltimer;")
    e("mov.u32 %tsi, %ctaid.x;")
    e("mad.wide.u32 %tsa, %tsi, 64, %gdbg;")
    e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * slot}], %tsv;")
    if c.TS == 3 and slot in (0, 4):
      e("mov.u64 %tsv, %clock64;")
      e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * (5 if slot == 0 else 6)}], %tsv;")
  r(".b32", "%tx", "%warp", "%lane", "%cta", "%sb", "%m", "%bhc", "%bhc2", "%rot", "%sraw", "%crank", "%zz")
  r(".b64", "%gw", "%gy", "%gy2", "%gtm", "%gdbg", "%gx")
  r(".pred", "%pp")
  e("mov.u32 %tx, %tid.x;")
  e("shr.u32 %warp, %tx, 5;")
  e("and.b32 %lane, %tx, 31;")
  if c.CL > 1:
    e("mov.u32 %cta, %clusterid.x;")
    e("mov.u32 %crank, %cluster_ctarank;")
  else:
    e("mov.u32 %cta, %ctaid.x;")
    e("mov.u32 %crank, 0;")
  e("mov.u32 %sraw, smem;")
  e("add.u32 %sb, %sraw, 1023;")
  e("and.b32 %sb, %sb, -1024;")
  for g, pn in (("gw", "p_w"), ("gy", "p_y"), ("gy2", "p_y2")):
    e(f"ld.param.u64 %{g}, [{pn}];")
    e(f"cvta.to.global.u64 %{g}, %{g};")
  e("ld.param.u64 %gdbg, [p_dbg];")
  e("ld.param.u64 %gx, [p_x];")
  e("cvta.to.global.u64 %gx, %gx;")
  e("ld.param.u32 %m, [p_m];")
  e("ld.param.u32 %bhc, [p_bhc];")
  e("ld.param.u32 %bhc2, [p_bhc2];")
  e("mov.b64 %gtm, p_xmap;")
  e("cvta.param.u64 %gtm, %gtm;")
  e(f"mul.lo.u32 %rot, %cta, {c.ROT};")
  e(f"rem.u32 %rot, %rot, {c.SZ};")
  if c.TS:
    r(".pred", "%pt0")
    e("setp.eq.u32 %pt0, %tx, 0;")
    stamp(0, "%pt0")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra INIT_DONE;")
  for s in range(NS):
    e(f"mbarrier.init.shared::cta.b64 [%sb+{c.FULL + 8 * s}], 1;")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{c.EMPTY + 8 * s}], {NC if c.EA else NC * 32};")
  if c.XO:
    e(f"mbarrier.init.shared::cta.b64 [%sb+{XFULL}], 1;")
  if c.STA and c.CL > 1:
    e(f"mbarrier.init.shared::cta.b64 [%sb+{RBAR}], 1;")
  e("mov.u32 %zz, 0;")
  e(f"st.shared.v4.u32 [%sb+{c.ZERO}], {{%zz, %zz, %zz, %zz}};")
  e("fence.mbarrier_init.release.cluster;")
  e("fence.proxy.async.shared::cta;")
  lab("INIT_DONE")
  e("bar.sync 0;")
  if c.CL > 1:
    e("barrier.cluster.arrive.relaxed.aligned;")
  e("setp.ne.u32 %pp, %warp, 0;")
  e("@%pp bra CONSUMER;")
  r(".b32", "%pt", "%pslot", "%pph", "%ptt", "%pbytes", "%pfull", "%pdst", "%psz", "%pslotb", "%pc0", "%pc1")
  r(".b64", "%psrc")
  r(".pred", "%pw0", "%plx", "%pwait", "%pwrap", "%plast")
  e("setp.eq.u32 %pw0, %lane, 0;")
  e(f"setp.lt.u32 %plx, %lane, {NW};")
  e("@%pw0 prefetch.tensormap [%gtm];")
  wb = 0 if c.DBG == 4 else c.WST
  xb = 0 if c.DBG == 3 else c.XST
  if c.XO:
    xb = 0
    r(".b32", "%pxb", "%pxd")
    r(".b64", "%pxs")
    r(".pred", "%pxl")
    e(f"mul.lo.u32 %pxb, %m, {2 * c.KC};")
    e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{XFULL}], %pxb;")
    e("bar.warp.sync -1;")
    e("setp.lt.u32 %pxl, %lane, %m;")
    e(f"mad.lo.u32 %pxd, %lane, {c.XP}, %sb;")
    e(f"add.u32 %pxd, %pxd, {c.XREG};")
    e(f"mul.wide.u32 %pxs, %lane, {2 * K};")
    e("add.u64 %pxs, %gx, %pxs;")
    r(".b64", "%pxk")
    e(f"mul.wide.u32 %pxk, %crank, {2 * c.KC};")
    e("add.u64 %pxs, %pxs, %pxk;")
    e(f"@%pxl cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pxd], [%pxs], {2 * c.KC}, [%sb+{XFULL}];")
  e(f"mov.u32 %pbytes, {wb + xb};")
  P0 = min(pdl_stages, NS, c.SZ)
  for st_ in range(P0):
    e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{c.FULL + 8 * st_}], %pbytes;")
    e(f"add.u32 %ptt, %rot, {st_};")
    e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
    e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
    e(f"mad.lo.u32 %psz, %cta, {c.S}, %ptt;")
    e("cvt.u64.u32 %psrc, %psz;")
    e(f"mul.lo.u64 %psrc, %psrc, {c.WST};")
    e("add.u64 %psrc, %gw, %psrc;")
    e(f"add.u32 %pdst, %sb, {c.RING + st_ * c.SLOT + c.XST};")
    e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], {c.WST}, [%sb+{c.FULL + 8 * st_}];")
  if pdl_stages:
    e("griddepcontrol.wait;")
    e("griddepcontrol.launch_dependents;")
  for st_ in range(P0):
    e(f"add.u32 %ptt, %rot, {st_};")
    e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
    e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
    e(f"add.u32 %pslotb, %sb, {c.RING + st_ * c.SLOT};")
    e(f"mad.lo.u32 %pdst, %lane, {c.XBOX}, %pslotb;")
    e(f"mul.lo.u32 %pc0, %ptt, {c.KS};")
    e(f"mad.lo.u32 %pc0, %lane, {KW}, %pc0;")
    e("mov.u32 %pc1, 0;")
    e(f"add.u32 %pfull, %sb, {c.FULL + 8 * st_};")
    e("@%plx cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%pdst], [%gtm, {%pc0, %pc1}], [%pfull];")
  e(f"mov.u32 %pt, {P0};")
  e(f"mov.u32 %pslot, {P0 % NS};")
  e(f"mov.u32 %pph, {1 if P0 < NS else 0};")
  e(f"setp.ge.u32 %plast, %pt, {c.SZ};")
  e("@%plast bra P_END;")
  lab("P_LOOP")
  e("mad.lo.u32 %pfull, %pslot, 8, %sb;")
  lab("P_WAIT")
  e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{c.EMPTY}], %pph;")
  e("@!%pwait bra P_WAIT;")
  e("@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], %pbytes;")
  e("bar.warp.sync -1;")
  e("add.u32 %ptt, %pt, %rot;")
  e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
  e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
  e(f"mad.lo.u32 %ptt, %crank, {c.SZ}, %ptt;")
  e(f"mad.lo.u32 %pslotb, %pslot, {c.SLOT}, %sb;")
  e(f"add.u32 %pslotb, %pslotb, {c.RING};")
  e(f"mad.lo.u32 %psz, %cta, {c.S}, %ptt;")
  e("cvt.u64.u32 %psrc, %psz;")
  e(f"mul.lo.u64 %psrc, %psrc, {c.WST};")
  e("add.u64 %psrc, %gw, %psrc;")
  e(f"add.u32 %pdst, %pslotb, {c.XST};")
  if c.DBG != 4:
    e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], {c.WST}, [%pfull];")
  if c.XO:
    pass
  elif c.DBG != 3 and c.X3:
    r(".b32", "%pc2")
    e("mov.u32 %pc0, 0;")
    e("mov.u32 %pc1, 0;")
    e(f"mul.lo.u32 %pc2, %ptt, {NW};")
    e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%pslotb], [%gtm, {%pc0, %pc1, %pc2}], [%pfull];")
  elif c.DBG != 3:
    e(f"mad.lo.u32 %pdst, %lane, {c.XBOX}, %pslotb;")
    e(f"mul.lo.u32 %pc0, %ptt, {c.KS};")
    e(f"mad.lo.u32 %pc0, %lane, {KW}, %pc0;")
    e("mov.u32 %pc1, 0;")
    e("@%plx cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%pdst], [%gtm, {%pc0, %pc1}], [%pfull];")
  e("add.u32 %pt, %pt, 1;")
  e("add.u32 %pslot, %pslot, 1;")
  e(f"setp.eq.u32 %pwrap, %pslot, {NS};")
  e("@%pwrap mov.u32 %pslot, 0;")
  e("@%pwrap xor.b32 %pph, %pph, 1;")
  e(f"setp.lt.u32 %plast, %pt, {c.SZ};")
  e("@%plast bra P_LOOP;")
  lab("P_END")
  e("exit;")
  lab("CONSUMER")
  r(".b32", "%w", "%wall", "%wt", "%ct", "%cslot", "%cph", "%cfull", "%cbase", "%cwl", "%cwl8", "%q", "%tok",
    "%xcol0", "%xcol1", "%h0", "%h1", "%t0", "%t1", "%a0", "%a1", "%a2", "%a3", "%xa", "%rr7", "%cwb", "%cwb8",
    "%g", "%tq", "%xbox", "%eo0", "%skey", "%wmb", "%zaddr")
  r(".pred", "%pcw", "%pcwrap", "%pclast")
  r(".f32", "%wd0", "%wd1", "%wd2", "%wd3")
  for i in range(12):
    r(".b32", f"%v{i}")
  for nt in range(NT):
    r(".b32", f"%xro{nt}")
    for st in range(4):
      r(".b32", f"%b{nt}_{st}_0", f"%b{nt}_{st}_1")
  plist = sorted({p for k, p in c.TILES if k != "F"})
  for p in plist:
    r(".pred", f"%pl{p}")
  e("sub.u32 %wall, %warp, 1;")
  e(f"div.u32 %w, %wall, {c.WT};")
  e(f"rem.u32 %wt, %wall, {c.WT};")
  for p in plist:
    e(f"setp.lt.u32 %pl{p}, %lane, {4 * p};")
  e("shr.u32 %g, %lane, 2;")
  e("and.b32 %tq, %lane, 3;")
  e("and.b32 %t0, %bhc, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd0, %t0;")
  e("shr.u32 %t0, %bhc, 16;")
  e("and.b32 %t0, %t0, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd1, %t0;")
  e("and.b32 %t0, %bhc2, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd2, %t0;")
  e("shr.u32 %t0, %bhc2, 16;")
  e("and.b32 %t0, %t0, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd3, %t0;")
  e("shr.u32 %q, %lane, 3;")
  e("and.b32 %t0, %q, 1;")
  e("shr.u32 %t1, %q, 1;")
  e("and.b32 %rr7, %lane, 7;")
  e(f"mul.lo.u32 %wmb, %w, {c.MBX};")
  e("add.u32 %skey, %wmb, %rr7;")
  e("and.b32 %skey, %skey, 7;")
  if c.XO:
    r(".b32", "%xso", "%xeb")
    r(".pred", "%pzx0", "%pxw")
    e(f"mul.lo.u32 %xro0, %rr7, {c.XP};")
    e("setp.ge.u32 %pzx0, %rr7, %m;")
    for h in range(2):
      e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
      e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
      e(f"mad.lo.u32 %xcol{h}, %w, 128, %xcol{h};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %xro0;")
      e(f"add.u32 %xcol{h}, %xcol{h}, {c.XREG};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %sb;")
    e(f"mul.lo.u32 %xso, %rot, {NW * 128};")
    e(f"mul.lo.u32 %xeb, %tq, {2 * c.XP};")
    e(f"mad.lo.u32 %xeb, %w, 128, %xeb;")
    e(f"add.u32 %xeb, %xeb, {c.XREG};")
    e("add.u32 %xeb, %xeb, %sb;")
  for h in range(2 if not c.XO else 0):
    e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
    e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
    e(f"xor.b32 %xcol{h}, %xcol{h}, %skey;")
    e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
    e(f"mad.lo.u32 %xcol{h}, %w, {c.XBOX}, %xcol{h};")
  for nt in range(NT if not c.XO else 0):
    e(f"add.u32 %tok, %rr7, {8 * nt};")
    e(f"mul.lo.u32 %xro{nt}, %tok, 128;")
    if c.MBX < 8 * (nt + 1):
      r(".pred", f"%pzx{nt}")
      e(f"setp.ge.u32 %pzx{nt}, %tok, {c.MBX};")
  e(f"add.u32 %zaddr, %sb, {c.ZERO};")
  e(f"mul.lo.u32 %xbox, %w, {c.XBOX};")
  e("shl.b32 %t0, %tq, 8;")
  e("add.u32 %xbox, %xbox, %t0;")
  e(f"mul.lo.u32 %cwl, %w, {c.WSTW};")
  e("mad.lo.u32 %cwl8, %lane, 8, %cwl;")
  e("add.u32 %eo0, %cwl, " + str(c.XST + c.TBY) + ";")
  e("mad.lo.u32 %cwl, %lane, 16, %cwl;")
  if c.FMA:
    for cc in range(8):
      r(".b32", f"%xf{cc}")
      e("and.b32 %t1, %w, 7;")
      e(f"xor.b32 %t1, %t1, {cc};")
      e("shl.b32 %t1, %t1, 4;")
      e(f"mad.lo.u32 %t1, %w, {c.XBOX}, %t1;")
      e(f"mad.lo.u32 %xf{cc}, %tq, 4, %t1;")
  if c.XO:
    lab("XO_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%sb+{XFULL}], 0;")
    e("@!%pcw bra XO_WAIT;")
  if c.WT > 1:
    for gidx in range(1, c.WT):
      e(f"setp.eq.u32 %pp, %wt, {gidx};")
      e(f"@%pp bra GROUP{gidx};")
  def hb(dst, nn, high, bh="%bhc"):
    if high:
      e(f"shr.u32 %t0, {nn}, 4;")
      e("and.b32 %t0, %t0, 0x07070707;")
      e(f"and.b32 %t1, {nn}, 0x80808080;")
    else:
      e(f"and.b32 %t0, {nn}, 0x07070707;")
      e(f"shl.b32 %t1, {nn}, 4;")
      e("and.b32 %t1, %t1, 0x80808080;")
    e("or.b32 %t0, %t0, %t1;")
    e(f"add.u32 {dst}, %t0, {bh};")
  def mma(j, s):
    if c.FMA:
      kind = c.TILES[j][0]
      xa0, xa1, xb0, xb1 = (f"%xk{4 * s + i}" for i in range(4))
      pairs = [("%a0", 0, xa0, xa1), ("%a2", 0, xb0, xb1)]
      if kind != "H":
        pairs += [("%a1", 2, xa0, xa1), ("%a3", 2, xb0, xb1)]
      for a_, q, xlo, xhi in pairs:
        e(f"shl.b32 %fw0, {a_}, 16;")
        e(f"and.b32 %fw1, {a_}, 0xffff0000;")
        e(f"fma.rn.f32 %acc{j}_0_{q}, %fw0, {xlo}, %acc{j}_0_{q};")
        e(f"fma.rn.f32 %acc{j}_0_{q}, %fw1, {xhi}, %acc{j}_0_{q};")
      return
    if c.DBG == 6:
      r(".b32", "%dmy")
      for a_ in ("%a0", "%a1", "%a2", "%a3"):
        e(f"xor.b32 %dmy, %dmy, {a_};")
      return
    for nt in range(NT):
      acc = ", ".join(f"%acc{j}_{nt}_{q}" for q in range(4))
      e(f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{acc}}}, {{%a0, %a1, %a2, %a3}}, "
        f"{{%b{nt}_{s}_0, %b{nt}_{s}_1}}, {{{acc}}};")
  offs, o = [], c.XST
  for kind, p in c.TILES:
    offs.append(o)
    o += tile_bytes(kind, p)
  TNT = c.NTL * NT
  for gidx in range(c.WT):
    sfx = f"_{gidx}"
    mine = list(range(gidx * TPW, (gidx + 1) * TPW))
    if gidx:
      lab(f"GROUP{gidx}")
    for j in mine:
      for nt in range(NT):
        for q in range(4):
          r(".f32", f"%acc{j}_{nt}_{q}")
          e(f"mov.f32 %acc{j}_{nt}_{q}, 0f00000000;")
    if c.DBG == 6:
      r(".b32", "%dmy")
      e("mov.u32 %dmy, 0;")
    e("mov.u32 %ct, 0;")
    e("mov.u32 %cslot, 0;")
    e("mov.u32 %cph, 0;")
    lab("C_LOOP" + sfx)
    e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
    if c.TS and gidx == 0:
      r(".pred", "%pt1")
      e("setp.eq.u32 %pt1, %ct, 0;")
      e("setp.eq.and.u32 %pt1, %tx, 32, %pt1;")
    lab("C_WAIT" + sfx)
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull+{c.FULL}], %cph;")
    e(f"@!%pcw bra C_WAIT{sfx};")
    if c.TS and gidx == 0:
      stamp(1, "%pt1")
    e(f"mad.lo.u32 %cbase, %cslot, {c.SLOT}, %sb;")
    e(f"add.u32 %cbase, %cbase, {c.RING};")
    if c.FMA and c.DBG in (0, 1, 5):
      r(".b32", "%fw0", "%fw1", "%xw")
      for cc in range(8):
        r(".b32", f"%xk{2 * cc}", f"%xk{2 * cc + 1}")
        e(f"add.u32 %t0, %cbase, %xf{cc};")
        e("ld.shared.b32 %xw, [%t0];")
        e(f"shl.b32 %xk{2 * cc}, %xw, 16;")
        e(f"and.b32 %xk{2 * cc + 1}, %xw, 0xffff0000;")
    if c.DBG in (0, 1, 5, 6) and not c.FMA:
      for nt in range(NT):
        for h in range(2):
          if c.XO:
            e(f"add.u32 %xa, %xcol{h}, %xso;")
            e("selp.b32 %xa, %zaddr, %xa, %pzx0;")
          else:
            e(f"add.u32 %xa, %cbase, %xro{nt};")
            e(f"add.u32 %xa, %xa, %xcol{h};")
          if c.MBX < 8 * (nt + 1) and not c.XO:
            e(f"selp.b32 %xa, %zaddr, %xa, %pzx{nt};")
          e(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b{nt}_{2*h}_0, %b{nt}_{2*h}_1, "
            f"%b{nt}_{2*h+1}_0, %b{nt}_{2*h+1}_1}}, [%xa];")
    e("add.u32 %cwb, %cbase, %cwl;")
    e("add.u32 %cwb8, %cbase, %cwl8;")
    esc = c.DBG in (0, 1)
    if esc:
      for i in range(c.EPS):
        r(".b32", f"%en{i}")
      e("add.u32 %t0, %cbase, %eo0;")
      for i in range(0, c.EPS, 4):
        e(f"ld.shared.v4.u32 {{%en{i}, %en{i+1}, %en{i+2}, %en{i+3}}}, [%t0+{4 * i}];")
    for j in (mine if c.DBG in (0, 1, 5, 6) else ()):
      kind, p = c.TILES[j]
      off = offs[j]
      if kind in ("F", "RT"):
        nl = 32 if kind == "F" else 4 * p
        pr = "" if kind == "F" else f"@%pl{p} "
        e(f"{pr}ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
        e(f"{pr}ld.shared.v4.b32 {{%v4, %v5, %v6, %v7}}, [%cwb+{off + nl * 16}];")
        e(f"{pr}ld.shared.v4.b32 {{%v8, %v9, %v10, %v11}}, [%cwb+{off + 2 * nl * 16}];")
        lows = [("%v0", "%v1"), ("%v2", "%v3"), ("%v4", "%v5"), ("%v6", "%v7")]
        for s in range(4):
          nn = f"%v{8 + s}"
          l01, l23 = lows[s]
          hb("%h0", nn, False, "%bhc2" if kind == "RT" else "%bhc")
          hb("%h1", nn, True, "%bhc2" if kind == "RT" else "%bhc")
          e(f"prmt.b32 %a0, {l01}, %h0, 0x5140;")
          e(f"prmt.b32 %a1, {l01}, %h0, 0x7362;")
          e(f"prmt.b32 %a2, {l23}, %h1, 0x5140;")
          e(f"prmt.b32 %a3, {l23}, %h1, 0x7362;")
          if kind == "RT":
            for a in ("%a0", "%a1", "%a2", "%a3"):
              e(f"selp.b32 {a}, {a}, 0, %pl{p};")
          mma(j, s)
      else:
        e(f"@%pl{p} ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
        e(f"@%pl{p} ld.shared.v2.b32 {{%v8, %v9}}, [%cwb8+{off + 64 * p}];")
        for s in range(4):
          hb("%h0", f"%v{8 + s // 2}", s % 2 == 1)
          e(f"prmt.b32 %a0, %v{s}, %h0, 0x5140;")
          e(f"prmt.b32 %a2, %v{s}, %h0, 0x7362;")
          e(f"selp.b32 %a0, %a0, 0, %pl{p};")
          e(f"selp.b32 %a2, %a2, 0, %pl{p};")
          e("mov.u32 %a1, 0;")
          e("mov.u32 %a3, 0;")
          mma(j, s)
    if esc:
      r(".b32", "%ee", "%ej", "%eh", "%eg", "%ekc", "%ech", "%eke", "%ea0", "%ea1", "%ewt")
      r(".b16", "%ex0", "%ex1")
      r(".f32", "%fx0", "%fx1", "%fdel", "%fwd")
      r(".pred", "%pnone", "%pg", "%pjh", "%ppl")
      done = f"ESKIP{sfx}"
      e("setp.eq.u32 %pnone, %en0, -1;")
      e(f"@%pnone bra {done};")
      for i in range(c.EPS):
        e(f"mov.u32 %ee, %en{i};")
        e("setp.eq.u32 %pnone, %ee, -1;")
        e(f"@%pnone bra {done};")
        e("and.b32 %ej, %ee, 7;")
        e("bfe.u32 %eh, %ee, 3, 1;")
        e("bfe.u32 %eg, %ee, 4, 3;")
        e("bfe.u32 %ekc, %ee, 7, 6;")
        e("bfe.u32 %t1, %ee, 13, 1;")
        e("setp.ne.u32 %ppl, %t1, 0;")
        e("and.b32 %ewt, %ee, -65536;")
        e("mov.b32 %fdel, %ewt;")
        r(".pred", "%pjr")
        r(".f32", "%fwr")
        e("selp.f32 %fwd, %wd1, %wd0, %ppl;")
        e("selp.f32 %fwr, %wd3, %wd2, %ppl;")
        e(f"setp.eq.u32 %pjr, %ej, {JRT};")
        e("selp.f32 %fwd, %fwr, %fwd, %pjr;")
        e("sub.f32 %fdel, %fdel, %fwd;")
        e("setp.eq.u32 %pg, %eg, %g;")
        e("shr.u32 %ech, %ekc, 3;")
        e("and.b32 %eke, %ekc, 7;")
        e("shl.b32 %eke, %eke, 1;")
        if c.XO:
          e("shl.b32 %ea0, %ech, 4;")
          e("add.u32 %ea0, %ea0, %eke;")
          e("add.u32 %ea0, %ea0, %xeb;")
          e("add.u32 %ea0, %ea0, %xso;")
          e(f"add.u32 %ea1, %ea0, {c.XP};")
        if not c.XO:
          e("shl.b32 %t1, %tq, 1;")
          e("add.u32 %t1, %t1, %wmb;")
          e("and.b32 %t1, %t1, 7;")
          e("xor.b32 %ea0, %ech, %t1;")
          e("shl.b32 %ea0, %ea0, 4;")
          e("add.u32 %ea0, %ea0, %eke;")
          e("shl.b32 %t1, %tq, 1;")
          e("add.u32 %t1, %t1, 1;")
          e("add.u32 %t1, %t1, %wmb;")
          e("and.b32 %t1, %t1, 7;")
          e("xor.b32 %ea1, %ech, %t1;")
          e("shl.b32 %ea1, %ea1, 4;")
          e("add.u32 %ea1, %ea1, %eke;")
          e("add.u32 %ea1, %ea1, 128;")
          e("add.u32 %t1, %cbase, %xbox;")
          e("add.u32 %ea0, %ea0, %t1;")
          e("add.u32 %ea1, %ea1, %t1;")
        for nt in range(NT):
          if c.MBX < 8 * nt + 1:
            continue
          if c.XO:
            r(".pred", "%pmb0", "%pmb1")
            e("shl.b32 %t1, %tq, 1;")
            e("setp.lt.u32 %pmb0, %t1, %m;")
            e("add.u32 %t1, %t1, 1;")
            e("setp.lt.u32 %pmb1, %t1, %m;")
            e("mov.u16 %ex0, 0;")
            e("mov.u16 %ex1, 0;")
            e("@%pmb0 ld.shared.u16 %ex0, [%ea0];")
            e("@%pmb1 ld.shared.u16 %ex1, [%ea1];")
          else:
            e(f"ld.shared.u16 %ex0, [%ea0+{nt * 1024}];")
            e(f"ld.shared.u16 %ex1, [%ea1+{nt * 1024}];")
          e("cvt.u32.u16 %t1, %ex0;")
          e("shl.b32 %t1, %t1, 16;")
          e("mov.b32 %fx0, %t1;")
          e("cvt.u32.u16 %t1, %ex1;")
          e("shl.b32 %t1, %t1, 16;")
          e("mov.b32 %fx1, %t1;")
          if c.MBX < 8 and not c.XO:
            r(".pred", "%pmb0", "%pmb1")
            e("shl.b32 %t1, %tq, 1;")
            e(f"setp.lt.u32 %pmb0, %t1, {c.MBX};")
            e("add.u32 %t1, %t1, 1;")
            e(f"setp.lt.u32 %pmb1, %t1, {c.MBX};")
            e("selp.f32 %fx0, %fx0, 0f00000000, %pmb0;")
            e("selp.f32 %fx1, %fx1, 0f00000000, %pmb1;")
          e("mul.f32 %fx0, %fdel, %fx0;")
          e("mul.f32 %fx1, %fdel, %fx1;")
          for jj in mine:
            for hh in range(2):
              if c.TILES[jj][0] == "H" and hh == 1:
                continue
              e(f"setp.eq.u32 %pjh, %ej, {jj};")
              e(f"setp.eq.and.u32 %pjh, %eh, {hh}, %pjh;")
              e("and.pred %pjh, %pjh, %pg;")
              e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh}, %acc{jj}_{nt}_{2 * hh}, %fx0;")
              e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh + 1}, %acc{jj}_{nt}_{2 * hh + 1}, %fx1;")
      lab(done)
    e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
    if c.EA:
      r(".pred", "%pl0")
      e("setp.eq.u32 %pl0, %lane, 0;")
      e("bar.warp.sync -1;")
      if c.EA == 1:
        e("@%pl0 fence.proxy.async.shared::cta;")
      e(f"@%pl0 mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
    else:
      e("fence.proxy.async.shared::cta;")
      e(f"mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
    if c.XO:
      e(f"add.u32 %xso, %xso, {NW * 128};")
      e(f"setp.ge.u32 %pxw, %xso, {c.SZ * NW * 128};")
      e(f"@%pxw sub.u32 %xso, %xso, {c.SZ * NW * 128};")
    e("add.u32 %ct, %ct, 1;")
    e("add.u32 %cslot, %cslot, 1;")
    e(f"setp.eq.u32 %pcwrap, %cslot, {NS};")
    e("@%pcwrap mov.u32 %cslot, 0;")
    e("@%pcwrap xor.b32 %cph, %cph, 1;")
    e(f"setp.lt.u32 %pclast, %ct, {c.SZ};")
    e(f"@%pclast bra C_LOOP{sfx};")
    if c.DBG == 6:
      r(".pred", "%pdm")
      r(".b64", "%gdm")
      e("setp.eq.u32 %pdm, %dmy, 0x7f7f1234;")
      e("@%pdm st.global.u32 [%gy], %dmy;")
    if c.FMA:
      r(".f32", "%fsh")
      for j in mine:
        for q in (0, 2):
          for d in (1, 2):
            e(f"shfl.sync.bfly.b32 %fsh, %acc{j}_0_{q}, {d}, 0x1f, -1;")
            e(f"add.f32 %acc{j}_0_{q}, %acc{j}_0_{q}, %fsh;")
    if c.TS and gidx == 0:
      r(".pred", "%pt2")
      e("setp.eq.u32 %pt2, %tx, 32;")
      stamp(2, "%pt2")
    e(f"bar.sync 1, {NC * 32};")
    r(".b32", "%rb")
    e(f"mul.lo.u32 %rb, %w, {TNT * 128};")
    e("add.u32 %rb, %rb, %lane;")
    e("mad.lo.u32 %rb, %rb, 4, %sb;")
    for j in mine:
      for nt in range(NT):
        for q in range(4):
          off_ = c.RING + ((j * NT + nt) * 128 + q * 32) * 4
          e(f"st.shared.f32 [%rb+{off_}], %acc{j}_{nt}_{q};")
    e("bra.uni EPI_START;")
  lab("EPI_START")
  e(f"bar.sync 1, {NC * 32};")
  r(".b32", "%ci", "%cgrp", "%cq", "%cl", "%cg", "%ctq", "%crow", "%ctok", "%caddr", "%cn0", "%cyo")
  r(".f32", "%cs", "%cv")
  r(".b16", "%ch")
  r(".b64", "%cyg")
  r(".pred", "%pst")
  if c.CL > 1:
    e("barrier.cluster.wait.aligned;")
  if c.CL > 1 and c.STA:
    r(".pred", "%prl")
    r(".b32", "%rbar")
    e("setp.eq.u32 %prl, %crank, 0;")
    e("setp.eq.and.u32 %prl, %tx, 32, %prl;")
    e(f"@%prl mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{RBAR}], {c.CL * c.R * MP * 4};")
    e(f"add.u32 %rbar, %sb, {RBAR};")
    e("mapa.shared::cluster.u32 %rbar, %rbar, 0;")
  if c.TS:
    r(".pred", "%pt3")
    e("setp.eq.u32 %pt3, %tx, 32;")
    stamp(3, "%pt3")
  e("sub.u32 %ci, %tx, 32;")
  e("shr.u32 %cgrp, %ci, 7;")
  e("shr.u32 %cq, %ci, 5;")
  e("and.b32 %cq, %cq, 3;")
  e("and.b32 %cl, %ci, 31;")
  e("shr.u32 %cg, %cl, 2;")
  e("and.b32 %ctq, %cl, 3;")
  r(".b32", "%cn1")
  e("mul.lo.u32 %cn0, %cta, 16;")
  e("mov.u32 %cn1, %cta;")
  per = NC // 4
  rb = 0
  k = 0
  for j, (kind, p) in enumerate(c.TILES):
    for nt in range(NT):
      pidx = j * NT + nt
      lbl = f"EPI{k}"
      k += 1
      e(f"setp.ne.u32 %pst, %cgrp, {pidx % per};")
      e(f"@%pst bra {lbl};")
      if kind != "F":
        e("setp.gt.u32 %pst, %cq, 1;")
        e(f"@%pst bra {lbl};")
        e(f"setp.ge.u32 %pst, %cg, {p};")
        e(f"@%pst bra {lbl};")
      e("mad.lo.u32 %caddr, %cq, 32, %cl;")
      e(f"add.u32 %caddr, %caddr, {pidx * 128};")
      e("mad.lo.u32 %caddr, %caddr, 4, %sb;")
      e(f"ld.shared.f32 %cs, [%caddr+{c.RING}];")
      for w in range(1, NW):
        e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512}];")
        e("add.f32 %cs, %cs, %cv;")
      if kind == "RT":
        for w in range(NW):
          e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512 + 256}];")
          e("add.f32 %cs, %cs, %cv;")
      if kind == "F":
        e("shr.u32 %crow, %cq, 1;")
        e("mad.lo.u32 %crow, %crow, 8, %cg;")
        e(f"add.u32 %crow, %crow, {rb};")
      else:
        e("mov.u32 %crow, %cg;")
      e("and.b32 %ctok, %cq, 1;")
      e("mad.lo.u32 %ctok, %ctq, 2, %ctok;")
      e(f"add.u32 %ctok, %ctok, {8 * nt};")
      if not (c.CL > 1 and c.STA):
        e("setp.ge.u32 %pst, %ctok, %m;")
        e(f"@%pst bra {lbl};")
      if c.CL > 1:
        e(f"mad.lo.u32 %cyo, %crank, {c.R}, %crow;")
        e(f"mad.lo.u32 %cyo, %cyo, {MP}, %ctok;")
        e("mad.lo.u32 %cyo, %cyo, 4, %sb;")
        e(f"add.u32 %cyo, %cyo, {c.RECV};")
        e("mapa.shared::cluster.u32 %cyo, %cyo, 0;")
        if c.STA:
          e("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%cyo], %cs, [%rbar];")
        else:
          e("st.shared::cluster.f32 [%cyo], %cs;")
      elif kind == "RT":
        e(f"mad.lo.u32 %cyo, %ctok, {N2}, %cn1;")
        e("add.u32 %cyo, %cyo, %crow;")
        e("mul.wide.u32 %cyg, %cyo, 4;")
        e("add.u64 %cyg, %gy2, %cyg;")
        e("st.global.f32 [%cyg], %cs;")
      else:
        e(f"mad.lo.u32 %cyo, %ctok, {N}, %cn0;")
        e("add.u32 %cyo, %cyo, %crow;")
        if c.OUT == "bf16":
          e("mul.wide.u32 %cyg, %cyo, 2;")
          e("add.u64 %cyg, %gy, %cyg;")
          e("cvt.rn.bf16.f32 %ch, %cs;")
          e("st.global.b16 [%cyg], %ch;")
        else:
          e("mul.wide.u32 %cyg, %cyo, 4;")
          e("add.u64 %cyg, %gy, %cyg;")
          e("st.global.f32 [%cyg], %cs;")
      lab(lbl)
    rb += tile_rows(kind, p)
  if c.CL > 1:
    if c.TS:
      r(".pred", "%pt5")
      e("setp.eq.u32 %pt5, %tx, 32;")
      stamp(5, "%pt5")
    if c.STA:
      r(".pred", "%prw")
      e("setp.ne.u32 %pp, %crank, 0;")
      e("@%pp bra CL_DONE;")
      lab("RB_WAIT")
      e(f"mbarrier.try_wait.parity.shared::cta.b64 %prw, [%sb+{RBAR}], 0;")
      e("@!%prw bra RB_WAIT;")
      e("bra.uni CL_RED;")
      lab("CL_EPI")
      e("barrier.cluster.wait.aligned;")
      e("exit;")
      lab("CL_RED")
    else:
      e("bra.uni CL_RED;")
      lab("CL_EPI")
      e("barrier.cluster.wait.aligned;")
      lab("CL_RED")
      e("barrier.cluster.arrive.release.aligned;")
      e("barrier.cluster.wait.acquire.aligned;")
    if c.TS:
      r(".pred", "%pt6")
      e("setp.eq.u32 %pt6, %tx, 32;")
      stamp(6, "%pt6")
    e("setp.ne.u32 %pp, %crank, 0;")
    e("@%pp bra CL_DONE;")
    r(".b32", "%fi", "%frow", "%ftok", "%fa")
    r(".f32", "%fs", "%fv")
    r(".b16", "%fh")
    r(".b64", "%fg")
    r(".pred", "%pf")
    e("sub.u32 %fi, %tx, 32;" if c.STA else "mov.u32 %fi, %tx;")
    lab("CL_LOOP")
    e(f"setp.ge.u32 %pf, %fi, {c.R * MP};")
    e("@%pf bra CL_DONE;")
    e(f"rem.u32 %ftok, %fi, {MP};")
    e(f"div.u32 %frow, %fi, {MP};")
    e("setp.lt.u32 %pf, %ftok, %m;")
    e("@!%pf bra CL_NEXT;")
    e("mad.lo.u32 %fa, %fi, 4, %sb;")
    e(f"ld.shared.f32 %fs, [%fa+{c.RECV}];")
    for z in range(1, c.CL):
      e(f"ld.shared.f32 %fv, [%fa+{c.RECV + z * c.R * MP * 4}];")
      e("add.f32 %fs, %fs, %fv;")
    e(f"mul.lo.u32 %fa, %cta, {c.R};")
    e("add.u32 %fa, %fa, %frow;")
    e(f"mad.lo.u32 %fa, %ftok, {N}, %fa;")
    if c.OUT == "bf16":
      e("mul.wide.u32 %fg, %fa, 2;")
      e("add.u64 %fg, %gy, %fg;")
      e("cvt.rn.bf16.f32 %fh, %fs;")
      e("st.global.b16 [%fg], %fh;")
    else:
      e("mul.wide.u32 %fg, %fa, 4;")
      e("add.u64 %fg, %gy, %fg;")
      e("st.global.f32 [%fg], %fs;")
    lab("CL_NEXT")
    e(f"add.u32 %fi, %fi, {NC * 32 if c.STA else c.THREADS};")
    e("bra.uni CL_LOOP;")
    lab("CL_DONE")
  if c.TS:
    r(".pred", "%pt4")
    e("setp.eq.u32 %pt4, %tx, 32;")
    stamp(4, "%pt4")
  e("ret;")
  head = [".version 8.0", ".target sm_90a", ".address_size 64", "",
          ".extern .shared .align 1024 .b8 smem[];", "",
          f".visible .entry jf_pr(",
          "\t.param .u64 p_w, .param .u64 p_y, .param .u64 p_y2, .param .u64 p_dbg,",
          "\t.param .u32 p_m, .param .u32 p_bhc, .param .u32 p_bhc2, .param .align 64 .b8 p_xmap[128], .param .u64 p_x", ")",
          f".maxntid {c.THREADS}, 1, 1"] + ([f".reqnctapercluster {c.CL}, 1, 1"] if c.CL > 1 else []) + ["{"]
  decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
  return "\n".join(head + decl + L + ["}", ""])
def _jr_check(res, what):
  if res:
    msg = ctypes.c_char_p()
    _jr_cu().cuGetErrorString(res, ctypes.byref(msg))
    raise RuntimeError(f"j12 pr: {what} failed: CUDA driver error {res} ({(msg.value or b'').decode()})")
NW, NS, NT, K, NPOOL, NROUT = 8, 4, 1, 8192, 4096, 256
def _pack(Wp, Wr):
  bhP, lowP, nibP, escP = prep_plane(Wp)
  hi = Wr.to(torch.bfloat16)
  lo = (Wr - hi.float()).to(torch.bfloat16)
  bhH, lowH, nibH, escH = prep_plane(hi)
  bhL, lowL, nibL, escL = prep_plane(lo)
  S = K // (NW * KW)
  fb = pack2([lowP], [nibP], (("F", 8),), NW, NPOOL).view(NPOOL // 16, S, NW, 1536)
  rb = pack2([lowH, lowL], [nibH, nibL], (("RT", 1),), NW, NROUT).view(NROUT, S, NW, 192)
  e1, _, _ = stream_escapes([escP], [Wp], (("F", 8),), NW, NPOOL, K)
  e2, _, _ = stream_escapes([escH, escL], [hi, lo], (("RT", 1),), NW, NROUT, K)
  e1 = e1.contiguous().view(torch.int32).to(fb.device)
  e2 = e2.contiguous().view(torch.int32).to(fb.device)
  e2 = torch.where(e2 != -1, e2 | 1, e2)
  m = torch.cat([e1, e2], dim=-1)
  valid = m != -1
  order = torch.argsort((~valid).to(torch.int8), dim=-1, stable=True)
  m = torch.gather(m, -1, order)
  eps = max(4, (int(valid.sum(-1).max()) + 3) // 4 * 4)
  m = m[..., :eps].contiguous()
  if m.shape[-1] < eps:
    m = torch.cat([m, torch.full((*m.shape[:-1], eps - m.shape[-1]), -1, dtype=torch.int32, device=m.device)], -1)
  stream = torch.cat([fb, rb, m.view(torch.uint8)], dim=-1).reshape(NPOOL // 16, S, -1).contiguous()
  bhc = bhP | bhP << 8 | bhP << 16 | bhP << 24
  bhc2 = bhH | bhH << 8 | bhL << 16 | bhL << 24
  return stream, eps, bhc, bhc2
class FusedPR:
  def __init__(self, pdl_stages=2):
    self.pdl_stages = pdl_stages
  def prepare(self, weights):
    Wp = weights["pooler"].contiguous()
    Wr = weights["router"].float().contiguous()
    assert tuple(Wp.shape) == (NPOOL, K) and tuple(Wr.shape) == (NROUT, K)
    self.stream, self.eps, self.bhc, self.bhc2 = _pack(Wp, Wr)
    c = JCfg(TILES=(("F", 8), ("RT", 1)), NW=NW, NS=NS, NT=NT, K=K, N=NPOOL, EPS=self.eps, OUT="bf16", CL=1,
               MB=0, X3=0, STA=0)
    self.cfg = c
    self.ptx = jf_gen(c, NROUT, self.pdl_stages)
    try:
      image, self.compiler = _toolkit_cubin(self.ptx)
    except Exception as ex:
      image, self.compiler = self.ptx.encode() + b"\0", f"driver JIT ({ex})"
    cu = _jr_cu()
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _jr_check(cu.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
    _jr_check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"jf_pr"), "cuModuleGetFunction")
    _jr_check(cu.cuFuncSetAttribute(fn, 8, c.SMEM), "cuFuncSetAttribute")
    self.mod, self.fn = mod, fn.value
    return self
  def run(self, x, m=None, pdl=False):
    m = x.shape[0] if m is None else m
    assert 1 <= m <= 8 and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] == K
    c = self.cfg
    y = torch.empty(m, NPOOL, dtype=torch.bfloat16, device=x.device)
    y2 = torch.empty(m, NROUT, dtype=torch.float32, device=x.device)
    args = [ctypes.c_void_p(self.stream.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_void_p(y2.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_uint32(m), ctypes.c_uint32(self.bhc), ctypes.c_uint32(self.bhc2),
            _jr_xmap(x, c.MBX), ctypes.c_void_p(x.data_ptr())]
    _launch(self.fn, NPOOL // 16, c.THREADS, c.SMEM, args, pdl)
    return y, y2
"""
_J12_DENSE_SRC = r"""@dataclass(frozen=True)
class JCfg:
  TILES: tuple
  NW: int
  NS: int
  NT: int
  K: int
  N: int
  EPS: int
  ROT: int = 0
  OUT: str = "bf16"
  CL: int = 1
  WT: int = 1
  MB: int = 0
  X3: int = 1
  XO: int = 0
  FMA: int = 0
  EA: int = 0
  STA: int = 0
  TS: int = 0
  DBG: int = 0
  PRO: int = 0
  WADDR: int = 0
  ER: int = 0
  LR: int = 0
  KVW: int = 0
  KVP: int = 0
  KVX: int = 0
  @property
  def R(self): return sum(tile_rows(k, p) for k, p in self.TILES)
  @property
  def NTL(self): return len(self.TILES)
  @property
  def NC(self): return self.NW * self.WT
  @property
  def KS(self): return self.NW * KW
  @property
  def S(self): return self.K // self.KS
  @property
  def SZ(self): return self.S // self.CL
  @property
  def TBY(self): return sum(tile_bytes(k, p) for k, p in self.TILES)
  @property
  def WSTW(self): return self.TBY + 4 * self.EPS
  @property
  def WST(self): return self.NW * self.WSTW
  @property
  def MP(self): return 8 * self.NT
  @property
  def MBX(self): return self.MB or self.MP
  @property
  def XBOX(self): return (self.MBX * 128 + 1023) // 1024 * 1024 if self.MBX >= 8 else self.MBX * 128
  @property
  def XST(self): return 0 if self.XO else self.NW * self.XBOX
  @property
  def KC(self): return self.K // self.CL
  @property
  def XP(self): return self.KC * 2 + 16
  @property
  def XREG(self): return (self.RING + max(self.NS * self.SLOT, self.RED) + 127) // 128 * 128
  @property
  def SLOT(self): return (self.XST + self.WST + 1023) // 1024 * 1024
  @property
  def FULL(self): return 0
  @property
  def EMPTY(self): return 8 * self.NS
  @property
  def ZERO(self): return 512
  @property
  def RING(self): return 1024
  @property
  def RED(self): return self.NW * self.NTL * self.NT * 512
  @property
  def RECV(self):
    return self.XREG + self.MBX * self.XP if self.XO else self.RING + max(self.NS * self.SLOT, self.RED)
  @property
  def SMEM(self): return (self.RECV + (self.CL * self.R * self.MP * 4 if self.CL > 1 else 0) + 1024
                          + ((self.NW * self.R * 4 + 127) // 128 * 128 if self.ER else 0))
  @property
  def CRB(self): return self.RING + max(self.NS * self.SLOT, self.RED)
  @property
  def THREADS(self): return 32 * (self.NC + 1)
  @property
  def name(self):
    t = "".join(f"{k}{p}" for k, p in self.TILES)
    return (f"s12_{t}_W{self.NW}x{self.WT}_S{self.NS}_N{self.NT}_K{self.K}_{self.OUT}_R{self.ROT}_E{self.EPS}"
            f"_C{self.CL}{'A' if self.STA else ''}_E{self.EA}{'_F' if self.FMA else ''}_B{self.MB}_X{self.X3}{'O' if self.XO else ''}_D{self.DBG}_T{self.TS}"
            + ("_O" if self.PRO else "") + ("_A" if self.WADDR else "") + ("_R" if self.ER else "") + ("_L" if self.LR else "")
            + (f"_K{self.KVW}p{self.KVP}{'x' if self.KVX else ''}" if self.KVW else ""))
def jp_gen(c: JCfg, pdl_stages: int = 2) -> str:
  assert not c.XO and not c.FMA and c.DBG == 0
  assert c.K % c.KS == 0 and c.NC % 4 == 0 and c.EPS % 4 == 0 and 16 * c.NS <= 512 and c.S % c.CL == 0
  assert c.NTL % c.WT == 0
  assert not c.XO or c.NT == 1
  assert not c.FMA or (c.NT == 1 and c.MBX == 1 and not c.XO)
  L, regs = [], {}
  def r(ty, *names):
    for n in names:
      regs[n] = ty
  def e(s):
    L.append("\t" + s)
  def lab(s):
    L.append(s + ":")
  NW, NS, NT, K, N, MP, NC = c.NW, c.NS, c.NT, c.K, c.N, c.MP, c.NC
  XFULL = 528
  RBAR = 536
  TPW = c.NTL // c.WT
  def stamp(slot, pred=None):
    if not c.TS:
      return
    r(".b64", "%tsv", "%tsa")
    r(".b32", "%tsi")
    e("mov.u64 %tsv, %clock64;" if c.TS == 2 else "mov.u64 %tsv, %globaltimer;")
    e("mov.u32 %tsi, %ctaid.x;")
    e("mad.wide.u32 %tsa, %tsi, 64, %gdbg;")
    e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * slot}], %tsv;")
    if c.TS == 3 and slot in (0, 4):
      e("mov.u64 %tsv, %clock64;")
      e(f"{'@' + pred + ' ' if pred else ''}st.global.u64 [%tsa+{8 * (5 if slot == 0 else 6)}], %tsv;")
  r(".b32", "%tx", "%warp", "%lane", "%cta", "%sb", "%m", "%bhc", "%rot", "%sraw", "%crank", "%zz")
  r(".b64", "%gw", "%gy", "%gtm", "%gdbg", "%gx")
  r(".pred", "%pp")
  e("mov.u32 %tx, %tid.x;")
  e("shr.u32 %warp, %tx, 5;")
  e("and.b32 %lane, %tx, 31;")
  if c.CL > 1:
    e("mov.u32 %cta, %clusterid.x;")
    e("mov.u32 %crank, %cluster_ctarank;")
  else:
    e("mov.u32 %cta, %ctaid.x;")
    e("mov.u32 %crank, 0;")
  e("mov.u32 %sraw, smem;")
  e("add.u32 %sb, %sraw, 1023;")
  e("and.b32 %sb, %sb, -1024;")
  if c.WADDR:
    e(f"mov.u64 %gw, {c.WADDR};")
  else:
    e("ld.param.u64 %gw, [p_w];")
    e("cvta.to.global.u64 %gw, %gw;")
  e("ld.param.u64 %gy, [p_y];")
  e("cvta.to.global.u64 %gy, %gy;")
  e("ld.param.u64 %gdbg, [p_dbg];")
  e("ld.param.u64 %gx, [p_x];")
  e("cvta.to.global.u64 %gx, %gx;")
  e("ld.param.u32 %m, [p_m];")
  e("ld.param.u32 %bhc, [p_bhc];")
  e("mov.b64 %gtm, p_xmap;")
  e("cvta.param.u64 %gtm, %gtm;")
  e(f"mul.lo.u32 %rot, %cta, {c.ROT};")
  e(f"rem.u32 %rot, %rot, {c.SZ};")
  if c.TS:
    r(".pred", "%pt0")
    e("setp.eq.u32 %pt0, %tx, 0;")
    stamp(0, "%pt0")
  P0E = min(pdl_stages, NS, c.SZ) if c.PRO else 0
  if c.PRO:
    assert c.CL == 1 and c.ROT == 0 and c.DBG == 0
    r(".b32", "%ez")
    r(".b64", "%eaddr")
    e("setp.ne.u32 %pp, %tx, 0;")
    e("@%pp bra EARLY_DONE;")
    for s_ in range(P0E):
      e(f"mbarrier.init.shared::cta.b64 [%sb+{c.FULL + 8 * s_}], 1;")
    e("fence.mbarrier_init.release.cluster;")
    e("fence.proxy.async.shared::cta;")
    for s_ in range(P0E):
      e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{c.FULL + 8 * s_}], {c.WST + c.XST};")
      e(f"mad.lo.u32 %ez, %cta, {c.S}, {s_};")
      e("cvt.u64.u32 %eaddr, %ez;")
      e(f"mul.lo.u64 %eaddr, %eaddr, {c.WST};")
      e("add.u64 %eaddr, %gw, %eaddr;")
      e(f"add.u32 %ez, %sb, {c.RING + s_ * c.SLOT + c.XST};")
      e(f"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%ez], [%eaddr], {c.WST}, [%sb+{c.FULL + 8 * s_}];")
    lab("EARLY_DONE")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra INIT_DONE;")
  for s in range(NS):
    if s >= P0E:
      e(f"mbarrier.init.shared::cta.b64 [%sb+{c.FULL + 8 * s}], 1;")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{c.EMPTY + 8 * s}], {NC if c.EA else NC * 32};")
  if c.XO:
    e(f"mbarrier.init.shared::cta.b64 [%sb+{XFULL}], 1;")
  if c.STA and c.CL > 1:
    e(f"mbarrier.init.shared::cta.b64 [%sb+{RBAR}], 1;")
  e("mov.u32 %zz, 0;")
  e(f"st.shared.v4.u32 [%sb+{c.ZERO}], {{%zz, %zz, %zz, %zz}};")
  e("fence.mbarrier_init.release.cluster;")
  e("fence.proxy.async.shared::cta;")
  lab("INIT_DONE")
  e("bar.sync 0;")
  if c.CL > 1:
    e("barrier.cluster.arrive.relaxed.aligned;")
  e("setp.ne.u32 %pp, %warp, 0;")
  e("@%pp bra CONSUMER;")
  r(".b32", "%pt", "%pslot", "%pph", "%ptt", "%pbytes", "%pfull", "%pdst", "%psz", "%pslotb", "%pc0", "%pc1")
  r(".b64", "%psrc")
  r(".pred", "%pw0", "%plx", "%pwait", "%pwrap", "%plast")
  e("setp.eq.u32 %pw0, %lane, 0;")
  e(f"setp.lt.u32 %plx, %lane, {NW};")
  e("@%pw0 prefetch.tensormap [%gtm];")
  if c.KVW:
    KTPC = c.KVW // (c.N // c.R)
    assert c.CL == 1 and not c.XO and c.SZ > NS and NS <= (c.KVP or c.SZ // 2) < c.SZ
    assert KTPC * (c.N // c.R) == c.KVW and KTPC <= 16
    r(".b32", "%kseq", "%ktok", "%kpos", "%kpg")
    r(".b64", "%kqa", "%kpa", "%koff", "%kba", "%kbb")
    r(".pred", "%kval", "%kv2", "%kfp", "%kisk")
    e("ld.param.u64 %kqa, [p_kseq];")
    e("cvta.to.global.u64 %kqa, %kqa;")
    e("ld.global.u32 %kseq, [%kqa];")
    e("mov.u32 %kpg, 0;")
    e("setp.ne.u32 %kval, %lane, %lane;")
  wb = 0 if c.DBG == 4 else c.WST
  xb = 0 if c.DBG == 3 else c.XST
  if c.XO:
    xb = 0
    r(".b32", "%pxb", "%pxd")
    r(".b64", "%pxs")
    r(".pred", "%pxl")
    e(f"mul.lo.u32 %pxb, %m, {2 * c.KC};")
    e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{XFULL}], %pxb;")
    e("bar.warp.sync -1;")
    e("setp.lt.u32 %pxl, %lane, %m;")
    e(f"mad.lo.u32 %pxd, %lane, {c.XP}, %sb;")
    e(f"add.u32 %pxd, %pxd, {c.XREG};")
    e(f"mul.wide.u32 %pxs, %lane, {2 * K};")
    e("add.u64 %pxs, %gx, %pxs;")
    r(".b64", "%pxk")
    e(f"mul.wide.u32 %pxk, %crank, {2 * c.KC};")
    e("add.u64 %pxs, %pxs, %pxk;")
    e(f"@%pxl cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pxd], [%pxs], {2 * c.KC}, [%sb+{XFULL}];")
  e(f"mov.u32 %pbytes, {wb + xb};")
  P0 = min(pdl_stages, NS, c.SZ)
  def stage_tt(st_):
    e(f"add.u32 %ptt, %rot, {st_};")
    e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
    e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
    e(f"mad.lo.u32 %ptt, %crank, {c.SZ}, %ptt;")
  for st_ in range(P0 if not c.PRO else 0):
    e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{c.FULL + 8 * st_}], %pbytes;")
    stage_tt(st_)
    e(f"mad.lo.u32 %psz, %cta, {c.S}, %ptt;")
    e("cvt.u64.u32 %psrc, %psz;")
    e(f"mul.lo.u64 %psrc, %psrc, {c.WST};")
    e("add.u64 %psrc, %gw, %psrc;")
    e(f"add.u32 %pdst, %sb, {c.RING + st_ * c.SLOT + c.XST};")
    e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], {c.WST}, [%sb+{c.FULL + 8 * st_}];")
  e("bar.warp.sync -1;")
  if pdl_stages:
    e("griddepcontrol.wait;")
    e("griddepcontrol.launch_dependents;")
  for st_ in range(P0):
    stage_tt(st_)
    e(f"add.u32 %pslotb, %sb, {c.RING + st_ * c.SLOT};")
    e(f"add.u32 %pfull, %sb, {c.FULL + 8 * st_};")
    if c.X3:
      r(".b32", "%pc2")
      e("mov.u32 %pc0, 0;")
      e("mov.u32 %pc1, 0;")
      e(f"mul.lo.u32 %pc2, %ptt, {NW};")
      e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%pslotb], [%gtm, {%pc0, %pc1, %pc2}], [%pfull];")
    else:
      e(f"mad.lo.u32 %pdst, %lane, {c.XBOX}, %pslotb;")
      e(f"mul.lo.u32 %pc0, %ptt, {c.KS};")
      e(f"mad.lo.u32 %pc0, %lane, {KW}, %pc0;")
      e("mov.u32 %pc1, 0;")
      e("@%plx cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%pdst], [%gtm, {%pc0, %pc1}], [%pfull];")
  e(f"mov.u32 %pt, {P0};")
  e(f"mov.u32 %pslot, {P0 % NS};")
  e(f"mov.u32 %pph, {1 if P0 < NS else 0};")
  e(f"setp.ge.u32 %plast, %pt, {c.SZ};")
  e("@%plast bra P_END;")
  lab("P_LOOP")
  if c.KVW:
    e(f"setp.ne.u32 %kfp, %pt, {c.KVP or c.SZ // 2};")
    e("@%kfp bra KV_PT_DONE;")
    e("and.b32 %ktok, %lane, 15;")
    e(f"sub.s32 %kpos, %kseq, {c.KVW};")
    e(f"mad.lo.s32 %kpos, %cta, {KTPC}, %kpos;")
    e("add.s32 %kpos, %kpos, %ktok;")
    e("setp.ge.s32 %kval, %kpos, 0;")
    e(f"setp.lt.u32 %kv2, %ktok, {KTPC};")
    e("and.pred %kval, %kval, %kv2;")
    e("ld.param.u64 %kpa, [p_kpt];")
    e("cvta.to.global.u64 %kpa, %kpa;")
    e("mul.wide.s32 %koff, %kpos, 4;")
    e("add.u64 %kpa, %kpa, %koff;")
    e("@%kval ld.global.u32 %kpg, [%kpa];")
    lab("KV_PT_DONE")
  e("mad.lo.u32 %pfull, %pslot, 8, %sb;")
  lab("P_WAIT")
  e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{c.EMPTY}], %pph;")
  e("@!%pwait bra P_WAIT;")
  e("@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], %pbytes;")
  e("bar.warp.sync -1;")
  e("add.u32 %ptt, %pt, %rot;")
  e(f"setp.ge.u32 %pwrap, %ptt, {c.SZ};")
  e(f"@%pwrap sub.u32 %ptt, %ptt, {c.SZ};")
  e(f"mad.lo.u32 %ptt, %crank, {c.SZ}, %ptt;")
  e(f"mad.lo.u32 %pslotb, %pslot, {c.SLOT}, %sb;")
  e(f"add.u32 %pslotb, %pslotb, {c.RING};")
  e(f"mad.lo.u32 %psz, %cta, {c.S}, %ptt;")
  e("cvt.u64.u32 %psrc, %psz;")
  e(f"mul.lo.u64 %psrc, %psrc, {c.WST};")
  e("add.u64 %psrc, %gw, %psrc;")
  e(f"add.u32 %pdst, %pslotb, {c.XST};")
  if c.DBG != 4:
    e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], {c.WST}, [%pfull];")
  if c.XO:
    pass
  elif c.DBG != 3 and c.X3:
    r(".b32", "%pc2")
    e("mov.u32 %pc0, 0;")
    e("mov.u32 %pc1, 0;")
    e(f"mul.lo.u32 %pc2, %ptt, {NW};")
    e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%pslotb], [%gtm, {%pc0, %pc1, %pc2}], [%pfull];")
  elif c.DBG != 3:
    e(f"mad.lo.u32 %pdst, %lane, {c.XBOX}, %pslotb;")
    e(f"mul.lo.u32 %pc0, %ptt, {c.KS};")
    e(f"mad.lo.u32 %pc0, %lane, {KW}, %pc0;")
    e("mov.u32 %pc1, 0;")
    e("@%plx cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      "[%pdst], [%gtm, {%pc0, %pc1}], [%pfull];")
  e("add.u32 %pt, %pt, 1;")
  e("add.u32 %pslot, %pslot, 1;")
  e(f"setp.eq.u32 %pwrap, %pslot, {NS};")
  e("@%pwrap mov.u32 %pslot, 0;")
  e("@%pwrap xor.b32 %pph, %pph, 1;")
  e(f"setp.lt.u32 %plast, %pt, {c.SZ};")
  e("@%plast bra P_LOOP;")
  lab("P_END")
  if c.KVW:
    lslot, lpar = (c.SZ - 1) % NS, ((c.SZ - 1) // NS) & 1
    lab("KV_LW")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%sb+{c.FULL + 8 * lslot}], {lpar};")
    e("@!%pwait bra KV_LW;")
    e("setp.lt.u32 %kisk, %lane, 16;")
    e("ld.param.u64 %kba, [p_kkc];")
    e("ld.param.u64 %kbb, [p_kvc];")
    e("selp.b64 %kba, %kba, %kbb, %kisk;")
    e("cvta.to.global.u64 %kba, %kba;")
    e("mul.wide.s32 %koff, %kpg, 128;")
    e("add.u64 %kba, %kba, %koff;")
    e("@%kval cp.async.bulk.prefetch.L2.global [%kba], 128;")
    if c.KVX:
      r(".b64", "%kxa")
      r(".pred", "%kxp")
      r(".b32", "%kxl")
      e("setp.ne.u32 %kxp, %cta, 0;")
      e("@%kxp bra KV_X_DONE;")
      e("setp.ge.u32 %kxp, %lane, 8;")
      e("@%kxp bra KV_X_DONE;")
      e("ld.param.u64 %kxa, [p_kif];")
      e("setp.eq.u32 %kxp, %lane, 4;")
      e("@%kxp ld.param.u64 %kxa, [p_kks];")
      e("setp.eq.u32 %kxp, %lane, 5;")
      e("@%kxp ld.param.u64 %kxa, [p_kvs];")
      e("setp.ge.u32 %kxp, %lane, 6;")
      e("@%kxp ld.param.u64 %kxa, [p_kcl];")
      e("cvta.to.global.u64 %kxa, %kxa;")
      e("and.b32 %kxl, %lane, 3;")
      e("setp.ge.u32 %kxp, %lane, 6;")
      e("@%kxp and.b32 %kxl, %lane, 1;")
      e("setp.eq.u32 %kxp, %lane, 4;")
      e("@%kxp mov.u32 %kxl, 0;")
      e("setp.eq.u32 %kxp, %lane, 5;")
      e("@%kxp mov.u32 %kxl, 0;")
      e("mul.wide.u32 %koff, %kxl, 32;")
      e("add.u64 %kxa, %kxa, %koff;")
      e("prefetch.global.L2 [%kxa];")
      lab("KV_X_DONE")
  if c.CL > 1:
    e("bra.uni CL_EPI;")
  else:
    e("exit;")
  lab("CONSUMER")
  r(".b32", "%w", "%wall", "%wt", "%ct", "%cslot", "%cph", "%cfull", "%cbase", "%cwl", "%cwl8", "%q", "%tok",
    "%xcol0", "%xcol1", "%h0", "%h1", "%t0", "%t1", "%a0", "%a1", "%a2", "%a3", "%xa", "%rr7", "%cwb", "%cwb8",
    "%g", "%tq", "%xbox", "%eo0", "%skey", "%wmb", "%zaddr")
  r(".pred", "%pcw", "%pcwrap", "%pclast")
  r(".f32", "%wd0", "%wd1")
  for i in range(12):
    r(".b32", f"%v{i}")
  for nt in range(NT):
    r(".b32", f"%xro{nt}")
    for st in range(4):
      r(".b32", f"%b{nt}_{st}_0", f"%b{nt}_{st}_1")
  plist = sorted({p for k, p in c.TILES if k != "F"})
  for p in plist:
    r(".pred", f"%pl{p}")
  e("sub.u32 %wall, %warp, 1;")
  e(f"div.u32 %w, %wall, {c.WT};")
  e(f"rem.u32 %wt, %wall, {c.WT};")
  for p in plist:
    e(f"setp.lt.u32 %pl{p}, %lane, {4 * p};")
  e("shr.u32 %g, %lane, 2;")
  e("and.b32 %tq, %lane, 3;")
  e("and.b32 %t0, %bhc, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd0, %t0;")
  e("shr.u32 %t0, %bhc, 16;")
  e("and.b32 %t0, %t0, 255;")
  e("shl.b32 %t0, %t0, 24;")
  e("mov.b32 %wd1, %t0;")
  e("shr.u32 %q, %lane, 3;")
  e("and.b32 %t0, %q, 1;")
  e("shr.u32 %t1, %q, 1;")
  e("and.b32 %rr7, %lane, 7;")
  e(f"mul.lo.u32 %wmb, %w, {c.MBX};")
  e("add.u32 %skey, %wmb, %rr7;")
  e("and.b32 %skey, %skey, 7;")
  if c.XO:
    r(".b32", "%xso", "%xeb")
    r(".pred", "%pzx0", "%pxw")
    e(f"mul.lo.u32 %xro0, %rr7, {c.XP};")
    e("setp.ge.u32 %pzx0, %rr7, %m;")
    for h in range(2):
      e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
      e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
      e(f"mad.lo.u32 %xcol{h}, %w, 128, %xcol{h};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %xro0;")
      e(f"add.u32 %xcol{h}, %xcol{h}, {c.XREG};")
      e(f"add.u32 %xcol{h}, %xcol{h}, %sb;")
    e(f"mul.lo.u32 %xso, %rot, {NW * 128};")
    e(f"mul.lo.u32 %xeb, %tq, {2 * c.XP};")
    e(f"mad.lo.u32 %xeb, %w, 128, %xeb;")
    e(f"add.u32 %xeb, %xeb, {c.XREG};")
    e("add.u32 %xeb, %xeb, %sb;")
  for h in range(2 if not c.XO else 0):
    e(f"mad.lo.u32 %xcol{h}, %t1, 2, {4 * h};")
    e(f"add.u32 %xcol{h}, %xcol{h}, %t0;")
    e(f"xor.b32 %xcol{h}, %xcol{h}, %skey;")
    e(f"shl.b32 %xcol{h}, %xcol{h}, 4;")
    e(f"mad.lo.u32 %xcol{h}, %w, {c.XBOX}, %xcol{h};")
  for nt in range(NT if not c.XO else 0):
    e(f"add.u32 %tok, %rr7, {8 * nt};")
    e(f"mul.lo.u32 %xro{nt}, %tok, 128;")
    if c.MBX < 8 * (nt + 1):
      r(".pred", f"%pzx{nt}")
      e(f"setp.ge.u32 %pzx{nt}, %tok, {c.MBX};")
  e(f"add.u32 %zaddr, %sb, {c.ZERO};")
  e(f"mul.lo.u32 %xbox, %w, {c.XBOX};")
  e("shl.b32 %t0, %tq, 8;")
  e("add.u32 %xbox, %xbox, %t0;")
  e(f"mul.lo.u32 %cwl, %w, {c.WSTW};")
  e("mad.lo.u32 %cwl8, %lane, 8, %cwl;")
  e("add.u32 %eo0, %cwl, " + str(c.XST + c.TBY) + ";")
  e("mad.lo.u32 %cwl, %lane, 16, %cwl;")
  if c.FMA:
    for cc in range(8):
      r(".b32", f"%xf{cc}")
      e("and.b32 %t1, %w, 7;")
      e(f"xor.b32 %t1, %t1, {cc};")
      e("shl.b32 %t1, %t1, 4;")
      e(f"mad.lo.u32 %t1, %w, {c.XBOX}, %t1;")
      e(f"mad.lo.u32 %xf{cc}, %tq, 4, %t1;")
  if c.XO:
    lab("XO_WAIT")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%sb+{XFULL}], 0;")
    e("@!%pcw bra XO_WAIT;")
  if c.WT > 1:
    for gidx in range(1, c.WT):
      e(f"setp.eq.u32 %pp, %wt, {gidx};")
      e(f"@%pp bra GROUP{gidx};")
  def hb(dst, nn, high):
    if high:
      e(f"shr.u32 %t0, {nn}, 4;")
      e("and.b32 %t0, %t0, 0x07070707;")
      e(f"and.b32 %t1, {nn}, 0x80808080;")
    else:
      e(f"and.b32 %t0, {nn}, 0x07070707;")
      e(f"shl.b32 %t1, {nn}, 4;")
      e("and.b32 %t1, %t1, 0x80808080;")
    e("or.b32 %t0, %t0, %t1;")
    e(f"add.u32 {dst}, %t0, %bhc;")
  def mma(j, s):
    if c.FMA:
      kind = c.TILES[j][0]
      xa0, xa1, xb0, xb1 = (f"%xk{4 * s + i}" for i in range(4))
      pairs = [("%a0", 0, xa0, xa1), ("%a2", 0, xb0, xb1)]
      if kind != "H":
        pairs += [("%a1", 2, xa0, xa1), ("%a3", 2, xb0, xb1)]
      for a_, q, xlo, xhi in pairs:
        e(f"shl.b32 %fw0, {a_}, 16;")
        e(f"and.b32 %fw1, {a_}, 0xffff0000;")
        e(f"fma.rn.f32 %acc{j}_0_{q}, %fw0, {xlo}, %acc{j}_0_{q};")
        e(f"fma.rn.f32 %acc{j}_0_{q}, %fw1, {xhi}, %acc{j}_0_{q};")
      return
    if c.DBG == 6:
      r(".b32", "%dmy")
      for a_ in ("%a0", "%a1", "%a2", "%a3"):
        e(f"xor.b32 %dmy, %dmy, {a_};")
      return
    for nt in range(NT):
      acc = ", ".join(f"%acc{j}_{nt}_{q}" for q in range(4))
      e(f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{acc}}}, {{%a0, %a1, %a2, %a3}}, "
        f"{{%b{nt}_{s}_0, %b{nt}_{s}_1}}, {{{acc}}};")
  offs, o = [], c.XST
  for kind, p in c.TILES:
    offs.append(o)
    o += tile_bytes(kind, p)
  TNT = c.NTL * NT
  for gidx in range(c.WT):
    sfx = f"_{gidx}"
    mine = list(range(gidx * TPW, (gidx + 1) * TPW))
    if gidx:
      lab(f"GROUP{gidx}")
    for j in mine:
      for nt in range(NT):
        for q in range(4):
          r(".f32", f"%acc{j}_{nt}_{q}")
          e(f"mov.f32 %acc{j}_{nt}_{q}, 0f00000000;")
    if c.DBG == 6:
      r(".b32", "%dmy")
      e("mov.u32 %dmy, 0;")
    e("mov.u32 %ct, 0;")
    e("mov.u32 %cslot, 0;")
    e("mov.u32 %cph, 0;")
    lab("C_LOOP" + sfx)
    e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
    if c.TS and gidx == 0:
      r(".pred", "%pt1")
      e("setp.eq.u32 %pt1, %ct, 0;")
      e("setp.eq.and.u32 %pt1, %tx, 32, %pt1;")
    lab("C_WAIT" + sfx)
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull+{c.FULL}], %cph;")
    e(f"@!%pcw bra C_WAIT{sfx};")
    if c.TS and gidx == 0:
      stamp(1, "%pt1")
    e(f"mad.lo.u32 %cbase, %cslot, {c.SLOT}, %sb;")
    e(f"add.u32 %cbase, %cbase, {c.RING};")
    if c.FMA and c.DBG in (0, 1, 5):
      r(".b32", "%fw0", "%fw1", "%xw")
      for cc in range(8):
        r(".b32", f"%xk{2 * cc}", f"%xk{2 * cc + 1}")
        e(f"add.u32 %t0, %cbase, %xf{cc};")
        e("ld.shared.b32 %xw, [%t0];")
        e(f"shl.b32 %xk{2 * cc}, %xw, 16;")
        e(f"and.b32 %xk{2 * cc + 1}, %xw, 0xffff0000;")
    if c.DBG in (0, 1, 5, 6) and not c.FMA:
      for nt in range(NT):
        for h in range(2):
          if c.XO:
            e(f"add.u32 %xa, %xcol{h}, %xso;")
            e("selp.b32 %xa, %zaddr, %xa, %pzx0;")
          else:
            e(f"add.u32 %xa, %cbase, %xro{nt};")
            e(f"add.u32 %xa, %xa, %xcol{h};")
          if c.MBX < 8 * (nt + 1) and not c.XO:
            e(f"selp.b32 %xa, %zaddr, %xa, %pzx{nt};")
          e(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b{nt}_{2*h}_0, %b{nt}_{2*h}_1, "
            f"%b{nt}_{2*h+1}_0, %b{nt}_{2*h+1}_1}}, [%xa];")
    e("add.u32 %cwb, %cbase, %cwl;")
    e("add.u32 %cwb8, %cbase, %cwl8;")
    esc = c.DBG in (0, 1)
    if esc:
      for i in range(c.EPS):
        r(".b32", f"%en{i}")
      e("add.u32 %t0, %cbase, %eo0;")
      for i in range(0, c.EPS, 4):
        e(f"ld.shared.v4.u32 {{%en{i}, %en{i+1}, %en{i+2}, %en{i+3}}}, [%t0+{4 * i}];")
    for j in (mine if c.DBG in (0, 1, 5, 6) else ()):
      kind, p = c.TILES[j]
      off = offs[j]
      if kind in ("F", "RT"):
        nl = 32 if kind == "F" else 4 * p
        pr = "" if kind == "F" else f"@%pl{p} "
        e(f"{pr}ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
        e(f"{pr}ld.shared.v4.b32 {{%v4, %v5, %v6, %v7}}, [%cwb+{off + nl * 16}];")
        e(f"{pr}ld.shared.v4.b32 {{%v8, %v9, %v10, %v11}}, [%cwb+{off + 2 * nl * 16}];")
        lows = [("%v0", "%v1"), ("%v2", "%v3"), ("%v4", "%v5"), ("%v6", "%v7")]
        for s in range(4):
          nn = f"%v{8 + s}"
          l01, l23 = lows[s]
          hb("%h0", nn, False)
          hb("%h1", nn, True)
          e(f"prmt.b32 %a0, {l01}, %h0, 0x5140;")
          e(f"prmt.b32 %a1, {l01}, %h0, 0x7362;")
          e(f"prmt.b32 %a2, {l23}, %h1, 0x5140;")
          e(f"prmt.b32 %a3, {l23}, %h1, 0x7362;")
          if kind == "RT":
            for a in ("%a0", "%a1", "%a2", "%a3"):
              e(f"selp.b32 {a}, {a}, 0, %pl{p};")
          mma(j, s)
      else:
        e(f"@%pl{p} ld.shared.v4.b32 {{%v0, %v1, %v2, %v3}}, [%cwb+{off}];")
        e(f"@%pl{p} ld.shared.v2.b32 {{%v8, %v9}}, [%cwb8+{off + 64 * p}];")
        for s in range(4):
          hb("%h0", f"%v{8 + s // 2}", s % 2 == 1)
          e(f"prmt.b32 %a0, %v{s}, %h0, 0x5140;")
          e(f"prmt.b32 %a2, %v{s}, %h0, 0x7362;")
          e(f"selp.b32 %a0, %a0, 0, %pl{p};")
          e(f"selp.b32 %a2, %a2, 0, %pl{p};")
          e("mov.u32 %a1, 0;")
          e("mov.u32 %a3, 0;")
          mma(j, s)
    if esc:
      r(".b32", "%ee", "%ej", "%eh", "%eg", "%ekc", "%ech", "%eke", "%ea0", "%ea1", "%ewt")
      r(".b16", "%ex0", "%ex1")
      r(".f32", "%fx0", "%fx1", "%fdel", "%fwd")
      r(".pred", "%pnone", "%pg", "%pjh", "%ppl")
      done = f"ESKIP{sfx}"
      e("setp.eq.u32 %pnone, %en0, -1;")
      e(f"@%pnone bra {done};")
      for i in range(c.EPS):
        e(f"mov.u32 %ee, %en{i};")
        e("setp.eq.u32 %pnone, %ee, -1;")
        e(f"@%pnone bra {done};")
        e("and.b32 %ej, %ee, 7;")
        e("bfe.u32 %eh, %ee, 3, 1;")
        e("bfe.u32 %eg, %ee, 4, 3;")
        e("bfe.u32 %ekc, %ee, 7, 6;")
        e("bfe.u32 %t1, %ee, 13, 1;")
        e("setp.ne.u32 %ppl, %t1, 0;")
        e("and.b32 %ewt, %ee, -65536;")
        e("mov.b32 %fdel, %ewt;")
        e("selp.f32 %fwd, %wd1, %wd0, %ppl;")
        e("sub.f32 %fdel, %fdel, %fwd;")
        e("setp.eq.u32 %pg, %eg, %g;")
        e("shr.u32 %ech, %ekc, 3;")
        e("and.b32 %eke, %ekc, 7;")
        e("shl.b32 %eke, %eke, 1;")
        if c.XO:
          e("shl.b32 %ea0, %ech, 4;")
          e("add.u32 %ea0, %ea0, %eke;")
          e("add.u32 %ea0, %ea0, %xeb;")
          e("add.u32 %ea0, %ea0, %xso;")
          e(f"add.u32 %ea1, %ea0, {c.XP};")
        if not c.XO:
          e("shl.b32 %t1, %tq, 1;")
          e("add.u32 %t1, %t1, %wmb;")
          e("and.b32 %t1, %t1, 7;")
          e("xor.b32 %ea0, %ech, %t1;")
          e("shl.b32 %ea0, %ea0, 4;")
          e("add.u32 %ea0, %ea0, %eke;")
          e("shl.b32 %t1, %tq, 1;")
          e("add.u32 %t1, %t1, 1;")
          e("add.u32 %t1, %t1, %wmb;")
          e("and.b32 %t1, %t1, 7;")
          e("xor.b32 %ea1, %ech, %t1;")
          e("shl.b32 %ea1, %ea1, 4;")
          e("add.u32 %ea1, %ea1, %eke;")
          e("add.u32 %ea1, %ea1, 128;")
          e("add.u32 %t1, %cbase, %xbox;")
          e("add.u32 %ea0, %ea0, %t1;")
          e("add.u32 %ea1, %ea1, %t1;")
        for nt in range(NT):
          if c.MBX < 8 * nt + 1:
            continue
          if c.XO:
            r(".pred", "%pmb0", "%pmb1")
            e("shl.b32 %t1, %tq, 1;")
            e("setp.lt.u32 %pmb0, %t1, %m;")
            e("add.u32 %t1, %t1, 1;")
            e("setp.lt.u32 %pmb1, %t1, %m;")
            e("mov.u16 %ex0, 0;")
            e("mov.u16 %ex1, 0;")
            e("@%pmb0 ld.shared.u16 %ex0, [%ea0];")
            e("@%pmb1 ld.shared.u16 %ex1, [%ea1];")
          else:
            e(f"ld.shared.u16 %ex0, [%ea0+{nt * 1024}];")
            e(f"ld.shared.u16 %ex1, [%ea1+{nt * 1024}];")
          e("cvt.u32.u16 %t1, %ex0;")
          e("shl.b32 %t1, %t1, 16;")
          e("mov.b32 %fx0, %t1;")
          e("cvt.u32.u16 %t1, %ex1;")
          e("shl.b32 %t1, %t1, 16;")
          e("mov.b32 %fx1, %t1;")
          if c.MBX < 8 and not c.XO:
            r(".pred", "%pmb0", "%pmb1")
            e("shl.b32 %t1, %tq, 1;")
            e(f"setp.lt.u32 %pmb0, %t1, {c.MBX};")
            e("add.u32 %t1, %t1, 1;")
            e(f"setp.lt.u32 %pmb1, %t1, {c.MBX};")
            e("selp.f32 %fx0, %fx0, 0f00000000, %pmb0;")
            e("selp.f32 %fx1, %fx1, 0f00000000, %pmb1;")
          e("mul.f32 %fx0, %fdel, %fx0;")
          e("mul.f32 %fx1, %fdel, %fx1;")
          for jj in mine:
            for hh in range(2):
              if c.TILES[jj][0] == "H" and hh == 1:
                continue
              e(f"setp.eq.u32 %pjh, %ej, {jj};")
              e(f"setp.eq.and.u32 %pjh, %eh, {hh}, %pjh;")
              e("and.pred %pjh, %pjh, %pg;")
              e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh}, %acc{jj}_{nt}_{2 * hh}, %fx0;")
              e(f"@%pjh add.f32 %acc{jj}_{nt}_{2 * hh + 1}, %acc{jj}_{nt}_{2 * hh + 1}, %fx1;")
      lab(done)
    e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
    if c.LR:
      r(".pred", "%plr")
      e(f"setp.ge.u32 %plr, %ct, {c.SZ - NS};")
      e(f"@%plr bra REL_SKIP{sfx};")
    if c.EA:
      r(".pred", "%pl0")
      e("setp.eq.u32 %pl0, %lane, 0;")
      e("bar.warp.sync -1;")
      if c.EA == 1:
        e("@%pl0 fence.proxy.async.shared::cta;")
      e(f"@%pl0 mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
    else:
      e("fence.proxy.async.shared::cta;")
      e(f"mbarrier.arrive.shared::cta.b64 _, [%cfull+{c.EMPTY}];")
    if c.LR:
      lab(f"REL_SKIP{sfx}")
    if c.XO:
      e(f"add.u32 %xso, %xso, {NW * 128};")
      e(f"setp.ge.u32 %pxw, %xso, {c.SZ * NW * 128};")
      e(f"@%pxw sub.u32 %xso, %xso, {c.SZ * NW * 128};")
    e("add.u32 %ct, %ct, 1;")
    e("add.u32 %cslot, %cslot, 1;")
    e(f"setp.eq.u32 %pcwrap, %cslot, {NS};")
    e("@%pcwrap mov.u32 %cslot, 0;")
    e("@%pcwrap xor.b32 %cph, %cph, 1;")
    e(f"setp.lt.u32 %pclast, %ct, {c.SZ};")
    e(f"@%pclast bra C_LOOP{sfx};")
    if c.DBG == 6:
      r(".pred", "%pdm")
      r(".b64", "%gdm")
      e("setp.eq.u32 %pdm, %dmy, 0x7f7f1234;")
      e("@%pdm st.global.u32 [%gy], %dmy;")
    if c.FMA:
      r(".f32", "%fsh")
      for j in mine:
        for q in (0, 2):
          for d in (1, 2):
            e(f"shfl.sync.bfly.b32 %fsh, %acc{j}_0_{q}, {d}, 0x1f, -1;")
            e(f"add.f32 %acc{j}_0_{q}, %acc{j}_0_{q}, %fsh;")
    if c.TS and gidx == 0:
      r(".pred", "%pt2")
      e("setp.eq.u32 %pt2, %tx, 32;")
      stamp(2, "%pt2")
    if c.ER:
      assert NT == 1 and c.MBX == 1 and c.CL == 1 and c.WT == 1 and all(k in ("F", "H") for k, _ in c.TILES)
      r(".b32", "%erb", "%rci", "%rca", "%rcy")
      r(".pred", "%pq0", "%pqh", "%prc")
      r(".f32", "%rcs", "%rcv")
      r(".b16", "%rch")
      r(".b64", "%rcg")
      e("setp.eq.u32 %pq0, %tq, 0;")
      e(f"mad.lo.u32 %erb, %w, {c.R}, %g;")
      e("shl.b32 %erb, %erb, 2;")
      e("add.u32 %erb, %erb, %sb;")
      rb_ = 0
      for j, (kind, p) in enumerate(c.TILES):
        if kind == "F":
          e(f"@%pq0 st.shared.f32 [%erb+{c.CRB + 4 * rb_}], %acc{j}_0_0;")
          e(f"@%pq0 st.shared.f32 [%erb+{c.CRB + 4 * (rb_ + 8)}], %acc{j}_0_2;")
        else:
          e(f"setp.lt.u32 %pqh, %g, {p};")
          e("and.pred %pqh, %pqh, %pq0;")
          e(f"@%pqh st.shared.f32 [%erb+{c.CRB + 4 * rb_}], %acc{j}_0_0;")
        rb_ += tile_rows(kind, p)
      e(f"bar.sync 1, {NC * 32};")
      e("sub.u32 %rci, %tx, 32;")
      e(f"setp.ge.u32 %prc, %rci, {c.R};")
      e("@%prc bra ER_DONE;")
      e("shl.b32 %rca, %rci, 2;")
      e("add.u32 %rca, %rca, %sb;")
      e(f"ld.shared.f32 %rcs, [%rca+{c.CRB}];")
      for w_ in range(1, NW):
        e(f"ld.shared.f32 %rcv, [%rca+{c.CRB + 4 * c.R * w_}];")
        e("add.f32 %rcs, %rcs, %rcv;")
      e(f"mad.lo.u32 %rcy, %cta, {c.R}, %rci;")
      e("mul.wide.u32 %rcg, %rcy, 2;")
      e("add.u64 %rcg, %gy, %rcg;")
      e("cvt.rn.bf16.f32 %rch, %rcs;")
      e("st.global.b16 [%rcg], %rch;")
      lab("ER_DONE")
      e("ret;")
    e(f"bar.sync 1, {NC * 32};")
    r(".b32", "%rb")
    e(f"mul.lo.u32 %rb, %w, {TNT * 128};")
    e("add.u32 %rb, %rb, %lane;")
    e("mad.lo.u32 %rb, %rb, 4, %sb;")
    for j in mine:
      for nt in range(NT):
        for q in range(4):
          off_ = c.RING + ((j * NT + nt) * 128 + q * 32) * 4
          e(f"st.shared.f32 [%rb+{off_}], %acc{j}_{nt}_{q};")
    e("bra.uni EPI_START;")
  lab("EPI_START")
  e(f"bar.sync 1, {NC * 32};")
  r(".b32", "%ci", "%cgrp", "%cq", "%cl", "%cg", "%ctq", "%crow", "%ctok", "%caddr", "%cn0", "%cyo")
  r(".f32", "%cs", "%cv")
  r(".b16", "%ch")
  r(".b64", "%cyg")
  r(".pred", "%pst")
  if c.CL > 1:
    e("barrier.cluster.wait.aligned;")
  if c.CL > 1 and c.STA:
    r(".pred", "%prl")
    r(".b32", "%rbar")
    e("setp.eq.u32 %prl, %crank, 0;")
    e("setp.eq.and.u32 %prl, %tx, 32, %prl;")
    e(f"@%prl mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{RBAR}], {c.CL * c.R * MP * 4};")
    e(f"add.u32 %rbar, %sb, {RBAR};")
    e("mapa.shared::cluster.u32 %rbar, %rbar, 0;")
  if c.TS:
    r(".pred", "%pt3")
    e("setp.eq.u32 %pt3, %tx, 32;")
    stamp(3, "%pt3")
  e("sub.u32 %ci, %tx, 32;")
  e("shr.u32 %cgrp, %ci, 7;")
  e("shr.u32 %cq, %ci, 5;")
  e("and.b32 %cq, %cq, 3;")
  e("and.b32 %cl, %ci, 31;")
  e("shr.u32 %cg, %cl, 2;")
  e("and.b32 %ctq, %cl, 3;")
  e(f"mul.lo.u32 %cn0, %cta, {c.R};")
  per = NC // 4
  rb = 0
  k = 0
  for j, (kind, p) in enumerate(c.TILES):
    for nt in range(NT):
      pidx = j * NT + nt
      lbl = f"EPI{k}"
      k += 1
      e(f"setp.ne.u32 %pst, %cgrp, {pidx % per};")
      e(f"@%pst bra {lbl};")
      if kind != "F":
        e("setp.gt.u32 %pst, %cq, 1;")
        e(f"@%pst bra {lbl};")
        e(f"setp.ge.u32 %pst, %cg, {p};")
        e(f"@%pst bra {lbl};")
      e("mad.lo.u32 %caddr, %cq, 32, %cl;")
      e(f"add.u32 %caddr, %caddr, {pidx * 128};")
      e("mad.lo.u32 %caddr, %caddr, 4, %sb;")
      e(f"ld.shared.f32 %cs, [%caddr+{c.RING}];")
      for w in range(1, NW):
        e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512}];")
        e("add.f32 %cs, %cs, %cv;")
      if kind == "RT":
        for w in range(NW):
          e(f"ld.shared.f32 %cv, [%caddr+{c.RING + w * TNT * 512 + 256}];")
          e("add.f32 %cs, %cs, %cv;")
      if kind == "F":
        e("shr.u32 %crow, %cq, 1;")
        e("mad.lo.u32 %crow, %crow, 8, %cg;")
        e(f"add.u32 %crow, %crow, {rb};")
      else:
        e(f"add.u32 %crow, %cg, {rb};")
      e("and.b32 %ctok, %cq, 1;")
      e("mad.lo.u32 %ctok, %ctq, 2, %ctok;")
      e(f"add.u32 %ctok, %ctok, {8 * nt};")
      if not (c.CL > 1 and c.STA):
        e("setp.ge.u32 %pst, %ctok, %m;")
        e(f"@%pst bra {lbl};")
      if c.CL > 1:
        e(f"mad.lo.u32 %cyo, %crank, {c.R}, %crow;")
        e(f"mad.lo.u32 %cyo, %cyo, {MP}, %ctok;")
        e("mad.lo.u32 %cyo, %cyo, 4, %sb;")
        e(f"add.u32 %cyo, %cyo, {c.RECV};")
        e("mapa.shared::cluster.u32 %cyo, %cyo, 0;")
        if c.STA:
          e("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%cyo], %cs, [%rbar];")
        else:
          e("st.shared::cluster.f32 [%cyo], %cs;")
      else:
        e(f"mad.lo.u32 %cyo, %ctok, {N}, %cn0;")
        e("add.u32 %cyo, %cyo, %crow;")
        if c.OUT == "bf16":
          e("mul.wide.u32 %cyg, %cyo, 2;")
          e("add.u64 %cyg, %gy, %cyg;")
          e("cvt.rn.bf16.f32 %ch, %cs;")
          e("st.global.b16 [%cyg], %ch;")
        else:
          e("mul.wide.u32 %cyg, %cyo, 4;")
          e("add.u64 %cyg, %gy, %cyg;")
          e("st.global.f32 [%cyg], %cs;")
      lab(lbl)
    rb += tile_rows(kind, p)
  if c.CL > 1:
    if c.TS:
      r(".pred", "%pt5")
      e("setp.eq.u32 %pt5, %tx, 32;")
      stamp(5, "%pt5")
    if c.STA:
      r(".pred", "%prw")
      e("setp.ne.u32 %pp, %crank, 0;")
      e("@%pp bra CL_DONE;")
      lab("RB_WAIT")
      e(f"mbarrier.try_wait.parity.shared::cta.b64 %prw, [%sb+{RBAR}], 0;")
      e("@!%prw bra RB_WAIT;")
      e("bra.uni CL_RED;")
      lab("CL_EPI")
      e("barrier.cluster.wait.aligned;")
      e("exit;")
      lab("CL_RED")
    else:
      e("bra.uni CL_RED;")
      lab("CL_EPI")
      e("barrier.cluster.wait.aligned;")
      lab("CL_RED")
      e("barrier.cluster.arrive.release.aligned;")
      e("barrier.cluster.wait.acquire.aligned;")
    if c.TS:
      r(".pred", "%pt6")
      e("setp.eq.u32 %pt6, %tx, 32;")
      stamp(6, "%pt6")
    e("setp.ne.u32 %pp, %crank, 0;")
    e("@%pp bra CL_DONE;")
    r(".b32", "%fi", "%frow", "%ftok", "%fa")
    r(".f32", "%fs", "%fv")
    r(".b16", "%fh")
    r(".b64", "%fg")
    r(".pred", "%pf")
    e("sub.u32 %fi, %tx, 32;" if c.STA else "mov.u32 %fi, %tx;")
    lab("CL_LOOP")
    e(f"setp.ge.u32 %pf, %fi, {c.R * MP};")
    e("@%pf bra CL_DONE;")
    e(f"rem.u32 %ftok, %fi, {MP};")
    e(f"div.u32 %frow, %fi, {MP};")
    e("setp.lt.u32 %pf, %ftok, %m;")
    e("@!%pf bra CL_NEXT;")
    e("mad.lo.u32 %fa, %fi, 4, %sb;")
    e(f"ld.shared.f32 %fs, [%fa+{c.RECV}];")
    for z in range(1, c.CL):
      e(f"ld.shared.f32 %fv, [%fa+{c.RECV + z * c.R * MP * 4}];")
      e("add.f32 %fs, %fs, %fv;")
    e(f"mul.lo.u32 %fa, %cta, {c.R};")
    e("add.u32 %fa, %fa, %frow;")
    e(f"mad.lo.u32 %fa, %ftok, {N}, %fa;")
    if c.OUT == "bf16":
      e("mul.wide.u32 %fg, %fa, 2;")
      e("add.u64 %fg, %gy, %fg;")
      e("cvt.rn.bf16.f32 %fh, %fs;")
      e("st.global.b16 [%fg], %fh;")
    else:
      e("mul.wide.u32 %fg, %fa, 4;")
      e("add.u64 %fg, %gy, %fg;")
      e("st.global.f32 [%fg], %fs;")
    lab("CL_NEXT")
    e(f"add.u32 %fi, %fi, {NC * 32 if c.STA else c.THREADS};")
    e("bra.uni CL_LOOP;")
    lab("CL_DONE")
  if c.TS:
    r(".pred", "%pt4")
    e("setp.eq.u32 %pt4, %tx, 32;")
    stamp(4, "%pt4")
  e("ret;")
  head = [".version 8.1" if c.STA else ".version 8.0", ".target sm_90a", ".address_size 64", "",
          ".extern .shared .align 1024 .b8 smem[];", "",
          f".visible .entry {c.name}_pdl(",
          "\t.param .u64 p_w, .param .u64 p_y, .param .u64 p_dbg,",
          "\t.param .u32 p_m, .param .u32 p_bhc, .param .align 64 .b8 p_xmap[128], .param .u64 p_x"
          + (", .param .u64 p_kseq, .param .u64 p_kpt, .param .u64 p_kkc, .param .u64 p_kvc" if c.KVW else "")
          + (", .param .u64 p_kif, .param .u64 p_kks, .param .u64 p_kvs, .param .u64 p_kcl" if c.KVW and c.KVX else ""), ")",
          f".maxntid {c.THREADS}, 1, 1"] + ([f".reqnctapercluster {c.CL}, 1, 1"] if c.CL > 1 else []) + ["{"]
  decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
  return "\n".join(head + decl + L + ["}", ""])
def _jr_check(res, what):
  if res:
    msg = ctypes.c_char_p()
    _jr_cu().cuGetErrorString(res, ctypes.byref(msg))
    raise RuntimeError(f"j12 dense: {what} failed: CUDA driver error {res} ({(msg.value or b'').decode()})")
def _jr_xmap3(x, box_rows, nblk):
  m, k = x.shape
  buf = (ctypes.c_uint64 * 16)()
  gd = (ctypes.c_uint64 * 3)(64, m, k // 64)
  gs = (ctypes.c_uint64 * 2)(k * 2, 128)
  bd = (ctypes.c_uint * 3)(64, box_rows, nblk)
  es = (ctypes.c_uint * 3)(1, 1, 1)
  _jr_check(_jr_cu().cuTensorMapEncodeTiled(ctypes.addressof(buf), 9, 3, ctypes.c_void_p(x.data_ptr()), gd, gs, bd, es,
                                            0, 3, 3, 0), "cuTensorMapEncodeTiled(3d)")
  out = (ctypes.c_ubyte * 128)()
  ctypes.memmove(out, buf, 128)
  return out
class J12Dense:
  def __init__(self, pdl_stages=2):
    self.pdl_stages = pdl_stages
  def prepare(self, w, tiles, NW, NS, CL, X3, STA, m=8, smem=0, **extra):
    w = w.contiguous()
    assert w.dtype == torch.bfloat16 and w.dim() == 2
    N, K = w.shape
    tiles = tuple(tuple(t) for t in tiles)
    R = sum(tile_rows(k, p) for k, p in tiles)
    assert N % R == 0
    bh, low, nib, esc = prep_plane(w)
    self.packed, self.eps, _ = pack3([low], [nib], [esc], [w], tiles, NW, N)
    self.bhc = bh | bh << 8 | bh << 16 | bh << 24
    self.N, self.K, self.m, self.ncta = N, K, m, N // R
    if extra.pop("BAKE", 0):
      extra["WADDR"] = self.packed.data_ptr()
    c = JCfg(TILES=tiles, NW=NW, NS=NS, NT=(m + 7) // 8, K=K, N=N, EPS=self.eps, OUT="bf16", CL=CL,
             MB=1 if m == 1 else 0, X3=X3, STA=STA if CL > 1 else 0, **extra)
    self.cfg = c
    self.smem = max(c.SMEM, int(smem))
    self.ptx = jp_gen(c, self.pdl_stages)
    try:
      image, self.compiler = _toolkit_cubin(self.ptx)
    except Exception as ex:
      image, self.compiler = self.ptx.encode() + b"\0", f"driver JIT ({ex})"
    cu = _jr_cu()
    mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
    _jr_check(cu.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
    _jr_check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, (c.name + "_pdl").encode()), "cuModuleGetFunction")
    _jr_check(cu.cuFuncSetAttribute(fn, 8, self.smem), "cuFuncSetAttribute")
    self.mod, self.fn = mod, fn.value
    return self
  def run(self, x, m=None, pdl=False, kv=None):
    m = x.shape[0] if m is None else m
    assert m == self.m and x.dtype == torch.bfloat16 and x.is_contiguous() and tuple(x.shape) == (m, self.K)
    c = self.cfg
    y = torch.empty(m, self.N, dtype=torch.bfloat16, device=x.device)
    xm = _jr_xmap3(x, c.MBX, c.NW) if c.X3 else _jr_xmap(x, c.MBX)
    args = [ctypes.c_void_p(self.packed.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_void_p(0),
            ctypes.c_uint32(m), ctypes.c_uint32(self.bhc), xm, ctypes.c_void_p(x.data_ptr())]
    if c.KVW:
      args += [ctypes.c_void_p(int(v)) for v in kv[:8 if c.KVX else 4]]
    _launch(self.fn, self.ncta * c.CL, c.THREADS, self.smem, args, pdl)
    return y
"""
def _blob_text(name):
  if name == "j12_pr_src":
    return _J12_COMMON_SRC + _J12_PR_SRC
  if name == "j12_dense_src":
    return _J12_COMMON_SRC + _J12_DENSE_SRC
  return {"ro16": _RO16_PTX, "ro32": _RO32_PTX}[name]
def _toolkit_cubin(ptx):
  raise RuntimeError("no PTX compiler bound: the embedding layer binds _toolkit_cubin")
_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
_CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, _CU_TENSOR_MAP_SWIZZLE_128B, _CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 9, 3, 3
class _LaunchAttr(ctypes.Structure):
  _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]
class _LaunchCfg(ctypes.Structure):
  _fields_ = [("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint), ("gridDimZ", ctypes.c_uint),
              ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint), ("blockDimZ", ctypes.c_uint),
              ("sharedMemBytes", ctypes.c_uint), ("hStream", ctypes.c_void_p),
              ("attrs", ctypes.POINTER(_LaunchAttr)), ("numAttrs", ctypes.c_uint)]
class _Driver:
  def __init__(self):
    lib = ctypes.CDLL("libcuda.so.1")
    vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32
    def fn(name, argtypes):
      f = getattr(lib, name)
      f.restype = ci
      f.argtypes = argtypes
      return f
    self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
    self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
    self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
    self.cuCtxGetDevice = fn("cuCtxGetDevice", [ctypes.POINTER(ci)])
    self.cuDeviceGetAttribute = fn("cuDeviceGetAttribute", [ctypes.POINTER(ci), ci, ci])
    self.cuLaunchKernelEx = fn("cuLaunchKernelEx", [ctypes.POINTER(_LaunchCfg), vp, ctypes.POINTER(vp),
                                                    ctypes.POINTER(vp)])
    self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64),
                                                                ctypes.POINTER(u64), ctypes.POINTER(u32),
                                                                ctypes.POINTER(u32), ci, ci, ci, ci])
    self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])
  def check(self, r, what):
    if r != 0:
      s = ctypes.c_char_p()
      self.cuGetErrorName(r, ctypes.byref(s))
      raise RuntimeError(f"okc_bf16_dense: {what}: CUDA driver error {r} ({(s.value or b'?').decode()})")
class _TensorMap:
  def __init__(self, drv, ptr, dims, strides, box):
    self._buf = ctypes.create_string_buffer(128 + 128)
    self.addr = (ctypes.addressof(self._buf) + 127) & ~127
    rank = len(dims)
    r = drv.cuTensorMapEncodeTiled(
        ctypes.c_void_p(self.addr), _CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, ctypes.c_void_p(ptr),
        (ctypes.c_uint64 * rank)(*dims), (ctypes.c_uint64 * (rank - 1))(*strides), (ctypes.c_uint32 * rank)(*box),
        (ctypes.c_uint32 * rank)(*([1] * rank)), 0, _CU_TENSOR_MAP_SWIZZLE_128B,
        _CU_TENSOR_MAP_L2_PROMOTION_L2_256B, 0)
    drv.check(r, "cuTensorMapEncodeTiled")
_DRV = None
def _drv():
  global _DRV
  if _DRV is None:
    torch.cuda.init()
    torch.zeros(1, device="cuda")
    _DRV = _Driver()
  return _DRV
def _load(name, entry, smem=0):
  d = _drv()
  text = _blob_text(name)
  try:
    image, how = globals()["_toolkit_cubin"](text)
  except Exception as e:
    image, how = text.encode() + b"\0", "driver JIT (" + str(e)[:120] + ")"
  mod, f = ctypes.c_void_p(), ctypes.c_void_p()
  d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {name}")
  d.check(d.cuModuleGetFunction(ctypes.byref(f), mod, entry.encode()), f"cuModuleGetFunction {entry}")
  if smem > 48 * 1024:
    d.check(d.cuFuncSetAttribute(f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(smem)), f"smem {entry}")
  return mod, f, how
def _launch(f, grid, block, smem, args, pdl=False, cluster=1):
  cfg = _LaunchCfg(int(grid), 1, 1, int(block), 1, 1, int(smem),
                   ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), None, 0)
  attrs = []
  if cluster > 1:
    a = _LaunchAttr()
    a.id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
    ctypes.memmove(ctypes.addressof(a) + _LaunchAttr.value.offset, struct.pack("III", int(cluster), 1, 1), 12)
    attrs.append(a)
  if pdl:
    a = _LaunchAttr()
    a.id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    ctypes.memmove(ctypes.addressof(a) + _LaunchAttr.value.offset, struct.pack("i", 1), 4)
    attrs.append(a)
  if attrs:
    arr = (_LaunchAttr * len(attrs))(*attrs)
    cfg.attrs = ctypes.cast(arr, ctypes.POINTER(_LaunchAttr))
    cfg.numAttrs = len(attrs)
  ptrs = (ctypes.c_void_p * len(args))(*[a.addr if isinstance(a, _TensorMap) else ctypes.addressof(a)
                                          for a in args])
  _drv().check(_drv().cuLaunchKernelEx(ctypes.byref(cfg), f, ptrs, None), "cuLaunchKernelEx")
def _p(t):
  return ctypes.c_uint64(t.data_ptr())
_RO_NKB = 128
_RO_PDL = {16: 8, 32: 4}
def _ro_pack(w):
  import torch
  """FP32 router W [256, 8192] -> hi + lo BF16 (the split SGLang uses above 8 tokens), packed per (row group rg,
    k-block kb) as contiguous 16 KB chunks [hi 64 x 64 | lo 64 x 64] in the TMA 128B-swizzle order (row r, 16-byte
    chunk c -> chunk c ^ (r & 7)), rg-major. The same BF16 values; only their order changes."""
  hi = w.to(torch.bfloat16)
  lo = (w - hi.float()).to(torch.bfloat16)
  t = torch.stack([hi, lo], 0).view(2, 4, 64, _RO_NKB, 64).permute(1, 3, 0, 2, 4).contiguous()
  t = t.view(4, _RO_NKB, 2, 64, 8, 8)
  rr = torch.arange(64, device=w.device).view(64, 1)
  ch = torch.arange(8, device=w.device).view(1, 8)
  idx = (ch ^ (rr % 8)).view(1, 1, 1, 64, 8, 1).expand(4, _RO_NKB, 2, 64, 8, 8)
  out = torch.empty_like(t)
  out.scatter_(4, idx, t)
  return out.view(-1).contiguous()
class _RouteRo:
  CFG = {16: ("ro16", f"okc_bfd_ro_b16_t1_s16_n8_red_k0_p{_RO_PDL[16]}", 149504, 16),
         32: ("ro32", f"okc_bfd_ro_b32_t1_s16_n8_red_k0_p{_RO_PDL[32]}", 165888, 32)}
  def __init__(self, w, wp, bucket):
    name, entry, self.smem, self.bt = self.CFG[bucket]
    d = _drv()
    dev = ctypes.c_int()
    d.check(d.cuCtxGetDevice(ctypes.byref(dev)), "cuCtxGetDevice")
    v = ctypes.c_int()
    d.check(d.cuDeviceGetAttribute(ctypes.byref(v), _CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev.value), "sms")
    if v.value < 64:
      raise RuntimeError(f"ro: 64 CTAs need 64 SMs, have {v.value}")
    self.wp = wp
    self.mod, self.f, self.how = _load(name, entry, self.smem)
    self.cnt = torch.zeros(64, dtype=torch.int32, device=w.device)
  def run(self, x, m, pdl):
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    xmap = _TensorMap(_drv(), x.data_ptr(), [8192, m], [8192 * 2], [64, self.bt])
    _launch(self.f, 64, 192, self.smem, [_p(out), _p(self.cnt), ctypes.c_uint32(m), _p(self.wp), xmap], pdl=pdl)
    return out
_PR_EPS_MAX = 16
class _RoutePr:
  def __init__(self, wp, wr):
    ns = {"__name__": "okc_bf16_dense_j12_pr"}
    exec(compile(_blob_text("j12_pr_src"), "<fork J route_j12_pr.py>", "exec"), ns)
    ns["_toolkit_cubin"] = lambda ptx: globals()["_toolkit_cubin"](ptx)
    ns["_launch"] = _launch
    self.r = ns["FusedPR"]().prepare({"pooler": wp, "router": wr})
    self.eps, self.smem, self.how = self.r.eps, self.r.cfg.SMEM, self.r.compiler
    if self.eps > _PR_EPS_MAX:
      raise RuntimeError(f"pr: {self.eps} escape slots per block > {_PR_EPS_MAX}")
  def run(self, x, m, pdl):
    return self.r.run(x, m, pdl)
_J12_CFG = {
    "qkv8": ("qkv_gate", 2304, (("F", 8), ("H", 2)), 8, 4, 1, 1, 0, 2, 122880),
    "o8": ("o", 8192, (("F", 8), ("F", 8)), 8, 2, 1, 1, 0, 2, 0),
    "un8": ("unpooler", 1024, (("F", 8),), 8, 8, 2, 0, 1, 4, 0),
    "qkv1": ("qkv_gate", 2304, (("F", 8), ("H", 2)), 8, 7, 1, 1, 0, 2, 0),
    "qkv8w": ("qkv_gate", 2304, (("F", 8), ("H", 2)), 8, 4, 1, 1, 0, 2, 122880),
}
_J12_SHAPE = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "unpooler": (8192, 4096)}
_J12_M = {"qkv1": 1}
_J12_SHIP = ('qkv8', 'qkv1', 'qkv8w', 'o8')
_J12_EPS_MAX = 16
_J12_XO = {'qkv1': {'PRO': 1, 'BAKE': 1, 'ER': 1},
           'qkv8w': {'KVW': 2048, 'KVP': 12, 'KVX': 1}}
_J12_NS = {}
class _RouteJ12:
  def __init__(self, key, w):
    if not _J12_NS:
      _J12_NS["__name__"] = "okc_bf16_dense_j12_dense"
      exec(compile(_blob_text("j12_dense_src"), "<fork J route_j12_dense.py>", "exec"), _J12_NS)
      _J12_NS["_toolkit_cubin"] = lambda ptx: globals()["_toolkit_cubin"](ptx)
      _J12_NS["_launch"] = _launch
    _, rows, tiles, NW, NS, CL, X3, STA, pre, smem = _J12_CFG[key]
    self.r = _J12_NS["J12Dense"](pdl_stages=pre).prepare(w, tiles, NW, NS, CL, X3, STA, _J12_M.get(key, 8),
                                                          smem=smem, **_J12_XO.get(key, {}))
    self.eps, self.smem, self.how = self.r.eps, self.r.smem, self.r.compiler
    if self.eps > _J12_EPS_MAX:
      raise RuntimeError(f"{key}: {self.eps} escape slots per block > {_J12_EPS_MAX}")
    self.kv0 = None
    if self.r.cfg.KVW:
      self.kv0 = torch.zeros(64, dtype=torch.int64, device=w.device)
      self.kv0p = [self.kv0.data_ptr()] * 8
  def run(self, x, m, pdl, kv=None):
    if self.kv0 is not None:
      return self.r.run(x, m, pdl, kv if kv is not None else self.kv0p)
    return self.r.run(x, m, pdl)
class _RouteGqx:
  BN, NWG, NSTAGE, CL = 128, 1, 8, 3
  def __init__(self, w):
    self.w = w.contiguous()
    BM = self.NWG * 64
    st = BM * 128 + self.BN * 128
    self.smem = 1024 + self.NSTAGE * st + 16 * self.NSTAGE + 16 + (self.BN // 8) * self.NWG * 128 * 16
    h = int(_cu_handles("pub_gqx")[1])
    self.mod, self.f, self.how = None, ctypes.c_void_p(h), "nvcc (layer module pub_gqx)"
    _drv().check(_drv().cuFuncSetAttribute(self.f, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                           int(self.smem)), "smem gqx")
    self.mw = _TensorMap(_drv(), self.w.data_ptr(), [8192, 2304], [8192 * 2], [64, BM])
  def run(self, x, m, pdl):
    out = torch.empty((m, 2304), dtype=torch.bfloat16, device=x.device)
    mx = _TensorMap(_drv(), x.data_ptr(), [8192, m], [8192 * 2], [64, m if m < self.BN else self.BN])
    _launch(self.f, 2304 // 64 * self.CL, self.NWG * 128 + 32, self.smem,
            [self.mw, mx, _p(out), ctypes.c_int32(m), ctypes.c_int32(2304), ctypes.c_int32(8192)],
            pdl=False, cluster=self.CL)
    return out
_ROUTES = {}
STATS = {}
def _route_key(name, m):
  if name == "pr" and 1 <= m <= 8:
    return "pr"
  if name == "router" and 9 <= m <= 16:
    return "ro16"
  if name == "router" and 17 <= m <= 32:
    return "ro32"
  if name == "qkv" and 33 <= m <= 128:
    return "gqx"
  if name == "qkv" and m == 1 and "qkv1" in _J12_SHIP:
    return "qkv1"
  if name in ("qkv", "o", "un") and m == 8 and name + "8" in _J12_SHIP:
    return name + "8"
  return None
def supports(name, m):
  k = _route_key(name, int(m))
  return k is not None and k in _ROUTES
def gemm(name, x, m, pdl=False, kv=None):
  if kv is not None and name == "qkv" and int(m) == 8 and "qkv8w" in _ROUTES:
    return _ROUTES["qkv8w"].run(x, 8, bool(pdl), kv)
  return _ROUTES[_route_key(name, int(m))].run(x, int(m), bool(pdl))
def _rel(a, b):
  return float((a.double() - b.double()).norm() / b.double().norm())
def _selftest(key, route, w, m, fp32_out, wr=None):
  g = torch.Generator(device=w.device)
  g.manual_seed(20261029 + m)
  x = torch.randn(m, w.shape[1], generator=g, device=w.device).to(torch.bfloat16)
  out = route.run(x, m, False)
  if key == "pr":
    hi = wr.to(torch.bfloat16)
    lo = (wr - hi.float()).to(torch.bfloat16)
    e1 = _rel(out[0], x.double() @ w.double().t())
    e2 = _rel(out[1], x.double() @ (hi.double() + lo.double()).t())
    torch.cuda.synchronize()
    if not (e1 < 5e-3 and e2 < 1e-5):
      raise RuntimeError(f"pr: self-test relative L2 {e1:.2e} / {e2:.2e}")
    return (e1, e2)
  if fp32_out:
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    ref = x.double() @ (hi.double() + lo.double()).t()
  else:
    ref = x.double() @ w.double().t()
  torch.cuda.synchronize()
  err = float((out.double() - ref).norm() / ref.norm())
  if not err < (1e-5 if fp32_out else 5e-3):
    raise RuntimeError(f"{key}: self-test relative L2 {err:.2e}")
  return err
def prepare(weights):
  _ROUTES.clear()
  STATS.clear()
  if torch.cuda.get_device_capability()[0] != 9:
    return
  wq, wr, wpool = weights.get("qkv_gate"), weights.get("router"), weights.get("pooler")
  rok = wr is not None and tuple(wr.shape) == (256, 8192) and wr.dtype == torch.float32
  builders = []
  if wq is not None and tuple(wq.shape) == (2304, 8192) and wq.dtype == torch.bfloat16:
    builders += [("gqx", lambda: _RouteGqx(wq), wq, 128, False)]
  if rok:
    wrp = _ro_pack(wr)
    builders += [("ro16", lambda: _RouteRo(wr, wrp, 16), wr, 16, True),
                 ("ro32", lambda: _RouteRo(wr, wrp, 32), wr, 32, True)]
  if rok and wpool is not None and tuple(wpool.shape) == (4096, 8192) and wpool.dtype == torch.bfloat16:
    builders += [("pr", lambda: _RoutePr(wpool, wr), wpool, 8, False)]
  for key in _J12_SHIP:
    wname, rows = _J12_CFG[key][:2]
    wj = weights.get(wname)
    if wj is not None and tuple(wj.shape) == _J12_SHAPE[wname] and wj.dtype == torch.bfloat16:
      wsl = wj[:rows].contiguous()
      builders += [(key, lambda key=key, wsl=wsl: _RouteJ12(key, wsl), wsl, _J12_M.get(key, 8), False)]
  for key, build, w, m, fp32_out in builders:
    try:
      route = build()
      err = _selftest(key, route, w, m, fp32_out, wr)
      _ROUTES[key] = route
      STATS[key] = {"compiler": route.how, "selftest_rel_l2": err}
      if key == "pr" or key in _J12_CFG:
        STATS[key].update(eps=route.eps, smem=route.smem)
    except Exception as e:
      STATS[key] = {"error": repr(e)[:300]}
  torch.cuda.synchronize()
'''
_BFD = None
_BFD_STATS = {}


def _bfd_cubin(ptx):
	h = _px_helper()
	if not h:
		raise RuntimeError("no toolkit nvPTXCompiler helper")
	return h[0].ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"]), f"okc_decode_ptxc_v1 {h[2]}"


def _bfd_build(weights):
	global _BFD
	_BFD = None
	_BFD_STATS.clear()
	try:
		if _bfd_hashlib.sha256(_BFD_SRC.encode()).hexdigest() != _BFD_SHA:
			raise RuntimeError("dense module source does not match its recorded sha256")
		ns = {"__name__": "okc_decode_bfd_dense", "_cu_handles": _cu_handles, "_RO16_PTX": _RO16_PTX,
			"_RO32_PTX": _RO32_PTX}
		exec(compile(_BFD_SRC, "<okc_bf16_dense.py, sha256 c3897371>", "exec"), ns)
		ns["_toolkit_cubin"] = _bfd_cubin
		ns["prepare"]({"qkv_gate": weights["qkv_gate"].contiguous(), "pooler": weights["pooler"].contiguous(),
			"router": weights["router"].float().contiguous(), "o": weights["o"].contiguous()})
		_BFD_STATS.update(ns["STATS"])
		_BFD = types.SimpleNamespace(supports=ns["supports"], gemm=ns["gemm"])
	except Exception as ex:
		_BFD_STATS["module"] = dict(error=repr(ex)[:300])
	print("bfd routes:", " ".join(f"{k}:" + (f"{v.get('selftest_rel_l2')}" if "error" not in v
		else "OFF " + v["error"][:160])
		for k, v in sorted(_BFD_STATS.items())), "kinds", ",".join(_BFD_KINDS), flush=True)


_bfd_previous_bfp_fused_pooler_router = bfp_fused_pooler_router


def bfp_fused_pooler_router(x, state):
	m = x.shape[0]
	if "pr" in _BFD_KINDS and _BFD is not None and x.is_contiguous() and _BFD.supports("pr", m):
		return _BFD.gemm("pr", x, m, _pdl(m))
	return _bfd_previous_bfp_fused_pooler_router(x, state)


_bfd_previous_bfp_gemm = _bfp_gemm


def _bfp_gemm(st, name, x, m, n, k, kv=None):
	if _BFD is not None and x.is_contiguous() and (
		(name == "router" and "router" in _BFD_KINDS and _BFD.supports("router", m))
		or (name == "qkv" and m == 8 and "qkv8" in _BFD_KINDS and _BFD.supports("qkv", 8))
		or (name == "qkv" and m == 1 and "qkv1" in _BFD_KINDS and _BFD.supports("qkv", 1))):
		if kv is not None:
			return _BFD.gemm(name, x, m, _pdl(m), kv=kv)
		return _BFD.gemm(name, x, m, _pdl(m))
	return _bfd_previous_bfp_gemm(st, name, x, m, n, k)


_bfd_previous_f2_gqx = _f2_gqx


def _f2_gqx(x, W):
	m = x.shape[0]
	if "qkv" in _BFD_KINDS and _BFD is not None and x.is_contiguous() and _BFD.supports("qkv", m):
		return _BFD.gemm("qkv", x, m, False)
	return _bfd_previous_f2_gqx(x, W)


_bfd_previous_prepare = prepare


def prepare(weights):
	st = _bfd_previous_prepare(weights)
	_bfd_build(weights)
	torch.cuda.synchronize()
	return st


# The moe_main / moe_mid modules of _px_BUNDLE above are George's (team GeorgeWu1204; quettaflop/muse-challenge,
# branch george/muse_moe_w4a16 @ 6aff2418) ports of the public moe_fused builds (github.com/vjeux/okc-2026 @ f35a41e,
# muse_moe_w4a16.py, Copyright vjeux, Apache-2.0): the same source with his s4 dequant precode (dq4 forms the four
_GM_SWAPPED = ('moe_main', 'moe_mid')   # the modules this file ships as George's builds (fixed at build time)
_GM_TESTS = {m: t for m, t in (("moe_main", (32, 128, 256)), ("moe_mid", (9, 16))) if m in _GM_SWAPPED}
_GM_TOL = 0.005
_GM_STATS = {}


def _gm_s4_cols():
	"""(register, upper half, code bit) -> the s4 word (XOR mask) whose decode sets exactly that output bit (George's
    _wg_s4_cols: the decode is GF(2)-linear, so the packer inverts it)."""
	M = 0x81C081C0
	P = [p for p in range(32) if M >> p & 1]

	def dec(q):
		rot = lambda r: ((q >> r) | (q << (32 - r))) & 0xFFFFFFFF
		return [rot(2) & M, rot(6) & M, (q << 4) & M, (q ^ (q << 8)) & M]
	A = [sum(1 << b for b in range(32) if dec(1 << b)[R] >> p & 1) for R in range(4) for p in P]
	a = [[(A[i] >> j) & 1 for j in range(32)] + [int(i == k) for k in range(32)] for i in range(32)]
	for c in range(32):
		piv = next(r for r in range(c, 32) if a[r][c])
		a[c], a[piv] = a[piv], a[c]
		for r in range(32):
			if r != c and a[r][c]:
				a[r] = [x ^ y for x, y in zip(a[r], a[c])]
	cols = [sum(a[i][32 + j] << i for i in range(32)) for j in range(32)]
	outb = {0: 6, 1: 7, 2: 8, 3: 15}
	return {(R, up, b): cols[8 * R + P.index(outb[b] + 16 * up)] for R in range(4) for up in range(2) for b in range(4)}


def _gm_s4_inplace(packed, unit, ncode):
	"""packed uint8, units of `unit` bytes whose first `ncode` bytes are DQ7 code words (bit _POS[k] holds code bit k)"""
	col = _gm_s4_cols()
	inv = {p: k for k, p in _POS.items()}
	cols = [col[inv[p]] - (1 << 32) if col[inv[p]] >= 1 << 31 else col[inv[p]] for p in range(32)]
	v = packed.view(-1, unit)
	step = max(1, (1 << 24) // unit)
	for i in range(0, v.shape[0], step):
		w = v[i:i + step, :ncode].contiguous().view(torch.int32)
		s4 = torch.zeros_like(w)
		for p in range(32):
			s4 ^= ((w >> p) & 1) * cols[p]
		v[i:i + step, :ncode] = s4.view(torch.uint8)
	return packed


class _gm_MidRoute:
	"""moe_mid's launcher with its s4 unit-order weight list (state["ma_w"][14])."""

	def __init__(self, ext):
		self.ext = ext

	def okc_set_pdl(self, on):
		self.ext.okc_set_pdl(on)

	def okc_run(self, w, *a):
		if not (len(w) > 14 and isinstance(w[14], list)):
			raise RuntimeError("gmoe: the s4 moe_mid build needs its s4 unit-order copies (state['ma_w'][14])")
		return self.ext.okc_run(w[14], *a)


_GM_MID_WRAP = {}
_gm_previous_moe = _moe


def _moe(M=None):
	ext = _gm_previous_moe(M)
	if "moe_mid" in _GM_SWAPPED and M is not None and ext is not None and ext is globals().get("_MOE_MID"):
		r = _GM_MID_WRAP.get(id(ext))
		if r is None or r.ext is not ext:
			r = _GM_MID_WRAP[id(ext)] = _gm_MidRoute(ext)
		return r
	return ext


def _gm_inputs(T, dev, seed):
	"""Synthetic expert-kernel inputs: rows ~N(0, 1), 8 distinct experts per token of 256 (local 0..31 kept, others"""
	g = torch.Generator(device=dev).manual_seed(seed)
	x = torch.randn((T, D_EXPERT), generator=g, device=dev).to(torch.bfloat16)
	sc = torch.rand((T, N_EXPERTS), generator=g, device=dev)
	sc[0::3, :LOCAL_EXPERTS] += 0.6
	sc[1::5, :LOCAL_EXPERTS] -= 2.0
	ids = sc.topk(TOP_K, dim=-1).indices.to(torch.int32)
	lids = torch.where(ids < LOCAL_EXPERTS, ids, torch.full_like(ids, -1)).contiguous()
	tw = (torch.rand((T, TOP_K), generator=g, device=dev) * 0.25 + 0.01).contiguous()
	return x, lids, tw


def _gm_dequant(codes, sf, gs):
	"""NVFP4 [R, K/2] codes (low nibble = even k), E4M3 [R, K/16] block scales, FP32 tensor scale -> FP64 [R, K]."""
	lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
		dtype=torch.float64, device=codes.device)
	p = codes.view(torch.uint8)
	v = torch.stack((lut[(p & 15).long()], lut[(p >> 4).long()]), -1).flatten(-2)
	return v * sf.view(torch.float8_e4m3fn).double().repeat_interleave(16, -1) * gs.double()


def _gm_reference(weights, cases):
	"""FP64 expert outputs for [(x, lids, tw)]: per token, sum over its local experts of tw * RMSNorm_1e-8(y * (1 + w))"""
	outs = [torch.zeros(x.shape, dtype=torch.float64, device=x.device) for x, _, _ in cases]
	used = sorted({int(e) for _, lids, _ in cases for e in torch.unique(lids).tolist() if e >= 0})
	nw = 1.0 + weights["post_expert_norm"].double()
	for e in used:
		w13 = _gm_dequant(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e])
		w2 = _gm_dequant(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e])
		for (x, lids, tw), out in zip(cases, outs):
			tok, slot = (lids == e).nonzero(as_tuple=True)
			if tok.numel() == 0:
				continue
			h = x[tok].double() @ w13.T
			y = (torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]) @ w2.T
			y = y * nw
			y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
			out.index_add_(0, tok, y * tw[tok, slot, None].double())
		del w13, w2
	return outs


def _gm_selftest(weights, st):
	dev = st["ma_w"][0].device
	nsm = torch.cuda.get_device_properties(dev).multi_processor_count
	cases, runs = [], []
	for mod, ts in _GM_TESTS.items():
		for T in ts:
			for k in range(2):
				x, lids, tw = _gm_inputs(T, dev, 20262900 + 10 * T + k)
				ext = _moe(T)
				ext.okc_set_pdl(0)
				got = []
				for _ in range(2):
					out = torch.full((T, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
					ext.okc_run(st["ma_w"], st["ma_scratch"], x, lids, tw, out, 0, LOCAL_EXPERTS, nsm)
					got.append(out)
				cases.append((x, lids, tw))
				runs.append((mod, T, got))
	torch.cuda.synchronize()
	refs = _gm_reference(weights, cases)
	res = {}
	for (mod, T, got), ref in zip(runs, refs):
		for o in got:
			if not bool(torch.isfinite(o).all()):
				rel = float("inf")
			else:
				rel = float((o.double() - ref).norm() / ref.norm().clamp_min(1e-300))
			res.setdefault(mod, []).append((T, rel))
	return res


_gm_previous_ma_prepare = _ma_prepare


def _ma_prepare(weights, st):
	_gm_previous_ma_prepare(weights, st)
	try:
		res, note = _gm_attach(weights, st)
		st["gm_test"] = dict(res=res, note=note, error=None)
	except Exception as ex:
		st["gm_test"] = dict(res={}, note=None, error=repr(ex)[:200])


def _gm_ranges():
	return {"moe_mid": range(MOE_TINY2_MAX_M + 1, MOE_MID_MAX_M + 1), "moe_main": range(MOE_MID_MAX_M + 1, _MA_MMAX + 1)}


_gm_previous_prepare = prepare


def prepare(weights):
	st = _gm_previous_prepare(weights)
	t = st.get("gm_test") or dict(res={}, note=None, error="not run")
	failed = {m for m in _GM_TESTS if t["error"] or (not t["note"] and not all(
		r <= _GM_TOL for _, r in t["res"].get(m, [(0, float("inf"))])))}
	parts = []
	for m in _GM_TESTS:
		rs = t["res"].get(m, [])
		worst = max((r for _, r in rs), default=float("nan"))
		if m in failed:
			if st.get("bank") is not None:
				for T in _gm_ranges()[m]:
					st.setdefault("moe_pick", {})[T] = "marlin"
				how = "-> Marlin"
			else:
				how = "-> NO FALLBACK (no SGLang Marlin bank)"
			parts.append(f"{m}:OFF max_rel={worst:.2e} {how}")
		else:
			parts.append(f"{m}:s4 max_rel={worst:.2e} (T {','.join(str(T) for T in _GM_TESTS[m])})")
	print("gmoe routes:", " ".join(parts), (t["note"] or "") + (" error " + t["error"] if t["error"] else ""),
		flush=True)
	_GM_STATS.update(t, failed=sorted(failed))
	torch.cuda.synchronize()
	return st


# Module gm_bs1 of _px_BUNDLE is George's (team GeorgeWu1204; quettaflop/muse-challenge, branch george/muse_moe_w4a16
# (github.com/vjeux/okc-2026 @ f35a41e, muse_moe_w4a16.py, Copyright vjeux, Apache-2.0) with his s4 dequant precode
_GB_RANGES = ((1, 4), (5, 8))
_GB_KEEP = False
_GB_TOL = 0.005
_GB_STATS = {}
_GB_EXTS = {}
_GB_WRAP = {}


class _gb_Bank:
	"""The bs1 kernel's weight list (the s4 unit-order copies) and scratch; rides in state["ma_w"][15]."""

	def __init__(self, wl, dev):
		self.w = wl
		v = _px_BUNDLE["layout"]["gm_bs1"]["values"]
		e, hd = v["EMAX"], v["HD"]
		self.scratch = [_guarded(torch.zeros(8 + 1024 + e, dtype=torch.int32, device=dev)),
			_guarded(torch.zeros(e + e * hd, dtype=torch.float32, device=dev)),
			_guarded(torch.zeros(e * v["ID"], dtype=torch.bfloat16, device=dev))]
		self.ok = {}


class _gb_Ext:
	def __init__(self):
		self.m = _px_module("gm_bs1")
		self.lay = _px_BUNDLE["layout"]["gm_bs1"]
		self.v = self.lay["values"]
		self.f = self.m.fn(("bs1",))
		self.m.max_dyn_smem(self.f, ("bs1",), self.v["smem"])
		self.pdl = 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		V = self.v
		if x.size(0) > V["MMAX"] or not ids.is_contiguous() or not x.is_contiguous():
			raise RuntimeError("gm_bs1: up to 8 contiguous token rows")
		s0, s1, s2 = scratch
		p = dict(wAu=w[10].data_ptr(), wBu=w[11].data_ptr(), gsA=w[2].data_ptr(), gsB=w[5].data_ptr(),
			normw=w[7].data_ptr(), x=x.data_ptr(), topk_ids=ids.data_ptr(), topk_w=tw.data_ptr(),
			ctr=s0.data_ptr(), doneA=s0.data_ptr() + 4 * 8, ss1=s0.data_ptr() + 4 * (8 + 1024),
			ss=s1.data_ptr(), ybuf=s1.data_ptr() + 4 * V["EMAX"], inter=s2.data_ptr(), out=out.data_ptr(), dbg=0,
			M=x.size(0), lo=lo, nloc=nloc, zero=0)
		_px_launch(self.f, (int(grid), 1, 1), V["NTL"], V["smem"], [_px_params(self.lay, p)], pdl=bool(self.pdl))


def _gb_ext():
	dev = torch.cuda.current_device()
	e = _GB_EXTS.get(dev)
	if e is None:
		e = _GB_EXTS[dev] = _gb_Ext()
	return e


class _gb_Route:
	"""The public build's ext for one token count, with George's bs1 kernel when the state carries a checked bank."""

	def __init__(self, base, rng):
		self.base, self.rng, self.pdl = base, rng, 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0
		self.base.okc_set_pdl(on)

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		bank = w[15] if len(w) > 15 and isinstance(w[15], _gb_Bank) else None
		if bank is None or not bank.ok.get(self.rng):
			return self.base.okc_run(w, scratch, x, ids, tw, out, lo, nloc, grid)
		e = _gb_ext()
		e.okc_set_pdl(self.pdl)
		return e.okc_run(bank.w, bank.scratch, x, ids, tw, out, lo, nloc, grid)


def _gb_range(M):
	return next((r for r in _GB_RANGES if r[0] <= M <= r[1]), None) if M is not None else None


_gb_previous_moe = _moe


def _moe(M=None):
	ext = _gb_previous_moe(M)
	rng = _gb_range(M)
	if rng is None or ext is None:
		return ext
	r = _GB_WRAP.get((id(ext), rng))
	if r is None or r.base is not ext:
		r = _GB_WRAP[(id(ext), rng)] = _gb_Route(ext, rng)
	return r


def _gb_selftest(weights, st, bank):
	dev = st["ma_w"][0].device
	nsm = torch.cuda.get_device_properties(dev).multi_processor_count
	cases, runs = [], []
	for rng in _GB_RANGES:
		for T in sorted({rng[0], rng[1]}):
			for k in range(2):
				x, lids, tw = _gm_inputs(T, dev, 20262950 + 10 * T + k)
				ref_b = None
				if _GB_KEEP:
					base = _gb_previous_moe(T)
					base.okc_set_pdl(0)
					ref_b = torch.full((T, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
					base.okc_run(st["ma_w"], st["ma_scratch"], x, lids, tw, ref_b, 0, LOCAL_EXPERTS, nsm)
				e = _gb_ext()
				e.okc_set_pdl(0)
				got = []
				for _ in range(2):
					out = torch.full((T, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
					e.okc_run(bank.w, bank.scratch, x, lids, tw, out, 0, LOCAL_EXPERTS, nsm)
					got.append(out)
				cases.append((x, lids, tw))
				runs.append((rng, T, ref_b, got))
	torch.cuda.synchronize()
	refs = _gm_reference(weights, cases)
	res = {}
	for (rng, T, ref_b, got), ref in zip(runs, refs):
		rb = float((ref_b.double() - ref).norm() / ref.norm().clamp_min(1e-300)) if ref_b is not None else float("nan")
		for o in got:
			rel = float((o.double() - ref).norm() / ref.norm().clamp_min(1e-300)) if bool(torch.isfinite(o).all()) \
				else float("inf")
			res.setdefault(rng, []).append((T, rel, rb))
	return res


_gb_previous_ma_prepare = _ma_prepare


def _ma_prepare(weights, st):
	_gb_previous_ma_prepare(weights, st)
	t = dict(res={}, note=None, error=None)
	try:
		w = st.get("ma_w")
		if not _MA_SFX or w is None or len(w) < 15 or not isinstance(w[14], list):
			t["note"] = "public TINY / TINY2 kept (no PRMT scale decode or no s4 unit-order copies)"
		else:
			bank = _gb_Bank(w[14], w[0].device)
			del w[15:]
			w.append(bank)
			t["res"] = _gb_selftest(weights, st, bank)
			for rng in _GB_RANGES:
				rs = t["res"].get(rng, [])
				bank.ok[rng] = bool(rs) and all(r <= _GB_TOL for _, r, _ in rs)
			_check_guards()
	except Exception as ex:
		t["error"] = repr(ex)[:200]
		w = st.get("ma_w") or []
		if len(w) > 15 and isinstance(w[15], _gb_Bank):
			w[15].ok.clear()
	st["gb_test"] = t


_gb_previous_prepare = prepare


def prepare(weights):
	st = _gb_previous_prepare(weights)
	t = st.get("gb_test") or dict(res={}, note=None, error="not run")
	w = st.get("ma_w") or []
	bank = w[15] if len(w) > 15 and isinstance(w[15], _gb_Bank) else None
	parts = []
	for rng in _GB_RANGES:
		rs = t["res"].get(rng, [])
		worst = max((r for _, r, _ in rs), default=float("nan"))
		base = max((b for _, _, b in rs), default=float("nan"))
		on = bank is not None and bank.ok.get(rng)
		off = "OFF -> public" if _GB_KEEP else "OFF -> moe_mid (public TINY / TINY2 not shipped)"
		parts.append(f"T{rng[0]}-{rng[1]}:{'bs1' if on else off} max_rel={worst:.2e} (public {base:.2e})")
	print("gmoe bs1:", " ".join(parts), (t["note"] or "") + (" error " + t["error"] if t["error"] else ""), flush=True)
	_GB_STATS.update(t)
	torch.cuda.synchronize()
	return st


# alone, so the split-K reduction hides behind the rest of the main loop). It is embedded verbatim below as _QX_SRC
import hashlib as _qx_hashlib

_QX_T = 256
_QX_SHA = "5a1e8ae66f63d28ff2c0eaf98775e3c8a8badbb1049a1c2f6594b47dd74930c8"
_QX_SRC = r'''"""okc_qkv256_mx: qkv_gate at 128 < m <= 256 tokens on H200 (sm_90a), hand-written PTX (booth-algo, 2026-10-29)."""
import ctypes
from dataclasses import dataclass

import torch

SENT = 0xFFBADBAD


@dataclass(frozen=True)
class Cfg:
  N: int = 2304
  K: int = 8192
  BW: int = 144
  MT: int = 4
  NS: int = 8
  P1: int = 60
  XD: int = 4

  @property
  def KB(self): return self.K // 64
  @property
  def L2(self): return self.KB - 2 * self.P1
  @property
  def BH(self): return self.BW // 2
  @property
  def NBH(self): return self.BH // 8
  @property
  def NT(self): return self.N // self.BW * self.MT
  @property
  def GRID(self): return 2 * self.NT
  @property
  def XT(self): return 64 * 128
  @property
  def ST(self): return self.XT + self.BW * 128
  @property
  def ST2(self): return self.XT + self.BH * 128
  @property
  def BAR(self): return self.NS * self.ST
  @property
  def SMEM(self): return self.BAR + 16 * self.NS + 64 + 1024
  @property
  def WS_FLOATS(self): return self.NT * 2 * self.BH * 64
  @property
  def name(self):
    return f"okc_qkv256_mx_n{self.N}_k{self.K}_bw{self.BW}_mt{self.MT}_s{self.NS}_p{self.P1}_x{self.XD}"

  def check(self):
    assert self.K % 64 == 0 and self.N % self.BW == 0 and self.BW % 16 == 0 and 16 <= self.BW <= 256
    assert self.MT % 2 == 0 and 1 <= self.P1 and 1 <= self.XD < self.L2
    assert self.ST % 1024 == 0 and self.ST2 % 1024 == 0 and self.SMEM <= 232448 and 64 * self.BH * 2 <= self.ST


def gen(c: Cfg) -> str:
  """PTX of one kernel: params (y, m, ws, wmap (BW-row box), hmap (BW/2-row box), xmap (64-row box), ymap)."""
  c.check()
  L, regs = [], {}

  def r(ty, *names):
    for n in names:
      regs[n] = ty

  def e(s):
    L.append("\t" + s)

  def lab(s):
    L.append(s + ":")

  NS, ST, XT, KB, P1, L2, BW, BH, NBH = c.NS, c.ST, c.XT, c.KB, c.P1, c.L2, c.BW, c.BH, c.NBH
  FULL, EMPTY = c.BAR, c.BAR + 8 * NS
  r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%wt", "%tt", "%s", "%t", "%mt0", "%tmp")
  r(".b64", "%gy", "%gwm", "%ghm", "%gxm", "%gym", "%gws")
  r(".pred", "%pp", "%ps1")
  e("mov.u32 %tx, %tid.x;")
  e("griddepcontrol.launch_dependents;")
  e("shr.u32 %warp, %tx, 5;")
  e("and.b32 %lane, %tx, 31;")
  e("shr.u32 %wg, %tx, 7;")
  e("mov.u32 %cid, %ctaid.x;")
  e("mov.u32 %sraw, smem;")
  e("add.u32 %sb, %sraw, 1023;")
  e("and.b32 %sb, %sb, -1024;")
  for p, g in (("p_y", "%gy"), ("p_ws", "%gws")):
    e(f"ld.param.u64 {g}, [{p}];")
    e(f"cvta.to.global.u64 {g}, {g};")
  e("ld.param.u32 %m, [p_m];")
  for p, g in (("p_wmap", "%gwm"), ("p_hmap", "%ghm"), ("p_xmap", "%gxm"), ("p_ymap", "%gym")):
    e(f"mov.b64 {g}, {p};")
    e(f"cvta.param.u64 {g}, {g};")
  e(f"rem.u32 %tt, %cid, {c.MT};")
  e(f"div.u32 %s, %cid, {c.MT};")
  e("div.u32 %wt, %s, 2;")
  e("and.b32 %s, %s, 1;")
  e(f"mad.lo.u32 %t, %wt, {c.MT}, %tt;")
  e("shl.b32 %mt0, %tt, 6;")
  e("setp.ne.u32 %ps1, %s, 0;")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra INIT_DONE;")
  for s_ in range(NS):
    e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s_}], 1;")
    e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s_}], 128;")
  e("fence.mbarrier_init.release.cluster;")
  e("fence.proxy.async.shared::cta;")
  lab("INIT_DONE")
  e("bar.sync 0;")
  e("setp.ne.u32 %pp, %wg, 0;")
  e("@%pp bra CONSUMER;")

  r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi")
  r(".pred", "%pwait", "%pwrap", "%plast")
  e("setp.ne.u32 %pp, %tx, 0;")
  e("@%pp bra PROD_DONE;")
  e("prefetch.tensormap [%gwm];")
  e("prefetch.tensormap [%ghm];")
  e("prefetch.tensormap [%gxm];")
  e("mov.u32 %pzero, 0;")
  e(f"mul.lo.u32 %pk, %s, {P1};")
  e(f"mad.lo.u32 %pwr, %wt, {KB}, %pk;")
  e(f"mul.lo.u32 %pwr, %pwr, {BW};")
  e("shl.b32 %pk, %pk, 6;")
  e("mov.u32 %ps, 0;")
  e("mov.u32 %pph, 1;")

  def prod_loop(tag, n, nbytes, wmap):
    e("mov.u32 %pi, 0;")
    lab(f"P_LOOP{tag}")
    e("mad.lo.u32 %pfull, %ps, 8, %sb;")
    lab(f"P_WAIT{tag}")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
    e(f"@!%pwait bra P_WAIT{tag};")
    e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {nbytes};")
    e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
    e(f"add.u32 %pdst, %pdst, {XT};")
    e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
      f"[%pdst], [{wmap}, {{%pzero, %pwr}}], [%pfull+{FULL}];")
    e("add.u32 %pk, %pk, 64;")
    e(f"add.u32 %pwr, %pwr, {BW};")
    e("add.u32 %ps, %ps, 1;")
    e(f"setp.eq.u32 %pwrap, %ps, {NS};")
    e("@%pwrap mov.u32 %ps, 0;")
    e("@%pwrap xor.b32 %pph, %pph, 1;")
    e("add.u32 %pi, %pi, 1;")
    e(f"setp.lt.u32 %plast, %pi, {n};")
    e(f"@%plast bra P_LOOP{tag};")

  prod_loop("A", P1, ST, "%gwm")
  e(f"mov.u32 %pk, {2 * P1 * 64};")
  e(f"mad.lo.u32 %pwr, %wt, {KB}, {2 * P1};")
  e(f"mul.lo.u32 %pwr, %pwr, {BW};")
  e(f"mad.lo.u32 %pwr, %s, {BH}, %pwr;")
  prod_loop("B", L2, c.ST2, "%ghm")
  lab("PROD_DONE")
  e("ret;")

  lab("CONSUMER")
  for i in range(BW // 2):
    r(".f32", f"%d{i}")
    e(f"mov.f32 %d{i}, 0f00000000;")
  r(".b32", "%ci", "%cs", "%cph", "%cfull", "%ca", "%cb", "%cdh", "%cprev", "%ct")
  r(".b64", "%da", "%db", "%gp", "%gq")
  r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
  e("setp.eq.u32 %pt, %tx, %tx;")
  e("mov.u32 %cdh, 0x40000040;")
  e("mov.u32 %cs, 0;")
  e("mov.u32 %cph, 0;")
  e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
  e("setp.eq.u32 %cfirst, %tx, %tx;")

  def cons_loop(tag, n, nacc, nbw):
    acc = "{" + ", ".join(f"%d{i}" for i in range(nacc)) + "}"
    e("mov.u32 %ci, 0;")
    lab(f"C_LOOP{tag}")
    e("mad.lo.u32 %cfull, %cs, 8, %sb;")
    lab(f"C_WAIT{tag}")
    e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
    e(f"@!%cwait bra C_WAIT{tag};")
    e(f"mad.lo.u32 %ca, %cs, {ST}, %sb;")
    e(f"add.u32 %cb, %ca, {XT};")
    e("shr.u32 %ca, %ca, 4;")
    e("shr.u32 %cb, %cb, 4;")
    e("or.b32 %ca, %ca, 0x10000;")
    e("or.b32 %cb, %cb, 0x10000;")
    e("wgmma.fence.sync.aligned;")
    for kk in range(4):
      e("mov.b64 %da, {%ca, %cdh};")
      e("mov.b64 %db, {%cb, %cdh};")
      e(f"wgmma.mma_async.sync.aligned.m64n{nbw}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
      if kk < 3:
        e("add.u32 %ca, %ca, 2;")
        e("add.u32 %cb, %cb, 2;")
    e("wgmma.commit_group.sync.aligned;")
    e("wgmma.wait_group.sync.aligned 1;")
    e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
    e("setp.ne.u32 %cfirst, %tx, %tx;")
    e(f"add.u32 %cprev, %cfull, {EMPTY};")
    e("add.u32 %ci, %ci, 1;")
    e("add.u32 %cs, %cs, 1;")
    e(f"setp.eq.u32 %cwrap, %cs, {NS};")
    e("@%cwrap mov.u32 %cs, 0;")
    e("@%cwrap xor.b32 %cph, %cph, 1;")
    e(f"setp.lt.u32 %clast, %ci, {n};")
    e(f"@%clast bra C_LOOP{tag};")

  cons_loop("A", P1, BW // 2, BW)
  e("wgmma.wait_group.sync.aligned 0;")
  e("sub.u32 %ct, %tx, 128;")
  e("mul.lo.u32 %tmp, %t, 2;")
  e("add.u32 %tmp, %tmp, 1;")
  e("sub.u32 %tmp, %tmp, %s;")
  e(f"mul.lo.u32 %tmp, %tmp, {NBH * 128};")
  e("add.u32 %tmp, %tmp, %ct;")
  e("mul.wide.u32 %gp, %tmp, 16;")
  e("add.u64 %gp, %gws, %gp;")
  e("@%ps1 bra SEND1;")
  for jj in range(NBH):
    j = NBH + jj
    e(f"st.relaxed.gpu.global.v4.f32 [%gp+{jj * 2048}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
  e("bra.uni SENT;")
  lab("SEND1")
  for jj in range(NBH):
    j = jj
    e(f"st.relaxed.gpu.global.v4.f32 [%gp+{jj * 2048}], {{%d{4 * j}, %d{4 * j + 1}, %d{4 * j + 2}, %d{4 * j + 3}}};")
  for i in range(BH // 2):
    e(f"mov.f32 %d{i}, %d{BH // 2 + i};")
  lab("SENT")
  cons_loop("B", L2 - c.XD, BH // 2, BH)
  e("mul.lo.u32 %tmp, %t, 2;")
  e("add.u32 %tmp, %tmp, %s;")
  e(f"mul.lo.u32 %tmp, %tmp, {NBH * 128};")
  e("add.u32 %tmp, %tmp, %ct;")
  e("mul.wide.u32 %gq, %tmp, 16;")
  e("add.u64 %gq, %gws, %gq;")
  for jj in range(NBH):
    r(".f32", f"%rw{jj}_0", f"%rw{jj}_1", f"%rw{jj}_2", f"%rw{jj}_3")
    e(f"ld.relaxed.gpu.global.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%gq+{jj * 2048}];")
  cons_loop("C", c.XD, BH // 2, BH)
  e("wgmma.wait_group.sync.aligned 0;")
  r(".b32", "%xbad", "%xb1", "%xs")
  r(".pred", "%pbad")
  lab("X_CHECK")
  e("mov.u32 %xbad, 0;")
  for jj in range(NBH):
    for q in range(4):
      e(f"mov.b32 %xb1, %rw{jj}_{q};")
      e(f"set.eq.u32.b32 %xb1, %xb1, 0x{SENT:08X};")
      e("or.b32 %xbad, %xbad, %xb1;")
  e("setp.ne.u32 %pbad, %xbad, 0;")
  e("@!%pbad bra X_OK;")
  for jj in range(NBH):
    e(f"ld.relaxed.gpu.global.v4.f32 {{%rw{jj}_0, %rw{jj}_1, %rw{jj}_2, %rw{jj}_3}}, [%gq+{jj * 2048}];")
  e("bra.uni X_CHECK;")
  lab("X_OK")
  e(f"mov.u32 %xs, 0x{SENT:08X};")
  for jj in range(NBH):
    e(f"st.global.v4.b32 [%gq+{jj * 2048}], {{%xs, %xs, %xs, %xs}};")
  for jj in range(NBH):
    for q in range(4):
      e(f"add.f32 %d{4 * jj + q}, %d{4 * jj + q}, %rw{jj}_{q};")
  RB = 2 * BH
  r(".b32", "%oa", "%oq", "%ox0", "%ox1", "%oc0")
  r(".pred", "%po0")
  e("and.b32 %oq, %warp, 3;")
  e("shr.u32 %oa, %lane, 2;")
  e("mad.lo.u32 %oa, %oq, 16, %oa;")
  e(f"mul.lo.u32 %oa, %oa, {RB};")
  e("and.b32 %oq, %lane, 3;")
  e("mad.lo.u32 %oa, %oq, 4, %oa;")
  e("add.u32 %oa, %oa, %sb;")
  for j in range(NBH):
    e(f"cvt.rn.bf16x2.f32 %ox0, %d{4 * j + 1}, %d{4 * j};")
    e(f"cvt.rn.bf16x2.f32 %ox1, %d{4 * j + 3}, %d{4 * j + 2};")
    e(f"st.shared.b32 [%oa+{j * 16}], %ox0;")
    e(f"st.shared.b32 [%oa+{8 * RB + j * 16}], %ox1;")
  e("fence.proxy.async.shared::cta;")
  e("bar.sync 1, 128;")
  e("setp.ne.u32 %po0, %tx, 128;")
  e("@%po0 bra EPI_DONE;")
  e(f"mul.lo.u32 %oc0, %wt, {BW};")
  e(f"mad.lo.u32 %oc0, %s, {BH}, %oc0;")
  e("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%gym, {%oc0, %mt0}], [%sb];")
  e("cp.async.bulk.commit_group;")
  e("cp.async.bulk.wait_group.read 0;")
  lab("EPI_DONE")
  e("ret;")

  head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
          ".extern .shared .align 1024 .b8 smem[];", "",
          f".visible .entry {c.name}(",
          "\t.param .u64 p_y, .param .u32 p_m, .param .u64 p_ws,",
          "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_hmap[128], .param .align 64 .b8 p_xmap[128],",
          "\t.param .align 64 .b8 p_ymap[128]", ")", ".maxntid 256, 1, 1", "{"]
  decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
  return "\n".join(head + decl + L + ["}", ""])


COMPILE_LOG = {}


def _helper():  # the PTX-compiler helper: the embedding layer binds its own (_f2_Ptxc) after exec
  raise RuntimeError("no PTX compiler helper bound")


class _Driver:
  def __init__(self):
    lib = ctypes.CDLL("libcuda.so.1")
    vp, ci, cu, u64, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint64, ctypes.c_uint32

    def fn(name, argtypes):
      f = getattr(lib, name)
      f.restype, f.argtypes = ci, argtypes
      return f
    self.cuModuleLoadData = fn("cuModuleLoadData", [ctypes.POINTER(vp), ctypes.c_char_p])
    self.cuModuleGetFunction = fn("cuModuleGetFunction", [ctypes.POINTER(vp), vp, ctypes.c_char_p])
    self.cuFuncSetAttribute = fn("cuFuncSetAttribute", [vp, ci, ci])
    self.cuFuncGetAttribute = fn("cuFuncGetAttribute", [ctypes.POINTER(ci), ci, vp])
    self.cuLaunchKernel = fn("cuLaunchKernel", [vp, cu, cu, cu, cu, cu, cu, cu, vp, ctypes.POINTER(vp),
                                                ctypes.POINTER(vp)])
    self.cuTensorMapEncodeTiled = fn("cuTensorMapEncodeTiled", [vp, ci, cu, vp, ctypes.POINTER(u64),
                                                                ctypes.POINTER(u64), ctypes.POINTER(u32),
                                                                ctypes.POINTER(u32), ci, ci, ci, ci])
    self.cuGetErrorName = fn("cuGetErrorName", [ci, ctypes.POINTER(ctypes.c_char_p)])

  def check(self, r, what):
    if r:
      s = ctypes.c_char_p()
      self.cuGetErrorName(r, ctypes.byref(s))
      raise RuntimeError(f"{what}: CUDA driver error {r} ({(s.value or b'?').decode()})")


_DRV = None


def _drv():
  global _DRV
  if _DRV is None:
    torch.zeros(1, device="cuda")
    _DRV = _Driver()
  return _DRV


class _TensorMap:
  """CUtensorMap for a row-major bf16 [rows, cols] tensor: box [box_rows x box_cols], swizzle 3 = 128B / 0 = none,"""

  def __init__(self, t, box_rows, box_cols=64, swizzle=3):
    rows, cols = t.shape
    self._buf = ctypes.create_string_buffer(128 + 64)
    self.addr = (ctypes.addressof(self._buf) + 63) & ~63
    _drv().check(_drv().cuTensorMapEncodeTiled(
        ctypes.c_void_p(self.addr), 9, 2, ctypes.c_void_p(t.data_ptr()), (ctypes.c_uint64 * 2)(cols, rows),
        (ctypes.c_uint64 * 1)(cols * 2), (ctypes.c_uint32 * 2)(box_cols, box_rows), (ctypes.c_uint32 * 2)(1, 1),
        0, swizzle, 3, 0), "cuTensorMapEncodeTiled")


_FUNCS = {}


def _function(c: Cfg):
  """Compile (once per config and process) and return (CUfunction, module, registers)."""
  f = _FUNCS.get(c)
  if f is not None:
    return f
  d = _drv()
  ptx = gen(c)
  try:
    major, minor = torch.cuda.get_device_capability()
    image, info = _helper().ptx_to_cubin(ptx, [f"--gpu-name=sm_{major}{minor}a", "-O3"])
    COMPILE_LOG[c.name] = ("nvPTXCompiler", info)
  except Exception as ex:
    image = ptx.encode() + b"\0"
    COMPILE_LOG[c.name] = ("driver JIT", str(ex)[:300])
  mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
  d.check(d.cuModuleLoadData(ctypes.byref(mod), image), f"cuModuleLoadData {c.name}")
  d.check(d.cuModuleGetFunction(ctypes.byref(fn), mod, c.name.encode()), f"cuModuleGetFunction {c.name}")
  d.check(d.cuFuncSetAttribute(fn, 8, c.SMEM), "max dynamic smem")
  nr = ctypes.c_int()
  d.cuFuncGetAttribute(ctypes.byref(nr), 4, fn)
  _FUNCS[c] = (fn, mod, nr.value)
  return _FUNCS[c]


CONFIGS = {(2304, 8192): dict(P1=60, XD=4)}


class Packed:
  """Prepared qkv weights: W repacked tile-major (the same BF16 values), its two TMA maps, the L2 exchange slots and"""

  def __init__(self, w, cfg):
    self.N, self.K = w.shape
    self.cfg = c = Cfg(N=self.N, K=self.K, **cfg)
    c.check()
    nsm = torch.cuda.get_device_properties(w.device).multi_processor_count
    assert nsm >= c.GRID, f"{c.GRID} CTAs need {c.GRID} SMs (one CTA per SM), the device has {nsm}"
    self.w = (w.contiguous().view(self.N // c.BW, c.BW, self.K // 64, 64).permute(0, 2, 1, 3).contiguous()
              .view(-1, 64))
    self.wmap = _TensorMap(self.w, c.BW)
    self.hmap = _TensorMap(self.w, c.BH)
    self.ws = torch.empty(c.WS_FLOATS, dtype=torch.float32, device=w.device)
    self.ws.view(torch.int32).fill_(SENT - (1 << 32))
    self.fn = _function(c)


def prepare_weights(w, cfg=None, out_dtypes=("bf16",), m=256):
  """W [N, K] bf16 -> Packed (cfg: dict of Cfg fields; default CONFIGS[(N, K)], for 128 < m <= 256). BF16 output"""
  assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_cuda
  assert tuple(out_dtypes) == ("bf16",), "BF16 output only"
  if cfg is None:
    assert 128 < m <= 256, f"no config for m = {m}"
    cfg = CONFIGS.get(tuple(w.shape))
    assert cfg is not None, f"no tuned config for {tuple(w.shape)}"
  return Packed(w, cfg)


def gemm(x, p: Packed, out=None, out_dtype=torch.bfloat16):
  """y = x @ W^T for x [M, K] bf16 contiguous (M <= 256), FP32 accumulation, BF16 out; one kernel launch on the"""
  m, k = x.shape
  c = p.cfg
  assert out_dtype == torch.bfloat16 and k == p.K and x.dtype == torch.bfloat16 and m <= 64 * c.MT
  assert x.is_contiguous()
  fn = p.fn[0]
  y = out if out is not None else torch.empty((m, p.N), dtype=torch.bfloat16, device=x.device)
  assert y.is_contiguous() and y.shape == (m, p.N) and y.dtype == torch.bfloat16
  if m == 0:
    return y
  xmap = _TensorMap(x, 64)
  ymap = _TensorMap(y, 64, c.BH, 0)
  args = [ctypes.c_uint64(y.data_ptr()), ctypes.c_uint32(m), ctypes.c_uint64(p.ws.data_ptr())]
  ptrs = (ctypes.c_void_p * 7)(*[ctypes.addressof(a) for a in args], p.wmap.addr, p.hmap.addr, xmap.addr, ymap.addr)
  _drv().check(_drv().cuLaunchKernel(fn, c.GRID, 1, 1, 256, 1, 1, c.SMEM,
                                     ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None),
               "cuLaunchKernel")
  return y
'''
_QX_STATS = {}


def _qx_build(st):
	_QX_STATS.clear()
	try:
		f2 = st.get("f2")
		if f2 is None or (_QX_T, "qkv") not in f2:
			raise RuntimeError("no F2 (256, qkv) route to replace")
		if _qx_hashlib.sha256(_QX_SRC.encode()).hexdigest() != _QX_SHA:
			raise RuntimeError("qkv256 module source does not match its recorded sha256")
		ns = {"__name__": "okc_decode_qx_qkv256"}
		exec(compile(_QX_SRC, "<okc_qkv256_mx.py, sha256 5a1e8ae6>", "exec"), ns)
		ns["_helper"] = lambda: _f2_Ptxc()
		W = st["qkv"]
		packed = ns["prepare_weights"](W, m=_QX_T)
		fn = (lambda g, p: lambda x: g(x, p))(ns["gemm"], packed)
		gen = torch.Generator(device=W.device)
		gen.manual_seed(20261029 + _QX_T)
		x = torch.randn(_QX_T, W.shape[1], generator=gen, device=W.device).to(torch.bfloat16)
		ref = x.double() @ W.double().t()
		y1 = fn(x)
		y2 = fn(x)
		torch.cuda.synchronize()
		err = float((y1.double() - ref).norm() / ref.norm())
		if not err < 5e-3:
			raise RuntimeError(f"selftest relative L2 {err:.2e} >= 5e-3")
		if not torch.equal(y1, y2):
			raise RuntimeError("selftest: two calls differ")
		f2[(_QX_T, "qkv")] = fn
		_QX_STATS.update(selftest_rel_l2=err, compiler=ns["COMPILE_LOG"].get(packed.cfg.name, ("?",))[0],
			regs=packed.fn[2])
	except Exception as ex:
		_QX_STATS["error"] = repr(ex)[:300]
	print("qx route:", f"{_QX_T}:qkv:" + (f"mx {_QX_STATS['selftest_rel_l2']:.1e} {_QX_STATS['compiler']}"
		if "error" not in _QX_STATS else "OFF " + _QX_STATS["error"][:160]),
		flush=True)


_qx_previous_prepare = prepare


def prepare(weights):
	st = _qx_previous_prepare(weights)
	_qx_build(st)
	torch.cuda.synchronize()
	return st


# ---- SC6: George Wu's (team GeorgeWu1204) 6-bit block-scale fields for moe_mid and gm_bs1 (quettaflop/muse-challenge
# @ 2f54c28, design/opt/sc6s; the host side ported from his sub_v19.py). Per expert and tensor, base = the minimum
_S6_STATS = {}
_S6_UNIT = 35840


def _s6_bases(*sfs):
	out = []
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8).reshape(sf.shape[0], -1)
		lo, hi = b.amin(1).long(), b.amax(1).long()
		base = lo & ~7
		if bool(((lo < 0x08) | (hi > 0x7E) | (hi - base > 63)).any()):
			return None
		out.append(base)
	return out


def _s6_gs(gs, base):
	"""the expert's global scale times 2^(base/8 - 8), exactly (a power-of-two scaling of a normal fp32), or None."""
	g = gs.float().contiguous()
	r = torch.ldexp(g, (base // 8 - 8).to(g.device).float())
	back = torch.ldexp(r, (8 - base // 8).to(g.device).float())
	tiny = torch.finfo(torch.float32).tiny
	ok = torch.isfinite(r) & (back == g) & ((r == 0) | (r.abs() >= tiny)) & ((g == 0) | (g.abs() >= tiny))
	return r if bool(ok.all()) else None


def _s6_scales(sf, rows, base):
	"""sf fp8 [R0, K/16] -> per 16-row block 3072 B: words W [warp 16][lane 32] (2 KB) then halves H [warp][lane] (1 KB)."""
	s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64) - int(base)
	nb = s.shape[0] // 16
	f = s.view(nb, 2, 8, 8, 2, 4, 4).permute(0, 3, 4, 2, 6, 5, 1).reshape(nb, 16, 32, 4, 2)
	W = (f[..., 0, 0] | f[..., 1, 0] << 6 | (f[..., 2, 0] & 15) << 12 | f[..., 0, 1] << 16 | f[..., 1, 1] << 22
		| (f[..., 2, 1] & 15) << 28)
	H = (f[..., 2, 0] >> 4) | f[..., 3, 0] << 2 | (f[..., 2, 1] >> 4) << 8 | f[..., 3, 1] << 10
	W = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).contiguous().view(torch.uint8).view(nb, 2048)
	H = torch.where(H >= 2 ** 15, H - 2 ** 16, H).to(torch.int16).contiguous().view(torch.uint8).view(nb, 1024)
	return torch.cat([W, H], dim=1).contiguous().view(-1)


def _s6_unit_order(codes, scales):
	"""Per 16-row block: its 32 KB of codes followed by its SC6 scales (one bulk copy per unit)."""
	nblk = codes.numel() // (8 * 8 * 32 * 4)
	c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
	s = scales.contiguous().view(nblk, scales.numel() // nblk)
	return torch.cat([c, s], dim=1).contiguous().view(-1)




def _gm_attach(weights, st):
	w = st.get("ma_w")
	if not _MA_SFX or w is None or len(w) < 14:
		return {}, "base moe kernels not in use (no PRMT scale decode / WGS copies): Marlin as before"
	if "moe_main" in _GM_SWAPPED and not globals().get("_S6W_ON"):
		_gm_s4_inplace(w[12], 9216, 8192)
		_gm_s4_inplace(w[13], 9216, 8192)
	if "moe_mid" in _GM_SWAPPED:
		mid = list(w[:14])
		ok = False
		try:
			nb = 32
			bases = _s6_bases(weights["w13_sf"][:nb], weights["w2_sf"][:nb])
			ga = gb = None
			if bases is not None:
				ga, gb = _s6_gs(w[2][:nb], bases[0]), _s6_gs(w[5][:nb], bases[1])
			if ga is None or gb is None:
				raise RuntimeError("sc6: a per-expert base or folded global scale is not exact")
			I = H = 4096
			rb = torch.arange(I // 8, device=weights["w13"].device)
			gg = torch.arange(8, device=weights["w13"].device)
			rowsA = torch.stack((8 * rb[:, None] + gg[None, :], I + 8 * rb[:, None] + gg[None, :]), 1).reshape(-1)
			rowsB = torch.arange(H, device=weights["w2"].device)
			uA = torch.cat([_s6_unit_order(_pack_codes(weights["w13"][e].view(torch.uint8), rowsA),
				_s6_scales(weights["w13_sf"][e], rowsA, int(bases[0][e])))
				for e in range(nb)])
			uB = torch.cat([_s6_unit_order(_pack_codes(weights["w2"][e].view(torch.uint8), rowsB),
				_s6_scales(weights["w2_sf"][e], rowsB, int(bases[1][e])))
				for e in range(nb)])
			mid[10] = _gm_s4_inplace(uA, _S6_UNIT, 32768)
			mid[11] = _gm_s4_inplace(uB, _S6_UNIT, 32768)
			mid[2], mid[5] = ga, gb
			ok = True
		except Exception as ex:
			_S6_STATS["error"] = repr(ex)[:200]
		if not ok:
			mid[10] = _gm_s4_inplace(w[10].clone(), 36864, 32768)
			mid[11] = _gm_s4_inplace(w[11].clone(), 36864, 32768)
		del w[14:]
		w.append(mid)
		_S6_STATS["on"] = ok
		print("sc6 route: moe_mid + gm_bs1 " + ("6-bit scale fields" if ok else
			"OFF 8-bit (" + _S6_STATS.get("error", "") + ")"), flush=True)
	res = _gm_selftest(weights, st)
	_check_guards()
	return res, None


# ---- SC6 (WGS): George Wu's (team GeorgeWu1204) 6-bit block-scale fields for the WGS kernel (quettaflop/muse-challenge
# @ 2f54c28, design/opt/sc6l; the host side ported from his sub_v19.py). Per expert and tensor, base = min(0x40,
_S6W_ON = True


def _wg6_place():
	M32 = 0xFFFFFFFF

	def prmt(x, y, sel):
		by = [(x >> (8 * k)) & 255 for k in range(4)] + [(y >> (8 * k)) & 255 for k in range(4)]
		return sum(by[(sel >> (4 * k)) & 7] << (8 * k) for k in range(4))
	views = [lambda a, b, c: (a * 16) & M32, lambda a, b, c: a >> 2, lambda a, b, c: (b * 4) & M32,
		lambda a, b, c: b >> 6, lambda a, b, c: c >> 4, lambda a, b, c: ((c >> 10) | (c << 22)) & M32,
		lambda a, b, c: prmt(a, b, 0x7341), lambda a, b, c: prmt(c, b, 0x6250)]
	place = {}
	for i, v in enumerate(views):
		for w in range(3):
			for p in range(32):
				ws = [0, 0, 0]
				ws[w] = 1 << p
				r = v(*ws) & 0x03F003F0
				for h in range(2):
					for k in range(6):
						if r >> (4 + 16 * h + k) & 1:
							place[(i, h, k)] = (w, p)
	assert len(place) == 96 and len(set(place.values())) == 96, "SC6 WGS tiling"
	return place


_WG6_PLACE = _wg6_place()


def _wg6_base(sf):
	b = sf.contiguous().view(torch.uint8)
	lo, hi = int(b.min()), int(b.max())
	base = min(0x40, lo & ~7)
	return base if hi - base <= 63 else None


def _wg6_copy(codes, sf, rows, base):
	"""As _wgs_copy (same 8,192 B of codes per piece), with 768 B of scales."""
	wn = _pack_codes_nat(codes, rows)
	R = rows.numel()
	nb, nub = R // 16, R // 256
	w = wn.view(nb, 8, 8, 8, 4, 4)
	w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32)
	w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64) - base
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
	f = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 4, 8, 2, 8, 2)
	words = torch.zeros(f.shape[:5] + (2, 3), dtype=torch.int64, device=f.device)
	for (i, h, k), (wd, p) in _WG6_PLACE.items():
		words[..., wd] |= ((f[..., i, h] >> k) & 1) << p
	words = words.view(nub, 16, 4, 4, 8, 6)
	words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
	r1 = words[..., 0:4].contiguous().view(torch.uint8).view(nub, 16, 4, 512)
	r2 = words[..., 4:6].contiguous().view(torch.uint8).view(nub, 16, 4, 256)
	return torch.cat([cb, r1, r2], dim=3).contiguous().view(-1)


class _gm_MainRoute:
	"""moe_main's launcher; with the WGS SC6 scales it hands the kernel the folded global scales."""
	def __init__(self, ext):
		self.ext = ext

	def okc_set_pdl(self, on):
		self.ext.okc_set_pdl(on)

	def okc_run(self, w, *a):
		g = _S6_STATS.get("wgs_gs")
		if g is not None:
			w = list(w)
			w[2], w[5] = g
		return self.ext.okc_run(w, *a)


_GM_MAIN_WRAP = {}
_s6w_previous_moe = _moe


def _moe(M=None):
	ext = _s6w_previous_moe(M)
	if ext is None or ext.__dict__.get("name") != "moe_main":
		return ext
	r = _GM_MAIN_WRAP.get(id(ext))
	if r is None or r.ext is not ext:
		r = _GM_MAIN_WRAP[id(ext)] = _gm_MainRoute(ext)
	return r


_s6w_previous_attach = _gm_attach


def _gm_attach(weights, st):
	w = st.get("ma_w")
	if _S6W_ON and _MA_SFX and w is not None and len(w) > 13:
		ok = False
		if "moe_main" in _GM_SWAPPED:
			try:
				nb = 32
				bA = [_wg6_base(weights["w13_sf"][e]) for e in range(nb)]
				bB = [_wg6_base(weights["w2_sf"][e]) for e in range(nb)]
				if any(b is None for b in bA) or any(b is None for b in bB):
					raise RuntimeError("sc6/wgs: a scale field does not fit in 6 bits")
				I = H = 4096
				rb = torch.arange(I // 8, device=weights["w13"].device)
				gg = torch.arange(8, device=weights["w13"].device)
				rowsA = torch.stack((8 * rb[:, None] + gg[None, :], I + 8 * rb[:, None] + gg[None, :]), 1).reshape(-1)
				rowsB = torch.arange(H, device=weights["w2"].device)
				uA = torch.cat([_wg6_copy(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e], rowsA, bA[e])
					for e in range(nb)])
				uB = torch.cat([_wg6_copy(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e], rowsB, bB[e])
					for e in range(nb)])
				fa = torch.tensor([2.0 ** (b // 8 - 8) for b in bA], dtype=torch.float32, device=weights["w13"].device)
				fb = torch.tensor([2.0 ** (b // 8 - 8) for b in bB], dtype=torch.float32, device=weights["w2"].device)
				gA = (w[2].float() * fa.view((-1,) + (1,) * (w[2].dim() - 1))).to(w[2].dtype).contiguous()
				gB = (w[5].float() * fb.view((-1,) + (1,) * (w[5].dim() - 1))).to(w[5].dtype).contiguous()
				w[12] = _gm_s4_inplace(uA, 8960, 8192)
				w[13] = _gm_s4_inplace(uB, 8960, 8192)
				_S6_STATS["wgs_gs"] = (gA, gB)
				_S6_STATS["wgs_on"] = True
				ok = True
			except Exception as ex:
				_S6_STATS["wgs_error"] = repr(ex)[:200]
		if not ok:
			_S6_STATS.pop("wgs_gs", None)
			_S6_STATS["wgs_on"] = False
			if "moe_main" in _GM_SWAPPED:
				_gm_s4_inplace(w[12], 9216, 8192)
				_gm_s4_inplace(w[13], 9216, 8192)
		print("sc6/wgs route:", ("moe_main 6-bit scale fields" if ok else
			"OFF 8-bit (" + _S6_STATS.get("wgs_error", "") + ")"), flush=True)
	return _s6w_previous_attach(weights, st)


# bank as gm_bs1 (state["ma_w"][15]) and reuses, with credit, George Wu's (team GeorgeWu1204; quettaflop/muse-challenge,
# branch george/muse_moe_w4a16 @ 2f54c28) unit layout, s4 code decode and 6-bit scale-field decode, his per-warp K split
# of a unit with mma.sync and his cross-expert unit order with the rotated split of the last expert (themselves a port of
# the TINY skinny path of github.com/vjeux/okc-2026 @ f35a41e, muse_moe_w4a16.py, Copyright vjeux, Apache-2.0).
_D1M_STATS = {}
_D1M_LATE = 2
_D1M_PTAG = True
_D1M_DBG = None
_D1M_SPLIT = True


class _d1m_T1:
	def __init__(self, bank, dev):
		self.lay = _px_BUNDLE["layout"]["d1m"]
		self.v = v = self.lay["values"]
		self.m = _px_module("d1m")
		self.f = self.m.fn(("d1m",))
		self.smem = v["smem"]
		self.m.max_dyn_smem(self.f, ("d1m",), self.smem)
		self.nsm = torch.cuda.get_device_properties(dev).multi_processor_count
		self.bank = bank
		self.ctl = _guarded(torch.zeros(16, dtype=torch.int32, device=dev))
		self.inter = _guarded(torch.zeros(8 * D_EXPERT // 2, dtype=torch.int64, device=dev))
		self.ybuf = _guarded(torch.zeros(8 * D_EXPERT, dtype=torch.float32, device=dev))
		self.ssp = _guarded(torch.zeros(8 * self.nsm, dtype=torch.int64, device=dev))
		self.fc = self.m.fn(("d1c",)) if "d1c" in _px_BUNDLE["tables"]["d1m"] else None
		self.sctr = torch.zeros(4, dtype=torch.int64, device=dev)

	def run(self, x, lids, wts, out, pdl=True, spec=True, late=0, c12=None, split=False, ctr=None):
		"""split: rows + sum-of-squares partials only (out untouched); the call counter is c12's (or ctr)."""
		w = self.bank.w
		cnt = c12.ctr if c12 is not None else ctr
		p = dict(wAu=w[10].data_ptr(), wBu=w[11].data_ptr(), gsA=w[2].data_ptr(), gsB=w[5].data_ptr(),
			normw=w[7].data_ptr(), x=x.data_ptr(), ids=lids.data_ptr(), tw=wts.data_ptr(), ctl=self.ctl.data_ptr(),
			inter=self.inter.data_ptr(), ybuf=self.ybuf.data_ptr(), ssp=self.ssp.data_ptr(), out=out.data_ptr(),
			dbg=0 if _D1M_DBG is None else _D1M_DBG.data_ptr(), lo=0, nloc=LOCAL_EXPERTS, zero=0,
			spec_check=1 if spec else 0, late=int(late), use_ptag=0 if c12 is None else 1,
			ptag=0 if c12 is None else c12.ptag.data_ptr(), pctr=0 if cnt is None else cnt.data_ptr(),
			pgain=0 if c12 is None else c12.preexp.data_ptr(), split=1 if split else 0)
		_px_launch(self.f, (self.nsm, 1, 1), self.v["NTHR"], self.smem, [_px_params(self.lay, p)], pdl=bool(pdl))

	def combine(self, lids, wts, out, pdl=True):
		"""The split tail's combine (SPLIT_TAIL.md section 3) into out (BF16 [1, 4096]), after a PDL wait."""
		_px_launch(self.fc, (8, 1, 1), 512, 0, [("u64", self.ybuf.data_ptr()), ("u64", self.ssp.data_ptr()),
			("u64", lids.data_ptr()), ("u64", wts.data_ptr()),
			("u64", out.data_ptr()), ("i32", self.nsm)], pdl=bool(pdl))


def _d1m_selftest(weights, st, d1):
	"""d1m vs gm_bs1 and vs the FP64 product on synthetic one-token routings (1 to 8 local experts), twice each."""
	dev = st["ma_w"][0].device
	bank = d1.bank
	cases, runs = [], []
	for k in range(6):
		x, lids, tw = _gm_inputs(1, dev, 20261031 + 3 * k)
		ref_b = torch.full((1, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
		e = _gb_ext()
		e.okc_set_pdl(0)
		e.okc_run(bank.w, bank.scratch, x, lids, tw, ref_b, 0, LOCAL_EXPERTS, d1.nsm)
		got = []
		for _ in range(2):
			o = torch.full((1, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
			d1.run(x, lids, tw, o, pdl=False, spec=True)
			got.append(o)
		if d1.fc is not None:
			for _ in range(2):
				d1.sctr.add_(d1.nsm)
				o = torch.full((1, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
				d1.run(x, lids, tw, o, pdl=False, spec=True, split=True, ctr=d1.sctr)
				d1.combine(lids, tw, o, pdl=False)
				got.append(o)
		cases.append((x, lids, tw))
		runs.append((ref_b, got))
	torch.cuda.synchronize()
	refs = _gm_reference(weights, cases)
	res = []
	for (ref_b, got), ref in zip(runs, refs):
		rb = float((ref_b.double() - ref).norm() / ref.norm().clamp_min(1e-300))
		for o in got:
			r = float((o.double() - ref).norm() / ref.norm().clamp_min(1e-300)) if bool(torch.isfinite(o).all()) \
				else float("inf")
			res.append((r, rb, float((o.double() - ref_b.double()).norm() / ref_b.double().norm().clamp_min(1e-300))))
		res.append((0.0, rb, 0.0 if all(torch.equal(got[0], g) for g in got[1:]) else float("inf")))
	_check_guards()
	d1.inter.zero_()
	d1.ctl[2:4].zero_()
	d1.ssp.zero_()
	torch.cuda.synchronize()
	return res


_d1m_previous_after_attention = _after_attention


def _after_attention(data, state, o_in, gate, T):
	d1 = state.get("d1m_t1")
	if (d1 is None or T != 1 or gate is not None or state.get("c12_t1") is None
		or not _c12_T1.eligible(o_in, data["stream"], data["local_start"])):
		_C12V_ARM[0] = 0
		return _d1m_previous_after_attention(data, state, o_in, gate, T)
	moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
		marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
	if moe != "agent":
		_C12V_ARM[0] = 0
		return _d1m_previous_after_attention(data, state, o_in, gate, T)
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	gv = state.get("gluev2", {})
	v2 = gv.get(T, gv.get(_bucket(T), False)) if FORCE_GLUEV2 is None else FORCE_GLUEV2
	_C12V_ARM[0] = 1
	s1, xm, wts, ids, lids, _fold = state["c12_t1"](o_in, data["stream"], data["local_start"])
	_C12V_ARM[0] = 0
	m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	use_c12 = _D1M_PTAG and _pdl(T)
	split = _D1M_SPLIT and use_c12 and d1.fc is not None
	d1.run(xm, lids, wts, m, pdl=_pdl(T), spec=True, late=_D1M_LATE, c12=state["c12_t1"] if use_c12 else None,
		split=split)
	if split:
		d1.combine(lids, wts, m, pdl=_pdl(T))
	wu = state["unpool_slice"]
	P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if v2:
		fbuf = torch.zeros((T, HIDDEN), **f32)
		sums2 = torch.zeros((T, 4), **f32)
		BC2 = 1024
		_bnd2_sums[T, HIDDEN // BC2](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], fbuf, sums2,
			BC=BC2, num_warps=8)
		_bnd2_apply[T, HIDDEN // BC2](fbuf, sums2, s1, state["gate2"], state["gate2"], state["g_next"], s2, out,
			N=HIDDEN, BC=BC2, num_warps=8)
	else:
		_boundary2[T,](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"], s2, out,
			num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return (out, s2, ids)


_d1m_previous_prepare = prepare


def prepare(weights):
	st = _d1m_previous_prepare(weights)
	st["d1m_t1"] = None
	try:
		w = st.get("ma_w") or []
		bank = w[15] if len(w) > 15 and isinstance(w[15], _gb_Bank) else None
		if bank is None or not bank.ok.get((1, 4)) or not _S6_STATS.get("on") or st.get("c12_t1") is None:
			raise RuntimeError("no checked gm_bs1 SC6 bank or no c12 launch")
		d1 = _d1m_T1(bank, w[0].device)
		res = _d1m_selftest(weights, st, d1)
		worst = max(r for r, _, _ in res)
		base = max(b for _, b, _ in res)
		vs = max(v for _, _, v in res)
		_D1M_STATS.update(rel=worst, base=base, vs_gm=vs)
		if not (worst <= _GB_TOL and all(r <= 1.10 * b + 1e-6 for r, b, _ in res) and vs <= 1e-2):
			raise RuntimeError(f"selftest rel {worst:.3g} (gm_bs1 {base:.3g}, vs gm_bs1 {vs:.3g})")
		st["d1m_t1"] = d1
	except Exception as ex:
		_D1M_STATS["error"] = repr(ex)[:200]
	print("d1m route: " + (f"T=1 experts on d1m{' (split tail)' if _D1M_SPLIT and st['d1m_t1'].fc is not None else ''} "
		f"(max_rel={_D1M_STATS['rel']:.2e}, gm_bs1 {_D1M_STATS['base']:.2e}, "
		f"vs gm_bs1 {_D1M_STATS['vs_gm']:.1e})" if st["d1m_t1"] is not None
		else "OFF -> gm_bs1 (" + _D1M_STATS.get("error", "") + ")"), flush=True)
	return st

_TK_TOL = 1e-2
_TK_STATS = {}
_TK_DBG = None
_TK_ARM = [None]
_TK_SPLIT_PEND = [None]


class _tk_T1:
	def __init__(self, st):
		self.lay = _px_BUNDLE["layout"]["tk"]
		self.v = self.lay["values"]
		self.m = _px_module("tk")
		self.f = self.m.fn(("t1",))
		self.m.max_dyn_smem(self.f, ("t1",), self.v["smem"])
		dev = st["unpool_slice"].device
		self.urows = st["unpool_slice"].contiguous()
		self.ab2 = _nt_ab(st["gate2"])
		self.gpost = st["g_postffn"].contiguous()
		self.gnext = st["g_next"].contiguous()
		if (self.urows.shape != (1024, 4096) or self.urows.dtype != torch.bfloat16 or self.ab2 is None
			or self.gpost.dtype != torch.bfloat16 or self.gnext.dtype != torch.bfloat16
			or self.gpost.numel() != HIDDEN or self.gnext.numel() != HIDDEN
			or any(t.data_ptr() % 16 for t in (self.urows, self.ab2, self.gpost, self.gnext))):
			raise RuntimeError("tk: unexpected unpooler slice / boundary-2 inputs")
		self.split = int(self.v.get("SPLIT", 0))
		self.usk = self.pwk = None
		if int(self.v.get("SK", 0)):
			k = torch.arange(8)
			e_off = torch.tensor([0, 1, 8, 9, 16, 17, 24, 25])
			perm = (2 * torch.arange(4).view(4, 1) + e_off.view(1, 8)).reshape(32).to(dev)
			self.usk = self.urows.view(1024, 128, 32)[:, :, perm].permute(1, 0, 2).contiguous()
			self.pwk = _guarded(torch.zeros(128 * 128 * 8, dtype=torch.int64, device=dev))
			del k
		self.fw = _guarded(torch.zeros(512 * int(self.v.get("REPL", 1)), dtype=torch.int64, device=dev))
		self.pw = _guarded(torch.zeros(144, dtype=torch.int64, device=dev))
		self.gen = _guarded(torch.zeros(4, dtype=torch.int32, device=dev))

	@staticmethod
	def eligible(m, s1, hid, s2):
		return (m.dtype == torch.bfloat16 and m.numel() == D_EXPERT and m.is_contiguous() and m.data_ptr() % 16 == 0
			and s1.dtype == torch.float32 and s1.numel() == HIDDEN and s1.is_contiguous() and s1.data_ptr() % 16 == 0
			and s2.dtype == torch.float32 and s2.numel() == HIDDEN and s2.is_contiguous() and s2.data_ptr() % 16 == 0
			and hid.dtype == torch.bfloat16 and hid.numel() == HIDDEN and hid.is_contiguous()
			and hid.data_ptr() % 16 == 0)

	def run(self, m, s1, hid, s2, pdl=True, sp=None):
		"""sp (split builds): (ybuf FP32 [8 * 4096], ss FP32 [8 * G], lids int32 [8], wts FP32 [8], G) of the expert"""
		if bool(self.split) != (sp is not None):
			raise RuntimeError("tk: split build / call mismatch")
		p = dict(m=0 if m is None else m.data_ptr(), urows=self.urows.data_ptr(), s1=s1.data_ptr(), ab2=self.ab2.data_ptr(),
			gpost=self.gpost.data_ptr(), gnext=self.gnext.data_ptr(), fw=self.fw.data_ptr(),
			pw=self.pw.data_ptr(), gen=self.gen.data_ptr(), s2=s2.data_ptr(), hid=hid.data_ptr(),
			dbg=0 if _TK_DBG is None else _TK_DBG.data_ptr())
		if sp is not None:
			p.update(ybuf=sp[0].data_ptr(), ssw=sp[1].data_ptr(), lids=sp[2].data_ptr(), wts=sp[3].data_ptr(), G=int(sp[4]))
		if self.usk is not None:
			p.update(usk=self.usk.data_ptr(), pwk=self.pwk.data_ptr())
		_px_launch(self.f, (128, 1, 1), self.v["NT"], self.v["smem"], [_px_params(self.lay, p)], pdl=bool(pdl))


class _tk_Deferred:
	"""S of a deferred dense(m, unpool_slice, 1, ..., "un"): the next _boundary2 launch runs tk on P = m (or, for a split"""

	def __init__(self, tk, sp=None):
		self.tk, self.sp = tk, sp


class _tk_d1m_T1(_d1m_T1):
	"""The d1m route (d1-moe's d1m kernel and split tail, unchanged) once a split tk is on: combine() inside a T = 1"""

	def combine(self, lids, wts, out, pdl=True):
		tk = _TK_ARM[0]
		if (tk is not None and tk.split and _TK_SPLIT_PEND[0] is None and lids.dtype == torch.int32
			and lids.numel() == 8 and lids.is_contiguous() and lids.data_ptr() % 16 == 0 and wts.dtype == torch.float32
			and wts.numel() == 8 and wts.is_contiguous() and wts.data_ptr() % 16 == 0 and self.nsm <= 160):
			_TK_SPLIT_PEND[0] = (tk, self, lids, wts, out)
			return None
		return _d1m_T1.combine(self, lids, wts, out, pdl=pdl)


_tk_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	pend = _TK_SPLIT_PEND[0]
	if pend is not None:
		if not (name == "un" and T == 1 and state is not None and w is state.get("unpool_slice") and x is pend[4]):
			raise RuntimeError("tk: a deferred split combine was not followed by the unpooler of its output")
		_TK_SPLIT_PEND[0] = None
		_TK_ARM[0] = None
		tk, d1, lids, wts = pend[0], pend[1], pend[2], pend[3]
		return x, _tk_Deferred(tk, (d1.ybuf, d1.ssp.view(torch.float32), lids, wts, d1.nsm))
	tk = _TK_ARM[0]
	if (tk is not None and not tk.split and name == "un" and T == 1 and state is not None and w is state.get("unpool_slice")
		and x.dtype == torch.bfloat16 and x.numel() == D_EXPERT and x.is_contiguous() and x.data_ptr() % 16 == 0):
		_TK_ARM[0] = None
		return x, _tk_Deferred(tk)
	return _tk_previous_dense(x, w, T, state, name)


_tk_previous_boundary2 = _boundary2


def _tk_boundary2(P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=False, launch_pdl=False, **kw):
	if isinstance(S, _tk_Deferred):
		if not (T == 1 and NU == 1024 and _tk_T1.eligible(P, S1, HOUT, SOUT)):
			raise RuntimeError("tk: deferred unpooler with an unexpected boundary-2 call")
		S.tk.run(None if S.sp is not None else P, S1, HOUT, SOUT, pdl=bool(launch_pdl), sp=S.sp)
		return
	_tk_previous_boundary2[T,](P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=USE_PDL,
		launch_pdl=launch_pdl, **kw)


_boundary2 = _NtKernel("_boundary2", _tk_boundary2)
_tk_previous_after_attention = _after_attention


def _after_attention(data, state, o_in, gate, T):
	tk = state.get("tk_t1") if T == 1 else None
	if tk is None:
		return _tk_previous_after_attention(data, state, o_in, gate, T)
	_TK_ARM[0] = tk
	try:
		out = _tk_previous_after_attention(data, state, o_in, gate, T)
	finally:
		_TK_ARM[0] = None
	if _TK_SPLIT_PEND[0] is not None:
		_TK_SPLIT_PEND[0] = None
		raise RuntimeError("tk: a deferred split combine was never consumed")
	return out


def _tk_selftest(st, tk, d1=None):
	"""tk vs the chain (sk2 unpooler + nt_boundary_k) on synthetic rows; launches must reproduce bitwise. A split build"""
	dev = st["unpool_slice"].device
	g = torch.Generator(device=dev).manual_seed(20261031)
	if tk.split and (d1 is None or d1.fc is None):
		raise RuntimeError("split build without a split-capable d1m route")
	if not tk.split:
		d1 = None
	saved = (d1.ybuf.clone(), d1.ssp.clone()) if d1 is not None else None
	worst = 0.0
	try:
		for it in range(3):
			s1 = torch.randn((1, HIDDEN), generator=g, device=dev, dtype=torch.float32)
			sp = None
			if d1 is not None:
				G = d1.nsm
				nloc = (2, 3, 5)[it]
				perm = torch.randperm(32, generator=torch.Generator().manual_seed(77 + it))[:nloc].tolist()
				lids = torch.full((1, 8), -1, dtype=torch.int32, device=dev)
				slots = torch.randperm(8, generator=torch.Generator().manual_seed(99 + it))[:nloc].tolist()
				for sl, e in zip(slots, perm):
					lids[0, sl] = e
				wts = torch.rand((1, 8), generator=g, device=dev, dtype=torch.float32) * 0.3
				d1.ybuf.view(8, D_EXPERT).copy_(torch.randn((8, D_EXPERT), generator=g, device=dev) * 0.05)
				ssv = d1.ssp.view(torch.float32)[:8 * G].view(8, G)
				ssv.copy_((d1.ybuf.view(8, D_EXPERT) ** 2).sum(1, keepdim=True).expand(8, G) / G
					* (0.5 + torch.rand((8, G), generator=g, device=dev)))
				m = torch.full((1, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
				d1.combine(lids, wts, m, pdl=False)
				sp = (d1.ybuf, d1.ssp.view(torch.float32), lids, wts, G)
			else:
				m = (torch.randn((1, D_EXPERT), generator=g, device=dev) * 0.05).to(torch.bfloat16)
			P, S = _tk_previous_dense(m, st["unpool_slice"], 1, st, "un")
			ref_s = torch.empty((1, HIDDEN), device=dev, dtype=torch.float32)
			ref_o = torch.empty((1, HIDDEN), device=dev, dtype=torch.bfloat16)
			_tk_previous_boundary2[1,](P, S, 1, st["unpool_slice"].shape[0], s1, st["gate2"], st["gate2"], st["g_postffn"],
				st["g_next"], ref_s, ref_o, num_warps=16, USE_PDL=False, launch_pdl=False)
			outs = []
			for _ in range(2):
				out = torch.full((1, HIDDEN), float("nan"), device=dev, dtype=torch.bfloat16)
				s2 = torch.full((1, HIDDEN), float("nan"), device=dev, dtype=torch.float32)
				tk.run(None if sp is not None else m, s1, out, s2, pdl=False, sp=sp)
				outs.append((out, s2))
			torch.cuda.synchronize()
			if not (torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])):
				return float("inf")
			for a, b in ((outs[0][0].double(), ref_o.double()), (outs[0][1].double(), ref_s.double())):
				if not bool(torch.isfinite(a).all()):
					return float("inf")
				worst = max(worst, float((a - b).norm() / b.norm().clamp_min(1e-300)))
	finally:
		if saved is not None:
			d1.ybuf.copy_(saved[0])
			d1.ssp.copy_(saved[1])
			torch.cuda.synchronize()
	_check_guards()
	return worst


_tk_previous_prepare = prepare


def prepare(weights):
	st = _tk_previous_prepare(weights)
	st["tk_t1"] = None
	try:
		tk = _tk_T1(st)
		d1 = None
		if tk.split:
			d0 = st.get("d1m_t1")
			if d0 is None or d0.fc is None:
				raise RuntimeError("split build without a split-capable d1m route")
			d1 = _tk_d1m_T1(d0.bank, st["unpool_slice"].device)
			res = _d1m_selftest(weights, st, d1)
			if not (max(r for r, _, _ in res) <= _GB_TOL and all(r <= 1.10 * b + 1e-6 for r, b, _ in res)
				and max(v for _, _, v in res) <= 1e-2):
				raise RuntimeError("d1m selftest of the tk-aware d1m route failed")
		err = _tk_selftest(st, tk, d1)
		_TK_STATS["selftest_rel"] = err
		if not err <= _TK_TOL:
			raise RuntimeError(f"selftest rel L2 {err:.3g} > {_TK_TOL}")
		st["tk_t1"] = tk
		if d1 is not None:
			st["d1m_t1"] = d1
	except Exception as ex:
		_TK_STATS["error"] = repr(ex)[:200]
	print("tk route: " + (f"T=1 {'split-tail combine + ' if st['tk_t1'] is not None and st['tk_t1'].split else ''}"
		f"unpooler slice + boundary 2 in one launch (selftest rel {_TK_STATS.get('selftest_rel', 0):.2e})"
		if st["tk_t1"] is not None else "OFF (" + _TK_STATS.get("error", "") + ")"), flush=True)
	return st


_RF3 = [None]
_RF3_STATS = {}


def _rf3_pack(w):
	"""FP32 router W [256, 8192] -> hi + lo BF16, per (row group rg, k-block kb) one 16 KB chunk [hi 64 x 64 | lo 64 x 64]"""
	hi = w.to(torch.bfloat16)
	lo = (w - hi.float()).to(torch.bfloat16)
	t = torch.stack([hi, lo], 0).view(2, 4, 64, 128, 64).permute(1, 3, 0, 2, 4).contiguous()
	t = t.view(4, 128, 2, 64, 8, 8)
	rr = torch.arange(64, device=w.device).view(64, 1)
	ch = torch.arange(8, device=w.device).view(1, 8)
	idx = (ch ^ (rr % 8)).view(1, 1, 1, 64, 8, 1).expand(4, 128, 2, 64, 8, 8)
	out = torch.empty_like(t)
	out.scatter_(4, idx, t)
	return out.view(-1).contiguous()


class _rf3_Mod:
	SMEM = {16: 149504, 32: 165888}

	def __init__(self, router):
		m = _px_module("row")
		self.fr = {T: m.fn((f"t{T}",)) for T in (16, 32)}
		for T in (16, 32):
			m.max_dyn_smem(self.fr[T], ("row", T), self.SMEM[T])
		self.lay = _px_BUNDLE["layout"]["gtr2"]
		self.fg = _px_module("gtr2").fn(("route",))
		dev = router.device
		self.wp = _rf3_pack(router.float())
		self.ws = _guarded(torch.zeros(16 * 32 * 256, dtype=torch.float32, device=dev))
		self.cnt = _guarded(torch.zeros(64, dtype=torch.int32, device=dev))

	def router(self, h, T, pdl):
		xm = _px_tmap(h.data_ptr(), (8192, T), (8192 * 2,), (64, T))
		_px_launch(self.fr[T], (64, 1, 1), 192, self.SMEM[T],
			[("u64", self.ws.data_ptr()), ("u64", self.cnt.data_ptr()), ("u32", T), ("u64", self.wp.data_ptr()), xm],
			pdl=bool(pdl))

	def route(self, pooled, bias, gpre, ids, wts, xm, ls, lids, T, pdl):
		p = dict(pooled=pooled.data_ptr(), logits=self.ws.data_ptr(), bias=bias.data_ptr(), gpre=gpre.data_ptr(),
			ids=ids.data_ptr(), wts=wts.data_ptr(), xout=xm.data_ptr(), ls=ls.data_ptr(), lids=lids.data_ptr())
		_px_launch(self.fg, (T, 1, 1), 288, 0, [_px_params(self.lay, p)], pdl=bool(pdl))


def _rf3_ok(h, pooled, T):
	return (h.dtype == torch.bfloat16 and h.is_contiguous() and h.numel() == T * HIDDEN and h.data_ptr() % 16 == 0
		and pooled.dtype == torch.bfloat16 and pooled.is_contiguous() and pooled.numel() >= T * D_EXPERT
		and pooled.data_ptr() % 16 == 0)


def _rf3_selftest(st, r):
	"""row + gtr2 vs ro + nt_route_k on synthetic h / pooled rows (T = 16 / 32): xm and lids bitwise, ids equal,"""
	dev = st["bias"].device
	g = torch.Generator(device=dev).manual_seed(20261101)
	ext = _nt_ext()
	for T in (16, 32):
		h = (torch.randn((T, HIDDEN), device=dev, generator=g) * 0.6).to(torch.bfloat16)
		pooled = (torch.randn((T, D_EXPERT), device=dev, generator=g) * 0.5).to(torch.bfloat16)
		ls = torch.tensor([64], device=dev, dtype=torch.int32)
		outs = []
		for use in (False, True, True):
			ids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
			lids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
			wts = torch.full((T, 8), float("nan"), device=dev)
			xm = torch.full((T, D_EXPERT), float("nan"), device=dev).to(torch.bfloat16)
			if use:
				r.ws.fill_(float("nan"))
				r.router(h, T, False)
				r.route(pooled, st["bias"], st["g_preexp"], ids, wts, xm, ls, lids, T, False)
			else:
				logits = _bfp_gemm(st, "router", h, T, N_EXPERTS, HIDDEN)
				ext.nt_route(pooled, logits, 1, T, 1, st["bias"], st["g_preexp"], ids, wts, xm, ls, lids, 0)
			outs.append((ids, wts, xm, lids))
		torch.cuda.synchronize()
		ref, a, b = outs
		if not (torch.equal(a[0], b[0]) and torch.equal(a[1].view(torch.int32), b[1].view(torch.int32))
			and torch.equal(a[2].view(torch.int16), b[2].view(torch.int16)) and torch.equal(a[3], b[3])):
			raise RuntimeError(f"rf3: T={T} not repeatable")
		if not (torch.equal(a[0], ref[0]) and torch.equal(a[3], ref[3])
			and torch.equal(a[2].view(torch.int16), ref[2].view(torch.int16))):
			raise RuntimeError(f"rf3: T={T} ids / lids / xm differ from ro + nt_route_k")
		rel = ((a[1] - ref[1]).abs() / ref[1].abs().clamp_min(1e-30)).max().item()
		if not rel <= 1e-5:
			raise RuntimeError(f"rf3: T={T} weights differ by {rel:.2e}")


_rf3_previous_prepare = prepare


def prepare(weights):
	st = _rf3_previous_prepare(weights)
	_RF3[0] = None
	_RF3_STATS.clear()
	try:
		r = _rf3_Mod(weights["router"])
		_rf3_selftest(st, r)
		_RF3[0] = r
		_RF3_STATS.update(status="ON (T = 16 / 32: router first without its in-kernel reduction, early top-8)")
	except Exception as ex:
		_RF3_STATS.update(status="OFF " + repr(ex)[:200])
	print("rf3 route:", _RF3_STATS["status"], flush=True)
	torch.cuda.synchronize()
	return st


_rf3_previous_after_attention = _after_attention


def _after_attention(data, state, o_in, gate, T):
	r = _RF3[0]
	mmp = state.get("mm_pick", {})
	gv = state.get("gluev2", {})
	v2 = gv.get(T, gv.get(_bucket(T), False)) if FORCE_GLUEV2 is None else FORCE_GLUEV2
	if (r is None or T not in (16, 32) or gate is not None or v2 or state.get("bfp") is None
		or mmp.get((T, "pr"), mmp.get((_bucket(T), "pr"), False)) != "bfp"):
		return _rf3_previous_after_attention(data, state, o_in, gate, T)
	moe = _pick_expert_backend(state["moe_pick"].get(T, state["moe_pick"].get(_bucket(T), "agent")),
		marlin_available=state["bank"] is not None, agent_available=state["ma_ok"])
	if moe != "agent":
		return _rf3_previous_after_attention(data, state, o_in, gate, T)
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	P, S = dense(o_in, state["o"], T, state, "o")
	_boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h,
		num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	r.router(h, T, _pdl(T))
	pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
	if not _rf3_ok(h, pooled, T):
		raise RuntimeError("rf3: unexpected h / pooled layout")
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	r.route(pooled, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids, T, _nt_pdl(T, _pdl(T)))
	m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	ext = _moe(T)
	if MOE_HAS_PDL:
		ext.okc_set_pdl(1 if _pdl(T) else 0)
	for m0 in range(0, T, _MA_MMAX):
		m1 = min(T, m0 + _MA_MMAX)
		ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
			state["nsm"])
	P, S = dense(m, state["unpool"], T, state, "un")
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	_boundary2[(T,)](P, S, T, state["unpool"].shape[0], s1, state["gate2"], state["gate2"], state["g_postffn"],
		state["g_next"], s2, out, num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return out, s2, ids


_BC_C = 8
_BC_TS = (8,)
_BC_ON = {(8, 2)}
_BC = [None]
_BC_STATS = {}


class _bc_Mod:
	def __init__(self):
		self.lay = _px_BUNDLE["layout"]["bndc"]
		self.m = _px_module("bndc")
		self.f = {True: self.m.fn((f"b2c{_BC_C}",))}

	def run(self, b2, P, T, NU, sin, ab, gpost, gain, sout, hout, pdl):
		p = dict(P=P.data_ptr(), sin=sin.data_ptr(), ab=ab.data_ptr(), gpost=gpost.data_ptr(), gain=gain.data_ptr(),
			sout=sout.data_ptr(), hout=hout.data_ptr(), NU=int(NU))
		_px_launch(self.f[b2], (T * _BC_C, 1, 1), 512 // _BC_C, 0, [_px_params(self.lay, p)], cluster=_BC_C, pdl=bool(pdl))


def _bc_ok(P, S, T, NU, sin, sout, hout):
	return (type(S) is int and S == 1 and T in _BC_TS and P.dtype == torch.bfloat16 and P.is_contiguous()
		and P.numel() >= T * NU and NU % 8 == 0 and 8 <= NU <= 8192 and P.data_ptr() % 16 == 0
		and sin.dtype == torch.float32 and sin.is_contiguous() and sin.numel() >= T * HIDDEN and sin.data_ptr() % 16 == 0
		and sout.dtype == torch.float32 and sout.is_contiguous() and sout.numel() >= T * HIDDEN
		and sout.data_ptr() % 16 == 0 and hout.dtype == torch.bfloat16 and hout.is_contiguous()
		and hout.numel() >= T * HIDDEN and hout.data_ptr() % 16 == 0)


_bc_previous_boundary2 = _boundary2


def _bc_boundary2(P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=False, launch_pdl=False, **kw):
	bc = _BC[0]
	ab = _nt_ab(A2) if bc is not None else None
	if bc is not None and ab is not None and (T, 2) in _BC_ON and _bc_ok(P, S, T, NU, S1, SOUT, HOUT):
		bc.run(True, P, T, NU, S1, ab, GPOST, GNEXT, SOUT, HOUT, _nt_pdl(T, launch_pdl))
		return
	_bc_previous_boundary2[(T,)](P, S, T, NU, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT, USE_PDL=USE_PDL,
		launch_pdl=launch_pdl, **kw)


_boundary2 = _NtKernel("_boundary2", _bc_boundary2)


def _bc_selftest(st, bc):
	"""bndc vs nt_boundary_k on synthetic rows (T = 8 / 16 / 32, both boundaries, NU 1024 and 8192): bitwise."""
	dev = st["gate1"].device
	g = torch.Generator(device=dev).manual_seed(20261101)
	ext = _nt_ext()
	worst = 0
	for T in _BC_TS:
		for b2, nu in ((True, 1024), (True, HIDDEN)):
			P = (torch.randn((T, nu), device=dev, generator=g) * 0.3).to(torch.bfloat16)
			sin = torch.randn((T, HIDDEN), device=dev, generator=g) * 2.0
			gate, gp, gn = (st["gate2"], st["g_postffn"], st["g_next"]) if b2 else (st["gate1"], st["g_preffn"], st["g_preffn"])
			ab = _nt_ab(gate)
			outs = []
			for use in (False, True, True):
				so = torch.full((T, HIDDEN), float("nan"), device=dev)
				ho = torch.full((T, HIDDEN), float("nan"), device=dev).to(torch.bfloat16)
				if use:
					bc.run(b2, P, T, nu, sin, ab, gp, gn, so, ho, False)
				else:
					ext.nt_boundary(P, 1, T, nu, sin, gate, ab, gp, gn, so, ho, int(b2), 1, int(_NT_CO), 0)
				outs.append((so, ho))
			torch.cuda.synchronize()
			for so, ho in outs[1:]:
				if not (torch.equal(so.view(torch.int32), outs[0][0].view(torch.int32))
					and torch.equal(ho.view(torch.int16), outs[0][1].view(torch.int16))):
					d = (so - outs[0][0]).abs().max().item()
					raise RuntimeError(f"bndc: T={T} b2={b2} nu={nu} differs from nt_boundary_k (max |ds| {d:.3e})")
			worst += 1
	return worst


_bc_previous_prepare = prepare


def prepare(weights):
	st = _bc_previous_prepare(weights)
	_BC[0] = None
	_BC_STATS.clear()
	try:
		bc = _bc_Mod()
		n = _bc_selftest(st, bc)
		_BC[0] = bc
		_BC_STATS.update(status=f"ON (C {_BC_C}, {n} bitwise selftests vs nt_boundary_k)")
	except Exception as ex:
		_BC_STATS.update(status="OFF " + repr(ex)[:200])
	print("bndc route:", _BC_STATS["status"], flush=True)
	torch.cuda.synchronize()
	return st


_OP_CFGS = {128: (dict(BN=128, MT=1, NWG=1, NS=5), 1, 0), 256: (dict(BN=128, MT=2, NWG=2, NS=4, XO=0), 1, 0)}
_OP_F = None
_OP_STATS = {}


def _op_gen(F, c, PRE=None, PF=0, TRIG="entry", NREG=0):
	"""PTX of fork N's gen(c) kernel with the PDL producer (params: y, m, wmap, xmap). F: fork N's namespace."""
	c.check()
	PRE = c.NS if PRE is None else PRE
	assert 1 <= PRE <= c.NS and PRE + PF <= c.KB, (PRE, PF, c.NS, c.KB)
	L, regs = [], {}

	def r(ty, *names):
		for n in names:
			regs[n] = ty

	def e(s):
		L.append("\t" + s)

	def lab(s):
		L.append(s + ":")

	NS, ST, WT, KB = c.NS, c.ST, c.WT, c.KB
	FULL, EMPTY = c.BAR, c.BAR + 8 * NS
	r(".b32", "%tx", "%warp", "%lane", "%wg", "%cid", "%sraw", "%sb", "%m", "%tile", "%mt0", "%ttmp")
	r(".b64", "%gy", "%gwm", "%gxm")
	r(".pred", "%pp")
	e("mov.u32 %tx, %tid.x;")
	e("shr.u32 %warp, %tx, 5;")
	e("and.b32 %lane, %tx, 31;")
	e("shr.u32 %wg, %tx, 7;")
	e("mov.u32 %cid, %ctaid.x;")
	e("mov.u32 %sraw, smem;")
	e("add.u32 %sb, %sraw, 1023;")
	e("and.b32 %sb, %sb, -1024;")
	e("ld.param.u64 %gy, [p_y];")
	e("cvta.to.global.u64 %gy, %gy;")
	e("ld.param.u32 %m, [p_m];")
	e("mov.b64 %gwm, p_wmap;")
	e("cvta.param.u64 %gwm, %gwm;")
	e("mov.b64 %gxm, p_xmap;")
	e("cvta.param.u64 %gxm, %gxm;")
	F["_tile_split"](c, e, "%cid", "%tile", "%mt0", "%ttmp")
	e(f"mul.lo.u32 %mt0, %mt0, {c.BN};")
	if TRIG == "entry":
		e("griddepcontrol.launch_dependents;")
	e("setp.ne.u32 %pp, %tx, 0;")
	e("@%pp bra INIT_DONE;")
	for s in range(NS):
		e(f"mbarrier.init.shared::cta.b64 [%sb+{FULL + 8 * s}], 1;")
		e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s}], {c.NC};")
	e("fence.mbarrier_init.release.cluster;")
	e("fence.proxy.async.shared::cta;")
	lab("INIT_DONE")
	e("bar.sync 0;")
	e("setp.ne.u32 %pp, %wg, 0;")
	e("@%pp bra CONSUMER;")

	r(".b32", "%ps", "%pph", "%pfull", "%pdst", "%pk", "%pwr", "%pzero", "%pi", "%pw0")
	r(".pred", "%pwait", "%pwrap", "%plast")
	e("setp.ne.u32 %pp, %tx, 0;")
	e("@%pp bra PROD_DONE;")
	e("prefetch.tensormap [%gwm];")
	e("prefetch.tensormap [%gxm];")
	e("mov.u32 %pzero, 0;")
	e(f"mul.lo.u32 %pw0, %tile, {KB * c.BM};")
	for s in range(PRE):
		e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{FULL + 8 * s}], {ST};")
		e(f"add.u32 %pwr, %pw0, {s * c.BM};")
		e(f"add.u32 %pdst, %sb, {s * ST};")
		e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
			f"[%pdst], [%gwm, {{%pzero, %pwr}}], [%sb+{FULL + 8 * s}];")
	for kb in range(PRE, PRE + PF):
		e(f"add.u32 %pwr, %pw0, {kb * c.BM};")
		e("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%gwm, {%pzero, %pwr}];")
	e("griddepcontrol.wait;")
	for s in range(PRE):
		e(f"add.u32 %pdst, %sb, {s * ST + WT};")
		e(f"mov.u32 %pk, {s * 64};")
		e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
			f"[%pdst], [%gxm, {{%pk, %mt0}}], [%sb+{FULL + 8 * s}];")
	if PRE < KB:
		e(f"add.u32 %pwr, %pw0, {PRE * c.BM};")
		e(f"mov.u32 %pk, {PRE * 64};")
		e(f"mov.u32 %ps, {PRE % NS};")
		e(f"mov.u32 %pph, {1 if PRE < NS else 0};")
		e(f"mov.u32 %pi, {PRE};")
		lab("P_LOOP")
		e("mad.lo.u32 %pfull, %ps, 8, %sb;")
		lab("P_WAIT")
		e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
		e("@!%pwait bra P_WAIT;")
		e(f"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull+{FULL}], {ST};")
		e(f"mad.lo.u32 %pdst, %ps, {ST}, %sb;")
		e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
			f"[%pdst], [%gwm, {{%pzero, %pwr}}], [%pfull+{FULL}];")
		e(f"add.u32 %pdst, %pdst, {WT};")
		e("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
			f"[%pdst], [%gxm, {{%pk, %mt0}}], [%pfull+{FULL}];")
		e("add.u32 %pk, %pk, 64;")
		e(f"add.u32 %pwr, %pwr, {c.BM};")
		e("add.u32 %ps, %ps, 1;")
		e(f"setp.eq.u32 %pwrap, %ps, {NS};")
		e("@%pwrap mov.u32 %ps, 0;")
		e("@%pwrap xor.b32 %pph, %pph, 1;")
		e("add.u32 %pi, %pi, 1;")
		e(f"setp.lt.u32 %plast, %pi, {KB};")
		e("@%plast bra P_LOOP;")
	lab("PROD_DONE")
	e("ret;")

	lab("CONSUMER")
	NA = c.NACC
	for i in range(NA):
		r(".f32", f"%d{i}")
		e(f"mov.f32 %d{i}, 0f00000000;")
	r(".b32", "%cw", "%eq", "%ci", "%cs", "%cph", "%cfull", "%cst", "%ca", "%cb", "%cdh", "%cprev")
	r(".b64", "%da", "%db")
	r(".pred", "%pt", "%cwait", "%cwrap", "%clast", "%cfirst")
	e("sub.u32 %cw, %wg, 1;")
	e("and.b32 %eq, %warp, 3;")
	e("setp.eq.u32 %pt, %tx, %tx;")
	e("mov.u32 %cdh, 0x40000040;")
	e("mov.u32 %ci, 0;")
	e("mov.u32 %cs, 0;")
	e("mov.u32 %cph, 0;")
	e(f"add.u32 %cprev, %sb, {EMPTY + 8 * (NS - 1)};")
	acc = "{" + ", ".join(f"%d{i}" for i in range(NA)) + "}"
	lab("C_LOOP")
	e("mad.lo.u32 %cfull, %cs, 8, %sb;")
	lab("C_WAIT")
	e(f"mbarrier.try_wait.parity.shared::cta.b64 %cwait, [%cfull+{FULL}], %cph;")
	e("@!%cwait bra C_WAIT;")
	e(f"mad.lo.u32 %cst, %cs, {ST}, %sb;")
	e("mad.lo.u32 %ca, %cw, 8192, %cst;")
	e(f"add.u32 %cb, %cst, {WT};")
	e("shr.u32 %ca, %ca, 4;")
	e("shr.u32 %cb, %cb, 4;")
	e("or.b32 %ca, %ca, 0x10000;")
	e("or.b32 %cb, %cb, 0x10000;")
	e("wgmma.fence.sync.aligned;")
	for kk in range(4):
		e("mov.b64 %da, {%ca, %cdh};")
		e("mov.b64 %db, {%cb, %cdh};")
		e(f"wgmma.mma_async.sync.aligned.m64n{c.BN}k16.f32.bf16.bf16 {acc}, %da, %db, %pt, 1, 1, 0, 0;")
		if kk < 3:
			e("add.u32 %ca, %ca, 2;")
			e("add.u32 %cb, %cb, 2;")
	e("wgmma.commit_group.sync.aligned;")
	e("wgmma.wait_group.sync.aligned 1;")
	e("setp.eq.u32 %cfirst, %ci, 0;")
	e("@!%cfirst mbarrier.arrive.shared::cta.b64 _, [%cprev];")
	e(f"add.u32 %cprev, %cfull, {EMPTY};")
	e("add.u32 %ci, %ci, 1;")
	e("add.u32 %cs, %cs, 1;")
	e(f"setp.eq.u32 %cwrap, %cs, {NS};")
	e("@%cwrap mov.u32 %cs, 0;")
	e("@%cwrap xor.b32 %cph, %cph, 1;")
	e(f"setp.lt.u32 %clast, %ci, {KB};")
	e("@%clast bra C_LOOP;")
	e("wgmma.wait_group.sync.aligned 0;")
	e(f"bar.sync 1, {c.NC};")
	if c.OUT == "bf16":
		F["_epi_bf16"](c, e, r, lab)
	else:
		F["_epi_f32"](c, e, r, lab)
	e("ret;")
	name = c.name + f"_pdl{PRE}p{PF}" + (f"r{NREG}" if NREG else "")
	head = [".version 8.1", ".target sm_90a", ".address_size 64", "",
		".extern .shared .align 1024 .b8 smem[];", "",
		f".visible .entry {name}(",
		"\t.param .u64 p_y, .param .u32 p_m,",
		"\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_xmap[128]", ")",
		f".maxntid {c.THREADS}, 1, 1"] + ([f".maxnreg {NREG}"] if NREG else []) + ["{"]
	decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
	return name, "\n".join(head + decl + L + ["}", ""])


def _op_forkn():
	"""The embedded fork N source in a private namespace dict (sha256 checked, as _f2_fn does); its _helper is"""
	global _OP_F
	if _OP_F is None:
		if _f2_hashlib.sha256(_F2_FN_SRC.encode()).hexdigest() != _F2_FN_SHA:
			raise RuntimeError("fork N source does not match its recorded sha256")
		ns = {"__name__": "okc_decode_op_forkn_ptx_proj_m256_v2"}
		exec(compile(_F2_FN_SRC, "<fork N ptx_proj_m256_v2.py, sha256 943fbced>", "exec"), ns)
		ns["_helper"] = lambda: _f2_Ptxc()
		_OP_F = ns
	return _OP_F


def _op_run(ent, x, pdl=True):
	c = ent["c"]
	T = x.shape[0]
	y = torch.empty((T, c.N), dtype=torch.bfloat16, device=x.device)
	xmap = ent["F"]["_TensorMap"](x, c.BN)
	wmap = ent["wmap"]
	_px_launch(ent["fn"], (c.GRID, 1, 1), c.THREADS, c.SMEM,
		[("u64", y.data_ptr()), ("u32", T), ("tmap", (wmap._buf, wmap.addr)), ("tmap", (xmap._buf, xmap.addr))],
		pdl=pdl)
	return y


def _op_build(st):
	st["op"] = {}
	W = st["o"]
	for T, (kw, pre, pf) in sorted(_OP_CFGS.items()):
		try:
			F = _op_forkn()
			c = F["Cfg"](N=W.shape[0], K=W.shape[1], **kw)
			name, ptx = _op_gen(F, c, PRE=pre, PF=pf)
			try:
				image, how = _f2_Ptxc().ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"])
			except Exception as ex:
				image, how = ptx.encode() + b"\0", "driver JIT (" + repr(ex)[:80] + ")"
			mod = _px_ok(_px_cu.cuModuleLoadData(image), "cuModuleLoadData(op)")
			fn = _px_ok(_px_cu.cuModuleGetFunction(mod, name.encode()), "cuModuleGetFunction(op)")
			_px_ok(_px_cu.cuFuncSetAttribute(fn, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.SMEM),
				"max dynamic smem (op)")
			wp = W.contiguous().view(c.N // c.BM, c.BM, c.K // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
			ent = dict(c=c, fn=fn, mod=mod, wp=wp, wmap=F["_TensorMap"](wp, c.BM), F=F)
			g = torch.Generator(device=W.device)
			g.manual_seed(20261101 + T)
			x = torch.randn(T, c.K, generator=g, device=W.device).to(torch.bfloat16)
			ref = x.double() @ W.double().t()
			out = _op_run(ent, x, pdl=False).double()
			torch.cuda.synchronize()
			err = float((out - ref).norm() / ref.norm())
			if not err < 5e-3:
				raise RuntimeError(f"selftest relative L2 {err:.2e} >= 5e-3")
			st["op"][T] = ent
			_OP_STATS[T] = dict(name=name, how=how, selftest_rel_l2=err)
		except Exception as ex:
			_OP_STATS[T] = dict(error=repr(ex)[:300])
	print("op routes:", " ".join(f"{t}:o:" + (f"pdl {v['selftest_rel_l2']:.1e}" if "error" not in v
		else "OFF " + v["error"][:120]) for t, v in sorted(_OP_STATS.items())),
		flush=True)


_op_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	ent = state.get("op", {}).get(T) if (state is not None and name == "o") else None
	if ent is not None and w is state["o"] and x.is_contiguous() and x.dtype == torch.bfloat16:
		return _op_run(ent, x).view(1, T, w.shape[0]), 1
	return _op_previous_dense(x, w, T, state, name)


_op_previous_prepare = prepare


def prepare(weights):
	st = _op_previous_prepare(weights)
	_op_build(st)
	torch.cuda.synchronize()
	return st


_UP_CFGS = {128: (dict(BN=128, MT=1, NWG=1, NS=9), 9, 0), 256: (dict(BN=128, MT=2, NWG=2, NS=6, XO=0), 6, 0)}
_up_gen = _op_gen
_up_forkn = _op_forkn
_up_run = _op_run
_UP_STATS = {}








def _up_build(st):
	st["up"] = {}
	W = st["unpool"]
	for T, (kw, pre, pf) in sorted(_UP_CFGS.items()):
		try:
			F = _up_forkn()
			c = F["Cfg"](N=W.shape[0], K=W.shape[1], **kw)
			name, ptx = _up_gen(F, c, PRE=pre, PF=pf)
			try:
				image, how = _f2_Ptxc().ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"])
			except Exception as ex:
				image, how = ptx.encode() + b"\0", "driver JIT (" + repr(ex)[:80] + ")"
			mod = _px_ok(_px_cu.cuModuleLoadData(image), "cuModuleLoadData(up)")
			fn = _px_ok(_px_cu.cuModuleGetFunction(mod, name.encode()), "cuModuleGetFunction(up)")
			_px_ok(_px_cu.cuFuncSetAttribute(fn, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, c.SMEM),
				"max dynamic smem (up)")
			wp = W.contiguous().view(c.N // c.BM, c.BM, c.K // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
			ent = dict(c=c, fn=fn, mod=mod, wp=wp, wmap=F["_TensorMap"](wp, c.BM), F=F)
			g = torch.Generator(device=W.device)
			g.manual_seed(20261101 + T)
			x = torch.randn(T, c.K, generator=g, device=W.device).to(torch.bfloat16)
			ref = x.double() @ W.double().t()
			out = _up_run(ent, x, pdl=False).double()
			torch.cuda.synchronize()
			err = float((out - ref).norm() / ref.norm())
			if not err < 5e-3:
				raise RuntimeError(f"selftest relative L2 {err:.2e} >= 5e-3")
			st["up"][T] = ent
			_UP_STATS[T] = dict(name=name, how=how, selftest_rel_l2=err)
		except Exception as ex:
			_UP_STATS[T] = dict(error=repr(ex)[:300])
	print("up routes:", " ".join(f"{t}:un:" + (f"pdl {v['selftest_rel_l2']:.1e}" if "error" not in v
		else "OFF " + v["error"][:120]) for t, v in sorted(_UP_STATS.items())),
		flush=True)


_up_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	ent = state.get("up", {}).get(T) if (state is not None and name == "un") else None
	if ent is not None and w is state["unpool"] and x.is_contiguous() and x.dtype == torch.bfloat16:
		return _up_run(ent, x).view(1, T, w.shape[0]), 1
	return _up_previous_dense(x, w, T, state, name)


_up_previous_prepare = prepare


def prepare(weights):
	st = _up_previous_prepare(weights)
	_up_build(st)
	torch.cuda.synchronize()
	return st


_FTK = [None]
_FTK_STATS = {}


class _ftk_Mod:
	def __init__(self):
		self.lay = _px_BUNDLE["layout"]["ftk"]
		m = _px_module("ftk")
		self.f = {"rs": m.fn(("rs",)), "rp1": m.fn(("rp1",)), "rp2": m.fn(("rp2",))}

	def run(self, entry, P, L, S, T, bias, gpre, ids, wts, xout, ls, lids, pdl):
		p = dict(P=P.data_ptr(), L=L.data_ptr(), bias=bias.data_ptr(), gpre=gpre.data_ptr(), ids=ids.data_ptr(),
			wts=wts.data_ptr(), xout=xout.data_ptr(), ls=ls.data_ptr(), lids=lids.data_ptr(), S=int(S), T=int(T))
		_px_launch(self.f[entry], (int(T), 1, 1), 288, 0, [_px_params(self.lay, p)], pdl=bool(pdl))


def _ftk_outs_ok(T, bias, gpre, ids, wts, xout, ls, lids):
	return (bias.dtype == torch.float32 and bias.numel() == N_EXPERTS and gpre.dtype == torch.bfloat16
		and gpre.numel() == D_EXPERT and ids.dtype == torch.int32 and ids.is_contiguous() and ids.numel() >= T * 8
		and lids.dtype == torch.int32 and lids.is_contiguous() and lids.numel() >= T * 8
		and wts.dtype == torch.float32 and wts.is_contiguous() and wts.numel() >= T * 8
		and xout.dtype == torch.bfloat16 and xout.is_contiguous() and xout.numel() >= T * D_EXPERT
		and xout.data_ptr() % 16 == 0 and ls.dtype == torch.int32 and gpre.data_ptr() % 16 == 0
		and bias.data_ptr() % 16 == 0)


_ftk_previous_route_split = _route_split
_ftk_previous_route = _route


def _ftk_route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=False, USE_PDL=False,
	launch_pdl=False, **kw):
	f = _FTK[0]
	T = IDS.shape[0]
	if (f is not None and not PERMUTED and POOLED.dtype == torch.bfloat16 and POOLED.is_contiguous()
		and POOLED.numel() >= T * D_EXPERT and POOLED.data_ptr() % 16 == 0 and LOGITS.dtype == torch.float32
		and LOGITS.is_contiguous() and LOGITS.numel() >= T * N_EXPERTS and LOGITS.data_ptr() % 16 == 0
		and _ftk_outs_ok(T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS)):
		f.run("rs", POOLED, LOGITS, 1, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, _nt_pdl(T, launch_pdl))
		return
	_ftk_previous_route_split[(T,)](POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=PERMUTED,
		USE_PDL=USE_PDL, launch_pdl=launch_pdl, **kw)


def _ftk_route(P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=False, USE_PDL=False, launch_pdl=False, **kw):
	f = _FTK[0]
	if (f is not None and not PERMUTED and type(S) is int and S >= 1 and P.dtype == torch.float32 and P.is_contiguous()
		and P.numel() >= S * T * 4608 and P.data_ptr() % 16 == 0 and T <= 2 * _num_sms7(P.device)
		and _ftk_outs_ok(T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS)):
		f.run("rp2" if T > _num_sms7(P.device) else "rp1", P, P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS,
			_nt_pdl(T, launch_pdl))
		return
	_ftk_previous_route[(T,)](P, S, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED=PERMUTED, USE_PDL=USE_PDL,
		launch_pdl=launch_pdl, **kw)


_route_split = _NtKernel("_route_split", _ftk_route_split)
_route = _NtKernel("_route", _ftk_route)


def _ftk_selftest(st, f):
	"""ftk vs nt_route_k (split T = 8; partials T = 128 with S = 1 and 2) and vs g3_route2_k when built (T = 256), real"""
	dev = st["bias"].device
	gen = torch.Generator(device=dev).manual_seed(20261101)
	ext = _nt_ext()
	g3 = globals().get("_G3_EXT")
	ls = torch.tensor([64], device=dev, dtype=torch.int32)
	vals = torch.tensor([-1.5, -0.25, 0.0, 0.75, 1.0, 2.5], device=dev)
	n = 0
	for T, S, split in ((8, 1, True), (128, 1, False), (128, 2, False), (256, 1, False)):
		for tie in (False, True):
			if split:
				P = (torch.randn((T, D_EXPERT), device=dev, generator=gen) * 0.5).to(torch.bfloat16)
				L = (vals[torch.randint(0, 6, (T, N_EXPERTS), device=dev, generator=gen)].contiguous() if tie
					else torch.randn((T, N_EXPERTS), device=dev, generator=gen) * 3.0)
			else:
				P = torch.randn((S, T, 4608), device=dev, generator=gen) * 0.5
				if tie:
					P[:, :, 4096:4352] = vals[torch.randint(0, 6, (S, T, 256), device=dev, generator=gen)] / S
					P[:, :, 4352:4608] = 0.0
				L = P
			bias = torch.zeros(N_EXPERTS, device=dev) if tie else st["bias"]
			outs = []
			for kind in ("ref", "ftk", "ftk"):
				ids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
				lids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
				wts = torch.full((T, 8), float("nan"), device=dev)
				xm = torch.full((T, D_EXPERT), float("nan"), device=dev).to(torch.bfloat16)
				if kind == "ftk":
					f.run("rs" if split else ("rp2" if T > _num_sms7(dev) else "rp1"), P, L, S, T, bias,
						st["g_preexp"], ids, wts, xm, ls, lids, False)
				elif split:
					ext.nt_route(P, L, 1, T, 1, bias, st["g_preexp"], ids, wts, xm, ls, lids, 0)
				elif T > _num_sms7(dev) and g3 is not None:
					g3.g3_route2(P, S, T, bias, st["g_preexp"], ids, wts, xm, ls, lids, 0)
				else:
					ext.nt_route(P, P, S, T, 0, bias, st["g_preexp"], ids, wts, xm, ls, lids, 0)
				outs.append((ids, wts.view(torch.int32), xm.view(torch.int16), lids))
			torch.cuda.synchronize()
			for o in outs[1:]:
				if not all(torch.equal(a, b) for a, b in zip(o, outs[0])):
					raise RuntimeError(f"ftk: T={T} S={S} split={split} tie={tie} differs from the previous route")
			n += 1
	return n


_ftk_previous_prepare = prepare


def prepare(weights):
	st = _ftk_previous_prepare(weights)
	_FTK[0] = None
	_FTK_STATS.clear()
	try:
		f = _ftk_Mod()
		k = _ftk_selftest(st, f)
		_FTK[0] = f
		_FTK_STATS.update(status=f"ON (T = 8 split, T <= 2 #SMs partials; {k} bitwise selftests vs nt_route_k / g3_route2_k)")
	except Exception as ex:
		_FTK_STATS.update(status="OFF " + repr(ex)[:200])
	print("ftk route:", _FTK_STATS["status"], flush=True)
	torch.cuda.synchronize()
	return st


# warps and a credit warp; phase-A / phase-B units in two waves A(W1) | A(W2) | B(W1) | B(W2), so phase B never waits on
# credit, George Wu's (team GeorgeWu1204; quettaflop/muse-challenge @ 2f54c28) s4 dequant precode, SC6 scale-field
# decode and 16-row unit layout (his port of the TINY path of github.com/vjeux/okc-2026 @ f35a41e, muse_moe_w4a16.py,
# Copyright vjeux, Apache-2.0). booth-algo wgs-x's changes for this file: the programmatic-dependent-launch points
_MX_RANGE = (9, 32)
_MX_TOL = 0.005
_MX_STATS = {}
_MX_EXTS = {}
_MX_WRAP = {}
_MX_CUR = [None]
_MX_PUB = [None]


class _mx_Bank:
	"""mx's weight list (gm_bs1's SC6 unit-order copies), scratch and early route words; rides in state["ma_w"][16]."""

	def __init__(self, wl, dev):
		v = _px_BUNDLE["layout"]["mx"]["values"]
		e = v["EMAX"]
		self.w = wl
		self.ctr = _guarded(torch.zeros(8, dtype=torch.int32, device=dev))
		self.doneA = _guarded(torch.zeros(v["JMAX"], dtype=torch.int32, device=dev))
		self.pool = _guarded(torch.zeros(2, dtype=torch.int32, device=dev))
		self.inter = _guarded(torch.zeros(e * v["ID"], dtype=torch.bfloat16, device=dev))
		self.ybuf = _guarded(torch.zeros(e * v["HD"], dtype=torch.float32, device=dev))
		self.ss = [_guarded(torch.zeros(e, dtype=torch.float32, device=dev)) for _ in range(2)]
		self.pub = _guarded(torch.full((e,), -1, dtype=torch.int32, device=dev))
		self.ok = False
		self.early = False


class _mx_Ext:
	def __init__(self):
		self.m = _px_module("mx")
		self.lay = _px_BUNDLE["layout"]["mx"]
		self.v = self.lay["values"]
		self.f = self.m.fn(("mx",))
		self.m.max_dyn_smem(self.f, ("mx",), self.v["smem"])
		self.pdl = 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0

	def okc_run(self, bank, x, ids, tw, out, lo, nloc, grid, early=False):
		M = x.size(0)
		if not (_MX_RANGE[0] <= M <= _MX_RANGE[1] and M <= self.v["MMAX"] and x.is_contiguous() and ids.is_contiguous()
			and tw.is_contiguous() and out.is_contiguous()):
			raise RuntimeError("mx: 9..32 contiguous token rows")
		w = bank.w
		p = dict(wAu=w[10].data_ptr(), wBu=w[11].data_ptr(), gsA=w[2].data_ptr(), gsB=w[5].data_ptr(),
			normw=w[7].data_ptr(), x=x.data_ptr(), ids=ids.data_ptr(), tw=tw.data_ptr(), ctr=bank.ctr.data_ptr(),
			doneA=bank.doneA.data_ptr(), pool=bank.pool.data_ptr(), inter=bank.inter.data_ptr(),
			ybuf=bank.ybuf.data_ptr(), ss0=bank.ss[0].data_ptr(), ss1=bank.ss[1].data_ptr(), out=out.data_ptr(),
			dbg=0, M=M, lo=lo, nloc=nloc, zero=0, pub=bank.pub.data_ptr(), early=1 if early else 0)
		_px_launch(self.f, (int(grid), 1, 1), self.v["NTL"], self.v["smem"], [_px_params(self.lay, p)],
			pdl=bool(self.pdl))


def _mx_ext():
	dev = torch.cuda.current_device()
	e = _MX_EXTS.get(dev)
	if e is None:
		e = _MX_EXTS[dev] = _mx_Ext()
	return e


class _mx_Route:
	"""The base build's ext for one token count, with mx when the state carries a checked mx bank."""

	def __init__(self, base):
		self.base, self.pdl = base, 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0
		self.base.okc_set_pdl(on)

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		bank = w[16] if len(w) > 16 and isinstance(w[16], _mx_Bank) else None
		pub, _MX_PUB[0] = _MX_PUB[0], None
		if (bank is None or not bank.ok or lo != 0 or nloc != LOCAL_EXPERTS
			or not _MX_RANGE[0] <= x.size(0) <= _MX_RANGE[1]):
			return self.base.okc_run(w, scratch, x, ids, tw, out, lo, nloc, grid)
		e = _mx_ext()
		e.okc_set_pdl(self.pdl)
		early = pub is not None and pub[0] is bank and pub[1] == x.size(0) and bank.early
		return e.okc_run(bank, x, ids, tw, out, lo, nloc, grid, early)


_mx_previous_moe = _moe


def _moe(M=None):
	ext = _mx_previous_moe(M)
	if ext is None or M is None or not _MX_RANGE[0] <= M <= _MX_RANGE[1]:
		return ext
	r = _MX_WRAP.get(id(ext))
	if r is None or r.base is not ext:
		r = _MX_WRAP[id(ext)] = _mx_Route(ext)
	return r


class _mx_Rf3(_rf3_Mod):
	"""rf3's router-first module (the same buffers and functions) whose route launch also publishes the route words for"""

	def __init__(self, r):
		self.fr, self.lay, self.fg, self.wp, self.ws, self.cnt = r.fr, r.lay, r.fg, r.wp, r.ws, r.cnt

	def route(self, pooled, bias, gpre, ids, wts, xm, ls, lids, T, pdl, bank=None):
		b = bank if bank is not None else _MX_CUR[0]
		if b is None or not (b.ok and b.early) or not _MX_RANGE[0] <= T <= _MX_RANGE[1]:
			return _rf3_Mod.route(self, pooled, bias, gpre, ids, wts, xm, ls, lids, T, pdl)
		p = dict(pooled=pooled.data_ptr(), logits=self.ws.data_ptr(), bias=bias.data_ptr(), gpre=gpre.data_ptr(),
			ids=ids.data_ptr(), wts=wts.data_ptr(), xout=xm.data_ptr(), ls=ls.data_ptr(), lids=lids.data_ptr(),
			pub=b.pub.data_ptr(), genp=b.ctr.data_ptr() + 12)
		_px_launch(self.fg, (T, 1, 1), 288, 0, [_px_params(self.lay, p)], pdl=bool(pdl))
		_MX_PUB[0] = (b, T)


_mx_previous_after_attention = _after_attention


def _after_attention(data, state, o_in, gate, T):
	w = state.get("ma_w") or []
	_MX_CUR[0] = w[16] if len(w) > 16 and isinstance(w[16], _mx_Bank) else None
	_MX_PUB[0] = None
	try:
		return _mx_previous_after_attention(data, state, o_in, gate, T)
	finally:
		_MX_CUR[0] = None
		_MX_PUB[0] = None


def _mx_inputs(T, dev, seed, hot):
	"""_gm_inputs; hot > 0: the first `hot` slots of every token on fixed local experts (two-tile jobs)."""
	x, lids, tw = _gm_inputs(T, dev, seed)
	if hot:
		lids = lids.clone()
		for s in range(hot):
			e = (seed + 7 * s) % LOCAL_EXPERTS
			lids[:, hot:][lids[:, hot:] == e] = -1
			lids[:, s] = e
	return x, lids.contiguous(), tw


def _mx_words(bank, lids, stale=False):
	"""The route words gtr2 would publish for these local ids at the bank's current generation (stale: one before)."""
	torch.cuda.synchronize()
	g = (int(bank.ctr[3].item()) - (1 if stale else 0)) & 0xFFFFFF
	v = (g << 8) | torch.where(lids >= 0, lids + 1, torch.zeros_like(lids)).to(torch.int64)
	bank.pub.fill_(-1)
	bank.pub[:lids.numel()] = torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32).view(-1)


def _mx_selftest(weights, st, bank):
	dev = st["ma_w"][0].device
	nsm = torch.cuda.get_device_properties(dev).multi_processor_count
	e = _mx_ext()
	e.okc_set_pdl(0)
	cases, runs = [], []
	plan = [(T, hot, 0) for T, hot in ((9, 0), (16, 0), (17, 0), (24, 0), (32, 0), (16, 1), (32, 1), (32, 2))]
	plan += [(16, 0, 1), (32, 1, 1), (32, 0, 2)]
	for T, hot, mode in plan:
		x, lids, tw = _mx_inputs(T, dev, 20263100 + 10 * T + hot + 1000 * mode, hot)
		got = []
		for _ in range(2):
			out = torch.full((T, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
			if mode:
				_mx_words(bank, lids, stale=mode == 2)
			e.okc_run(bank, x, lids, tw, out, 0, LOCAL_EXPERTS, nsm, early=mode > 0)
			got.append(out)
		cases.append((x, lids, tw))
		runs.append((T, hot, mode, got))
	torch.cuda.synchronize()
	refs = _gm_reference(weights, cases)
	res = []
	for (T, hot, mode, got), ref in zip(runs, refs):
		for o in got:
			rel = float((o.double() - ref).norm() / ref.norm().clamp_min(1e-300)) if bool(torch.isfinite(o).all()) \
				else float("inf")
			res.append((T, hot, mode, rel))
	_check_guards()
	return res


def _mx_pub_selftest(st, rf, bank):
	"""gtr2's publishing launch on synthetic rows: ids / wts / lids / xm bitwise its plain launch, every route word ="""
	dev = st["bias"].device
	g = torch.Generator(device=dev).manual_seed(20261102)
	for T in (16, 32):
		h = (torch.randn((T, HIDDEN), device=dev, generator=g) * 0.6).to(torch.bfloat16)
		pooled = (torch.randn((T, D_EXPERT), device=dev, generator=g) * 0.5).to(torch.bfloat16)
		ls = torch.tensor([0], device=dev, dtype=torch.int32)
		outs = []
		for publish in (False, True):
			ids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
			lids = torch.full((T, 8), -7, device=dev, dtype=torch.int32)
			wts = torch.full((T, 8), float("nan"), device=dev)
			xm = torch.full((T, D_EXPERT), float("nan"), device=dev).to(torch.bfloat16)
			bank.pub.fill_(-1)
			rf.router(h, T, False)
			if publish:
				rf.route(pooled, st["bias"], st["g_preexp"], ids, wts, xm, ls, lids, T, False, bank=bank)
				_MX_PUB[0] = None
			else:
				_rf3_Mod.route(rf, pooled, st["bias"], st["g_preexp"], ids, wts, xm, ls, lids, T, False)
			outs.append((ids, wts.view(torch.int32), xm.view(torch.int16), lids))
		torch.cuda.synchronize()
		if not all(torch.equal(a, b) for a, b in zip(*outs)):
			raise RuntimeError(f"mx publish: T={T} routing outputs differ from the plain launch")
		lids = outs[1][3]
		tag = int(bank.ctr[3].item()) & 0xFFFFFF
		want = (tag << 8) | torch.where(lids >= 0, lids + 1, torch.zeros_like(lids)).to(torch.int64)
		want = torch.where(want >= 2 ** 31, want - 2 ** 32, want).to(torch.int32).view(-1)
		if not torch.equal(bank.pub[:T * 8], want):
			raise RuntimeError(f"mx publish: T={T} route words differ from lids")
	torch.cuda.synchronize()
	g1 = ((int(bank.ctr[3].item()) - 1) & 0xFFFFFF) << 8
	bank.pub.fill_(g1 - 2 ** 32 if g1 >= 2 ** 31 else g1)


_mx_previous_prepare = prepare


def prepare(weights):
	st = _mx_previous_prepare(weights)
	t = dict(res=[], note=None, error=None, early=None)
	try:
		w = st.get("ma_w")
		bank = w[15] if w is not None and len(w) > 15 and isinstance(w[15], _gb_Bank) else None
		if bank is None or not _S6_STATS.get("on"):
			t["note"] = "no SC6 unit copies"
		else:
			mb = _mx_Bank(bank.w, w[0].device)
			del w[16:]
			w.append(mb)
			t["res"] = _mx_selftest(weights, st, mb)
			mb.ok = bool(t["res"]) and all(r <= _MX_TOL for _, _, _, r in t["res"])
			if mb.ok and _RF3[0] is not None:
				rf = _RF3[0] if isinstance(_RF3[0], _mx_Rf3) else _mx_Rf3(_RF3[0])
				mb.early = True
				try:
					_mx_pub_selftest(st, rf, mb)
					_RF3[0] = rf
					t["early"] = "ON"
				except Exception as ex:
					mb.early = False
					t["early"] = "OFF " + repr(ex)[:120]
	except Exception as ex:
		t["error"] = repr(ex)[:200]
		w = st.get("ma_w") or []
		if len(w) > 16 and isinstance(w[16], _mx_Bank):
			w[16].ok = False
	w = st.get("ma_w") or []
	on = len(w) > 16 and isinstance(w[16], _mx_Bank) and w[16].ok
	worst = max((r for _, _, _, r in t["res"]), default=float("nan"))
	print(f"mx route: T {_MX_RANGE[0]}-{_MX_RANGE[1]}:{'mx' if on else 'OFF -> moe_mid / moe_main'} max_rel={worst:.2e}"
		f" ({len(t['res'])} runs) early plan {t['early'] or 'OFF'}",
		(t["note"] or "") + (" error " + t["error"] if t["error"] else ""), flush=True)
	_MX_STATS.update(t, on=on)
	torch.cuda.synchronize()
	return st


_DSC_ON = True
_DSC_ND = 3
_DSC_EF = {(128, "un"): True, (256, "un"): True, (128, "pr"): False, (256, "pr"): True}
_DSC_REC = {}
_DSC_STATS = {}


def _dsc_patch(ptx, nd, wait=True):
	"""Fork N PTX (gen_t / _op_gen form) -> the same kernel with nd (pointer, bytes) params whose full 128-byte lines are"""
	head = "\t.param .align 64 .b8 p_wmap[128], .param .align 64 .b8 p_xmap[128]\n)"
	if ptx.count(head) != 1 or ptx.count("PROD_DONE:\n\tret;") != 1:
		raise RuntimeError("dsc: PTX anchors not found")
	ptx = ptx.replace(head, head[:-2] + ",\n\t" + ", ".join(f".param .u64 p_dd{i}, .param .u64 p_dn{i}"
		for i in range(nd)) + "\n)")
	i = ptx.index("\n{\n", ptx.index(".visible .entry")) + 3
	ptx = ptx[:i] + ("\t.reg .b64 %dd_p, %dd_n, %dd_lo, %dd_hi, %dd_l, %dd_a, %dd_g, %dd_s;\n"
		"\t.reg .b32 %dd_u;\n\t.reg .pred %dd_q;\n") + ptx[i:]
	b = ["\tsetp.eq.u32 %dd_q, %tx, 0;", "\t@%dd_q bra DD_END;"]
	if wait:
		b.append("\tgriddepcontrol.wait;")
	b += ["\tmov.u32 %dd_u, %nctaid.x;", "\tmul.wide.u32 %dd_s, %dd_u, 127;", "\tmov.u32 %dd_u, %ctaid.x;",
		"\tmul.wide.u32 %dd_g, %dd_u, 127;", "\tsub.u32 %dd_u, %tx, 1;", "\tcvt.u64.u32 %dd_l, %dd_u;",
		"\tadd.u64 %dd_g, %dd_g, %dd_l;"]
	for k in range(nd):
		b += [f"\tld.param.u64 %dd_p, [p_dd{k}];", f"\tld.param.u64 %dd_n, [p_dn{k}];",
			"\tadd.u64 %dd_hi, %dd_p, %dd_n;", "\tshr.u64 %dd_hi, %dd_hi, 7;",
			"\tadd.u64 %dd_lo, %dd_p, 127;", "\tshr.u64 %dd_lo, %dd_lo, 7;", "\tadd.u64 %dd_l, %dd_lo, %dd_g;",
			f"DDL{k}:", "\tsetp.ge.u64 %dd_q, %dd_l, %dd_hi;", f"\t@%dd_q bra DDE{k};",
			"\tshl.b64 %dd_a, %dd_l, 7;", "\tcvta.to.global.u64 %dd_a, %dd_a;", "\tdiscard.global.L2 [%dd_a], 128;",
			"\tadd.u64 %dd_l, %dd_l, %dd_s;", f"\tbra.uni DDL{k};", f"DDE{k}:"]
	b.append("DD_END:")
	return ptx.replace("PROD_DONE:\n\tret;", "PROD_DONE:\n" + "\n".join(b) + "\n\tret;")


def _dsc_ef(ptx):
	"""L2::evict_first createpolicy on every weight TMA of a fork N PTX (the producer thread creates the policy right"""
	a = "\tprefetch.tensormap [%gwm];"
	if ptx.count(a) != 1:
		raise RuntimeError("dsc: EF anchor not found")
	ptx = ptx.replace(a, "\t.reg .b64 %dd_pol;\n\tcreatepolicy.fractional.L2::evict_first.b64 %dd_pol, 1.0;\n" + a)
	pre = "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%pdst], [%gwm, {%pzero, %pwr}], ["
	out, n = [], 0
	for ln in ptx.split("\n"):
		if ln.strip().startswith(pre) and ln.rstrip().endswith("];"):
			ln = ln.replace("complete_tx::bytes [", "complete_tx::bytes.L2::cache_hint [", 1).rstrip()[:-2] + "], %dd_pol;"
			n += 1
		out.append(ln)
	if n < 1:
		raise RuntimeError("dsc: no weight TMA for EF")
	return "\n".join(out)


def _dsc_load(name, ptx, smem):
	image, how = _f2_Ptxc().ptx_to_cubin(ptx, ["--gpu-name=sm_90a", "-O3"])
	mod = _px_ok(_px_cu.cuModuleLoadData(image), "cuModuleLoadData(dsc)")
	fn = _px_ok(_px_cu.cuModuleGetFunction(mod, name.encode()), "cuModuleGetFunction(dsc)")
	_px_ok(_px_cu.cuFuncSetAttribute(fn, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem), "smem (dsc)")
	return mod, fn, how


def _dsc_args(dl):
	out = []
	for i in range(_DSC_ND):
		t = dl[i] if i < len(dl) else None
		if t is None:
			out += [("u64", 0), ("u64", 0)]
		else:
			out += [("u64", int(t.data_ptr())), ("u64", int(t.numel() * t.element_size()))]
	return out


def _dsc_run_pr(ent, x, dl):
	c, F = ent["c"], ent["F"]
	T = x.shape[0]
	y = torch.empty((T, c.N), dtype=torch.float32, device=x.device)
	xmap = F["_TensorMap"](x, c.BN)
	wm = ent["wmap"]
	_px_launch(ent["fn"], (c.GRID, 1, 1), c.THREADS, c.SMEM,
		[("u64", y.data_ptr()), ("u32", T), ("u64", ent["ws"].data_ptr()), ("u64", ent["sync"].data_ptr()),
		("tmap", (wm._buf, wm.addr)), ("tmap", (xmap._buf, xmap.addr))] + _dsc_args(dl), pdl=False)
	return y


def _dsc_run_up(ent, x, dl):
	c, F = ent["c"], ent["F"]
	T = x.shape[0]
	y = torch.empty((T, c.N), dtype=torch.bfloat16, device=x.device)
	xmap = F["_TensorMap"](x, c.BN)
	wm = ent["wmap"]
	_px_launch(ent["fn"], (c.GRID, 1, 1), c.THREADS, c.SMEM,
		[("u64", y.data_ptr()), ("u32", T), ("tmap", (wm._buf, wm.addr)), ("tmap", (xmap._buf, xmap.addr))]
		+ _dsc_args(dl), pdl=True)
	return y


def _dsc_build(st):
	st["dsc_pr"], st["dsc_up"] = {}, {}
	if not _DSC_ON:
		return
	F = _op_forkn()
	dev = st["pr"].device
	for T in (128, 256):
		try:
			cfgd = dict((F["CONFIGS_M128"] if T == 128 else F["CONFIGS"])[(4608, 8192)])
			c = F["CfgT"](N=4608, K=8192, OUT="f32", **cfgd)
			if c.S != 1:
				raise RuntimeError("dsc: split-K pr config")
			ptx = F["gen_t"](c)
			name = c.name + "_dsc"
			ptx = _dsc_patch(ptx.replace(f".visible .entry {c.name}(", f".visible .entry {name}("), _DSC_ND)
			if _DSC_EF.get((T, "pr")):
				ptx = _dsc_ef(ptx)
			mod, fn, how = _dsc_load(name, ptx, c.SMEM)
			W = st["pr"]
			wp = W.contiguous().view(c.N // c.BM, c.BM, c.K // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
			ent = dict(c=c, F=F, fn=fn, mod=mod, wp=wp, wmap=F["_TensorMap"](wp, c.BM),
				ws=torch.zeros(1, dtype=torch.float32, device=dev), sync=torch.zeros(2, dtype=torch.int32, device=dev))
			g = torch.Generator(device=dev)
			g.manual_seed(20261103 + T)
			x = torch.randn(T, 8192, generator=g, device=dev).to(torch.bfloat16)
			y = _dsc_run_pr(ent, x, [])
			ref = x.double() @ W.double().t()
			f2 = st.get("f2", {}).get((T, "pr"))
			torch.cuda.synchronize()
			err = float((y.double() - ref).norm() / ref.norm())
			same = bool(torch.equal(y, f2(x))) if f2 is not None else None
			if not err < 1e-5 or same is False:
				raise RuntimeError(f"pr selftest rel L2 {err:.2e} bitwise-vs-f2 {same}")
			st["dsc_pr"][T] = ent
			_DSC_STATS[(T, "pr")] = dict(name=name, how=how, rel=err, bitwise=same, ef=bool(_DSC_EF.get((T, "pr"))))
		except Exception as ex:
			_DSC_STATS[(T, "pr")] = dict(error=repr(ex)[:300])
		try:
			kw, pre, pf = _UP_CFGS[T]
			c = F["Cfg"](N=st["unpool"].shape[0], K=st["unpool"].shape[1], **kw)
			name0, ptx = _up_gen(F, c, PRE=pre, PF=pf)
			name = name0 + "_dsc"
			ptx = _dsc_patch(ptx.replace(f".visible .entry {name0}(", f".visible .entry {name}("), _DSC_ND)
			if _DSC_EF.get((T, "un")):
				ptx = _dsc_ef(ptx)
			mod, fn, how = _dsc_load(name, ptx, c.SMEM)
			W = st["unpool"]
			wp = W.contiguous().view(c.N // c.BM, c.BM, c.K // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)
			ent = dict(c=c, F=F, fn=fn, mod=mod, wp=wp, wmap=F["_TensorMap"](wp, c.BM))
			g = torch.Generator(device=dev)
			g.manual_seed(20261113 + T)
			x = torch.randn(T, c.K, generator=g, device=dev).to(torch.bfloat16)
			y = _dsc_run_up(ent, x, [])
			ref = x.double() @ W.double().t()
			base = st.get("up", {}).get(T)
			yb = _up_run(base, x, pdl=False) if base is not None else None
			torch.cuda.synchronize()
			err = float((y.double() - ref).norm() / ref.norm())
			same = bool(torch.equal(y, yb)) if yb is not None else None
			if not err < 5e-3 or same is False:
				raise RuntimeError(f"up selftest rel L2 {err:.2e} bitwise-vs-up {same}")
			st["dsc_up"][T] = ent
			_DSC_STATS[(T, "un")] = dict(name=name, how=how, rel=err, bitwise=same, ef=bool(_DSC_EF.get((T, "un"))))
		except Exception as ex:
			_DSC_STATS[(T, "un")] = dict(error=repr(ex)[:300])
	print("dsc routes:", " ".join(f"{t}:{n}:" + (f"ON rel {v['rel']:.1e} bitwise {v['bitwise']} ef {v['ef']}" if "error" not in v
		else "OFF " + v["error"][:120]) for (t, n), v in sorted(_DSC_STATS.items())),
		flush=True)


def _dsc_ok(t, n, dt):
	return isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == dt and t.numel() == n


_dsc_previous_kernel_fn = kernel_fn


def kernel_fn(data, state):
	_DSC_REC.clear()
	return _dsc_previous_kernel_fn(data, state)


_dsc_previous_decode_attention7 = _decode_attention7


def _decode_attention7(data, state, qkv):
	out = _dsc_previous_decode_attention7(data, state, qkv)
	_DSC_REC["qkv"], _DSC_REC["oin"] = qkv, out
	return out


_dsc_previous_boundary1 = _boundary1


def _dsc_boundary1(*a, **kw):
	if len(a) >= 9:
		_DSC_REC["h"] = a[8]
	return _dsc_previous_boundary1[(a[2],)](*a, **kw)


_boundary1 = _NtKernel("_boundary1", _dsc_boundary1)
_dsc_previous_route = _route


def _dsc_route(*a, **kw):
	if len(a) >= 8:
		_DSC_REC["xm"] = a[7]
	return _dsc_previous_route[(a[2],)](*a, **kw)


_route = _NtKernel("_route", _dsc_route)
_dsc_previous_dense = dense


def dense(x, w, T, state=None, name=None):
	if state is None or T not in (128, 256) or not _DSC_ON:
		return _dsc_previous_dense(x, w, T, state, name)
	bf = torch.bfloat16
	if name == "o":
		out = _dsc_previous_dense(x, w, T, state, name)
		_DSC_REC["Po"] = out[0]
		return out
	if name == "pr" and T in state.get("dsc_pr", {}) and w is state["pr"] and x.is_contiguous() and x.dtype == bf:
		r = _DSC_REC
		dl = [r.get("qkv") if _dsc_ok(r.get("qkv"), T * 2304, bf) else None,
			r.get("oin") if _dsc_ok(r.get("oin"), T * 1024, bf) else None,
			r.get("Po") if _dsc_ok(r.get("Po"), T * 8192, bf) else None]
		y = _dsc_run_pr(state["dsc_pr"][T], x, dl)
		r["pr"] = y
		return y.view(1, T, 4608), 1
	if name == "un" and T in state.get("dsc_up", {}) and w is state["unpool"] and x.is_contiguous() and x.dtype == bf:
		r = _DSC_REC
		dl = [r.get("pr") if _dsc_ok(r.get("pr"), T * 4608, torch.float32) else None,
			r.get("h") if _dsc_ok(r.get("h"), T * 8192, bf) else None,
			r.get("xm") if _dsc_ok(r.get("xm"), T * 4096, bf) else None]
		y = _dsc_run_up(state["dsc_up"][T], x, dl)
		return y.view(1, T, w.shape[0]), 1
	return _dsc_previous_dense(x, w, T, state, name)


_dsc_previous_prepare = prepare


def prepare(weights):
	st = _dsc_previous_prepare(weights)
	_dsc_build(st)
	torch.cuda.synchronize()
	return st
_C12V_ARM = [0]
_C12V_COMPILED = {}


class _c12v_T1(_c12_T1):
	def _build(self):
		_c12_T1._build(self)
		self.fn_c = self.fn
		if self.nsm not in _C12V_COMPILED:
			ptrs = [_c12_ptr(_c12_CUTE[d], 16) for d in _c12_DTYPES]
			_C12V_COMPILED[self.nsm] = _c12_cute.compile(_c12_launch, *ptrs, _c12_I32(0), _c12_I32(0),
				_c12_cuda.CUstream(0), self.nsm, 1)
		self.fn_kn = _C12V_COMPILED[self.nsm]
		self.fn = self.fn_c

	def __call__(self, attn, stream, local_start):
		self.fn = self.fn_kn if _C12V_ARM[0] == 1 else self.fn_c
		return _c12_T1.__call__(self, attn, stream, local_start)


def _c12_prepare_t1(weights):
	"""The shipped prepare (same inputs, same checks), building the two-arm _c12v_T1 instead of _c12_T1."""
	try:
		g = weights['attn_residual_gate'].float() / 0.3
		beta = _c12_torch.sigmoid(g)
		alpha = _c12_torch.sqrt(_c12_torch.clamp(_c12_torch.sigmoid(-g) * (1 + beta), min=1e-3))
		eff = lambda n: (weights[n].float() + 1).to(_c12_torch.bfloat16).contiguous()
		return _c12v_T1(weights['o'].contiguous(), weights['pooler'].contiguous(), weights['router'].float().contiguous(),
			weights['router_bias'].float().contiguous(), alpha.contiguous(), beta.contiguous(),
			eff('pre_ffn_norm'), eff('pre_expert_norm'))
	except (ValueError, AssertionError):
		return None


# Plain sources of the GPU modules (stack8). The CUDA modules are booth-algo code (George Wu's MoE kernels are
# our team's; where a kernel is ported from vjeux/okc-2026, its own header says so, Apache-2.0, see the top of
# this file). Comments are trimmed to save bytes; attribution lines are kept.
_cu_add('moe_main', r"""// Ported from vjeux/okc-2026 muse_moe_w4a16.py (commit f35a41e, Copyright Christopher Chedeau), Apache-2.0
// (see LICENSE-vjeux-okc-2026 in the reference kit): its CUDA source near-verbatim, built as the MAIN variant
#define OKC_NW 16
#define OKC_FAST1 0
#define OKC_EPI4 0
#define OKC_WGS 1
#define OKC_DQ7 1
#define OKC_PRMTSC 1
#define OKC_NS 3
#define OKC_NSF 3
#include <cuda_bf16.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_NACC 2
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#define OKC_FINCOL 1
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_CPFF 1
#define OKC_FCOSTBB OKC_FCOSTB
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_SPLIT 0
#define OKC_TINY 0
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_CPF 1
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#define OKC_WS 0
#define OKC_WGSX 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define OKC_UWARP 1
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define OKC_FINPF 0
#define OKC_WSNR 4
#define OKC_NOLOAD 0
template <bool V> struct okc_tag { static constexpr bool value = V; };
namespace okc {
#define OKC_L2H 1
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
	asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
	asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
#define IMB_BPF_ON (IMB_BPF != 0)
#define IMB_XR 1
constexpr int NTL = NT + (OKC_WGS ? 64 + 32 * IMB_XR : OKC_WS ? 32 : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
	const uint4* wA; const uint4* sA; const float* gsA;
	const uint4* wB; const uint4* sB; const float* gsB;
	const uint32_t* lut; const __nv_bfloat16* normw;
	const unsigned char* wAf; const unsigned char* wBf;
	const unsigned char* wAu; const unsigned char* wBu;
	const unsigned char* wAn; const unsigned char* wBn;
	const unsigned char* wAs; const unsigned char* wBs;
	__nv_bfloat16* xA; __nv_bfloat16* xB;
	int* xready;
	int* doneAs;
	uint32_t zero;
	const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
	int M, lo, nloc;
	int* ctr;
	int* doneA;
	__nv_bfloat16* inter;
	float* ybuf;
	float* ss;
	float* ss1;
	__nv_bfloat16* out;
	unsigned long long* dbg;
};
struct Smem {
	uint32_t lut[256];
	float red[1][1][1][RED_W];
	uint64_t bars[24];
	int wglast[4];
	int trelc[2];
	int wcp[JMAX + 1];
	int wcpB[JMAX + 1];
	int jrow[JMAX + 1];
	uint32_t wtot;
	uint32_t wtotB;
	uint32_t wtag;
	int wgr[4];
	int x0n, x0pad;
	unsigned long long wpa, wpb;
	int seq, fseq, preissued, preissuedB;
	int pfoff;
	int fcnt[32];
	void* xbuf_ptr;
	int cnt[64], off[64];
	int wc[NW][32];
	int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
	int njF, njS;
	int gen;
	float* ssp;
	int uslot[8];
	int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
	signed char eid[EMAX];
	short ent[EMAX];
	short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
	const int p = a * c;
	int q = __float2int_rz((float)p * rG);
	if (q * G > p) --q;
	else if ((q + 1) * G <= p) ++q;
	return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
																				 uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
	uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
	int sz = valid ? 16 : 0;
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
	return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
	return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	r0 = __funnelshift_r(q, q, 2) & M;
	r1 = __funnelshift_r(q, q, 6) & M;
	r2 = (q * 16u) & M;
	r3 = (q ^ (q * 256u)) & M;
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const int E = p.M * 8;
	const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
	const int i0 = warp * CH, i1 = min(E, i0 + CH);
	if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
	{
		constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
		int4 ev[LPT];
		const int E4 = E >> 2;
#pragma unroll
		for (int k = 0; k < LPT; ++k) {
			const int i4 = tid + k * NT;
			ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
		}
#pragma unroll
		for (int k = 0; k < LPT; ++k) {
			const int i4 = tid + k * NT;
			if (i4 < E4) {
				const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
				char4 c;
				c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
				c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
				c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
				c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
				*reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
			}
		}
	}
	CTA_SYNC();
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
	}
	CTA_SYNC();
	if (warp == 0) {
		int c[NW];
		int tot = 0;
#pragma unroll
		for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
		int incl = tot;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
		int off = incl - tot;
		S.cnt[lane] = tot;
		S.off[lane] = off;
		int o2 = off;
#pragma unroll
		for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
		const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
		const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
		int fi = nfj, si = nsj;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
			if (lane >= d) { fi += v1; si += v2; }
		}
		const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
		int fj = fi - nfj, sj = nfTot + si - nsj;
		for (int q = 0; q < nfj; ++q) {
			S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
		}
		if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
		if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
		__syncwarp();
	}
	CTA_SYNC();
	early_issue(p, S);
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0) {
			const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
			S.ent[q] = (short)i;
			S.pos[i] = (short)q;
		} else if (i < i1) {
			S.pos[i] = -1;
		}
		__syncwarp();
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
		__syncwarp();
	}
	CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) {
	return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		int tk = tok0 + h;
		if (tk < ntok) {
			float gt = r[h] * gsc, up = r[2 + h] * gsc;
			float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
			st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
		}
	}
}
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
																			float* sq) {
	const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		int tk = tok0 + h;
		float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
		sq[h] = v0 * v0 + v1 * v1;
		if (tk < ntok) {
			st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
			st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
		}
	}
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
		sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
		sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
	}
	if (g == 0) {
#pragma unroll
		for (int h = 0; h < 2; ++h)
			if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
	}
}
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
	const int rbs = PB ? RB_B : RB_A;
	const int njF = S.njF;
	const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
	const size_t blk = (size_t)S.jE[j] * rbs + rb;
	const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
							 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
	if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
																						uint4 (&x)[2 * NCH]) {
	const int g = lane >> 2, t = lane & 3;
	const int cnt = S.jC[j], st = S.jS[j];
	{
		const int r = g;
		if (r < cnt) {
			const __nv_bfloat16* row;
			if (PB) row = p.inter + (size_t)(st + r) * ID;
			else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
			const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
			for (int c = 0; c < NCH; ++c) {
				x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
				x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
			}
		} else {
#pragma unroll
			for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
		}
	}
}
constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
																						 __nv_bfloat16* x1s) {
	const int cnt = S.jC[j], st = S.jS[j];
	for (int i = lane; i < 8 * 64; i += 32) {
		const int r = i >> 6, c = i & 63;
		uint4 v = make_uint4(0, 0, 0, 0);
		if (8 + r < cnt) {
			const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
			const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
			v = PB ? __ldcg(src) : __ldg(src);
		}
		*reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
	}
	__syncwarp();
}
#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
														__nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const uint32_t k16 = 16u + p.zero;
	(void)k16;
	const int rbs = PB ? RB_B : RB_A;
	const int njF = S.njF;
	const int nU = v1 - v0;
	const int rsh = PB ? RB_B_LOG : RB_A_LOG;
	const int seq0 = seq;
	if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	int preB = 0;
	const bool cpf = OKC_CPF && !PB && cpf_ok;
	const int v0B = cB0, nB = cBn;
	const int pre = PB ? S.preissuedB : S.preissued;
	int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
	bool exh = poolBase >= nSall;
	int* pctr = p.ctr + (PB ? 1 : 0);
	auto take = [&]() -> int {
		if (snext < v1) return snext++;
		if (exh) return -1;
		const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
		const int v = poolBase + cl;
		if (v >= nSall) { exh = true; pend = -2; return -1; }
		pend = atomicAdd(pctr, 1);
		if (!PB) {
			const int jj = njF + (v >> rsh);
			S.dync[jj] += 1;
			jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
		}
		return v;
	};
	auto refill = [&](int sl) {
		const int v = take();
		if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
		else if (cpf && preB < nB) {
			ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
			S.uslot[sl] = BFLAG | (v0B + preB);
			++preB;
		} else {
			S.uslot[sl] = -1;
		}
	};
	if (tid == 0)
		for (int i = pre; i < OKC_NS; ++i) {
			const int sl = (seq0 + i) % OKC_NS;
			if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
			else refill(sl);
		}
	if (nU < OKC_NS) CTA_SYNC();
	uint4 x0[2 * NCH];
	int curj = -1;
	bool two = false;
	__nv_bfloat16* x1s = x1base + warp * 8 * X1P;
	float nwc0 = 0.f, nwc1 = 0.f;
	const int egg = (tid & 31) >> 2;
	if (PB && tid < 128) {
		const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
		const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
		nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
	}
	int nproc = 0;
	for (int i = 0;; ++i) {
		int v;
		if (i < nU) {
			v = v0 + i;
		} else {
			v = S.uslot[(seq0 + i) % OKC_NS];
			if (v < 0 || (!PB && (v & BFLAG))) break;
			v &= ~BFLAG;
		}
		const int j = njF + (v >> rsh), rb = v & (rbs - 1);
		float nwn0 = 0.f, nwn1 = 0.f;
		int vn = -1;
		if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
		if (PB && tid < 128 && vn >= 0) {
			const int rbq = (vn & ~BFLAG) & (rbs - 1);
			nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
		}
		if (j != curj) {
			curj = j;
			two = (OKC_SKT > 8) && S.jC[j] > 8;
			if (PB) {
				if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
				__syncwarp();
			}
			load_x_regs<PB>(p, S, j, lane, warp, x0);
			if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
		}
		const int sl = (seq0 + i) % OKC_NS;
		const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
		mbar_wait(bars + sl, par);
		const unsigned char* slot = ring + sl * UNIT_BYTES;
		const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
		const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
		float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
		const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
			const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
			const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
			const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
			const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
														 x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
			if (!two) {
#pragma unroll
				for (int st = 0; st < 4; ++st) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[st], r0, r1, r2, r3);
					mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
				}
			} else {
				const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
				const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
				const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
				for (int st = 0; st < 4; ++st) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[st], r0, r1, r2, r3);
					const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
					mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
					mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
				}
			}
		}
#undef MULG
#undef MULG8
		if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
		float* rd = &S.red[i & 1][warp][lane][0];
		*reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
		CTA_SYNC();
		if (tid == 0) {
			if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
			else refill(sl);
		}
		if (tid < (two ? 128 : 64)) {
			const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
			const int gg = ln >> 2, tt = ln & 3;
			float s0 = 0.f, s1 = 0.f;
#pragma unroll
			for (int ww = 0; ww < NW; ++ww) {
				const float* q = &S.red[i & 1][ww][ln][nt * 4];
				s0 += q[h];
				s1 += q[2 + h];
			}
			const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
			const int tk = nt * 8 + 2 * tt + h;
			if (!PB) {
				if (tk < cnt) {
					const float gsc = p.gsA[ce] * TWO62;
					const float gt = s0 * gsc, up = s1 * gsc;
					st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
				}
			} else {
				const float gsc = p.gsB[ce] * TWO62;
				const int n0 = rb * 16 + gg;
				const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
				float sq = v0f * v0f + v1f * v1f;
				if (tk < cnt) {
					st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
					st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
				}
				sq += __shfl_xor_sync(0xffffffffu, sq, 4);
				sq += __shfl_xor_sync(0xffffffffu, sq, 8);
				sq += __shfl_xor_sync(0xffffffffu, sq, 16);
				if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
			}
		}
		nwc0 = nwn0; nwc1 = nwn1;
		++nproc;
	}
	seq = seq0 + nproc;
	if (!PB) {
		__threadfence();
		CTA_SYNC();
		if (tid == 0) {
			if (nU > 0) {
				const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
				for (int jj = jf; jj <= jl; ++jj) {
					const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
					atomicAdd(p.doneA + jj, b - a);
				}
			}
			for (int jj = jdmin; jj <= jdmax; ++jj) {
				const int k = S.dync[jj];
				if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
			}
		}
	}
	if (!PB && tid == 0) S.preissuedB = preB;
	if (PB && tid == 0) S.preissuedB = 0;
	CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
														__nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const uint32_t k16 = 16u + p.zero;
	(void)k16;
	const int rbs = PB ? RB_B : RB_A;
	const int njF = S.njF;
	const int nU = v1 - v0;
	if (nU <= 0) return;
	const int seq0 = seq;
	if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	int preB = 0;
	const bool cpf = OKC_CPF && !PB && cpf_ok;
	const int v0B = cB0, nB = cBn;
	const int pre = PB ? S.preissuedB : S.preissued;
	for (int i = pre; i < OKC_NS; ++i) {
		const int sl = (seq0 + i) % OKC_NS;
		if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
		else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
	}
	uint4 x0[2 * NCH];
	int curj = -1;
	bool two = false;
	__nv_bfloat16* x1s = x1base + warp * 8 * X1P;
	float nwc0 = 0.f, nwc1 = 0.f;
	const int egg = (tid & 31) >> 2;
	if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
	for (int i = 0; i < nU; ++i) {
		const int v = v0 + i;
		const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
		float nwn0 = 0.f, nwn1 = 0.f;
		if (PB && tid < 128 && i + 1 < nU) {
			const int rbq = (v + 1) % rbs;
			nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
		}
		if (j != curj) {
			curj = j;
			two = (OKC_SKT > 8) && S.jC[j] > 8;
			if (PB) {
				if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
				__syncwarp();
			}
			load_x_regs<PB>(p, S, j, lane, warp, x0);
			if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
		}
		const int sl = (seq0 + i) % OKC_NS;
		const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
		mbar_wait(bars + sl, par);
		const unsigned char* slot = ring + sl * UNIT_BYTES;
		const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
		float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
		float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
		const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
			const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
			const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
			const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
			const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
														 x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
			if (!two) {
#pragma unroll
				for (int st = 0; st < 4; ++st) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[st], r0, r1, r2, r3);
					mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
				}
			} else {
				const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
				const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
				const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
				for (int st = 0; st < 4; ++st) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[st], r0, r1, r2, r3);
					const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
					mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
					mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
				}
			}
		}
#undef MULG
#undef MULG8
		if (!two) {
#pragma unroll
			for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
		}
		float* rd = &S.red[i & 1][warp][lane][0];
		*reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
		CTA_SYNC();
		if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
		else if (cpf && i + OKC_NS - nU < nB) {
			ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
			++preB;
		}
		if (tid < (two ? 128 : 64)) {
			const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
			const int gg = ln >> 2, tt = ln & 3;
			float s0 = 0.f, s1 = 0.f;
#pragma unroll
			for (int ww = 0; ww < NW; ++ww) {
				const float* q = &S.red[i & 1][ww][ln][nt * 4];
				s0 += q[h];
				s1 += q[2 + h];
			}
			const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
			const int tk = nt * 8 + 2 * tt + h;
			if (!PB) {
				if (tk < cnt) {
					const float gsc = p.gsA[ce] * TWO62;
					const float gt = s0 * gsc, up = s1 * gsc;
					st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
				}
			} else {
				const float gsc = p.gsB[ce] * TWO62;
				const int n0 = rb * 16 + gg;
				const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
				float sq = v0f * v0f + v1f * v1f;
				if (tk < cnt) {
					st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
					st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
				}
				sq += __shfl_xor_sync(0xffffffffu, sq, 4);
				sq += __shfl_xor_sync(0xffffffffu, sq, 8);
				sq += __shfl_xor_sync(0xffffffffu, sq, 16);
				if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
			}
		}
		nwc0 = nwn0; nwc1 = nwn1;
	}
	seq = seq0 + nU;
	if (!PB) {
		__threadfence();
		CTA_SYNC();
		if (tid == 0) {
			const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
			for (int jj = jf; jj <= jl; ++jj) {
				const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
				atomicAdd(p.doneA + jj, b - a);
			}
		}
	}
	if (!PB && tid == 0) S.preissuedB = preB;
	if (PB && tid == 0) S.preissuedB = 0;
	CTA_SYNC();
}
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
	const int nub = PB ? UB_B : UB_A;
	const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
	if (threadIdx.x == 0) {
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
								 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
	}
}
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<2> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<3> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<4> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<5> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<6> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<7> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <> struct WG<8> {
	static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
		asm volatile(
				"{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
				"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
				"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
				: "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
				, "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
				: "l"(desc));
	}
};
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
																							 int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
	const int g = lane >> 2;
	const uint32_t xb = smem_u32(xs);
	uint32_t A[2][8][4];
	uint32_t keep = 0;
#pragma unroll
	for (int cc = 0; cc < 4; ++cc) {
		const int sb = cc & 1;
		const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
		const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
		const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
		const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
		for (int st = 0; st < 4; ++st) {
			const uint32_t K92 = 0x6D806D80u;
			const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
			const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
			const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
			const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
			uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
			dq4((&w0.x)[st], r0, r1, r2, r3);
			dq4((&w1.x)[st], q0, q1, q2, q3);
			A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
			A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
			A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
			A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
		}
		wg_fence();
#pragma unroll
		for (int st = 0; st < 4; ++st) {
			const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
			WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
			WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
		}
		wg_commit();
		if (cc >= 1) {
			wg_wait<1>();
#pragma unroll
			for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
		}
	}
	wg_wait<0>();
#pragma unroll
	for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
	acc0[0][0] += __uint_as_float(keep & zero);
}
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
																						int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
	const int g = lane >> 2, t = lane & 3;
	const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#pragma unroll
	for (int cc = 0; cc < 4; ++cc) {
		const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
		const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
		const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
		for (int sp = 0; sp < 2; ++sp) {
			uint32_t a0[2][4], a1[2][4];
			(void)a1;
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int s2 = 2 * sp + h;
				uint32_t r0, r1, r2, r3;
				dq4((&w0.x)[s2], r0, r1, r2, r3);
				a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
			}
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) {
				const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
				mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
				mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
			}
		}
	}
}
template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
	const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
	const int g = lane >> 2, t = lane & 3;
	int* ctr = p.ctr + (PB ? 1 : 0);
	unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
	uint64_t* fb = S.bars + 5;
	__nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
	constexpr int NKS = HD / KS;
	int u = blockIdx.x;
	(void)ctr;
	if (u >= nF) return;
	constexpr int UBS = PB ? UB_B : UB_A;
	(void)ubs;
	auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
	auto wait_A = [&](int j) {
		if (PB) {
			if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
			CTA_SYNC();
		}
	};
	auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
	auto stage_x = [&](int j, int ks, int xsl) {
		const int cnt = S.jC[j], st = S.jS[j];
		const int ntl = (cnt + 7) >> 3;
		const int nrow = ntl * 8;
		__nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
		const int per = nrow * (KS / 8);
		if (is_nat(j)) {
			unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
			for (int i = tid; i < per; i += NT) {
				const int r = i >> 5, ch = i & 31;
				const bool v = r < cnt;
				const __nv_bfloat16* src;
				if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
				else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
				cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
			}
		} else {
			for (int i = tid; i < per; i += NT) {
				int r = i / (KS / 8), c = i - r * (KS / 8);
				bool v = r < cnt;
				const __nv_bfloat16* src;
				if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
				else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
				cp_async16(xs + r * XP_FT + c * 8, src, v);
			}
		}
		cp_commit();
	};
	const __nv_bfloat16* xsrc[8];
	uint32_t xdst[8];
	uint32_t xval = 0;
	int xn = 0;
	auto prep_x = [&](int j) {
		const int cnt = S.jC[j], st = S.jS[j];
		const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
		xval = 0;
		xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const int i = tid + k * NT;
			const int r = i >> 5, c = i & 31;
			const bool v = i < per && r < cnt;
			if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
			else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
			xdst[k] = r * XP_FT + c * 8;
			if (v) xval |= 1u << k;
		}
	};
	auto stage_xp = [&](int ks, int xsl) {
		__nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
		for (int k = 0; k < 8; ++k)
			if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
		cp_commit();
	};
	if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	int f = S.fseq;
	int xq = 0;
	int j, ub;
	job_of(u, j, ub);
#pragma unroll
	for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
	wait_A(j);
	if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
	while (true) {
		const int un = u + gridDim.x;
		int jn = 0, ubn = 0;
		if (un < nF) job_of(un, jn, ubn);
		const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
		const int ntile = (cnt + 7) >> 3;
		const int ntc = ntile;
		const bool nat = is_nat(j);
		const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
		float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
		for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
			for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
		for (int ks = 0; ks < NKS; ++ks) {
			if (OKC_XPRE) {
				if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
				else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
				else cp_commit();
			} else {
				if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
				else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
				else cp_commit();
			}
			cp_wait<1>();
			const int q = f + ks, sl = q % NSF;
			mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
			if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			CTA_SYNC();
			const unsigned char* slot = ring + sl * UNIT_BYTES;
			const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
			if (nat) {
				switch (ntc) {
					case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
					default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
				}
			} else {
				switch (ntc) {
					case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
					case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
					default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
				}
			}
			CTA_SYNC();
			++xq;
			const int kn = ks + NSF;
			if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
			else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
		}
		const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
		if (!PB) {
#pragma unroll
			for (int nt = 0; nt < FT_T / 8; ++nt)
				if (nt < ntile) {
					epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
				}
			__threadfence();
			CTA_SYNC();
			if (tid == 0) atomicAdd(p.doneA + j, 1);
		} else {
#pragma unroll
			for (int nt = 0; nt < FT_T / 8; ++nt)
				if (nt < ntile) {
					float sq0[2], sq1[2];
					epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
					(void)sq1;
					ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
				}
		}
		f += NKS;
		if (un >= nF) break;
		u = un; j = jn; ub = ubn;
	}
	cp_wait<0>();
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	if (tid == 0) S.fseq = f;
	CTA_SYNC();
}
template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
	fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
	return;
#endif
	if (OKC_FATSTATIC && S.njF > 0) {
		if (threadIdx.x == 0) S.preissued = 0;
		return;
	}
	const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
	const float rG = __fdividef(1.f, (float)gridDim.x);
	const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
	unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
	const int n = min(OKC_EARLYN, v1 - v0);
	if (threadIdx.x == NT - 32) {
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
		S.preissued = n > 0 ? n : 0;
	}
}
template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
	const float rG = __fdividef(1.f, (float)G);
	const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
	auto fcost = [](long long k) -> long long {
		const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
		return k > 0 ? (long long)fc * k : 0;
	};
	const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
	long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
	long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
	auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
	const long long WG = W(G);
	if (nF > 0 && WG > 0) {
		const float sc = __fdividef((float)nS, (float)WG);
		auto split = [&](int x) -> int {
			if (x >= G) return nS;
			const int v = __float2int_rz((float)W(x) * sc);
			return v < nS ? v : nS;
		};
		v0 = split(c); v1 = split(c + 1);
	} else {
		v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
	}
}
#define OKC_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
#define OKC_SC6LDS 1
constexpr int WGS_SCB = OKC_SC6 ? 768 : 1024;
constexpr int WGS_PIECE = 8192 + WGS_SCB;
constexpr int WGS_STAGE = 4 * WGS_PIECE;
static_assert(WGS_STAGE % 16 == 0 && WGS_STAGE <= UNIT_BYTES, "WGS stage");
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_RABB = BX_E + WGS_NX + 7;
static_assert(!WGS_RAB || (WGS_RABB + 1 <= 24 && IMB_XR && !IMB_BPF_ON), "WGS RAB (needs IMB_BPF=0)");
constexpr int WGS_TRELB = BX_E + WGS_NX + 8;
static_assert(!WGS_TREL || (WGS_TRELB + 2 <= 24 && IMB_XR), "WGS TREL barriers");
constexpr int WGS_REL = BX_E + WGS_NX;
static_assert(WGS_REL + 4 <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
	return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
	return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
	unsigned long long r = 0;
	for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
	return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
#define OKC_WGSA_S 100, 135, 150, 175, 173, 185, 200, 207
#define OKC_WGSB_S OKC_WGSB
constexpr int WGS_CA_S[8] = {OKC_WGSA_S};
constexpr int WGS_CB_S[8] = {OKC_WGSB_S};
constexpr unsigned long long WGS_PA_S = wgs_pack8(WGS_CA_S), WGS_PB_S = wgs_pack8(WGS_CB_S);
static_assert(WGS_CA_S[0] > 0 && WGS_CB_S[0] > 0, "WGS small-M cost tables: 1..255");
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(const Smem& S, int pb, int cnt) {
	return (int)(((pb ? S.wpb : S.wpa) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1
#define OKC_GATHB 8
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2
__device__ __forceinline__ bool wgs_tagok(const Smem& S, int pb) { return (S.wtag >> pb) & 1u; }
static_assert(OKC_WGSFCI < 4 * (4 / OKC_WGSGS), "the first stage's flush point is always reached: a tagged finisher has no pending flush");
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
	(void)tag;
	mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<2> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<3> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<4> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<5> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<6> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<7> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
template <> struct WGSMMA<8> {
	static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
								 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
	static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
		asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
								 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
	}
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
	const int ue = ((g1 - 1) >> 4) << 4;
	return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
	WS_JOIN();
	if ((threadIdx.x & 31) != 0) return;
	int ws = 0, n = 0;
	uint32_t wph = 0;
#pragma unroll 1
	for (int pb = 0; pb < 2; ++pb) {
		const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
		const int ubl = pb ? 4 : 5;
		const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
		for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
			if (gs == g1) gs = g0;
			const int u = gs >> 4, st = gs & 15;
			const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
			if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
			uint64_t* bar = S.bars + BW_F + ws;
			const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STAGE;
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STAGE) : "memory");
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
									 ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STAGE), "r"(smem_u32(bar)) L2H_ARG : "memory");
			if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
		}
	}
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
	asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");
	if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
	__syncwarp();
	if (IMB_XR) asm volatile("bar.arrive 8, 64;\n" ::: "memory");
	WS_JOIN();
	if ((threadIdx.x & 31) != 0) return;
	unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
	if (IMB_XR) mbar_wait(S.bars + WGS_REL + 4, 0);
	const int nf = IMB_XR ? S.x0n : 0;
	int xs = nf == WGS_NX ? 0 : nf, n = nf;
	uint32_t xph = nf == WGS_NX ? 1u : 0u;
#pragma unroll 1
	for (int pb = 0; pb < 2; ++pb) {
		const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
		const int ubl = pb ? 4 : 5;
		const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
		int curj = -1, npad = 8;
		const __nv_bfloat16* jb = xsrc;
		const int i0 = pb ? 0 : nf;
#pragma unroll 1
		for (int i = i0, gs = sp + i0 < g1 ? sp + i0 : sp + i0 - g1 + g0; i < g1 - g0; ++i, ++gs, ++n) {
			if (gs == g1) gs = g0;
			const int u = gs >> 4, st = gs & 15;
			const int j = u >> ubl;
			if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
			if (j != curj) {
				curj = j;
				npad = ((S.jC[j] + 7) >> 3) << 3;
				jb = xsrc + (size_t)S.jrow[j] * HD;
				if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
			}
			if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
			uint64_t* bar = S.bars + BX_F + xs;
			const uint32_t bytes = (uint32_t)npad * 512u;
			uint32_t pfb = 0;
			const float* pfsrc = nullptr;
			if (IMB_BPF && pb && npad <= 16 && (g1 & 15) != 0 && gs == (((g1 - 1) >> 4) << 4) && gs >= g0) {
				const int* fc = wgs_cnt(p, 1) + blockIdx.x * 4;
				const int need = 16 - (g1 - gs);
				int cv[4];
#pragma unroll
				for (int w = 0; w < 4; ++w) asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(cv[w]) : "l"(fc + w) : "memory");
				if (min(min(cv[0], cv[1]), min(cv[2], cv[3])) >= need) {
					asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
					asm volatile("fence.proxy.async.global;\n" ::: "memory");
					pfb = (uint32_t)npad * 256u;
					pfsrc = wgs_fix(p, 1) + (size_t)(blockIdx.x * 4) * WGS_FIXW;
					S.pfoff = WGS_NS * UNIT_BYTES + xs * WGS_XS + (int)bytes;
				}
			}
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes + 4u * pfb) : "memory");
			if (pfb) {
#pragma unroll
				for (int w = 0; w < 4; ++w)
					asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
											 ::"r"(smem_u32(xring + xs * WGS_XS + bytes + w * pfb)), "l"(pfsrc + (size_t)w * WGS_FIXW), "r"(pfb), "r"(smem_u32(bar)) : "memory");
			}
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
									 ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
			if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
		}
	}
}
// (booth-algo wgs-x W1d, 2026-11-01; our edit of George Wu's WGS) the releaser warp is idle until phase A's first
__device__ __forceinline__ void wgs_xearly(const Params& p, Smem& S) {
	constexpr unsigned FULL = 0xffffffffu;
	const int lane = threadIdx.x & 31, nj = S.njF + S.njS, G = gridDim.x, c = blockIdx.x;
	uint32_t tot = 0;
	for (int j0 = 0; j0 < nj; j0 += 32) {
		const int j = j0 + lane;
		tot += __reduce_add_sync(FULL, j < nj ? (uint32_t)wgs_cost(S, 0, S.jC[j]) << 9 : 0u);
	}
	const uint32_t x0 = tot * (uint32_t)c / (uint32_t)G, x1 = tot * (uint32_t)(c + 1) / (uint32_t)G;
	uint32_t carry = 0, pre0 = 0, pre1 = 0, cs0 = 1, cs1 = 1;
	int lo0 = 0, lo1 = 0;
	for (int j0 = 0; j0 < nj; j0 += 32) {
		const int j = j0 + lane;
		const uint32_t cs = j < nj ? (uint32_t)wgs_cost(S, 0, S.jC[j]) : 0u, v = cs << 9;
		uint32_t incl = v;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const uint32_t t = __shfl_up_sync(FULL, incl, d); if (lane >= d) incl += t; }
		const uint32_t ex = carry + incl - v;
		const unsigned b0 = __ballot_sync(FULL, j < nj && ex <= x0), b1 = __ballot_sync(FULL, j < nj && ex <= x1);
		if (b0) { const int k = 31 - __clz(b0); lo0 = j0 + k; pre0 = __shfl_sync(FULL, ex, k); cs0 = __shfl_sync(FULL, cs, k); }
		if (b1) { const int k = 31 - __clz(b1); lo1 = j0 + k; pre1 = __shfl_sync(FULL, ex, k); cs1 = __shfl_sync(FULL, cs, k); }
		carry += __shfl_sync(FULL, incl, 31);
	}
	const int g0 = (lo0 << 9) + (int)((x0 - pre0) / cs0);
	const int g1 = c == G - 1 ? (nj << 9) : (lo1 << 9) + (int)((x1 - pre1) / cs1);
	const int nf = min(WGS_NX, g1 - g0), sp = wgs_split(0, g0, g1);
	if (lane == 0) {
		unsigned char* xring = reinterpret_cast<unsigned char*>(S.xbuf_ptr) + WGS_NS * UNIT_BYTES;
		int nis = 0, pj = -1, jr = 0;
#pragma unroll 1
		for (int i = 0; i < nf; ++i) {
			const int gs = sp + i < g1 ? sp + i : sp + i - g1 + g0, st = gs & 15, jj = gs >> 9;
			const int npad = ((S.jC[jj] + 7) >> 3) << 3;
			if (jj != pj) {
				pj = jj; jr = 0;
#pragma unroll 4
				for (int k = 0; k < jj; ++k) jr += ((S.jC[k] + 7) >> 3) << 3;
			}
			while (ld_acquire(p.xready + jj) < npad) __nanosleep(32);
			uint64_t* bar = S.bars + BX_F + i;
			const uint32_t bytes = (uint32_t)npad * 512u;
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
									 ::"r"(smem_u32(xring + i * WGS_XS)), "l"(p.xA + (size_t)jr * HD + (size_t)st * npad * 256), "r"(bytes),
									 "r"(smem_u32(bar)) : "memory");
			nis = i + 1;
		}
		S.x0n = nis;
		mbar_arrive1(S.bars + WGS_REL + 4);
	}
	__syncwarp();
}
__device__ void wgs_releaser(const Params& p, Smem& S) {
	asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");
	asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
	wgs_xearly(p, S);
	asm volatile("bar.sync 8, 64;\n" ::: "memory");
	{
		const int lane = threadIdx.x & 31, b0 = S.wgr[2], b1 = S.wgr[3];
		const int ue = (b1 - 1) >> 4;
		if (b1 > b0 && (b1 & 15) != 0 && (ue << 4) >= b0) {
			const int jj = ue >> 4, cnt = S.jC[jj];
			float* y0 = p.ybuf + (size_t)S.jS[jj] * HD + (ue & 15) * 256;
#pragma unroll 1
			for (int r = 0; r < cnt; ++r) {
				float4* y = reinterpret_cast<float4*>(y0 + (size_t)r * HD);
				y[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
				y[lane + 32] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
		}
		__syncwarp();
		if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + 6 + (S.gen & 1)) : "memory");
	}
	if ((threadIdx.x & 31) != 0) return;
	const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
	uint32_t ph = 0;
	int carry = 0;
#pragma unroll 1
	for (int pass = 0; pass < 2; ++pass) {
		const int a = pass ? g0 : sp, b = pass ? sp : g1;
#pragma unroll 1
		for (int gs = a; gs < b;) {
			const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (b - gs));
			gs += s1 - s0;
			if (s0 != 0 || s1 != 16) {
				if (wgs_tagok(S, 0) && ((S.jC[u >> 5] + 7) >> 3) <= 4) {
					const int k = s1 == 16 ? 1 : 0;
					mbar_wait(S.bars + WGS_TRELB + k, 0u);
					int n;
					asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(n) : "r"(smem_u32(&S.trelc[k])) : "memory");
					if (n) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(n) : "memory");
				}
				continue;
			}
			const int r = u & 3;
			mbar_wait(S.bars + WGS_REL + r, (ph >> r) & 1u);
			ph ^= 1u << r;
			if ((u & 1) == 0 && gs + 16 <= b) { carry = 4; continue; }
			asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(carry + 4) : "memory");
			carry = 0;
		}
	}
	while (ld_acquire(p.ctr + 6 + (S.gen & 1)) < (int)gridDim.x) __nanosleep(64);
	mbar_arrive1(S.bars + WGS_RABB);
}
__device__ void wgs_gather(const Params& p, Smem& S) {
	const int tid = threadIdx.x, nj = S.njF + S.njS;
	const int R = S.jrow[nj];
	const float rG = __fdividef(1.f, (float)gridDim.x);
	const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
	int j = 0;
	static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
	constexpr int GB = OKC_GATHB;
	for (int qb = q0; qb < q1; qb += GB) {
		uint4 v[GB];
		uint4* d[GB];
#pragma unroll
		for (int k = 0; k < GB; ++k) {
			const int q = qb + k;
			d[k] = nullptr;
			if (q < q1) {
				while (S.jrow[j + 1] <= q) ++j;
				const int r = q - S.jrow[j], cnt = S.jC[j];
				if (r < cnt) {
					const int ntt = (cnt + 7) >> 3;
					d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
					v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
				}
			}
		}
#pragma unroll
		for (int k = 0; k < GB; ++k)
			if (d[k]) *d[k] = v[k];
	}
	CTA_SYNC();
	if (tid == 0) {
		int jj = 0;
		for (int q = q0; q < q1;) {
			while (S.jrow[jj + 1] <= q) ++jj;
			const int e = min(q1, S.jrow[jj + 1]);
			asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
			q = e;
		}
	}
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
	const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
	const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
	if (!PB) {
		const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
		const float gsc = p.gsA[e] * TWO62;
		__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = nt * 8 + 2 * t + h;
			if (tk < cnt) {
				const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
				const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
				st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
										 __float2bfloat16(probe_q(v)));
			}
		}
	} else {
		const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
		const float gsc = p.gsB[e] * TWO62;
		const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = tok0 + h;
			if (tk < cnt) {
				st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
				st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
			}
		}
	}
}
#define IMB_EP 1
#define IMB_EPPRE 7
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile_r(const Params& p, int cnt, int base, float ea, float eb, int r16, int nt,
																							 const float* d4) {
	const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
	if (!PB) {
		const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
		__nv_bfloat16* xb = p.xB + (size_t)base + (col & 7);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = nt * 8 + 2 * t + h;
			if (tk < cnt) {
				const float gt = d4[h] * ea, up = d4[2 + h] * ea;
				const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
				st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
										 __float2bfloat16(probe_q(v)));
			}
		}
	} else {
		const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = tok0 + h;
			if (tk < cnt) {
				st_keep_f32(p.ybuf + ((size_t)(base + tk) * HD + n0), d4[h] * ea);
				st_keep_f32(p.ybuf + ((size_t)(base + tk) * HD + n0 + 8), d4[2 + h] * eb);
			}
		}
	}
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
	if (pd.kind == 0) return;
	const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
	constexpr int UBL = PB ? 4 : 5;
	const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	if (pd.kind == 1) {
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
		pd.kind = 0;
		return;
	}
	int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
	constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
	if constexpr (DF) {
	if (pd.kind == 2) {
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
		pd.kind = 0;
		return;
	}
	if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	pd.kind = 0;
	} else {
	if (wt == 0) {
		int old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
		S.wglast[wg] = old + pd.nst == 16;
	}
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	const bool last = S.wglast[wg];
	pd.kind = 0;
	if (!last) return;
	}
	float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
	const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
	for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
		float4 v[2];
#pragma unroll
		for (int k = 0; k < 2; ++k)
			if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
		for (int k = 0; k < 2; ++k)
			if (nt0 + k < ntt) {
				*reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
				const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
				wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
			}
	}
	if (wt == 0) *fc = 0;
	if (!PB) {
		asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
		if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
	}
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
																				int& seq, WgsPend& pd) {
	const int tid = threadIdx.x, lane = tid & 31;
	const int warp = WARP_IDX(tid);
	const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
	constexpr int UBL = PB ? 4 : 5;
	const uint32_t k16c = 16u + p.zero;
	const uint32_t scb = 0x60006000u + p.zero;
	const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
	float d[WGS_NT][4];
	constexpr int GS = OKC_WGSGS;
	uint32_t af[2][GS][4];
	int prev = -1;
	const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
	const unsigned char* pc0 = ring + wg * WGS_PIECE;
	float epa = 0.f, epb = 0.f;
	auto epload = [&]() {
		const int e = S.jE[u >> UBL];
		if (!PB) {
			epa = __ldg(p.gsA + e) * TWO62;
		} else {
			const int n0 = ((u & 15) * 16 + wg * 4 + wp) * 16 + g;
			const float gsc = __ldg(p.gsB + e) * TWO62;
			epa = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc;
			epb = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
		}
	};
	if (IMB_EP && NTT <= IMB_EPPRE) epload();
	auto stage = [&](auto first) {
		constexpr bool FIRST = decltype(first)::value;
		const int ws = seq % WGS_NS, xs = seq % WGS_NX;
		wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
		const unsigned char* pc = pc0 + ws * UNIT_BYTES;
		wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
		const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
		uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
		const uint4 s03 = *reinterpret_cast<const uint4*>(pc + 8192 + (wp * 8 + g) * 16);
		uint2 s45 = make_uint2(0u, 0u);
#pragma unroll
		for (int lg = 0; lg < 4; ++lg) {
			const uint4 cwg = cwn;
			if (lg == OKC_SC6LDS) s45 = *reinterpret_cast<const uint2*>(pc + 8192 + 512 + (wp * 8 + g) * 8);
			const uint32_t wa = lg < 2 ? s03.x : s03.w, wb = lg < 2 ? s03.y : s45.x, wc = lg < 2 ? s03.z : s45.y;
			if (lg < 3) {
				cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
			} else if (lane == 0) {
				mbar_arrive1(S.bars + BW_E + ws);
			}
#pragma unroll
			for (int h = 0; h < 4 / GS; ++h) {
				const int ci = lg * (4 / GS) + h;
#pragma unroll
				for (int jj = 0; jj < GS; ++jj) {
					const int js = h * GS + jj;
					const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
					uint32_t r0, r1, r2, r3;
					dq4(q, r0, r1, r2, r3);
					const int pi = (lg & 1) * 4 + js;
					const uint32_t sv = pi == 0 ? wa * 16u
														: pi == 1 ? wa >> 2
														: pi == 2 ? wb * 4u
														: pi == 3 ? wb >> 6
														: pi == 4 ? wc >> 4
														: pi == 5 ? __funnelshift_r(wc, wc, 10)
														: pi == 6 ? __byte_perm(wa, wb, 0x7341u)
														:           __byte_perm(wc, wb, 0x6250u);
					const uint32_t sgp = (sv & 0x03F003F0u) | scb;
					af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
					af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
				}
				wg_fence();
#pragma unroll
				for (int jj = 0; jj < GS; ++jj) {
					if (FIRST && ci == 0 && jj == 0)
						WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
					else
						WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
														 xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
				}
				wg_commit();
				wg_wait<1>();
				if (ci == 0) {
					if (prev >= 0) {
						if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
						prev = -1;
					}
				}
				if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
			}
		}
		prev = xs;
		++seq;
	};
	stage(okc_tag<true>{});
#pragma unroll 1
	for (int st = s0 + 1; st < s1; ++st) stage(okc_tag<false>{});
	wg_wait<0>();
	if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
	if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
	if constexpr (PB) {
		if (slot >= 0) {
			static_assert(IMB_EP, "WGS RAB: the epilogue operands come from epload");
			const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
			if (NTT > IMB_EPPRE) epload();
			const int cnt = S.jC[j], base = S.jS[j];
			mbar_wait(S.bars + WGS_RABB, 0u);
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) {
				const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * (lane & 3);
#pragma unroll
				for (int h = 0; h < 2; ++h) {
					if (tok0 + h < cnt) {
						float* y = p.ybuf + (size_t)(base + tok0 + h) * HD + n0;
						asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y), "f"(d[nt][h] * epa) : "memory");
						asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(y + 8), "f"(d[nt][2 + h] * epb) : "memory");
					}
				}
			}
			return;
		}
	}
	if (slot >= 0) {
		float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
		if constexpr (NTT <= 4 && !PB) {
			if (wgs_tagok(S, 0)) {
				const uint32_t tag = (uint32_t)S.gen | 0x80000000u;
				unsigned long long* fw = reinterpret_cast<unsigned long long*>(wgs_fix(p, 0) + (size_t)(slot * 4 + wg) * WGS_FIXW) + wt;
				int* fc = wgs_cnt(p, 0) + slot * 4 + wg;
				if (wt == 0) {
					uint32_t old;
					asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(tag) : "memory");
					S.wglast[wg] = old == tag;
				}
				asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
				if (!__all_sync(0xffffffffu, S.wglast[wg] != 0)) {
#pragma unroll
					for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
						for (int i = 0; i < 4; ++i)
							asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(fw + (nt * 4 + i) * 128),
													 "l"(((unsigned long long)tag << 32) | (unsigned long long)__float_as_uint(d[nt][i])) : "memory");
					if (wt == 0) mbar_arrive1(S.bars + WGS_TRELB + (s1 == 16 ? 1 : 0));
					return;
				}
				float v[NTT][4];
				for (;;) {
					bool ok = true;
#pragma unroll
					for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
						for (int i = 0; i < 4; ++i) {
							unsigned long long w;
							asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];\n" : "=l"(w) : "l"(fw + (nt * 4 + i) * 128) : "memory");
							v[nt][i] = __uint_as_float((uint32_t)w);
							ok = ok && (uint32_t)(w >> 32) == tag;
						}
					if (__all_sync(0xffffffffu, ok)) break;
					__nanosleep(32);
				}
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
					for (int i = 0; i < 4; ++i) {
						asm volatile("st.relaxed.gpu.global.b64 [%0], %1;\n" ::"l"(fw + (nt * 4 + i) * 128), "l"(0ull) : "memory");
						d[nt][i] += v[nt][i];
					}
				if (wt == 0) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(fc), "r"(0) : "memory");
				const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
				if (IMB_EP && NTT > IMB_EPPRE) epload();
				const int cnt = S.jC[j], base = S.jrow[j] * HD;
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt) {
					const float d4[4] = {d[nt][0], d[nt][1], d[nt][2], d[nt][3]};
					if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
					else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
				}
				asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
				if (wt == 0) {
					atomicAdd(&S.trelc[s1 == 16 ? 1 : 0], 1);
					mbar_arrive1(S.bars + WGS_TRELB + (s1 == 16 ? 1 : 0));
				}
				return;
			}
		}
#define IMB_BFIN 1
#define IMB_AFIN 0
		if ((PB ? (IMB_BFIN && s0 == 0) : (IMB_AFIN && s1 == 16)) && ((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1)) {
			if (pd.kind) wgs_flush<PB>(p, S, pd);
			int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
			int pfo = -1;
			if (PB && IMB_BPF && NTT <= 2) asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(pfo) : "r"(smem_u32(&S.pfoff)));
			if (pfo >= 0) {
				const unsigned char* src = ring + pfo + (wg * NTT * 128 + wt) * 16;
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
				const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
				if (IMB_EP && NTT > IMB_EPPRE) epload();
				const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
				for (int nt = 0; nt < NTT; ++nt) {
					const float4 v = *reinterpret_cast<const float4*>(src + nt * 2048);
					const float d4[4] = {d[nt][0] + v.x, d[nt][1] + v.y, d[nt][2] + v.z, d[nt][3] + v.w};
					if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
					else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
				}
				if (wt == 0) *fc = 0;
				return;
			}
			if (wt == 0) { while (ld_acquire(fc) < 16 - (s1 - s0)) __nanosleep(32); }
			asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
			float4 v[NTT];
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
			const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
			if (IMB_EP && NTT > IMB_EPPRE) epload();
			const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
			for (int nt = 0; nt < NTT; ++nt) {
				const float d4[4] = {d[nt][0] + v[nt].x, d[nt][1] + v[nt].y, d[nt][2] + v[nt].z, d[nt][3] + v[nt].w};
				if (IMB_EP) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d4);
				else wgs_epi_tile<PB>(p, S, j, r16, nt, d4);
			}
			if (wt == 0) *fc = 0;
			if (!PB) pd = WgsPend{1, u, -1, 0};
			return;
		}
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt)
			asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
									 "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
		pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
		return;
	}
	const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
	if (IMB_EP) {
		if (NTT > IMB_EPPRE) epload();
		const int cnt = S.jC[j], base = PB ? S.jS[j] : S.jrow[j] * HD;
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile_r<PB>(p, cnt, base, epa, epb, r16, nt, d[nt]);
	} else {
#pragma unroll
		for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
	}
	if (!PB) {
		if (IMB_XR) mbar_arrive1(S.bars + WGS_REL + (u & 3));
		else pd = WgsPend{1, u, -1, 0};
	}
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
	constexpr int UBL = PB ? 4 : 5;
	WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
	for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
		if (gs >= ge) {
			const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
			if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
		}
		const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
		const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
		const int ntt = (S.jC[u >> UBL] + 7) >> 3;
		switch (ntt) {
			case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
			default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
		}
		gs += s1 - s0;
	}
	wgs_flush<PB>(p, S, pd);
}
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
	uint32_t acc = 0, accB = 0, cmA = 1, cmB = 1;
	for (int j = 0; j < nj; ++j) {
		S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
		const uint32_t ca = (uint32_t)wgs_cost(S, 0, S.jC[j]), cb = (uint32_t)wgs_cost(S, 1, S.jC[j]);
		acc += ca << 9;
		accB += cb << 8;
		cmA = max(cmA, ca); cmB = max(cmB, cb);
	}
	S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
	S.wtot = acc; S.wtotB = accB;
	S.wtag = (acc >= 18u * cmA * gridDim.x ? 1u : 0u) | (accB >= 18u * cmB * gridDim.x ? 2u : 0u);
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
	const int* pre = pb ? S.wcpB : S.wcp;
	int lo = 0, hi = nj;
	while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
	const uint32_t cs = (uint32_t)wgs_cost(S, pb, S.jC[lo]);
	return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
	const uint32_t tot = pb ? S.wtotB : S.wtot;
	g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
	g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
	const int nj = S.njF + S.njS;
	wgs_prefix(S, nj);
	wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
	wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
	const uint32_t tot = pb ? S.wtotB : S.wtot;
	const int j = s >> (9 - pb);
	const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(S, pb, S.jC[j]);
	int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
	if (c > G - 1) c = G - 1;
	while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
	while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
	return c;
}
template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
	const int njF = S.njF, njS = S.njS;
	const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
	const int nS = njS * rbs, nF = njF * ubs;
	if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
	const int G = gridDim.x, c = blockIdx.x;
	int v0, v1;
	const int nSs = nS - dyn_pool(nS, G);
	skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
	int cB0 = 0, cBn = 0;
	bool cpf = false;
	if (!PB) {
		const int nFB = njF * UB_B;
		if (c >= nFB) {
			int b1;
			skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
			cBn = b1 - cB0;
			cpf = OKC_CPFF || njF == 0;
		}
	}
	skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
									reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
}
__device__ __forceinline__ float* ss_cur() {
	unsigned long long v;
	asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
	return reinterpret_cast<float*>(v);
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	__nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
	const int tid = threadIdx.x;
	DBG(0);
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	if (tid == 0) { S.wpa = BIG ? WGS_PA : WGS_PA_S; S.wpb = BIG ? WGS_PB : WGS_PB_S; }
	if (tid >= NT) {
		if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
		else if (!IMB_XR || tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
		else wgs_releaser(p, S);
		return;
	}
#if FAST1_ON
	if (tid >= NT - 32) {
		const int ln = tid & 31;
		uint32_t m = 0;
		const int E8 = p.M * 8;
		const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
		if (ln == 0) {
			for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
			for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
			for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
			asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		}
		if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		for (int i = ln + 64; i < E8; i += 32) {
			const int e = __ldg(p.topk_ids + i) - p.lo;
			if (e >= 0 && e < p.nloc) m |= 1u << e;
		}
		m = __reduce_or_sync(0xffffffffu, m);
		if (ln == 0) {
			const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
			const float rG = __fdividef(1.f, (float)gridDim.x);
			const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
			const int n = min(OKC_FAST1, v1 - v0);
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			for (int i = 0; i < n; ++i) {
				const int v = v0 + i;
				const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
				const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
				unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
										 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
			}
			S.preissued = n > 0 ? n : 0;
		}
	}
#endif
	for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
		asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
	for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
		const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
		uint32_t b;
		if (ex == 15 && mt == 7) {
			b = 0xFFFFu;
		} else {
			float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
			v *= 0x1p64f;
			b = __float_as_uint(sgn ? -v : v) >> 16;
		}
		S.lut[i] = b | (b << 16);
	}
	if (tid == 0) {
#if !FAST1_ON
		for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
		if (IMB_XR) for (int k = 0; k < 4; ++k) mbar_init(S.bars + WGS_REL + k, NT);
		if (IMB_XR) mbar_init(S.bars + WGS_REL + 4, 1);
		mbar_init(S.bars + WGS_RABB, 1);
		mbar_init(S.bars + WGS_TRELB, 4);
		mbar_init(S.bars + WGS_TRELB + 1, 4);
		S.trelc[0] = 0;
		S.trelc[1] = 0;
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		S.preissued = 0;
#endif
		S.seq = 0;
		S.fseq = 0;
		S.preissuedB = 0;
		S.pfoff = -1;
		S.xbuf_ptr = xbuf;
		const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
		S.gen = gen;
		S.ssp = (gen & 1) ? p.ss1 : p.ss;
	}
#if SKDYN
	for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
	route(p, S);
	__threadfence_block();
	asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32 + 32 * IMB_XR) : "memory");
	DBG(1);
	{
		float* other = (S.gen & 1) ? p.ss : p.ss1;
		for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
		if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
		if (blockIdx.x == 0 && tid == 0) p.ctr[6 + ((S.gen + 1) & 1)] = 0;
	}
	if (tid < 32) {
		const int nj = S.njF + S.njS;
		int carry = 0;
		for (int j0 = 0; j0 < nj; j0 += 32) {
			const int j = j0 + tid;
			const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
			int incl = v;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
			if (j < nj) S.jrow[j] = carry + incl - v;
			carry += __shfl_sync(0xffffffffu, incl, 31);
		}
		if (tid == 0) S.jrow[nj] = carry;
	}
	CTA_SYNC();
	wgs_gather(p, S);
	DBG(7);
	WS_JOIN();
	DBG(6);
	{
		unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
		int seq = 0;
		wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
		DBG(2);
		wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
		DBG(3);
	}
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	CTA_SYNC();
	int* bc_ = p.ctr + 4 + (S.gen & 1);
	if (tid == 0) {
		__threadfence();
		const int old = atomicAdd(bc_, 1);
		if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
	}
	{
		static_assert(HD == NT * 8, "8 columns per thread");
		float* red = reinterpret_cast<float*>(xbuf);
		const int lane = tid & 31, warp = WARP_IDX(tid);
		const int pass0 = 0;
#pragma unroll 1
		for (int pass = pass0; pass < 2; ++pass) {
		const bool real = pass != 0;
		if (real) {
			if (tid == 0) { while (ld_acquire(bc_) < (int)gridDim.x) __nanosleep(64); }
			CTA_SYNC();
			DBG(4);
			const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
			if (i0 < 2) p.ctr[i0] = 0;
			for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
			for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
			for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
		}
		const int tkend = real ? p.M : min(p.M, (int)blockIdx.x + 1);
		for (int tk = blockIdx.x; tk < tkend; tk += gridDim.x) {
			int qv[8];
#pragma unroll
			for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
			float ps[8];
#pragma unroll
			for (int sl = 0; sl < 8; ++sl) {
				ps[sl] = 0.f;
				if (real && qv[sl] >= 0) {
					const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
					const float4 a = __ldg(src), b = __ldg(src + 1);
					reinterpret_cast<float4*>(xbuf)[64 + (sl * 2) * NT + tid] = a;
					reinterpret_cast<float4*>(xbuf)[64 + (sl * 2 + 1) * NT + tid] = b;
					ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
				}
			}
#pragma unroll
			for (int sl = 0; sl < 8; ++sl)
				if (qv[sl] >= 0) {
#pragma unroll
					for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
				}
			if (lane == 0) {
#pragma unroll
				for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
			}
			CTA_SYNC();
			if (tid < 8) {
				float tsum = 0.f;
				for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
				red[NW * 8 + tid] = tsum;
			}
			CTA_SYNC();
			float acc[8];
#pragma unroll
			for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
			for (int sl = 0; sl < 8; ++sl)
				if (qv[sl] >= 0) {
					const float r = (real ? p.topk_w[tk * 8 + sl] : 0.f) * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
					const float4 a = real ? reinterpret_cast<const float4*>(xbuf)[64 + (sl * 2) * NT + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
					const float4 b = real ? reinterpret_cast<const float4*>(xbuf)[64 + (sl * 2 + 1) * NT + tid] : make_float4(0.f, 0.f, 0.f, 0.f);
					acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
					acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
				}
			uint4 o;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
			for (int i = 0; i < 4; ++i) {
				__nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
				ow[i] = *reinterpret_cast<uint32_t*>(&v);
			}
			if (real) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
			CTA_SYNC();
		}
		}
	}
	DBG(5);
}
}
#define OKC_OFF(f) (long long)((const char*)&qp.f - (const char*)&qp)
extern "C" __global__ void wgs_query(long long* o) {
	okc::Params qp;
	o[0] = sizeof(okc::Params);
	o[1] = (((sizeof(okc::Smem) + 127) / 128) * 128) + (long long)okc::WGS_NS * okc::UNIT_BYTES + (long long)okc::WGS_NX * okc::WGS_XS;
	o[2] = okc::NTL; o[3] = okc::EMAX; o[4] = okc::WGS_XROWS; o[5] = (long long)okc::WGS_FIXF; o[6] = okc::HD;
	o[7] = okc::WGS_SLOTS; o[8] = okc::WGS_FIXW; o[9] = okc::JMAX;
	long long* f = o + 16;
	f[0] = OKC_OFF(wA); f[1] = OKC_OFF(sA); f[2] = OKC_OFF(gsA); f[3] = OKC_OFF(wB); f[4] = OKC_OFF(sB); f[5] = OKC_OFF(gsB);
	f[6] = OKC_OFF(lut); f[7] = OKC_OFF(normw); f[8] = OKC_OFF(wAf); f[9] = OKC_OFF(wBf); f[10] = OKC_OFF(wAu); f[11] = OKC_OFF(wBu);
	f[12] = OKC_OFF(wAn); f[13] = OKC_OFF(wBn); f[14] = OKC_OFF(wAs); f[15] = OKC_OFF(wBs); f[16] = OKC_OFF(xA); f[17] = OKC_OFF(xB);
	f[18] = OKC_OFF(xready); f[19] = OKC_OFF(doneAs); f[20] = OKC_OFF(zero); f[21] = OKC_OFF(x); f[22] = OKC_OFF(topk_ids);
	f[23] = OKC_OFF(topk_w); f[24] = OKC_OFF(M); f[25] = OKC_OFF(lo); f[26] = OKC_OFF(nloc); f[27] = OKC_OFF(ctr);
	f[28] = OKC_OFF(doneA); f[29] = OKC_OFF(inter); f[30] = OKC_OFF(ybuf); f[31] = OKC_OFF(ss); f[32] = OKC_OFF(ss1);
	f[33] = OKC_OFF(out); f[34] = OKC_OFF(dbg);
}
template __global__ void okc::moe_fused<true>(okc::Params);
template __global__ void okc::moe_fused<false>(okc::Params);
""",
	['okc::moe_fused<true>', 'okc::moe_fused<false>'],
	['-std=c++20', '--expt-relaxed-constexpr', '-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__', '-D__CUDA_NO_BFLOAT16_CONVERSIONS__', '-D__CUDA_NO_HALF2_OPERATORS__', '-DOKC_SC6=1', '-DOKC_CDRY', '-DOKC_FINX=0', '-DWGS_RAB=1', '-DIMB_BPF=0', '-DWGS_TREL=1'])
_cu_add('gm_bs1', r"""#define L2HW_SFX ".L2::cache_hint"
#define L2HW_OP ", %4"
#define L2HW_ARG , "l"(0x12F0000000000000ull)
// Ported from vjeux/okc-2026 muse_moe_w4a16.py (commit f35a41e, Copyright Christopher Chedeau), Apache-2.0: the TINY
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short bf16_t;
#define OKC_FAST1 2
#define OKC_WSNR 4
#define OKC_XS 0
#define OKC_BPF 0
#define OKC_R2 0
#define OKC_L2PF 0
#define OKC_L2PFAT 0
#define OKC_DIAG 0
#define OKC_SWP 0
#define OKC_RREL 0  // 1: doneA credits as red.release.gpu (no separate fence), the grid-barrier arrival as atom.release.gpu,
#define OKC_PSLEEP 64
#define POLL_SLEEP() do { if (OKC_PSLEEP > 0) __nanosleep(OKC_PSLEEP); } while (0)
#define OKC_IL 0
									// doneA credit per job, so phase B of job j has the later jobs' phase A as slack (not in the reference)
namespace okc {
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
static_assert(NW == 8 || NW == 16, "the unit layout splits K into 8 x 512 (two warps share a 512-K slice at NW 16)");
constexpr int NH = OKC_NH;
constexpr int NTL = NT + 32 * NH + (OKC_CW ? 32 : 0);  // + helper warp(s) (+ credit warp)
static_assert(NH == 1 || (NH == 2 && OKC_HI && !OKC_IL), "two helpers need OKC_HI (no thread-0 issue) and the reference split");
static_assert(!(OKC_CO && (OKC_IL || OKC_BPF || OKC_L2PF)), "OKC_CO: own split; not with IL / BPF / L2PF");
#define OKC_PR 0
static_assert(!OKC_PR || (OKC_ER && OKC_NW == 16), "OKC_PR: pairwise partial reduction for NW 16 with ER");
constexpr int NPART = OKC_PR ? NW / 2 : NW;
constexpr int NRB = OKC_WSNR;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int NCH = 64 / NW;
constexpr int SK_T = 8;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9;
constexpr int MMAX = 8, EMAX = MMAX * 8, JMAX = 32 + EMAX / 64 + 8;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6 ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
static_assert(!OKC_SC6 || (OKC_NW == 16 && OKC_PRMTSC && OKC_ER), "OKC_SC6: the NW 16 / ER / PRMTSC builds only");
static_assert(OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
static_assert(OKC_FAST1 <= OKC_NS, "the early copies go into ring slots 0..FAST1-1");
struct Params {
	const unsigned char* wAu; const unsigned char* wBu;
	const float* gsA; const float* gsB;
	const bf16_t* normw;
	const bf16_t* x; const int* topk_ids; const float* topk_w;
	int* ctr;
	int* doneA;
	bf16_t* inter;
	float* ybuf;
	float* ss;
	float* ss1;
	bf16_t* out;
	unsigned long long* dbg;
	int M, lo, nloc;
	uint32_t zero;
};
struct Smem {
	uint32_t lut[256];
	float red[NRB][NW][32][4];
	uint64_t wse[8], wsrf[8], wsre[8];
	uint64_t xfull, xempty;
	int wsr[4];
	int wco[8];
	int jdone[JMAX];
	uint64_t bars[12];
	int preissued;
	int cnt[64], off[64];
	int wc[NW][32];
	int jE[JMAX], jS[JMAX], jC[JMAX];
	int njS;
	int jok;
	int gen;
	float* ssp;
	signed char eid[EMAX];
	short ent[EMAX];
	short pos[EMAX];
};
__device__ __forceinline__ unsigned long long gtimer() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
	return t;
}
#define DBG(k)
#define DBGT(k)
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
	const int p = a * c;
	int q = __float2int_rz((float)p * rG);
	if (q * G > p) --q;
	else if ((q + 1) * G <= p) ++q;
	return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
	uint32_t r;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
	return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
																				 uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ void red_release(int* a, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ int atom_release(int* a, int v) {
	int o;
	asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(o) : "l"(a), "r"(v) : "memory");
	return o;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
	return v;
}
__device__ __forceinline__ float* ss_cur() { return reinterpret_cast<const Smem*>(smem_raw)->ssp; }
__device__ __forceinline__ void dq4x2_s(uint32_t qa, uint32_t qb, uint32_t sg, uint32_t sg8, uint32_t (&a)[4], uint32_t (&b)[4]);
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	uint32_t q2, q6;
	asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
	asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
	r0 = q2 & M;
	r1 = q6 & M;
	r2 = (q << 4) & M;
	r3 = (q ^ (q << 8)) & M;
	return;
	r0 = q & M;
	r1 = (q * 16u) & M;
	r2 = __funnelshift_l(q, q, 10) & M;
	r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}
__device__ __forceinline__ uint32_t bmul2_(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
__device__ __forceinline__ void dq4x2_s(uint32_t qa, uint32_t qb, uint32_t sg, uint32_t sg8, uint32_t (&a)[4], uint32_t (&b)[4]) {
	constexpr uint32_t M = 0x81C081C0u;
	uint32_t a2, b2, a6, b6;
	asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(a2) : "r"(qa));
	asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(b2) : "r"(qb));
	asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(a6) : "r"(qa));
	asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(b6) : "r"(qb));
	const uint32_t a4 = qa << 4, b4 = qb << 4, a8 = qa << 8, b8 = qb << 8;
	a[0] = bmul2_(a2 & M, sg); b[0] = bmul2_(b2 & M, sg);
	a[1] = bmul2_(a6 & M, sg8); b[1] = bmul2_(b6 & M, sg8);
	a[2] = bmul2_(a4 & M, sg); b[2] = bmul2_(b4 & M, sg);
	a[3] = bmul2_((qa ^ a8) & M, sg8); b[3] = bmul2_((qb ^ b8) & M, sg8);
}
__device__ void route(const Params& p, Smem& S) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int E = p.M * 8;
	const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
	const int i0 = warp * CH, i1 = min(E, i0 + CH);
	if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#pragma unroll 8
	for (int i = tid; i < E; i += NT) {
		int e = __ldg(p.topk_ids + i) - p.lo;
		S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
	}
	CTA_SYNC();
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
	}
	CTA_SYNC();
	if (warp == 0) {
		int c[NW];
		int tot = 0;
#pragma unroll
		for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
		int incl = tot;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
		int off = incl - tot;
		S.cnt[lane] = tot;
		S.off[lane] = off;
		int o2 = off;
#pragma unroll
		for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
		const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
		int si = nsj;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) {
			int v2 = __shfl_up_sync(0xffffffffu, si, d);
			if (lane >= d) si += v2;
		}
		const int nsTot = __shfl_sync(0xffffffffu, si, 31);
		const int sj = si - nsj;
		if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
		if (lane == 0) S.njS = nsTot;
		__syncwarp();
	}
	CTA_SYNC();
	for (int base = i0; base < i1; base += 32) {
		const int i = base + lane;
		const int e = (i < i1) ? (int)S.eid[i] : -1;
		const unsigned peers = __match_any_sync(0xffffffffu, e);
		if (e >= 0) {
			const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
			S.ent[q] = (short)i;
			S.pos[i] = (short)q;
		} else if (i < i1) {
			S.pos[i] = -1;
		}
		__syncwarp();
		if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
		__syncwarp();
	}
	CTA_SYNC();
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#define SC6M 0x03F003F0u
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int c, uint32_t C) {
	if (c == 0) return ((W << 4) & SC6M) | C;
	if (c == 1) return ((W >> 2) & SC6M) | C;
	if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
	return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ uint32_t bf2_lo(uint32_t s) {
	uint32_t r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ uint32_t bf2_hi(uint32_t s) {
	uint32_t r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int j, int rb, unsigned char* slot, uint64_t* bar) {
	const int rbs = PB ? RB_B : RB_A;
	const size_t blk = (size_t)S.jE[j] * rbs + rb;
	const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2HW_SFX " [%0], [%1], %2, [%3]" L2HW_OP ";\n"
							 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2HW_ARG : "memory");
}
__device__ __forceinline__ unsigned char* xs_base() {
	return smem_raw + ((sizeof(Smem) + 127) / 128) * 128 + OKC_NS * UNIT_BYTES;
}
__device__ __forceinline__ unsigned char* xb_base(const Params& p) { return xs_base() + (OKC_XS ? p.M * HD * 2 : 0); }
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
	const int g = lane >> 2, t = lane & 3;
	const int cnt = S.jC[j], st = S.jS[j];
	const int r = g;
	if (r < cnt) {
		const bf16_t* row;
		if (PB) row = p.inter + (size_t)(st + r) * ID;
		else row = (OKC_XS ? reinterpret_cast<const bf16_t*>(xs_base()) : p.x) + (size_t)(S.ent[st + r] >> 3) * HD;
		const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
		if (PB && OKC_BPF) {
			const uint4* sb = reinterpret_cast<const uint4*>(xb_base(p) + (size_t)r * ID * 2 + (warp * (64 * NCH) + 16 * t) * 2);
#pragma unroll
			for (int c = 0; c < NCH; ++c) { x[2 * c] = sb[c * 8]; x[2 * c + 1] = sb[c * 8 + 1]; }
			return;
		}
		if (!PB && OKC_XS) {
#pragma unroll
			for (int c = 0; c < NCH; ++c) { x[2 * c] = src[c * 8]; x[2 * c + 1] = src[c * 8 + 1]; }
			return;
		}
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
			x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
		}
	} else {
#pragma unroll
		for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
	}
}
__device__ __forceinline__ void unit_map(const Smem& S, bool PB, int i, int& j, int& rb) {
	const int* rc = S.wco + (PB ? 4 : 0);
	const int rbc = PB ? RB_B : RB_A, n0c = rc[1] - rc[0];
	if (i < n0c) { const int vc = rc[0] + i; j = vc / rbc; rb = vc - j * rbc; }
	else { j = S.njS - 1; rb = rc[2] + (i - n0c); }
	return;
	const int r0 = PB ? S.wsr[2] : S.wsr[0];
	const int rbs = PB ? RB_B : RB_A, v = r0 + i;
	j = v / rbs; rb = v - j * rbs;
}
__device__ __forceinline__ int nunits(const Smem& S, bool PB) {
	const int* r = S.wco + (PB ? 4 : 0);
	return (r[1] - r[0]) + (r[3] - r[2]);
	const int n = PB ? S.wsr[3] - S.wsr[2] : S.wsr[1] - S.wsr[0];
	return OKC_IL ? n * S.njS : n;
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, unsigned char* ring) {
	const int sl = q % OKC_NS;
	int j, rb;
	if (q < nA) { unit_map(S, false, q, j, rb); ring_issue<false>(p, S, j, rb, ring + sl * UNIT_BYTES, S.bars + sl); }
	else { unit_map(S, true, q - nA, j, rb); ring_issue<true>(p, S, j, rb, ring + sl * UNIT_BYTES, S.bars + sl); }
}
__device__ __forceinline__ void l2pf_issue(const Params& p, const Smem& S) {
	const int nB = nunits(S, true);
	for (int k = OKC_NS; k < OKC_NS + OKC_L2PF && k < nB; ++k) {
		int j, rb;
		unit_map(S, true, k, j, rb);
		const unsigned char* src = p.wBu + ((size_t)S.jE[j] * RB_B + rb) * (size_t)UNIT_BYTES;
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(UNIT_BYTES) : "memory");
	}
}
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, unsigned char* ring, uint64_t* bars, int seq0) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const uint32_t k16 = 16u + p.zero;
	const uint32_t sc6c = 0x60006000u + p.zero;
	(void)k16;
	const int nU = nunits(S, PB);
	uint4 x0[2 * NCH];
	int curj = -1, pj = 0;
	float lgs = 0.f;
	uint32_t lnw0 = 0u, lnw1 = 0u;
	for (int i = 0; i < nU; ++i) {
		int j, rbl;
		unit_map(S, PB, i, j, rbl);
		if (PB && (unsigned)(warp - 2) < OKC_WSBLK && i == nU - 1 - (warp - 2)) {
			const int n0l = rbl * 16 + (lane >> 2);
			lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
			lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
		}
		if (j != curj) {
			curj = j;
			if (PB) {
				if (lane == 0) {
					if (warp == 2) {
						while (ld_acquire(p.doneA + j) < RB_A) POLL_SLEEP();
						asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.jok)), "r"(j + 1) : "memory");
					} else {
						int v;
						do {
							asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.jok)) : "memory");
							if (v > j) break;
							__nanosleep(32);
						} while (true);
					}
				}
				__syncwarp();
				if (i == 0) DBG(6);
			}
			bool same = false;
			if (!PB && OKC_XSKIP && i > 0) {
				const int g = lane >> 2, jp = pj;
				const bool eq = S.jC[j] == S.jC[jp] && (g >= S.jC[j] || (S.ent[S.jS[j] + g] >> 3) == (S.ent[S.jS[jp] + g] >> 3));
				same = __all_sync(0xffffffffu, eq);
			}
			if (!same) load_x_regs<PB>(p, S, j, lane, warp, x0);
			pj = j;
		}
		if (OKC_L2PF && OKC_L2PFAT && !PB && tid == 0 && i == max(0, nU - 1 - OKC_L2PFAT)) l2pf_issue(p, S);
		const int q = seq0 + i;
		const int sl = q % OKC_NS;
		mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
		const unsigned char* slot = ring + sl * UNIT_BYTES;
		const uint32_t scw6 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
		const uint32_t sch6 = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
#define SCW(c) 0u
		uint4 wv[NCH];
#pragma unroll
		for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
		__syncwarp();
		if (lane == 0) mbar_arrive1(S.wse + sl);
		if (!OKC_HI && tid == 0) {
			const int nA = nunits(S, false), N = nA + nunits(S, true);
			if (q + OKC_NS < N) {
				mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1));
				ws_issue(p, S, q + OKC_NS, nA, ring);
			}
		}
		float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
		float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const uint4 w = wv[c];
			const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
			const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
			const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
			const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
														 x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
			for (int st = 0; st < 4; ++st) {
				uint32_t r0, r1, r2, r3;
				dq4(ww[st], r0, r1, r2, r3);
				mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
								 bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
			}
		}
#pragma unroll
		for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
		const int bb = q % NRB;
		mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
		*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
		__syncwarp();
		if (lane == 0 && warp < NPART) mbar_arrive1(S.wsrf + bb);
	}
	if (OKC_L2PF && !OKC_L2PFAT && !PB && tid == 0) l2pf_issue(p, S);
	if (PB && (unsigned)(warp - 2) < OKC_WSBLK && warp - 2 < nU) {
		const int ul = nU - 1 - (warp - 2);
		const int q = seq0 + ul, bb = q % NRB;
		int j, rb;
		unit_map(S, true, ul, j, rb);
		const int gg = lane >> 2, tt = lane & 3;
		mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
		float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int w = 0; w < NPART; ++w) {
			const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
			sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
		}
		const int cnt = S.jC[j], st = S.jS[j];
		const int n0 = rb * 16 + gg;
		const float gsc = lgs * TWO62;
		const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int tk = 2 * tt + h;
			const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
			float sq = v0f * v0f + v1f * v1f;
			if (tk < cnt) {
				p.ybuf[(size_t)(st + tk) * HD + n0] = v0f;
				p.ybuf[(size_t)(st + tk) * HD + n0 + 8] = v1f;
			}
			sq += __shfl_xor_sync(0xffffffffu, sq, 4);
			sq += __shfl_xor_sync(0xffffffffu, sq, 8);
			sq += __shfl_xor_sync(0xffffffffu, sq, 16);
			if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
		}
	}
}
__device__ void credit_warp(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	WS_JOIN();
	if (lane == 0) {
		const int nA = nunits(S, false);
		int i = 0;
		while (i < nA) {
			int j, rb, k = i + 1;
			unit_map(S, false, i, j, rb);
			for (; k < nA; ++k) { int jk, rk; unit_map(S, false, k, jk, rk); if (jk != j) break; }
			const int cnt = k - i;
			int v;
			while (true) {
				asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.jdone[j])) : "memory");
				if (v >= cnt) break;
				__nanosleep(32);
			}
			__threadfence();
			atomicAdd(p.doneA + j, cnt);
			DBGT(7);
			i = k;
		}
	}
	__syncwarp();
	WS_JOIN();
}
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring, int hidx) {
	const int lane = threadIdx.x & 31;
	WS_JOIN();
	const int a0 = S.wsr[0], a1 = S.wsr[1];
	const int nA = nunits(S, false), nB = nunits(S, true), N = nA + nB;
	if (hidx == 0 && lane == 0)
		for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, ring);
	const int qlastA = nA > hidx ? hidx + ((nA - 1 - hidx) / NH) * NH : -1;
	int cntj = 0;
	const int gg = lane >> 2, tt = lane & 3;
	const int Nh = N - min(OKC_WSBLK, nB);
	static_assert(!OKC_HI || OKC_ER, "OKC_HI needs the early-release barriers (OKC_ER)");
	static_assert(!OKC_HI || OKC_NS >= OKC_WSBLK, "the helper issues refills only while it runs epilogues");
	for (int q = hidx; q < Nh; q += NH) {
		if (OKC_HI && q + OKC_NS < N) {
			mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
			if (lane == 0) ws_issue(p, S, q + OKC_NS, nA, ring);
		}
		const bool PB = q >= nA;
		int j, rb;
		unit_map(S, PB, PB ? q - nA : q, j, rb);
		const int bb = q % NRB;
		mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
		float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int w = 0; w < NPART; ++w) {
			const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
			sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
		}
		__syncwarp();
		if (lane == 0) mbar_arrive1(S.wsre + bb);
		const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
		if (!PB) {
			const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int tk = 2 * tt + h;
				if (tk < cnt) {
					const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
					p.inter[(size_t)(st + tk) * ID + rb * 8 + gg] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
				}
			}
			__syncwarp();
			if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); }
		} else {
			const float gsc = p.gsB[ce] * TWO62;
			const int n0 = rb * 16 + gg;
			const float nw0 = 1.f + bf2f(p.normw[n0]), nw1 = 1.f + bf2f(p.normw[n0 + 8]);
#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const int tk = 2 * tt + h;
				const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
				float sq = v0f * v0f + v1f * v1f;
				if (tk < cnt) {
					p.ybuf[(size_t)(st + tk) * HD + n0] = v0f;
					p.ybuf[(size_t)(st + tk) * HD + n0 + 8] = v1f;
				}
				sq += __shfl_xor_sync(0xffffffffu, sq, 4);
				sq += __shfl_xor_sync(0xffffffffu, sq, 8);
				sq += __shfl_xor_sync(0xffffffffu, sq, 16);
				if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
			}
		}
	}
	if (!OKC_RREL) __threadfence();
	WS_JOIN();
}
}
using namespace okc;
extern "C" __global__ void __launch_bounds__(NTL, 1) moe_bs1(const __grid_constant__ Params p) {
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
	const int tid = threadIdx.x;
	DBG(0);
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	if (OKC_CW && tid >= NT + 32 * NH) { credit_warp(p, S); return; }
	if (tid >= NT) { ws_helper(p, S, ring, (tid - NT) >> 5); return; }
	if (tid >= NT - 32) {
		const int ln = tid & 31;
		uint32_t m = 0;
		const int E8 = p.M * 8;
		const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
		if (ln == 0) {
			for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
			for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
			for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_ER ? NPART : 1); mbar_init(S.wsre + k, 1); }
			mbar_init(&S.xfull, 1); mbar_init(&S.xempty, NW);
			asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		}
		if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
		m = __reduce_or_sync(0xffffffffu, m);
		if (ln == 0) DBGT(32);
		if (ln == 0) {
			const float rG = __fdividef(1.f, (float)gridDim.x);
			const int ne = __popc(m), nS = ne >= 2 ? (ne - 1) * RB_A : RB_A;
			const int cf = (ne < 2 && OKC_COROT) ? ((int)blockIdx.x + (int)gridDim.x / 2) % (int)gridDim.x : (int)blockIdx.x;
			const int v0 = muldiv_g(nS, cf, gridDim.x, rG), v1 = muldiv_g(nS, cf + 1, gridDim.x, rG);
			const int n = ne ? min(OKC_FAST1, v1 - v0) : 0;
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			for (int i = 0; i < n; ++i) {
				const int v = v0 + i;
				const int e = (int)__fns(m, 0, (OKC_CO && __popc(m) == 1 ? 0 : (v >> RB_A_LOG)) + 1), rbi = v & (RB_A - 1);
				const unsigned char* src = p.wAu + ((size_t)e * RB_A + rbi) * (size_t)UNIT_BYTES;
				unsigned char* slot = ring + i * UNIT_BYTES;
				asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
				asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2HW_SFX " [%0], [%1], %2, [%3]" L2HW_OP ";\n"
										 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2HW_ARG : "memory");
			}
			S.preissued = n > 0 ? n : 0;
			for (int k = 0; k < JMAX; ++k) S.jdone[k] = 0;
			DBGT(33);
			S.jok = 0;
		}
	}
	for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
		asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
	if (!OKC_R2 && tid == 0) {
		const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
		S.gen = gen;
		S.ssp = (gen & 1) ? p.ss1 : p.ss;
	}
	route(p, S);
	DBG(1);
	{
		float* other = (S.gen & 1) ? p.ss : p.ss1;
		for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
		if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
	}
	if (tid == 0) {
		const int G = gridDim.x, c = blockIdx.x;
		const float rG = __fdividef(1.f, (float)G);
		const int nA = OKC_IL ? RB_A : S.njS * RB_A, nB = OKC_IL ? RB_B : S.njS * RB_B;
		S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
		S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
		const int n1 = S.njS > 0 ? S.njS - 1 : 0, last = S.njS > 0 ? 1 : 0;
		const int a10 = muldiv_g(n1 * RB_A, c, G, rG), a11 = muldiv_g(n1 * RB_A, c + 1, G, rG);
		const int cr = OKC_COROT ? (c + G / 2) % G : c;
		const int ne = n1 + 1;
		const int qa0 = muldiv_g(ne * RB_A, c, G, rG), qa1 = muldiv_g(ne * RB_A, c + 1, G, rG);
		const int pb0 = muldiv_g(ne * (RB_A + RB_B), c, G, rG) - qa0, pb1 = muldiv_g(ne * (RB_A + RB_B), c + 1, G, rG) - qa1;
		const int b20 = pb0 / ne, b21 = pb1 / ne;
		const bool bal = n1 > 0;
		S.wco[0] = a10; S.wco[1] = a11;
		S.wco[2] = bal ? qa0 - a10 : muldiv_g(last * RB_A, cr, G, rG); S.wco[3] = bal ? qa1 - a11 : muldiv_g(last * RB_A, cr + 1, G, rG);
		S.wco[4] = bal ? pb0 - b20 : 0; S.wco[5] = bal ? pb1 - b21 : 0;
		S.wco[6] = bal ? b20 : muldiv_g(last * RB_B, cr, G, rG); S.wco[7] = bal ? b21 : muldiv_g(last * RB_B, cr + 1, G, rG);
	}
	WS_JOIN();
	{
		skinny_ring_ws<false>(p, S, ring, S.bars, 0);
		DBG(2);
		skinny_ring_ws<true>(p, S, ring, S.bars, nunits(S, false));
		DBG(3);
	}
	WS_JOIN();
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	constexpr int FSEGP = HD / (NT * 4);
	const int itp = blockIdx.x;
	const bool hasp = itp < p.M * FSEGP;
	const int tkp = hasp ? itp / FSEGP : 0;
	int qvp[8];
	float wvp[8];
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
		wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
	}
	CTA_SYNC();
	if (tid == 0) {
		int* bc = p.ctr + 4 + (S.gen & 1);
		int old;
		if (OKC_RREL) old = atom_release(bc, 1);
		else { __threadfence(); old = atomicAdd(bc, 1); }
		if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
		while (ld_acquire(bc) < (int)gridDim.x) POLL_SLEEP();
	}
	CTA_SYNC();
	DBG(4);
	{
		const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
		for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
	}
	constexpr int FSEG = HD / (NT * 4);
	if (hasp) {
		const int col = (itp % FSEG) * (NT * 4) + tid * 4;
		float ssv[8];
		float4 yv[8];
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
			yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
		}
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			if (qvp[s] >= 0) {
				const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
				acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
			}
		}
		uint2 o;
		o.x = f2bf2(acc.x, acc.y);
		o.y = f2bf2(acc.z, acc.w);
		*reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
	}
	for (int it = blockIdx.x + gridDim.x; it < p.M * FSEG; it += gridDim.x) {
		const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			const int q = S.pos[tk * 8 + s];
			if (q >= 0) {
				const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
				const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
				acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
			}
		}
		uint2 o;
		o.x = f2bf2(acc.x, acc.y);
		o.y = f2bf2(acc.z, acc.w);
		*reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
	}
	DBG(5);
}
extern "C" __global__ void query_smem(int* out) { out[0] = (int)sizeof(okc::Smem); }
""",
	['moe_bs1'],
	['-std=c++20', '--expt-relaxed-constexpr', '-DOKC_PRMTSC=1', '-DOKC_NS=3', '-DOKC_S4=1', '-DOKC_NW=16', '-DOKC_ER=1', '-DOKC_HI=1', '-DOKC_NH=2', '-DOKC_POLL1=1', '-DOKC_CW=1', '-DOKC_CO=1', '-DOKC_XSKIP=1', '-DOKC_COROT=1', '-DOKC_L2HW=1', '-DOKC_SC6=1', '-DOKC_BAL=1', '-DOKC_WSBLK=0'])
_cu_add('mx', r"""// mx.cu -- booth-algo OKC worker moe-rw (2026-11-02): routed-experts kernel for the small-batch board shapes.
// job's token rows), two helper warps (cross-warp reduction, epilogues), a credit warp (per-job doneA publication).
// Reused with credit (teammate code): George Wu's (team GeorgeWu1204) s4 dequant precode, SC6 6-bit scale fields,
// 16-row x 4096-K unit packing and mma fragment layout (moe_bs1.cu / moe_mid.cu, ported from vjeux/okc-2026,
// Apache-2.0); this kernel reads the board file's own moe_bs1 SC6 weight copies (wAu / wBu, folded global scales).
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef unsigned short bf16_t;
#define MX_STGA 1
#define MX_EPT 1
#define MX_ERA 0
#define MX_DBG 0
#define MX_DIAG 0
#define MX_DBGB 0
#define MX_NRB (MX_T2 ? 2 : 4)
#define MX_SLEEP 32
#define MX_NPRE 1
#define MX_RC 104
#define MX_RE 64
#define MX_END2 0  // 1: the two helper warps and the credit warp arrive at the grid barrier themselves (3 per CTA, no CTA bar 2)
#define MX_TWS 3
#define MX_REL 1  // release atomics (no full fence) for the grid barrier arrival and the doneA credits
#define MX_RED2 1
#define MX_NS 3
#define MX_STGR 8
#define MX_STGB 0
#define MX_STG2 1  // the credit warp stages the token rows (the producer only queues the job switches)
#define MX_DIRECT0 0
#define MX_PTR 0
#define MX_DN 0
#define MX_SLA 1
#define MX_EF 1
#define MX_FAKEPRE 0
#define MX_EXL 0
#define MX_T1E 0
#define MX_PDLY 0
#define MX_TLATE 0
#define MX_HNOP 0
#define MX_HPF 1
#define MX_SSACC 1
#define MX_J2F 1
#define MX_PUBTO 50000
#define MX_POOL 3
namespace mx {
constexpr int HD = 4096, ID = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int WP = NW, WH0 = NW + 1, WC = NW + 3;
constexpr int NTL = (NW + 4) * 32;
constexpr int NS = MX_NS;
constexpr int NRB = MX_NRB;
constexpr int NCH = 4;
constexpr int RB_A = 512, RB_B = 256;
constexpr int UNIT_CODES = 32768, UNIT_BYTES = 35840;
constexpr int MMAX = 32, EMAX = MMAX * 8;
constexpr int JMAX = 64;
constexpr int UMAX = 512;
constexpr uint32_t LOTC_PERM[24] = {
		0x3210u, 0x2310u, 0x3120u, 0x1320u, 0x2130u, 0x1230u, 0x3201u, 0x2301u, 0x3021u, 0x0321u, 0x2031u, 0x0231u,
		0x3102u, 0x1302u, 0x3012u, 0x0312u, 0x1032u, 0x0132u, 0x2103u, 0x1203u, 0x2013u, 0x0213u, 0x1023u, 0x0123u};
constexpr int TPJ = MX_T2 ? 16 : 8;
constexpr int RW = MX_T2 ? 8 : 4;
constexpr int SROW = HD * 2 + 16;
constexpr int STG_BYTES = (MX_STGR > 0 ? MX_STGR : 1) * SROW;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
	const unsigned char* wAu; const unsigned char* wBu;
	const float* gsA; const float* gsB;
	const bf16_t* normw;
	const bf16_t* x; const int* ids; const float* tw;
	int* ctr;
	int* doneA;
	int* pool;
	bf16_t* inter;
	float* ybuf;
	float* ss0; float* ss1;
	bf16_t* out;
	unsigned long long* dbg;
	int M, lo, nloc, zero;
	const int* pub;
	int early;
};
struct Smem {
	uint64_t full[NS], empty[NS];
	uint64_t sfull, sfree;
	uint64_t tready;
	uint32_t sq[8];
	int sqn;
	uint64_t rfull[NRB], rfree[NRB];
	alignas(16) float red[NRB][RW / 4][NW][32][4];
	int gen, nU, nJ, npre, pre0, jw, p3, np;
	float* ssp;
	int bb0[4], bl[4];
	int cnt[32], off[33], run[32];
	int jE[JMAX], jS[JMAX], jN[JMAX];
	int jdone[JMAX];
	uint32_t ul[UMAX];
	short ent[EMAX];
	short pos[EMAX];
	int ftok[TPJ];
	int pcl[32];
	int CT, pcw, cw, u0, u1;
	signed char evs[EMAX];
	float twv[EMAX];
};
extern __shared__ __align__(128) unsigned char smem_raw[];
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ unsigned long long gtimer() {
	unsigned long long t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}
#define TL8(q, k) do { } while (0)
#define TLS8(sw, k) do { } while (0)
#define DBG(k) do { } while (0)
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint32_t mbar_arrive_st(uint64_t* bar) {
	unsigned long long st;
	asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];\n" : "=l"(st) : "r"(smem_u32(bar)) : "memory");
	return (uint32_t)st;
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void cpa16(uint32_t dst, const void* src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpa_mbar_arrive(uint64_t* bar) {
	asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ int ld_relaxed_gpu(const int* a) {
	int v;
	asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ int ld_acquire_gpu(const int* a) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ int atom_add_release_gpu(int* a, int v) {
	int old;
	asm volatile("atom.add.release.gpu.global.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(a), "r"(v) : "memory");
	return old;
}
__device__ __forceinline__ void red_add_release_gpu(int* a, int v) {
	asm volatile("red.add.release.gpu.global.s32 [%0], %1;\n" ::"l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_cta_s(int* a, int v) {
	asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(a)), "r"(v) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ int ld_acquire_cta_s(const int* a) {
	int v;
	asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(a)) : "memory");
	return v;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
	uint32_t r;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((uint32_t)h << 16); }
__device__ __forceinline__ uint32_t f2bf2(float lo, float hi) {
	uint32_t r;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
	return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
																				 uint32_t b1) {
	asm volatile(
			"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
			: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// George Wu's s4 precode (moe_bs1.cu -DOKC_S4=1): one 32-bit word -> 4 bf16x2 A-fragment registers (e2m1 * 2^-126)
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	uint32_t q2, q6;
	asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
	asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
	r0 = q2 & M;
	r1 = q6 & M;
	r2 = (q << 4) & M;
	r3 = (q ^ (q << 8)) & M;
}
// George Wu's SC6 scale pair (moe_bs1.cu -DOKC_SC6=1): chunk c's (row g, row g+8) bf16 scale pair from W / H
#define SC6M 0x03F003F0u
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int c, uint32_t C) {
	if (c == 0) return ((W << 4) & SC6M) | C;
	if (c == 1) return ((W >> 2) & SC6M) | C;
	if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
	return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ uint32_t bf2_lo(uint32_t s) {
	uint32_t r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ uint32_t bf2_hi(uint32_t s) {
	uint32_t r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ int unit_at(const Smem& S, int q, int& j, int& rb) {
	int k = 0;
	if (q >= S.bl[0]) { q -= S.bl[0]; k = 1; if (q >= S.bl[1]) { q -= S.bl[1]; k = 2; if (q >= S.bl[2]) { q -= S.bl[2]; k = 3; } } }
	const int u = S.bb0[k] + q, sh = k < 2 ? 9 : 8;
	j = ((k & 1) ? S.jw : 0) + (u >> sh);
	rb = u & ((1 << sh) - 1);
	return k;
}
__device__ __forceinline__ int divg(int a, int G, float rG) {
	int q = __float2int_rz((float)a * rG);
	if (q * G > a) --q;
	else if ((q + 1) * G <= a) ++q;
	return q;
}
#define MX_C2 22
__device__ __forceinline__ int divgd(unsigned a, int G, double rGd) {
	int q = (int)((double)a * rGd);
	if ((long long)q * G > (long long)a) --q;
	else if ((long long)(q + 1) * G <= (long long)a) ++q;
	return q;
}
__device__ __forceinline__ void blookup(int lane, int ja, int jb, int sh, int js, int u, int cu, int b, int& f, int& cf) {
	const bool in = lane >= ja && lane < jb;
	const int idx = ja + __popc(__ballot_sync(0xffffffffu, in && js + u * cu <= b));
	const int i = idx & 31;
	const int ji = __shfl_sync(0xffffffffu, js, i), ui = __shfl_sync(0xffffffffu, u, i), ci = __shfl_sync(0xffffffffu, cu, i);
	if (idx >= jb) {
		const int jl = jb - 1 < 0 ? 0 : (jb - 1) & 31;
		const int jlj = __shfl_sync(0xffffffffu, js, jl), ul = __shfl_sync(0xffffffffu, u, jl), cl = __shfl_sync(0xffffffffu, cu, jl);
		f = jb > ja ? ((jb - 1 - ja) << sh) + ul : 0;
		cf = jb > ja ? jlj + ul * cl : 0;
	} else {
		const int x = max(0, b - ji);
		const int k = min(ui, ci == 16 ? (x + 15) >> 4 : (x + MX_C2 - 1) / MX_C2);
		f = ((idx - ja) << sh) + k;
		cf = ji + k * ci;
	}
}
__device__ void plan1(const Params& p, Smem& S, unsigned char* ring) {
	const int lane = threadIdx.x & 31;
	const int E = p.M * 8;
#define MX_LOT 5
	if (p.zero == 7000 + MX_LOT) {
#pragma unroll
		for (int k = 0; k < MX_LOT; ++k) S.jdone[k] = k * 3 + lane;
	}
	int ev[8];
	bool late = !p.early;
	if (p.early) {
		int wv[8];
#pragma unroll
		for (int k = 0; k < 8; ++k) wv[k] = (lane + 32 * k) < E ? ld_relaxed_gpu(p.pub + lane + 32 * k) : 0;
		const unsigned tag = (unsigned)ld_relaxed_gpu(p.ctr + 3) & 0xFFFFFFu;
		const unsigned long long t0 = gtimer();
		while (true) {
			unsigned miss = 0u;
#pragma unroll
			for (int k = 0; k < 8; ++k)
				if ((lane + 32 * k) < E && ((unsigned)wv[k] >> 8) != tag) miss |= 1u << k;
			if (miss == 0u || late) break;
			__nanosleep(32);
#pragma unroll
			for (int k = 0; k < 8; ++k)
				if (miss >> k & 1u) wv[k] = ld_relaxed_gpu(p.pub + lane + 32 * k);
			if (gtimer() - t0 > (unsigned long long)MX_PUBTO) late = true;
		}
#pragma unroll
		for (int k = 0; k < 8; ++k) ev[k] = (lane + 32 * k) < E ? (wv[k] & 255) - 1 : -1;
		late = __any_sync(0xffffffffu, late);
	}
	if (late) {
		if (p.early) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#pragma unroll
		for (int k = 0; k < 8; ++k) {
			const int i = lane + 32 * k;
			const int v = i < E ? __ldcg(p.ids + i) - p.lo : -1;
			ev[k] = (v >= 0 && v < p.nloc) ? v : -1;
		}
	}
	S.cnt[lane] = 0;
	if (lane == 0) {
		for (int k = 0; k < NS; ++k) { mbar_init(S.full + k, 1); mbar_init(S.empty + k, NW); }
		mbar_init(&S.sfull, 1); mbar_init(&S.sfree, NW); mbar_init(&S.tready, 1);
		S.sqn = 0;
		for (int k = 0; k < NRB; ++k) { mbar_init(S.rfull + k, NW); mbar_init(S.rfree + k, 1); }
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	const int gen1 = lane == 1 ? *reinterpret_cast<volatile const int*>(p.ctr + 3) : 0;
	__syncwarp();
#pragma unroll
	for (int k = 0; k < 8; ++k) if (ev[k] >= 0) atomicAdd(&S.cnt[ev[k]], 1);
	{
		const int gen = __shfl_sync(0xffffffffu, gen1, 1);
		if (lane == 0) { S.gen = gen; S.ssp = (gen & 1) ? p.ss1 : p.ss0; }
	}
	__syncwarp();
	const int c = (lane < p.nloc) ? S.cnt[lane] : 0;
	const int nj = (c + TPJ - 1) / TPJ;
	const int n2 = c > 0 ? (nj - 1) + ((c - TPJ * (nj - 1)) > 8 ? 1 : 0) : 0, n1 = nj - n2;
	int incl = c, i2 = n2, i1 = n1;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) {
		const int v = __shfl_up_sync(0xffffffffu, incl, d), w2 = __shfl_up_sync(0xffffffffu, i2, d);
		const int w1 = __shfl_up_sync(0xffffffffu, i1, d);
		if (lane >= d) { incl += v; i2 += w2; i1 += w1; }
	}
	const int offl = incl - c, N2t = __shfl_sync(0xffffffffu, i2, 31);
	const int b2 = i2 - n2, b1 = N2t + i1 - n1;
	const int nJ = N2t + __shfl_sync(0xffffffffu, i1, 31);
	S.off[lane] = offl;
	for (int q = 0; q < nj; ++q) {
		const int jq = q < n2 ? b2 + q : b1 + (q - n2);
		S.jE[jq] = lane; S.jS[jq] = offl + q * TPJ; S.jN[jq] = min(TPJ, c - q * TPJ);
	}
	__syncwarp();
	const int G = gridDim.x, cta = blockIdx.x;
	const float rG = __frcp_rn((float)G);
	const bool cw = nJ <= 32 && __any_sync(0xffffffffu, c > 8);
	const int cl = (cw && lane < nJ) ? (S.jN[lane] > 8 ? MX_C2 : 16) : (lane < nJ ? 16 : 0);
	int pc = cl;
#pragma unroll
	for (int d = 1; d < 32; d <<= 1) { const int t2 = __shfl_up_sync(0xffffffffu, pc, d); if (lane >= d) pc += t2; }
	const int CT = __shfl_sync(0xffffffffu, pc, 31);
	pc -= cl;
	int jw = cw ? max(1, __popc(__ballot_sync(0xffffffffu, lane < nJ && 2 * pc < CT))) : (nJ + 1) >> 1;
	if (nJ == 0) jw = 0;
	const int pcw = !cw ? 16 * jw : (jw >= 32 ? CT : __shfl_sync(0xffffffffu, pc, jw & 31));
	const int cu = cl > 0 ? cl : 16;
	const int T0 = pcw << 9;
	int b00, b01, cf00, cf01;
	if (cw) {
#pragma unroll 1
		for (int s2 = 0; s2 < 2; ++s2) {
			int f, cf;
			blookup(lane, 0, jw, 9, pc << 9, 512, cu, divg((cta + s2) * T0, G, rG), f, cf);
			if (s2) { b01 = f; cf01 = cf; } else { b00 = f; cf00 = cf; }
		}
	} else {
		const int N0 = jw << 9;
		b00 = divg(cta * N0, G, rG); b01 = divg((cta + 1) * N0, G, rG);
		cf00 = b00 << 4; cf01 = b01 << 4;
	}
	const int n0 = b01 - b00;
	// plan part 2's inputs (the credit warp computes brackets 1..3, the unit list and the route tables)
#pragma unroll
	for (int k = 0; k < 8; ++k) if (32 * k < E) S.evs[lane + 32 * k] = (signed char)ev[k];
	S.pcl[lane] = pc;
	if (lane < JMAX / 2) { S.jdone[lane] = 0; S.jdone[lane + 32] = 0; }
	if (lane == 0) {
		S.bb0[0] = b00; S.bl[0] = n0; S.jw = jw; S.nJ = nJ;
		S.CT = CT; S.pcw = pcw; S.cw = cw ? 1 : 0; S.u0 = cf00; S.u1 = cf01;
	}
	int npre = 0;
	if (lane == 0) {
		npre = min(MX_NPRE, n0);
		for (int i = 0; i < npre; ++i) {
			const int u = b00 + i, j = u >> 9, rb = u & 511;
			S.ul[i] = ((uint32_t)j << 16) | (uint32_t)rb;
			mbar_expect(S.full + i, UNIT_BYTES);
			bulk_g2s_ef(ring + i * UNIT_BYTES, p.wAu + ((size_t)S.jE[j] * RB_A + rb) * UNIT_BYTES, UNIT_BYTES, S.full + i);
		}
		S.npre = npre;
		S.pre0 = n0 > 0;
		DBG(7);
	}
	if (n0 > 0) {
		const int j = b00 >> 9;
		const int ef = S.jE[j], n = S.jN[j];
		int r = S.jS[j] - S.off[ef];
		unsigned m[8];
#pragma unroll
		for (int k = 0; k < 8; ++k) m[k] = __ballot_sync(0xffffffffu, ev[k] == ef);
		if (lane == 0) {
			int rr = 0;
			for (int k = 0; k < 8 && rr < n; ++k) {
				unsigned mk = m[k];
				while (mk && rr < n) {
					const int li = __ffs(mk) - 1;
					mk &= mk - 1;
					if (r > 0) { --r; continue; }
					S.ftok[rr++] = (32 * k + li) >> 3;
				}
			}
			for (; rr < TPJ; ++rr) S.ftok[rr] = -1;
		}
	}
	__syncwarp();
	asm volatile("bar.arrive 1, %0;\n" ::"n"(NTL) : "memory");
}
// ---------------------------------------------------------------- plan part 2 (credit warp, all lanes)
__device__ void plan2(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	const int E = p.M * 8;
	const int G = gridDim.x, cta = blockIdx.x;
	const float rG = __frcp_rn((float)G);
	const int jw = S.jw, nJ = S.nJ, CT = S.CT, pcw = S.pcw, pc = S.pcl[lane];
	const bool cw = S.cw != 0;
	const int cl = (cw && lane < nJ) ? (S.jN[lane] > 8 ? MX_C2 : 16) : (lane < nJ ? 16 : 0);
	const int cu = cl > 0 ? cl : 16;
	const int T0 = pcw << 9;
	const int b00 = S.bb0[0], b01 = S.bb0[0] + S.bl[0], cf00 = S.u0, cf01 = S.u1;
	const int offl = S.off[lane];
	const int N3a = (nJ - jw) << 8;
	const int NP = min(MX_POOL * G, (N3a * 3) >> 2);
	const int N3 = N3a - NP;
	const int T1 = (CT - pcw) << 9, T2 = pcw << 8;
	const int u3 = (lane >= jw && lane < nJ) ? min(256, max(0, N3 - ((lane - jw) << 8))) : 0;
	int T3 = u3 * cu;
#pragma unroll
	for (int d = 16; d >= 1; d >>= 1) T3 += __shfl_xor_sync(0xffffffffu, T3, d);
	const unsigned TT = (unsigned)(T0 + T1 + T2 + T3);
	int fb0[4], fb1[4], used0 = cf00, used1 = cf01;
	fb0[0] = b00; fb1[0] = b01;
	if (cw) {
		const bool absorb = T3 > 6 * 16 * G;
		int f10 = 0, f11 = 0, f20 = 0, f21 = 0, f30 = 0, f31 = 0;
#pragma unroll 1
		for (int i = 0; i < 6; ++i) {
			const int k = 1 + (i >> 1), c1 = cta + (i & 1);
			int ja, jbk, sh, js, uu, b;
			if (k < 3) {
				const int Tk = k == 1 ? T1 : T2;
				sh = k == 1 ? 9 : 8; ja = k == 1 ? jw : 0; jbk = k == 1 ? nJ : jw;
				js = (pc - (k == 1 ? pcw : 0)) << sh; uu = 1 << sh;
				b = divg(c1 * Tk, G, rG);
			} else {
				sh = 8; ja = jw; jbk = nJ; js = (pc - pcw) << 8; uu = u3;
				b = absorb ? divg(c1 * (int)TT, G, rG) - ((i & 1) ? used1 : used0) : divg(c1 * T3, G, rG);
				if (!(i & 1) && cta == 0) b = 0;
				if ((i & 1) && cta + 1 == G) b = T3;
			}
			int f, cf;
			blookup(lane, ja, jbk, sh, js, uu, cu, b, f, cf);
			if (k == 3) f = min(f, N3);
			else if (i & 1) used1 += cf;
			else used0 += cf;
			if (i == 0) f10 = f; else if (i == 1) f11 = f; else if (i == 2) f20 = f; else if (i == 3) f21 = f;
			else if (i == 4) f30 = f; else f31 = f;
		}
		fb0[1] = f10; fb1[1] = f11; fb0[2] = f20; fb1[2] = f21; fb0[3] = f30; fb1[3] = f31;
	} else {
		const int N1 = (nJ - jw) << 9, N2 = jw << 8, N = (jw << 9) + N1 + N2 + N3;
		fb0[1] = divg(cta * N1, G, rG); fb1[1] = divg((cta + 1) * N1, G, rG);
		fb0[2] = divg(cta * N2, G, rG); fb1[2] = divg((cta + 1) * N2, G, rG);
		if (N3 > 6 * G) {
			fb0[3] = divg(cta * N, G, rG) - fb0[0] - fb0[1] - fb0[2];
			fb1[3] = divg((cta + 1) * N, G, rG) - fb1[0] - fb1[1] - fb1[2];
		} else {
			fb0[3] = divg(cta * N3, G, rG); fb1[3] = divg((cta + 1) * N3, G, rG);
		}
	}
	if (lane >= 1 && lane < 4) {
		const int x0 = lane == 1 ? fb0[1] : lane == 2 ? fb0[2] : fb0[3];
		const int x1 = lane == 1 ? fb1[1] : lane == 2 ? fb1[2] : fb1[3];
		S.bb0[lane] = x0; S.bl[lane] = max(0, x1 - x0);
	}
	const int nU = fb1[0] - fb0[0] + max(0, fb1[1] - fb0[1]) + max(0, fb1[2] - fb0[2]) + max(0, fb1[3] - fb0[3]);
	if (lane == 0) { S.p3 = N3; S.np = NP; S.nU = nU; }
	__syncwarp();
#pragma unroll 1
	for (int q = fb1[0] - fb0[0] + lane; q < nU; q += 32) {
		int j, rb;
		const int k = unit_at(S, q, j, rb);
		S.ul[q] = ((uint32_t)(k >= 2) << 31) | ((uint32_t)j << 16) | (uint32_t)rb;
	}
	{
		const unsigned lt = (1u << lane) - 1u;
		int run = 0;
#pragma unroll 1
		for (int k = 0; 32 * k < E; ++k) {
			{
				const int e = S.evs[lane + 32 * k];
				const unsigned vb = __ballot_sync(0xffffffffu, e >= 0);
				unsigned ms = vb, ml = vb;
#pragma unroll
				for (int bit = 0; bit < 5; ++bit) {
					const unsigned bm = __ballot_sync(0xffffffffu, (e >> bit) & 1);
					ms &= ((e >> bit) & 1) ? bm : ~bm;
					ml &= ((lane >> bit) & 1) ? bm : ~bm;
				}
				const int before = __shfl_sync(0xffffffffu, run, e < 0 ? 0 : e);
				const int o = __shfl_sync(0xffffffffu, offl, e < 0 ? 0 : e);
				const int i = lane + 32 * k;
				if (e >= 0) { const int r = o + before + __popc(ms & lt); S.ent[r] = (short)i; S.pos[i] = (short)r; }
				else S.pos[i] = -1;
				run += __popc(ml);
			}
		}
	}
	__syncwarp();
	if (lane == 0) mbar_arrive(&S.tready);
}
constexpr uint32_t UEND = 0xFFFFFFFFu;
__device__ __noinline__ void producer(const Params& p, Smem& S, bool dry) {
	unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
	unsigned char* stg = ring + NS * UNIT_BYTES;
	const int npre = S.npre, n0 = S.bl[0], b00 = S.bb0[0], jw = S.jw;
	int nU = n0, np = 0, p3 = 0;
	bool rdy = false;
	int* pool = p.pool + (S.gen & 1);
	int sw = -1, ck = -1;
	if (S.pre0) ck = (int)(S.ul[0] >> 31) * 1024 + (int)((S.ul[0] >> 16) & 0x7FFF);
	int claim = -2;
	for (int q = 0;; ++q) {
		if (dry && q > NS) {
			for (int i = 0; i < NS; ++i) mbar_wait(S.full + i, 0u);
			return;
		}
		const int sl = q % NS;
		if (!rdy && q >= n0) {
			mbar_wait(&S.tready, 0u);
			rdy = true; nU = S.nU; np = S.np; p3 = S.p3;
			if (np == 0) claim = 0;
		}
		uint32_t uq;
		if (q < nU) {
			if (q < npre || q >= n0) uq = S.ul[q];
			else {
				const int u = b00 + q;
				uq = ((uint32_t)(u >> 9) << 16) | (uint32_t)(u & 511);
				S.ul[q] = uq;
			}
			if (rdy && q == nU - NS && np > 0 && claim == -2) claim = atomicAdd(pool, 1);
		} else {
			if (claim == -2) claim = atomicAdd(pool, 1);
			if (claim >= np || q >= UMAX - 2) {
				S.ul[q] = UEND; S.ul[q + 1] = UEND;
				if (q >= NS) mbar_wait(S.empty + sl, (uint32_t)(((q / NS) - 1) & 1));
				mbar_arrive(S.full + sl);
				S.sq[(sw + 1) & 7] = UEND;
				st_release_cta_s(&S.sqn, sw + 2);
				break;
			}
			const int u = p3 + claim;
			uq = (1u << 31) | ((uint32_t)(jw + (u >> 8)) << 16) | (uint32_t)(u & 255);
			S.ul[q] = uq;
			claim = atomicAdd(pool, 1);
		}
		if (q >= NS) mbar_wait(S.empty + sl, (uint32_t)(((q / NS) - 1) & 1));
		const int j = (int)((uq >> 16) & 0x7FFF), rb = (int)(uq & 0xFFFF);
		const int P = (int)(uq >> 31);
		const int key = P * 1024 + j;
		if (key != ck) {
			ck = key;
			++sw;
			if (!MX_SLA || q >= nU) {
				S.sq[sw & 7] = (uint32_t)key;
				st_release_cta_s(&S.sqn, sw + 1);
			}
		}
		if (false) {
			if (sw >= 1) mbar_wait(&S.sfree, (uint32_t)((sw - 1) & 1));
			const int n = S.jN[j], st = S.jS[j];
			if (P) {
				while (ld_acquire_gpu(p.doneA + j) < RB_A) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
				asm volatile("fence.proxy.async.global;\n" ::: "memory");
			}
			const int n1 = min(n, MX_STGR);
			mbar_expect(&S.sfull, (uint32_t)(n1 * HD * 2));
			for (int r = 0; r < n1; ++r) {
				const bf16_t* src = P ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
				bulk_g2s(stg + r * SROW, src, HD * 2, &S.sfull);
			}
		}
		if (q < npre) continue;
		const int rbx = rb;
		const unsigned char* src = (P ? p.wBu + ((size_t)S.jE[j] * RB_B + rbx) * UNIT_BYTES
																	: p.wAu + ((size_t)S.jE[j] * RB_A + rbx) * UNIT_BYTES);
		const uint32_t nb = dry ? 16u : (uint32_t)UNIT_BYTES;
		unsigned char* dp = dry ? reinterpret_cast<unsigned char*>(&S.red) : ring + sl * UNIT_BYTES;
		mbar_expect(S.full + sl, nb);
		bulk_g2s_ef(dp, src, nb, S.full + sl);
	}
	DBG(8);
}
template <int NT>
__device__ __forceinline__ int segment(const Params& p, Smem& S, const unsigned char* ring, const unsigned char* stg,
																			 int q, uint32_t& uq, int& sw, bool direct) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int g = lane >> 2, t = lane & 3;
	const uint32_t sc6c = 0x60006000u + (uint32_t)p.zero;
	const int j = (int)((uq >> 16) & 0x7FFF);
	const uint32_t key = uq >> 16;
	const int n = S.jN[j], st = S.jS[j];
	uint4 xr[NT][2 * NCH];
	if (direct) {
#pragma unroll
		for (int tl = 0; tl < NT; ++tl) {
			const int tk = S.ftok[8 * tl + g];
			if (tk >= 0) {
				const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)tk * HD + warp * 256 + 16 * t);
#pragma unroll
				for (int c = 0; c < NCH; ++c) { xr[tl][2 * c] = __ldg(src + c * 8); xr[tl][2 * c + 1] = __ldg(src + c * 8 + 1); }
			} else {
#pragma unroll
				for (int c = 0; c < 2 * NCH; ++c) xr[tl][c] = make_uint4(0u, 0u, 0u, 0u);
			}
		}
	} else {
		++sw;
		TLS8(sw, 0);
		bool t1done = false;
		if (MX_T1E && NT == 2 && !(uq >> 31) && q >= S.bl[0]) {
			if (8 + g < n) {
				const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[st + 8 + g] >> 3) * HD + warp * 256 + 16 * t);
#pragma unroll
				for (int c = 0; c < NCH; ++c) { xr[NT - 1][2 * c] = __ldcg(src + c * 8); xr[NT - 1][2 * c + 1] = __ldcg(src + c * 8 + 1); }
			} else {
#pragma unroll
				for (int c = 0; c < 2 * NCH; ++c) xr[NT - 1][c] = make_uint4(0u, 0u, 0u, 0u);
			}
			t1done = true;
		}
		mbar_wait(&S.sfull, (uint32_t)(sw & 1));
		TLS8(sw, 1);
		if (g < n && (MX_DIRECT0 || n <= MX_DN)) {
			const bf16_t* row = (uq >> 31) ? p.inter + (size_t)(st + g) * ID : p.x + (size_t)(S.ent[st + g] >> 3) * HD;
			const uint4* src = reinterpret_cast<const uint4*>(row + warp * 256 + 16 * t);
#pragma unroll
			for (int c = 0; c < NCH; ++c) { xr[0][2 * c] = __ldcg(src + c * 8); xr[0][2 * c + 1] = __ldcg(src + c * 8 + 1); }
		} else if (g < n && g < MX_STGR) {
			const uint4* src = reinterpret_cast<const uint4*>(stg + g * SROW + (warp * 256 + 16 * t) * 2);
#pragma unroll
			for (int c = 0; c < NCH; ++c) { xr[0][2 * c] = src[c * 8]; xr[0][2 * c + 1] = src[c * 8 + 1]; }
		} else {
#pragma unroll
			for (int c = 0; c < 2 * NCH; ++c) xr[0][c] = make_uint4(0u, 0u, 0u, 0u);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.sfree);
		TLS8(sw, 2);
		if (NT == 2 && !t1done) {
			if (8 + g < n) {
				const bf16_t* row = (uq >> 31) ? p.inter + (size_t)(st + 8 + g) * ID : p.x + (size_t)(S.ent[st + 8 + g] >> 3) * HD;
				const uint4* src = reinterpret_cast<const uint4*>(row + warp * 256 + 16 * t);
#pragma unroll
				for (int c = 0; c < NCH; ++c) { xr[NT - 1][2 * c] = __ldcg(src + c * 8); xr[NT - 1][2 * c + 1] = __ldcg(src + c * 8 + 1); }
			} else {
#pragma unroll
				for (int c = 0; c < 2 * NCH; ++c) xr[NT - 1][c] = make_uint4(0u, 0u, 0u, 0u);
			}
		}
	}
	while (true) {
		const int sl = q % NS;
		const unsigned char* slot = ring + sl * UNIT_BYTES;
		TL8(q, 0);
		const uint32_t scw6 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
		const uint32_t sch6 = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
		uint4 wv[NCH];
#pragma unroll
		for (int i = 0; i < NCH; ++i) {
			const int c = (int)((LOTC_PERM[MX_LOTC % 24] >> (4 * i)) & 3u);
			wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(S.empty + sl);
		const int bb = q % NRB;
		if (NT == 1) {
			float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
			float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int c = 0; c < NCH; ++c) {
				const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
				const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
				const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
				const uint32_t b[8] = {xr[0][2 * c].x, xr[0][2 * c].y, xr[0][2 * c].z, xr[0][2 * c].w,
															 xr[0][2 * c + 1].x, xr[0][2 * c + 1].y, xr[0][2 * c + 1].z, xr[0][2 * c + 1].w};
#pragma unroll
				for (int s4 = 0; s4 < 4; ++s4) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[s4], r0, r1, r2, r3);
					mma_bf16(s4 == 0 ? acc : s4 == 1 ? acc2 : s4 == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
									 bmul2(r3, sg8), b[2 * s4], b[2 * s4 + 1]);
				}
			}
#pragma unroll
			for (int i = 0; i < 4; ++i) acc[i] += acc2[i] + acc3[i] + acc4[i];
			mbar_wait(S.rfree + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
			*reinterpret_cast<float4*>(&S.red[bb][0][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
		} else {
			float a0[4] = {0.f, 0.f, 0.f, 0.f}, c0[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
			for (int c = 0; c < NCH; ++c) {
				const uint32_t sgp = sc6_pair(scw6, sch6, c, sc6c);
				const uint32_t sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
				const uint32_t ww[4] = {wv[c].x, wv[c].y, wv[c].z, wv[c].w};
				const uint32_t b[8] = {xr[0][2 * c].x, xr[0][2 * c].y, xr[0][2 * c].z, xr[0][2 * c].w,
															 xr[0][2 * c + 1].x, xr[0][2 * c + 1].y, xr[0][2 * c + 1].z, xr[0][2 * c + 1].w};
				const uint32_t b2[8] = {xr[NT - 1][2 * c].x, xr[NT - 1][2 * c].y, xr[NT - 1][2 * c].z, xr[NT - 1][2 * c].w,
																xr[NT - 1][2 * c + 1].x, xr[NT - 1][2 * c + 1].y, xr[NT - 1][2 * c + 1].z, xr[NT - 1][2 * c + 1].w};
#pragma unroll
				for (int s4 = 0; s4 < 4; ++s4) {
					uint32_t r0, r1, r2, r3;
					dq4(ww[s4], r0, r1, r2, r3);
					r0 = bmul2(r0, sg); r1 = bmul2(r1, sg8); r2 = bmul2(r2, sg); r3 = bmul2(r3, sg8);
					mma_bf16(a0, r0, r1, r2, r3, b[2 * s4], b[2 * s4 + 1]);
					mma_bf16(c0, r0, r1, r2, r3, b2[2 * s4], b2[2 * s4 + 1]);
				}
			}
			mbar_wait(S.rfree + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
			*reinterpret_cast<float4*>(&S.red[bb][0][warp][lane][0]) = make_float4(a0[0], a0[1], a0[2], a0[3]);
			*reinterpret_cast<float4*>(&S.red[bb][RW / 4 - 1][warp][lane][0]) = make_float4(c0[0], c0[1], c0[2], c0[3]);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(S.rfull + bb);
		TL8(q, 1);
		++q;
		mbar_wait(S.full + q % NS, (uint32_t)((q / NS) & 1));
		uq = S.ul[q];
		if (uq == UEND || (uq >> 16) != key) return q;
	}
}
__device__ void compute(const Params& p, Smem& S, const unsigned char* ring, const unsigned char* stg) {
	const int lane = threadIdx.x & 31;
	int sw = -1;
	int q = 0;
	bool direct = S.pre0 != 0;
	if (!MX_EXL || !direct) mbar_wait(S.full, 0u);
	uint32_t uq = S.ul[0];
	while (uq != UEND) {
		if (S.jN[(uq >> 16) & 0x7FFF] > 8) q = segment<2>(p, S, ring, stg, q, uq, sw, direct);
		else
			q = segment<1>(p, S, ring, stg, q, uq, sw, direct);
		direct = false;
	}
	for (int e2 = 0; e2 < 2; ++e2) {
		const int qe = q + e2, bb = qe % NRB;
		mbar_wait(S.rfree + bb, (uint32_t)(((qe / NRB) & 1) ^ 1));
		__syncwarp();
		if (lane == 0) mbar_arrive(S.rfull + bb);
	}
}
__device__ void helper(const Params& p, Smem& S, int hidx) {
	const int lane = threadIdx.x & 31;
	const int g = lane >> 2, t = lane & 3;
	float* ss = S.ssp;
	float sa00 = 0.f, sa01 = 0.f, sa10 = 0.f, sa11 = 0.f;
	int saj = -1, san = 0, sast = 0;
	auto ssflush = [&]() {
		const int kn = san > 8 ? 4 : 2;
#pragma unroll
		for (int k = 0; k < 4; ++k) {
			if (k >= kn) break;
			float v = k == 0 ? sa00 : k == 1 ? sa01 : k == 2 ? sa10 : sa11;
			v += __shfl_xor_sync(0xffffffffu, v, 4);
			v += __shfl_xor_sync(0xffffffffu, v, 8);
			v += __shfl_xor_sync(0xffffffffu, v, 16);
			const int tk = 8 * (k >> 1) + 2 * t + (k & 1);
			if (g == 0 && tk < san) atomicAdd(ss + sast + tk, v);
		}
		sa00 = sa01 = sa10 = sa11 = 0.f;
	};
	for (int q = hidx;; q += 2) {
		const int bb = q % NRB;
		mbar_wait(S.rfull + bb, (uint32_t)((q / NRB) & 1));
		const uint32_t uq = S.ul[q];
		if (uq == UEND) break;
		const int j = (int)((uq >> 16) & 0x7FFF), rb = (int)(uq & 0xFFFF);
		const int P = (int)(uq >> 31);
		const int n = S.jN[j], st = S.jS[j], e = S.jE[j];
		const float gscp = __ldg((P ? p.gsB : p.gsA) + e) * TWO62;
		float nw0p = 0.f, nw1p = 0.f;
		if (P) { nw0p = 1.f + bf2f(__ldg(p.normw + rb * 16 + g)); nw1p = 1.f + bf2f(__ldg(p.normw + rb * 16 + g + 8)); }
		float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (int w = 0; w < NW; ++w) {
			const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][0][w][lane][0]);
			sm.x += v.x; sm.y += v.y; sm.z += v.z; sm.w += v.w;
		}
		const int ntl = n > 8 ? 2 : 1;
		float4 sm2 = make_float4(0.f, 0.f, 0.f, 0.f);
		if (ntl == 2) {
#pragma unroll
			for (int w = 0; w < NW; ++w) {
				const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][RW / 4 - 1][w][lane][0]);
				sm2.x += v.x; sm2.y += v.y; sm2.z += v.z; sm2.w += v.w;
			}
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(S.rfree + bb);
		if (!P) {
			const float gsc = gscp, c1 = gscp * -1.44269504088896341f;
			bf16_t* ib = p.inter + (size_t)(st + 2 * t) * ID + rb * 8 + g;
			{
				const float e0 = exp2f(sm.x * c1), e1 = exp2f(sm.y * c1);
				const float o0 = __fdividef(sm.x * gsc, 1.f + e0) * (sm.z * gsc), o1 = __fdividef(sm.y * gsc, 1.f + e1) * (sm.w * gsc);
				if (2 * t < n) ib[0] = f2bf(o0);
				if (2 * t + 1 < n) ib[ID] = f2bf(o1);
			}
			if (ntl == 2) {
				const float e0 = exp2f(sm2.x * c1), e1 = exp2f(sm2.y * c1);
				const float o0 = __fdividef(sm2.x * gsc, 1.f + e0) * (sm2.z * gsc), o1 = __fdividef(sm2.y * gsc, 1.f + e1) * (sm2.w * gsc);
				if (8 + 2 * t < n) ib[8 * ID] = f2bf(o0);
				if (9 + 2 * t < n) ib[9 * ID] = f2bf(o1);
			}
			__syncwarp();
			if (lane == 0) { __threadfence_block(); atomicAdd(&S.jdone[j], 1); }
		} else {
			if (j != saj) { if (saj >= 0) ssflush(); saj = j; san = n; sast = st; }
			const float gn0 = gscp * nw0p, gn1 = gscp * nw1p;
			float* yb = p.ybuf + (size_t)(st + 2 * t) * HD + rb * 16 + g;
			{
				const float a0 = sm.x * gn0, a1 = sm.z * gn1, b0 = sm.y * gn0, b1 = sm.w * gn1;
				if (2 * t < n) { yb[0] = a0; yb[8] = a1; }
				if (2 * t + 1 < n) { yb[HD] = b0; yb[HD + 8] = b1; }
				sa00 += a0 * a0 + a1 * a1;
				sa01 += b0 * b0 + b1 * b1;
			}
			if (ntl == 2) {
				const float a0 = sm2.x * gn0, a1 = sm2.z * gn1, b0 = sm2.y * gn0, b1 = sm2.w * gn1;
				if (8 + 2 * t < n) { yb[8 * HD] = a0; yb[8 * HD + 8] = a1; }
				if (9 + 2 * t < n) { yb[9 * HD] = b0; yb[9 * HD + 8] = b1; }
				sa10 += a0 * a0 + a1 * a1;
				sa11 += b0 * b0 + b1 * b1;
			}
		}
	}
	if (saj >= 0) ssflush();
	if (lane == 0) DBG(9 + hidx);
}
// ---------------------------------------------------------------- credit warp (lane 0)
// credit warp (lane 0): one event loop over (a) this CTA's phase-A credits, in unit order, and (b) the producer's
__device__ void credit_stage(const Params& p, Smem& S, unsigned char* stg) {
	const int lane = threadIdx.x & 31;
	int k = 0, u = S.bb0[0], u1 = S.bb0[0] + S.bl[0];
	bool cdone = false, sdone = false;
	int sreq = 0;
	const int nU = S.nU, n0 = S.bl[0], b00 = S.bb0[0];
	int wq = 0, wkey = -1;
	if (S.pre0) wkey = (int)(S.ul[0] >> 31) * 1024 + (int)((S.ul[0] >> 16) & 0x7FFF);
	bool wend = false;
	while (!cdone || !sdone) {
		bool idle = true;
		while (!cdone && u >= u1) {
			if (k == 1) { cdone = true; break; }
			k = 1; u = S.bb0[1]; u1 = S.bb0[1] + S.bl[1];
		}
		if (!cdone) {
			const int jj = u >> 9, e = min(u1, (jj + 1) << 9), n = e - u, j = (k ? S.jw : 0) + jj;
			if (ld_acquire_cta_s(&S.jdone[j]) >= n) {
				if (lane == 0) red_add_release_gpu(p.doneA + j, n);
				u = e; idle = false;
			}
		}
		bool have = false;
		uint32_t key = 0;
		if (!sdone && !wend) {
			while (wq < nU) {
				int kq;
				if (wq < n0) kq = (b00 + wq) >> 9;
				else { const uint32_t uq = S.ul[wq]; kq = (int)(uq >> 31) * 1024 + (int)((uq >> 16) & 0x7FFF); }
				if (kq != wkey) { key = (uint32_t)kq; have = true; break; }
				++wq;
			}
			if (!have) wend = true;
		}
		if (!sdone && !have && wend && sreq < ld_acquire_cta_s(&S.sqn)) { key = S.sq[sreq & 7]; have = true; }
		if (have) {
			if (key == UEND) {
				sdone = true;
			} else if (sreq == 0 || mbar_test(&S.sfree, (uint32_t)((sreq - 1) & 1))) {
				const int P = (int)(key >> 10), j = (int)(key & 1023);
				if (!P || ld_acquire_gpu(p.doneA + j) >= RB_A) {
					const int n = S.jN[j], st = S.jS[j], n1 = min(n, MX_STGR);
					if (MX_DIRECT0 || n <= MX_DN) {
						if (lane == 0) mbar_arrive(&S.sfull);
					} else {
						const uint32_t sb = smem_u32(stg) + lane * 16;
						for (int r = 0; r < n1; ++r) {
							const bf16_t* src = P ? p.inter + (size_t)(st + r) * ID : p.x + (size_t)(S.ent[st + r] >> 3) * HD;
							const unsigned char* s8 = reinterpret_cast<const unsigned char*>(src) + lane * 16;
							const uint32_t d = sb + r * SROW;
#pragma unroll
							for (int i = 0; i < 16; ++i) cpa16(d + i * 512, s8 + i * 512);
						}
						cpa_mbar_arrive(&S.sfull);
						__syncwarp();
						if (lane == 0) mbar_arrive(&S.sfull);
					}
					++sreq; idle = false;
					if (!wend) { wkey = (int)key; ++wq; }
				}
			}
		}
		if (idle && MX_SLEEP) __nanosleep(MX_SLEEP);
	}
	if (lane == 0) DBG(11);
}
__device__ void credit(const Params& p, Smem& S) {
	// this CTA's phase-A units come in brackets 0 and 1, job by job; credit each job once its epilogues are done
	for (int k = 0; k < 2; ++k) {
		const int j0 = k ? S.jw : 0;
		int u = S.bb0[k];
		const int u1 = u + S.bl[k];
		while (u < u1) {
			const int jj = u >> 9, e = min(u1, (jj + 1) << 9), n = e - u, j = j0 + jj;
			while (ld_acquire_cta_s(&S.jdone[j]) < n) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
			red_add_release_gpu(p.doneA + j, n);
			u = e;
		}
	}
	DBG(11);
}
}
using namespace mx;
extern "C" __global__ void __launch_bounds__(NTL, 1) mx_moe(const __grid_constant__ Params p) {
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
	unsigned char* stg = ring + NS * UNIT_BYTES;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	if (tid == 0) DBG(0);
	if (!p.early)
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	if (warp >= NW) {  // warpgroup 4: producer (plan), helpers, credit; returns without rejoining the compute warps
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(MX_RE));
		const bool dw = warp == WH0 + 1;
		if (warp == WP || dw) {
			Smem& D = *reinterpret_cast<Smem*>(stg);
			if (dw) {
				asm volatile("bar.arrive 1, %0;\n" ::"n"(NTL) : "memory");
				if (lane == 0) {
					D.npre = 1; D.bl[0] = NS + 4; D.bb0[0] = 0; D.jw = 1; D.gen = 0; D.pre0 = 1; D.ul[0] = 0u;
					D.jE[0] = 0; D.jN[0] = 1; D.jS[0] = 0;
					for (int s = 0; s < NS; ++s) mbar_init(D.full + s, 1);
					mbar_init(D.empty, 1);
					mbar_arrive(D.empty);
				}
				__syncwarp();
			} else {
				plan1(p, S, ring);
			}
			if (lane == 0) producer(p, dw ? D : S, dw);
			__syncwarp();
		}
		if (warp != WP) {
			if (!dw) asm volatile("bar.sync 1, %0;\n" ::"n"(NTL) : "memory");
			if (warp == WC || dw) asm volatile("bar.sync 4, 64;\n" ::: "memory");
			if (warp == WC) {
				plan2(p, S);
				if (p.early) asm volatile("griddepcontrol.wait;\n" ::: "memory");
				if (MX_STGA || lane == 0) credit_stage(p, S, stg);
			}
			else helper(p, S, warp - WH0);
		}
		__syncwarp();
		asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(MX_RC));
	if (!p.early) {
	for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
		asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
	if (tid < p.M * 8) S.twv[tid] = __ldg(p.tw + tid);
	}
	asm volatile("bar.sync 1, %0;\n" ::"n"(NTL) : "memory");
	if (tid == 0) DBG(1);
	if (p.early) {
		asm volatile("griddepcontrol.wait;\n" ::: "memory");
		if (tid == 0) DBG(13);
		for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
			asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
		if (tid < p.M * 8) S.twv[tid] = __ldg(p.tw + tid);
	}
	if (warp == 0) {
		float* other = (S.gen & 1) ? p.ss0 : p.ss1;
		for (int i = blockIdx.x * 32 + lane; i < EMAX; i += gridDim.x * 32) other[i] = 0.f;
		if (blockIdx.x == 0 && lane == 0) { p.ctr[4 + ((S.gen + 1) & 1)] = 0; p.pool[(S.gen + 1) & 1] = 0; }
	}
	compute(p, S, ring, stg);
	constexpr int FSEG = 4;
	asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory");
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	if (tid == 0) {
		int* bc = p.ctr + 4 + (S.gen & 1);
		const int old = atom_add_release_gpu(bc, 1);
		if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
		DBG(4);
		while (ld_acquire_gpu(bc) < (int)gridDim.x) { if (MX_SLEEP) __nanosleep(MX_SLEEP); }
		DBG(5);
	}
	asm volatile("bar.sync 3, %0;\n" ::"n"(NT) : "memory");
	for (int i = blockIdx.x * NT + tid; i < JMAX; i += gridDim.x * NT) p.doneA[i] = 0;
	const float* ss = S.ssp;
	for (int it = blockIdx.x; it < p.M * FSEG; it += gridDim.x) {
		const int tk = it / FSEG, col = (it % FSEG) * 1024 + tid * 2;
		float a0 = 0.f, a1 = 0.f;
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			const int q = S.pos[tk * 8 + s];
			if (q >= 0) {
				const float r = S.twv[tk * 8 + s] * rsqrtf(__ldcg(ss + q) * (1.f / HD) + 1e-8f);
				const float2 v = __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col));
				a0 += r * v.x; a1 += r * v.y;
			}
		}
		*reinterpret_cast<uint32_t*>(p.out + (size_t)tk * HD + col) = f2bf2(a0, a1);
	}
	if (tid == 0) DBG(6);
}
extern "C" __global__ void mx_query(long long* q) {
	q[0] = (long long)sizeof(mx::Smem);
	q[1] = (long long)(((sizeof(mx::Smem) + 127) / 128) * 128 + mx::NS * mx::UNIT_BYTES + mx::STG_BYTES);
	q[2] = mx::NTL;
	q[3] = mx::EMAX;
	q[4] = mx::JMAX;
}
""",
	['mx_moe'],
	['-std=c++17', '--use_fast_math', '-DMX_SMR=1', '-DMX_T2=1', '-DMX_PDL=1', '-DMX_PUB=1', '-DMX_LOTC=7', '-DMX_WARM=1'])
_cu_add('d1m', r"""// d1m v12: decode-1 routed-experts kernel for one token (M = 1), booth-algo worker d1-moe, 2026-10-31.
// Credits. The weight-unit layout this kernel streams (per 16-row block: 32 KB of s4-precoded E2M1 codes, then 3 KB of
// 6-bit block-scale fields), the s4 code decode (dq4) and the 6-bit scale-field decode (sc6_pair) are George Wu's (team
// GeorgeWu1204), moe_bs1co.cu @ 2f54c28 (quettaflop/muse-challenge, branch george/muse_moe_w4a16); his kernel is in turn
// a port of the TINY skinny path of vjeux/okc-2026 f35a41e muse_moe_w4a16.py (Copyright Christopher Chedeau,
// Apache-2.0): the per-warp K split of a 16-row unit and mma.sync m16n8k16 with the weights as the A operand. Our code:
// Arithmetic is George's bs1co at M = 1, operation for operation: FP32 MMA accumulation in the same four chains and the
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;
#define D1_NRB 4
#define D1_L2HW 1        // weight-unit TMA loads with an L2 evict_first policy (George's L2HW)
#define D1_KS D1_NS
#define D1_CB 2
#define D1_CBCTL 0
#define D1_CBALL 0
#define D1_CL 2
#define D1_SSLEEP 256
#define D1_FORCE_MISS 0
#define D1_YBUF 0
#define D1_FSLEEP 128
#define D1_STAGER 0
#define D1_PF 0
#define D1_BSMEM 1
#define D1_TSLEEP 128
#define D1_PSLEEP2 256
#define D1_QS 0
#define D1_CSPIN 0
#define D1_PSPIN 0
#define D1_SPF 0
#define D1_RT 0
#define D1_EPAD 0
#define D1_CPAD 0
#define D1_DQW 0
#define D1_EXF 0
#define D1_U3 0
#define D1_XL 0
namespace d1 {
constexpr int NS = D1_NS, NRB = D1_NRB, KS = D1_KS, CB = D1_CB, CL = D1_CL;
constexpr int CQN = 8;
constexpr int NW = 16, NCH = 4;
constexpr u32 LOTC_PERM[24] = {
		0x3210u, 0x2310u, 0x3120u, 0x1320u, 0x2130u, 0x1230u, 0x3201u, 0x2301u, 0x3021u, 0x0321u, 0x2031u, 0x0231u,
		0x3102u, 0x1302u, 0x3012u, 0x0312u, 0x1032u, 0x0132u, 0x2103u, 0x1203u, 0x2013u, 0x0213u, 0x1023u, 0x0123u};
constexpr int W_PROD = NW, W_EPI = NW + 1, W_CLM = NW + 2, W_STG = NW + 3;
constexpr int NTHR = (NW + 4) * 32;
constexpr int N_SETUP = (NW + 2) * 32;
constexpr int HD = 4096, ID = 4096, RB_A = 512, RB_B = 256;
constexpr int UNIT_CODES = 32768, UNIT_BYTES = 35840;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr int CTL_GEN = 1, CTL_POOL = 2;
constexpr int BAR_SETUP = 1, BAR_END = 2, BAR_CLM = 3, BAR_SETUP2 = 4, BAR_X = 5, BAR_NORM = 6;
constexpr u32 I_B = 1u << 20, I_END = 1u << 21;
constexpr int CLMAX = 64;
constexpr int SENT = 8191;
static_assert(CQN >= CL + CB, "claim queue too small");
struct Params {
	const unsigned char* wAu;
	const unsigned char* wBu;
	const float* gsA;
	const float* gsB;
	const bf16_t* normw;
	const bf16_t* x;
	const int* ids;
	const float* tw;
	int* ctl;
	u64* inter;
	float* ybuf;
	u64* ssp;
	bf16_t* out;
	u64* dbg;
	int lo, nloc;
	u32 zero;
	int spec_check;
	int late;
	int use_ptag;
	const unsigned* ptag;
	const unsigned* pctr;
	const bf16_t* pgain;
	int split;
};
struct Smem {
	u64 full[NS], empty[NS], pfull[NRB], pempty[NRB];
	u64 bsready[2], bsfree[2];
	u64 cbar;
	float red[NRB][NW][16];
	float ssj[8];
	float yv[8][2][16];
	int seg[8];
	int jexp[8];
	int n, mask, maskv, total;
	int spec;
	int gen, replay, nrep, ncl, qend, qrun;
	int bnear;
	int sids[8];
	float stw[8];
	float gsA[32], gsB[32];
	u32 tag;
	u32 ctag;
	u32 ptagv;
	u32 uinfo[16];
	int cq[CQN];
	int cq_c;
	int ncla;
	unsigned short clist[CLMAX];
	float pss[NW];
	__align__(16) bf16_t nw[HD];
	__align__(16) bf16_t xs[HD];
	__align__(16) u32 bsl[2][ID / 2];
};
#define DBGS(k) do { } while (0)
#define DBGV(k, v) do { } while (0)
#define DBG2(k) do { } while (0)
#define DBG4V(k, v) do { } while (0)
#define D4CLK(x) do { } while (0)
#define DBG3(k) do { } while (0)
#define DBG3V(k, v) do { } while (0)
__device__ __forceinline__ u32 smem_u32(const void* ptr) { return (u32)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void mbar_init(u64* b, int cnt) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_inval(u64* b) {
	asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* b) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* b, u32 parity) {
	asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
							 ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ bool mbar_try(u64* b, u32 parity) {
	u32 ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void tma_unit(unsigned char* dst, const unsigned char* src, u64* bar) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ int ld_weak(const int* a) {
	int v;
	asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ int ld_rlx(const int* a) {
	int v;
	asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint4 ld_rlx4(const void* a) {
	uint4 v;
	asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
							 : "l"(a) : "memory");
	return v;
}
__device__ __forceinline__ void ld_rlx2(const u64* a, u64& x, u64& y) {
	asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];\n" : "=l"(x), "=l"(y) : "l"(a) : "memory");
}
__device__ __forceinline__ int lds_volatile(const int* a) {
	int v;
	asm volatile("ld.volatile.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(a)) : "memory");
	return v;
}
__device__ __forceinline__ void sts_volatile(int* a, int v) {
	asm volatile("st.volatile.shared.b32 [%0], %1;\n" ::"r"(smem_u32(a)), "r"(v) : "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
__device__ __forceinline__ u32 bmul2(u32 a, u32 b) {
	u32 r;
	asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
	return r;
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
							 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// George Wu's s4 precode decode: one 32-bit word (8 E2M1 codes) -> the 4 bf16x2 A-fragment registers (unscaled)
__device__ __forceinline__ void dq4(u32 q, u32& r0, u32& r1, u32& r2, u32& r3) {
	constexpr u32 M = 0x81C081C0u;
	u32 q2, q6;
	asm("shf.r.wrap.b32 %0, %1, %1, 2;" : "=r"(q2) : "r"(q));
	asm("shf.r.wrap.b32 %0, %1, %1, 6;" : "=r"(q6) : "r"(q));
	r0 = q2 & M;
	r1 = q6 & M;
	r2 = (q << 4) & M;
	r3 = (q ^ (q << 8)) & M;
}
// George Wu's 6-bit scale fields: chunk c's (row g, row g + 8) pair from the lane's word W and half H, as one bf16x2
__device__ __forceinline__ u32 sc6_pair(u32 W, u32 H, int c, u32 C) {
	constexpr u32 SC6M = 0x03F003F0u;
	if (c == 0) return ((W << 4) & SC6M) | C;
	if (c == 1) return ((W >> 2) & SC6M) | C;
	if (c == 2) return (__byte_perm(W, H, 0x5341u) & SC6M) | C;
	return ((__byte_perm(H, 0u, 0x0100u) << 2) & SC6M) | C;
}
__device__ __forceinline__ u32 bf2_lo(u32 s) {
	u32 r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {l, l};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ u32 bf2_hi(u32 s) {
	u32 r;
	asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %1;\n mov.b32 %0, {h, h};\n}" : "=r"(r) : "r"(s));
	return r;
}
__device__ __forceinline__ bf16_t f2bf(float f) { bf16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(bf16_t h) { return __uint_as_float((u32)h << 16); }
__device__ __forceinline__ u32 f2bf2(float lo, float hi) {
	u32 r;
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
	return r;
}
extern __shared__ __align__(128) unsigned char smem_raw[];
__device__ __forceinline__ unsigned char* ring_base() { return smem_raw + ((sizeof(Smem) + 127) / 128) * 128; }
__device__ void make_work(Smem& S, u32 mask) {
	const int G = gridDim.x, c = blockIdx.x;
	while (__popc(mask) > 8) mask &= mask - 1u;
	S.n = __popc(mask);
	S.mask = (int)mask;
	S.total = S.n * RB_A;
	S.seg[4] = (RB_B * c) / G;
	S.seg[5] = (RB_B * (c + 1)) / G;
	u32 m = mask;
	for (int j = 0; j < 8; ++j) {
		S.jexp[j] = m ? __ffs(m) - 1 : 0;
		m &= m - 1;
		S.ssj[j] = 0.f;
	}
}
__device__ __forceinline__ u32 load_mask(const Params& p, int lane) {
	u32 bit = 0;
	if (lane < 8) {
		const int e = ld_weak(p.ids + lane) - p.lo;
		bit = (e >= 0 && e < p.nloc) ? (1u << e) : 0u;
	}
	return __reduce_or_sync(0xffffffffu, bit);
}
__device__ __forceinline__ u32 a_info(int v) { return ((u32)(v >> 9) << 16) | (u32)(v & (RB_A - 1)); }
struct PState { int ph, k, r; };
__device__ __forceinline__ u32 next_unit(Smem& S, PState& ps) {
	const int G = gridDim.x, c = blockIdx.x, total = S.total, base = KS * G;
	while (true) {
		if (ps.ph == 0) {
			const int v = c + ps.k * G;
			if (ps.k < KS && v < total) { ++ps.k; return a_info(v); }
			ps.ph = S.replay ? 1 : 2;
			ps.k = 0;
			continue;
		}
		if (ps.ph == 1) {
			if (ps.k < S.nrep * CB) {
				const int e = S.clist[ps.k / CB], o = ps.k % CB;
				const int v = base + (e & 0x7FFF) + o;
				++ps.k;
				if (v < total && (o == 0 || e < 0x8000)) return a_info(v);
				continue;
			}
			ps.ph = 2;
			continue;
		}
		if (ps.ph == 2) {
			int e;
			while (true) {
				e = lds_volatile(&S.cq[ps.r % CQN]);
				if ((e >> 13) == ps.r + 1) break;
				if (lds_volatile(&S.spec) == 2) return I_END;
			}
			++ps.r;
			sts_volatile(&S.cq_c, ps.r);
			const int v = e & SENT;
			if (v != SENT) return a_info(base + v);
			sts_volatile(&S.bnear, 1);
			ps.ph = 3;
			ps.k = 0;
			continue;
		}
		if (ps.ph == 3) {
			const int nb = S.seg[5] - S.seg[4];
			if (ps.k < S.n * nb && lds_volatile(&S.spec) != 2) {
				const int j = nb == 1 ? ps.k : ps.k >> 1;
				const int rb = S.seg[4] + (ps.k - j * nb);
				++ps.k;
				return I_B | ((u32)j << 16) | (u32)rb;
			}
			ps.ph = 4;
		}
		return I_END;
	}
}
__device__ __forceinline__ bool issue_next(const Params& p, Smem& S, PState& ps, int q) {
	if (q >= NS) mbar_wait(&S.empty[q % NS], (u32)(((q / NS) - 1) & 1));
	const u32 info = next_unit(S, ps);
	S.uinfo[q & 15] = info;
	if (info & I_END) {
		S.qend = q;
		mbar_arrive(&S.full[q % NS]);
		return false;
	}
	const bool B = (info & I_B) != 0;
	const int j = (info >> 16) & 7, rb = info & (RB_A - 1);
	const size_t blk = (size_t)S.jexp[j] * (B ? RB_B : RB_A) + rb;
	tma_unit(ring_base() + (q % NS) * UNIT_BYTES, (B ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES, &S.full[q % NS]);
	return true;
}
__device__ __forceinline__ int claim_units(u64* pool, u32 epoch, int cb) {
	u64 old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)cb);
	while ((u32)(old >> 32) != epoch) {
		const u64 want = ((u64)epoch << 32) | (u64)cb;
		const u64 seen = atomicCAS(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)(old + cb),
															 (unsigned long long)want);
		if (seen == old + cb) return 0;
		if ((u32)(seen >> 32) == epoch) old = atomicAdd(reinterpret_cast<unsigned long long*>(pool), (unsigned long long)cb);
		else old = seen - cb;
	}
	return (int)(u32)old;
}
__device__ __forceinline__ void claim_pass(const Params& p, Smem& S, bool record) {
	const int base = KS * gridDim.x, total = S.total;
	u64* pool = reinterpret_cast<u64*>(p.ctl + CTL_POOL);
	const u32 epoch = S.tag;
	int r = 0;
	int cb = D1_CBALL ? 1 : CB, cl = CL;
	const int thr = (D1_CBEND * (int)(D1_CBCTL ? gridDim.z : gridDim.x)) / 4;
	bool done = base >= total;
	if (done) {
		S.cq[0] = (1 << 13) | SENT;
		return;
	}
	while (!done) {
		while (r - lds_volatile(&S.cq_c) > cl) {
			if (lds_volatile(&S.spec) == 2) return;
		}
		const int v0 = claim_units(pool, epoch, cb);
		if (record && S.ncl < CLMAX) {
			S.clist[S.ncl] = (unsigned short)(cb == 1 ? (v0 | 0x8000) : v0);
			S.ncl = S.ncl + 1;
		}
		if (lds_volatile(&S.spec) == 2) return;
#pragma unroll
		for (int b = 0; b < CB; ++b) {
			if (!done && b < cb) {
				const bool last = base + v0 + b >= total;
				sts_volatile(&S.cq[r % CQN], ((r + 1) << 13) | (last ? SENT : v0 + b));
				++r;
				done = last;
				if (!last) S.ncla = S.ncla + 1;
			}
		}
		if (total - (base + v0 + cb) < thr) {
			cb = 1;
			cl = D1_CLEND > 0 ? D1_CLEND : CL;
		}
	}
}
__device__ __forceinline__ void stage_pass(const Params& p, Smem& S, int lane) {
	const int n = S.n;
	const u32 tag = S.tag;
	for (int j = 0; j < n; ++j) {
		const int b = j & 1;
		if (j >= 2)
			while (!mbar_try(&S.bsfree[b], (u32)(((j >> 1) - 1) & 1)))
				if (lds_volatile(&S.spec) == 2) return;
		const u64* src = p.inter + (size_t)j * (ID / 2);
		for (int cc = 0; cc < 4; ++cc) {
			const int ch = (cc + 3) & 3;
			const u64* s0 = src + ch * 512 + lane * 16;
			u64 w[16];
			while (true) {
#pragma unroll
				for (int i = 0; i < 8; ++i) ld_rlx2(s0 + 2 * i, w[2 * i], w[2 * i + 1]);
				bool ok = true;
#pragma unroll
				for (int i = 0; i < 16; ++i) ok &= (u32)(w[i] >> 32) == tag;
				if (__all_sync(0xffffffffu, ok)) break;
				if (lds_volatile(&S.spec) == 2) return;
				__nanosleep(D1_SSLEEP);
			}
			uint4* dst = reinterpret_cast<uint4*>(&S.bsl[b][ch * 512 + lane * 16]);
#pragma unroll
			for (int i = 0; i < 4; ++i)
				dst[i] = make_uint4((u32)w[4 * i], (u32)w[4 * i + 1], (u32)w[4 * i + 2], (u32)w[4 * i + 3]);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.bsready[b]);
	}
}
template <bool TAGARG>
__device__ __forceinline__ void x_from_pooled_impl(const Params& p, Smem& S, const uint4& gv, int warp, int lane, u32 tag_in) {
	const int t = warp * 32 + lane;
	const u32 tag = TAGARG ? tag_in : S.ptagv;
	uint4 a, b;
	while (true) {
		a = ld_rlx4(p.ptag + 8 * t);
		b = ld_rlx4(p.ptag + 8 * t + 4);
		const bool ok = (a.x >> 16) == tag && (a.y >> 16) == tag && (a.z >> 16) == tag && (a.w >> 16) == tag &&
										(b.x >> 16) == tag && (b.y >> 16) == tag && (b.z >> 16) == tag && (b.w >> 16) == tag;
		if (__all_sync(0xffffffffu, ok)) break;
		__nanosleep(D1_PSLEEP2);
	}
	const u32 w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
	float v[8], ss = 0.f;
#pragma unroll
	for (int i = 0; i < 8; ++i) { v[i] = __uint_as_float(w[i] << 16); ss += v[i] * v[i]; }
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
	if (lane == 0) S.pss[warp] = ss;
	asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_NORM), "n"(NW * 32) : "memory");
	float tot = 0.f;
#pragma unroll
	for (int k = 0; k < NW; ++k) tot += S.pss[k];
	const float rstd = rsqrtf(tot * (1.f / HD) + 1e-5f);
	const u32 g[8] = {gv.x & 0xFFFFu, gv.x >> 16, gv.y & 0xFFFFu, gv.y >> 16, gv.z & 0xFFFFu, gv.z >> 16, gv.w & 0xFFFFu, gv.w >> 16};
	u32 o[4];
#pragma unroll
	for (int i = 0; i < 4; ++i)
		o[i] = f2bf2(v[2 * i] * rstd * __uint_as_float(g[2 * i] << 16), v[2 * i + 1] * rstd * __uint_as_float(g[2 * i + 1] << 16));
	*reinterpret_cast<uint4*>(&S.xs[8 * t]) = make_uint4(o[0], o[1], o[2], o[3]);
	asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_NORM), "n"(NW * 32) : "memory");
}
__device__ __forceinline__ void frag_smem(const void* row, uint4 (&x0)[2 * NCH], int warp, int lane) {
	const int g = lane >> 2, t = lane & 3;
	if (g == 0) {
		const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const bf16_t*>(row) + warp * (64 * NCH) + 16 * t);
#pragma unroll
		for (int k = 0; k < NCH; ++k) { x0[2 * k] = src[k * 8]; x0[2 * k + 1] = src[k * 8 + 1]; }
	} else {
#pragma unroll
		for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
	}
}
__device__ __forceinline__ void load_x(const Params& p, uint4 (&x0)[2 * NCH], int warp, int lane) {
	const int g = lane >> 2, t = lane & 3;
	if (g == 0) {
		const uint4* src = reinterpret_cast<const uint4*>(p.x + warp * (64 * NCH) + 16 * t);
#pragma unroll
		for (int k = 0; k < NCH; ++k) { x0[2 * k] = __ldcg(src + k * 8); x0[2 * k + 1] = __ldcg(src + k * 8 + 1); }
	} else {
#pragma unroll
		for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
	}
}
__device__ __forceinline__ void slice_issue(const Params& p, int j, int warp, int lane, u64 (&pf)[4]) {
	const u64* src = p.inter + (size_t)j * (ID / 2) + warp * 128 + lane * 4;
	asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];\n" : "=l"(pf[0]), "=l"(pf[1]) : "l"(src) : "memory");
	asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];\n" : "=l"(pf[2]), "=l"(pf[3]) : "l"(src + 2) : "memory");
}
__device__ __forceinline__ void slice_load(const Params& p, Smem& S, int j, uint4 (&x0)[2 * NCH], int warp, int lane,
																					 u64 (&pf)[4], bool have) {
	const int g = lane >> 2, t = lane & 3;
	const u32 tag = S.tag;
	if (!have) slice_issue(p, j, warp, lane, pf);
	while (true) {
		const bool ok = (u32)(pf[0] >> 32) == tag && (u32)(pf[1] >> 32) == tag && (u32)(pf[2] >> 32) == tag &&
										(u32)(pf[3] >> 32) == tag;
		if (__all_sync(0xffffffffu, ok) || lds_volatile(&S.spec) == 2) break;
		__nanosleep(D1_TSLEEP);
		slice_issue(p, j, warp, lane, pf);
	}
	const u32 w0 = (u32)pf[0], w1 = (u32)pf[1], w2 = (u32)pf[2], w3 = (u32)pf[3];
	*reinterpret_cast<uint4*>(&S.xs[(warp * 128 + 4 * lane) * 2]) = make_uint4(w0, w1, w2, w3);
	__syncwarp();
	frag_smem(S.xs, x0, warp, lane);
	__syncwarp();
	(void)g;
	(void)t;
}
__device__ __forceinline__ void slice_take(Smem& S, int j, uint4 (&x0)[2 * NCH], int warp, int lane) {
	const int b = j & 1;
	while (!mbar_try(&S.bsready[b], (u32)((j >> 1) & 1))) {
		if (lds_volatile(&S.spec) == 2) {
#pragma unroll
			for (int k = 0; k < 2 * NCH; ++k) x0[k] = make_uint4(0u, 0u, 0u, 0u);
			return;
		}
	}
	frag_smem(S.bsl[b], x0, warp, lane);
	__syncwarp();
	if (lane == 0) mbar_arrive(&S.bsfree[b]);
}
__device__ __forceinline__ int compute_pass(const Params& p, Smem& S, int q, uint4 (&x0)[2 * NCH], int warp, int lane) {
	const int g = lane >> 2, t = lane & 3;
	const u32 sc6c = 0x60006000u + p.zero;
	unsigned char* ring = ring_base();
	int curj = -1, pfj = -1;
	u64 pf[4] = {0ull, 0ull, 0ull, 0ull};
	for (;; ++q) {
		const int s = q % NS;
		mbar_wait(&S.full[s], (u32)((q / NS) & 1));
		const u32 info = S.uinfo[q & 15];
		if (info & I_END) {
			__syncwarp();
			if (lane == 0) mbar_arrive(&S.empty[s]);
			const int bb = q % NRB;
			mbar_wait(&S.pempty[bb], (u32)(((q / NRB) & 1) ^ 1));
			__syncwarp();
			if (lane == 0) mbar_arrive(&S.pfull[bb]);
			return q + 1;
		}
		if (info & I_B) {
			const int j = (info >> 16) & 7;
			if (j != curj) {
				curj = j;
				slice_load(p, S, j, x0, warp, lane, pf, pfj == j);
				pfj = -1;
			}
		}
		const unsigned char* slot = ring + s * UNIT_BYTES;
		const u32 scw = *reinterpret_cast<const u32*>(slot + UNIT_CODES + (warp * 32 + lane) * 4);
		const u32 sch = *reinterpret_cast<const unsigned short*>(slot + UNIT_CODES + 2048 + (warp * 32 + lane) * 2);
		uint4 wv[NCH];
#pragma unroll
		for (int i = 0; i < NCH; ++i) {
			const int c = (int)((LOTC_PERM[D1_LOTC % 24] >> (4 * i)) & 3u);
			wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.empty[s]);
		float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
		float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
		for (int c = 0; c < NCH; ++c) {
			const uint4 w = wv[c];
			const u32 sgp = sc6_pair(scw, sch, c, sc6c);
			const u32 sg = bf2_lo(sgp), sg8 = bf2_hi(sgp);
			const u32 ww[4] = {w.x, w.y, w.z, w.w};
			const u32 b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
												x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
			for (int st = 0; st < 4; ++st) {
				u32 r0, r1, r2, r3;
				dq4(ww[st], r0, r1, r2, r3);
				mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg),
								 bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
			}
		}
#pragma unroll
		for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
		const int bb = q % NRB;
		mbar_wait(&S.pempty[bb], (u32)(((q / NRB) & 1) ^ 1));
		if (t == 0) { S.red[bb][warp][g] = acc[0]; S.red[bb][warp][g + 8] = acc[2]; }
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.pfull[bb]);
	}
}
__device__ __forceinline__ void ss_publish(const Params& p, int j, u32 tag, float ss) {
	if (p.split) {
		reinterpret_cast<float*>(p.ssp)[(size_t)j * gridDim.x + blockIdx.x] = ss;
		return;
	}
	const u64 w = ((u64)tag << 32) | __float_as_uint(ss);
	asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(p.ssp + (size_t)j * gridDim.x + blockIdx.x), "l"(w) : "memory");
}
__device__ __forceinline__ int epilogue_pass(const Params& p, Smem& S, int q, int lane, bool discard) {
	const u32 tag = S.tag;
	const int rb0 = S.seg[4], rlast = S.seg[5] - 1;
	float ssacc = 0.f;
	bool nwok = false, firstB = true;
	for (;; ++q) {
		const int bb = q % NRB;
		mbar_wait(&S.pfull[bb], (u32)((q / NRB) & 1));
		const u32 info = S.uinfo[q & 15];
		if (info & I_END) {
			__syncwarp();
			if (lane == 0) mbar_arrive(&S.pempty[bb]);
			if (lane == 0) DBG2(34);
			return q + 1;
		}
		const int j = (info >> 16) & 7, rb = info & (RB_A - 1);
		const bool B = (info & I_B) != 0;
		if (B && !nwok) { mbar_wait(&S.cbar, 0u); nwok = true; }
		float nw = 0.f;
		if (B && lane < 16) nw = 1.f + bf2f(S.nw[rb * 16 + lane]);
		float sm = 0.f;
		if (lane < 16) {
#pragma unroll
			for (int w = 0; w < NW; ++w) sm += S.red[bb][w][lane];
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.pempty[bb]);
		if (!B) {
			const float gsc = S.gsA[S.jexp[j]];
			const float upv = __shfl_down_sync(0xffffffffu, sm, 8);
			const float gt = sm * gsc, up = upv * gsc;
			const u32 h = (u32)f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
			const u32 h1 = __shfl_down_sync(0xffffffffu, h, 1);
			const u32 pr = h | (h1 << 16);
			const u32 w1 = __shfl_sync(0xffffffffu, pr, 2), w2 = __shfl_sync(0xffffffffu, pr, 4);
			const u32 w3 = __shfl_sync(0xffffffffu, pr, 6);
			if (lane == 0 && !discard) {
				u64* dst = p.inter + (size_t)j * (ID / 2) + rb * 4;
				const u64 T = (u64)tag << 32;
				asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};\n" ::"l"(dst), "l"(T | pr), "l"(T | w1) : "memory");
				asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};\n" ::"l"(dst + 2), "l"(T | w2), "l"(T | w3) : "memory");
			}
		} else {
			firstB = false;
			const float v = sm * S.gsB[S.jexp[j]] * nw;
			if (lane < 16) S.yv[j][rb - rb0][lane] = v;
			if ((D1_YBUF || p.split) && lane < 16 && !discard) p.ybuf[(size_t)j * HD + rb * 16 + lane] = v;
			const float v8 = __shfl_down_sync(0xffffffffu, v, 8);
			float sq = v * v + v8 * v8;
			sq += __shfl_xor_sync(0xffffffffu, sq, 1);
			sq += __shfl_xor_sync(0xffffffffu, sq, 2);
			sq += __shfl_xor_sync(0xffffffffu, sq, 4);
			ssacc += sq;
			if (rb == rlast) {
				if (lane == 0 && !discard) ss_publish(p, j, tag, ssacc);
				ssacc = 0.f;
			}
		}
	}
}
__device__ __forceinline__ void finish(const Params& p, Smem& S, int lane) {
	const int G = gridDim.x, n = S.n;
	const u32 tag = S.tag;
	for (int j0 = 0; j0 < n; j0 += 3) {
		while (true) {
			u64 w[3][5];
			bool ok = true;
#pragma unroll
			for (int jj = 0; jj < 3; ++jj)
#pragma unroll
				for (int k = 0; k < 5; ++k) {
					const int j = j0 + jj, cc = lane + 32 * k;
					w[jj][k] = (u64)tag << 32;
					if (j < n && cc < G)
						asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(w[jj][k]) : "l"(p.ssp + (size_t)j * G + cc) : "memory");
				}
#pragma unroll
			for (int jj = 0; jj < 3; ++jj)
#pragma unroll
				for (int k = 0; k < 5; ++k) ok &= (u32)(w[jj][k] >> 32) == tag;
			if (__all_sync(0xffffffffu, ok)) {
#pragma unroll
				for (int jj = 0; jj < 3; ++jj) {
					float part = 0.f;
#pragma unroll
					for (int k = 0; k < 5; ++k) part += __uint_as_float((u32)w[jj][k]);
#pragma unroll
					for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
					if (lane == 0 && j0 + jj < n) S.ssj[j0 + jj] = part;
				}
				break;
			}
			if (D1_FSLEEP > 0) __nanosleep(D1_FSLEEP);
		}
	}
	__syncwarp();
	if (lane == 0) DBGS(26);
	const int mask = S.mask;
	int js = -1;
	float r = 0.f;
	if (lane < 8) {
		const int e = S.sids[lane] - p.lo;
		if (e >= 0 && e < p.nloc && ((mask >> e) & 1)) {
			js = __popc((u32)mask & ((1u << e) - 1u));
			r = S.stw[lane] * rsqrtf(S.ssj[js] * (1.f / HD) + 1e-8f);
		}
	}
	const int nrow = (S.seg[5] - S.seg[4]) * 16;
	float acc = 0.f;
#pragma unroll
	for (int s = 0; s < 8; ++s) {
		const int j = __shfl_sync(0xffffffffu, js, s);
		const float rs = __shfl_sync(0xffffffffu, r, s);
		if (j >= 0 && lane < nrow) acc += rs * S.yv[j][lane >> 4][lane & 15];
	}
	if (lane < nrow) p.out[S.seg[4] * 16 + lane] = f2bf(acc);
	if (blockIdx.x == 0 && lane == 0) {
		asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(p.ctl + CTL_GEN), "r"((int)tag) : "memory");
	}
	if (lane == 0) DBGS(12);
}
}
using namespace d1;
extern "C" __global__ void __launch_bounds__(NTHR, 1) d1m_kernel(const __grid_constant__ Params p) {
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	uint4 x0[2 * NCH];
	if (warp == W_PROD) {
#if D1_LOT
		if (p.zero == 7000u + D1_LOT) {
#pragma unroll
			for (int k = 0; k < (D1_LOT < CQN ? D1_LOT : CQN); ++k) S.cq[k] = k * 3 + lane;
		}
#endif
		if (lane == 0) {
			DBGS(27);
		}
		const int gen = lane == 0 ? ld_weak(p.ctl + CTL_GEN) : 0;
		const u32 c0 = (p.use_ptag || p.split) && lane == 0 ? (u32)ld_weak(reinterpret_cast<const int*>(p.pctr)) : 0u;
		u32 ms = load_mask(p, lane);
		if (lane == 0) {
			DBGS(0);
			for (int k = 0; k < NS; ++k) { mbar_init(&S.full[k], 1); mbar_init(&S.empty[k], NW); }
			for (int k = 0; k < NRB; ++k) { mbar_init(&S.pfull[k], NW); mbar_init(&S.pempty[k], 1); }
			for (int k = 0; k < 2; ++k) { mbar_init(&S.bsready[k], 1); mbar_init(&S.bsfree[k], NW); }
			asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
			S.spec = p.spec_check ? 0 : 1;
			S.replay = 0; S.nrep = 0; S.ncl = 0; S.ncla = 0; S.cq_c = 0; S.bnear = 0;
			for (int k = 0; k < CQN; ++k) S.cq[k] = 0;
		}
		if (lane == 0) {
			make_work(S, ms);
			S.gen = gen;
			S.tag = p.split ? (0x80000000u | (c0 / (u32)gridDim.x)) : (u32)gen + 1u;
			S.ptagv = (c0 / (u32)gridDim.x) & 0xFFFFu;
			DBGS(1);
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		}
		__syncwarp();
		asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");
		if (p.use_ptag) asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
		PState ps = {0, 0, 0};
		bool more = true;
		int q = 0;
		if (lane == 0)
			while (more && q < D1_EARLY && q < NS) { more = issue_next(p, S, ps, q); ++q; }
		if (p.use_ptag) {
			const u32 tg = __shfl_sync(0xffffffffu, (c0 / (u32)gridDim.x) & 0xFFFFu, 0);
			while (true) {
				int v[4];
#pragma unroll
				for (int k = 0; k < 4; ++k) {
					const int tile = 132 + lane + 32 * k;
					v[k] = tile < HD / 16 ? ld_rlx(reinterpret_cast<const int*>(p.ptag) + 16 * tile) : (int)(tg << 16);
				}
				bool ok = true;
#pragma unroll
				for (int k = 0; k < 4; ++k) ok &= ((u32)v[k] >> 16) == tg;
				if (__all_sync(0xffffffffu, ok)) break;
				__nanosleep(D1_PSLEEP2);
			}
			if (lane == 0) DBGS(28);
		}
		if (lane == 0) {
			while (more && q < D1_KPRE && q < NS) { more = issue_next(p, S, ps, q); ++q; }
			DBGS(2);
		}
		__syncwarp();
		if (!p.use_ptag)
		asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
		asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
		if (lane == 0) {
			while (more) { more = issue_next(p, S, ps, q); ++q; }
			DBGS(17);
		}
		__syncwarp();
	} else if (warp == W_CLM) {
		asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");
		if (lane == 0) {
			claim_pass(p, S, true);
			DBGV(30, S.ncla);
		}
		__syncwarp();
	} else if (warp == W_STG) {
		pdl_wait();
		pdl_trigger();
		asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_CLM), "n"(3 * 32) : "memory");
		if (lane == 0) DBGS(11);
	} else if (warp == W_EPI) {
		if (lane == 0) {
			mbar_init(&S.cbar, 1);
			asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&S.cbar)), "r"(HD * 2) : "memory");
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
									 ::"r"(smem_u32(S.nw)), "l"(p.normw), "r"(HD * 2), "r"(smem_u32(&S.cbar)) : "memory");
		}
		if (lane < p.nloc) { S.gsA[lane] = __ldg(p.gsA + lane) * TWO62; S.gsB[lane] = __ldg(p.gsB + lane) * TWO62; }
		asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
		pdl_wait();
		const int sid = lane < 8 ? __ldcg(p.ids + lane) : 0;
		const float stw = lane < 8 ? __ldcg(p.tw + lane) : 0.f;
		const u32 c1 = (p.use_ptag || p.split) && lane == 0 ? (u32)ld_weak(reinterpret_cast<const int*>(p.pctr)) : 0u;
		if (lane < 8) { S.sids[lane] = sid; S.stw[lane] = stw; }
		if (p.spec_check) {
			const int e = sid - p.lo;
			const u32 mv = __reduce_or_sync(0xffffffffu, (lane < 8 && e >= 0 && e < p.nloc) ? (1u << e) : 0u);
			if (lane == 0) {
				S.maskv = (int)mv;
				S.ctag = 0x80000000u | (c1 / (u32)gridDim.x);
				const bool ok = (int)mv == S.mask && (!p.use_ptag || ((c1 / (u32)gridDim.x) & 0xFFFFu) == S.ptagv);
				sts_volatile(&S.spec, ok ? 1 : 2);
				DBGS(3);
			}
		}
		__syncwarp();
		const bool discard = lds_volatile(&S.spec) == 2;
		epilogue_pass(p, S, 0, lane, discard);
		if (lane == 0) DBGS(10);
		if (!discard) {
			if (!p.split) finish(p, S, lane);
		}
		if (lane == 0) DBGS(21);
	} else {
		uint4 gv = make_uint4(0u, 0u, 0u, 0u);
		if (p.use_ptag) {
			gv = __ldg(reinterpret_cast<const uint4*>(p.pgain) + warp * 32 + lane);
		} else {
			pdl_wait();
			load_x(p, x0, warp, lane);
			asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
		}
		asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP), "n"(N_SETUP) : "memory");
		if (p.use_ptag) {
			x_from_pooled_impl<false>(p, S, gv, warp, lane, 0u);
			asm volatile("bar.arrive %0, %1;\n" ::"n"(BAR_X), "n"(NW * 32 + 32) : "memory");
			frag_smem(S.xs, x0, warp, lane);
			if (warp == 0 && lane == 0) DBGS(25);
		}
		if (warp == 0 && lane == 0) DBGS(4);
		compute_pass(p, S, 0, x0, warp, lane);
		if (lane == 0 && warp == 0) DBGS(19);
		if (lane == 0 && warp == NW - 1) DBGS(20);
	}
	int verdict;
	while ((verdict = lds_volatile(&S.spec)) == 0) __nanosleep(64);
	if (verdict != 2) return;
	asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_END), "n"(NTHR) : "memory");
	if (tid == 0) {
		make_work(S, (u32)S.maskv);
		S.replay = 1;
		S.bnear = 0;
		S.nrep = S.ncl;
		S.cq_c = 0;
		for (int k = 0; k < CQN; ++k) S.cq[k] = 0;
		S.qrun = S.qend + 1;
		for (int k = 0; k < 2; ++k) {
			mbar_inval(&S.bsready[k]);
			mbar_inval(&S.bsfree[k]);
			mbar_init(&S.bsready[k], 1);
			mbar_init(&S.bsfree[k], NW);
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		if (p.split) S.tag = S.ctag;
		if (p.use_ptag && p.spec_check) S.ptagv = S.ctag & 0xFFFFu;
		S.spec = 1;
	}
	asm volatile("bar.sync %0, %1;\n" ::"n"(BAR_SETUP2), "n"(NTHR) : "memory");
	const int q0 = S.qrun;
	if (warp == W_PROD) {
		if (lane == 0) {
			PState ps = {0, 0, 0};
			for (int q = q0; issue_next(p, S, ps, q); ++q) { }
		}
		__syncwarp();
	} else if (warp == W_CLM) {
		if (lane == 0) claim_pass(p, S, false);
		__syncwarp();
	} else if (warp == W_STG) {
	} else if (warp == W_EPI) {
		epilogue_pass(p, S, q0, lane, false);
		pdl_trigger();
		if (!p.split) finish(p, S, lane);
	} else {
		if (p.use_ptag) {
			const uint4 gv = __ldg(reinterpret_cast<const uint4*>(p.pgain) + warp * 32 + lane);
			x_from_pooled_impl<false>(p, S, gv, warp, lane, 0u);
			frag_smem(S.xs, x0, warp, lane);
		} else
		load_x(p, x0, warp, lane);
		compute_pass(p, S, q0, x0, warp, lane);
	}
}
extern "C" __global__ void __launch_bounds__(512, 1) d1m_combine(const float* y, const float* ssf, const int* lids,
																																const float* wts, bf16_t* out, int G) {
	__shared__ float SSj[8], rsl[8];
	__shared__ int jsl[8];
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int e = lane < 8 ? __ldcg(lids + lane) : -1;
	const u32 bit = (lane < 8 && e >= 0 && e < 32) ? (1u << e) : 0u;
	const u32 mask = __reduce_or_sync(0xffffffffu, bit);
	const int n = __popc(mask);
	if (warp < n) {
		float part = 0.f;
#pragma unroll
		for (int k = 0; k < 5; ++k) {
			const int c = lane + 32 * k;
			part += c < G ? __ldcg(ssf + (size_t)warp * G + c) : 0.f;
		}
#pragma unroll
		for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
		if (lane == 0) SSj[warp] = part;
	}
	__syncthreads();
	if (warp == 0 && lane < 8) {
		int js = -1;
		float r = 0.f;
		if (bit) {
			js = __popc(mask & ((1u << e) - 1u));
			r = __ldcg(wts + lane) * rsqrtf(SSj[js] * (1.f / HD) + 1e-8f);
		}
		jsl[lane] = js;
		rsl[lane] = r;
	}
	__syncthreads();
	for (int col = blockIdx.x * 512 + tid; col < HD; col += gridDim.x * 512) {
		float acc = 0.f;
#pragma unroll
		for (int s = 0; s < 8; ++s) {
			const int j = jsl[s];
			if (j >= 0) acc += rsl[s] * __ldcg(y + (size_t)j * HD + col);
		}
		out[col] = f2bf(acc);
	}
}
extern "C" __global__ void d1m_smem(int* out) { out[0] = (int)sizeof(d1::Smem); }
""",
	['d1m_kernel', 'd1m_combine'],
	['-std=c++17', '--expt-relaxed-constexpr', '-DD1_NS=3', '-DD1_TRIG=5', '-DD1_KPRE=2', '-DD1_EARLY=1', '-DD1_SEARLY=1', '-DD1_CBEND=24', '-DD1_CLEND=1', '-DD1_RPTAG=1', '-DD1_LOTC=16'])
_cu_add('tk', r"""// tk: decode 1's layer tail after the MoE in ONE full-size launch (booth-algo, d1-tail, 2026-10-31; our own code).
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;
#define TK_CTAS 128
#define TK_NT 512
#define TK_PRB_RD 1
#define TK_PRB_NOMATH 0
#define TK_PRE 0
#define TK_PRB_OWN 0
#define TK_PRE_WEAK 0
#define TK_PRE_NS 256
#if TK_PRE && !(TK_CMB2 && TK_SPLIT && TK_LIDS1 == 2 && TK_RHOIST && !TK_YBULK && !TK_YMC && !TK_SK && !TK_U12)
#error "TK_PRE needs TK_CMB2, TK_SPLIT, TK_LIDS1=2, TK_RHOIST and the plain (no YBULK / YMC / SK / U12) build"
#endif
#define TK_PRB_NOU 0
#define TK_PRB_CTL 0
#define TK_SMID 0
#define TK_PRB_ST 0
#define TK_BJ 0
#define TK_DBG 0
#define TK_DBGF 0
#define TK_FORCE_DELAY 0
#define TK_FORCE_DELAY_CTA 77
#define TK_NO_ADVANCE 0
#define TK_SK 0
#if defined(TK_SK) && defined(TK_U12) && TK_SK && TK_U12
#error "TK_SK and TK_U12 are separate builds"
#endif
#define TK_YBULK 0
#define TK_YMC 0
#define TK_FAKEU 0
#define TK_ROT 0
#if TK_ROT && (TK_U12 || TK_SK)
#error "TK_ROT is for the BF16 row-split builds"
#endif
#define TK_PF 0
#define TK_SKST 1
#define TK_U12 0
#define TK_EMAX 512
#define TK_ROWP 8256
#define TK_OFF_RED (8 * TK_ROWP)
#define TK_OFF_M (TK_OFF_RED + 512)
#define TK_OFF_P (TK_OFF_M + 8192 + 32)
#define TK_SMEM_TOTAL (TK_OFF_P + 6144 + 2048 + 512)
#define TK_OFF_Y (((TK_SMEM_TOTAL) + 127) / 128 * 128)
#define TK_SMEM_TOTAL_Y (TK_OFF_Y + 49152 + 5120)
struct Params {
	const bf16_t* m;
	const bf16_t* urows;
	const float* s1;
	const float* ab2;
	const bf16_t* gpost;
	const bf16_t* gnext;
	u64* fw;
	u64* pw;
	u32* gen;
	float* s2;
	bf16_t* hid;
	const float* ybuf;
	const float* ssw;
	const int* lids;
	const float* wts;
	u64 G;
	const unsigned char* u12;
	u64 u12b;
	u64 base4;
	u64 tailb;
	const bf16_t* usk;
	u64* pwk;
	u64* dbg;
};
#define TKT(k)
#define TKC(s)
#define TKG(s)
namespace tk {
__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fma_(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float div_(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float rsqrt_(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float rsqrt_nf(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u32 smem_u32(const void* q) { return (u32)__cvta_generic_to_shared(q); }
__device__ __forceinline__ void ld_rlx2x64(const void* q, u64& a, u64& b) {
	asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];\n" : "=l"(a), "=l"(b) : "l"(q) : "memory");
}
__device__ __forceinline__ u64 ld_rlx64(const void* q) {
	u64 v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(q) : "memory"); return v; }
__device__ __forceinline__ u32 ld_rlx32(const void* q) {
	u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(q) : "memory"); return v; }
__device__ __forceinline__ void st64(u64* q, u64 v) { asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(q), "l"(v) : "memory"); }
__device__ __forceinline__ uint4 lds4(u32 a) {
	uint4 v;
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
	return v;
}
__device__ __forceinline__ uint2 lds2(u32 a) {
	uint2 v; asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 lds1(u32 a) { u32 v; asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 sel) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel)); return d; }
__device__ __forceinline__ uint4 dec12(uint2 lo, u32 cw, u32 b4) {
	const u32 ne = cw & 0x0F0F0F0Fu, no = (cw >> 4) & 0x0F0F0F0Fu;
	const u32 he = ((ne & 0x07070707u) + b4) | ((ne << 4) & 0x80808080u);
	const u32 ho = ((no & 0x07070707u) + b4) | ((no << 4) & 0x80808080u);
	const u32 t0 = prmt(he, ho, 0x5140u), t1 = prmt(he, ho, 0x7362u);
	return make_uint4(prmt(lo.x, t0, 0x5140u), prmt(lo.x, t0, 0x7362u), prmt(lo.y, t1, 0x5140u), prmt(lo.y, t1, 0x7362u));
}
__device__ __forceinline__ void mma16816(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
							 "{%0, %1, %2, %3};\n"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
							 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void unpack8(uint4 v, float (&o)[8]) {
	o[0] = bf2f(v.x & 0xFFFFu); o[1] = bf2f(v.x >> 16); o[2] = bf2f(v.y & 0xFFFFu); o[3] = bf2f(v.y >> 16);
	o[4] = bf2f(v.z & 0xFFFFu); o[5] = bf2f(v.z >> 16); o[6] = bf2f(v.w & 0xFFFFu); o[7] = bf2f(v.w >> 16);
}
__device__ __forceinline__ void ldf8(const float* q, float (&o)[8]) {
	const float4 a = reinterpret_cast<const float4*>(q)[0], b = reinterpret_cast<const float4*>(q)[1];
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ldwf8(const float* q, float (&o)[8]) {
	const float4 a = __ldg(reinterpret_cast<const float4*>(q)), b = __ldg(reinterpret_cast<const float4*>(q) + 1);
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ float sq8(const float (&x)[8]) {
	float q[4];
#pragma unroll
	for (int k = 0; k < 4; ++k) q[k] = fma_(x[2 * k], x[2 * k], mul(x[2 * k + 1], x[2 * k + 1]));
	return add(add(q[0], q[1]), add(q[2], q[3]));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
__device__ __forceinline__ u32 pk(float lo, float hi) {
	u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 f2bf(float f) {
	unsigned short r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float s2_hi(float gp, float al, float be, float st, float r1) {
	const float x = mul(add(gp, 1.0f), add(0.0f, 0.0f));
	return fma_(al, st, mul(be, mul(x, r1)));
}
}
extern __shared__ __align__(128) unsigned char tk_smem[];
#define TK_CLUSTER
extern "C" __global__ void TK_CLUSTER __launch_bounds__(TK_NT, 1) tk_tail(const __grid_constant__ Params p) {
	using namespace tk;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;
	__shared__ __align__(8) u64 bar;
	__shared__ u32 s_tag;
	__shared__ float sW[2][4];
	__shared__ float sPre[12];
	__shared__ int sLW[16];
	__shared__ float sRr[8];
	unsigned char* sU = tk_smem;
	float* sRed = reinterpret_cast<float*>(tk_smem + TK_OFF_RED);
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	TKT(0);
	if (tid == 0) {
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_u32(&bar)));
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
		u64 pol;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(&bar)), "r"(65536) : "memory");
#pragma unroll
		for (int g = 0; g < 8; ++g)
			asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
									 ::"r"(smem_u32(sU + g * TK_ROWP)), "l"(p.urows + (size_t)(TK_FAKEU ? g : 8 * c + g) * 4096), "r"(8192),
										 "r"(smem_u32(&bar)), "l"(pol) : "memory");
	}
	u32 gv = 0;
	if (warp == 1 && lane < 16)
		sLW[lane] = lane < 8 ? p.lids[lane] : __float_as_int(p.wts[lane - 8]);
	if (tid == 32) gv = ld_rlx32(p.gen);
	float lal[8], lbe[8], lst[8];
	uint4 lgp = make_uint4(0, 0, 0, 0), lgn = make_uint4(0, 0, 0, 0);
	if (tid < 128) {
		lgp = __ldg(reinterpret_cast<const uint4*>(p.gpost) + tid);
		ldwf8(p.ab2 + 8 * tid, lal);
		ldwf8(p.ab2 + 8192 + 8 * tid, lbe);
		if ((tid >> 3) == c) lgn = __ldg(reinterpret_cast<const uint4*>(p.gnext) + tid);
	}
	float oal[2] = {0.f, 0.f}, obe[2] = {0.f, 0.f}, ost[2] = {0.f, 0.f};
	u32 ogp = 0, ogn = 0;
	if (c >= 16 && warp == 4) {
		const int e = 64 * c + 2 * lane;
		ogp = __ldg(reinterpret_cast<const u32*>(p.gpost + e));
		ogn = __ldg(reinterpret_cast<const u32*>(p.gnext + e));
		const float2 a = __ldg(reinterpret_cast<const float2*>(p.ab2 + e)), b = __ldg(reinterpret_cast<const float2*>(p.ab2 + 8192 + e));
		oal[0] = a.x; oal[1] = a.y; obe[0] = b.x; obe[1] = b.y;
	}
	__syncthreads();
	u32 cmb_sk = 0, cmb_jk = 0, cmb_mask = 0;
	{
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const int e = sLW[sl];
			if (e >= 0 && e < 32) cmb_mask |= 1u << e;
		}
		int kk = 0;
#pragma unroll
		for (int sl = 0; sl < 8; ++sl) {
			const int e = sLW[sl];
			if (e >= 0 && e < 32) {
				cmb_sk |= (u32)sl << (4 * kk);
				cmb_jk |= (u32)__popc(cmb_mask & ((1u << e) - 1u)) << (4 * kk);
				++kk;
			}
		}
	}
	const float* cmb_y = p.ybuf;
	const float* cmb_ss = p.ssw;
	int cmb_G = (int)p.G;
	asm volatile("" : "+l"(cmb_y), "+l"(cmb_ss), "+r"(cmb_G), "+r"(cmb_sk), "+r"(cmb_jk), "+r"(cmb_mask));
	if (tid == 32) s_tag = gv + 1u;
	float* sPA = reinterpret_cast<float*>(tk_smem + TK_OFF_P);
	float* sPZ = sPA + 512;
	float* sPS = sPZ + 512;
	if (c < 16 && warp == 5) {
		const int t = 32 * c + lane;
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			if (c < 4 && r == 1) break;
			const int e0 = (c < 4 ? 4096 : r * 4096) + 8 * t;
			float gp[8], al[8], be[8];
			unpack8(__ldg(reinterpret_cast<const uint4*>(p.gpost + e0)), gp);
			ldwf8(p.ab2 + e0, al);
			ldwf8(p.ab2 + 8192 + e0, be);
#pragma unroll
			for (int j = 0; j < 8; ++j) {
				sPA[lane * 16 + r * 8 + j] = al[j];
				sPZ[lane * 16 + r * 8 + j] = mul(be[j], mul(mul(add(gp[j], 1.0f), add(0.0f, 0.0f)), 1.0f));
			}
		}
	}
	TKT(1);
	asm volatile("griddepcontrol.wait;" ::: "memory");
	TKT(2);
	if (c < 16 && warp == 5) {
		const int t = 32 * c + lane;
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			if (c < 4 && r == 1) break;
			const int e0 = (c < 4 ? 4096 : r * 4096) + 8 * t;
#pragma unroll
			for (int h = 0; h < 2; ++h)
				asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(sPS + lane * 16 + r * 8 + 4 * h)),
										 "l"(p.s1 + e0 + 4 * h) : "memory");
		}
		asm volatile("cp.async.commit_group;\n" ::: "memory");
	}
	{
		const int g = lane >> 2, t = lane & 3;
		const int kb = TK_ROT ? ((warp + c) & 15) : warp;
		uint4 xv[8];
		{
			const int col0 = 256 * kb + 8 * lane, G = cmb_G;
			const int lid[8] = {sLW[0], sLW[1], sLW[2], sLW[3], sLW[4], sLW[5], sLW[6], sLW[7]};
			const float wt[8] = {__int_as_float(sLW[8]), __int_as_float(sLW[9]), __int_as_float(sLW[10]), __int_as_float(sLW[11]),
													 __int_as_float(sLW[12]), __int_as_float(sLW[13]), __int_as_float(sLW[14]), __int_as_float(sLW[15])};
			const u32 mask = cmb_mask;
			const int n = __popc(mask);
			float yv[3][8], sp[5];
			const float* ysrc = cmb_y;
			const bool prd = (c % TK_PRB_RD) == 0;
#pragma unroll
			for (int j = 0; j < 3; ++j) {
				if (j < n && prd) {
					const int jr = (int)((cmb_jk >> (4 * j)) & 15u);
					const float4 a = reinterpret_cast<const float4*>(ysrc + jr * 4096 + col0)[0];
					const float4 b = reinterpret_cast<const float4*>(ysrc + jr * 4096 + col0)[1];
					yv[j][0] = a.x; yv[j][1] = a.y; yv[j][2] = a.z; yv[j][3] = a.w; yv[j][4] = b.x; yv[j][5] = b.y; yv[j][6] = b.z; yv[j][7] = b.w;
				} else {
#pragma unroll
					for (int i = 0; i < 8; ++i) yv[j][i] = 0.0f;
				}
			}
#pragma unroll
			for (int k = 0; k < 5; ++k) sp[k] = (prd && warp < n && lane + 32 * k < G) ? cmb_ss[warp * G + lane + 32 * k] : 0.0f;
			float* sSS = reinterpret_cast<float*>(tk_smem + TK_OFF_M + 8192);
			float* sR = sRr;
			if (warp < n) {
				const float v = warp_sum(add(add(add(add(add(0.0f, sp[0]), sp[1]), sp[2]), sp[3]), sp[4]));
				if (lane < 8) {
					const int e = sLW[lane];
					if (e >= 0 && e < 32 && __popc(mask & ((1u << e) - 1u)) == warp)
						sR[lane] = mul(__int_as_float(sLW[8 + lane]), rsqrt_nf(fma_(v, 0.000244140625f, 1e-8f)));
				}
			}
			__syncthreads();
			float acc[8];
#pragma unroll
			for (int i = 0; i < 8; ++i) acc[i] = TK_PRB_NOMATH ? yv[0][i] : 0.0f;
#pragma unroll
			for (int k = 0; k < 8; ++k) {
				if (k < n) {
					const float r = sR[(cmb_sk >> (4 * k)) & 15u];
					if (k < 3) {
#pragma unroll
						for (int i = 0; i < 8; ++i) acc[i] = fma_(r, yv[k < 3 ? k : 0][i], acc[i]);
					} else {
						const int jr = (int)((cmb_jk >> (4 * k)) & 15u);
						const float4 a = reinterpret_cast<const float4*>(p.ybuf + jr * 4096 + col0)[0];
						const float4 b = reinterpret_cast<const float4*>(p.ybuf + jr * 4096 + col0)[1];
						const float y8[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
						for (int i = 0; i < 8; ++i) acc[i] = fma_(r, y8[i], acc[i]);
					}
				}
			}
#pragma unroll
			for (int sl = 0; sl < ((TK_PRB_NOMATH || (TK_CMB2 && TK_RHOIST)) ? 0 : 8); ++sl) {
				const int e = lid[sl];
				if (e >= 0 && e < 32) {
					const int js = __popc(mask & ((1u << e) - 1u));
					const float r = sR[sl];
					float y8[8];
					if (js < 3) {
#pragma unroll
						for (int i = 0; i < 8; ++i) y8[i] = js == 0 ? yv[0][i] : js == 1 ? yv[1][i] : yv[2][i];
					} else {
						const float4 a = reinterpret_cast<const float4*>(p.ybuf + js * 4096 + col0)[0];
						const float4 b = reinterpret_cast<const float4*>(p.ybuf + js * 4096 + col0)[1];
						y8[0] = a.x; y8[1] = a.y; y8[2] = a.z; y8[3] = a.w; y8[4] = b.x; y8[5] = b.y; y8[6] = b.z; y8[7] = b.w;
					}
#pragma unroll
					for (int i = 0; i < 8; ++i) acc[i] = fma_(r, y8[i], acc[i]);
				}
			}
			bf16_t* sM = reinterpret_cast<bf16_t*>(tk_smem + TK_OFF_M);
			*reinterpret_cast<uint4*>(sM + col0) = make_uint4(pk(acc[0], acc[1]), pk(acc[2], acc[3]), pk(acc[4], acc[5]), pk(acc[6], acc[7]));
			__syncwarp();
#pragma unroll
			for (int j = 0; j < 8; ++j) xv[j] = *reinterpret_cast<const uint4*>(sM + 256 * kb + 32 * j + 8 * t);
		}
		if (tid < 128) ldf8(p.s1 + 8 * tid, lst);
		if (c >= 16 && warp == 4) {
			const float2 s = *reinterpret_cast<const float2*>(p.s1 + 64 * c + 2 * lane);
			ost[0] = s.x; ost[1] = s.y;
		}
		{
			u32 ok = 0;
			while (!ok)
				asm volatile("{\n .reg .pred q;\n mbarrier.try_wait.parity.shared::cta.b64 q, [%1], 0;\n selp.u32 %0, 1, 0, q;\n}\n"
										 : "=r"(ok) : "r"(smem_u32(&bar)) : "memory");
		}
		TKT(3);
		const u32 ub = smem_u32(sU) + g * TK_ROWP + 512 * kb + 16 * t;
		float acc[4][4];
#pragma unroll
		for (int q = 0; q < 4; ++q) acc[q][0] = acc[q][1] = acc[q][2] = acc[q][3] = 0.0f;
#pragma unroll
		for (int j = 0; j < 8; ++j) {
			const uint4 u = lds4(ub + 64 * j);
			mma16816(acc[(2 * j) & 3], xv[j].x, xv[j].x, xv[j].y, xv[j].y, u.x, u.y);
			mma16816(acc[(2 * j + 1) & 3], xv[j].z, xv[j].z, xv[j].w, xv[j].w, u.z, u.w);
		}
		if (g == 0) {
			sRed[warp * 8 + 2 * t] = add(add(acc[0][0], acc[1][0]), add(acc[2][0], acc[3][0]));
			sRed[warp * 8 + 2 * t + 1] = add(add(acc[0][1], acc[1][1]), add(acc[2][1], acc[3][1]));
		}
	}
	__syncthreads();
	if (warp == 0) {
		float f = 0.0f;
		if (lane < 8) {
			const float* q = sRed + lane;
#define TK_V(w) q[(w) * 8]
			const float a0 = add(TK_V(0), TK_V(8)), a1 = add(TK_V(1), TK_V(9)), a2 = add(TK_V(2), TK_V(10)),
									a3 = add(TK_V(3), TK_V(11)), a4 = add(TK_V(4), TK_V(12)), a5 = add(TK_V(5), TK_V(13)),
									a6 = add(TK_V(6), TK_V(14)), a7 = add(TK_V(7), TK_V(15));
#undef TK_V
			f = add(add(add(a0, a4), add(a2, a6)), add(add(a1, a5), add(a3, a7)));
		}
		const u32 hb = f2bf(f);
		const u32 hn = __shfl_down_sync(0xFFFFFFFFu, hb, 1);
		if (lane < 8 && (lane & 1) == 0) st64(p.fw + 4 * c + (lane >> 1), ((u64)s_tag << 32) | (u64)((hn << 16) | hb));
	}
	TKT(4);
	if (c < 16 && warp == 5) {
		asm volatile("cp.async.wait_all;\n" ::: "memory");
		__syncwarp();
		const u64 ptag = (u64)s_tag << 32;
		float h[2] = {0.0f, 0.0f};
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			if (c < 4 && r == 1) break;
			float s8[8];
#pragma unroll
			for (int j = 0; j < 8; ++j)
				s8[j] = fma_(sPA[lane * 16 + r * 8 + j], sPS[lane * 16 + r * 8 + j], sPZ[lane * 16 + r * 8 + j]);
			h[r] = sq8(s8);
		}
		if (c < 4) {
			st64(p.pw + 32 * c + lane, ptag | __float_as_uint(h[0]));
		} else {
			const float v = warp_sum(add(h[0], h[1]));
			if (lane == 0) st64(p.pw + 128 + (c - 4), ptag | __float_as_uint(v));
		}
	}
	if (warp >= 5) return;
	const u32 tag = s_tag;
	u32* sFw = reinterpret_cast<u32*>(tk_smem + TK_OFF_P + 6144);
	float* sRt = reinterpret_cast<float*>(sFw + 512);
	if (warp < 4) {
		const u64* fp = p.fw + 128 * warp + 2 * lane;
		u64 a0, a1, b0, b1, rr;
		for (;;) {
			ld_rlx2x64(fp, a0, a1);
			ld_rlx2x64(fp + 64, b0, b1);
			rr = ld_rlx64(p.pw + 32 * warp + lane);
			const bool ok = (u32)(a0 >> 32) == tag && (u32)(a1 >> 32) == tag && (u32)(b0 >> 32) == tag &&
											(u32)(b1 >> 32) == tag && (u32)(rr >> 32) == tag;
			if (TK_BJ || __all_sync(0xFFFFFFFFu, ok)) break;
		}
		*reinterpret_cast<uint2*>(sFw + 128 * warp + 2 * lane) = make_uint2((u32)a0, (u32)a1);
		*reinterpret_cast<uint2*>(sFw + 128 * warp + 64 + 2 * lane) = make_uint2((u32)b0, (u32)b1);
		sRt[32 * warp + lane] = __uint_as_float((u32)rr);
	} else if (lane < 12) {
		u64 w;
		do { w = ld_rlx64(p.pw + 128 + lane); } while (!TK_BJ && (u32)(w >> 32) != tag);
		sPre[lane] = __uint_as_float((u32)w);
	}
	asm volatile("bar.sync 1, 160;" ::: "memory");
	TKT(5);
	if (c == 0 && tid == 0) *p.gen = tag;
	float x[8], rt = 0.0f;
	if (tid < 128) {
		float fv[8], gp[8];
		const uint4 fw4 = *reinterpret_cast<const uint4*>(sFw + 4 * tid);
		unpack8(fw4, fv);
		unpack8(lgp, gp);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[j] = mul(add(gp[j], 1.0f), add(0.0f, fv[j]));
		rt = sRt[tid];
		const float v = warp_sum(sq8(x));
		if (lane == 0) sW[0][warp] = v;
	}
	asm volatile("bar.sync 1, 160;" ::: "memory");
	const float r1 = rsqrt_(add(div_(add(add(sW[0][0], sW[0][2]), add(sW[0][1], sW[0][3])), __uint_as_float(0x46000000u)),
															__uint_as_float(0x322BCC77u)));
	float s[8];
	if (tid < 128) {
#pragma unroll
		for (int j = 0; j < 8; ++j) s[j] = fma_(lal[j], lst[j], mul(lbe[j], mul(x[j], r1)));
		const float v = warp_sum(add(sq8(s), rt));
		if (lane == 0) sW[1][warp] = v;
	}
	asm volatile("bar.sync 1, 160;" ::: "memory");
	float r2;
	{
		const float a0 = add(sW[1][0], sPre[4]), a1 = add(sW[1][1], sPre[5]), a2 = add(sW[1][2], sPre[6]),
								a3 = add(sW[1][3], sPre[7]);
		const float a4 = add(sPre[0], sPre[8]), a5 = add(sPre[1], sPre[9]), a6 = add(sPre[2], sPre[10]),
								a7 = add(sPre[3], sPre[11]);
		const float tot = add(add(add(a0, a4), add(a2, a6)), add(add(a1, a5), add(a3, a7)));
		r2 = rsqrt_(add(div_(tot, __uint_as_float(0x46000000u)), __uint_as_float(0x3727C5ACu)));
		if (r1 != r1) r2 = r1;
	}
	TKT(6);
	if (tid < 128 && (tid >> 3) == c) {
		float gn[8];
		unpack8(lgn, gn);
		reinterpret_cast<float4*>(p.s2 + 8 * tid)[0] = make_float4(s[0], s[1], s[2], s[3]);
		reinterpret_cast<float4*>(p.s2 + 8 * tid)[1] = make_float4(s[4], s[5], s[6], s[7]);
		float h[8];
#pragma unroll
		for (int j = 0; j < 8; ++j) h[j] = mul(mul(s[j], r2), add(gn[j], 1.0f));
		*reinterpret_cast<uint4*>(p.hid + 8 * tid) = make_uint4(pk(h[0], h[1]), pk(h[2], h[3]), pk(h[4], h[5]), pk(h[6], h[7]));
	}
	if (c >= 16 && warp == 4) {
		const float s0 = s2_hi(bf2f(ogp & 0xFFFFu), oal[0], obe[0], ost[0], r1);
		const float s1v = s2_hi(bf2f(ogp >> 16), oal[1], obe[1], ost[1], r1);
		const int e = 64 * c + 2 * lane;
		*reinterpret_cast<float2*>(p.s2 + e) = make_float2(s0, s1v);
		const float h0 = mul(mul(s0, r2), add(bf2f(ogn & 0xFFFFu), 1.0f));
		const float h1 = mul(mul(s1v, r2), add(bf2f(ogn >> 16), 1.0f));
		*reinterpret_cast<u32*>(p.hid + e) = pk(h0, h1);
	}
	TKT(7);
}
""",
	['tk_tail'],
	['-std=c++20', '--expt-relaxed-constexpr', '-DTK_SPLIT=1', '-DTK_LIDS1=2', '-DTK_S1LATE=1', '-DTK_RHOIST=1', '-DTK_CMB2=1'])
_cu_add('ftk', r"""// ftk: nt_route_k with a shorter top-8 selection (booth-algo glue-tag, 2026-11-01; our own code). nt_route_k (booth-algo
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;
struct Params {
	const void* P;
	const float* L;
	const float* bias;
	const bf16_t* gpre;
	int* ids;
	float* wts;
	bf16_t* xout;
	const int* ls;
	int* lids;
	u64 S;
	u64 T;
};
namespace fk {
__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fma_(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float div_(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float ex2(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float rsqrt_(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ void unpack8(uint4 v, float* o) {
	o[0] = bf2f(v.x & 0xFFFFu); o[1] = bf2f(v.x >> 16); o[2] = bf2f(v.y & 0xFFFFu); o[3] = bf2f(v.y >> 16);
	o[4] = bf2f(v.z & 0xFFFFu); o[5] = bf2f(v.z >> 16); o[6] = bf2f(v.w & 0xFFFFu); o[7] = bf2f(v.w >> 16);
}
__device__ __forceinline__ void ld8f(const float* q, float* o) {
	const float4 a = reinterpret_cast<const float4*>(q)[0], b = reinterpret_cast<const float4*>(q)[1];
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ u32 pk(float lo, float hi) {
	u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ float sq16(const float (&x)[16]) {
	float q[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) q[k] = fma_(x[2 * k], x[2 * k], mul(x[2 * k + 1], x[2 * k + 1]));
	return add(add(add(q[0], q[1]), add(q[2], q[3])), add(add(q[4], q[5]), add(q[6], q[7])));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
__device__ __forceinline__ float cross8(const float* red, int lane) {
	float u = red[lane & 7];
#pragma unroll
	for (int o = 4; o > 0; o >>= 1) u = add(u, __shfl_xor_sync(0xFFFFFFFFu, u, o));
	return u;
}
__device__ __forceinline__ u32 key(float f) {
	if (f == 0.0f) f = 0.0f;
	const u32 u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
}
#define FK_CE(a, b) { const bool sw = (K[b] > K[a]) || (K[b] == K[a] && J[b] < J[a]); \
	const u32 tk = sw ? K[b] : K[a]; K[b] = sw ? K[a] : K[b]; K[a] = tk; \
	const int tj = sw ? J[b] : J[a]; J[b] = sw ? J[a] : J[b]; J[a] = tj; \
	const float ts = sw ? Q[b] : Q[a]; Q[b] = sw ? Q[a] : Q[b]; Q[a] = ts; }
template <bool SPLIT, int MINB>
__global__ void __launch_bounds__(288, MINB) ftk_k(const __grid_constant__ Params p) {
	using namespace fk;
	__shared__ float red[8];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int S = (int)p.S, T = (int)p.T;
	if (warp < 8) {
		float g1[16];
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float g[8];
			unpack8(__ldg(reinterpret_cast<const uint4*>(p.gpre + r * 2048 + tid * 8)), g);
#pragma unroll
			for (int j = 0; j < 8; ++j) g1[r * 8 + j] = add(g[j], 1.0f);
		}
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		asm volatile("griddepcontrol.wait;" ::: "memory");
		float x[16];
		if (SPLIT) {
			const bf16_t* pooled = reinterpret_cast<const bf16_t*>(p.P) + (size_t)t * 4096;
#pragma unroll
			for (int r = 0; r < 2; ++r) {
				float q[8];
				unpack8(*reinterpret_cast<const uint4*>(pooled + r * 2048 + tid * 8), q);
#pragma unroll
				for (int j = 0; j < 8; ++j) x[r * 8 + j] = q[j];
			}
		} else {
#pragma unroll
			for (int i = 0; i < 16; ++i) x[i] = 0.0f;
			for (int s = 0; s < S; ++s) {
				const float* b = reinterpret_cast<const float*>(p.P) + ((size_t)s * T + t) * 4608;
#pragma unroll
				for (int r = 0; r < 2; ++r) {
					float q[8];
					ld8f(b + r * 2048 + tid * 8, q);
#pragma unroll
					for (int j = 0; j < 8; ++j) x[r * 8 + j] = add(x[r * 8 + j], q[j]);
				}
			}
		}
		const float v = warp_sum(sq16(x));
		if (lane == 0) red[warp] = v;
		asm volatile("bar.sync 1, 256;" ::: "memory");
		const float rs = rsqrt_(add(div_(cross8(red, lane), __uint_as_float(0x45800000u)), __uint_as_float(0x3727C5ACu)));
#pragma unroll
		for (int i = 0; i < 16; ++i) x[i] = mul(g1[i], mul(rs, x[i]));
#pragma unroll
		for (int r = 0; r < 2; ++r)
			*reinterpret_cast<uint4*>(p.xout + (size_t)t * 4096 + r * 2048 + tid * 8) =
					make_uint4(pk(x[r * 8], x[r * 8 + 1]), pk(x[r * 8 + 2], x[r * 8 + 3]), pk(x[r * 8 + 4], x[r * 8 + 5]),
										 pk(x[r * 8 + 6], x[r * 8 + 7]));
		return;
	}
	float bv[8];
	{
		const float4 a = __ldg(reinterpret_cast<const float4*>(p.bias) + lane * 2);
		const float4 b = __ldg(reinterpret_cast<const float4*>(p.bias) + lane * 2 + 1);
		bv[0] = a.x; bv[1] = a.y; bv[2] = a.z; bv[3] = a.w; bv[4] = b.x; bv[5] = b.y; bv[6] = b.z; bv[7] = b.w;
	}
	const int lsv = __ldg(p.ls);
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	float lg[8];
	if (SPLIT) {
		ld8f(p.L + (size_t)t * 256 + lane * 8, lg);
	} else {
#pragma unroll
		for (int j = 0; j < 8; ++j) lg[j] = 0.0f;
		for (int s = 0; s < S; ++s) {
			const float* b = reinterpret_cast<const float*>(p.P) + ((size_t)s * T + t) * 4608;
			float hi[8], lo[8];
			ld8f(b + 4096 + lane * 8, hi);
			ld8f(b + 4352 + lane * 8, lo);
#pragma unroll
			for (int j = 0; j < 8; ++j) lg[j] = add(lg[j], add(hi[j], lo[j]));
		}
	}
	u32 K[8];
	int J[8];
	float Q[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		Q[j] = div_(1.0f, add(ex2(mul(mul(lg[j], __uint_as_float(0xBE3504F3u)), __uint_as_float(0x3FB8AA3Bu))), 1.0f));
		K[j] = key(add(Q[j], bv[j]));
		J[j] = j;
	}
	FK_CE(0, 1); FK_CE(2, 3); FK_CE(4, 5); FK_CE(6, 7);
	FK_CE(0, 2); FK_CE(1, 3); FK_CE(4, 6); FK_CE(5, 7);
	FK_CE(1, 2); FK_CE(5, 6);
	FK_CE(0, 4); FK_CE(1, 5); FK_CE(2, 6); FK_CE(3, 7);
	FK_CE(2, 4); FK_CE(3, 5);
	FK_CE(1, 2); FK_CE(3, 4); FK_CE(5, 6);
	int myid = 0;
	float myw = 0.0f;
#pragma unroll
	for (int k = 0; k < 8; ++k) {
		const u32 m = __reduce_max_sync(0xFFFFFFFFu, K[0]);
		const u32 win = __reduce_min_sync(0xFFFFFFFFu, K[0] == m ? (u32)(lane * 8 + J[0]) : 0xFFFFFFFFu);
		const int owner = (int)(win >> 3);
		const float w = __shfl_sync(0xFFFFFFFFu, Q[0], owner);
		if (lane == k) { myid = (int)win; myw = w; }
		if (lane == owner) {
#pragma unroll
			for (int j = 0; j < 7; ++j) { K[j] = K[j + 1]; J[j] = J[j + 1]; Q[j] = Q[j + 1]; }
			K[7] = 0u;
		}
	}
	float sum = add(myw, __shfl_xor_sync(0xFFFFFFFFu, myw, 4));
	sum = add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 2));
	sum = add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 1));
	if (lane < 8) {
		p.ids[t * 8 + lane] = myid;
		p.wts[t * 8 + lane] = div_(myw, add(sum, __uint_as_float(0x26901D7Du)));
		const int lid = (myid - lsv + 256) % 256;
		p.lids[t * 8 + lane] = lid < 32 ? lid : -1;
	}
}
template __global__ void ftk_k<true, 1>(const __grid_constant__ Params);
template __global__ void ftk_k<false, 1>(const __grid_constant__ Params);
template __global__ void ftk_k<false, 2>(const __grid_constant__ Params);
""",
	['ftk_k<true, 1>', 'ftk_k<false, 1>', 'ftk_k<false, 2>'],
	['-std=c++20', '--expt-relaxed-constexpr'])
_cu_add('bndc', r"""// bndc: a residual boundary with C CTAs per token in a thread-block cluster (booth-algo glue-tag, 2026-11-01; our own
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;
#define BNDC_DBG 0
struct Params {
	const bf16_t* P;
	const float* sin;
	const float* ab;
	const bf16_t* gpost;
	const bf16_t* gain;
	float* sout;
	bf16_t* hout;
	u64 NU;
	u64* dbg;
};
namespace bc {
__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fma_(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float div_(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float rsqrt_(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ void unpack8(uint4 v, float* o) {
	o[0] = bf2f(v.x & 0xFFFFu); o[1] = bf2f(v.x >> 16); o[2] = bf2f(v.y & 0xFFFFu); o[3] = bf2f(v.y >> 16);
	o[4] = bf2f(v.z & 0xFFFFu); o[5] = bf2f(v.z >> 16); o[6] = bf2f(v.w & 0xFFFFu); o[7] = bf2f(v.w >> 16);
}
__device__ __forceinline__ void ldw8f(const float* q, float* o) {
	const float4 a = __ldg(reinterpret_cast<const float4*>(q)), b = __ldg(reinterpret_cast<const float4*>(q) + 1);
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ld8f(const float* q, float* o) {
	const float4 a = reinterpret_cast<const float4*>(q)[0], b = reinterpret_cast<const float4*>(q)[1];
	o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ float sq16(const float (&x)[16]) {
	float q[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) q[k] = fma_(x[2 * k], x[2 * k], mul(x[2 * k + 1], x[2 * k + 1]));
	return add(add(add(q[0], q[1]), add(q[2], q[3])), add(add(q[4], q[5]), add(q[6], q[7])));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
__device__ __forceinline__ float cross16(const float* red, int lane) {
	float u = red[lane & 15];
#pragma unroll
	for (int o = 8; o > 0; o >>= 1) u = add(u, __shfl_xor_sync(0xFFFFFFFFu, u, o));
	return u;
}
__device__ __forceinline__ u32 pk(float lo, float hi) {
	u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 smem_u32(const void* q) { return (u32)__cvta_generic_to_shared(q); }
__device__ __forceinline__ void put_peer(const float* slot, u32 peer, float v) {
	u32 ra;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(slot)), "r"(peer));
	asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
	asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
}
#define BCT(kk)
template <bool B2, int C>
__global__ void __launch_bounds__(512 / C, 1) bndc_k(const __grid_constant__ Params p) {
	using namespace bc;
	constexpr int NTC = 512 / C, NWC = NTC / 32;
	__shared__ float red[2][16];
	__shared__ __align__(16) float stg[NWC][256];
	const int i = threadIdx.x, lane = i & 31, wl = i >> 5;
	const int t = blockIdx.x / C;
	u32 k;
	asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(k));
	const int tid = (int)k * NTC + i;
	const int warp = tid >> 5;
	BCT(0);
	float al[16], be[16], st[16];
	uint4 gwp[2], gpp[2];
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		const int e0 = r * 4096 + tid * 8;
		gwp[r] = __ldg(reinterpret_cast<const uint4*>(p.gain + e0));
		if (B2) gpp[r] = __ldg(reinterpret_cast<const uint4*>(p.gpost + e0));
		ld8f(p.sin + (size_t)t * 8192 + e0, st + r * 8);
		ldw8f(p.ab + e0, al + r * 8);
		ldw8f(p.ab + 8192 + e0, be + r * 8);
	}
	BCT(1);
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	BCT(2);
	const int ld = B2 ? (int)p.NU : 8192;
	float x[16];
	{
		const bf16_t* base = p.P + (size_t)t * ld;
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			const int e0 = r * 4096 + tid * 8;
			float q[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			if (!B2 || e0 < ld) unpack8(*reinterpret_cast<const uint4*>(base + e0), q);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = add(0.0f, q[j]);
		}
	}
	if (B2) {
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float q[8];
			unpack8(gpp[r], q);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = mul(add(q[j], 1.0f), x[r * 8 + j]);
		}
	}
	float v = warp_sum(sq16(x));
	if (lane < C) put_peer(&red[0][warp], (u32)lane, v);
	cluster_sync();
	BCT(3);
	const float r1 = rsqrt_(add(div_(cross16(red[0], lane), __uint_as_float(0x46000000u)), __uint_as_float(0x322BCC77u)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
#pragma unroll
		for (int j = 0; j < 8; ++j)
			x[r * 8 + j] = fma_(al[r * 8 + j], st[r * 8 + j], mul(be[r * 8 + j], mul(x[r * 8 + j], r1)));
		float* row = p.sout + (size_t)t * 8192 + r * 4096;
		float* w = stg[wl];
		reinterpret_cast<float4*>(w + lane * 8)[0] = make_float4(x[r * 8], x[r * 8 + 1], x[r * 8 + 2], x[r * 8 + 3]);
		reinterpret_cast<float4*>(w + lane * 8)[1] = make_float4(x[r * 8 + 4], x[r * 8 + 5], x[r * 8 + 6], x[r * 8 + 7]);
		__syncwarp();
		const float4 a = reinterpret_cast<const float4*>(w)[lane], b = reinterpret_cast<const float4*>(w)[32 + lane];
		__syncwarp();
		reinterpret_cast<float4*>(row + warp * 256)[lane] = a;
		reinterpret_cast<float4*>(row + warp * 256)[32 + lane] = b;
	}
	v = warp_sum(sq16(x));
	if (lane < C) put_peer(&red[1][warp], (u32)lane, v);
	cluster_sync();
	BCT(4);
	const float r2 = rsqrt_(add(div_(cross16(red[1], lane), __uint_as_float(0x46000000u)), __uint_as_float(0x3727C5ACu)));
#pragma unroll
	for (int r = 0; r < 2; ++r) {
		float g[8];
		unpack8(gwp[r], g);
#pragma unroll
		for (int j = 0; j < 8; ++j) x[r * 8 + j] = mul(mul(x[r * 8 + j], r2), add(g[j], 1.0f));
		*reinterpret_cast<uint4*>(p.hout + (size_t)t * 8192 + r * 4096 + tid * 8) =
				make_uint4(pk(x[r * 8], x[r * 8 + 1]), pk(x[r * 8 + 2], x[r * 8 + 3]), pk(x[r * 8 + 4], x[r * 8 + 5]),
									 pk(x[r * 8 + 6], x[r * 8 + 7]));
	}
	BCT(5);
}
template __global__ void bndc_k<true, 8>(const __grid_constant__ Params);
""",
	['bndc_k<true, 8>'],
	['-std=c++20', '--expt-relaxed-constexpr', '-DBNDC_SHIP_B2C8'])
_cu_add('gtr2', r"""// gtr2: routing + pre-expert norm for router-first layers with the router's split-K reduction folded in (booth-algo
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short bf16_t;
struct Params {
	const bf16_t* pooled;
	const float* logits;
	const float* bias;
	const bf16_t* gpre;
	int* ids;
	float* wts;
	bf16_t* xout;
	const int* ls;
	int* lids;
	int* pub;
	const int* genp;
};
namespace gr {
__device__ __forceinline__ float mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add(float a, float b) { float r; asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float fma_(float a, float b, float c) {
	float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float div_(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float ex2(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float rsqrt_(float a) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ void unpack8(uint4 v, float* o) {
	o[0] = bf2f(v.x & 0xFFFFu); o[1] = bf2f(v.x >> 16); o[2] = bf2f(v.y & 0xFFFFu); o[3] = bf2f(v.y >> 16);
	o[4] = bf2f(v.z & 0xFFFFu); o[5] = bf2f(v.z >> 16); o[6] = bf2f(v.w & 0xFFFFu); o[7] = bf2f(v.w >> 16);
}
__device__ __forceinline__ float sq16(const float (&x)[16]) {
	float q[8];
#pragma unroll
	for (int k = 0; k < 8; ++k) q[k] = fma_(x[2 * k], x[2 * k], mul(x[2 * k + 1], x[2 * k + 1]));
	return add(add(add(q[0], q[1]), add(q[2], q[3])), add(add(q[4], q[5]), add(q[6], q[7])));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) v = add(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
	return v;
}
__device__ __forceinline__ float cross8(const float* red, int lane) {
	float u = red[lane & 7];
#pragma unroll
	for (int o = 4; o > 0; o >>= 1) u = add(u, __shfl_xor_sync(0xFFFFFFFFu, u, o));
	return u;
}
__device__ __forceinline__ u32 pk(float lo, float hi) {
	u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ u32 key(float f) {
	if (f == 0.0f) f = 0.0f;
	const u32 u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
}
extern "C" __global__ void __launch_bounds__(288, 1) gtr2_route_k(const __grid_constant__ Params p) {
	using namespace gr;
	__shared__ float red[8];
	__shared__ float lgs[256];
	const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	if (warp < 8) {
		float g1[16];
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float g[8];
			unpack8(__ldg(reinterpret_cast<const uint4*>(p.gpre + r * 2048 + tid * 8)), g);
#pragma unroll
			for (int j = 0; j < 8; ++j) g1[r * 8 + j] = add(g[j], 1.0f);
		}
		{
			const int T = gridDim.x;
			float pv[16];
#pragma unroll
			for (int k = 0; k < 16; ++k) pv[k] = __ldcg(p.logits + ((size_t)k * T + t) * 256 + tid);
			float acc = 0.0f;
#pragma unroll
			for (int k = 0; k < 16; ++k) acc = add(acc, pv[k]);
			lgs[tid] = acc;
			asm volatile("bar.arrive 2, 288;" ::: "memory");
		}
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		asm volatile("griddepcontrol.wait;" ::: "memory");
		float x[16];
		const bf16_t* pooled = p.pooled + (size_t)t * 4096;
#pragma unroll
		for (int r = 0; r < 2; ++r) {
			float q[8];
			unpack8(*reinterpret_cast<const uint4*>(pooled + r * 2048 + tid * 8), q);
#pragma unroll
			for (int j = 0; j < 8; ++j) x[r * 8 + j] = q[j];
		}
		float v = warp_sum(sq16(x));
		if (lane == 0) red[warp] = v;
		asm volatile("bar.sync 1, 256;" ::: "memory");
		const float rs = rsqrt_(add(div_(cross8(red, lane), __uint_as_float(0x45800000u)), __uint_as_float(0x3727C5ACu)));
#pragma unroll
		for (int i = 0; i < 16; ++i) x[i] = mul(g1[i], mul(rs, x[i]));
#pragma unroll
		for (int r = 0; r < 2; ++r)
			*reinterpret_cast<uint4*>(p.xout + (size_t)t * 4096 + r * 2048 + tid * 8) =
					make_uint4(pk(x[r * 8], x[r * 8 + 1]), pk(x[r * 8 + 2], x[r * 8 + 3]), pk(x[r * 8 + 4], x[r * 8 + 5]),
										 pk(x[r * 8 + 6], x[r * 8 + 7]));
		return;
	}
	float bv[8];
	{
		const float4 a = __ldg(reinterpret_cast<const float4*>(p.bias) + lane * 2);
		const float4 b = __ldg(reinterpret_cast<const float4*>(p.bias) + lane * 2 + 1);
		bv[0] = a.x; bv[1] = a.y; bv[2] = a.z; bv[3] = a.w; bv[4] = b.x; bv[5] = b.y; bv[6] = b.z; bv[7] = b.w;
	}
	const int lsv = __ldg(p.ls);
	const int gpub = p.pub != nullptr ? *reinterpret_cast<volatile const int*>(p.genp) : 0;
	float lg[8];
	asm volatile("bar.sync 2, 288;" ::: "memory");
#pragma unroll
	for (int i = 0; i < 8; ++i) lg[i] = lgs[lane * 8 + i];
	float sc[8];
	u32 kk[8];
#pragma unroll
	for (int j = 0; j < 8; ++j) {
		sc[j] = div_(1.0f, add(ex2(mul(mul(lg[j], __uint_as_float(0xBE3504F3u)), __uint_as_float(0x3FB8AA3Bu))), 1.0f));
		kk[j] = key(add(sc[j], bv[j]));
	}
	u32 bk = 0;
	int bj = 0;
#pragma unroll
	for (int j = 0; j < 8; ++j) if (kk[j] > bk) { bk = kk[j]; bj = j; }
	int myid = 0;
	float myw = 0.0f;
#pragma unroll
	for (int k = 0; k < 8; ++k) {
		const u32 m = __reduce_max_sync(0xFFFFFFFFu, bk);
		const u32 win = __reduce_min_sync(0xFFFFFFFFu, bk == m ? (u32)(lane * 8 + bj) : 0xFFFFFFFFu);
		const int owner = (int)(win >> 3), jw = (int)(win & 7);
		float w = sc[0];
#pragma unroll
		for (int j = 1; j < 8; ++j) w = jw == j ? sc[j] : w;
		w = __shfl_sync(0xFFFFFFFFu, w, owner);
		if (lane == k) { myid = (int)win; myw = w; }
		if (lane == owner) {
#pragma unroll
			for (int j = 0; j < 8; ++j) if (j == jw) kk[j] = 0u;
			bk = 0; bj = 0;
#pragma unroll
			for (int j = 0; j < 8; ++j) if (kk[j] > bk) { bk = kk[j]; bj = j; }
		}
	}
	float sum = add(myw, __shfl_xor_sync(0xFFFFFFFFu, myw, 4));
	sum = add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 2));
	sum = add(sum, __shfl_xor_sync(0xFFFFFFFFu, sum, 1));
	const float wq = div_(myw, add(sum, __uint_as_float(0x26901D7Du)));
	const int lid = (myid - lsv + 256) % 256;
	if (p.pub != nullptr && lane < 8) {
		const int v = ((gpub & 0xFFFFFF) << 8) | (lid < 32 ? lid + 1 : 0);
		asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" ::"l"(p.pub + t * 8 + lane), "r"(v) : "memory");
	}
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	asm volatile("griddepcontrol.wait;" ::: "memory");
	if (lane < 8) {
		p.ids[t * 8 + lane] = myid;
		p.wts[t * 8 + lane] = wq;
		p.lids[t * 8 + lane] = lid < 32 ? lid : -1;
	}
}
""",
	['gtr2_route_k'],
	['-std=c++20', '--expt-relaxed-constexpr'])


_RO16_PTX = r""".version 8.1
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 smem[];

.visible .entry okc_bfd_ro_b16_t1_s16_n8_red_k0_p8(
	.param .u64 p_out, .param .u64 p_cnt, .param .u32 p_m, .param .u64 p_wp,
	.param .align 64 .b8 p_xmap[128]
)
.maxntid 192, 1, 1
{
	.reg .b32 %tx;
	.reg .b32 %warp;
	.reg .b32 %lane;
	.reg .b32 %cta;
	.reg .b32 %rg;
	.reg .b32 %ks;
	.reg .b32 %tt;
	.reg .b32 %trow;
	.reg .b32 %kb0;
	.reg .b32 %kb1;
	.reg .b32 %nk;
	.reg .b32 %sb;
	.reg .b32 %sraw;
	.reg .b32 %m;
	.reg .b32 %t0;
	.reg .b32 %t1;
	.reg .b32 %target;
	.reg .b32 %v0;
	.reg .b64 %gout;
	.reg .b64 %gcnt;
	.reg .b64 %gwp;
	.reg .b64 %gxm;
	.reg .b64 %a0;
	.reg .b64 %pwa;
	.reg .pred %p0;
	.reg .pred %p1;
	.reg .b32 %pi;
	.reg .b32 %pslot;
	.reg .b32 %pph;
	.reg .b32 %pfull;
	.reg .b32 %pdst;
	.reg .b32 %pc0;
	.reg .pred %pw;
	.reg .pred %pwrap;
	.reg .b32 %hn4;
	.reg .b32 %hper;
	.reg .b32 %hz0;
	.reg .b32 %hz1;
	.reg .b32 %hi;
	.reg .b32 %hv;
	.reg .pred %hp;
	.reg .f32 %fz;
	.reg .b32 %g;
	.reg .b32 %tq;
	.reg .b32 %ci;
	.reg .b32 %cslot;
	.reg .b32 %cph;
	.reg .b32 %cfull;
	.reg .b32 %cbase;
	.reg .b32 %rslot;
	.reg .b32 %dah;
	.reg .b32 %dal;
	.reg .b32 %db;
	.reg .b32 %dh;
	.reg .b64 %da_h;
	.reg .b64 %da_l;
	.reg .b64 %db_;
	.reg .pred %pcw;
	.reg .pred %pcwrap;
	.reg .pred %pacc;
	.reg .pred %prel;
	.reg .f32 %acc0;
	.reg .f32 %acc1;
	.reg .f32 %acc2;
	.reg .f32 %acc3;
	.reg .f32 %acc4;
	.reg .f32 %acc5;
	.reg .f32 %acc6;
	.reg .f32 %acc7;
	.reg .b32 %tb;
	.reg .b32 %tok0;
	.reg .b32 %q4;
	.reg .b32 %sa;
	.reg .b32 %tok;
	.reg .f32 %x0;
	.reg .f32 %x1;
	.reg .f32 %x2;
	.reg .f32 %x3;
	mov.u32 %tx, %tid.x;
	shr.u32 %warp, %tx, 5;
	and.b32 %lane, %tx, 31;
	mov.u32 %cta, %ctaid.x;
	rem.u32 %rg, %cta, 4;
	div.u32 %ks, %cta, 4;
	rem.u32 %tt, %ks, 1;
	div.u32 %ks, %ks, 1;
	mul.lo.u32 %trow, %tt, 16;
	mul.lo.u32 %kb0, %ks, 128;
	div.u32 %kb0, %kb0, 16;
	mad.lo.u32 %kb1, %ks, 128, 128;
	div.u32 %kb1, %kb1, 16;
	sub.u32 %nk, %kb1, %kb0;
	mov.u32 %sraw, smem;
	add.u32 %sb, %sraw, 1023;
	and.b32 %sb, %sb, -1024;
	ld.param.u64 %gout, [p_out];
	cvta.to.global.u64 %gout, %gout;
	ld.param.u64 %gcnt, [p_cnt];
	cvta.to.global.u64 %gcnt, %gcnt;
	ld.param.u64 %gwp, [p_wp];
	cvta.to.global.u64 %gwp, %gwp;
	ld.param.u32 %m, [p_m];
	mov.b64 %gxm, p_xmap;
	cvta.param.u64 %gxm, %gxm;
	setp.ne.u32 %p0, %tx, 0;
	@%p0 bra INIT_DONE;
	mbarrier.init.shared::cta.b64 [%sb+0], 1;
	mbarrier.init.shared::cta.b64 [%sb+64], 128;
	mbarrier.init.shared::cta.b64 [%sb+8], 1;
	mbarrier.init.shared::cta.b64 [%sb+72], 128;
	mbarrier.init.shared::cta.b64 [%sb+16], 1;
	mbarrier.init.shared::cta.b64 [%sb+80], 128;
	mbarrier.init.shared::cta.b64 [%sb+24], 1;
	mbarrier.init.shared::cta.b64 [%sb+88], 128;
	mbarrier.init.shared::cta.b64 [%sb+32], 1;
	mbarrier.init.shared::cta.b64 [%sb+96], 128;
	mbarrier.init.shared::cta.b64 [%sb+40], 1;
	mbarrier.init.shared::cta.b64 [%sb+104], 128;
	mbarrier.init.shared::cta.b64 [%sb+48], 1;
	mbarrier.init.shared::cta.b64 [%sb+112], 128;
	mbarrier.init.shared::cta.b64 [%sb+56], 1;
	mbarrier.init.shared::cta.b64 [%sb+120], 128;
	mbarrier.init.shared::cta.b64 [%sb+128], 1;
	fence.mbarrier_init.release.cluster;
	fence.proxy.async.shared::cta;
INIT_DONE:
	bar.sync 0;
	setp.eq.u32 %p0, %warp, 4;
	@%p0 bra PRODUCER;
	setp.eq.u32 %p0, %warp, 5;
	@%p0 bra HELPER;
	bra.uni CONSUMER;
PRODUCER:
	setp.ne.u32 %p0, %lane, 0;
	@%p0 bra P_OTHERS;
	prefetch.tensormap [%gxm];
	add.u32 %pfull, %sb, 0;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 1024;
	add.u32 %pc0, %kb0, 0;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 8;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 19456;
	add.u32 %pc0, %kb0, 1;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 16;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 37888;
	add.u32 %pc0, %kb0, 2;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 24;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 56320;
	add.u32 %pc0, %kb0, 3;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 32;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 74752;
	add.u32 %pc0, %kb0, 4;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 40;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 93184;
	add.u32 %pc0, %kb0, 5;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 48;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 111616;
	add.u32 %pc0, %kb0, 6;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 56;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	add.u32 %pdst, %sb, 130048;
	add.u32 %pc0, %kb0, 7;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	add.u32 %pfull, %sb, 0;
	add.u32 %t0, %sb, 17408;
	add.u32 %pc0, %kb0, 0;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 8;
	add.u32 %t0, %sb, 35840;
	add.u32 %pc0, %kb0, 1;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 16;
	add.u32 %t0, %sb, 54272;
	add.u32 %pc0, %kb0, 2;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 24;
	add.u32 %t0, %sb, 72704;
	add.u32 %pc0, %kb0, 3;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 32;
	add.u32 %t0, %sb, 91136;
	add.u32 %pc0, %kb0, 4;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 40;
	add.u32 %t0, %sb, 109568;
	add.u32 %pc0, %kb0, 5;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 48;
	add.u32 %t0, %sb, 128000;
	add.u32 %pc0, %kb0, 6;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 56;
	add.u32 %t0, %sb, 146432;
	add.u32 %pc0, %kb0, 7;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	mov.u32 %pi, 8;
	mov.u32 %pslot, 0;
	mov.u32 %pph, 0;
P_LOOP:
	setp.ge.u32 %p0, %pi, %nk;
	@%p0 bra P_END;
	mad.lo.u32 %pfull, %pslot, 8, %sb;
P_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 %pw, [%pfull+64], %pph;
	@!%pw bra P_WAIT;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 18432;
	mad.lo.u32 %pdst, %pslot, 18432, %sb;
	add.u32 %pdst, %pdst, 1024;
	add.u32 %pc0, %kb0, %pi;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	shl.b32 %pc0, %pc0, 6;
	add.u32 %t0, %pdst, 16384;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pi, %pi, 1;
	add.u32 %pslot, %pslot, 1;
	setp.eq.u32 %pwrap, %pslot, 8;
	@%pwrap mov.u32 %pslot, 0;
	@%pwrap xor.b32 %pph, %pph, 1;
	bra.uni P_LOOP;
P_END:
	ret;
P_OTHERS:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	ret;
HELPER:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	mov.f32 %fz, 0f00000000;
	setp.ne.u32 %hp, %lane, 0;
	@%hp bra H_NOCNT;
	ld.relaxed.gpu.global.u32 %hv, [%gcnt];
	div.u32 %target, %hv, 64;
	mad.lo.u32 %target, %target, 64, 64;
H_NOCNT:
	shl.b32 %hn4, %m, 6;
	add.u32 %hper, %hn4, 63;
	div.u32 %hper, %hper, 64;
	mul.lo.u32 %hz0, %cta, %hper;
	add.u32 %hz1, %hz0, %hper;
	min.u32 %hz1, %hz1, %hn4;
	add.u32 %hi, %hz0, %lane;
H_ZLOOP:
	setp.ge.u32 %hp, %hi, %hz1;
	@%hp bra H_ZDONE;
	mul.wide.u32 %a0, %hi, 16;
	add.u64 %a0, %gout, %a0;
	st.global.v4.f32 [%a0], {%fz, %fz, %fz, %fz};
	add.u32 %hi, %hi, 32;
	bra.uni H_ZLOOP;
H_ZDONE:
	bar.warp.sync 0xffffffff;
	setp.ne.u32 %hp, %lane, 0;
	@%hp bra H_END;
	fence.acq_rel.gpu;
	red.release.gpu.global.add.u32 [%gcnt], 1;
H_SPIN:
	ld.acquire.gpu.global.u32 %hv, [%gcnt];
	sub.u32 %hv, %hv, %target;
	setp.lt.s32 %hp, %hv, 0;
	@%hp nanosleep.u32 64;
	@%hp bra H_SPIN;
	mbarrier.arrive.shared::cta.b64 _, [%sb+128];
H_END:
	ret;
CONSUMER:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	mov.f32 %acc0, 0f00000000;
	mov.f32 %acc1, 0f00000000;
	mov.f32 %acc2, 0f00000000;
	mov.f32 %acc3, 0f00000000;
	mov.f32 %acc4, 0f00000000;
	mov.f32 %acc5, 0f00000000;
	mov.f32 %acc6, 0f00000000;
	mov.f32 %acc7, 0f00000000;
	shr.u32 %g, %lane, 2;
	and.b32 %tq, %lane, 3;
	setp.eq.u32 %pacc, %lane, %lane;
	mov.u32 %dh, 1073741888;
	mov.u32 %ci, 0;
	mov.u32 %cslot, 0;
	mov.u32 %cph, 0;
	mov.u32 %rslot, 0;
	setp.eq.u32 %prel, 0, 1;
C_LOOP:
	setp.ge.u32 %p0, %ci, %nk;
	@%p0 bra C_DONE;
	mad.lo.u32 %cfull, %cslot, 8, %sb;
C_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull], %cph;
	@!%pcw bra C_WAIT;
	mad.lo.u32 %cbase, %cslot, 18432, %sb;
	add.u32 %cbase, %cbase, 1024;
	add.u32 %t0, %cbase, 0;
	shr.u32 %dah, %t0, 4;
	and.b32 %dah, %dah, 0x3FFF;
	or.b32 %dah, %dah, 0x10000;
	add.u32 %t0, %cbase, 8192;
	shr.u32 %dal, %t0, 4;
	and.b32 %dal, %dal, 0x3FFF;
	or.b32 %dal, %dal, 0x10000;
	add.u32 %t0, %cbase, 16384;
	shr.u32 %db, %t0, 4;
	and.b32 %db, %db, 0x3FFF;
	or.b32 %db, %db, 0x10000;
	wgmma.fence.sync.aligned;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 1;
	@%prel fence.proxy.async.shared::cta;
	@%prel mbarrier.arrive.shared::cta.b64 _, [%rslot+64];
	mov.u32 %rslot, %cfull;
	setp.eq.u32 %prel, 0, 0;
	add.u32 %ci, %ci, 1;
	add.u32 %cslot, %cslot, 1;
	setp.eq.u32 %pcwrap, %cslot, 8;
	@%pcwrap mov.u32 %cslot, 0;
	@%pcwrap xor.b32 %cph, %cph, 1;
	bra.uni C_LOOP;
C_DONE:
	wgmma.wait_group.sync.aligned 0;
	bar.sync 1, 128;
	shl.b32 %t0, %warp, 4;
	add.u32 %t0, %t0, %g;
	mul.lo.u32 %t1, %tq, 136;
	add.u32 %t0, %t0, %t1;
	shl.b32 %t0, %t0, 2;
	add.u32 %tb, %sb, %t0;
	st.shared.f32 [%tb+1024], %acc0;
	st.shared.f32 [%tb+1296], %acc1;
	st.shared.f32 [%tb+1056], %acc2;
	st.shared.f32 [%tb+1328], %acc3;
	st.shared.f32 [%tb+3200], %acc4;
	st.shared.f32 [%tb+3472], %acc5;
	st.shared.f32 [%tb+3232], %acc6;
	st.shared.f32 [%tb+3504], %acc7;
	fence.proxy.async.shared::cta;
	bar.sync 1, 128;
	shr.u32 %tok0, %tx, 4;
	and.b32 %q4, %tx, 15;
	mul.lo.u32 %sa, %tok0, 68;
	shl.b32 %t0, %q4, 2;
	add.u32 %sa, %sa, %t0;
	shl.b32 %sa, %sa, 2;
	add.u32 %sa, %sa, %sb;
	add.u32 %t0, %tok0, %trow;
	shl.b32 %t0, %t0, 8;
	shl.b32 %t1, %rg, 6;
	add.u32 %t0, %t0, %t1;
	shl.b32 %t1, %q4, 2;
	add.u32 %t0, %t0, %t1;
	mul.wide.u32 %a0, %t0, 4;
	add.u64 %a0, %gout, %a0;
	LZ: mbarrier.try_wait.parity.shared::cta.b64 %p0, [%sb+128], 0;
	@!%p0 bra LZ;
	add.u32 %tok, %tok0, 0;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+1024];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+0], {%x0, %x1, %x2, %x3};
	add.u32 %tok, %tok0, 8;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+3200];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+8192], {%x0, %x1, %x2, %x3};
	ret;
}
"""
_RO32_PTX = r""".version 8.1
.target sm_90a
.address_size 64

.extern .shared .align 1024 .b8 smem[];

.visible .entry okc_bfd_ro_b32_t1_s16_n8_red_k0_p4(
	.param .u64 p_out, .param .u64 p_cnt, .param .u32 p_m, .param .u64 p_wp,
	.param .align 64 .b8 p_xmap[128]
)
.maxntid 192, 1, 1
{
	.reg .b32 %tx;
	.reg .b32 %warp;
	.reg .b32 %lane;
	.reg .b32 %cta;
	.reg .b32 %rg;
	.reg .b32 %ks;
	.reg .b32 %tt;
	.reg .b32 %trow;
	.reg .b32 %kb0;
	.reg .b32 %kb1;
	.reg .b32 %nk;
	.reg .b32 %sb;
	.reg .b32 %sraw;
	.reg .b32 %m;
	.reg .b32 %t0;
	.reg .b32 %t1;
	.reg .b32 %target;
	.reg .b32 %v0;
	.reg .b64 %gout;
	.reg .b64 %gcnt;
	.reg .b64 %gwp;
	.reg .b64 %gxm;
	.reg .b64 %a0;
	.reg .b64 %pwa;
	.reg .pred %p0;
	.reg .pred %p1;
	.reg .b32 %pi;
	.reg .b32 %pslot;
	.reg .b32 %pph;
	.reg .b32 %pfull;
	.reg .b32 %pdst;
	.reg .b32 %pc0;
	.reg .pred %pw;
	.reg .pred %pwrap;
	.reg .b32 %hn4;
	.reg .b32 %hper;
	.reg .b32 %hz0;
	.reg .b32 %hz1;
	.reg .b32 %hi;
	.reg .b32 %hv;
	.reg .pred %hp;
	.reg .f32 %fz;
	.reg .b32 %g;
	.reg .b32 %tq;
	.reg .b32 %ci;
	.reg .b32 %cslot;
	.reg .b32 %cph;
	.reg .b32 %cfull;
	.reg .b32 %cbase;
	.reg .b32 %rslot;
	.reg .b32 %dah;
	.reg .b32 %dal;
	.reg .b32 %db;
	.reg .b32 %dh;
	.reg .b64 %da_h;
	.reg .b64 %da_l;
	.reg .b64 %db_;
	.reg .pred %pcw;
	.reg .pred %pcwrap;
	.reg .pred %pacc;
	.reg .pred %prel;
	.reg .f32 %acc0;
	.reg .f32 %acc1;
	.reg .f32 %acc2;
	.reg .f32 %acc3;
	.reg .f32 %acc4;
	.reg .f32 %acc5;
	.reg .f32 %acc6;
	.reg .f32 %acc7;
	.reg .f32 %acc8;
	.reg .f32 %acc9;
	.reg .f32 %acc10;
	.reg .f32 %acc11;
	.reg .f32 %acc12;
	.reg .f32 %acc13;
	.reg .f32 %acc14;
	.reg .f32 %acc15;
	.reg .b32 %tb;
	.reg .b32 %tok0;
	.reg .b32 %q4;
	.reg .b32 %sa;
	.reg .b32 %tok;
	.reg .f32 %x0;
	.reg .f32 %x1;
	.reg .f32 %x2;
	.reg .f32 %x3;
	mov.u32 %tx, %tid.x;
	shr.u32 %warp, %tx, 5;
	and.b32 %lane, %tx, 31;
	mov.u32 %cta, %ctaid.x;
	rem.u32 %rg, %cta, 4;
	div.u32 %ks, %cta, 4;
	rem.u32 %tt, %ks, 1;
	div.u32 %ks, %ks, 1;
	mul.lo.u32 %trow, %tt, 32;
	mul.lo.u32 %kb0, %ks, 128;
	div.u32 %kb0, %kb0, 16;
	mad.lo.u32 %kb1, %ks, 128, 128;
	div.u32 %kb1, %kb1, 16;
	sub.u32 %nk, %kb1, %kb0;
	mov.u32 %sraw, smem;
	add.u32 %sb, %sraw, 1023;
	and.b32 %sb, %sb, -1024;
	ld.param.u64 %gout, [p_out];
	cvta.to.global.u64 %gout, %gout;
	ld.param.u64 %gcnt, [p_cnt];
	cvta.to.global.u64 %gcnt, %gcnt;
	ld.param.u64 %gwp, [p_wp];
	cvta.to.global.u64 %gwp, %gwp;
	ld.param.u32 %m, [p_m];
	mov.b64 %gxm, p_xmap;
	cvta.param.u64 %gxm, %gxm;
	setp.ne.u32 %p0, %tx, 0;
	@%p0 bra INIT_DONE;
	mbarrier.init.shared::cta.b64 [%sb+0], 1;
	mbarrier.init.shared::cta.b64 [%sb+64], 128;
	mbarrier.init.shared::cta.b64 [%sb+8], 1;
	mbarrier.init.shared::cta.b64 [%sb+72], 128;
	mbarrier.init.shared::cta.b64 [%sb+16], 1;
	mbarrier.init.shared::cta.b64 [%sb+80], 128;
	mbarrier.init.shared::cta.b64 [%sb+24], 1;
	mbarrier.init.shared::cta.b64 [%sb+88], 128;
	mbarrier.init.shared::cta.b64 [%sb+32], 1;
	mbarrier.init.shared::cta.b64 [%sb+96], 128;
	mbarrier.init.shared::cta.b64 [%sb+40], 1;
	mbarrier.init.shared::cta.b64 [%sb+104], 128;
	mbarrier.init.shared::cta.b64 [%sb+48], 1;
	mbarrier.init.shared::cta.b64 [%sb+112], 128;
	mbarrier.init.shared::cta.b64 [%sb+56], 1;
	mbarrier.init.shared::cta.b64 [%sb+120], 128;
	mbarrier.init.shared::cta.b64 [%sb+128], 1;
	fence.mbarrier_init.release.cluster;
	fence.proxy.async.shared::cta;
INIT_DONE:
	bar.sync 0;
	setp.eq.u32 %p0, %warp, 4;
	@%p0 bra PRODUCER;
	setp.eq.u32 %p0, %warp, 5;
	@%p0 bra HELPER;
	bra.uni CONSUMER;
PRODUCER:
	setp.ne.u32 %p0, %lane, 0;
	@%p0 bra P_OTHERS;
	prefetch.tensormap [%gxm];
	add.u32 %pfull, %sb, 0;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 20480;
	add.u32 %pdst, %sb, 1024;
	add.u32 %pc0, %kb0, 0;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 8;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 20480;
	add.u32 %pdst, %sb, 21504;
	add.u32 %pc0, %kb0, 1;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 16;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 20480;
	add.u32 %pdst, %sb, 41984;
	add.u32 %pc0, %kb0, 2;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	add.u32 %pfull, %sb, 24;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 20480;
	add.u32 %pdst, %sb, 62464;
	add.u32 %pc0, %kb0, 3;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	add.u32 %pfull, %sb, 0;
	add.u32 %t0, %sb, 17408;
	add.u32 %pc0, %kb0, 0;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 8;
	add.u32 %t0, %sb, 37888;
	add.u32 %pc0, %kb0, 1;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 16;
	add.u32 %t0, %sb, 58368;
	add.u32 %pc0, %kb0, 2;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pfull, %sb, 24;
	add.u32 %t0, %sb, 78848;
	add.u32 %pc0, %kb0, 3;
	shl.b32 %pc0, %pc0, 6;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	mov.u32 %pi, 4;
	mov.u32 %pslot, 4;
	mov.u32 %pph, 1;
P_LOOP:
	setp.ge.u32 %p0, %pi, %nk;
	@%p0 bra P_END;
	mad.lo.u32 %pfull, %pslot, 8, %sb;
P_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 %pw, [%pfull+64], %pph;
	@!%pw bra P_WAIT;
	mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], 20480;
	mad.lo.u32 %pdst, %pslot, 20480, %sb;
	add.u32 %pdst, %pdst, 1024;
	add.u32 %pc0, %kb0, %pi;
	mad.lo.u32 %t1, %rg, 128, %pc0;
	mul.wide.u32 %pwa, %t1, 16384;
	add.u64 %pwa, %gwp, %pwa;
	cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%pwa], 16384, [%pfull];
	shl.b32 %pc0, %pc0, 6;
	add.u32 %t0, %pdst, 16384;
	cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%t0], [%gxm, {%pc0, %trow}], [%pfull];
	add.u32 %pi, %pi, 1;
	add.u32 %pslot, %pslot, 1;
	setp.eq.u32 %pwrap, %pslot, 8;
	@%pwrap mov.u32 %pslot, 0;
	@%pwrap xor.b32 %pph, %pph, 1;
	bra.uni P_LOOP;
P_END:
	ret;
P_OTHERS:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	ret;
HELPER:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	mov.f32 %fz, 0f00000000;
	setp.ne.u32 %hp, %lane, 0;
	@%hp bra H_NOCNT;
	ld.relaxed.gpu.global.u32 %hv, [%gcnt];
	div.u32 %target, %hv, 64;
	mad.lo.u32 %target, %target, 64, 64;
H_NOCNT:
	shl.b32 %hn4, %m, 6;
	add.u32 %hper, %hn4, 63;
	div.u32 %hper, %hper, 64;
	mul.lo.u32 %hz0, %cta, %hper;
	add.u32 %hz1, %hz0, %hper;
	min.u32 %hz1, %hz1, %hn4;
	add.u32 %hi, %hz0, %lane;
H_ZLOOP:
	setp.ge.u32 %hp, %hi, %hz1;
	@%hp bra H_ZDONE;
	mul.wide.u32 %a0, %hi, 16;
	add.u64 %a0, %gout, %a0;
	st.global.v4.f32 [%a0], {%fz, %fz, %fz, %fz};
	add.u32 %hi, %hi, 32;
	bra.uni H_ZLOOP;
H_ZDONE:
	bar.warp.sync 0xffffffff;
	setp.ne.u32 %hp, %lane, 0;
	@%hp bra H_END;
	fence.acq_rel.gpu;
	red.release.gpu.global.add.u32 [%gcnt], 1;
H_SPIN:
	ld.acquire.gpu.global.u32 %hv, [%gcnt];
	sub.u32 %hv, %hv, %target;
	setp.lt.s32 %hp, %hv, 0;
	@%hp nanosleep.u32 64;
	@%hp bra H_SPIN;
	mbarrier.arrive.shared::cta.b64 _, [%sb+128];
H_END:
	ret;
CONSUMER:
	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	mov.f32 %acc0, 0f00000000;
	mov.f32 %acc1, 0f00000000;
	mov.f32 %acc2, 0f00000000;
	mov.f32 %acc3, 0f00000000;
	mov.f32 %acc4, 0f00000000;
	mov.f32 %acc5, 0f00000000;
	mov.f32 %acc6, 0f00000000;
	mov.f32 %acc7, 0f00000000;
	mov.f32 %acc8, 0f00000000;
	mov.f32 %acc9, 0f00000000;
	mov.f32 %acc10, 0f00000000;
	mov.f32 %acc11, 0f00000000;
	mov.f32 %acc12, 0f00000000;
	mov.f32 %acc13, 0f00000000;
	mov.f32 %acc14, 0f00000000;
	mov.f32 %acc15, 0f00000000;
	shr.u32 %g, %lane, 2;
	and.b32 %tq, %lane, 3;
	setp.eq.u32 %pacc, %lane, %lane;
	mov.u32 %dh, 1073741888;
	mov.u32 %ci, 0;
	mov.u32 %cslot, 0;
	mov.u32 %cph, 0;
	mov.u32 %rslot, 0;
	setp.eq.u32 %prel, 0, 1;
C_LOOP:
	setp.ge.u32 %p0, %ci, %nk;
	@%p0 bra C_DONE;
	mad.lo.u32 %cfull, %cslot, 8, %sb;
C_WAIT:
	mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull], %cph;
	@!%pcw bra C_WAIT;
	mad.lo.u32 %cbase, %cslot, 20480, %sb;
	add.u32 %cbase, %cbase, 1024;
	add.u32 %t0, %cbase, 0;
	shr.u32 %dah, %t0, 4;
	and.b32 %dah, %dah, 0x3FFF;
	or.b32 %dah, %dah, 0x10000;
	add.u32 %t0, %cbase, 8192;
	shr.u32 %dal, %t0, 4;
	and.b32 %dal, %dal, 0x3FFF;
	or.b32 %dal, %dal, 0x10000;
	add.u32 %t0, %cbase, 16384;
	shr.u32 %db, %t0, 4;
	and.b32 %db, %db, 0x3FFF;
	or.b32 %db, %db, 0x10000;
	wgmma.fence.sync.aligned;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	add.u32 %dah, %dah, 2;
	add.u32 %dal, %dal, 2;
	add.u32 %db, %db, 2;
	mov.b64 %da_h, {%dah, %dh};
	mov.b64 %da_l, {%dal, %dh};
	mov.b64 %db_, {%db, %dh};
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_h, %db_, %pacc, 1, 1, 0, 0;
	wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%acc0, %acc1, %acc2, %acc3, %acc4, %acc5, %acc6, %acc7, %acc8, %acc9, %acc10, %acc11, %acc12, %acc13, %acc14, %acc15}, %da_l, %db_, %pacc, 1, 1, 0, 0;
	wgmma.commit_group.sync.aligned;
	wgmma.wait_group.sync.aligned 1;
	@%prel fence.proxy.async.shared::cta;
	@%prel mbarrier.arrive.shared::cta.b64 _, [%rslot+64];
	mov.u32 %rslot, %cfull;
	setp.eq.u32 %prel, 0, 0;
	add.u32 %ci, %ci, 1;
	add.u32 %cslot, %cslot, 1;
	setp.eq.u32 %pcwrap, %cslot, 8;
	@%pcwrap mov.u32 %cslot, 0;
	@%pcwrap xor.b32 %cph, %cph, 1;
	bra.uni C_LOOP;
C_DONE:
	wgmma.wait_group.sync.aligned 0;
	bar.sync 1, 128;
	shl.b32 %t0, %warp, 4;
	add.u32 %t0, %t0, %g;
	mul.lo.u32 %t1, %tq, 136;
	add.u32 %t0, %t0, %t1;
	shl.b32 %t0, %t0, 2;
	add.u32 %tb, %sb, %t0;
	st.shared.f32 [%tb+1024], %acc0;
	st.shared.f32 [%tb+1296], %acc1;
	st.shared.f32 [%tb+1056], %acc2;
	st.shared.f32 [%tb+1328], %acc3;
	st.shared.f32 [%tb+3200], %acc4;
	st.shared.f32 [%tb+3472], %acc5;
	st.shared.f32 [%tb+3232], %acc6;
	st.shared.f32 [%tb+3504], %acc7;
	st.shared.f32 [%tb+5376], %acc8;
	st.shared.f32 [%tb+5648], %acc9;
	st.shared.f32 [%tb+5408], %acc10;
	st.shared.f32 [%tb+5680], %acc11;
	st.shared.f32 [%tb+7552], %acc12;
	st.shared.f32 [%tb+7824], %acc13;
	st.shared.f32 [%tb+7584], %acc14;
	st.shared.f32 [%tb+7856], %acc15;
	fence.proxy.async.shared::cta;
	bar.sync 1, 128;
	shr.u32 %tok0, %tx, 4;
	and.b32 %q4, %tx, 15;
	mul.lo.u32 %sa, %tok0, 68;
	shl.b32 %t0, %q4, 2;
	add.u32 %sa, %sa, %t0;
	shl.b32 %sa, %sa, 2;
	add.u32 %sa, %sa, %sb;
	add.u32 %t0, %tok0, %trow;
	shl.b32 %t0, %t0, 8;
	shl.b32 %t1, %rg, 6;
	add.u32 %t0, %t0, %t1;
	shl.b32 %t1, %q4, 2;
	add.u32 %t0, %t0, %t1;
	mul.wide.u32 %a0, %t0, 4;
	add.u64 %a0, %gout, %a0;
	LZ: mbarrier.try_wait.parity.shared::cta.b64 %p0, [%sb+128], 0;
	@!%p0 bra LZ;
	add.u32 %tok, %tok0, 0;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+1024];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+0], {%x0, %x1, %x2, %x3};
	add.u32 %tok, %tok0, 8;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+3200];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+8192], {%x0, %x1, %x2, %x3};
	add.u32 %tok, %tok0, 16;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+5376];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+16384], {%x0, %x1, %x2, %x3};
	add.u32 %tok, %tok0, 24;
	add.u32 %tok, %tok, %trow;
	setp.lt.u32 %p1, %tok, %m;
	@%p1 ld.shared.v4.f32 {%x0, %x1, %x2, %x3}, [%sa+7552];
	@%p1 red.relaxed.gpu.global.add.v4.f32 [%a0+24576], {%x0, %x1, %x2, %x3};
	ret;
}
"""
# ---- stack8 dense part (booth-algo dense, 2026-11-03): the bf16_proj kernels as CUDA built at run time by nvcc
# (torch.utils.cpp_extension.load, through _cu_add): device code derived from github.com/vjeux/okc-2026 @ f35a41e
# (muse_decode_layer.py, the bf16_proj CUDA), Copyright vjeux, Apache-2.0, with our edits in CUDA / inline PTX.
_BF16P_FLAGS = ['-std=c++20', '--expt-relaxed-constexpr', '-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__', '-D__CUDA_NO_BFLOAT16_CONVERSIONS__', '-D__CUDA_NO_HALF2_OPERATORS__']
_cu_add('bfp', r"""// bf16_proj sk2 kernel (decode-layer dense projections, m <= 32), device code.
// Derived from github.com/vjeux/okc-2026 @ f35a41e (muse_decode_layer.py, the bf16_proj CUDA), Copyright vjeux,
// licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
// Changes to vjeux's code (booth-algo, 2026-11-03): host code removed (launchers in Python), only sk2 and its helpers
// kept; in vjeux's sk2 griddepcontrol.launch_dependents moves into the main griddepcontrol.wait's asm statement (every
// thread, programmatic launches only) and its old place keeps an empty asm statement; same outputs as vjeux's kernel.
#if !defined(__CUDACC_RTC__)
#include <cuda.h>
#else
typedef struct CUtensorMap_st { alignas(128) unsigned long long opaque[16]; } CUtensorMap;
#endif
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
	uint32_t d;
	asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
	return d;
}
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
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
	uint32_t ok = 0;
	do {
		asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
								 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
	} while (!ok);
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
	asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
							 :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el()) : "memory");
}
extern __shared__ __align__(128) unsigned char smem_raw[];
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DIAG 0
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
					bool PK, bool FUSE>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
					 const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
					 const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
					 unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ Wsr, float* __restrict__ outr,
					 float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
	const int dgv = SK2_DIAG ? dg : 0;
	auto gtime = []() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
	const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
	const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
	unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
	const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
	if (trace && threadIdx.x == 0) tr[0] = t_start;
	constexpr int NW = NWR * WSK;
	constexpr int NC = NW * 32;
	constexpr int R = NWR * NT * 8;
	constexpr int UPS = WSK * UPW;
	constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
	constexpr int WBY = NW * UPW * NT * TU;
	constexpr int XT = TOKR * 128;
	constexpr int XBY = UPS * XT;
	constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
	constexpr int TOKS = 16 * MT;
	constexpr int RP = R + ((40 - (R % 32)) % 32);
	constexpr int CP = R + 1;
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
	const uint32_t sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const uint32_t bars = sbase + NSTAGE * SST;
	const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
	constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
	static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
	float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
	constexpr int CSZ = (TOKS * CP + 3) & ~3;
	float* peer = corr + NESC * CSZ;
	int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
	const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
	const int Mb = PK ? M : TOKR;
	const uint32_t XU = (uint32_t)Mb * 128u;
	const uint32_t XBYr = UPS * XU;
	float* red = reinterpret_cast<float*>(gbase);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
	const int tst = K / (UPS * 64);
	const int gs0 = (crank * tst) / CL;
	const int nst = ((crank + 1) * tst) / CL - gs0;
	const uint8_t* wsrc = Ws + (size_t)cta * WBY;
	const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
	constexpr int NSTR = FUSE ? 4 : 0;
	constexpr int WBYR = NW * 2048;
	static_assert(!FUSE || (COMP && CL == 1 && UPW == 1 && UPS == 8 && WBYR <= WBY), "sk2 fused: pooler-like config only");
	const int rt = cta >> 2, rq = cta & 3;
	const uint8_t* wsr = FUSE ? Wsr + (size_t)rt * WBYR : nullptr;
	const int nstt = nst + NSTR;
	const int P = (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;
	if (tid == 0) {
		asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
		mbar_init(full0, 1);
		if constexpr (CL == 1)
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
		for (int st = 0; st < P; ++st) {
			mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
			bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
		}
		if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
		if (!(dgv & 4))
			for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
		if (COMP) {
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
	__syncthreads();
	if (pdl) asm volatile("griddepcontrol.wait;\n\tgriddepcontrol.launch_dependents;" ::: "memory");
	if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (warp == NW) {
		if (lane == 0) {
			for (int st = P; st < nstt; ++st) {
				const int slot = st % NSTAGE;
				if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
				if (trace) tr[16 + 3 * st] = gtime();
				const uint32_t s0 = sbase + slot * SST;
				if (!FUSE || st < nst) {
					mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
					bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
					if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
				} else {
					const int gsr = rq * NSTR + (st - nst);
					mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
					bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
					tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * UPS);
				}
			}
		}
		__syncwarp();
		if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
		return;
	}
	if (warp >= NW + 1) {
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
				if (FUSE && st >= nst) {
					SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
					__syncwarp();
					if (lane == 0) mbar_arrive(empty0 + 8 * slot);
					continue;
				}
				const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
				SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
				if ((st % NESC) != ew) {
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
		if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();
		const uint32_t s0 = sbase + slot * SST;
		if (dgv & 2) { __syncwarp(); if (lane == 0) mbar_arrive(empty0 + 8 * slot); continue; }
#pragma unroll
		for (int uu = 0; uu < UPW; ++uu) {
			const int ui = wk * UPW + uu;
			const uint32_t xt = s0 + ui * XU;
			const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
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
			if (dgv & 16) {
#pragma unroll
				for (int j = 0; j < 4; ++j)
#pragma unroll
					for (int mt = 0; mt < MT; ++mt) a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = 0x3f803f80u;
			} else {
#pragma unroll
				for (int j = 0; j < 4; ++j)
#pragma unroll
					for (int mt = 0; mt < MT; ++mt)
						ldsm_x4((PK && trow[mt] >= M) ? zrow
												: xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
										a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
			}
			if (UPW == 1 && uu == 0) {
				__syncwarp();
				if (lane == 0) mbar_arrive(empty0 + 8 * slot);
			}
			if constexpr (COMP) {
#pragma unroll
				for (int nt = 0; nt < NT; ++nt) {
					decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
					decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
				}
			}
			if (dgv & 8) {
				const int nh = 0;
#pragma unroll
				for (int j = 0; j < 4; ++j)
#pragma unroll
					for (int nt = 0; nt < NT; ++nt) {
						if (j < nh) mma_bf16(acc[j % NACC][0][nt], a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3], b[nt][2 * j], b[nt][2 * j + 1]);
						else acc[j % NACC][0][nt][0] += __uint_as_float((b[nt][2 * j] ^ b[nt][2 * j + 1]) & a[j][0][0] & 0x007fffffu);
					}
				continue;
			}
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
			__syncwarp();
			if (lane == 0) mbar_arrive(empty0 + 8 * slot);
		}
		if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 2] = gtime();
	}
	if (pdl) asm volatile("" ::: "memory");
	if constexpr (FUSE) {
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
		if constexpr (COMP) mbar_wait(cbar, 0);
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
		named_bar(1, NC);
	}
	if (trace && lane == 0) tr[1 + warp] = gtime();
	if (dgv & 1) {
		if (acc[0][0][0][0] == 1.2345e-30f) out[tid] = cvt_out<OutT>(acc[NACC - 1][0][0][1]);
		return;
	}
	if constexpr (COMP) mbar_wait(cbar, 0);
	if (CL > 1 && crank > 0) {
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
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
		if (trace && tid == 0) tr[15] = gtime();
		return;
	}
	named_bar(1, NC);
	if (trace && tid == 0) tr[9] = gtime();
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
			if (trace && mt == 0 && nt == 0) {
				asm volatile("" :: "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
				if (tid == 0) tr[12] = gtime();
			}
			*reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
			*reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
		}
	if (trace && tid == 0) tr[11] = gtime();
	named_bar(1, NC);
	if (trace && tid == 0) tr[10] = gtime();
	if (trace && tid == 0) tr[13] = gtime();
	if constexpr (CL > 1) {
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
		mbar_wait_cluster(qbar, 0);
	}
	if (trace && tid == 0) tr[14] = gtime();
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
	if (trace && tid == 0) tr[15] = gtime();
	if ((dgv & 32) && dbg != nullptr && tid == 0) {
		unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
		dbg[8192 + 3 * cta] = smid; dbg[8192 + 3 * cta + 1] = t_start; dbg[8192 + 3 * cta + 2] = gtime();
	}
}
""",
	{'k0': 'sk2_kernel<1, 8, 4, 1, 8, 1, 6, true, false, 2, 1, __nv_bfloat16, true, true>', 'k2': 'sk2_kernel<1, 16, 4, 1, 8, 1, 5, true, false, 2, 1, __nv_bfloat16, false, true>', 'k4': 'sk2_kernel<2, 32, 4, 1, 8, 1, 3, true, false, 2, 1, __nv_bfloat16, false, true>', 'k6': 'sk2_kernel<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false, false>', 'k7': 'sk2_kernel<1, 8, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16, true, false>', 'k9': 'sk2_kernel<1, 16, 4, 1, 4, 1, 4, true, false, 2, 1, __nv_bfloat16, false, false>', 'k10': 'sk2_kernel<1, 16, 4, 1, 8, 1, 5, true, false, 2, 1, __nv_bfloat16, true, false>', 'k11': 'sk2_kernel<1, 16, 4, 1, 8, 1, 5, true, false, 2, 1, __nv_bfloat16, false, false>', 'k12': 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, true, false>', 'k13': 'sk2_kernel<2, 32, 2, 2, 2, 2, 5, true, false, 1, 1, __nv_bfloat16, false, false>', 'k14': 'sk2_kernel<1, 8, 1, 2, 2, 4, 3, true, false, 1, 1, __nv_bfloat16, true, false>', 'k16': 'sk2_kernel<1, 16, 3, 1, 4, 2, 5, true, false, 1, 1, __nv_bfloat16, false, false>', 'k18': 'sk2_kernel<2, 32, 3, 1, 4, 2, 4, true, false, 1, 1, __nv_bfloat16, false, false>', 'k19': 'sk2_kernel<1, 8, 3, 1, 4, 2, 6, true, false, 1, 1, __nv_bfloat16, true, false>', 'k20': 'sk2_kernel<1, 8, 1, 1, 8, 1, 6, false, true, 4, 3, float, true, false>', 'k22': 'sk2_kernel<1, 16, 1, 1, 8, 1, 6, false, true, 4, 3, float, false, false>', 'k24': 'sk2_kernel<2, 32, 1, 1, 8, 1, 4, false, true, 4, 3, float, false, false>', 'k25': 'sk2_kernel<1, 8, 1, 1, 8, 2, 4, true, false, 2, 1, __nv_bfloat16, true, false>', 'k27': 'sk2_kernel<1, 16, 4, 1, 4, 1, 5, true, false, 2, 1, __nv_bfloat16, false, false>', 'k29': 'sk2_kernel<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, __nv_bfloat16, false, false>'},
	_BF16P_FLAGS)


def _gqx_push_asm():
  # fork J (booth-algo, 2026-10-29): the gqx push epilogue as PTX text for one inline-asm statement (our own
  # code); accumulators are operands %0..%63, out / M / N %64 / %65 / %66
	import re
	NB, CL, NTH, JM = 16, 3, 128, 6
	RING = 8 * (64 * 128 + 128 * 128)
	RBAR = RING + 16 * 8
	FRAG = RBAR + 16
	def jlo(r):
		return (r * NB) // CL
	def owner(j):
		return max(r for r in range(CL) if j >= jlo(r))
	def owned(r):
		return list(range(jlo(r), jlo(r + 1)))
	def gen_epilogue(acc, P, smem_sym):
		L = []
		e = L.append
		e("mov.u32 %jq0, %tid.x;")
		e("mov.u32 %jq1, %cluster_ctarank;")
		e(f"mov.u32 %jq2, {smem_sym};")
		e("add.s32 %jq3, %jq2, 1023;")
		e("and.b32 %jq4, %jq3, -1024;")
		e(f"add.s32 %jq5, %jq4, {RBAR};")
		e(f"add.s32 %jq6, %jq4, {FRAG};")
		e("shl.b32 %jq7, %jq0, 4;")
		e("add.s32 %jq8, %jq6, %jq7;")
		e("barrier.cluster.wait.aligned;")
		for R in range(CL):
			e(f"setp.ne.s32 %jqp{R}, %jq1, {R};")
			e(f"@%jqp{R} bra $JQ_P{R};")
			for r in range(CL):
				if r != R:
					e(f"mapa.shared::cluster.u32 %jq{10 + r}, %jq8, {r};")
					e(f"mapa.shared::cluster.u32 %jq{13 + r}, %jq5, {r};")
			for j in range(NB):
				r = owner(j)
				if r == R:
					continue
				slot = R if R < r else R - 1
				off = (slot * JM + (j - jlo(r))) * NTH * 16
				a = acc[4 * j:4 * j + 4]
				e(f"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%jq{10 + r}+{off}], "
					f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, [%jq{13 + r}];")
			e("bra.uni $JQ_PD;")
			e(f"$JQ_P{R}:")
		e("$JQ_PD:")
		e("$JQ_W:")
		e("{")
		e(".reg .pred p;")
		e("mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%jq5], 0;")
		e("selp.u32 %jq20, 1, 0, p;")
		e("}")
		e("setp.eq.s32 %jqp5, %jq20, 0;")
		e("@%jqp5 bra $JQ_W;")
		e("and.b32 %jq21, %jq0, 31;")
		e("shr.u32 %jq22, %jq0, 5;")
		e("and.b32 %jq23, %jq22, 3;")
		e("shr.u32 %jq24, %jq21, 3;")
		e("and.b32 %jq25, %jq24, 1;")
		e("and.b32 %jq26, %jq21, 7;")
		e("shl.b32 %jq27, %jq23, 1;")
		e("add.s32 %jq28, %jq27, %jq25;")
		e("xor.b32 %jq29, %jq28, %jq26;")
		e("shl.b32 %jq30, %jq29, 4;")
		e("shl.b32 %jq31, %jq26, 7;")
		e("add.s32 %jq32, %jq4, %jq31;")
		e("add.s32 %jq33, %jq32, %jq30;")
		for R in range(CL):
			e(f"setp.ne.s32 %jqp{6 + R}, %jq1, {R};")
			e(f"@%jqp{6 + R} bra $JQ_S{R};")
			for b, j in enumerate(owned(R)):
				jj = j - jlo(R)
				a = acc[4 * j:4 * j + 4]
				f = [f"%jqf{16 * b + i}" for i in range(16)]
				e(f"ld.shared.v4.f32 {{{f[0]}, {f[1]}, {f[2]}, {f[3]}}}, [%jq8+{(0 * JM + jj) * NTH * 16}];")
				e(f"ld.shared.v4.f32 {{{f[4]}, {f[5]}, {f[6]}, {f[7]}}}, [%jq8+{(1 * JM + jj) * NTH * 16}];")
				for i in range(4):
					e(f"add.f32 {f[8 + i]}, {a[i]}, {f[i]};")
					e(f"add.f32 {f[12 + i]}, {f[8 + i]}, {f[4 + i]};")
				e(f"cvt.rn.bf16x2.f32 %jq{40 + 2 * b}, {f[13]}, {f[12]};")
				e(f"cvt.rn.bf16x2.f32 %jq{41 + 2 * b}, {f[15]}, {f[14]};")
				e(f"stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%jq33+{jj * 1024}], {{%jq{40 + 2 * b}, %jq{41 + 2 * b}}};")
			e("bra.uni $JQ_SD;")
			e(f"$JQ_S{R}:")
		e("$JQ_SD:")
		e(f"bar.sync 1, {NTH};")
		e(f"ld.param.u64 %jqd0, [{P[2]}];")
		e("cvta.to.global.u64 %jqd1, %jqd0;")
		e(f"ld.param.u32 %jq58, [{P[3]}];")
		e(f"ld.param.u32 %jq59, [{P[4]}];")
		e("mov.u32 %jq52, %ctaid.x;")
		e("mul.hi.u32 %jq53, %jq52, 0xAAAAAAAB;")
		e("shr.u32 %jq54, %jq53, 1;")
		e("shl.b32 %jq55, %jq54, 6;")
		e(f"mul.lo.s32 %jq56, %jq1, {8 * jlo(1)};")
		e(f"setp.eq.s32 %jqp9, %jq1, {CL - 1};")
		e(f"selp.u32 %jq57, {8 * 8 * len(owned(CL - 1))}, {8 * 8 * len(owned(0))}, %jqp9;")
		assert all(jlo(r) == r * jlo(1) for r in range(CL)) and len(owned(0)) == len(owned(1))
		for p in range(3):
			q = 60 + 20 * p
			e(f"add.s32 %jq{q}, %jq0, {NTH * p};")
			e(f"setp.lt.u32 %jqp{10 + p}, %jq{q}, %jq57;")
			e(f"shr.u32 %jq{q + 1}, %jq{q}, 3;")
			e(f"and.b32 %jq{q + 2}, %jq{q}, 7;")
			e(f"and.b32 %jq{q + 3}, %jq{q + 1}, 7;")
			e(f"xor.b32 %jq{q + 4}, %jq{q + 2}, %jq{q + 3};")
			e(f"shl.b32 %jq{q + 5}, %jq{q + 1}, 7;")
			e(f"shl.b32 %jq{q + 6}, %jq{q + 4}, 4;")
			e(f"add.s32 %jq{q + 7}, %jq4, %jq{q + 5};")
			e(f"add.s32 %jq{q + 8}, %jq{q + 7}, %jq{q + 6};")
			e(f"@%jqp{10 + p} ld.shared.v4.u32 {{%jq{q + 9}, %jq{q + 10}, %jq{q + 11}, %jq{q + 12}}}, [%jq{q + 8}];")
		for p in range(3):
			q = 60 + 20 * p
			e(f"add.s32 %jq{q + 13}, %jq56, %jq{q + 1};")
			e(f"setp.lt.s32 %jqp{13 + p}, %jq{q + 13}, %jq58;")
			e(f"and.pred %jqp{16 + p}, %jqp{10 + p}, %jqp{13 + p};")
			e(f"mad.lo.s32 %jq{q + 14}, %jq{q + 13}, %jq59, %jq55;")
			e(f"shl.b32 %jq{q + 15}, %jq{q + 2}, 3;")
			e(f"add.s32 %jq{q + 16}, %jq{q + 14}, %jq{q + 15};")
			e(f"mul.wide.u32 %jqd{2 + p}, %jq{q + 16}, 2;")
			e(f"add.s64 %jqd{5 + p}, %jqd1, %jqd{2 + p};")
			e(f"@%jqp{16 + p} st.global.v4.u32 [%jqd{5 + p}], {{%jq{q + 9}, %jq{q + 10}, %jq{q + 11}, %jq{q + 12}}};")
		return L
	def asm_text():
		acc = [f"%{i}" for i in range(64)]
		P = ["P0", "P1", "P2", "P3", "P4", "P5"]
		L = gen_epilogue(acc, P, "smem_raw")
		out = []
		for l in L:
			if l == f"ld.param.u64 %jqd0, [{P[2]}];":
				l = "mov.u64 %jqd0, %64;"
			elif l == f"ld.param.u32 %jq58, [{P[3]}];":
				l = "mov.u32 %jq58, %65;"
			elif l == f"ld.param.u32 %jq59, [{P[4]}];":
				l = "mov.u32 %jq59, %66;"
			assert "ld.param" not in l, l
			out.append(l)
		decl = [".reg .b32 %jq<140>;", ".reg .b64 %jqd<10>;", ".reg .pred %jqp<20>;", ".reg .f32 %jqf<96>;"]
		text = "\n".join(["{"] + decl + out + ["}"])
		text = re.sub(r"%(\d+)", r"@@\1", text).replace("%", "%%")
		return re.sub(r"@@(\d+)", r"%\1", text)
	def cuda_string():
		return "\n".join('"' + l + '\\n"' for l in asm_text().split("\n"))
	return "\n".join("        " + l for l in cuda_string().split("\n"))


_cu_add('pub_gqx', r"""// bf16_proj gqx kernel (decode-layer dense projections, 33 <= m <= 256), device code.
// Derived from github.com/vjeux/okc-2026 @ f35a41e (muse_decode_layer.py, the bf16_proj CUDA), Copyright vjeux,
// licensed under the Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
// Changes to vjeux's code (booth-algo, 2026-11-03): host code removed (launchers in Python), only gqx and its helpers
// kept; options on vjeux's gqx kernel, off in the public instance: PUSH = fork J's push epilogue (partial sums
// st.async'd into the owner rank and summed in vjeux's order, stmatrix.trans staging, unrolled stores, one early
// cluster arrive) and TRIG = d1-tail's launch_dependents after the producer's last stage issue; vjeux's outputs bitwise.
#if !defined(__CUDACC_RTC__)
#include <cuda.h>
#else
typedef struct CUtensorMap_st { alignas(128) unsigned long long opaque[16]; } CUtensorMap;
#endif
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#if defined(__CUDACC_RTC__)
namespace std {
template <bool B, class T = void> struct enable_if {};
template <class T> struct enable_if<true, T> { typedef T type; };
}
#endif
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
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
	asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
	asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
	asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t l2_pol_ef() {
	uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
	uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
	uint64_t d = 0;
	d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
	d |= (uint64_t)1 << 16;
	d |= (uint64_t)(1024 >> 4) << 32;
	d |= (uint64_t)1 << 62;
	return d;
}
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
	asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
							 :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
	tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
	tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == 128>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {
	asm volatile("{\n"
			".reg .pred p;\n"
			"setp.ne.b32 p, %66, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n"
			"}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
			: "l"(da), "l"(db), "r"(1));
}
extern __shared__ __align__(128) unsigned char smem_raw[];
template <int BN, int NWG, int NSTAGE, int CL, bool PUSH = false, bool TRIG = false>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gqx_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
					 __nv_bfloat16* __restrict__ out, int M, int N, int K) {
	constexpr int BM = NWG * 64;
	constexpr int A_BYTES = BM * 128;
	constexpr int B_BYTES = BN * 128;
	constexpr int ST = A_BYTES + B_BYTES;
	constexpr int NACC = BN / 2;
	constexpr int NTH = NWG * 128;
	constexpr int NB = BN / 8;
	constexpr int JM = (NB + CL - 1) / CL;
	static_assert(CL <= NB, "gqx: every rank owns at least one token block");
	static_assert(((NB + CL - 1) / CL) * 8 * BM * 2 <= NSTAGE * ST, "gqx: the BF16 staging tile must fit in the ring");
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
	const uint32_t sbase = (sraw + 1023u) & ~1023u;
	unsigned char* gbase = smem_raw + (sbase - sraw);
	const uint32_t bars = sbase + NSTAGE * ST;
	const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, rbar = bars + 16 * NSTAGE;
	float4* frag = reinterpret_cast<float4*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);
	float* recv = reinterpret_cast<float*>(gbase);
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	uint32_t crank = 0;
	if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
	const int rb = blockIdx.x / CL;
	const int U = K >> 6;
	const int u0 = ((int)crank * U) / CL, u1 = (((int)crank + 1) * U) / CL;
	const int nkb = u1 - u0;
	const int xrows = min(M, BN);
	if (tid == 0) {
		for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
		mbar_init(rbar, 1);
		if constexpr (PUSH) {
			uint32_t cr;
			asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
			mbar_expect_tx(rbar, cr == CL - 1 ? 2 * (NB - (CL - 1) * (NB / CL)) * NTH * 16 : 2 * (NB / CL) * NTH * 16);
		}
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
		asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
		for (int i = 0; i < NSTAGE && i < nkb; ++i) {
			mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
			const int kg = (u0 + i) * 64;
			tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
			tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
		}
	}
	__syncthreads();
	if constexpr (PUSH) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	if (warp == NWG * 4) {
		if (lane == 0) {
			for (int i = NSTAGE; i < nkb; ++i) {
				const int slot = i % NSTAGE;
				mbar_wait(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);
				mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
				const int kg = (u0 + i) * 64;
				tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
				tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
			}
		}
		__syncwarp();
		if constexpr (TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
		if constexpr (PUSH) {
			asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		} else if constexpr (CL > 1) {
			asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
			asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		}
		return;
	}
	const int wg = warp >> 2, t = tid & 127;
	float acc[NACC];
#pragma unroll
	for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
	for (int i = 0; i < nkb; ++i) {
		const int slot = i % NSTAGE;
		mbar_wait(full0 + 8 * slot, (i / NSTAGE) & 1);
		const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
		const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
		for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
		wg_fence();
#pragma unroll
		for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
		wg_commit();
		wg_wait<1>();
#pragma unroll
		for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
		if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
	}
	wg_wait<0>();
#pragma unroll
	for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
	const int g = lane >> 2, t4 = lane & 3;
	if constexpr (PUSH) {
		static_assert(BN == 128 && NWG == 1 && NSTAGE == 8 && CL == 3, "gqx push: written for the qkv_gate config");
		asm volatile(
@GQX_PUSH_ASM@
				:: "f"(acc[0]), "f"(acc[1]), "f"(acc[2]), "f"(acc[3]), "f"(acc[4]), "f"(acc[5]), "f"(acc[6]), "f"(acc[7]), "f"(acc[8]), "f"(acc[9]), "f"(acc[10]), "f"(acc[11]), "f"(acc[12]), "f"(acc[13]), "f"(acc[14]), "f"(acc[15]), "f"(acc[16]), "f"(acc[17]), "f"(acc[18]), "f"(acc[19]), "f"(acc[20]), "f"(acc[21]), "f"(acc[22]), "f"(acc[23]), "f"(acc[24]), "f"(acc[25]), "f"(acc[26]), "f"(acc[27]), "f"(acc[28]), "f"(acc[29]), "f"(acc[30]), "f"(acc[31]), "f"(acc[32]), "f"(acc[33]), "f"(acc[34]), "f"(acc[35]), "f"(acc[36]), "f"(acc[37]), "f"(acc[38]), "f"(acc[39]), "f"(acc[40]), "f"(acc[41]), "f"(acc[42]), "f"(acc[43]), "f"(acc[44]), "f"(acc[45]), "f"(acc[46]), "f"(acc[47]), "f"(acc[48]), "f"(acc[49]), "f"(acc[50]), "f"(acc[51]), "f"(acc[52]), "f"(acc[53]), "f"(acc[54]), "f"(acc[55]), "f"(acc[56]), "f"(acc[57]), "f"(acc[58]), "f"(acc[59]), "f"(acc[60]), "f"(acc[61]), "f"(acc[62]), "f"(acc[63]),
					 "l"(out), "r"(M), "r"(N) : "memory");
	} else if constexpr (CL > 1) {
#pragma unroll
		for (int j = 0; j < NB; ++j) frag[j * NTH + tid] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
		asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
		const uint32_t fl = (uint32_t)__cvta_generic_to_shared(frag);
		__nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
		const int jlo = ((int)crank * NB) / CL, jhi = (((int)crank + 1) * NB) / CL;
		const int rl = wg * 64 + (warp & 3) * 16 + g;
#pragma unroll
		for (int r = 0; r < CL; ++r) {
			if (r != (int)crank) continue;
#pragma unroll
			for (int j = 0; j < NB; ++j) {
				if (j < (r * NB) / CL || j >= ((r + 1) * NB) / CL) continue;
				float4 pv[CL];
#pragma unroll
				for (int r2 = 0; r2 < CL; ++r2) {
					if (r2 == r) continue;
					uint32_t ra;
					asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(fl + (uint32_t)((j * NTH + tid) * 16)), "r"(r2));
					asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
											 : "=f"(pv[r2].x), "=f"(pv[r2].y), "=f"(pv[r2].z), "=f"(pv[r2].w) : "r"(ra) : "memory");
				}
				float v0 = acc[4 * j], v1 = acc[4 * j + 1], v2 = acc[4 * j + 2], v3 = acc[4 * j + 3];
#pragma unroll
				for (int r2 = 0; r2 < CL; ++r2) {
					if (r2 == r) continue;
					v0 += pv[r2].x; v1 += pv[r2].y; v2 += pv[r2].z; v3 += pv[r2].w;
				}
				const int tl = 8 * (j - (r * NB) / CL) + 2 * t4;
				stg[tl * BM + rl] = __float2bfloat16_rn(v0);
				stg[tl * BM + rl + 8] = __float2bfloat16_rn(v2);
				stg[(tl + 1) * BM + rl] = __float2bfloat16_rn(v1);
				stg[(tl + 1) * BM + rl + 8] = __float2bfloat16_rn(v3);
			}
		}
		named_bar(1, NTH);
		{
			constexpr int CH = BM / 8;
			const int nt = 8 * (jhi - jlo);
			for (int idx = tid; idx < nt * CH; idx += NTH) {
				const int tt = idx / CH, c = idx - tt * CH;
				const int tok = 8 * jlo + tt;
				if (tok < M)
					*reinterpret_cast<uint4*>(out + (size_t)tok * N + rb * BM + c * 8) =
							*reinterpret_cast<const uint4*>(stg + tt * BM + c * 8);
			}
		}
		asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
	} else {
	}
}
""".replace('@GQX_PUSH_ASM@', _gqx_push_asm()),
	{'k0': 'gqx_kernel<128, 1, 8, 3>', 'bfd': 'gqx_kernel<128, 1, 8, 3, true, true>'},
	_BF16P_FLAGS)

# ---- stack8 attention modules (booth-algo, 2026-11-03, phase 2b): readable CUDA, built at run time by _cu_add ----
# _ATT7_CU: the public attention of github.com/vjeux/okc-2026 @ f35a41e (muse_attention_decode.py, its CUDA source,
#   Copyright Christopher Chedeau (vjeux), Apache-2.0) as device-only text, comments stripped and the code this build
#   cannot reach removed (PTX-checked), with our source edits behind switches the flags below set: deferred P x V^T
#   in the q_len 8 kernels (OKC_PVDEFERN / OKC_PVDEFER2, booth-algo moe-rw), the flat q_len 1 page-index window
#   (OKC_PTWIN), launch_dependents after the first tile lands / after the wait (OKC_TRIG1) and the k1 / k2 prologue
#   order (OKC_PREKV, from d1-front's WP-KV) (booth-algo wgs-x), and fork J's T = 1 sliding qkv / attention
#   overlap in k2 (OKC_JO, booth-algo dense). Kernels k0..k9 = attn_kernel<L, FLAT, MODE> for
#   L 1 / 8 x MODE 1, 3, 5, 7 and the flat instance (MODE 0).
# _B1N_CU: fork N's batch-1 q_len 8 sliding-window attention n_slw8_v1 (booth-algo muse session, our own code, from
#   its generator slw8_cuda_v28hlt via make_n_cu), with booth-algo dense's launch_dependents at kernel entry.

_ATT7_CU = r"""
// stack8 attention (att7), booth-algo. Derived from the public attention of github.com/vjeux/okc-2026 @ f35a41e
// (muse_attention_decode.py, its CUDA source), Copyright Christopher Chedeau (vjeux), licensed under the Apache
// License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0). Our changes (booth-algo, 2026-11-03): device code
// only (torch host wrapper and C++ launcher removed, OKC_SPEC_ON 0), comments stripped, and the code this build cannot
// reach removed (branches whose condition is a compile-time constant for all ten instantiated kernels, and the
// declarations and macros only they used; checked: the PTX of all ten kernels is byte-identical before and after).
// Source edits, each behind a switch this build sets to 1: OKC_PVDEFERN / OKC_PVDEFER2 (moe-rw: the q_len 8 kernels'
// P x V^T wgmma retired by the next tile, the flat kernel's issued at the top of the next tile), OKC_PTWIN (wgs-x: the
// flat q_len 1 page-index copies end at the page table), OKC_TRIG1 / OKC_PREKV (wgs-x, from kv-k0 / d1-front:
// launch_dependents after the first tile lands or after the wait; the q_len 1 k1 / k2 prologue with the K / V
// gather, small inputs and RoPE table before griddepcontrol.wait and the qkv rows after it by synchronous loads), OKC_JO (dense: fork J's T = 1 sliding qkv / attention overlap in k2, a count wait instead of the qkv wait,
// griddepcontrol.wait before the gate rows); att7 front (dense: the flat q_len 8 partition once in warp 0 before
// sync 1 with its page-table L2 prefetch, the ring mbarriers initialised before sync 1 and the first segment's
// init sync skipped as for q_len 1, seq from the prefix sum, 32-bit partition divides when exact);
// the arithmetic is unchanged. Change lists: moe-rw attn/src/pvdefer.diff, wgs-x attn_tools mk_att7b.py, dce_cu.py.
#if !defined(OKC_SPEC_ON)
#define OKC_SPEC_ON 0
#endif
#if !defined(OKC_PVDEFER2)
#define OKC_PVDEFER2 0
#endif
#if !defined(OKC_PVDEFERN)
#define OKC_PVDEFERN 0
#endif
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#if !defined(OKC_PTWIN)
#define OKC_PTWIN 0
#endif
#if !defined(OKC_TRIG1)
#define OKC_TRIG1 0
#endif
#if !defined(OKC_PREKV)
#define OKC_PREKV 0
#endif
#if defined(__CUDACC_RTC__)
#if !defined(INFINITY)
#define INFINITY __int_as_float(0x7f800000)
#endif
namespace std {
template <class T, T v> struct integral_constant {
	static constexpr T value = v;
	using value_type = T;
	using type = integral_constant;
	constexpr operator value_type() const noexcept { return value; }
};
}
#endif
namespace {
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)
template <int L, bool F>
struct Cfg {
	static constexpr int NT = (L == 1) ? 128 : 256;
	static constexpr bool WS = F;
	static constexpr int NP = WS ? 128 : 0;
	static constexpr int NTX = NT + NP;
	static constexpr int MINB = 2;
	static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
	static constexpr int PREGS = (L == 1) ? 56 : 32;
	static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
																	 ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
	static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
	static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
								"producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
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
	float* ws_acc;
	float* ws_l;
	int* ws_cnt;
	int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
	long long* dbg;
	int cs, ncl;
	int ld_qkv, row_bytes;
	float scale_log2;
	int coop;
	int lp;
	int lrb;
	int off32;
	unsigned ns_magic;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
	return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
	asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
							 ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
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
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
	asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive_inc(uint64_t* bar) {
	asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint4 ld_cg_v4(const void* a) {
	uint4 v;
	asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
	return v;
}
__device__ __forceinline__ uint4 ld_cg_v4_if(const void* a, bool pred) {
	uint4 v = make_uint4(0, 0, 0, 0);
	asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %5, 0;\n@q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n}\n"
							 : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(a), "r"((int)pred));
	return v;
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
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
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
	return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
	return x;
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


#define PROF_TILE
#define PROF_DUMP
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
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
																										 uint64_t desc, int scale_d) {
	asm volatile(
			"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
			"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
			"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
			"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
			"{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
			: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
				"+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
				"+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
				"+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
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
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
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
__device__ __forceinline__ int fdiv_i(int x, int d) {
	const float rd = __fdividef(1.f, __int2float_rn(d));
	int q = __float2int_rz(__int2float_rn(x) * rd);
	const int r = x - q * d;
	q += (r >= d) - (r < 0);
	return q;
}
__device__ __forceinline__ float sigm(float x) {
	return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
	asm volatile("griddepcontrol.wait;" ::: "memory");
}
#if !defined(OKC_JO)
#define OKC_JO 0
#endif
#define OKC_JO_NQ 128
__device__ __forceinline__ unsigned jo_nctas() { return gridDim.x * gridDim.y * gridDim.z; }
__device__ __forceinline__ void jo_clear(unsigned* cnt) {
	asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(cnt + 1) : "memory");
	asm volatile("st.relaxed.gpu.global.u32 [%0], 0;" :: "l"(cnt) : "memory");
}
__device__ __forceinline__ void jo_wait(const Params& p) {
	unsigned* cnt = reinterpret_cast<unsigned*>(p.dbg);
	if (threadIdx.x < 32) {
		__syncwarp();
		for (;;) {
			unsigned v;
			asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
			if (__all_sync(0xffffffffu, v >= OKC_JO_NQ)) break;
			__nanosleep(20);
		}
		if (threadIdx.x == 0 && atomicAdd(cnt + 1, 1u) == jo_nctas() - 1) jo_clear(cnt);
	}
	__syncthreads();
}
__device__ __forceinline__ void pdl_launch_dependents() {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
	if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
	return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
	for (int e0 = 0; e0 < N; e0 += NTH) {
		const int e = e0 + tid;
		if ((N % NTH) == 0 || e < N) f(e);
	}
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
// ExpCast (booth-algo xc 2026-11-04): four E4M3 codes of P from y = 8 log2(P) + 56 + beta (one FFMA per score),
// rounded and saturated to u8 (ptxas fuses cvt.rni.s32 + cvt.pack.sat.u8 into F2IP); -inf scores give code 0
__device__ __forceinline__ uint32_t xc4(float y0, float y1, float y2, float y3) {
	int i0, i1, i2, i3;
	uint32_t t, r;
	asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i0) : "f"(y0));
	asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i1) : "f"(y1));
	asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i2) : "f"(y2));
	asm("cvt.rni.s32.f32 %0, %1;" : "=r"(i3) : "f"(y3));
	asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, 0;" : "=r"(t) : "r"(i3), "r"(i2));
	asm("cvt.pack.sat.u8.s32.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(i1), "r"(i0), "r"(t));
	return r;
}
constexpr float XC_SHIFT = 4.f;                      // P stored as 2^(x + XC_SHIFT): codes 0 .. 120 for x <= 8 - XC_SHIFT
constexpr float XC_B = 56.f - 0.45f + 8.f * XC_SHIFT;  // beta -0.45: zero P-weighted mean error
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
__device__ __forceinline__ int cl_rank(const Params& p) {
	uint32_t r;
	asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(r));
	return (int)r;
}
__device__ __forceinline__ int cl_gid(const Params& p) {
	return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
	asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float4 v;
	asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
	return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
	uint32_t a = smem_u32(local + off_floats), r;
	asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
	float v;
	asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
	return v;
}
template <int L, bool F>
struct Smem {
	uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
	uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
	uint64_t mbar[8];
	uint64_t pbar[4];
	int pgc;
	int dbgn;
	int vidx;
	alignas(128) int pidx[4][80];
	uint64_t full[8];
	uint64_t empty[8];
	uint64_t vtf[2];
	uint64_t vte[2];
	uint64_t qdone;
	int claim[2];
	int nxt[4][2];
	int idx[2 * Cfg<L, F>::STAGES * TILE];
	alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
	alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
	__device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
	__nv_bfloat16 kvst[L * 4 * 64];
	__nv_bfloat16 gst[L * 4 * 64];
	uint8_t kn[L * ROWB];
	uint8_t vn[L * ROWB];
	float cs[L * 32];
	float sn[L * 32];
	float ifreq[32];
	float scl[4];
	long long cloc[L];
	int flag;
	int sense;
	int cum[F ? MAXB + 1 : 1];
	int seg[F ? MAXSEG : 1][3];
	int nseg;
	int fcs, fce;
	int pseg[F ? MAXSEG : 1][3];
	int pnseg, pchunk;
	int dq[F ? 16 : 1][4];
	uint64_t dqf[F ? 16 : 1];
	uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
																					 const int row0, const int bp, float* RB, float* RL) {
	constexpr int NT = Cfg<L, false>::NT;
	const int tid = threadIdx.x;
	bool fin = true;
		const int clu = fdiv_i(blockIdx.x, CS);
		const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
		for (int e = tid; e < RPC * 16; e += NT) {
			const int row = row0 + (e >> 4);
			float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
			const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
			red_v4(acc, a.x, a.y, a.z, a.w);
		}
		for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
		__threadfence();
		__syncthreads();
		if (tid == 0) {
			const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
			S.flag = (old == p.ncl - 1);
		}
		__syncthreads();
		fin = S.flag;
		if (fin) {
			__threadfence();
			for (int e = tid; e < RPC * 16; e += NT) {
				const int row = row0 + (e >> 4);
				constexpr int NCM = 4;
				float4 v[NCM];
#pragma unroll
				for (int c = 0; c < NCM; ++c)
					if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
				float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (int c = 0; c < NCM; ++c) {
					if (c < p.nc) {
						a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
						*reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
					}
				}
				*reinterpret_cast<float4*>(&RB[e * 4]) = a;
			}
			for (int e = tid; e < RPC; e += NT) {
				float a = 0.f;
				for (int c = 0; c < p.nc; ++c) {
					float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
					a += __ldcg(lw);
					*lw = 0.f;
				}
				RL[e] = a;
			}
			if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
			__syncthreads();
		}
	return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
																							 const int n_keys, const int chunk) {
	constexpr int NT = Cfg<L, false>::NT;
	constexpr int STAGES = Cfg<L, false>::STAGES;
	
	const int tid = threadIdx.x;
	const int CS = p.cs, rank = cl_rank(p);
	const int RPC = fdiv_i(L * 16, CS);
	const int pairs = p.Hkv >> 1;
	const int bp = b * pairs + pair;
	float* PB = reinterpret_cast<float*>(S.k);
	float* PL = PB + L * 16 * 64;
	float* RB = PL + 1024;
	float* RL = RB + RPC * 64;
	constexpr int REGION = L * 16 * 64 + 1024;
	cl_sync(p, 1);
	const int row0 = rank * RPC;
	if constexpr (L == 1) {
		const int TOT0 = RPC * 17 * CS;
		const int lcs = 31 - __clz(CS);
#pragma unroll 1
		int TOT = TOT0;
		for (int k0 = 0; k0 < TOT; k0 += 2 * NT) {
			float4 v[2];
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				const int k = k0 + u * NT + tid;
				const int item = k >> lcs, q = k & (CS - 1);
				const int rl = item / 17, slot = item - rl * 17;
				v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
				if (k < TOT) {
					if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
					else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
				}
			}
#pragma unroll
			for (int u = 0; u < 2; ++u) {
				for (int off = 1; off < CS; off <<= 1) {
					v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
					v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
					v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
					v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
				}
				const int k = k0 + u * NT + tid;
				const int item = k >> lcs, q = k & (CS - 1);
				const int rl = item / 17, slot = item - rl * 17;
				if (k < TOT && q == 0) {
					if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
					else RL[rl] = v[u].x;
				}
			}
		}
			} else
	{
	for (int e = tid; e < RPC * 16; e += NT) {
		const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
		const bool lrow = (e & 15) == 0;
		float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
		float la = 0.f;
#pragma unroll 1
		for (int q0 = 0; q0 < CS; q0 += 4) {
			float4 v[4];
			float lv[4];
#pragma unroll
			for (int u = 0; u < 4; ++u) {
				v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
				lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
			}
#pragma unroll
			for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
		}
		*reinterpret_cast<float4*>(&RB[e * 4]) = a;
		if (lrow) RL[e >> 4] = la;
	}
	}
	cl_sync(p, 2);
	bool fin = true;
	if (p.ncl > 1) {
		fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
	}
	if (fin) {
		const float vscale = S.scl[1];
		for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
			const int e = eb + (tid & 31);
			const bool act = e < RPC * 16;
			const int rl = act ? (e >> 4) : 0, c4 = e & 15;
			const int row = row0 + rl;
			const int j = row >> 4, hh = row & 15;
			const float lsum = act ? RL[rl] : 0.f;
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
			float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
			float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
			ss += __shfl_xor_sync(0xffffffffu, ss, 1);
			ss += __shfl_xor_sync(0xffffffffu, ss, 2);
			ss += __shfl_xor_sync(0xffffffffu, ss, 4);
			ss += __shfl_xor_sync(0xffffffffu, ss, 8);
			const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
			const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
			uint2 ov;
			uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
			for (int k = 0; k < 2; ++k) {
				const float2 gt = __bfloat1622float2(g2[k]);
				const float s0 = sigm(gt.x), s1 = sigm(gt.y);
				__nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
				ow[k] = *reinterpret_cast<uint32_t*>(&r2);
			}
			if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
		}
	}
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
	constexpr int NT = Cfg<L, false>::NT;
	constexpr int STAGES = Cfg<L, false>::STAGES;
	
	const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
	for (int e = threadIdx.x; e < RPC * 8; e += NT) {
		const int rl = e >> 3, ch = e & 7;
		const int row = row0 + rl, j = row >> 4, hh = row & 15;
		cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
							 p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
	}
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
																					 const bool act, float (&y)[8], float& lsum) {
	if (p.nc == 1) {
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
	if (p.nc == 8) {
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
	for (int c0 = 0; c0 < p.nc; c0 += 4) {
		float4 xa[4], xb[4];
		float lc[4];
#pragma unroll
		for (int u = 0; u < 4; ++u) {
			const int c = c0 + u;
			xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
			xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
			lc[u] = 0.f;
			if (act && c < p.nc) {
				const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
				xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
				xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
				lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
			}
		}
#pragma unroll
		for (int u = 0; u < 4; ++u) {
			const int c = c0 + u;
			if (act && c < p.nc) {
				y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
				y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
				lsum += lc[u];
				float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
				*reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
			}
		}
	}
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
																		 const int dry) {
	const int tid = threadIdx.x;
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
			graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
			float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
										pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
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
			if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
		}
	}
}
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
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
																				const int start_, const int end_, const int seq_, const int n_keys_,
																				const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
																				const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
	const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
	const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
	constexpr bool ONE = !FLAT && (MODE & 4) != 0;
	const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
	const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
	constexpr int NT = Cfg<L, FLAT>::NT;
	constexpr int STAGES = Cfg<L, FLAT>::STAGES;
	constexpr int IDX_SLOTS = 2 * STAGES;
	constexpr bool WS = Cfg<L, FLAT>::WS;
	const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
	const int g = lane >> 2, tig = lane & 3;
	const int split = first ? 0 : 1;
	const int pairs = p.Hkv >> 1;
	const int bp = b * pairs + pair;
	const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
	if constexpr (WS) {
		constexpr int NP = Cfg<L, FLAT>::NP;
		constexpr int PR = NP / 8;
		constexpr int PK = TILE / PR;
		if (!skip_init_) {
			if (ROLE == 2 && tid == 0) {
				for (int st = 0; st < STAGES; ++st) {
					mbar_init_n(&S.full[st], NP);
					mbar_init_n(&S.empty[st], NT);
				}
				mbar_fence_init();
			}
			__syncthreads();
		}
		if constexpr (ROLE == 1) {
			const int q = tid - NT;
			const int ch = q & 7, r0 = q >> 3;
			const int* ptr = p.page_table + (ix_t)b * p.max_pages;
			const int cache_end = min(end, seq);
			int pg[PK];
			static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
			const bool pfast = p.off32 && p.lp == 0;
			const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
			const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
			constexpr bool TMAPG_ON = (L == 1);
			constexpr int PS = 4, PD = 3;
			int pgb = 0;
			if constexpr (TMAPG_ON) {
					if (q == 0) {
						for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
						mbar_fence_init();
					}
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
			}
			const long long pt_total = (long long)p.B * p.max_pages;
			
			const long long pt_full = pt_total & -4;
			auto fetch_pages = [&](int x) {
				if (q == 0 && x < ntiles) {
					const int slot = (pgb + x) % PS;
					const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
					const long long w0 = e0 & -4;
					{
						const long long wend = (e0 + 64 + 3) & -4;
						const long long w1 = min(pt_full, wend);
						const int bytes = (int)(w1 - w0) * 4;
						if (wend > pt_full && pt_total > pt_full) {
							const int nt = (int)(pt_total - pt_full);
							const uint32_t d = smem_u32(&S.pidx[slot][pt_full - w0]);
							const int* s = p.page_table + pt_full;
							cp_async4(d, s);
							if (nt > 1) cp_async4(d + 4, s + 1);
							if (nt > 2) cp_async4(d + 8, s + 2);
							cp_async_mbar_arrive_inc(&S.pbar[slot]);
						}
						mbar_expect_tx(&S.pbar[slot], bytes);
						if (bytes > 0) bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
					}
				}
			};
			if constexpr (TMAPG_ON) {
				for (int x = 0; x < PD; ++x) fetch_pages(x);
			}
			auto load_pages_t = [&](int x, int* dst) {
				const int slot = (pgb + x) % PS;
				mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
				const int fp = (start + x * TILE) >> p.lp;
				const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
				for (int k = 0; k < PK; ++k) {
					const int pos = start + x * TILE + r0 + PR * k;
					dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
				}
			};
			auto load_pages = [&](int x, int* dst) {
#pragma unroll
				for (int k = 0; k < PK; ++k) {
					const int pos = start + x * TILE + r0 + PR * k;
					dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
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
						if (p.off32) {
							const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
							cp_async16(kb + so, p.k_cache + off, 16);
							cp_async16(vb + so, p.v_cache + off, 16);
						} else
						{
							const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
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
					asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
				} else {
#pragma unroll
					for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
				}
			}
			PROF_DUMP;
				cp_wait<0>();
				__syncthreads();
			return true;
		}
	}
	if constexpr (ROLE != 1) {
	const int prow = tid >> 1, phalf = tid & 1;
	const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
	const int part = tid & 7;
	const int cchunk = tid & 7, crow0 = tid >> 3;
	constexpr int RPP = NT / 8;
	auto issue_kv = [&](int x, bool with_new) {
		const int st = x % STAGES;
		const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
		bool generic = false;
		if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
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
			if (pos < end && pos < seq) {
				if (p.off32) {
					const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
					cp_async16(smem_u32(dk), p.k_cache + off, 16);
					cp_async16(smem_u32(dv), p.v_cache + off, 16);
				} else
				{
					const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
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
			} else {
				*reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
				*reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
			}
		}
		if (L == 8 && generic) fence_proxy_async();
	};
	auto issue_idx = [&](int y) {
		if (phalf == 0 && prow < TILE && y < ntiles) {
			const int pos = start + y * TILE + prow;
			if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
		}
	};
	auto ws_patch = [&](int i, int st) {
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
	int tidL = tid, partL = part;
	constexpr int QPASS = L * 16 / RPP;
	const bool has_new = end > seq;
	constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
	constexpr bool QDIR = L == 8 && !WS;
	constexpr bool IDXF = !WS;
	constexpr bool PREKV = OKC_PREKV && !FLAT && L == 1 && !WS && (MODE == 3 || MODE == 5);
	static_assert(!PREKV || (NT == 128 && IDXF), "PREKV: one q chunk per thread; the IDXF barrier publishes them");
	{
	if constexpr (!WS) {
#pragma unroll
		for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
	}
	if constexpr (PREKV) {
		if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
		else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
		else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
		else if (M_COOP && tidL == 10)
			cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
		else if (tidL == 16)
			asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[0])), "l"(p.cache_loc + b));
	}
	cp_commit();
	;
	if constexpr (PREKV) {
		cp_wait<0>();
		csync<WS, NT>();
	} else {
	if constexpr (OKC_JO && L == 1 && !FLAT && MODE == 5) {
		if (p.dbg) jo_wait(p); else pdl_wait();
	} else {
		pdl_wait();
	}
	if constexpr (OKC_TRIG1 && FLAT && L == 1) pdl_launch_dependents();
	tfor<L * 16 * 8, NT>(tidL, [&](int e) {
		const int rr = e >> 3, ch = e & 7;
		const int j = rr >> 4, hh = rr & 15;
		cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
	});
	if (has_new) {
		tfor<L * 4 * 8, NT>(tidL, [&](int e) {
			const int rr = e >> 3, ch = e & 7;
			const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
			const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
			cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
		});
	}
	;
	if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
	else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
	else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
	else if (!FLAT && M_COOP && tidL == 10)
		cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
	else if (tidL >= 16 && tidL < 16 + L) {
		const int jj = tidL - 16;
		asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
	}
	cp_commit();
	if (split == 0 && (FLAT || !M_CL)) {
		tfor<L * 16, NT>(tidL, [&](int e) {
			const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
			asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
		});
	}
	cp_wait<IDXF ? 1 : 0>();
	csync<WS, NT>();
	}
	;
	if constexpr (!WS) {
		constexpr int PRE = STAGES - 1;
		bool one = false;
		if (ONE && p.off32 && p.lp == 0) {
			one = true;
			const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
			const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
			const int cend = min(end, seq);
#pragma unroll
			for (int k = 0; k < TILE / RPP; ++k) {
				const int r = crow0 + RPP * k;
				const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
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
	if constexpr (PREKV) {
		if (p.rope) {
		tfor<L * 32, NT>(tidL, [&](int e) {
			const int j = e >> 5, i = e & 31;
			const float ang = (float)(seq + j) * S.ifreq[i];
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
		if constexpr (OKC_JO && L == 1 && !FLAT && MODE == 5) {
			if (p.dbg) jo_wait(p); else pdl_wait();
		} else {
			pdl_wait();
		}
		const int rr = tidL >> 3, ch = tidL & 7;
		const bool nkv = has_new && tidL < 32;
		const __nv_bfloat16* row = p.qkv + (ix_t)b * p.ld_qkv;
		const uint4 qv = ld_cg_v4(row + (16 * pair + rr) * 64 + ch * 8);
		const uint4 kv = ld_cg_v4_if(row + ((rr >> 1) == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + (rr & 1)) * 64 + ch * 8, nkv);
		*reinterpret_cast<uint4*>(&S.qst()[rr * 64 + ch * 8]) = qv;
		if (nkv) *reinterpret_cast<uint4*>(&S.kvst[rr * 64 + ch * 8]) = kv;
		if (split == 0 && tidL < 16)
			asm volatile("prefetch.global.L2 [%0];" ::"l"(row + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + tidL) * 64));
	}
	}
	if constexpr (IDXF) {
		cp_wait<STAGES - 1>();
		csync<WS, NT>();
	}
	if constexpr (!PREKV) {
	if (p.rope) {
		tfor<L * 32, NT>(tidL, [&](int e) {
			const int j = e >> 5, i = e & 31;
			const float ang = (float)(seq + j) * S.ifreq[i];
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
			if (p.rope) {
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
		const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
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
		if (p.rope) {
#pragma unroll
			for (int e = 0; e < 4; ++e) {
				const int i = partL * 4 + e;
				const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
				const float a0 = x[2 * e], a1 = x[2 * e + 1];
				x[2 * e] = a0 * c - a1 * sn;
				x[2 * e + 1] = a0 * sn + a1 * c;
			}
		}
		uint4 qw;
		uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
		const float qsc = (L == 8) ? 1.f : sl2;
		const int hk = hh >> 3, gg = hh & 7;
		if constexpr (QDIR) {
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
			const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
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
				if (p.rope && live) {
#pragma unroll
					for (int e = 0; e < 4; ++e) {
						const int i = partL * 4 + e;
						const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
						const float a0 = x[2 * e], a1 = x[2 * e + 1];
						x[2 * e] = a0 * c - a1 * sn;
						x[2 * e + 1] = a0 * sn + a1 * c;
					}
				}
				sc = __fdividef(1.f, kscale);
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
				if (pos >= start && pos < end) {
					const int64_t row = S.cloc[jj];
					uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
					*reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
				}
			}
		}
	}
	csync<WS, NT>();
	if (!WS && has_new) {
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
			}
		}
		if (L == 8) fence_proxy_async();
	}
	constexpr int MT = 1;
	constexpr int NROW = (L == 1) ? 1 : 2;
	const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
	const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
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
	const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
	const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
	if constexpr (L == 1) {
	uint32_t qa[4][2];
	{
		const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
		const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
		const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
		qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
		qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
	}
	for (int i = 0; i < ntiles; ++i) {
		if constexpr (WS) {
			if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
			if constexpr (OKC_TRIG1 && !FLAT && L == 1 && (MODE == 1 || MODE == 3 || MODE == 5)) {
				if (i == 0) pdl_launch_dependents();
			}
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
		}
		const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
		const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
		const int t0 = start + i * TILE;
		const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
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
			if constexpr (ONE) {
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
	pdl_launch_dependents();
	} else {
	uint8_t* V16 = S.kvq;
	uint32_t qa8[2][4];
	if constexpr (!QDIR) {
		const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
		const int r0 = 16 * wsub + g, r1 = r0 + 8;
		const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
		const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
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
	float cr[2] = {0.f, 0.f};
	const float ssc = sl2;
	const float xca = 8.f * ssc;
	
	float lacc[4] = {0.f, 0.f, 0.f, 0.f};
	bool first = true;
		float* oz = &o[0][0][0];
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
		for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
	
	const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
	const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
	const int vr0 = (vw >= 4) ? 1 : 0;
	const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
	const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
	const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
	const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
	const int stj = lane & 7, stm = lane >> 3;
	const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
	constexpr bool STSM_ON = !FLAT;
	uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
	constexpr bool LSYNCN = !WS && !FLAT;
	constexpr bool LSYNC = WS;
	int st_c = tb % STAGES;
	uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
	const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
	const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
	const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
	const uint32_t vsrc0 = smem_u32(S.v);
	uint8_t* vtb_c = S.kvq + hk * 4608;
	const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
	uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
	const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
	const int i_new = seq > start ? (seq - start) / TILE : 0;
	
	uint32_t r_lo = 0x7fffffffu, r_span = 0u;
	if constexpr (WS) {
		const int hi2 = min(end - 1, seq - 1);
		const int a = (lo_all - start + TILE - 1) / TILE;
		const int z = hi2 - (TILE - 1) - start;
		const int bz = z >= 0 ? z / TILE : -1;
		r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
		r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
	}
	
	const int nit = ntiles;
	constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
	for (int jj = 0; jj < nit; ++jj) {
		const int i = jj;
			if constexpr (WS) {
			bool patched;
				mbar_wait_full(&S.full[st_c], ph_c);
				patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
			if (patched || i == 0) csync<WS, NT>();
		} else {
			cp_wait<STAGES - 2>();
			__syncthreads();
		}
		const int st = st_c;
		float s[32];
		if constexpr (FLAT && OKC_PVDEFER2 != 0) {
			if (jj > 0) {
				fence_proxy_async();
				wgsync(wgi);
				{
					wgmma_fence();
					float* odp = &o[0][0][0];
					const uint64_t vdp = vdesc_c ^ vdesc_x;
					wgmma_m64n72k32_e4m3(odp, lacc, pa[0], vdp);
					wgmma_m64n72k32_e4m3(odp, lacc, pa[1], vdp + 2);
					wgmma_commit();
				}
			}
		}
		wgmma_fence();
			const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
			const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
			const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
			const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
			 wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
			wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
		wgmma_commit();
		;
		if constexpr (!WS) {
			if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
			issue_idx(i + 2 * STAGES - 2);
			cp_commit();
		}
		;
		
		uint8_t* vtb = vtb_c;
			if (jj == 0) {
				const int wt = tid & 127;
				*reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
						make_uint2(0x38383838u, 0x38383838u);
			}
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
			if (!LSYNC && !LSYNCN) fence_proxy_async();
			if (LSYNC || LSYNCN) {
		} else wgsync(wgi);
		wgmma_wait<0>();
#pragma unroll
		for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#pragma unroll
			for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
		if constexpr (WS) {
			mbar_arrive(&S.empty[st]);
		}
		const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
		const int t0 = start + i * TILE;
		const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
		if (!interior) {
#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				const int pj = seq + 2 * wsub + hf;
				const int vlo = p.window ? max(start, pj - p.window + 1) : start;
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
		if (!chk) {
			mlo *= ssc;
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
			if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + (8.f - XC_SHIFT) || mhi > cr[1] + (8.f - XC_SHIFT)))) {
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
			constexpr bool PK2 = PCHK;
			if constexpr (PK2) {
				auto pack2 = [&]() {
#pragma unroll
					for (int kk = 0; kk < 2; ++kk) {
						const float* sv = s + 16 * kk;
						const float blo = fmaf(-8.f, dlo, XC_B), bhi = fmaf(-8.f, dhi, XC_B);
						pa[kk][0] = xc4(fmaf(sv[0], xca, blo), fmaf(sv[1], xca, blo), fmaf(sv[4], xca, blo), fmaf(sv[5], xca, blo));
						pa[kk][1] = xc4(fmaf(sv[2], xca, bhi), fmaf(sv[3], xca, bhi), fmaf(sv[6], xca, bhi), fmaf(sv[7], xca, bhi));
						pa[kk][2] = xc4(fmaf(sv[8], xca, blo), fmaf(sv[9], xca, blo), fmaf(sv[12], xca, blo), fmaf(sv[13], xca, blo));
						pa[kk][3] = xc4(fmaf(sv[10], xca, bhi), fmaf(sv[11], xca, bhi), fmaf(sv[14], xca, bhi), fmaf(sv[15], xca, bhi));
					}
				};
				pack2();
				if (chk) {
					constexpr uint32_t PB = 0x07070707u;
					// codes >= 121 (x + XC_SHIFT > 8); saturated u8 codes up to 255 carry their own top bit
					const uint32_t ov = ((pa[0][0] + PB) | pa[0][0] | (pa[0][1] + PB) | pa[0][1] | (pa[0][2] + PB) | pa[0][2] |
															 (pa[0][3] + PB) | pa[0][3] | (pa[1][0] + PB) | pa[1][0] | (pa[1][1] + PB) | pa[1][1] |
															 (pa[1][2] + PB) | pa[1][2] | (pa[1][3] + PB) | pa[1][3]) & 0x80808080u;
					if (__any_sync(0xffffffffu, ov != 0u)) {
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
				if constexpr (!(FLAT && OKC_PVDEFER2 != 0)) {
				if constexpr (LSYNC) {
					fence_proxy_async();
					wgsync(wgi);
				}
				wgmma_fence();
					wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
					wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
				wgmma_commit();
				}
			}
#pragma unroll
			for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
				const float* sv = s + 16 * kk;
				bool rchk = chk;
#pragma unroll 1
				for (;;) {
				{
				const float blo = fmaf(-8.f, dlo, XC_B), bhi = fmaf(-8.f, dhi, XC_B);
				pa[kk][0] = xc4(fmaf(sv[0], xca, blo), fmaf(sv[1], xca, blo), fmaf(sv[4], xca, blo), fmaf(sv[5], xca, blo));
				pa[kk][1] = xc4(fmaf(sv[2], xca, bhi), fmaf(sv[3], xca, bhi), fmaf(sv[6], xca, bhi), fmaf(sv[7], xca, bhi));
				pa[kk][2] = xc4(fmaf(sv[8], xca, blo), fmaf(sv[9], xca, blo), fmaf(sv[12], xca, blo), fmaf(sv[13], xca, blo));
				pa[kk][3] = xc4(fmaf(sv[10], xca, bhi), fmaf(sv[11], xca, bhi), fmaf(sv[14], xca, bhi), fmaf(sv[15], xca, bhi));
				}
				if constexpr (!PCHK) break;
				else {
					if (!rchk) break;
					{
						constexpr uint32_t PB = 0x07070707u;
						const uint32_t ov = ((pa[kk][0] + PB) | pa[kk][0] | (pa[kk][1] + PB) | pa[kk][1] | (pa[kk][2] + PB) | pa[kk][2] |
																 (pa[kk][3] + PB) | pa[kk][3]) & 0x80808080u;
						if (!__any_sync(0xffffffffu, ov != 0u)) break;
						{
							float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
							float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
							hlo = quad_max(hlo) * ssc;
							hhi = quad_max(hhi) * ssc;
							const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
							const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
							if ((kk == 1)) {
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
					float* od = &o[0][0][0];
					if constexpr (LSYNCN) {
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
			
					;
		PROF_TILE;
			if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
			vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
			vdesc_c ^= vdesc_x;
	}
	PROF_DUMP;
	pdl_launch_dependents();
	if constexpr (FLAT && OKC_PVDEFER2 != 0) {
		if (nit > 0) {
			fence_proxy_async();
			wgsync(wgi);
			wgmma_fence();
			float* odp = &o[0][0][0];
			const uint64_t vdp = vdesc_c ^ vdesc_x;
			wgmma_m64n72k32_e4m3(odp, lacc, pa[0], vdp);
			wgmma_m64n72k32_e4m3(odp, lacc, pa[1], vdp + 2);
			wgmma_commit();
		}
	}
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
	m_r[0] = first ? -INFINITY : cr[0];
	m_r[1] = first ? -INFINITY : cr[1];
	l_r[0] = 0.25f * lacc[0];
	l_r[1] = 0.25f * lacc[2];
	}
	bool do_red = true;
	if (L == 1) {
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
	;
	if (do_red) {
#pragma unroll
	for (int r = 0; r < NROW; ++r) {
		const int mt = r >> 1, hf = r & 1;
		const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
		const int hh = hk * 8 + g;
		const float lsum = quad_sum(l_r[r]);
		const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
		float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
		if constexpr (L == 1) {
#pragma unroll
			for (int c = 0; c < 2; ++c)
#pragma unroll
				for (int t4 = 0; t4 < 8; t4 += 4)
					red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
								 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
		} else {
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
	const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
	if (!(mode1 || !mode1)) gpu_fence();
	csync<WS, NT>();
	if ((FLAT && (L == 8)) && M_COOP) {
	} else if (!FLAT && M_COOP) {
		const int split_idx = (int)blockIdx.x;
		int nact = fdiv_i(n_keys + chunk - 1, chunk);
		int R = fdiv_i(L * 16 + nact - 1, nact);
		asm volatile("" : "+r"(nact), "+r"(R));
			if (tid == 0) {
			const int ep = S.sense;
			int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
			const int mine = end - start;
			int old;
			asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
			if (old + mine == n_keys) {
				p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
				p.ws_cnt[24576 + bp] = ep + 1;
			} else {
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
			const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
														 : make_uint4(0, 0, 0, 0);
			float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			float lsum = 0.f;
			sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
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
			if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
	if constexpr (OKC_JO && L == 1 && !FLAT && MODE == 5) {
		if (p.dbg) pdl_wait();
	}
	if (p.nc == 1) {
		fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
	} else
	{
		const int part = tid & 7;
		for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
			const int j = rr >> 4, hh = rr & 15;
			float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
			float lsum = 0.f;
			const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
			sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
			const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
			float ss = 0.f;
#pragma unroll
			for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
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
			*reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
		}
	}
	if (tid == 0) p.ws_cnt[bp] = 0;
	if constexpr (!(OKC_JO && L == 1 && !FLAT && MODE == 5)) {
		if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + 6] = 1;
	}
	}
	}
	 __syncthreads();
	}
	return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
	const int tid = threadIdx.x;
	pdl_wait();
	const int G = gridDim.x * gridDim.y * gridDim.z;
	const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
	int* cnt = p.ws_cnt + 30000;
	csync<WS, NT>();
	if (tid == 0) {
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
		const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
													 : make_uint4(0, 0, 0, 0);
		float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
		float lsum = 0.f;
		sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
		const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
		float ss = 0.f;
#pragma unroll
		for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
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
		if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
	}
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
	constexpr int NT = Cfg<L, FLAT>::NT;
	constexpr int STAGES = Cfg<L, FLAT>::STAGES;
	
	extern __shared__ __align__(1024) uint8_t smem_raw[];
	Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
	const int pair = blockIdx.z;
	if (!FLAT) {
		const int split = blockIdx.x, b = blockIdx.y;
		const int seq_ld = __ldg(p.seq_lens + b);
		constexpr bool SPEC = (MODE & 8) != 0;
		int seq = SPEC ? p.max_pages - L : seq_ld;
		for (;;) {
		const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
		const int n_keys = seq + L - lo;
		int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
		chunk = (chunk + 15) & -16;
		if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
			const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
			chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
		}
		int start = lo + split * chunk;
		int end = min(seq + L, start + chunk);
		if (start >= end) {
			;
			if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
				pdl_wait();
				cluster_stage_gate<L>(p, S, b, pair);
				if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
				cp_commit();
				float* PB = reinterpret_cast<float*>(S.k);
				float* PL = PB + L * 16 * 64;
				for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
				for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
				cp_wait<0>();
				__syncthreads();
				cluster_finish<L>(p, S, b, pair, n_keys, chunk);
			}
			if constexpr (OKC_JO && L == 1 && !FLAT && MODE == 5) {
				if (p.dbg && threadIdx.x == 0) {
					unsigned* cnt = reinterpret_cast<unsigned*>(p.dbg);
					if (atomicAdd(cnt + 1, 1u) == jo_nctas() - 1) jo_clear(cnt);
				}
			}
			return;
		}
		if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
																	chunk, 0, SPEC ? seq_ld : seq))
			return;
		seq = seq_ld;
		}
	}
	if constexpr (FLAT && (L == 8)) {
		if (p.coop && threadIdx.x == 0) {
			cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
			cp_commit();
		}
	}
	
	
	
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
				const int seq = __ldg(p.seq_lens + b);
				const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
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
		if (fpart && p.B > 32) {
			__syncwarp();
			if (threadIdx.x == 0) {
				constexpr int SEGKF = (L == 8) ? 600 : 400;
				const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
				int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
				{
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
			int csf, cef;
			if (Tf * Gf < 4294967296LL) {
				csf = (int)((unsigned)cf * (unsigned)Tf / (unsigned)Gf);
				cef = (int)((unsigned)(cf + 1) * (unsigned)Tf / (unsigned)Gf);
			} else {
				csf = (int)((int64_t)cf * Tf / Gf);
				cef = (int)((int64_t)(cf + 1) * Tf / Gf);
			}
			{
				const int vstart = excl + lane_f * SEGKF;
				const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
				const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
				const int bs = 31 - __clz(ms), be = 31 - __clz(me);
				const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
				csf = min(csf - bs * SEGKF, is);
				cef = min(cef - be * SEGKF, ie);
			}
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
			if (mi != 0u && csf < cef) {
				const int b0 = __ffs(mi) - 1;
				const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
				const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
				const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
				const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
				if (cend > s0) {
					const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
					const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
					const long long l0 = e0 >> 5, l1 = e1 >> 5;
					if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
				}
			}
		}
	}
	__syncthreads();
	const int64_t T0 = S.cum[p.B];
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
			if (p.coop) {
				if constexpr (Cfg<L, FLAT>::WS) {
					if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
				} else {
					flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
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
			const int seq = p.window ? __ldg(p.seq_lens + b) : S.cum[b + 1] - S.cum[b] - L;
			const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
			const int n_keys = seq + L - lo;
			const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
			if (s0 < s1) {
				segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
														0, 0,
														Cfg<L, FLAT>::WS && k == 0);
				tb += (s1 - s0 + TILE - 1) / TILE;
			}
		}
	};
	if constexpr (Cfg<L, FLAT>::WS) {
		if (threadIdx.x >= Cfg<L, FLAT>::NT) {
			asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
			run_segments(std::integral_constant<int, 1>());
		} else {
			asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
			run_segments(std::integral_constant<int, 2>());
			if constexpr (L == 8) {
				if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
			}
		}
	} else {
		run_segments(std::integral_constant<int, 0>());
		if constexpr (FLAT && (L == 8)) {
			if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
		}
	}
}
}
"""

_B1N_CU = r"""
// n_slw8_v1: fork N's batch-1 q_len 8 sliding-window attention (booth-algo muse session, our own code; generator
// slw8_cuda_v28hlt via make_n_cu), launch_dependents at kernel entry (booth-algo dense 2026-11-03); its build switches
// resolved (no griddepcontrol.wait: qkv is read at entry, the kernel launches without PDL) and the empty stamp macros
// removed (wgs-x mk_b1n_cut.py; PTX identical).
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#if defined(__CUDACC_RTC__) && !defined(INFINITY)
#define INFINITY __int_as_float(0x7f800000)
#endif
namespace nslw8 {
constexpr int NT = 256, SPL = 16, KEYS = 128, L = 8, HG = 8, D = 64, WIN = 2048, HQ = 16, HKV = 2, RG = 2;
constexpr int KW = 64, NKW = KW + L, NVW = 80;
constexpr int QOFF = 0, KOFF = HQ * D, VOFF = HQ * D + HKV * D, GOFF = HQ * D + 2 * HKV * D;
constexpr int OWN = 2;
constexpr int ROWB = 272;
constexpr int SLAB = OWN * ROWB;
struct Params {
	const __nv_bfloat16* qkv; const int* seq_lens; const int64_t* cache_loc;
	uint8_t* kc; uint8_t* vc; const int* page_table; const float* k_scale; const float* v_scale;
	const float* inv_freq; __nv_bfloat16* out; float scale_log2; int ld; unsigned long long* dbg;
};
struct __align__(1024) Smem {
	uint8_t q8[64 * D];
	uint8_t k8[2][NKW * D];
	uint8_t v8[2][KW * D];
	uint8_t vh[2][NVW * D * 2];
	float xch[17 * 128];
	float2 rope[L][D / 2];
	uint8_t ostage[SPL * SLAB];
	uint8_t inbox[SPL * SLAB];
	unsigned long long mbar;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t gdesc64(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ uint32_t sw64(int x, int c) { return x * 64 + ((c ^ ((x >> 1) & 3)) << 4); }
__device__ __forceinline__ uint32_t sw128(int x, int c) { return x * 128 + ((c ^ (x & 7)) << 4); }
__device__ __forceinline__ uint64_t gdesc128mn(uint32_t addr) {
	return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ uint32_t e4m3x4(float x0, float x1, float x2, float x3) {
	uint16_t lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t x) {
	uint32_t d;
	asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"((uint16_t)x));
	return d;
}
__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
	uint32_t d;
	asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(lo), "f"(hi));
	return d;
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void sincos_red(float x, float& sn, float& cs) {
	const double xd = (double)x;
	const double kd = rint(xd * 0.63661977236758134);
	const float rr = (float)fma(-kd, 1.5707963267948966, fma(-kd, 6.123233995736766e-17, xd));
	float s0, c0;
	asm("sin.approx.f32 %0, %1;" : "=f"(s0) : "f"(rr));
	asm("cos.approx.f32 %0, %1;" : "=f"(c0) : "f"(rr));
	const int q = ((int)kd) & 3;
	sn = q == 0 ? s0 : q == 1 ? c0 : q == 2 ? -s0 : -c0;
	cs = q == 0 ? c0 : q == 1 ? -s0 : q == 2 ? -c0 : s0;
}
__device__ __forceinline__ float2 bf2f(uint32_t w) {
	return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
}
template <int NQ, int NS>
__device__ __forceinline__ void attend_wg(const uint64_t da, const uint64_t db, const uint64_t dvb, const float sl2,
																					const int lo0, const int j0, const int c2, float* o, float& labs) {
	constexpr int NTQ = NQ / 8;
	float s[NQ / 2];
	if constexpr (NQ == 72) {
		asm volatile("{\n\t.reg .b64 da1, db1;\n\tadd.s64 da1, %36, 2;\n\tadd.s64 db1, %37, 2;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, 0, 1, 1;\n\twgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, da1, db1, 1, 1, 1;\n\twgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;\n\t}\n"
		: "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31]), "+f"(s[32]), "+f"(s[33]), "+f"(s[34]), "+f"(s[35])
		: "l"(da), "l"(db) : "memory");
	} else {
		asm volatile("{\n\t.reg .b64 da1, db1;\n\tadd.s64 da1, %32, 2;\n\tadd.s64 db1, %33, 2;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, 0, 1, 1;\n\twgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da1, db1, 1, 1, 1;\n\twgmma.commit_group.sync.aligned;\n\twgmma.wait_group.sync.aligned 0;\n\t}\n"
		: "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3]), "+f"(s[4]), "+f"(s[5]), "+f"(s[6]), "+f"(s[7]), "+f"(s[8]), "+f"(s[9]), "+f"(s[10]), "+f"(s[11]), "+f"(s[12]), "+f"(s[13]), "+f"(s[14]), "+f"(s[15]), "+f"(s[16]), "+f"(s[17]), "+f"(s[18]), "+f"(s[19]), "+f"(s[20]), "+f"(s[21]), "+f"(s[22]), "+f"(s[23]), "+f"(s[24]), "+f"(s[25]), "+f"(s[26]), "+f"(s[27]), "+f"(s[28]), "+f"(s[29]), "+f"(s[30]), "+f"(s[31])
		: "l"(da), "l"(db) : "memory");
	}
#pragma unroll
	for (int i = 0; i < NTQ; ++i) {
		s[4 * i] = fmaf(s[4 * i + 2], 0.0625f, s[4 * i]);
		s[4 * i + 1] = fmaf(s[4 * i + 3], 0.0625f, s[4 * i + 1]);
	}
	if (lo0 > 0) {
#pragma unroll
		for (int i = 0; i < KW / 8; ++i)
#pragma unroll
			for (int e = 0; e < 2; ++e)
				if (8 * i + c2 + e < lo0) s[4 * i + e] = -INFINITY;
	}
	if constexpr (NQ == 72) {
#pragma unroll
		for (int e = 0; e < 2; ++e)
			if (c2 + e > j0) s[4 * (NTQ - 1) + e] = -INFINITY;
	}
	float m0;
	{
		float a[NTQ];
#pragma unroll
		for (int i = 0; i < NTQ; ++i) a[i] = fmaxf(s[4 * i], s[4 * i + 1]);
#pragma unroll
		for (int w = 1; w < NTQ; w *= 2)
#pragma unroll
			for (int i = 0; i + w < NTQ; i += 2 * w) a[i] = fmaxf(a[i], a[i + w]);
		m0 = a[0];
	}
	m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
	m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
	const float ms0 = m0 == -INFINITY ? 0.f : m0 * sl2;
	uint32_t pa[4 * NS];
	float l0[NTQ];
#pragma unroll
	for (int kk = 0; kk < NS; ++kk) {
#pragma unroll
		for (int i = 2 * kk; i < 2 * kk + 2; ++i) {
			if (i < NTQ) {
				const float p0 = ex2(fmaf(s[4 * i], sl2, -ms0)), p1 = ex2(fmaf(s[4 * i + 1], sl2, -ms0));
				l0[i] = p0 + p1;
				pa[4 * (i >> 1) + 2 * (i & 1)] = pack_f16x2(p0, p1);
			} else {
				pa[4 * (i >> 1) + 2 * (i & 1)] = 0u;
			}
			pa[4 * (i >> 1) + 2 * (i & 1) + 1] = 0u;
		}
		if (kk == 0) { asm volatile("{\n\t.reg .b64 dk;\n\tadd.s64 dk, %36, 0;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dk, 0, 1, 1, 1;\n\t}\n"
			: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
			: "r"(pa[0]), "r"(pa[1]), "r"(pa[2]), "r"(pa[3]), "l"(dvb) : "memory"); }
		else if (kk == 1) { asm volatile("{\n\t.reg .b64 dk;\n\tadd.s64 dk, %36, 128;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dk, 1, 1, 1, 1;\n\t}\n"
			: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
			: "r"(pa[4]), "r"(pa[5]), "r"(pa[6]), "r"(pa[7]), "l"(dvb) : "memory"); }
		else if (kk == 2) { asm volatile("{\n\t.reg .b64 dk;\n\tadd.s64 dk, %36, 256;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dk, 1, 1, 1, 1;\n\t}\n"
			: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
			: "r"(pa[8]), "r"(pa[9]), "r"(pa[10]), "r"(pa[11]), "l"(dvb) : "memory"); }
		else if (kk == 3) { asm volatile("{\n\t.reg .b64 dk;\n\tadd.s64 dk, %36, 384;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dk, 1, 1, 1, 1;\n\t}\n"
			: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
			: "r"(pa[12]), "r"(pa[13]), "r"(pa[14]), "r"(pa[15]), "l"(dvb) : "memory"); }
		else { asm volatile("{\n\t.reg .b64 dk;\n\tadd.s64 dk, %36, 512;\n\twgmma.fence.sync.aligned;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dk, 1, 1, 1, 1;\n\t}\n"
			: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
			: "r"(pa[16]), "r"(pa[17]), "r"(pa[18]), "r"(pa[19]), "l"(dvb) : "memory"); }
	}
	asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#pragma unroll
	for (int w = 1; w < NTQ; w *= 2)
#pragma unroll
		for (int i = 0; i + w < NTQ; i += 2 * w) l0[i] += l0[i + w];
	float t0 = l0[0];
	t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
	t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
	asm volatile("wgmma.wait_group.sync.aligned 0;"
		: "+f"(o[0]), "+f"(o[1]), "+f"(o[2]), "+f"(o[3]), "+f"(o[4]), "+f"(o[5]), "+f"(o[6]), "+f"(o[7]), "+f"(o[8]), "+f"(o[9]), "+f"(o[10]), "+f"(o[11]), "+f"(o[12]), "+f"(o[13]), "+f"(o[14]), "+f"(o[15]), "+f"(o[16]), "+f"(o[17]), "+f"(o[18]), "+f"(o[19]), "+f"(o[20]), "+f"(o[21]), "+f"(o[22]), "+f"(o[23]), "+f"(o[24]), "+f"(o[25]), "+f"(o[26]), "+f"(o[27]), "+f"(o[28]), "+f"(o[29]), "+f"(o[30]), "+f"(o[31])
		:: "memory");
	const float f0 = ex2(fminf(fmaxf(ms0, -100.f), 100.f));
#pragma unroll
	for (int i = 0; i < 8; ++i) { o[4 * i] *= f0; o[4 * i + 1] *= f0; }
	labs = t0 * f0;
}
extern "C" __global__ void __launch_bounds__(NT, 1) n_slw8_v1(const __grid_constant__ Params p) {
	extern __shared__ __align__(1024) uint8_t smraw[];
	Smem& S = *reinterpret_cast<Smem*>(smraw);
	const int tid = threadIdx.x, lane = tid & 31, wg = tid >> 7, wt = tid & 127, ww = wt >> 5;
	const int cl = blockIdx.x >> 4, g = cl >> 1, rg = cl & 1, r = blockIdx.x & 15;
	const bool last = r == SPL - 1;
	const uint32_t mb = smem_u32(&S.mbar);
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	const int seq = __ldg(p.seq_lens);
	if (tid == 0) {
		asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(SPL * SLAB) : "memory");
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}
	const int qx = tid >> 3, qd = (tid & 7) * 8;
	const float ifr = p.inv_freq[tid & 31];
	const bool comb = wg == 1 && ww < 2;
	const int orow = OWN * r + ww, oj = 4 * rg + (orow >> 3), ohh = orow & 7, od = 2 * lane;
	const bool newk = last && wg == 1;
	const int nj = wt >> 4, nd = (wt & 15) * 4;
	uint4 qa;
	uint32_t gate2 = 0;
	uint2 kraw = make_uint2(0, 0), vraw = make_uint2(0, 0);
	long long loc = 0;
	if (newk) loc = p.cache_loc[nj];
	auto load_qkv = [&]() {
		qa = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(4 * rg + (qx >> 3)) * p.ld + QOFF + (g * HG + (qx & 7)) * D + qd);
		if (comb) gate2 = *reinterpret_cast<const uint32_t*>(p.qkv + (size_t)oj * p.ld + GOFF + (g * HG + ohh) * D + od);
		if (newk) {
			kraw = *reinterpret_cast<const uint2*>(p.qkv + (size_t)nj * p.ld + KOFF + g * D + nd);
			vraw = *reinterpret_cast<const uint2*>(p.qkv + (size_t)nj * p.ld + VOFF + g * D + nd);
		}
	};
	load_qkv();
	const float ksc = *p.k_scale, vsc = *p.v_scale;
	__syncthreads();
	asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	const int base = seq - WIN + r * KEYS + KW * wg;
	const int kA = wt >> 2, kB = 32 + (wt >> 2), ch = wt & 3;
	const bool liveA = base + kA >= 0, liveB = base + kB >= 0;
	int rowA = 0, rowB = 0;
	if (liveA) rowA = p.page_table[base + kA];
	if (liveB) rowB = p.page_table[base + kB];
	{
		const size_t oA = ((size_t)rowA * HKV + g) * D + ch * 16, oB = ((size_t)rowB * HKV + g) * D + ch * 16;
		const int nA = liveA ? 16 : 0, nB = liveB ? 16 : 0;
		const uint32_t k8b = smem_u32(S.k8[wg]), v8b = smem_u32(S.v8[wg]) + ch * 16;
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(k8b + sw64(kA, ch)), "l"(p.kc + oA), "r"(nA) : "memory");
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(k8b + sw64(kB, ch)), "l"(p.kc + oB), "r"(nB) : "memory");
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(v8b + kA * D), "l"(p.vc + oA), "r"(nA) : "memory");
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(v8b + kB * D), "l"(p.vc + oB), "r"(nB) : "memory");
		asm volatile("cp.async.commit_group;" ::: "memory");
	}
	{
		float sn, cs;
		sincos_red((float)(seq + (tid >> 5)) * ifr, sn, cs);
		S.rope[tid >> 5][tid & 31] = make_float2(cs, sn);
	}
	if (newk && wt < 64) *reinterpret_cast<uint4*>(S.vh[1] + 9 * 1024 + wt * 16) = make_uint4(0, 0, 0, 0);
	__syncthreads();
	{
		float x[8];
		{
			const uint32_t w[4] = {qa.x, qa.y, qa.z, qa.w};
#pragma unroll
			for (int i = 0; i < 4; ++i) { const float2 f = bf2f(w[i]); x[2 * i] = f.x; x[2 * i + 1] = f.y; }
		}
		float ss = 0.f;
#pragma unroll
		for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
		ss += __shfl_xor_sync(0xffffffffu, ss, 1);
		ss += __shfl_xor_sync(0xffffffffu, ss, 2);
		ss += __shfl_xor_sync(0xffffffffu, ss, 4);
		const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const int qj = 4 * rg + (qx >> 3);
		uint32_t q8w[2], qlw[2];
#pragma unroll
		for (int i = 0; i < 4; i += 2) {
			const float2 cs0 = S.rope[qj][(qd >> 1) + i], cs1 = S.rope[qj][(qd >> 1) + i + 1];
			const float a = x[2 * i] * rn, b = x[2 * i + 1] * rn, c = x[2 * i + 2] * rn, d = x[2 * i + 3] * rn;
			const float y0 = a * cs0.x - b * cs0.y, y1 = a * cs0.y + b * cs0.x, y2 = c * cs1.x - d * cs1.y, y3 = c * cs1.y + d * cs1.x;
			const uint32_t hi = e4m3x4(y0, y1, y2, y3);
			const uint32_t h01 = e4m3x2_to_f16x2(hi & 0xffff), h23 = e4m3x2_to_f16x2(hi >> 16);
			const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
			const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
			q8w[i >> 1] = hi;
			qlw[i >> 1] = e4m3x4(16.f * (y0 - f01.x), 16.f * (y1 - f01.y), 16.f * (y2 - f23.x), 16.f * (y3 - f23.y));
		}
		const int mq = 16 * (qx >> 3) + (qx & 7), qc = (tid & 7) >> 1, qo = (tid & 1) * 8;
		*reinterpret_cast<uint2*>(&S.q8[sw64(mq, qc) + qo]) = make_uint2(q8w[0], q8w[1]);
		*reinterpret_cast<uint2*>(&S.q8[sw64(mq + 8, qc) + qo]) = make_uint2(qlw[0], qlw[1]);
	}
	if (newk) {
		float x[4], v[4];
		{ const float2 a = bf2f(kraw.x), b = bf2f(kraw.y); x[0] = a.x; x[1] = a.y; x[2] = b.x; x[3] = b.y; }
		{ const float2 a = bf2f(vraw.x), b = bf2f(vraw.y); v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y; }
		float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
#pragma unroll
		for (int o2 = 8; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
		const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const float2 cs0 = S.rope[nj][nd >> 1], cs1 = S.rope[nj][(nd >> 1) + 1];
		const float y0 = x[0] * rn, y1 = x[1] * rn, y2 = x[2] * rn, y3 = x[3] * rn;
		const float ik = 1.f / ksc, iv = 1.f / vsc;
		const uint32_t k8 = e4m3x4((y0 * cs0.x - y1 * cs0.y) * ik, (y0 * cs0.y + y1 * cs0.x) * ik,
															 (y2 * cs1.x - y3 * cs1.y) * ik, (y2 * cs1.y + y3 * cs1.x) * ik);
		const uint32_t v8 = e4m3x4(v[0] * iv, v[1] * iv, v[2] * iv, v[3] * iv);
		*reinterpret_cast<uint32_t*>(&S.k8[1][sw64(KW + nj, nd >> 4) + (nd & 15)]) = k8;
		*reinterpret_cast<uint2*>(&S.vh[1][sw128(KW + nj, nd >> 3) + (nd & 7) * 2]) =
				make_uint2(e4m3x2_to_f16x2(v8 & 0xffff), e4m3x2_to_f16x2(v8 >> 16));
		if (rg == 0) {
			*reinterpret_cast<uint32_t*>(p.kc + ((size_t)loc * HKV + g) * D + nd) = k8;
			*reinterpret_cast<uint32_t*>(p.vc + ((size_t)loc * HKV + g) * D + nd) = v8;
		}
	}
	__syncthreads();
	asm volatile("cp.async.wait_group 0;" ::: "memory");
#pragma unroll
	for (int h = 0; h < 2; ++h) {
		const int kr = h ? kB : kA;
		const uint4 w = *reinterpret_cast<const uint4*>(S.v8[wg] + kr * D + ch * 16);
		uint8_t* vb0 = S.vh[wg] + sw128(kr, 2 * ch);
		uint8_t* vb1 = S.vh[wg] + sw128(kr, 2 * ch + 1);
		*reinterpret_cast<uint4*>(vb0) = make_uint4(e4m3x2_to_f16x2(w.x & 0xffff), e4m3x2_to_f16x2(w.x >> 16),
																								e4m3x2_to_f16x2(w.y & 0xffff), e4m3x2_to_f16x2(w.y >> 16));
		*reinterpret_cast<uint4*>(vb1) = make_uint4(e4m3x2_to_f16x2(w.z & 0xffff), e4m3x2_to_f16x2(w.z >> 16),
																								e4m3x2_to_f16x2(w.w & 0xffff), e4m3x2_to_f16x2(w.w >> 16));
	}
	asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	asm volatile("bar.sync %0, 128;" :: "r"(1 + wg) : "memory");
	const int j0 = 4 * rg + ww;
	const int c2 = 2 * (lane & 3);
	float o[32], labs;
	{
		const int lo0 = max(0, seq + j0 - (WIN - 1)) - base;
		const uint64_t da = gdesc64(smem_u32(S.q8)), db = gdesc64(smem_u32(S.k8[wg]));
		const uint64_t dvb = gdesc128mn(smem_u32(S.vh[wg]));
		const float sl2 = p.scale_log2 * ksc;
		if (newk) attend_wg<72, 5>(da, db, dvb, sl2, lo0, j0, c2, o, labs);
		else attend_wg<64, 4>(da, db, dvb, sl2, lo0, j0, c2, o, labs);
	}
	const bool fin = (wg == 0) == (ww < 2);
	if (!fin) {
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			S.xch[(2 * i) * 128 + wt] = o[4 * i];
			S.xch[(2 * i + 1) * 128 + wt] = o[4 * i + 1];
		}
		S.xch[16 * 128 + wt] = labs;
	}
	asm volatile("bar.sync %0, 64;" :: "r"(3 + ww) : "memory");
	if (fin) {
		const int x = 8 * ww + (lane >> 2);
		uint8_t* row = S.ostage + x * ROWB;
#pragma unroll
		for (int i = 0; i < 8; ++i) {
			const float a0 = o[4 * i] + S.xch[(2 * i) * 128 + wt], a1 = o[4 * i + 1] + S.xch[(2 * i + 1) * 128 + wt];
			*reinterpret_cast<float2*>(row + (8 * i + c2) * 4) = make_float2(a0, a1);
		}
		if ((lane & 3) == 0) *reinterpret_cast<float*>(row + D * 4) = labs + S.xch[16 * 128 + wt];
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
		__syncwarp();
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
		if (lane < 4) {
			const int ow = 4 * ww + lane;
			uint32_t ra, rb;
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(smem_u32(S.inbox) + r * SLAB), "r"(ow));
			asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb), "r"(ow));
			asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
									 :: "r"(ra), "r"(smem_u32(S.ostage) + ow * SLAB), "r"(SLAB), "r"(rb) : "memory");
			asm volatile("cp.async.bulk.commit_group;" ::: "memory");
		}
		if (lane < 4) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
		return;
	}
	if (!comb) return;
	const float2 gf = bf2f(gate2);
	const float g0 = __fdividef(1.f, 1.f + __expf(-gf.x)), g1 = __fdividef(1.f, 1.f + __expf(-gf.y));
	{
		uint32_t ok = 0;
		do {
			asm volatile("{\n\t.reg .pred q;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%1], 0;\n\tselp.u32 %0, 1, 0, q;\n\t}"
									 : "=r"(ok) : "r"(mb) : "memory");
		} while (!ok);
	}
	float O0[4] = {0.f, 0.f, 0.f, 0.f}, O1[4] = {0.f, 0.f, 0.f, 0.f}, Lp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
	for (int k = 0; k < SPL; ++k) {
		const float2 ov = *reinterpret_cast<const float2*>(S.inbox + k * SLAB + ww * ROWB + od * 4);
		O0[k & 3] += ov.x; O1[k & 3] += ov.y;
		Lp[k & 3] += *reinterpret_cast<const float*>(S.inbox + k * SLAB + ww * ROWB + D * 4);
	}
	const float il = __fdividef(vsc, (Lp[0] + Lp[1]) + (Lp[2] + Lp[3]));
	const float a0 = ((O0[0] + O0[1]) + (O0[2] + O0[3])) * il, a1 = ((O1[0] + O1[1]) + (O1[2] + O1[3])) * il;
	float ss = a0 * a0 + a1 * a1;
#pragma unroll
	for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
	const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	*reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)oj * (HQ * D) + (g * HG + ohh) * D + od) =
			__floats2bfloat162_rn(a0 * rr * g0, a1 * rr * g1);
}
}
"""

_cu_add("att7", _ATT7_CU, ['attn_kernel<1, false, 1>', 'attn_kernel<1, false, 3>', 'attn_kernel<1, false, 5>', 'attn_kernel<1, false, 7>', 'attn_kernel<1, true, 0>', 'attn_kernel<8, false, 1>', 'attn_kernel<8, false, 3>', 'attn_kernel<8, false, 5>', 'attn_kernel<8, false, 7>', 'attn_kernel<8, true, 0>'], ['-std=c++20', '--expt-relaxed-constexpr', '-DOKC_PTWIN=1', '-DOKC_TRIG1=1', '-DOKC_PREKV=1', '-DOKC_PVDEFER2=1', '-DOKC_PVDEFERN=1', '-DOKC_JO=1'])

_cu_add("b1n", _B1N_CU, ["nslw8::n_slw8_v1"], ["-std=c++17"])

_PTX_TXT = {
	}


# ---- T = 1 sliding qkv / attention overlap (booth-algo dense, 2026-11-03; fork J's jo design and generator, our code).
# At T = 1 on sliding layers (batch 1) the qkv GEMM runs as fork J's two-phase j12 kernel (generator _JO_SRC below, run
# in a namespace holding the dense module's j12 generator): its 128 CTAs stream their q / k / v rows (1280 rows) and
# then their output-gate rows (1024 rows), with the qkv1 route's 12-bit weights, k-block order and warp reduction, so
# the qkv output is bitwise qkv1's (checked at prepare); after its q / k / v rows are stored a CTA adds 1 to an arrival
# count. The attention's k2 instance (q_len 1, per request, time-chunked) waits for count == 128 in place of its
# prologue griddepcontrol.wait when a launch passes the count's address in Params.dbg, takes griddepcontrol.wait right
# before the gate rows, and its last counted CTA clears the count; every other launch passes 0 and runs as before.
# The host check sends a call down this path only when _launch7 launches k2. Arithmetic unchanged: bitwise outputs.
_JO_SRC = r"""# fork J (booth-algo, 2026-10-29): two-phase j12 qkv GEMM for the T = 1 qkv + attention overlap (our code).
# y[0, :] = x @ W.T for m = 1, BF16 W [N, K] in route_j12_dense's lossless 12-bit code, FP32 mma.sync accumulation.
# One CTA streams phase A (rows [0, NA): q, k, v; tiles TA) and then phase B (rows [NA, N): the output gate; tiles
# TB) through one bulk-copy ring (warp 0 produces; NW consumer warps decode and multiply, as route_j12_dense).
# Phase A's partials go to their own shared region; a tenth warp sums them (consumer-warp order), stores the CTA's
# q / k / v values and adds 1 to f[0] (red.release.gpu) while the consumers already stream phase B.
# The attention polls f[0] == grid size (acquire) before reading q / k / v; its last CTA clears f[0] and f[1].
# Exec'd in a namespace holding route_j12_dense (JCfg, tile_rows, tile_bytes, prep_plane, pack3, _jr_xmap3, _jr_cu,
# _jr_check) and the host's _toolkit_cubin / _launch.
def jo_gen(cA, cB, NA, N, P0=2, MG=1):
	assert (cA.NW, cA.NS, cA.K) == (cB.NW, cB.NS, cB.K) and cA.MBX == cB.MBX == 1 and cA.NT == cB.NT == 1
	NW, NS, S, XST, XBOX = cA.NW, cA.NS, cA.S, cA.XST, cA.XBOX
	WA, WB = cA.WST, cB.WST
	SLOT = (XST + max(WA, WB) + 1023) // 1024 * 1024
	RING, EMPTY, ZERO, RED, NC = 1024, 8 * NS, 512, 1024 + NS * SLOT, 8
	L, regs = [], {}
	def r(ty, *names):
		for n in names:
			regs[n] = ty
	def e(s):
		L.append("\t" + s)
	def lab(s):
		L.append(s + ":")
	def hb(dst, nn, high):
		if high:
			e(f"shr.u32 %t0, {nn}, 4;")
			e("and.b32 %t0, %t0, 0x07070707;")
			e(f"and.b32 %t1, {nn}, 0x80808080;")
		else:
			e(f"and.b32 %t0, {nn}, 0x07070707;")
			e(f"shl.b32 %t1, {nn}, 4;")
			e("and.b32 %t1, %t1, 0x80808080;")
		e("or.b32 %t0, %t0, %t1;")
		e(f"add.u32 {dst}, %t0, %bhc;")
	r(".b32", "%tx", "%warp", "%lane", "%cta", "%sb", "%m", "%bhc", "%t0", "%t1", "%zz", "%fo")
	r(".b64", "%gw", "%gy", "%gf", "%gtm")
	r(".pred", "%pp")
	e("mov.u32 %tx, %tid.x;")
	e("shr.u32 %warp, %tx, 5;")
	e("and.b32 %lane, %tx, 31;")
	e("mov.u32 %cta, %ctaid.x;")
	e("mov.u32 %t0, smem;")
	e("add.u32 %sb, %t0, 1023;")
	e("and.b32 %sb, %sb, -1024;")
	for g, pn in (("gw", "p_w"), ("gy", "p_y"), ("gf", "p_f")):
		e(f"ld.param.u64 %{g}, [{pn}];")
		e(f"cvta.to.global.u64 %{g}, %{g};")
	e("ld.param.u32 %m, [p_m];")
	e("mov.b64 %gtm, p_xmap;")
	e("cvta.param.u64 %gtm, %gtm;")
	e("setp.ne.u32 %pp, %tx, 0;")
	e("@%pp bra INIT_DONE;")
	for s in range(NS):
		e(f"mbarrier.init.shared::cta.b64 [%sb+{8 * s}], 1;")
		e(f"mbarrier.init.shared::cta.b64 [%sb+{EMPTY + 8 * s}], {NC * 32};")
	e("mov.u32 %zz, 0;")
	e(f"st.shared.v4.u32 [%sb+{ZERO}], {{%zz, %zz, %zz, %zz}};")
	e("fence.mbarrier_init.release.cluster;")
	e("fence.proxy.async.shared::cta;")
	lab("INIT_DONE")
	e("bar.sync 0;")
	e(f"setp.eq.u32 %pp, %warp, {NC + 1};")
	e("@%pp bra SIGNAL;")
	e("setp.ne.u32 %pp, %warp, 0;")
	e("@%pp bra CONSUMER;")
	r(".b32", "%pt", "%pslot", "%pph", "%po", "%pq", "%pb", "%pwb", "%px", "%pfull", "%pdst", "%pslotb", "%pc0")
	r(".b64", "%psrc", "%pcs")
	r(".pred", "%pw0", "%pa", "%pwait", "%pwrap")
	e("setp.eq.u32 %pw0, %lane, 0;")
	e("@%pw0 prefetch.tensormap [%gtm];")
	e(f"mul.wide.u32 %pcs, %cta, {S * (WA + WB)};")
	e("add.u64 %pcs, %pcs, %gw;")
	e("mov.u32 %pc0, 0;")
	def src():
		e(f"setp.lt.u32 %pa, %pt, {S};")
		e(f"sub.u32 %pq, %pt, {S};")
		e("selp.b32 %px, %pt, %pq, %pa;")
		e(f"mul.lo.u32 %px, %px, {NW};")
		e(f"mul.lo.u32 %po, %pt, {WA};")
		e(f"mad.lo.u32 %pq, %pq, {WB}, {S * WA};")
		e("selp.b32 %po, %po, %pq, %pa;")
		e(f"selp.b32 %pb, {WA + XST}, {WB + XST}, %pa;")
		e(f"selp.b32 %pwb, {WA}, {WB}, %pa;")
		e("cvt.u64.u32 %psrc, %po;")
		e("add.u64 %psrc, %psrc, %pcs;")
	for st_ in range(P0):
		e(f"mov.u32 %pt, {st_};")
		src()
		e(f"@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%sb+{8 * st_}], %pb;")
		e(f"add.u32 %pdst, %sb, {RING + st_ * SLOT + XST};")
		e(f"@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], %pwb, [%sb+{8 * st_}];")
	e("bar.warp.sync -1;")
	e("griddepcontrol.wait;")
	e("griddepcontrol.launch_dependents;")
	for st_ in range(P0):
		e(f"add.u32 %pslotb, %sb, {RING + st_ * SLOT};")
		e(f"mov.u32 %px, {st_ * NW};")
		e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
    f"[%pslotb], [%gtm, {{%pc0, %pc0, %px}}], [%sb+{8 * st_}];")
	e(f"mov.u32 %pt, {P0};")
	e(f"mov.u32 %pslot, {P0 % NS};")
	e(f"mov.u32 %pph, {1 if P0 < NS else 0};")
	lab("P_LOOP")
	e("mad.lo.u32 %pfull, %pslot, 8, %sb;")
	lab("P_WAIT")
	e(f"mbarrier.try_wait.parity.shared::cta.b64 %pwait, [%pfull+{EMPTY}], %pph;")
	e("@!%pwait bra P_WAIT;")
	src()
	e("@%pw0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%pfull], %pb;")
	e("bar.warp.sync -1;")
	e(f"mad.lo.u32 %pslotb, %pslot, {SLOT}, %sb;")
	e(f"add.u32 %pslotb, %pslotb, {RING};")
	e(f"add.u32 %pdst, %pslotb, {XST};")
	e("@%pw0 cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%pdst], [%psrc], %pwb, [%pfull];")
	e("@%pw0 cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
   "[%pslotb], [%gtm, {%pc0, %pc0, %px}], [%pfull];")
	e("add.u32 %pt, %pt, 1;")
	e("add.u32 %pslot, %pslot, 1;")
	e(f"setp.eq.u32 %pwrap, %pslot, {NS};")
	e("@%pwrap mov.u32 %pslot, 0;")
	e("@%pwrap xor.b32 %pph, %pph, 1;")
	e(f"setp.lt.u32 %pwrap, %pt, {2 * S};")
	e("@%pwrap bra P_LOOP;")
	e("exit;")
	NC = 8
	KB = NW // NC
	lab("CONSUMER")
	r(".b32", "%w", "%ct", "%cslot", "%cph", "%cfull", "%cbase", "%q", "%xa", "%rr7", "%cwb", "%cwb8", "%g", "%tq",
   "%zaddr", "%xro0", "%h0", "%h1", "%a0", "%a1", "%a2", "%a3", "%rb", "%ci", "%cgrp", "%cq", "%cl", "%cg", "%ctq",
   "%crow", "%ctok", "%caddr", "%cn0", "%cyo", "%ee", "%ej", "%eh", "%eg", "%ekc", "%ech", "%eke", "%ea0", "%ea1",
   "%ewt", "%bk")
	r(".pred", "%pcw", "%pzx0", "%pst", "%pnone", "%pg", "%pjh", "%ppl", "%pmb0", "%pmb1")
	r(".f32", "%wd0", "%wd1", "%cs", "%cv", "%fx0", "%fx1", "%fdel", "%fwd")
	r(".b16", "%ch", "%ex0", "%ex1")
	r(".b64", "%cyg")
	plist = sorted({p for k, p in cA.TILES + cB.TILES if k != "F"})
	for p in plist:
		r(".pred", f"%pl{p}")
		e(f"setp.lt.u32 %pl{p}, %lane, {4 * p};")
	e("sub.u32 %w, %warp, 1;")
	e("shr.u32 %g, %lane, 2;")
	e("and.b32 %tq, %lane, 3;")
	e("shr.u32 %q, %lane, 3;")
	e("and.b32 %t0, %q, 1;")
	e("shr.u32 %t1, %q, 1;")
	e("and.b32 %rr7, %lane, 7;")
	for k in range(KB):
		r(".b32", f"%xc0_{k}", f"%xc1_{k}", f"%xbox{k}", f"%es0_{k}", f"%es1_{k}", f"%cwl{k}", f"%cwl8_{k}", f"%eo{k}")
		for st in range(4):
			r(".b32", f"%b{k}_{st}_0", f"%b{k}_{st}_1")
		e(f"add.u32 %bk, %w, {8 * k};")
		e("add.u32 %h0, %bk, %rr7;")
		e("and.b32 %h0, %h0, 7;")
		for h in range(2):
			e(f"mad.lo.u32 %xc{h}_{k}, %t1, 2, {4 * h};")
			e(f"add.u32 %xc{h}_{k}, %xc{h}_{k}, %t0;")
			e(f"xor.b32 %xc{h}_{k}, %xc{h}_{k}, %h0;")
			e(f"shl.b32 %xc{h}_{k}, %xc{h}_{k}, 4;")
			e(f"mad.lo.u32 %xc{h}_{k}, %bk, {XBOX}, %xc{h}_{k};")
		e(f"mul.lo.u32 %xbox{k}, %bk, {XBOX};")
		e("shl.b32 %h1, %tq, 8;")
		e(f"add.u32 %xbox{k}, %xbox{k}, %h1;")
		e("shl.b32 %h1, %tq, 1;")
		e(f"add.u32 %es0_{k}, %h1, %bk;")
		e(f"and.b32 %es0_{k}, %es0_{k}, 7;")
		e(f"add.u32 %es1_{k}, %es0_{k}, 1;")
		e(f"and.b32 %es1_{k}, %es1_{k}, 7;")
	e("mul.lo.u32 %xro0, %rr7, 128;")
	e("setp.ge.u32 %pzx0, %rr7, 1;")
	e(f"add.u32 %zaddr, %sb, {ZERO};")
	e("sub.u32 %ci, %tx, 32;")
	e("shr.u32 %cgrp, %ci, 7;")
	e("shr.u32 %cq, %ci, 5;")
	e("and.b32 %cq, %cq, 3;")
	e("and.b32 %cl, %ci, 31;")
	e("shr.u32 %cg, %cl, 2;")
	e("and.b32 %ctq, %cl, 3;")
	e("mov.u32 %cslot, 0;")
	e("mov.u32 %cph, 0;")
	def mma(acc, k, s):
		e(f"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{acc}}}, {{%a0, %a1, %a2, %a3}}, "
    f"{{%b{k}_{s}_0, %b{k}_{s}_1}}, {{{acc}}};")
	def phase(c, tag, ybase, bparam, red, handoff):
		TL, EPS, NTL = c.TILES, c.EPS, len(c.TILES)
		e(f"ld.param.u32 %bhc, [{bparam}];")
		e("and.b32 %t0, %bhc, 255;")
		e("shl.b32 %t0, %t0, 24;")
		e("mov.b32 %wd0, %t0;")
		e("shr.u32 %t0, %bhc, 16;")
		e("and.b32 %t0, %t0, 255;")
		e("shl.b32 %t0, %t0, 24;")
		e("mov.b32 %wd1, %t0;")
		for k in range(KB):
			e(f"add.u32 %bk, %w, {8 * k};")
			e(f"mul.lo.u32 %cwl{k}, %bk, {c.WSTW};")
			e(f"mad.lo.u32 %cwl8_{k}, %lane, 8, %cwl{k};")
			e(f"add.u32 %eo{k}, %cwl{k}, {XST + c.TBY};")
			e(f"mad.lo.u32 %cwl{k}, %lane, 16, %cwl{k};")
		mg = MG and NTL == 2 and TL[0] == ("H", 8) and TL[1][0] == "H"
		NA_ = 1 if mg else NTL
		acc = [", ".join(f"%a{tag}{j}_{q}" for q in range(4)) for j in range(NA_)]
		for j in range(NA_):
			for q in range(4):
				r(".f32", f"%a{tag}{j}_{q}")
				e(f"mov.f32 %a{tag}{j}_{q}, 0f00000000;")
		for k in range(KB):
			for i in range(EPS):
				r(".b32", f"%en{k}_{i}")
		e("mov.u32 %ct, 0;")
		lab(f"C_LOOP{tag}")
		e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
		lab(f"C_WAIT{tag}")
		e("mbarrier.try_wait.parity.shared::cta.b64 %pcw, [%cfull], %cph;")
		e(f"@!%pcw bra C_WAIT{tag};")
		e(f"mad.lo.u32 %cbase, %cslot, {SLOT}, %sb;")
		e(f"add.u32 %cbase, %cbase, {RING};")
		for k in range(KB):
			for h in range(2):
				e("add.u32 %xa, %cbase, %xro0;")
				e(f"add.u32 %xa, %xa, %xc{h}_{k};")
				e("selp.b32 %xa, %zaddr, %xa, %pzx0;")
				e(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%b{k}_{2 * h}_0, %b{k}_{2 * h}_1, %b{k}_{2 * h + 1}_0, "
      f"%b{k}_{2 * h + 1}_1}}, [%xa];")
			e(f"add.u32 %t0, %cbase, %eo{k};")
			for i in range(0, EPS, 4):
				e(f"ld.shared.v4.u32 {{%en{k}_{i}, %en{k}_{i + 1}, %en{k}_{i + 2}, %en{k}_{i + 3}}}, [%t0+{4 * i}];")
		VR = {}
		for k in range(KB):
			e(f"add.u32 %cwb, %cbase, %cwl{k};")
			e(f"add.u32 %cwb8, %cbase, %cwl8_{k};")
			off = XST
			for j, (kind, p) in enumerate(TL):
				v = VR[k, j] = [f"%v{k}{j}_{i}" for i in range(12)]
				for i in range(12 if kind == "F" else 4):
					r(".b32", v[i])
				if kind == "F":
					e(f"ld.shared.v4.b32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [%cwb+{off}];")
					e(f"ld.shared.v4.b32 {{{v[4]}, {v[5]}, {v[6]}, {v[7]}}}, [%cwb+{off + 512}];")
					e(f"ld.shared.v4.b32 {{{v[8]}, {v[9]}, {v[10]}, {v[11]}}}, [%cwb+{off + 1024}];")
				else:
					r(".b32", v[8], v[9])
					e(f"@%pl{p} ld.shared.v4.b32 {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}}, [%cwb+{off}];")
					e(f"@%pl{p} ld.shared.v2.b32 {{{v[8]}, {v[9]}}}, [%cwb8+{off + 64 * p}];")
				off += tile_bytes(kind, p)
		for k in range(KB):
			if mg:
				v, u, p2 = VR[k, 0], VR[k, 1], TL[1][1]
				for s in range(4):
					hb("%h0", v[8 + s // 2], s % 2 == 1)
					hb("%h1", u[8 + s // 2], s % 2 == 1)
					e(f"prmt.b32 %a0, {v[s]}, %h0, 0x5140;")
					e(f"prmt.b32 %a2, {v[s]}, %h0, 0x7362;")
					e(f"prmt.b32 %a1, {u[s]}, %h1, 0x5140;")
					e(f"prmt.b32 %a3, {u[s]}, %h1, 0x7362;")
					e(f"selp.b32 %a1, %a1, 0, %pl{p2};")
					e(f"selp.b32 %a3, %a3, 0, %pl{p2};")
					mma(acc[0], k, s)
			for j, (kind, p) in enumerate(() if mg else TL):
				v = VR[k, j]
				if kind == "F":
					for s in range(4):
						hb("%h0", v[8 + s], False)
						hb("%h1", v[8 + s], True)
						e(f"prmt.b32 %a0, {v[2 * s]}, %h0, 0x5140;")
						e(f"prmt.b32 %a1, {v[2 * s]}, %h0, 0x7362;")
						e(f"prmt.b32 %a2, {v[2 * s + 1]}, %h1, 0x5140;")
						e(f"prmt.b32 %a3, {v[2 * s + 1]}, %h1, 0x7362;")
						mma(acc[j], k, s)
				else:
					for s in range(4):
						hb("%h0", v[8 + s // 2], s % 2 == 1)
						e(f"prmt.b32 %a0, {v[s]}, %h0, 0x5140;")
						e(f"prmt.b32 %a2, {v[s]}, %h0, 0x7362;")
						e(f"selp.b32 %a0, %a0, 0, %pl{p};")
						e(f"selp.b32 %a2, %a2, 0, %pl{p};")
						e("mov.u32 %a1, 0;")
						e("mov.u32 %a3, 0;")
						mma(acc[j], k, s)
			done = f"ESKIP{tag}{k}"
			for i in range(EPS):
				e(f"setp.eq.u32 %pnone, %en{k}_{i}, -1;")
				e(f"@%pnone bra {done};")
				e(f"mov.u32 %ee, %en{k}_{i};")
				e("and.b32 %ej, %ee, 7;")
				e("bfe.u32 %eh, %ee, 3, 1;")
				e("bfe.u32 %eg, %ee, 4, 3;")
				e("bfe.u32 %ekc, %ee, 7, 6;")
				e("bfe.u32 %t1, %ee, 13, 1;")
				e("setp.ne.u32 %ppl, %t1, 0;")
				e("and.b32 %ewt, %ee, -65536;")
				e("mov.b32 %fdel, %ewt;")
				e("selp.f32 %fwd, %wd1, %wd0, %ppl;")
				e("sub.f32 %fdel, %fdel, %fwd;")
				e("setp.eq.u32 %pg, %eg, %g;")
				e("shr.u32 %ech, %ekc, 3;")
				e("and.b32 %eke, %ekc, 7;")
				e("shl.b32 %eke, %eke, 1;")
				e(f"xor.b32 %ea0, %ech, %es0_{k};")
				e("shl.b32 %ea0, %ea0, 4;")
				e("add.u32 %ea0, %ea0, %eke;")
				e(f"xor.b32 %ea1, %ech, %es1_{k};")
				e("shl.b32 %ea1, %ea1, 4;")
				e("add.u32 %ea1, %ea1, %eke;")
				e("add.u32 %ea1, %ea1, 128;")
				e(f"add.u32 %t1, %cbase, %xbox{k};")
				e("add.u32 %ea0, %ea0, %t1;")
				e("add.u32 %ea1, %ea1, %t1;")
				e("ld.shared.u16 %ex0, [%ea0];")
				e("ld.shared.u16 %ex1, [%ea1];")
				e("cvt.u32.u16 %t1, %ex0;")
				e("shl.b32 %t1, %t1, 16;")
				e("mov.b32 %fx0, %t1;")
				e("cvt.u32.u16 %t1, %ex1;")
				e("shl.b32 %t1, %t1, 16;")
				e("mov.b32 %fx1, %t1;")
				e("setp.eq.u32 %pmb0, %tq, 0;")
				e("selp.f32 %fx0, %fx0, 0f00000000, %pmb0;")
				e("mov.f32 %fx1, 0f00000000;")
				e("mul.f32 %fx0, %fdel, %fx0;")
				e("mul.f32 %fx1, %fdel, %fx1;")
				for jj in range(NTL):
					for hh in range(2):
						if TL[jj][0] == "H" and hh == 1:
							continue
						ja, qa = (0, 2 * jj) if mg else (jj, 2 * hh)
						e(f"setp.eq.u32 %pjh, %ej, {jj};")
						e(f"setp.eq.and.u32 %pjh, %eh, {hh}, %pjh;")
						e("and.pred %pjh, %pjh, %pg;")
						e(f"@%pjh add.f32 %a{tag}{ja}_{qa}, %a{tag}{ja}_{qa}, %fx0;")
						e(f"@%pjh add.f32 %a{tag}{ja}_{qa + 1}, %a{tag}{ja}_{qa + 1}, %fx1;")
			lab(done)
		e("mad.lo.u32 %cfull, %cslot, 8, %sb;")
		e("fence.proxy.async.shared::cta;")
		e(f"mbarrier.arrive.shared::cta.b64 _, [%cfull+{EMPTY}];")
		e("add.u32 %ct, %ct, 1;")
		e("add.u32 %cslot, %cslot, 1;")
		e(f"setp.eq.u32 %pst, %cslot, {NS};")
		e("@%pst mov.u32 %cslot, 0;")
		e("@%pst xor.b32 %cph, %cph, 1;")
		e(f"setp.lt.u32 %pst, %ct, {S};")
		e(f"@%pst bra C_LOOP{tag};")
		e(f"mul.lo.u32 %rb, %w, {NA_ * 128};")
		e("add.u32 %rb, %rb, %lane;")
		e("mad.lo.u32 %rb, %rb, 4, %sb;")
		for j in range(NA_):
			for q in range(4):
				e(f"st.shared.f32 [%rb+{red + (j * 128 + q * 32) * 4}], %a{tag}{j}_{q};")
		if handoff:
			e(f"bar.arrive 2, {(NC + 1) * 32};")
			return NA_
		e(f"bar.sync 1, {NC * 32};")
		e(f"mad.lo.u32 %cn0, %cta, {c.R}, {ybase};")
		rb = 0
		for j, (kind, p) in enumerate((("G", TL[1][1]),) if mg else TL):
			lbl = f"EPI{tag}{j}"
			e(f"setp.ne.u32 %pst, %cgrp, {j % (NC // 4)};")
			e(f"@%pst bra {lbl};")
			if kind == "H":
				e("setp.gt.u32 %pst, %cq, 1;")
				e(f"@%pst bra {lbl};")
				e(f"setp.ge.u32 %pst, %cg, {p};")
				e(f"@%pst bra {lbl};")
			if kind == "G":
				e(f"setp.ge.u32 %pst, %cg, {p};")
				e("setp.gt.and.u32 %pst, %cq, 1, %pst;")
				e(f"@%pst bra {lbl};")
			e("mad.lo.u32 %caddr, %cq, 32, %cl;")
			e(f"add.u32 %caddr, %caddr, {j * 128};")
			e("mad.lo.u32 %caddr, %caddr, 4, %sb;")
			e(f"ld.shared.f32 %cs, [%caddr+{red}];")
			for w in range(1, NC):
				e(f"ld.shared.f32 %cv, [%caddr+{red + w * NA_ * 512}];")
				e("add.f32 %cs, %cs, %cv;")
			if kind in ("F", "G"):
				e("shr.u32 %crow, %cq, 1;")
				e("mad.lo.u32 %crow, %crow, 8, %cg;")
				e(f"add.u32 %crow, %crow, {rb};")
			else:
				e(f"add.u32 %crow, %cg, {rb};")
			e("and.b32 %ctok, %cq, 1;")
			e("mad.lo.u32 %ctok, %ctq, 2, %ctok;")
			e("setp.ge.u32 %pst, %ctok, %m;")
			e(f"@%pst bra {lbl};")
			e(f"mad.lo.u32 %cyo, %ctok, {N}, %cn0;")
			e("add.u32 %cyo, %cyo, %crow;")
			e("mul.wide.u32 %cyg, %cyo, 2;")
			e("add.u64 %cyg, %gy, %cyg;")
			e("cvt.rn.bf16.f32 %ch, %cs;")
			e("st.global.b16 [%cyg], %ch;")
			lab(lbl)
			rb += 8 + p if kind == "G" else tile_rows(kind, p)
		return NA_
	assert MG and cA.TILES[0] == ("H", 8) and len(cA.TILES) == 2 and cA.TILES[1][0] == "H"
	RA = 8 + cA.TILES[1][1]
	nA = phase(cA, "A", 0, "p_bhc", RED, True)
	phase(cB, "B", NA, "p_bhc2", RED + NC * nA * 512, False)
	e("ret;")
	r(".f32", "%fs0", "%fs1")
	r(".b16", "%hs")
	lab("SIGNAL")
	e(f"bar.sync 2, {(NC + 1) * 32};")
	e(f"setp.lt.u32 %pp, %lane, {RA};")
	e("@!%pp bra SIG_ST;")
	e("and.b32 %t0, %lane, 7;")
	e("shl.b32 %t0, %t0, 2;")
	e("setp.ge.u32 %pp, %lane, 8;")
	e("@%pp add.u32 %t0, %t0, 64;")
	e("mad.lo.u32 %t0, %t0, 4, %sb;")
	e(f"ld.shared.f32 %fs0, [%t0+{RED}];")
	for w in range(1, NC):
		e(f"ld.shared.f32 %fs1, [%t0+{RED + w * nA * 512}];")
		e("add.f32 %fs0, %fs0, %fs1;")
	e(f"mad.lo.u32 %t1, %cta, {RA}, %lane;")
	e("mul.wide.u32 %gw, %t1, 2;")
	e("add.u64 %gw, %gy, %gw;")
	e("cvt.rn.bf16.f32 %hs, %fs0;")
	e("st.global.b16 [%gw], %hs;")
	lab("SIG_ST")
	e("bar.warp.sync -1;")
	e("setp.eq.u32 %pp, %lane, 0;")
	e("@%pp red.release.gpu.global.add.u32 [%gf], 1;")
	e("exit;")
	e("ret;")
	head = [".version 8.0", ".target sm_90a", ".address_size 64", "",
         ".extern .shared .align 1024 .b8 smem[];", "", ".visible .entry jo_qkv2(",
         "\t.param .u64 p_w, .param .u64 p_y, .param .u64 p_f, .param .u32 p_m, .param .u32 p_bhc,",
         "\t.param .u32 p_bhc2, .param .align 64 .b8 p_xmap[128]", ")", f".maxntid {32 * (NC + 2)}, 1, 1", "{"]
	decl = [f"\t.reg {ty} {nm};" for nm, ty in regs.items()]
	smem = RED + NC * (nA + len(cB.TILES)) * 512 + 1024
	return "\n".join(head + decl + L + ["}", ""]), smem
class JoQkv2:
	def prepare(self, w, NA, tA, tB, NW=16, NS=5, MG=1):
		N, K = w.shape
		cfgs, packs, bhc = [], [], []
		for r0, r1, tiles in ((0, NA, tA), (NA, N, tB)):
			ws = w[r0:r1].contiguous()
			bh, low, nib, esc = prep_plane(ws)
			packed, eps, _ = pack3([low], [nib], [esc], [ws], tiles, NW, r1 - r0)
			cfgs.append(JCfg(TILES=tuple(tiles), NW=NW, NS=NS, NT=1, K=K, N=N, EPS=eps, MB=1, X3=1))
			packs.append(packed)
			bhc.append(bh | bh << 8 | bh << 16 | bh << 24)
		self.ncta = packs[0].shape[0]
		assert packs[1].shape[0] == self.ncta
		self.packed = torch.cat([p.reshape(self.ncta, -1) for p in packs], 1).contiguous()
		self.bhc, self.eps, self.N, self.K, self.NW = bhc, [c.EPS for c in cfgs], N, K, NW
		self.ptx, self.smem = jo_gen(cfgs[0], cfgs[1], NA, N, MG=MG)
		try:
			image, self.compiler = _toolkit_cubin(self.ptx)
		except Exception as ex:
			image, self.compiler = self.ptx.encode() + b"\0", f"driver JIT ({ex})"
		cu = _jr_cu()
		mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
		_jr_check(cu.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
		_jr_check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"jo_qkv2"), "cuModuleGetFunction")
		_jr_check(cu.cuFuncSetAttribute(fn, 8, self.smem), "cuFuncSetAttribute")
		self.mod, self.fn = mod, fn.value
		return self
	def run(self, x, y, f, pdl):
		args = [ctypes.c_void_p(self.packed.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_void_p(f.data_ptr()),
          ctypes.c_uint32(1), ctypes.c_uint32(self.bhc[0]), ctypes.c_uint32(self.bhc[1]),
          _jr_xmap3(x, 1, self.NW)]
		_launch(self.fn, self.ncta, 32 * 10, self.smem, args, pdl)
"""
_JO_NQ = 128    # CTAs of the two-phase qkv kernel: the arrival count the attention waits for
_JO = {}
_JO_F = {}      # device -> the count buffer, allocated once per process (a graph captured before a later prepare
    # still syncs on live memory): words 0 / 1 are the count; 64 KB so that an att7 entry's debug-marker
    # store (dbg + 128 * cta + 48) can never leave it, whatever entry a launch reaches
_JO_ARM = [1]   # 1: the overlap on eligible calls; 0: the base path (in-place A/B probes only write it)


def _jo_plan_ok(data, cfg):
	"""True when the call's attention runs att7 k2, the only entry carrying the count wait (q_len 1, one request per
    CTA row, no cooperative finalize, time-chunked): _launch7's plan, tuned-override and coop steps and the
    launcher's entry choice, mirrored."""
	B, L = cfg["batch"], cfg["q_len"]
	pairs = cfg["num_kv_heads"] // 2
	window, P, max_pages = cfg["window"], cfg["page_size"], data["page_table"].shape[1]
	dev = data["attn_input"].device
	if L != 1 or _TUNED7.get((B, L, bool(window), pairs)):
		return False
	plan = _plan7(B, pairs, L, window, max_pages, P, dev)
	n_splits = plan["n_splits"]
	if plan["flat"] or plan.get("cs", 0) > 1:
		return False
	coop = int(plan.get("coop", 0 if n_splits < 64 else int(n_splits * B * pairs <= 2 * _num_sms7(dev))))
	kmax = min(window + L - 1, max_pages * P) if window else max_pages * P
	V = _px_BUNDLE["layout"]["att7"]["values"]
	return coop == 0 and bool(V["OKC_TCHUNK"]) and not V["OKC_UNEV"] and n_splits * 64 >= kmax


def _jo_selftest(k, f, weights):
	"""qkv + attention through the overlap vs the base route on synthetic batch-1 sliding inputs (the shapes the host
    check accepts): the attention output must match (finite, within 1 % of its range: the split merge adds in arrival
    order, so it is not bitwise run to run) and the count must be back at zero (proof that the launch reached the edited
    entry, whose last CTA clears it). Returns the number of shapes passed, 0 on any mismatch."""
	dev = f.device
	g = torch.Generator(device=dev).manual_seed(4243)
	n = 0
	for ctx, P in ((3000, 1), (80000, 1), (1000, 16), (3000, 64)):
		cfg = dict(batch=1, q_len=1, tokens=1, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM,
			page_size=P, window=2048, rope_theta=ROPE_THETA, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		per = (ctx + 1 + P - 1) // P
		pt = torch.arange(per, dtype=torch.int32, device=dev).view(1, per)
		x = (torch.randn(1, HIDDEN, generator=g, device=dev) * 0.5).to(torch.bfloat16)
		data = {"config": cfg, "attn_input": x, "seq_lens": torch.full((1,), ctx, dtype=torch.int32, device=dev),
			"cache_loc": (pt.view(-1)[ctx // P].long() * P + ctx % P).view(1), "page_table": pt,
			"k_cache": (torch.randn((per, P, 2, 64), generator=g, device=dev) * 0.5).to(torch.float8_e4m3fn),
			"k_scale": torch.ones((), dtype=torch.float32, device=dev),
			"v_scale": torch.ones((), dtype=torch.float32, device=dev)}
		data["v_cache"] = (torch.randn((per, P, 2, 64), generator=g, device=dev) * 0.5).to(torch.float8_e4m3fn)
		if not (_supported7(cfg) and _att_fits7(data, cfg) and _jo_plan_ok(data, cfg)):
			continue
		inp = {kk: data[kk] for kk in ("config", "seq_lens", "cache_loc", "k_cache", "v_cache", "page_table",
			"k_scale", "v_scale")}
		out_b = _launch7(dict(inp, qkv=_BFD.gemm("qkv", x, 1, False)))
		qkv = torch.empty((1, QKV_ROWS), dtype=torch.bfloat16, device=dev)
		k.run(x, qkv, f, True)
		out_j = _launch7(dict(inp, qkv=qkv), dbg=f, pdl=True)
		torch.cuda.synchronize()
		ob, oj = out_b.float(), out_j.float()   # (split merges add in arrival order: not bitwise run to run)
		if not (bool(torch.isfinite(oj).all()) and float((ob - oj).abs().max()) <= 1e-2 * float(ob.abs().max()) + 1e-3
			and int(f[0]) == 0 and int(f[1]) == 0):
			f.zero_()
			return 0
		n += 1
	return n


def _jo_build(weights):
	_JO.clear()
	try:
		ns = {"__name__": "okc_jo_dense", "_cu_handles": _cu_handles, "_RO16_PTX": _RO16_PTX, "_RO32_PTX": _RO32_PTX}
		exec(compile(_BFD_SRC, "<okc_bf16_dense.py jo>", "exec"), ns)
		gen = {"__name__": "okc_jo_j12"}
		exec(compile(ns["_blob_text"]("j12_dense_src"), "<fork J route_j12_dense.py jo>", "exec"), gen)
		gen["_toolkit_cubin"], gen["_launch"] = _bfd_cubin, ns["_launch"]
		exec(compile(_JO_SRC, "<fork J jo_qkv2.py>", "exec"), gen)
		k = gen["JoQkv2"]().prepare(weights["qkv_gate"].contiguous(), 1280, (("H", 8), ("H", 2)), (("H", 8),))
		assert k.ncta == _JO_NQ and _BFD is not None and _BFD.supports("qkv", 1)
		dev = weights["qkv_gate"].device
		if str(dev) not in _JO_F:
			_JO_F[str(dev)] = torch.zeros(16384, dtype=torch.int32, device=dev)
		f = _JO_F[str(dev)]
		f.zero_()
		x = torch.randn(1, HIDDEN, device=dev, generator=torch.Generator(device=dev).manual_seed(1)).bfloat16()
		y = torch.empty(1, QKV_ROWS, dtype=torch.bfloat16, device=dev)
		k.run(x, y, f, False)
		ok = torch.equal(y, _BFD.gemm("qkv", x, 1, False)) and int(f[0]) == _JO_NQ
		f.zero_()
		n = _jo_selftest(k, f, weights) if ok else 0
		ok = ok and n > 0
		if ok:
			_JO.update(k=k, f=f)
		print("jo overlap:", "on" if ok else "OFF (self-test)", k.smem, k.eps, k.compiler[:24], f"e2e {n}", flush=True)
	except Exception as ex:  # noqa: BLE001  (the base T = 1 path stays)
		print("jo overlap: OFF", repr(ex)[:200], flush=True)


_jo_previous_kernel_fn = kernel_fn


def kernel_fn(data, state):
	cfg = data["config"]
	x = data["attn_input"]
	if not (_JO and _JO_ARM[0] and cfg["tokens"] == 1 and cfg["batch"] == 1 and cfg["q_len"] == 1
		and cfg["window"] > 0 and x.is_contiguous() and "t1" not in _B1_ON and ATT_HAS_PDL and _pdl(1)
		and _G3_ATT_PDL_MAX_T >= 1 and state.get("f2", {}).get((1, "qkv")) is None
		and state.get("mm_pick", {}).get((1, "qkv"), True) == "bfp" and BFP_MAX_T >= 1
		and state.get("bfp") is not None and _BFD is not None and "qkv1" in _BFD_KINDS
		and _BFD.supports("qkv", 1) and state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
		and _jo_plan_ok(data, cfg)):
		return _jo_previous_kernel_fn(data, state)
	_DSC_REC.clear()
	_O8_PRE[0] = 0
	qkv = torch.empty((1, QKV_ROWS), dtype=torch.bfloat16, device=x.device)
	_JO["k"].run(x, qkv, _JO["f"], True)
	try:
		out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
			"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
			"k_scale": data["k_scale"], "v_scale": data["v_scale"]}, dbg=_JO["f"], pdl=True)
	except RuntimeError:   # host-side checks, before any attention launch: clear the count, take the base's fallback
		_JO["f"].zero_()
		return _kernel_fn_fa3(data, state)
	o_in = out.view(1, Q_DIM)
	_DSC_REC["qkv"], _DSC_REC["oin"] = qkv, o_in
	return _after_attention(data, state, o_in, None, 1)


_jo_previous_prepare = prepare


def prepare(weights):
	st = _jo_previous_prepare(weights)
	_jo_build(weights)
	torch.cuda.synchronize()
	return st


# ---------------------------------------------------------------- vx: routed experts at T = 256 (booth-algo's own CUDA)
# vx (booth-algo worker vx-main, 2026-11-04) is a from-scratch persistent kernel for the verify-32 shape; its source below
# says how it works and what it reuses with credit. The host side packs vx's own unit copies of the 32 local experts in a
# K-permuted order with George Wu's s4 column table (_gm_s4_cols above: his GF(2) inversion of the dq4 decode) and his SC6
# tiling (_WG6_PLACE, _wg6_base above). moe_main serves every other token count and is the fallback when vx's selftest fails.
_VX_CU = r"""// vx: routed experts (NVFP4 W4A16 SwiGLU MoE + post-expert RMSNorm combine) for the verify-32 load (T = 256); booth-algo
// worker vx-main, 2026-11-04, our own CUDA written from scratch. One persistent CTA per SM (4 consumer warpgroups + a
// producer warpgroup) pulls items from a global queue: phase-A units (256 W13 rows x 4096 K, SwiGLU into inter), phase-B
// units (256 W2 rows x 4096 K, the last jobs in 1024-K quarters; red.add into ybuf) and token combines (post-expert norm
// + weighted sum). Per-job counters replace grid barriers; the x rows are gathered in-kernel into the RS-wgmma B layout.
// Credits: the s4 code precode and its decode (dq4), the 6-bit block-scale fields (SC6) and their 8-view tiling are
// George Wu's (team GeorgeWu1204; moe_wgs6.cu / moe_bs1co.cu @ 2f54c28, quettaflop/muse-challenge; the WGS weight-piece
// layout from vjeux/okc-2026, Apache-2.0). vx streams its own unit copies, K-permuted (one scale pair per 4 code words).
#include <cuda_bf16.h>
#include <stdint.h>
#define VX_PSLEEP 2000
#define VX_REGS 112
#define VX_PREGS 32
#define VX_NGF 2
#define VX_BLT 8
namespace vx {
constexpr int HD = 4096;
constexpr int NCW = 16, NC = NCW * 32, NTL = NC + 128;
constexpr int PIECE = 8960, STAGE = 4 * PIECE;
constexpr int NSW = 3;   // weight ring stages
constexpr int NMAX = 64;  // tokens per job
constexpr int XSLOT = NMAX * 512;
constexpr int NSX = 3;   // x ring stages: the x ring advances with the weight ring
constexpr int MMAX = 256, RMAX = MMAX * 8;
constexpr int JMAX = 32 + RMAX / NMAX + 16;
constexpr int NIQ = 4;
constexpr int NRL = 16;
constexpr int C_CLAIM = 0, C_EXIT = 2, C_DA = 16, C_DB = 16 + JMAX, C_DG = 16 + 2 * JMAX, C_DZ = 16 + 3 * JMAX, C_N = 16 + 4 * JMAX;
constexpr int DA_FULL = 32 * 4, DB_FULL = 16 * 16;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr unsigned FULL = 0xffffffffu;
struct Params {
	const unsigned char* wA; const unsigned char* wB;
	const float* gsA; const float* gsB;
	const __nv_bfloat16* normw;
	const __nv_bfloat16* x; const int* ids; const float* tw;
	__nv_bfloat16* xg; __nv_bfloat16* inter; float* ybuf;
	int* ctr;
	__nv_bfloat16* out;
	int M, lo, nloc, zero;
};
struct Smem {
	alignas(1024) unsigned char ring[NSW * STAGE];
	alignas(1024) unsigned char xring[NSX * XSLOT];
	uint64_t wF[NSW], wE[NSW], xE[NSX], iqF[NIQ], iqE[NIQ], tordy, rlF[NRL], rlE[NRL], gdl, go;
	int rl[NRL];
	int iq[NIQ];
	int nJ, nA, nC, nItems, nCbig;
	int cnt[32], off[33], ejf[32], enj[32];
	float gsa[32], gsb[32];
	int wc[NCW][32];
	int jE[JMAX], jS[JMAX], jN[JMAX], jX[JMAX];
	unsigned char bord[JMAX], bpos[JMAX];  // phase B job order and its inverse
	int ordx[32], lptn[32];  // expert at each order position; jobs ahead of each count rank
	short sor[RMAX];
	short tos[RMAX];
	unsigned char sjob[RMAX];
	short tord[MMAX];
	short gl[RMAX / 32 + 64];
	int ngl;
	int xb[33], npe[32];  // expert x-tile row bases (exclusive prefix of the padded counts), padded counts
	float red[4][4];
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
	asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
	asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// producer-side wait: a suspend-time hint, so a waiting producer warp sleeps instead of taking issue slots from the four
// consumer warps on its SMSP (spinning was 17 % of all issued instructions)
__device__ __forceinline__ void mbar_wait_p(uint64_t* bar, uint32_t parity) {
	asm volatile(
			"{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n @!p bra WAIT_%=;\n}\n"
			::"r"(smem_u32(bar)), "r"(parity), "n"(VX_PSLEEP) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
	uint32_t ok;
	asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
							 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
	return ok != 0;
}
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
	asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// weights: L2 evict-first (streamed once); x / inter tiles: default policy (re-read by every unit of the job)
__device__ __forceinline__ void bulk_w(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void bulk_x(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
	asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
							 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// K-permuted copies: original bf16 pair op (0..31) of a 64-K chunk -> its logical pair (the host's _vx_perm inverted)
__device__ __forceinline__ int pk_lp(int op) { return 8 * ((op & 7) >> 1) + (op >> 3) + 4 * (op & 1); }
// original column / k (0..4095) -> logical
__device__ __forceinline__ int pk_col(int col) {
	const int o = col & 63;
	return (col & ~63) + 2 * pk_lp(o >> 1) + (o & 1);
}
__device__ __forceinline__ int ld_acquire(const int* p) {
	int v;
	asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ int ld_relaxed(const int* p) {
	int v;
	asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
	return v;
}
__device__ __forceinline__ void red_release(int* p, int v) {
	asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
__device__ __forceinline__ void red_add_f32(float* a, float v) {
	asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void wg_bar(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory"); }
__device__ __forceinline__ void cons_bar() { asm volatile("bar.sync 5, %0;\n" ::"n"(NC) : "memory"); }
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
	return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
	__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
	return *reinterpret_cast<uint32_t*>(&r);
}
// George Wu's s4 precode: one 32-bit word holds 8 E2M1 codes placed so that rotations / shifts and one mask put each
// pair at the bf16 exponent LSBs + mantissa MSB (value x 2^-126, exact)
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	constexpr uint32_t M = 0x81C081C0u;
	r0 = __funnelshift_r(q, q, 2) & M;
	r1 = __funnelshift_r(q, q, 6) & M;
	r2 = (q * 16u) & M;
	r3 = (q ^ (q * 256u)) & M;
}
// @VX_MMA@
// ---------------------------------------------------------------- plan (every CTA, redundantly)
__device__ __forceinline__ void gather_eg2(const Params& p, Smem& S);
// plan A (the 16 consumer warps rank the routes): per-expert counts and slot offsets, experts in count order, jobs
// (<= NMAX tokens, at multiples of 8 rows), xg / inter row offsets, item counts; warps 1..15 gather this CTA's x rows
// while warp 0 runs the job pass
__device__ __forceinline__ void plan_a(const Params& p, Smem& S) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	constexpr int RPT = RMAX / NC;
	const int M = p.M, R = M * 8;
	if (warp < NCW) {
		S.wc[warp][lane] = 0;
		__syncwarp();
		const int CH = ((R + NC - 1) / NC) * 32;
		const int i0 = warp * CH, i1 = min(R, i0 + CH);
		// all of this warp's route ids in flight at once (the rank loop's __syncwarp would space them one L2 round trip apart)
		int idv[RPT];
#pragma unroll
		for (int it = 0; it < RPT; ++it) {
			const int i = i0 + 32 * it + lane;
			idv[it] = i < i1 ? __ldg(p.ids + i) : 0;
		}
#pragma unroll
		for (int it = 0; it < RPT; ++it) {
			const int b = i0 + 32 * it;
			if (b < i1) {
				const int i = b + lane;
				int e = 32;
				if (i < i1) {
					const int v = idv[it] - p.lo;
					if ((unsigned)v < (unsigned)p.nloc) {
						e = v;
						if (i % (int)gridDim.x == (int)blockIdx.x) S.gl[atomicAdd(&S.ngl, 1)] = (short)i;
					}
				}
				const unsigned m = __match_any_sync(FULL, e);
				const int rk = __popc(m & ((1u << lane) - 1u));
				int base = 0;
				if (e < 32) base = S.wc[warp][e];
				__syncwarp();
				if (e < 32 && rk == 0) S.wc[warp][e] = base + __popc(m);
				__syncwarp();
				if (i < i1) {   // scratch in the (still idle) x ring: the route's expert and rank, read by the gather and plan B
					S.xring[i] = (unsigned char)e;
					reinterpret_cast<short*>(S.xring + RMAX)[i] = (short)(base + rk);
				}
			}
		}
	}
	__syncthreads();
	if (warp == 1) {  // the global scales off warp 0's serial planning path
		S.gsa[lane] = lane < p.nloc ? __ldg(p.gsA + p.lo + lane) * TWO62 : 0.f;
		S.gsb[lane] = lane < p.nloc ? __ldg(p.gsB + p.lo + lane) * TWO62 : 0.f;
	}
	if (warp == 0) {
		int c = 0;
		for (int w = 0; w < NCW; ++w) { const int x = S.wc[w][lane]; S.wc[w][lane] = c; c += x; }
		S.cnt[lane] = c;
		{  // expert row offsets and x-tile row bases for the gather (the job pass recomputes S.off the same way)
			int incl = c, c8 = (c + 7) & ~7, inc8 = c8;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) {
				const int t = __shfl_up_sync(FULL, incl, d), t8 = __shfl_up_sync(FULL, inc8, d);
				if (lane >= d) { incl += t; inc8 += t8; }
			}
			S.off[lane] = incl - c;
			if (lane == 31) { S.off[32] = incl; S.xb[32] = inc8; }
			S.xb[lane] = inc8 - c8;
			S.npe[lane] = c8;
		}
	}
	if (warp == 0) asm volatile("bar.arrive 7, %0;\n" ::"n"(NC) : "memory");
	else if (warp < NCW) {
		asm volatile("bar.sync 7, %0;\n" ::"n"(NC) : "memory");
		gather_eg2(p, S);
	}
	if (warp == 0) {
		const int c = S.cnt[lane];
		int incl = c;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, incl, d); if (lane >= d) incl += t; }
		S.off[lane] = incl - c;
		if (lane == 31) S.off[32] = incl;
		int rank = 0;
#pragma unroll 8
		for (int k = 0; k < 32; ++k) { const int ck = __shfl_sync(FULL, c, k); rank += (ck > c) || (ck == c && k < lane); }
		const int nj = c == 0 ? 0 : (c + NMAX - 1) / NMAX;
		// job order: hottest, coldest, 2nd hottest, 2nd coldest, ... so the GPU always works on a mix of tensor-heavy
		// and DRAM-heavy units (hot-first made the first waves tensor-bound with DRAM at ~35 %)
		const int nT = __popc(__ballot_sync(FULL, c > 0));
		const int want = lane < nT ? ((lane & 1) ? nT - 1 - (lane >> 1) : (lane >> 1)) : lane;
		// want is a permutation of 0..31 (position -> count rank); invert it through smem, then rank -> expert
		S.lptn[want] = lane;  // position of rank `want` (scratch: overwritten below)
		__syncwarp();
		const int mypos = S.lptn[rank];  // this expert's order position
		__syncwarp();
		S.ordx[mypos] = lane;
		__syncwarp();
		const int er = S.ordx[lane];
		const int njr = __shfl_sync(FULL, nj, er);
		int jin = njr;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, jin, d); if (lane >= d) jin += t; }
		const int jf = jin - njr;
		S.ejf[er] = jf; S.enj[er] = njr;
		const int ce = __shfl_sync(FULL, c, er), offe = __shfl_sync(FULL, incl - c, er);
		if (njr > 0) {  // jobs at multiples of 8 rows: each job's x tile is one contiguous piece of the expert tile
			const int b8 = ((ce + njr - 1) / njr + 7) & ~7;
			for (int q = 0; q < njr; ++q) {
				S.jE[jf + q] = er; S.jN[jf + q] = min(b8, ce - q * b8); S.jS[jf + q] = offe + q * b8;
			}
		}
		__syncwarp();
		const int nJ = __shfl_sync(FULL, jin, 31);
		__syncwarp();
		{  // phase B longest first = experts in count-rank order, each expert's jobs (A positions ejf .. +enj) consecutive
			const int myjf = S.ejf[lane], mynj = c == 0 ? 0 : S.enj[lane];
			S.lptn[rank] = mynj;
			__syncwarp();
			int x = S.lptn[lane], xi = x;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, xi, d); if (lane >= d) xi += t; }
			__syncwarp();
			S.lptn[lane] = xi - x;  // jobs ahead of count rank `lane`
			__syncwarp();
			const int b0 = S.lptn[rank];
			for (int q = 0; q < mynj; ++q) { S.bord[b0 + q] = (unsigned char)(myjf + q); S.bpos[myjf + q] = (unsigned char)(b0 + q); }
			__syncwarp();
		}
		int carry = 0;
		for (int j0 = 0; j0 < nJ; j0 += 32) {
			const int j = j0 + lane;
			const int np = j < nJ ? ((S.jN[j] + 7) & ~7) : 0;
			int x = np;
#pragma unroll
			for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, x, d); if (lane >= d) x += t; }
			if (j < nJ) S.jX[j] = carry + x - np;
			carry += __shfl_sync(FULL, x, 31);
		}
		// items: A units of every job, then B units (16-stage units, the last VX_BLT jobs in 4-stage pieces for the tail),
		// then the combines
		if (lane == 0) {
			const int nCsmall = nJ < VX_BLT ? nJ : VX_BLT, nCbig = nJ - nCsmall;
			S.nJ = nJ; S.nCbig = nCbig;
			S.nA = 32 * nJ + 16 * nCbig + 64 * nCsmall; S.nC = (M + 3) >> 2;
			S.nItems = S.nA + S.nC;
		}
	}
	__syncthreads();
}
// plan B (consumer warps): route -> slot, slot -> token, slot -> job, from plan A's scratch (each warp maps the routes it
// ranked, so its base is S.wc[warp][e]); the x producer starts after plan B (it overwrites the scratch)
__device__ __forceinline__ void plan_b(const Params& p, Smem& S) {
	const int tid = threadIdx.x;
	const int R = p.M * 8;
	const int CH = ((R + NC - 1) / NC) * 32;
	const short* rk = reinterpret_cast<const short*>(S.xring + RMAX);
	const int warp = tid >> 5, lane = tid & 31;
	const int i0 = warp * CH, i1 = min(R, i0 + CH);
	for (int i = i0 + lane; i < i1; i += 32) {
		const int e = S.xring[i];
		if (e < 32) {
			const int slot = S.off[e] + S.wc[warp][e] + rk[i];
			S.sor[i] = (short)slot; S.tos[slot] = (short)(i >> 3);
		} else {
			S.sor[i] = (short)-1;
		}
	}
	const int nJ = S.nJ;
	for (int jj = warp; jj < nJ; jj += NCW) {
		const int a = S.jS[jj], n = S.jN[jj];
		for (int q = lane; q < n; q += 32) S.sjob[a + q] = (unsigned char)jj;
	}
}
// combine order (one warp, after plan B): tokens by the latest job (B order) they wait for, no local route first;
// stable, because every CTA must compute the same order (combine item c is tokens tord[4c .. 4c + 3])
__device__ __forceinline__ void plan_tord(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	const int M = p.M, nJ = S.nJ;
	int* kc = &S.wc[0][0];
	for (int i = lane; i < nJ + 2; i += 32) kc[i] = 0;
	__syncwarp();
	constexpr int TPL = (MMAX + 31) / 32;
	int tk[TPL], trk[TPL];
#pragma unroll
	for (int it = 0; it < TPL; ++it) {
		const int t = it * 32 + lane;
		int k = -1;
		if (t < M) {
#pragma unroll
			for (int r = 0; r < 8; ++r) {
				const int s = S.sor[t * 8 + r];
				if (s >= 0) k = max(k, (int)S.bpos[S.sjob[s]]);
			}
		}
		const int key = t < M ? k + 1 : nJ + 1;
		const unsigned m = __match_any_sync(FULL, key);
		const int rk = __popc(m & ((1u << lane) - 1u));
		const int base = kc[key];
		__syncwarp();
		if (rk == 0) kc[key] = base + __popc(m);
		__syncwarp();
		tk[it] = key; trk[it] = base + rk;
	}
	int carry = 0;
	for (int k0 = 0; k0 <= nJ; k0 += 32) {
		const int k = k0 + lane;
		const int c = k <= nJ ? kc[k] : 0;
		int x = c;
#pragma unroll
		for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(FULL, x, d); if (lane >= d) x += t; }
		__syncwarp();
		if (k <= nJ) kc[k] = carry + x - c;
		carry += __shfl_sync(FULL, x, 31);
		__syncwarp();
	}
#pragma unroll
	for (int it = 0; it < TPL; ++it) {
		const int t = it * 32 + lane;
		if (t < M) S.tord[kc[tk[it]] + trk[it]] = (short)t;
	}
}
// ---------------------------------------------------------------- x gather (a slice of the rows per CTA)
// warps 1..15 (480 threads: 16-B pieces t and t + 480 of each 8 KB row) put this CTA's rows into their experts' x tiles
// (row = expert base + the route's rank in its expert), each 16 B (original k 8 t .. 8 t + 7) as 4 bf16 pairs at their
// K-permuted positions; warp 1 then releases the per-expert counters
__device__ __forceinline__ void gather_eg2(const Params& p, Smem& S) {
	const int t = threadIdx.x - 32;
	const int ng = S.ngl, CH = ((p.M * 8 + NC - 1) / NC) * 32;
	const short* rks = reinterpret_cast<const short*>(S.xring + RMAX);
	auto store = [&](int k, int pc, const uint4 v) {
		const int i = S.gl[k], e = S.xring[i], n = S.wc[i / CH][e] + rks[i], np = S.npe[e];
		uint32_t* b = reinterpret_cast<uint32_t*>(p.xg + (size_t)S.xb[e] * HD + (size_t)(pc >> 5) * np * 256 + (n >> 3) * 2048 +
																							 (n & 7) * 8);
		const int lgb = ((pc >> 3) & 3) * 8, opb = 4 * (pc & 7);
		const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
		for (int m = 0; m < 4; ++m) {
			const int lp = pk_lp(opb + m);
			b[((lgb + (lp >> 2)) * 64 + 2 * (lp & 3)) >> 1] = vv[m];
		}
	};
	const bool two = t < 512 - 480;
#pragma unroll 1
	for (int k0 = 0; k0 < ng; k0 += 4) {  // up to 4 rows' loads in flight per thread
		uint4 a[4], b2[4];
#pragma unroll
		for (int q = 0; q < 4; ++q)
			if (k0 + q < ng) {
				const uint4* row = reinterpret_cast<const uint4*>(p.x + (size_t)(S.gl[k0 + q] >> 3) * HD);
				a[q] = __ldg(row + t);
				if (two) b2[q] = __ldg(row + t + 480);
			}
#pragma unroll
		for (int q = 0; q < 4; ++q)
			if (k0 + q < ng) {
				store(k0 + q, t, a[q]);
				if (two) store(k0 + q, t + 480, b2[q]);
			}
	}
	asm volatile("bar.sync 8, %0;\n" ::"n"(NC - 32) : "memory");
	if (t < 32) {
		asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
		for (int k = t; k < ng; k += 32)
			asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + C_DG + S.xring[S.gl[k]]) : "memory");
	}
}
// A / B work item `it` (< S.nA): phase (0 = A unit, 1 = B piece), job, unit (A) or W2 unit r (B), first stage, stages
__device__ __forceinline__ void decode(const Smem& S, int it, int& isB, int& j, int& u, int& s0, int& nst) {
	const int nJ = S.nJ;
	if (it < 32 * nJ) { isB = 0; j = it >> 5; u = it & 31; s0 = 0; nst = 16; return; }
	const int b = it - 32 * nJ, nCbig = S.nCbig;
	isB = 1;
	if (b < 16 * nCbig) { j = b >> 4; u = b & 15; s0 = 0; nst = 16; }
	else { const int x = b - 16 * nCbig; j = nCbig + (x >> 6); u = x & 15; s0 = 4 * ((x >> 4) & 3); nst = 4; }
	j = S.bord[j];  // the B job's position -> job
}
// queue item `it`: its A / B index for decode (>= 0), or -1 - its combine item
__device__ __forceinline__ int map_item(const Smem& S, int it) { return it < S.nA ? it : -1 - (it - S.nA); }
// ---------------------------------------------------------------- producers
__device__ __forceinline__ void wproducer(const Params& p, Smem& S) {
	const int G = gridDim.x;
	const int nItems = S.nItems;
	int it = blockIdx.x, k = 0, ws = 0, wn = 0;
	uint32_t wph = 0;
	for (;;) {
		const int qs = k % NIQ;
		if (k >= NIQ) mbar_wait_p(&S.iqE[qs], ((k / NIQ) & 1) ^ 1);
		S.iq[qs] = it;
		mbar_arrive(&S.iqF[qs]);
		++k;
		if (it >= nItems) break;
		const int nxt = G + atomicAdd(p.ctr + C_CLAIM, 1);
		const int mi = map_item(S, it);
		if (mi >= 0) {
			const unsigned char* src;
			int nst;
			int isB, j, u, s0;
			decode(S, mi, isB, j, u, s0, nst);
			if (!isB) src = p.wA + ((size_t)(S.jE[j] * 32 + u) * 16) * STAGE;
			else src = p.wB + ((size_t)(S.jE[j] * 16 + u) * 16 + s0) * STAGE;
			for (int s = 0; s < nst; ++s) {
				if (wn >= NSW) mbar_wait_p(&S.wE[ws], wph ^ 1);
				if (k == 1 && s == 2) mbar_wait_p(&S.go, 0);  // first item: the rest of the ring after its first x tile
				mbar_expect(&S.wF[ws], STAGE);
				bulk_w(S.ring + ws * STAGE, src + (size_t)s * STAGE, STAGE, &S.wF[ws]);
				++wn;
				if (++ws == NSW) { ws = 0; wph ^= 1; }
			}
		}
		it = nxt;
	}
}
// waits (whole warp) until job j's expert is gathered; every job seen complete in the same poll is marked too, so one
// gpu-scope fence (microseconds under the weight stream) covers many jobs
__device__ __forceinline__ void need_x(const Params& p, const Smem& S, int j, uint32_t (&ok)[JMAX / 32]) {
	if ((ok[j >> 5] >> (j & 31)) & 1u) return;
	const int lane = threadIdx.x & 31, nJ = S.nJ;
	for (;;) {
		uint32_t sat[JMAX / 32];
#pragma unroll
		for (int m = 0; m < JMAX / 32; ++m) {
			const int jj = 32 * m + lane;
			bool s = false;
			if (jj < nJ) s = ld_relaxed(p.ctr + C_DG + S.jE[jj]) >= S.cnt[S.jE[jj]];
			sat[m] = __ballot_sync(FULL, s);
		}
		if ((sat[j >> 5] >> (j & 31)) & 1u) {
			asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
			fence_proxy_async();
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m) ok[m] |= sat[m];
			return;
		}
		__nanosleep(64);
	}
}
// the same for a phase-B item: job j's ybuf rows zeroed (C_DZ) and its phase A done (C_DA), one fence for both
__device__ __forceinline__ void need_b(const Params& p, const Smem& S, int j, uint32_t (&zok)[JMAX / 32], uint32_t (&aok)[JMAX / 32]) {
	const bool zd = (zok[j >> 5] >> (j & 31)) & 1u, ad = (aok[j >> 5] >> (j & 31)) & 1u;
	if (zd && ad) return;
	const int lane = threadIdx.x & 31, nJ = S.nJ;
	for (;;) {
		uint32_t sz[JMAX / 32], sa[JMAX / 32];
#pragma unroll
		for (int m = 0; m < JMAX / 32; ++m) {
			const int jj = 32 * m + lane;
			bool z = false, a = false;
			if (jj < nJ) {
				z = ld_relaxed(p.ctr + C_DZ + jj) >= S.jN[jj];
				a = ld_relaxed(p.ctr + C_DA + jj) >= DA_FULL;
			}
			sz[m] = __ballot_sync(FULL, z);
			sa[m] = __ballot_sync(FULL, a);
		}
		if (((sz[j >> 5] >> (j & 31)) & 1u) && ((sa[j >> 5] >> (j & 31)) & 1u)) {
			asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
			fence_proxy_async();
#pragma unroll
			for (int m = 0; m < JMAX / 32; ++m) { zok[m] |= sz[m]; aok[m] |= sa[m]; }
			return;
		}
		__nanosleep(64);
	}
}
// each item's x tiles (A: the job's gathered rows in its expert's tile; B: its inter rows), one bulk copy per stage on
// the stage's weight barrier
__device__ __forceinline__ void xproducer(const Params& p, Smem& S) {
	const int lane = threadIdx.x & 31;
	mbar_wait_p(&S.gdl, 0);
	const int nItems = S.nItems;
	int k = 0, xs = 0, xn = 0;
	uint32_t xph = 0;
	uint32_t gok[JMAX / 32] = {}, aok[JMAX / 32] = {}, zok[JMAX / 32] = {};
	for (;;) {
		const int qs = k % NIQ;
		mbar_wait_p(&S.iqF[qs], (k / NIQ) & 1);
		const int it = __shfl_sync(FULL, S.iq[qs], 0);
		++k;
		const int mi = it < nItems ? map_item(S, it) : -1;
		if (mi < 0) {
			if (lane == 0) mbar_arrive(&S.iqE[qs]);
			if (it >= nItems) break;
			continue;
		}
		int isB, j, u, s0, nst;
		decode(S, mi, isB, j, u, s0, nst);
		const __nv_bfloat16* src;
		if (!isB) {
			need_x(p, S, j, gok);
			src = p.xg;
		} else {
			need_b(p, S, j, zok, aok);
			src = p.inter;
		}
		const int np = (S.jN[j] + 7) & ~7;
		size_t xstride = (size_t)np * 256;
		if (!isB) {  // the job's rows inside its expert's tile (8-row aligned): stage stride = padded expert rows
			const int e = S.jE[j];
			src += (size_t)S.xb[e] * HD + (size_t)((S.jS[j] - S.off[e]) >> 3) * 2048;
			xstride = (size_t)S.npe[e] * 256;
		} else {
			src += (size_t)S.jX[j] * HD;
		}
		const uint32_t bytes = (uint32_t)np * 512u;
		for (int s = 0; s < nst; ++s) {
			if (xn >= NSX) mbar_wait_p(&S.xE[xs], xph ^ 1);
			if (lane == 0) {
				mbar_expect(&S.wF[xs], bytes);
				bulk_x(S.xring + xs * XSLOT, src + (size_t)(s0 + s) * xstride, bytes, &S.wF[xs]);
				if (k == 1 && s == 0) mbar_arrive(&S.go);
			}
			++xn;
			if (++xs == NSX) { xs = 0; xph ^= 1; }
		}
		__syncwarp();
		if (lane == 0) mbar_arrive(&S.iqE[qs]);
	}
}
// ---------------------------------------------------------------- consumers
// consumer state: per-thread constants (warp-uniform ones via shfl, so descriptors stay in uniform registers), ring positions
struct Cons {
	int lane, warp, wg, wp, g, wt;
	const unsigned char* pc0;
	uint64_t xd0;  // x descriptor base (core matrices)
	int ws, xprev, rs;
	uint32_t wph, rph, scb;
};
// one 256-K stage: per code group lg (64 K), dequantize 4 code words (4 k16 steps) into A fragments, then 4 RS-wgmmas
// as one commit group; one group stays in flight behind the next group's dequant
template <int NTT, bool FIRST>
__device__ __forceinline__ void stage(Smem& S, Cons& c, float (&d)[NTT][4]) {
	// SC6 bias in a register (opaque via p.zero), so (view & mask) | bias is one LOP3 (an immediate bias costs two)
	const uint32_t scb = c.scb;
	const int lane = c.lane, wp = c.wp, g = c.g;
	const int wsu = c.ws;
	const uint32_t wphu = c.wph;
	mbar_wait(&S.wF[wsu], wphu);  // the stage's weights and its x tile
	const unsigned char* pc = c.pc0 + wsu * STAGE;
	const int xsl = wsu;
	const uint32_t xlo0 = (uint32_t)c.xd0 + (uint32_t)(xsl * (XSLOT >> 4));
	const uint32_t xlo = __shfl_sync(FULL, xlo0, 0);
	const uint64_t xd = ((uint64_t)(uint32_t)(c.xd0 >> 32) << 32) | xlo;
	uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
	// the lane pair's 3-word SC6 triple; lane parity picks views lg / lg + 4 of George's tiling
	const uint32_t* ptr3 = reinterpret_cast<const uint32_t*>(pc + 8192 + ((wp * 8 + g) * 2 + ((lane & 3) >> 1)) * 12);
	const uint32_t ta = ptr3[0], tb = ptr3[1], tc = ptr3[2];
	const bool podd = lane & 1;
	uint32_t af[2][4][4];
#pragma unroll
	for (int lg = 0; lg < 4; ++lg) {
		const uint4 cwg = cwn;
		const uint32_t svk = lg == 0 ? (podd ? tc >> 4 : ta * 16u)
											 : lg == 1 ? (podd ? __funnelshift_r(tc, tc, 10) : ta >> 2)
											 : lg == 2 ? (podd ? __byte_perm(ta, tb, 0x7341u) : tb * 4u)
											 :           (podd ? __byte_perm(tc, tb, 0x6250u) : tb >> 6);
		const uint32_t sgk = (svk & 0x03F003F0u) | scb;  // rows g / g + 8, this chunk's block (all 4 words)
		if (lg < 3) cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
		else if (lane == 0) mbar_arrive(&S.wE[wsu]);
#pragma unroll
		for (int js = 0; js < 4; ++js) {
			const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
			uint32_t r0, r1, r2, r3;
			dq4(q, r0, r1, r2, r3);
			af[lg % 2][js][0] = bmul2l(r0, sgk); af[lg % 2][js][1] = bmul2h(r1, sgk);
			af[lg % 2][js][2] = bmul2l(r2, sgk); af[lg % 2][js][3] = bmul2h(r3, sgk);
		}
		wg_fence();
#pragma unroll
		for (int js = 0; js < 4; ++js) {
			const uint64_t dk = xd + (uint64_t)((lg * 4 + js) * 16);  // k16 step: core-matrix layout, +256 B per step
			if (FIRST && lg == 0 && js == 0)
				MMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], dk);
			else
				MMA<NTT>::mma(d, af[lg % 2][js][0], af[lg % 2][js][1], af[lg % 2][js][2], af[lg % 2][js][3], dk);
		}
		wg_commit();
		wg_wait<VX_NGF - 1>();
		// the previous stage's x slot is free once its last group retired: after this stage's group NGF - 2
		if (lg == VX_NGF - 2 && c.xprev >= 0) {
			if (lane == 0) mbar_arrive(&S.xE[c.xprev]);
			c.xprev = -1;
		}
	}
	c.xprev = xsl;
	if (++c.ws == NSW) { c.ws = 0; c.wph ^= 1u; }
}
template <int NTT>
__device__ __forceinline__ void run_stages(Smem& S, Cons& c, int nst, float (&d)[NTT][4]) {
	stage<NTT, true>(S, c, d);
#pragma unroll 1
	for (int s = 1; s < nst; ++s) stage<NTT, false>(S, c, d);
	wg_wait<0>();
	if (c.lane == 0) mbar_arrive(&S.xE[c.xprev]);
	c.xprev = -1;
}
// the per-item counter release goes to the releaser warp: a gpu-scope release in a consumer warp would wait for all of
// its in-flight stores (microseconds under the weight stream) and stall the warpgroup
__device__ __forceinline__ void post_release(Smem& S, Cons& c, int idx, int amount) {
	wg_bar(c.wg);
	if (c.wt == 0) {
		mbar_wait(&S.rlE[c.rs], c.rph ^ 1u);
		S.rl[c.rs] = idx | (amount << 16);
		mbar_arrive(&S.rlF[c.rs]);
	}
	if (++c.rs == NRL) { c.rs = 0; c.rph ^= 1u; }
}
// releases in batches: all posted entries, one gpu-scope fence, then relaxed adds
__device__ __forceinline__ void releaser(const Params& p, Smem& S) {
	int rs = 0;
	uint32_t rph = 0u;
	bool done = false;
	while (!done) {
		mbar_wait_p(&S.rlF[rs], rph);
		int n = 1;
		{
			int r2 = rs + 1;
			uint32_t p2 = rph;
			if (r2 == NRL) { r2 = 0; p2 ^= 1u; }
			while (n < NRL && mbar_test(&S.rlF[r2], p2)) {
				++n;
				if (++r2 == NRL) { r2 = 0; p2 ^= 1u; }
			}
		}
		asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
		for (int k = 0; k < n; ++k) {
			const int v = S.rl[rs];
			if (v < 0) {
				done = true;
			} else {
				asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.ctr + (v & 0xFFFF)), "r"(v >> 16) : "memory");
			}
			mbar_arrive(&S.rlE[rs]);
			if (++rs == NRL) { rs = 0; rph ^= 1u; }
		}
	}
}
// phase-A unit u of job j: 128 gate + 128 up rows (interleaved 8-row groups) x 4096 K; SwiGLU into the job's inter tile
// (the next phase's x layout, K-permuted)
template <int NTT>
__device__ __forceinline__ void epi_a(const Params& p, Smem& S, Cons& c, int j, int u, const float (&d)[NTT][4]) {
	const int lane = c.lane, wg = c.wg, wp = c.wp, g = c.g;
	const int N = S.jN[j], np = (N + 7) & ~7;
	const float epa = S.gsa[S.jE[j]];
	const int col0 = 128 * u + 32 * wg + 8 * wp + g, col = pk_col(col0);
	__nv_bfloat16* ib = p.inter + (size_t)S.jX[j] * HD + (size_t)(col >> 8) * np * 256 + ((col & 255) >> 3) * 64 + (col & 7);
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int n = nt * 8 + 2 * (lane & 3) + h;
			if (n < N) {
				const float gt = d[nt][h] * epa, up = d[nt][2 + h] * epa;
				const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
				ib[(n >> 3) * 2048 + (n & 7) * 8] = __float2bfloat16_rn(v);
			}
		}
	}
	post_release(S, c, C_DA + j, 4);
}
// phase-B piece of W2 unit r of job j (nst stages from its first): red.add into the job's ybuf rows (fp32)
template <int NTT>
__device__ __forceinline__ void epi_b(const Params& p, Smem& S, Cons& c, int j, int r, int nst, const float (&d)[NTT][4]) {
	const int lane = c.lane, wg = c.wg, wp = c.wp, g = c.g;
	const int N = S.jN[j], slot0 = S.jS[j];
	const float epb = S.gsb[S.jE[j]];
	const int n0 = 256 * r + 64 * wg + 16 * wp + g;
	float* yb = p.ybuf + (size_t)slot0 * HD + n0;
#pragma unroll
	for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
		for (int h = 0; h < 2; ++h) {
			const int n = nt * 8 + 2 * (lane & 3) + h;
			if (n < N) {
				red_add_f32(yb + (size_t)n * HD, d[nt][h] * epb);
				red_add_f32(yb + (size_t)n * HD + 8, d[nt][2 + h] * epb);
			}
		}
	}
	post_release(S, c, C_DB + j, nst);
}
// one work item: the stage loop (one code copy per NTT for both phases: the hot code stays small, so the first items
// after the L2 flush fetch less of it), then the phase's epilogue
template <int NTT>
__device__ __forceinline__ void item(const Params& p, Smem& S, Cons& c, int isB, int j, int u, int nst) {
	float d[NTT][4];
	run_stages<NTT>(S, c, nst, d);
	if (isB) epi_b<NTT>(p, S, c, j, u, nst, d);
	else epi_a<NTT>(p, S, c, j, u, d);
}
// combine item c: tokens tord[4c .. 4c + 3], one per warpgroup.
// out = (1 + w) * sum_k g_k r_k y_k, r_k = rsqrt(mean((y_k (1 + w))^2) + eps)
__device__ __forceinline__ void combine(const Params& p, Smem& S, int c) {
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3, wt = tid & 127;
	const int ti = c * 4 + wg;
	if (ti >= p.M) return;
	const int t = S.tord[ti];
	float4 acc[8];
#pragma unroll
	for (int m = 0; m < 8; ++m) acc[m] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
	for (int k = 0; k < 8; ++k) {
		const int s = S.sor[t * 8 + k];
		if (s < 0) continue;
		const int J = S.sjob[s];
		if (lane == 0) { while (ld_acquire(p.ctr + C_DB + J) < DB_FULL) __nanosleep(64); }
		__syncwarp();
		const float gw = __ldg(p.tw + t * 8 + k);
		const float* y = p.ybuf + (size_t)s * HD + 4 * wt;
		float4 v[8];
#pragma unroll
		for (int m = 0; m < 8; ++m) v[m] = __ldcg(reinterpret_cast<const float4*>(y + 512 * m));
		float ss = 0.f;
#pragma unroll
		for (int m = 0; m < 8; ++m) {
			const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(p.normw + 4 * wt + 512 * m));
			const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w2.x), b = *reinterpret_cast<const __nv_bfloat162*>(&w2.y);
			const float z0 = v[m].x * (1.f + __low2float(a)), z1 = v[m].y * (1.f + __high2float(a));
			const float z2 = v[m].z * (1.f + __low2float(b)), z3 = v[m].w * (1.f + __high2float(b));
			ss += z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
		}
#pragma unroll
		for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(FULL, ss, o);
		if (lane == 0) S.red[wg][wp] = ss;
		wg_bar(wg);
		const float tot = S.red[wg][0] + S.red[wg][1] + S.red[wg][2] + S.red[wg][3];
		wg_bar(wg);
		const float sc = gw * rsqrtf(tot * (1.f / HD) + 1e-8f);
#pragma unroll
		for (int m = 0; m < 8; ++m) {
			acc[m].x += sc * v[m].x; acc[m].y += sc * v[m].y; acc[m].z += sc * v[m].z; acc[m].w += sc * v[m].w;
		}
	}
	__nv_bfloat16* o = p.out + (size_t)t * HD + 4 * wt;
#pragma unroll
	for (int m = 0; m < 8; ++m) {
		const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(p.normw + 4 * wt + 512 * m));
		const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w2.x), b = *reinterpret_cast<const __nv_bfloat162*>(&w2.y);
		const __nv_bfloat162 r0 = __floats2bfloat162_rn(acc[m].x * (1.f + __low2float(a)), acc[m].y * (1.f + __high2float(a)));
		const __nv_bfloat162 r1 = __floats2bfloat162_rn(acc[m].z * (1.f + __low2float(b)), acc[m].w * (1.f + __high2float(b)));
		uint2 v;
		v.x = *reinterpret_cast<const uint32_t*>(&r0); v.y = *reinterpret_cast<const uint32_t*>(&r1);
		*reinterpret_cast<uint2*>(o + 512 * m) = v;
	}
}
__device__ __forceinline__ void consumer(const Params& p, Smem& S) {
	Cons c;
	c.lane = threadIdx.x & 31;
	c.warp = __shfl_sync(FULL, (int)threadIdx.x >> 5, 0);
	c.wg = c.warp >> 2; c.wp = c.warp & 3; c.g = c.lane >> 2; c.wt = threadIdx.x & 127;
	c.pc0 = S.ring + c.wg * PIECE;
	c.xd0 = wg_desc(smem_u32(S.xring), 128, 4096);
	c.ws = 0; c.xprev = -1; c.wph = 0u; c.rs = 0; c.rph = 0u;
	c.scb = 0x60006000u + ((uint32_t)p.zero & (uint32_t)c.lane);
	const int nA = S.nA, nItems = S.nItems;
	bool tok = false;
	int qs = 0;
	uint32_t qph = 0u;
#pragma unroll 1
	for (;;) {
		mbar_wait(&S.iqF[qs], qph);
		const int it = __shfl_sync(FULL, S.iq[qs], 0);
		__syncwarp();
		if (c.lane == 0) mbar_arrive(&S.iqE[qs]);
		if (++qs == NIQ) { qs = 0; qph ^= 1u; }
		if (it >= nItems) break;
		const int mi = map_item(S, it);
		if (mi >= 0) {
			int j, a, b, nst, s0;
			decode(S, mi, b, j, a, s0, nst);
			const int ntt = __shfl_sync(FULL, (S.jN[j] + 7) >> 3, 0);
#define VX_CASE(n) case n: item<n>(p, S, c, b, j, a, nst); break;
			switch (ntt) {
				VX_CASE(1) VX_CASE(2) VX_CASE(3) VX_CASE(4) VX_CASE(5) VX_CASE(6) VX_CASE(7) VX_CASE(8)
				default: break;
			}
#undef VX_CASE
		} else {
			if (!tok) { mbar_wait(&S.tordy, 0); tok = true; }
			combine(p, S, -1 - mi);
		}
	}
	// end marker for the releaser (all four warpgroups arrive, so it fires after every earlier release was posted)
	if (c.wt == 0) {
		mbar_wait(&S.rlE[c.rs], c.rph ^ 1u);
		S.rl[c.rs] = -1;
		mbar_arrive(&S.rlF[c.rs]);
	}
}
}  // namespace vx
extern "C" __global__ void __launch_bounds__(vx::NTL, 1) vx_moe(const __grid_constant__ vx::Params p) {
	using namespace vx;
	extern __shared__ __align__(1024) unsigned char smem_raw[];
	Smem& S = *reinterpret_cast<Smem*>(smem_raw);
	const int tid = threadIdx.x, warp = __shfl_sync(FULL, tid >> 5, 0), lane = tid & 31;
	if (tid == 0) {
		// wF: the stage's weight copy + its x tile (two expect-tx arrivals)
		for (int i = 0; i < NSW; ++i) { mbar_init(&S.wF[i], 2); mbar_init(&S.wE[i], NCW); }
		for (int i = 0; i < NSX; ++i) mbar_init(&S.xE[i], NCW);
		for (int i = 0; i < NIQ; ++i) { mbar_init(&S.iqF[i], 1); mbar_init(&S.iqE[i], NCW + 1); }
		mbar_init(&S.tordy, 1);
		mbar_init(&S.gdl, 1);
		mbar_init(&S.go, 1);
		S.ngl = 0;
		for (int i = 0; i < NRL; ++i) { mbar_init(&S.rlF[i], 4); mbar_init(&S.rlE[i], 1); }
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	asm volatile("griddepcontrol.wait;\n" ::: "memory");
	plan_a(p, S);
	// registers: the producer warpgroup gives most of its share to the consumers (their stage loops spill at 96); the two
	// role branches never rejoin (each ends with its own barrier-0 arrival), so ptxas allocates each with its own limit
	if (warp < NCW) {
		plan_b(p, S);
		asm volatile("bar.arrive 6, %0;\n" ::"n"(NC + 32) : "memory");
		cons_bar();
		if (tid == 0) mbar_arrive(&S.gdl);  // gathered in plan A; plan B is done with the scratch: the x producer may start
		asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(VX_REGS));
		consumer(p, S);
		__syncwarp();
		asm volatile("bar.sync 0, %0;\n" ::"n"(NTL) : "memory");
		if (tid == 0) {
			asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
			__threadfence();
			const int old = atomicAdd(p.ctr + C_EXIT, 1);
			if (old == (int)gridDim.x - 1) {  // the last CTA out resets the counters for the next launch
				__threadfence();
				const int nJ = S.nJ;
				p.ctr[C_CLAIM] = 0;
				for (int j = 0; j < nJ; ++j) { p.ctr[C_DA + j] = 0; p.ctr[C_DB + j] = 0; p.ctr[C_DG + j] = 0; p.ctr[C_DZ + j] = 0; }
				for (int e = nJ; e < 32; ++e) p.ctr[C_DG + e] = 0;
				__threadfence();
				p.ctr[C_EXIT] = 0;
			}
		}
	} else {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(VX_PREGS));
		if (warp == NCW) {
			if (lane == 0) wproducer(p, S);
		} else if (warp == NCW + 1) {
			xproducer(p, S);
		} else if (warp == NCW + 3) {
			if (lane == 0) releaser(p, S);
		} else {
			asm volatile("bar.sync 6, %0;\n" ::"n"(NC + 32) : "memory");
			plan_tord(p, S);
			__syncwarp();
			if (lane == 0) mbar_arrive(&S.tordy);
			// zero the ybuf rows of this CTA's gathered slots (phase B red.adds into them), off the consumers' path
			const int ng = S.ngl;
			for (int k = 0; k < ng; ++k) {
				float4* y = reinterpret_cast<float4*>(p.ybuf + (size_t)S.sor[S.gl[k]] * HD);
				for (int i = lane; i < HD / 4; i += 32) y[i] = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			__syncwarp();
			for (int k = lane; k < ng; k += 32) red_release(p.ctr + C_DZ + S.sjob[S.sor[S.gl[k]]], 1);
		}
		__syncwarp();
		asm volatile("bar.sync 0, %0;\n" ::"n"(NTL) : "memory");
	}
}
extern "C" __global__ void vx_query(long long* q) {
	q[0] = (long long)sizeof(vx::Smem);
	q[1] = vx::NTL;
	q[2] = vx::C_N;
	q[3] = vx::RMAX;
	q[4] = vx::JMAX;
}
"""


def _vx_mma_src(nmax=8):
	"""vx's register-operand wgmma wrappers MMA<NTT>::mma0 / mma (m64nNk16, N = 8 NTT; mma0 overwrites the accumulators,
	mma adds to them)."""
	out = ["template <int NTT> struct MMA;"]
	for n in range(1, nmax + 1):
		dr = ", ".join(f"%{i}" for i in range(4 * n))
		ar = ", ".join(f"%{4 * n + i}" for i in range(4))
		out.append(f"template <> struct MMA<{n}> {{")
		for name, acc, mode in (("mma0", 0, "="), ("mma", 1, "+")):
			ds = ", ".join(f'"{mode}f"(d[{i // 4}][{i % 4}])' for i in range(4 * n))
			out.append(f"\tstatic __device__ __forceinline__ void {name}(float (&d)[{n}][4], uint32_t a0, uint32_t a1, uint32_t a2, "
				f"uint32_t a3, uint64_t desc) {{\n\t\tasm volatile(\"wgmma.mma_async.sync.aligned.m64n{8 * n}k16.f32.bf16.bf16 "
				f"{{{dr}}}, {{{ar}}}, %{4 * n + 4}, {acc}, 1, 1, 0;\\n\"\n\t\t\t\t\t\t\t: {ds} : \"r\"(a0), \"r\"(a1), "
				f"\"r\"(a2), \"r\"(a3), \"l\"(desc));\n\t}}")
		out.append("};")
	return "\n".join(out) + "\n"


_cu_add("vx", _VX_CU.replace("// @VX_MMA@\n", _vx_mma_src()), ["vx_moe", "vx_query"], ["-std=c++17"])
_VX_RANGE = (128, 256)
_VX_BANKS = {}
_VX_WRAP = {}
_VX_STATS = {}
_VX_S4 = _gm_s4_cols()


def _vx_perm(K, dev):
	"""Logical K position -> original: within each 64-K chunk, logical 64c + 16s + 8q + 2t + e holds original
	64c + 16t + 4s + 2q + e, so a lane's four k16 steps of a chunk read one 16-value scale block per row."""
	k = torch.arange(K, device=dev)
	c, r = k // 64, k % 64
	s, r2 = r // 16, r % 16
	q, r3 = r2 // 8, r2 % 8
	t, e = r3 // 2, r3 % 2
	return 64 * c + 16 * t + 4 * s + 2 * q + e


def _vx_copy(codes, sf, rows, base):
	"""One expert's vx unit copy: s4-precoded words of the K-permuted nibbles, then per warp and row group the SC6
	fields of a lane pair (t, t ^ 1) as one 3-word triple of George Wu's 8-view tiling (view lg + 4 (t & 1)); per 256-row
	unit and 256-K stage 4 x (8192 + 768) B."""
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nib = nib[:, _vx_perm(nib.shape[1], nib.device)]
	nb, nub = R // 16, R // 256
	n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
	word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
	for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
		for up in range(2):
			code = n[..., h, q, up]
			for b in range(4):
				word ^= ((code >> b) & 1) * _VX_S4[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)
	w = word.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows).to(torch.int64) - base
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 2, 2)                     # unit, q, warp, h, g, stage, lg, t>>1, t&1
	f = s.permute(0, 5, 1, 2, 4, 7, 8, 6, 3).contiguous()        # unit, stage, q, warp, g, t>>1, t&1, lg, h
	words = torch.zeros(f.shape[:6] + (3,), dtype=torch.int64, device=f.device)
	for (v, h, kb), (wd, bit) in _WG6_PLACE.items():
		words[..., wd] |= ((f[..., v // 4, v % 4, h] >> kb) & 1) << bit
	words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
	sc = words.contiguous().view(torch.uint8).view(nub, 16, 4, 768)
	return torch.cat([cb, sc], dim=3).contiguous().view(-1)


class _vx_Params(_px_ct.Structure):
	_fields_ = [(n, _px_ct.c_uint64) for n in ("wA", "wB", "gsA", "gsB", "normw", "x", "ids", "tw", "xg", "inter", "ybuf",
		"ctr", "out")] + [(n, _px_ct.c_int32) for n in ("M", "lo", "nloc", "zero")]


class _vx_Bank:
	"""vx's unit copies (the 32 local experts), folded global scales, workspaces and kernel handles."""

	def __init__(self, weights, dev):
		I = weights["w13"].shape[1] // 2
		H = weights["w2"].shape[1]
		rb = torch.arange(I // 8, device=dev)
		g = torch.arange(8, device=dev)
		rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
		rowsB = torch.arange(H, device=dev)
		bA = [_wg6_base(weights["w13_sf"][e]) for e in range(LOCAL_EXPERTS)]
		bB = [_wg6_base(weights["w2_sf"][e]) for e in range(LOCAL_EXPERTS)]
		if any(b is None for b in bA + bB):
			raise RuntimeError("vx: block scales outside one 6-bit window")
		self.wA = torch.cat([_vx_copy(weights["w13"][e], weights["w13_sf"][e], rowsA, bA[e]) for e in range(LOCAL_EXPERTS)])
		self.wB = torch.cat([_vx_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, bB[e]) for e in range(LOCAL_EXPERTS)])
		fA = torch.tensor([2.0 ** (b // 8 - 8) for b in bA], dtype=torch.float32, device=dev)
		fB = torch.tensor([2.0 ** (b // 8 - 8) for b in bB], dtype=torch.float32, device=dev)
		self.gsA = (weights["w13_gs"][:LOCAL_EXPERTS].float().view(-1) * fA).contiguous()
		self.gsB = (weights["w2_gs"][:LOCAL_EXPERTS].float().view(-1) * fB).contiguous()
		self.normw = weights["post_expert_norm"].contiguous()
		self.f, qf = _cu_handles("vx")
		q = torch.zeros(8, dtype=torch.int64, device=dev)
		_px_launch(qf, (1, 1, 1), 1, 0, [("u64", q.data_ptr())])
		torch.cuda.synchronize()
		self.smem, self.ntl, cn, rmax, jmax = q.cpu().tolist()[:5]
		if rmax < 8 * _VX_RANGE[1]:
			raise RuntimeError(f"vx build: rmax {rmax}")
		_px_ok(_px_cu.cuFuncSetAttribute(self.f, _px_A.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(self.smem)))
		rows = rmax + 8 * jmax
		self.xg = torch.zeros(rows * D_EXPERT, dtype=torch.bfloat16, device=dev)
		self.inter = torch.zeros(rows * D_EXPERT, dtype=torch.bfloat16, device=dev)
		self.ybuf = torch.zeros(rmax * D_EXPERT, dtype=torch.float32, device=dev)
		self.ctr = torch.zeros(cn, dtype=torch.int32, device=dev)
		self.grid = torch.cuda.get_device_properties(dev).multi_processor_count
		self.ok = False

	def run(self, x, ids, tw, out, lo, nloc, pdl=False):
		p = _vx_Params(self.wA.data_ptr(), self.wB.data_ptr(), self.gsA.data_ptr(), self.gsB.data_ptr(), self.normw.data_ptr(),
			x.data_ptr(), ids.data_ptr(), tw.data_ptr(), self.xg.data_ptr(), self.inter.data_ptr(),
			self.ybuf.data_ptr(), self.ctr.data_ptr(), out.data_ptr(), x.size(0), lo, nloc, 0)
		_px_launch(self.f, (self.grid, 1, 1), self.ntl, self.smem, [("blob", (p, _px_ct.addressof(p)))], pdl=bool(pdl))


class _vx_Route:
	"""The base build's ext for one token count, with vx when this device carries a checked vx bank."""

	def __init__(self, base):
		self.base, self.pdl = base, 0

	def okc_set_pdl(self, on):
		self.pdl = 1 if on else 0
		self.base.okc_set_pdl(on)

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		b = _VX_BANKS.get(x.device.index)
		if (b is None or not b.ok or lo != 0 or nloc != LOCAL_EXPERTS or not _VX_RANGE[0] <= x.size(0) <= _VX_RANGE[1]
			or not (x.is_contiguous() and ids.is_contiguous() and tw.is_contiguous() and out.is_contiguous())):
			return self.base.okc_run(w, scratch, x, ids, tw, out, lo, nloc, grid)
		b.run(x, ids, tw, out, lo, nloc, self.pdl)


_vx_previous_moe = _moe


def _moe(M=None):
	ext = _vx_previous_moe(M)
	if ext is None or M is None or not _VX_RANGE[0] <= M <= _VX_RANGE[1]:
		return ext
	r = _VX_WRAP.get(id(ext))
	if r is None or r.base is not ext:
		r = _VX_WRAP[id(ext)] = _vx_Route(ext)
	return r


def _vx_selftest(weights, bank, dev):
	"""vx against the FP64 product (_gm_reference) at T = 128 / 256: broad routings and ones with 2 / 3 hot experts (jobs
	split above 64 tokens), each twice."""
	cases, runs = [], []
	for T, hot in ((128, 0), (128, 2), (256, 0), (256, 2), (256, 3)):
		x, lids, tw = _mx_inputs(T, dev, 20261104 + 10 * T + hot, hot)
		got = []
		for _ in range(2):
			out = torch.full((T, D_EXPERT), float("nan"), device=dev, dtype=torch.bfloat16)
			bank.run(x, lids, tw, out, 0, LOCAL_EXPERTS)
			got.append(out)
		cases.append((x, lids, tw))
		runs.append((T, hot, got))
	torch.cuda.synchronize()
	refs = _gm_reference(weights, cases)
	res = []
	for (T, hot, got), ref in zip(runs, refs):
		for o in got:
			rel = float((o.double() - ref).norm() / ref.norm().clamp_min(1e-300)) if bool(torch.isfinite(o).all()) \
				else float("inf")
			res.append((T, hot, rel))
	return res


_vx_previous_prepare = prepare


def prepare(weights):
	st = _vx_previous_prepare(weights)
	t = dict(res=[], error=None)
	dev = weights["w13"].device
	try:
		bank = _vx_Bank(weights, dev)
		t["res"] = _vx_selftest(weights, bank, dev)
		bank.ok = bool(t["res"]) and all(r <= _MX_TOL for _, _, r in t["res"])
		if bank.ok:
			_VX_BANKS[dev.index] = bank
	except Exception as ex:  # noqa: BLE001  (moe_main keeps these sizes)
		t["error"] = repr(ex)[:200]
	on = dev.index in _VX_BANKS
	worst = max((r for _, _, r in t["res"]), default=float("nan"))
	print(f"vx route: T {_VX_RANGE[0]}-{_VX_RANGE[1]}: {'vx' if on else 'OFF -> moe_main'} max_rel={worst:.2e}"
		f" ({len(t['res'])} runs)" + (" error " + t["error"] if t["error"] else ""), flush=True)
	_VX_STATS.update(t, on=on)
	torch.cuda.synchronize()
	return st
