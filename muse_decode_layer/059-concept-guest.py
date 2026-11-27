# okc: problem=muse_decode_layer
# E4 cbns decode port (gen_dlcbns.py --file on dn_b2_dd.py 4d575062ad28): moe-C's cbns in D1_ / D1K_'s combine_big2 (the token's occupied slots only; bitwise; D1__ext / D1K__ext renamed +_e4cbnf, PyInit_*-only).
# E3 wrap fix (gen_wrap.py, T-1209): wrap-safe small-path cross-call counters (every call adds 256; round = old >> 8) on dn_b2_s5k_slim.py 592a579b15bc (rdiv).
# moe-N dn_b2_s5k_slim: dn_b2_gv8_slim.py (29959728fc64) + gen_s5k.py: T 17..32 gemm1 (kp32's gemm_t2v<0, 1, 16>) on w1S, W13 tiles with every block-scale code >= 0x60 in the board's 5-bit layout (S5F loops; other tiles unchanged).
# bf16-C rider gv8 (gen_dl_gv8.py on decode slim 0ffba1cfcb5c): qkv_gate at T 2..8 on bfC_gvqr's gv kernel (chenwainuo Apache-2.0, per-row windows) with PDL
# attention-C vffdl: d1_q5at_kp32c.py (553d788e4ca6) + attention-D's vf-flat from atD_ffs3.py (821c0c9dcb44) for full-attention verify at 9-33 requests, PDL form (gen_dl_vffpdl.py); every other config routes as before.
# D1 kp32 (compose_kp32c.py on a1fdded67c2f): T 17..32 big path on D1K's KPERM banks (w1K, w2UK = w2K in gemm_t2w's layout; route_gather_f4 writes xg in the KPERM order).
# bf16-N xspf (gen_dl_xspf.py on 2a56ee6e7485): the T = 128 unpooler (q_cz) with the XS pair exchange and an L2 prefetch of the post-FFN boundary's stream slice and vectors behind its last weight copy; outputs bitwise.
# bf16-C rider dlzrk (gen_dlzrk.py, QZS block d96d9a7438ad full): QZS K-split remainder on the reducing rank at CS 3; renamed build relinked PyInit_*-only
# D1 g2ws (compose_g2ws.py on e03c4fa76407): gemm1's split-K ws rows offset past gated gemm2's rows (g2g / g2t aliasing fix; host-only).
# D1 g2t (compose_g2t.py on 33a38b01b07b): T 17..32 gemm_t2w gated per gemm1 chunk instead of the whole gemm1 grid (g2g's gemm1 signals, identity map, counters zeroed by route_gather_f4).
# D1 g2g (compose_g2g.py on b508974d6d70): T > 32 gemm2 gated per gemm1 entry instead of the whole gemm1 grid (moe-C's cxi, static items; kpa3 map from route_gather_k2).
# E4 bzq v2: mda_dl_q5at.py.s1.tmp (dbd470f5a6d9) + T = 1 post-FFN boundary resident beside moe_m1 (32-register bnz copy), its branch sums red.add'ed in FP64 by moe_m1's unpooler CTAs (ops/clean-max/E4/bzr/gen_bzq.py --v 2 --file).
# E4 mut: mda_dl_q5ar.py (67ce0dd76464) + moe_m1's T = 1 unpooler slice dot products transposed (each thread's own 8 combined columns from registers, rows read once; ops/clean-max/E4/mut/gen_mut.py --file).
# D1 rtsafe (compose_rtsafe.py on 91a0f58294a7; --t32: route_gather_f4 only): the route kernels' norm warps wait for the predecessor grid before reading the pooler's rows (no reliance on its trigger point; bitwise).
# D1 cmb (compose_cmb.py on 4b231b59b1d4; mode 0x0004): the T <= 32 combine split by columns over a CS-CTA cluster (bitwise: the original warps' partials exchanged through distributed shared memory).
# D1 rtk2 (compose_rtk2.py on 48bee74831b9): T > 32 route kernel route_gather_k2 in D1K__ext (block 0 writes BigMeta / meta1 with 32 warps; 2 tokens per row block, norm warps never wait; exclusive SM).
# attention-C a9sv4off: mda_dl_q5ap.py.s1.tmp (c44a8ddb110f) + gen_dl_a9sv4off.py: A9's sv4 removed (comb_sv, sv4_kernel; wrong at q_len < 8, its only configs here), which now take A9's FA3 call; every other config routes as before.
# attention-C a9prune2: mda_dl_q5ao.py (d5b22aff5175) + gen_dl_a9prune2.py: A9 without the kernels only page sizes that aren't a power of two or batch > 512 reached (attn_kernel, comb_vsl, combine_fbal, fbal_kernel, sv_kernel, vsl_kernel), their host functions, helpers and Python paths; those configs now run A9's FA3 call or attention_full; every config with a power-of-two page size and batch <= 512 routes as before.
# D1 rtx (compose_rtx.py on 75866aa28494): T >= 64 routing on bf16-A's rrx2 selection in D1K__ext (4 warps per CTA; same winners, order and FP32 arithmetic as routing_hl).
# D1 rtf4 (compose_rtf4.py on 09fe0bc37a1a): T <= 32 route kernel route_gather_f4 (4 routes per row CTA; the row's norm in parallel with the slot search; BigMeta by match_any counts and one warp).
# E2 dq lean (gen_e2dq.py on 8e8d8c457067): qkv T 128 on a packed W; o T 128 at (128, 64, 8); bitwise.
# E3 v4: mda_dl_q5am.py (86264e1fd058) + moe_m1 / moe_mf y flushes by red.v4 in a row-permuted w2t (moe-C's v4f order, rebuilt in place last) (ops/clean-max/E3/gen_v4dl.py --file).
# E3 rw2 mode 1: mda_dl_q5al.py (38fd205d4905) + T = 1 moe_m1 start from routing_lid_pw2's routing word, x row + norm weights by TMA ahead of the weight stages (ops/clean-max/E3/gen_rw2.py 1 --file).
# D1 g2lx (compose_g2lx.py on 4d82e1984624): T > 32 gemm2 splits the last x remainder tiles at s == 1 (T 128: no hot tile computed twice; cheap pieces); D1K__ext only.
# attention-C a9prune: mda_dl_q5al.py.s2.tmp (57ef69b68b97) + gen_dl_a9prune.py: A9 without the kernels no dispatch reaches (dsc_kernel, dsq2_kernel, dsx8c_kernel, verify5_kernel, verify_kernel), their host functions and helpers; routing unchanged.
# D1 kperm + kpa (compose_kpa3.py on dd2da8a2472f): T > 32 big path with KPERM scale sharing (moe-C's consumer edits and bank layouts, D1's normalized KPERM row copy) and gemm1 tail absorption (wide hot pairs: N 80, or 88 as 64 + 24) in D1K__ext; w1K / w2K / b_meta1 allocated last. KPERM idea: team alygg77's public KPERM3 (Apache-2.0), no code of theirs.
# D1 bpw (compose_bpw.py on 2a3b1edd090e): T 16 / 32 gemm2 on gemm1's consumer (w2U, gemm_t2w stream-K, combine from ws) in D1__ext.
# prefill-C er_int (gen_er_int.py on 284840cad837): early route at T 16 (R v5 route words) = bf16-A gen_dl_erp.py e9ac7fbc1cdc (PRT 2) + prefill-C er_src.py fcd43936d8e8 (R) + moe_decode-B compose_er_g1.py a116f1537494 (gemm_t2v_er + moe_big3e), wired in kernel_fn.
# bf16-C czef: + gen_dl_czef.py (BFCZ, the verify-16 unpooler: weight copies with an L2 evict_first cache hint)
# attention-C dsxpw (--kv post): mda_dl_q5aa.py.s1.tmp (8db3d3c75454) + gen_dl_dsxpw.py: decode-16 sliding dsx8ch issues seq_lens -> page table before its PDL wait (bitwise).
# attention-C svhw (late trigger): mda_dl_q5z.py.s2.tmp (ae3d5beaceed) + gen_dl_svhw.py: verify-1 sliding svh issues seq_lens -> page table -> cached-key gathers before its PDL wait (bitwise).
# moe-C mft3: mda_dl_q5x.py (a66f78ed4a62) + gen_mft.py 3: moe_mf (T 2..8) fires launch_dependents right after the combine CTAs issue their y loads (was: right after its PDL wait), so the unpooler zrow's pre-wait weight stages start while those loads are in flight; M__ext renamed *_mft3; outputs unchanged.
# attention-C gsf: mda_dl_q5x.py.s2.tmp (70416a33aeff) + gen_dl_gsf.py: the gate split at decode-1 full (fb1_ng writes FP32 normed rows without the gate; o = Z_gated_o).
# attention-C zgx3: + gen_dl_zgx3.py (Z_ GX 3: fb1's dividing gate staging for the decode-1 full split; Z_gated_o_div; additions only)
# bf16-C twmf: verify-1 router warm-up by real TMA loads (gen_dl_twmf.py v2 on mda_dl_q5w.py d4fd5267cd14)
# attention-C gs: mda_dl_q5w.py.s1.tmp (d124d0a45233) + gen_dl_gs.py: decode-1 sliding qkv gate split (QCG_ on rows 0-1279, gate rows on a side stream; dsch_ng writes FP32 normed rows without the gate; o = bf16-A's Z_gated_o); outputs bitwise == base.
# mdb g1t (moe_decode-B): mda_dl_q5v.py.s1.tmp (274ada99d009) + compose_g1t.py: gemm1 (RAW == 1) triggers its dependents after its moved PDL wait.
# mdb rlt6 (moe_decode-B): mda_dl_q5u.py (9db595d77c9c) + compose_rlt6.py: route_gather_n's table-block BigMeta without the per-warp hot-limit divisions at T <= 32 (two divisions otherwise) and with the totals in warp 0 only.
# bf16-C gen_dl_pre3.py --epi: T 32 o zrow on its own instance with the 228 KB smem carveout (prt T 32 enters during the boundary); + pre2's PRT epilogue (no aliasing); outputs bitwise == base; zrow suffix _pre3b
# mdb g1s (moe_decode-B): mda_dl_q5t.py (5c26a4487bf4) + compose_g1s.py: gemm1's PDL wait after its prologue + one-round-trip item-0 metadata in its producer; outputs unchanged.
# ---------------------------------------------------------------------------------------------------------------------
# This file contains parts of muse_bf16_proj.py from https://github.com/vjeux/okc-2026, commit f35a41e
# (f35a41ee1c13e316dabbf772830d47b23b453393, file sha256 c1dd241c0c08b42f...), by vjeux.
# Licensed under the Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0 (its text: the constant _LICENSE_VJEUX
# in this file). Those parts are the section between the BEGIN / END vjeux okc-2026 f35a41e muse_bf16_proj.py markers below.
# Changes Concept (T-1209) made to those parts:
#   - only the m = 1 compressed GEMV is kept: esc_delta, cg_hib and cgemv_kernel (verbatim apart from the changes below); the module's
#     other kernels, its packs, its prepare and its dispatch are not included
#   - (bf16-C c23, Oct 28) cgemv_kernel takes an optional per-row exponent base (rbase, one byte per weight row): each thread
#     forms its rows' bases once (b4r) and decodes with them instead of base4; with rbase the escape warp reads each escape's exact
#     FP32 correction from the table instead of forming it from the bits and the matrix base
#   - (prefill-A, Oct 29) griddepcontrol.launch_dependents at kernel entry, so the PDL-launched attention after the qkv projection
#     can start while it runs
#   - built as this file's own extension QCG__ext with a Concept host launcher (qcg_run: a stream-ordered launch, no PDL attribute,
#     of the K 8192 / 2 rows / 256 threads instantiation), called through QCG_run from the dispatch in Q_kernel_fn for qkv_gate at
#     T = 1 (after the END marker)
# Everything outside that section is Concept's own code.
# ---------------------------------------------------------------------------------------------------------------------
# prefill-A qcg: + gen_dl_qcg.py --variant=t (component QCG_: the public vjeux/okc-2026 f35a41e cgemv with bf16-C's per-row windows (Apache-2.0, license block above) for qkv_gate at T = 1)
# mdb rlt4 (moe_decode-B): mda_dl_q5t.py.s1.tmp.b (95ff96198a8c) + compose_rlt4.py: route_gather_n's wcnt zeroed before the wait, early ws zero shares, per-warp expert offsets, per-warp BigMeta writes in the table block, which exits after its slot tables.
# mdb rlt2 (moe_decode-B): mda_dl_q5t.py.s1.tmp.a (dbd0de24e3d8) + compose_rlt2.py: rsc2_zero shares in 32-bit, the table block's chunk order / hot limit by all warps, row copies spread over 8 half-CTAs per token at T <= 32 (rsp).
# mdb rlt (moe_decode-B): mda_dl_q5s.py (4ea2cd5076f8) + compose_rlt.py: route_gather_n's tables written by the last (row-less) block; row CTAs skip the chunk order and hot limit.
# ---------------------------------------------------------------------------------------------------------------------
# This file contains the cuBLASLt plan extension of https://github.com/NathenFernandes/muse-bf16-proj, commit 86aff75e6aca (branch
# 'solution'), file submission.py (sha256 111630ff363e...), its tt_lt__LT_CPP: the LT_CPP string constant of component LT_.
# Copyright (c) 2026 Nathen Fernandes, MIT License; the license text is the _LICENSE_NATHEN constant in component LT_.
# Changes Concept (T-1209, bf16-A, Oct 28 2026) made to it:
#   - epilogue bit 2 selects an FP32 C / D matrix (descriptor and algo types), bit 1 the bias epilogue (was: any nonzero)
#   - built by this file's _bg_load as extension okc_dl_lt_v12; its Plan / Context classes are used by LT_prepare / LT_run with
#     fixed plan configurations (LT_PINS) found by Concept's search (ops/clean-max/bf16-A/a_lts.py)
# Everything outside that string and the license constant is Concept's own code.
# ---------------------------------------------------------------------------------------------------------------------
# This file also contains the olayer kernel family of https://github.com/NathenFernandes/muse-bf16-proj, commit 86aff75e6aca (branch
# 'solution'), file submission.py (sha256 111630ff363e...): its strings OLAYER_CUDA and OLAYER_CPP and its functions olayer_source and
# pack_olayer, the section between the BEGIN / END NathenFernandes muse-bf16-proj olayer markers below.
# Copyright (c) 2026 Nathen Fernandes, MIT License; the license text is the _LICENSE_NATHEN constant in component LT_.
# Changes Concept (T-1209, bf16-A, Oct 29 2026) made to it:
#   - with bit 4 (16) of its PIPE template argument, ol_projection executes griddepcontrol.wait at entry and ol_launch_t launches it
#     with the programmatic-stream-serialization (PDL) attribute
#   - built by this file's _bg_load as extension OLY__ext from a fixed configuration list (OLY_CONFIGS) through olayer_source; the
#     original's build_olayer, candidate configs and prepare / run wrappers are not included; called for o at T = 128 from P_kernel_fn
# Everything outside that section and the license constant is Concept's own code.
# ---------------------------------------------------------------------------------------------------------------------
# This file also contains the qkvbig kernel family of https://github.com/NathenFernandes/muse-bf16-proj, commit 86aff75e6aca (branch
# 'solution'), file submission.py (sha256 111630ff363e...): its function tt_v14_qkv_qbig_mma and its string tt_v14_qkv_QKVBIG_CUDA,
# the section between the BEGIN / END NathenFernandes muse-bf16-proj qkvbig markers below.
# Copyright (c) 2026 Nathen Fernandes, MIT License; the license text is the _LICENSE_NATHEN constant in component LT_.
# Changes Concept (T-1209, bf16-A, Oct 29 2026) made to it:
#   - qb_kernel executes griddepcontrol.launch_dependents at entry when bit 13 (8192) of its PIPE template argument is set
#   - built by this file's _bg_load as extension QKB__ext from a fixed configuration list (QKB_CONFIGS) by component QKB_'s source
#     assembly (Concept's code, after the END marker), called for qkv_gate at T = 128 from P_kernel_fn
#   - by E2 (Concept, T-1209), Oct 30 2026 (ops/clean-max/E2/dec/gen_e2dq.py): with PIPE bit 17 (131072) qb_kernel's load takes
#     each W stage from a pre-swizzled pack by one 8 KB cp.async.bulk (bit 18 (262144): chunks in round-robin order), the pack's
#     address passed in the kernel's stats argument
# Everything outside that section and the license constant is Concept's own code.
# ---------------------------------------------------------------------------------------------------------------------
# bf16-A oly256: + gen_dl_oly256.py (OLY_ also serves o at T = 256, v10_tune's tile config; OLY256 1; outputs bitwise LT_'s)
# bf16-A oly: + gen_dl_oly.py (component OLY_: o at T = 128 on NathenFernandes's olayer (MIT); OLY_ON 1, OLY_PDL 1; public text 96e70aac8d9b)
# bf16-A qkb: + gen_dl_qkb.py (component QKB_: qkv_gate at T = 128 on NathenFernandes's qkvbig (MIT); QKB_ON 1, QKB_TRIG 2; public text 75e9e062e44e)
# bf16-A bnz: + gen_dl_bnz.py (T <= 8 post-FFN boundary: boundary_z8, no DSMEM round after the PDL wait; BNZ 1; outputs bitwise)
# bf16-A zgx: + gen_dl_zgx.py (Z_ GX mode: the T = 1 o projection stages x = bf16(xn * sg) for the gate split; Z_gated_o; existing paths unchanged)
# bf16-A lt2: + gen_dl_lt.py (component LT_: NathenFernandes's MIT cuBLASLt plan extension with pinned plans for qkv_gate / o T 128 / 256, unpooler T 256 and the fused pooler + router T 256)
# ---------------------------------------------------------------------------------------------------------------------
# This file contains parts of muse_decode_layer.py from https://github.com/vjeux/okc-2026, commit f35a41e
# (f35a41ee1c13e316dabbf772830d47b23b453393, file sha256 cf4a75ee6e4a5cd9...), by vjeux.
# Licensed under the Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0. Those parts are the section between
# the BEGIN / END vjeux okc-2026 f35a41e muse_decode_layer.py markers below.
# Changes Concept (T-1209, bf16-A, Oct 28 2026) made to those parts:
#   - only the sk2 skinny-projection kernel and its pack builders are kept, verbatim: bfp_CUDA_SRC, bfp_MBAR_HELPERS, bfp_MAP_SRC,
#     bfp_SK2_SRC, bfp_SK2_K, bfp__sk2_name, bfp__sk2_tokr, bfp__sk2_geom, bfp__sk2_src, bfp_sk2_tileunits, bfp_sk2_compress,
#     bfp_sk2_stream, bfp_sk2_table; the module's other kernels, its fused pooler + router and its own dispatch are not included
#   - bfp_SK2_CONFIGS and bfp_SK2_PICK reduced to the configs used here (unpooler16h_r100, unpooler32_r144)
#   - built as this file's own extension (functions sk2 and sk2_set_pdl only) by this file's _bg_load, and called through this
#     file's VJ_prepare / VJ_run and the dispatch at the top of Q_kernel_fn (after the END marker) for the unpooler at T 9..32,
#     launched with PDL, 2 weight stages before griddepcontrol.wait (the module's BFP_PDL_N)
#   - (vjrw) sk2_kernel takes an optional per-row exponent base (rbase, one byte per weight row): each consumer thread forms
#     its rows' bases once and decode8 adds them instead of base4; launch_sk2, sk2 and bfp__sk2_src's dispatch pass the
#     pointer. bfp_sk2_compress is kept but unused: the packs come from VJ_compress_rw (after the END marker), its per-row form
# Everything outside that section is Concept's own code.
# ---------------------------------------------------------------------------------------------------------------------
# bf16-A vjsku: + gen_dl_vjsk.py (component VJ_: the public vjeux/okc-2026 f35a41e sk2 kernel (Apache-2.0, license block above) for the unpooler at T 9..32)
# bf16-A vjrw2: + gen_dl_vjrw.py (VJ_ with per-row exponent windows: one base byte per weight row, VJ_compress_rw)
# mdb sk16 (moe_decode-B): mda_dl_q5r.py.s2.tmp (2d49b14dcbb0) + bf16-A's gen_dl_sk.py (tag 16, unchanged) confined to gemm_t2vg<0, 1, 1>, launched at M <= 16 raw; combine_big2<true> told by P2 bit 24 (compose_sk16.py).
# bf16-A sk16: + gen_dl_sk.py (gemm2 item rule: stream-K over KPS units when q == 0, hot-free instantiation)
# mdb rsc2t (moe_decode-B): mda_dl_q5r.py.s1.tmp (b0a83447792a) + compose_rsc2t.py: the dirty-count load is used only where a CTA zeroes; row CTAs zero after their copies when every CTA takes a share (T > ~100).
# mdb rsc2 (moe_decode-B): fd9_dl_fd9_pub6.py (ff86f098c055) + gemm2's split-K reduction read by combine_big2 at M <= 32 (hot-free raw gemm2), ws zeroed by the next call's route kernel on its row-less CTAs (compose_rsc2.py).
# ---------------------------------------------------------------------------------------------------------------------
# This file contains a copy of muse_attention_decode.py from https://github.com/vjeux/okc-2026, commit f35a41e
# (sha256 5811d22bb985092b...), by vjeux, licensed under the Apache License, Version 2.0,
# http://www.apache.org/licenses/LICENSE-2.0. It is the section between the BEGIN / END vjeux okc-2026 markers below.
# Changes Concept (T-1209, attention-C, Oct 28 2026) made to that copy:
#   - every top-level name of the module prefixed with _vj (39 names, 106 code tokens; strings, comments and attributes untouched), so it coexists with this file's names
#   - its extension renamed okc_attn_v298{tag}_fd9_pub6ns_90a
#   - the q_len 8 FP8 P.V path keeps the softmax row sums in FP32 from the FP32 P before its e4m3 packing (as FA3 does; main's 21:14 ruling) instead of from ones rows in V^T: the PV is an m64n64 wgmma (vjd_wgmma_m64n64k32_e4m3), the ones rows are no longer written, lacc holds each lane's FP32 sums; marked 'Concept' in the source
#   - an exactness guard for the fixed-reference split merge (main's ruling: exact output for any cache content): a split whose row max leaves (-80, 80) log2 units adds +inf to that row's workspace denominator; the finalizes (fin_nc1, the last-CTA and cooperative row loops, flat_finalize) then recompute rows with a non-finite denominator exactly in FP32 from the cache (vjg_exact); marked 'Concept guard' in the source
#   - launch(): the B = 1, page-size-1 speculative-length build is not used (one condition prefixed with 'false &&'); those calls take the module's regular build
#   - used through this file's router at the end of the file (A_kernel_fn below it, launched with PDL); the module's own kernel_fn is unused
# Everything outside that section is Concept's own code (see the change lines below the okc marker).
# ---------------------------------------------------------------------------------------------------------------------
# attention-C fd9_pub6: + the public vjeux/okc-2026 f35a41e attention kernel (Apache-2.0, license block below) for full layers (q_len 8 batch >= 1, q_len 1 batch >= 2), sliding q_len 8 batch >= 3 and sliding q_len 1 batch >= 17; no B = 1 speculation; the held paths elsewhere (ops/clean-max/attention-C/pub/gen_pub1.py on 1bd78ff5a234)
# fulldecode-979c fd9_pub6: q5o (8a36abdd13cf) without its embedded FA3 section (stock sgl_kernel FA3 for q_len 2 / 4), then attention-C's gen_pub1.py (sha256 1251e9a3a1b0) --decode for the public attention (thresholds from fd9-hyn1: full q_len 8 batch >= 1, q_len 1 batch >= 2, sliding q_len 8 batch >= 3, q_len 1 batch >= 17) and main's license text constant (ops/clean-max/fulldecode-979c/pub/gen_dl_pub2.py)
_d0=r"""

__device__ __forceinline__ void mma16816(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ void red_add(float*p,float v){
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p),"f"(v): "memory");
}
__device__ __forceinline__ void cp_async16(void*smem,const void*gmem){
uint32_t s=(uint32_t)__cvta_generic_to_shared(smem);
asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(s),"l"(gmem));
}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;");}
template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;" :: "n"(N));}
__device__ __forceinline__ int swz(int c,int r){return c^((r&1)<<2)^((r>>1)&3);}



template<int NJ,int WARPS,int STAGES,int KQ,int RT,bool OUTF32>
__global__ void __launch_bounds__(WARPS*32)
skinny_kernel(const __nv_bfloat16*__restrict__ W,const __nv_bfloat16*__restrict__ x,void*__restrict__ out,
float*__restrict__ ws,int*__restrict__ cnt,int N,int KA,int KX,int m,int Ks,int RPW){
constexpr int TOK=NJ*8;
constexpr int ROWS=16*WARPS*RT;
constexpr int WB=ROWS*KQ*2;
constexpr int XST=KQ+32;
constexpr int XB=TOK*XST*2;
constexpr int SB=WB+XB;
constexpr int CPR=KQ/8;
constexpr int NTH=WARPS*32;
extern __shared__ __align__(128)uint8_t smem[];
"""
_d1=r"""const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int g=lane>>2,t=lane&3;
const int s=blockIdx.x,S=gridDim.x;
const int k0=s*Ks;
const int row_base=blockIdx.y*ROWS;
const int kiters=Ks/KQ;
const int kx0=k0%KX;

auto issue=[&](int it,int mode){
if(it<kiters){
uint8_t*st=smem+(it%STAGES)*SB;
const int kk=k0+it*KQ;
#pragma unroll
for(int i=threadIdx.x;i<((mode&1)?ROWS*CPR:0);i+=NTH){
int r=i/CPR,c=i%CPR;
cp_async16(st+r*(KQ*2)+swz(c,r)*16,W+(size_t)(row_base+r)*KA+kk+c*8);
}
__nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(st+WB);
const int kxx=kx0+it*KQ;
for(int i=threadIdx.x;i<((mode&2)?TOK*CPR:0);i+=NTH){
int r=i/CPR,c=i%CPR;
uint32_t d=(uint32_t)__cvta_generic_to_shared(xs+r*XST+c*8);
int ok=r<m;
const __nv_bfloat16*src=x+(size_t)(ok?r:0)*KX+kxx+c*8;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d),"l"(src),"r"(ok?16:0));
}
}
if(mode&4)cp_commit();
};


asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
for(int i=0;i<STAGES-1;i++)issue(i,1);
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int i=0;i<STAGES-1;i++)issue(i,6);

float acc[RT][NJ][4];
#pragma unroll
for(int q=0;q<RT;q++)
#pragma unroll
for(int j=0;j<NJ;j++)acc[q][j][0]=acc[q][j][1]=acc[q][j][2]=acc[q][j][3]=0.f;
for(int it=0;it<kiters;it++){
cp_wait<STAGES-2>();
__syncthreads();
issue(it+STAGES-1,7);
const uint8_t*st=smem+(it%STAGES)*SB;
const uint8_t*wt=st+warp*16*RT*(KQ*2);
const __nv_bfloat16*xs=reinterpret_cast<const __nv_bfloat16*>(st+WB);
#pragma unroll
for(int h=0;h<KQ/32;h++){
int po=swz(4*h+t,g)*16;
uint4 b[NJ];
#pragma unroll
for(int j=0;j<NJ;j++)b[j]= *reinterpret_cast<const uint4*>(xs+(j*8+g)*XST+32*h+8*t);
#pragma unroll
for(int q=0;q<RT;q++){
uint4 ag= *reinterpret_cast<const uint4*>(wt+(q*16+g)*(KQ*2)+po);
uint4 a8= *reinterpret_cast<const uint4*>(wt+(q*16+g+8)*(KQ*2)+po);
#pragma unroll
for(int j=0;j<NJ;j++){
mma16816(acc[q][j],ag.x,a8.x,ag.y,a8.y,b[j].x,b[j].y);
mma16816(acc[q][j],ag.z,a8.z,ag.w,a8.w,b[j].z,b[j].w);
}
}
}
}
cp_wait<0>();
if(S==1){
#pragma unroll
for(int q=0;q<RT;q++)
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int i=0;i<4;i++){
int tok=j*8+2*t+(i&1);
int row=row_base+(warp*RT+q)*16+g+8*(i>>1);
if(tok<m){
if(OUTF32)reinterpret_cast<float*>(out)[(size_t)tok*N+row]=acc[q][j][i];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok*N+row]=__float2bfloat16(acc[q][j][i]);
}
}
return;
}
"""
_d2=r"""for(int e=0;e<4;e++){
int tok=tl+e;
if(tok<m){
if(OUTF32)reinterpret_cast<float*>(out)[(size_t)tok*N+row]=av[e];
else reinterpret_cast<__nv_bfloat16*>(out)[(size_t)tok*N+row]=__float2bfloat16(av[e]);
}
}
}
"""
_d3=r"""

template<int NJ,int WARPS,int STAGES,int KQ,int RT,bool F32>
static void launch(const at::Tensor&W,const at::Tensor&x,at::Tensor&out,at::Tensor&ws,at::Tensor&cnt,
int N,int KA,int KX,int m,int S,int RPW){
int Ks=KA/S;
int R=N/16;
int Y=R/(WARPS*RT);
size_t smem=(size_t)STAGES*(16*WARPS*RT*KQ*2+NJ*8*(KQ+32)*2);
auto kern=skinny_kernel<NJ,WARPS,STAGES,KQ,RT,F32>;
static bool attr=false;
"""
_d4=r"""cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
"""
_d5=r"""cudaError_t e=cudaLaunchKernelEx(&cfg,kern,
reinterpret_cast<const __nv_bfloat16*>(W.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
out.data_ptr(),ws.data_ptr<float>(),cnt.data_ptr<int>(),N,KA,KX,m,Ks,RPW);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}

"""
_d6=r"""int64_t N,int64_t KA,int64_t KX,int64_t m,int64_t S,int64_t RPW,int64_t nj,int64_t warps,
int64_t stages,int64_t kq){
bool f32=out.scalar_type()==at::kFloat;
#define L(NJ_, W_, ST_, KQ_, RT_) \
  if (nj == NJ_ && warps == W_ && stages == ST_ && kq == KQ_ && RPW == RT_) { \
    TORCH_CHECK(!f32, "fp32 output not built"); \
    launch<NJ_, W_, ST_, KQ_, RT_, false>(W, x, out, ws, cnt, N, KA, KX, m, S, RPW); \
    return; }
"""
_d7=r"""cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=S;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
"""
_d8=r"""__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint64_t make_desc(const void*p){
uint32_t a=smem_u32(p);
return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
"""
_d9=r"""__device__ __forceinline__ void wgmma_n32(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]): "l"(da),"l"(db));
}
__device__ __forceinline__ void wgmma_n64(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]): "l"(da),"l"(db));
}
__device__ __forceinline__ void wgmma_n128(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]): "l"(da),"l"(db));
}
"""
_d10=r"""}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode=nullptr;
static CUtensorMap make_map(const void*ptr,uint64_t rows,uint64_t cols,uint64_t row_bytes,uint32_t box_rows){
if(!g_encode){
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_encode,cudaEnableDefault,&q);
TORCH_CHECK(g_encode,"no cuTensorMapEncodeTiled");
}
"""
_d11=r"""static bool attr=false;
if(!attr){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,227*1024);
cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
attr=true;
}
"""
_d12=r"""__device__ __forceinline__ uint2 ldt(const void*p){
uint2 r;asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];" : "=r"(r.x),"=r"(r.y): "l"(p));return r;}
__device__ __forceinline__ uint4 ldx(const void*p){
uint4 r;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));return r;}
"""
_d13=r"""__device__ __forceinline__ uint4 ldw_c(const void*p){
uint4 r;asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
: "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));return r;}
__device__ __forceinline__ uint2 ldt_c(const void*p){
uint2 r;asm volatile("ld.global.v2.u32 {%0,%1},[%2];" : "=r"(r.x),"=r"(r.y): "l"(p));return r;}
"""
_d14=r"""__device__ __forceinline__ void ldblk_c(Blk&b,const uint8_t*p,int lane,int g){
#pragma unroll
for(int j=0;j<4;j++)b.lo[j]=ldw_c(p+j*512+lane*16);
#pragma unroll
for(int j=0;j<2;j++)b.cd[j]=ldw_c(p+2048+j*512+lane*16);
b.tg=ldt_c(p+3072+g*8);
b.th=ldt_c(p+3072+64+g*8);
}
"""
_d15=r"""const uint4 cw=b.cd[p>>1];
#pragma unroll
for(int f=0;f<2;f++){
const uint32_t L0=f?b.lo[p].z:b.lo[p].x,L1=f?b.lo[p].w:b.lo[p].y;
const uint32_t C=(p&1)?(f?cw.w:cw.z):(f?cw.y:cw.x);
"""
_d16=r"""const uint32_t ch=C>>16;
const uint32_t mg=prmt(b.tg.x,b.tg.y,C&0x7777u),mh=prmt(b.th.x,b.th.y,ch&0x7777u);
const uint32_t pg=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,C),ph=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,ch);
const uint32_t hg=lopf2(mg,pg<<1,0x80808080u),hh=lopf2(mh,ph<<1,0x80808080u);
"""
_d17=r"""Blk bw;
ldblk_c(bw,Wc+((size_t)T0*KB+warp)*3200,lane,g);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr(GX){
"""
_d18=r"""}else if constexpr(GX==3){
const uint2 gg=ldt(reinterpret_cast<const __nv_bfloat16*>(gsg)+warp*128+4*lane);
const float2 g01=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg.x));
const float2 g23=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg.y));
s0=1.f+__expf(-g01.x);s1=1.f+__expf(-g01.y);s2=1.f+__expf(-g23.x);s3=1.f+__expf(-g23.y);
}else{
const uint2 gg=ldt(reinterpret_cast<const __nv_bfloat16*>(gsg)+warp*128+4*lane);
const float2 g01=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg.x));
const float2 g23=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg.y));
s0=1.f/(1.f+__expf(-g01.x));s1=1.f/(1.f+__expf(-g01.y));
s2=1.f/(1.f+__expf(-g23.x));s3=1.f/(1.f+__expf(-g23.y));
}
const __nv_bfloat162 h0=GX==3?__floats2bfloat162_rn(__uint_as_float(a.x)/s0,__uint_as_float(a.y)/s1)
:__floats2bfloat162_rn(__uint_as_float(a.x)*s0,__uint_as_float(a.y)*s1);
const __nv_bfloat162 h1=GX==3?__floats2bfloat162_rn(__uint_as_float(a.z)/s2,__uint_as_float(a.w)/s3)
:__floats2bfloat162_rn(__uint_as_float(a.z)*s2,__uint_as_float(a.w)*s3);
*reinterpret_cast<uint2*>(gxs+warp*128+4*lane)=make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
*reinterpret_cast<const uint32_t*>(&h1));
__syncwarp();
}
"""
_d19=r"""const int pos=__ldg(fpos+e),rr=pos>>13,k=pos&8191;
if(((k>>7)&7)!=warp||(rr&7)!=g)continue;
const float wv=__ldg(fval+2*e),cv=__ldg(fval+2*e+1);
const int h=rr>>3;
#pragma unroll
"""
_d20=r"""int64_t N,int64_t K,int64_t m){
const bool raw=sg.scalar_type()==at::kBFloat16;
TORCH_CHECK(m==1&&K==1024&&N%16==0&&xn.scalar_type()==at::kFloat&&(raw||sg.scalar_type()==at::kFloat)&&
xn.is_contiguous()&&sg.is_contiguous()&&xn.numel()==K&&sg.numel()==K&&
reinterpret_cast<uintptr_t>(xn.data_ptr())%16==0&&reinterpret_cast<uintptr_t>(sg.data_ptr())%(raw?8:16)==0,
"zrg_gx shape");
"""
_d21=r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)(N/16));cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=8*16*8*4+2048;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaError_t e=cudaLaunchKernelEx(&cfg,fn,(const uint8_t*)Wc.data_ptr<uint8_t>(),(const __nv_bfloat16*)nullptr,
(__nv_bfloat16*)out.data_ptr(),(const int*)fptr.data_ptr<int>(),(const int*)fpos.data_ptr<int>(),
(const float*)fval.data_ptr<float>(),(int)N,(int)K,(int)m,(const float*)xn.data_ptr<float>(),reinterpret_cast<const float*>(sg.data_ptr()));
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
"""
_d22=r"""asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int lane=threadIdx.x&31;
const int token=blockIdx.x*4+(threadIdx.x>>5);
if(token>=T)return;
"""
_d23=r"""score[v*4+0]=__fadd_rn(h.x,l.x);score[v*4+1]=__fadd_rn(h.y,l.y);
score[v*4+2]=__fadd_rn(h.z,l.z);score[v*4+3]=__fadd_rn(h.w,l.w);
#pragma unroll
for(int j=0;j<4;++j)expert[v*4+j]=base+j;
}
#pragma unroll
"""
_d24=r"""biased[v*4+0]=b.x;biased[v*4+1]=b.y;biased[v*4+2]=b.z;biased[v*4+3]=b.w;
}
float key[kEPL];
#pragma unroll
for(int s=0;s<kEPL;++s)key[s]=__fadd_rn(biased[s],score[s]);
#pragma unroll
for(int r=0;r<kEPL;++r){
#pragma unroll
for(int i=r%2;i+1<kEPL;i+=2){
const bool sw=key[i+1]>key[i];
const float k0=sw?key[i+1]:key[i],k1=sw?key[i]:key[i+1];
const int e0=sw?expert[i+1]:expert[i],e1=sw?expert[i]:expert[i+1];
const float s0=sw?score[i+1]:score[i],s1=sw?score[i]:score[i+1];
key[i]=k0;key[i+1]=k1;expert[i]=e0;expert[i+1]=e1;score[i]=s0;score[i+1]=s1;
}
}
float score_sum=0.0f,out_score=0.0f;
int out_id=0;
#pragma unroll
for(int k=0;k<kTopK;++k){
"""
_d25=r"""const bool is_head=key[0]==round_max;
unsigned owners=0;
#pragma unroll
for(int gg=kVecs-1;gg>=0;--gg){
const unsigned m=__ballot_sync(0xffffffffu,is_head&&expert[0]/kGroup==gg);
owners=(m!=0u)?m:owners;
}
const int owner=__ffs(owners)-1;
const int winner=__shfl_sync(0xffffffffu,expert[0],owner);
const float selected=__shfl_sync(0xffffffffu,score[0],owner);
const bool pop=expert[0]==winner;
#pragma unroll
for(int s=0;s+1<kEPL;++s)
if(s+k<=kTopK-2){
key[s]=pop?key[s+1]:key[s];expert[s]=pop?expert[s+1]:expert[s];score[s]=pop?score[s+1]:score[s];
}
"""
_d26=r"""}
score_sum=__fadd_rn(score_sum,ra.deps);
const float inv=rt_div(ra.scale,score_sum);
if(lane<kTopK){
ra.ti[token*8+lane]=out_id;ra.tw[token*8+lane]=__fmul_rn(out_score,inv);
"""
_d27=r"""
const int lane=threadIdx.x&31;
const float*lrow=g+(size_t)token*256;
const RouteArgs ra{bias,tw,ti,mult,scale,deps};
constexpr int kEPL=8,kTopK=8;
float score[kEPL];
#pragma unroll
for(int v=0;v<2;++v){
const float4 h=prt_ldf4(lrow+lane*8+v*4);
const float4 l=make_float4(0.f,0.f,0.f,0.f);
score[v*4+0]=__fadd_rn(h.x,l.x);score[v*4+1]=__fadd_rn(h.y,l.y);
score[v*4+2]=__fadd_rn(h.z,l.z);score[v*4+3]=__fadd_rn(h.w,l.w);
}
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=__fmul_rn(score[s],ra.mult);
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=rt_sigmoid(score[s]);
unsigned uk[kEPL];
int sl[kEPL];
#pragma unroll
for(int v=0;v<2;++v){
const float4 b= *reinterpret_cast<const float4*>(bsm+lane*8+v*4);
const float bb[4]={b.x,b.y,b.z,b.w};
#pragma unroll
for(int j=0;j<4;++j){
const float key=__fadd_rn(bb[j],score[v*4+j]);
const unsigned u=__float_as_uint(key==0.f?0.f:key);
uk[v*4+j]=(u&0x80000000u)? ~u:(u|0x80000000u);
sl[v*4+j]=v*4+j;
}
}
#define RX2_CS(i, j) { const bool sw = uk[j] > uk[i] || (uk[j] == uk[i] && sl[j] < sl[i]); \
    const unsigned ua = sw ? uk[j] : uk[i], ub = sw ? uk[i] : uk[j]; const int sa = sw ? sl[j] : sl[i], sb = sw ? sl[i] : sl[j]; \
    uk[i] = ua; uk[j] = ub; sl[i] = sa; sl[j] = sb; }
RX2_CS(0,1)RX2_CS(2,3)RX2_CS(4,5)RX2_CS(6,7)
RX2_CS(0,2)RX2_CS(1,3)RX2_CS(4,6)RX2_CS(5,7)
RX2_CS(1,2)RX2_CS(5,6)
RX2_CS(0,4)RX2_CS(1,5)RX2_CS(2,6)RX2_CS(3,7)
RX2_CS(2,4)RX2_CS(3,5)
RX2_CS(1,2)RX2_CS(3,4)RX2_CS(5,6)
#undef RX2_CS
float score_sum=0.0f,out_score=0.0f;
int out_id=0;
#pragma unroll
for(int k=0;k<kTopK;++k){
const int hsl=sl[0];
float hs=score[0];
#pragma unroll
for(int q=1;q<kEPL;++q)hs=hsl==q?score[q]:hs;
const unsigned round_max=__reduce_max_sync(0xffffffffu,uk[0]);
const int owner=__ffs(__ballot_sync(0xffffffffu,uk[0]==round_max))-1;
const int winner=owner*8+__shfl_sync(0xffffffffu,hsl,owner);
const float selected=__shfl_sync(0xffffffffu,hs,owner);
const bool pop=lane==owner;
#pragma unroll
for(int s=0;s+1<kEPL;++s)
if(s+k<=kTopK-2){uk[s]=pop?uk[s+1]:uk[s];sl[s]=pop?sl[s+1]:sl[s];}
score_sum=__fadd_rn(score_sum,selected);
if(lane==k){out_id=winner;out_score=selected;}
}
"""
_d28=r"""if(threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbp_su32(&bbar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbp_su32(&bbar)),"r"(1024): "memory");
rbp_stage(bsm,bias,1024,&bbar);
"""
_d29=r"""}
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int token=blockIdx.x*4+(threadIdx.x>>5);
if(token>=T)return;
const int ls= *lstart;
"""
_d30=r"""const __nv_bfloat16*v8=reinterpret_cast<const __nv_bfloat16*>(&v);
float f[8],sq=0.f;
#pragma unroll
for(int i=0;i<8;i++){f[i]=__bfloat162float(v8[i]);sq+=f[i]*f[i];}
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sq;
"""
_d31=r"""float tot=0.f;
#pragma unroll
for(int i=0;i<16;i++)tot+=red[i];
float inv=rsqrtf(tot*(1.f/4096.f)+eps);
float ww[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(f[i]*inv*ww[i]);
*reinterpret_cast<uint4*>(y+(size_t)r*4096+c)=o;
}
"""
_d32=r"""const int T=g.size(0);
auto tw=torch::empty({T,8},g.options());
auto ti=torch::empty({T,8},g.options().dtype(torch::kInt32));
auto li=torch::empty({T,8},g.options().dtype(torch::kInt32));
"""
_d33=r"""auto tw=torch::empty({T,8},g.options());
auto ti=torch::empty({T,8},g.options().dtype(torch::kInt32));
auto li=torch::empty({T,8},g.options().dtype(torch::kInt32));
cudaLaunchConfig_t cfg;cudaLaunchAttribute at[1];
"""
_d34=r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
"""
_d35=r"""

template<typename... KArgs,typename... Args>
static void q_launch(void(*kern)(KArgs...),dim3 grid,dim3 block,size_t smem,cudaStream_t st,Args... args){
cudaLaunchConfig_t cfg={};
cfg.gridDim=grid;cfg.blockDim=block;cfg.dynamicSmemBytes=smem;cfg.stream=st;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,args...);
TORCH_CHECK(e==cudaSuccess,"q_launch: ",cudaGetErrorString(e));
}
"""
_d36=r"""float s=a.x*xf[0];
s=fmaf(a.y,xf[1],s);s=fmaf(b.x,xf[2],s);s=fmaf(b.y,xf[3],s);
s=fmaf(c.x,xf[4],s);s=fmaf(c.y,xf[5],s);s=fmaf(d.x,xf[6],s);s=fmaf(d.y,xf[7],s);
return s;
}
"""
_d37=r"""uint8_t*base=smem+it*SB;
mbar_expect(full+it,SB);
const int kk=k0+it*64;
tma2d(base,&mw,kk,row_base,full+it);
tma2d(base+WB,&mw,8192+kk,row_base,full+it);
"""
_d38=r"""cuuint32_t box[2]={64,box_rows};
cuuint32_t es[2]={1,1};
CUresult r=g_encode(&mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"tensor map encode failed ",(int)r);
return mp;
}

"""
_d39=r"""__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;}
__device__ __forceinline__ uint32_t lopf2(uint32_t a,uint32_t b,uint32_t c){
uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r): "r"(a),"r"(b),"r"(c));return r;}
__device__ __forceinline__ void mma(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ void mbar_init(uint64_t*b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)),"r"(c));}
__device__ __forceinline__ void mbar_expect(uint64_t*b,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)),"r"(bytes): "memory");}
__device__ __forceinline__ void mbar_arrive(uint64_t*b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)): "memory");}
__device__ __forceinline__ void mbar_wait(uint64_t*b,int par){
asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
:: "r"(su32(b)),"r"(par): "memory");}
__device__ __forceinline__ void bulk(void*dst,const void*src,int bytes,uint64_t*bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(su32(dst)),"l"(src),"r"(bytes),"r"(su32(bar)): "memory");}
__device__ __forceinline__ void bulk_ef(void*dst,const void*src,int bytes,uint64_t*bar,uint64_t pol){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(su32(dst)),"l"(src),"r"(bytes),"r"(su32(bar)),"l"(pol): "memory");}
"""
_d40=r"""constexpr int CW=8,KS=CW/NT;
constexpr int XB=2*8*NJ*128;
constexpr int SBB=SBK*3072+128;
static_assert(KC%SBK==0,"stage must hold whole table groups");
constexpr int XS=KC*XB,WS=NT*(KC/SBK)*SBB;
constexpr int RS=PRT?KC*1024:0;
constexpr int SB=(XS+WS+RS+1023)/1024*1024;
static_assert(!PRT||(MODE==7&&CS==1&&NJ%2==0),"prt: exact mode, no cluster, whole 16-token mma tiles");
static_assert(KC%KS==0||KS%KC==0,"warp/block split");
"""
_d41=r"""extern __shared__ __align__(1024)uint8_t smem_raw[];

uint8_t*smem=LS?(smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u))
:(uint8_t*)(((uintptr_t)smem_raw+1023)& ~(uintptr_t)1023);
uint64_t*full=(uint64_t*)(smem+ST*SB);
uint64_t*empty=full+ST;
uint64_t*cbar=empty+ST;
float*red=(float*)(cbar+2);
float*cbuf=red+CW*32*NJ*4;
float*fxb=cbuf+(CS-1)*NT*32*NJ*4;
float*rred=fxb+(FX?NT*16*8*NJ:0);
uint64_t*fxbar=cbar+1;
const int KB=K/128,NKC=KB/KC,NRG=N/(16*NT);
const int rank=CS>1?(int)cl_rank():0;
const int rg0=CS>1?(int)cl_id():(int)blockIdx.x;
const int rgs=CS>1?NRG:(int)gridDim.x;
const int kc0=rank*NKC/CS,kc1=(rank+1)*NKC/CS;
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""
_d42=r"""if(CS>1)mbar_init(cbar,SA?1:(CS-1)*NT*32);
if(FX)mbar_init(fxbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if(CS>1&&SA&&rank==0)mbar_expect(cbar,(CS-1)*NT*32*NJ*16);
}
if(CS>1&& !DA)cl_sync();
else{__syncthreads();if(CS>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");}
if(FX&&warp==CW+1){
asm volatile("griddepcontrol.wait;" ::: "memory");
if(rank==0&&rg0<NRG){
constexpr int NN=8*NJ;
for(int i=lane;i<NT*16*NN;i+=32)fxb[i]=0.f;
__syncwarp();
for(int tl2=0;tl2<NT;tl2++){
const int T2=rg0*NT+tl2;
const int e0=__ldg(tptr+T2),e1=__ldg(tptr+T2+1);
for(int e=e0;e<e1;e++){
const int pos=__ldg(tpos+e),r=pos>>16,kk=pos&0xFFFF;
const float wv=__ldg(tval+2*e),cv=__ldg(tval+2*e+1);
if(lane<NN&&lane<m){
const float xv=__bfloat162float(xg[(size_t)lane*K+kk]);
fxb[(tl2*16+r)*NN+lane]+=fmaf(xv,wv,-xv*cv);
}
}
}
__syncwarp();
if(lane==0)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(fxbar)): "memory");
}
if(CS>1&&DA)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
return;
}
"""
_d43=r"""if(warp==CW){
if(lane==0){

const int nkc=kc1-kc0,nrl=rg0<NRG?(NRG-1-rg0)/rgs+1:0,total=nkc*nrl;
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
auto wcopy=[&](int li){
"""
_d44=r"""uint8_t*st=smem+s*SB;
if(PK)bulk_ef(st+XS,Wc+((size_t)rg*(KB/SBK)+kc*(KC/SBK))*NT*SBB,WS,full+s,wpol);
else for(int tl=0;tl<NT;tl++)
bulk_ef(st+XS+tl*(KC/SBK)*SBB,Wc+((size_t)(rg*NT+tl)*(KB/SBK)+kc*(KC/SBK))*SBB,(KC/SBK)*SBB,full+s,wpol);
if(PRT)bulk_ef(st+XS+WS,Wr+((size_t)rg*(KB/KC)+kc)*RS,RS,full+s,wpol);
};
auto xcopy=[&](int li){
"""
_d45=r"""uint8_t*st=smem+s*SB;
if(MODE>=1)
for(int b=0;b<KC;b++){
tma2d(st+b*XB,&mx,(kc*KC+b)*128,0,full+s);
tma2d(st+b*XB+XB/2,&mx,(kc*KC+b)*128+64,0,full+s);
}
};
"""
_d46=r"""mbar_expect(full+s,(MODE>=1?xsb:0)+WS+RS);
if(WF){wcopy(li);xcopy(li);}else{xcopy(li);wcopy(li);}
}
}
if(CS>1&&DA)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
return;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
const int g=lane>>2,t=lane&3;
const int gs=SG?((g>>1)|((g&1)<<2)):g;
const int tl=warp%NT,ksl=warp/NT;
uint32_t sink=0;
int li=0;
"""
_d47=r"""for(int rg=rg0;rg<NRG;rg+=rgs){
float acc[NJ][4];
#pragma unroll
for(int j=0;j<NJ;j++)acc[j][0]=acc[j][1]=acc[j][2]=acc[j][3]=0.f;
float racc[(NJ+1)/2][4];
#pragma unroll
for(int i=0;i<(NJ+1)/2;i++)racc[i][0]=racc[i][1]=racc[i][2]=racc[i][3]=0.f;
const int T=rg*NT+tl;
for(int kc=kc0;kc<kc1;kc++,li++){
const int s=li%ST;
mbar_wait(full+s,(li/ST)&1);
const uint8_t*st=smem+s*SB;
if(MODE>=1){
for(int b=ksl;b<KC;b+=KS){
const uint8_t*sbp=st+XS+(PK?((b/SBK)*NT+tl):(tl*(KC/SBK)+b/SBK))*SBB;
const uint8_t*wb=sbp+(b%SBK)*3072;
const uint8_t*tb=sbp+SBK*3072;
const uint8_t*xs=st+b*XB;
const uint2 tg= *(const uint2*)(tb+g*8),th= *(const uint2*)(tb+64+g*8);
#pragma unroll
for(int p=0;p<4;p++){
const uint4 lo= *(const uint4*)(wb+p*512+lane*16);
const uint4 cw= *(const uint4*)(wb+2048+(p>>1)*512+lane*16);
uint4 xb[NJ];
const int q=(4*(p&1)+t)^gs;
#pragma unroll
for(int j=0;j<NJ;j++)xb[j]= *(const uint4*)(xs+(p>>1)*(XB/2)+(8*j+gs)*128+q*16);
#pragma unroll
for(int f=0;f<2;f++){
const uint32_t L0=f?lo.z:lo.x,L1=f?lo.w:lo.y;
const uint32_t C=(p&1)?(f?cw.w:cw.z):(f?cw.y:cw.x);
if(MODE==1){
sink^=L0^L1^C^tg.x^th.y;
#pragma unroll
for(int j=0;j<NJ;j++)sink^=(f?xb[j].z^xb[j].w:xb[j].x^xb[j].y);
continue;
}
const uint32_t ch=C>>16;
const uint32_t mg=prmt(tg.x,tg.y,C&0x7777u),mh=prmt(th.x,th.y,ch&0x7777u);
const uint32_t pg=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,C),ph=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,ch);
const uint32_t hg=lopf2(mg,pg<<1,0x80808080u),hh=lopf2(mh,ph<<1,0x80808080u);
const uint32_t a0=prmt(L0,hg,0x5140),a2=prmt(L0,hg,0x7362);
const uint32_t a1=prmt(L1,hh,0x5140),a3=prmt(L1,hh,0x7362);
if(MODE==2){
sink^=a0^a1^a2^a3;
#pragma unroll
for(int j=0;j<NJ;j++)sink^=(f?xb[j].z^xb[j].w:xb[j].x^xb[j].y);
continue;
}
#pragma unroll
for(int j=0;j<NJ;j++)mma(acc[j],a0,a1,a2,a3,f?xb[j].z:xb[j].x,f?xb[j].w:xb[j].y);
}
if(PRT&&(p%NT)==tl){
const uint4 rw=lane<16? *(const uint4*)(st+XS+WS+(b*4+p)*256+lane*16):make_uint4(0u,0u,0u,0u);
#pragma unroll
for(int f=0;f<2;f++)
#pragma unroll
for(int mt=0;mt<NJ/2;mt++)
mma(racc[mt],f?xb[2*mt].z:xb[2*mt].x,f?xb[2*mt+1].z:xb[2*mt+1].x,f?xb[2*mt].w:xb[2*mt].y,
f?xb[2*mt+1].w:xb[2*mt+1].y,f?rw.z:rw.x,f?rw.w:rw.y);
}
}
}
}
__syncwarp();
if(lane==0)mbar_arrive(empty+s);
}
if(MODE==7&& !FX&&ksl==0&&rank==0){
const int e0=__ldg(tptr+T),e1=__ldg(tptr+T+1);
for(int e=e0;e<e1;e++){
const int pos=__ldg(tpos+e),r=pos>>16,kk=pos&0xFFFF;
if((r&7)==g){
const bool hi=(r>>3)!=0;
const float wv=__ldg(tval+2*e),cv=__ldg(tval+2*e+1);
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<2;c++){
const int n=8*j+(SG?(t+4*c):(2*t+c));
const float xv=n<m?__bfloat162float(xg[(size_t)n*K+kk]):0.f;
if(hi)acc[j][2+c]=fmaf(xv,wv,fmaf(-xv,cv,acc[j][2+c]));
else acc[j][c]=fmaf(xv,wv,fmaf(-xv,cv,acc[j][c]));
}
}
}
}
if(MODE==5){
if(ksl==0){
const int row0=T*16+g;
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<2;c++){
const int n=8*j+(SG?(t+4*c):(2*t+c));
if(n<m){out[(size_t)n*N+row0]=__float2bfloat16(acc[j][c]);out[(size_t)n*N+row0+8]=__float2bfloat16(acc[j][2+c]);}
}
}else if(acc[0][0]==1.2345e-30f)out[1]=__float2bfloat16(acc[NJ-1][3]);
}
if(MODE==7){
"""
_d48=r"""#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)acc[j][c]+=red[((tl+k2*NT)*(NJ*4)+j*4+c)*32+lane];
}
const int row0=T*16+g;
if(FX)asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
:: "r"(su32(fxbar)),"r"(0): "memory");
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<2;c++){
const int n=8*j+(SG?(t+4*c):(2*t+c));
if(n<m){
float lo=acc[j][c],hi=acc[j][2+c];
if(FX){lo+=fxb[(tl*16+g)*(8*NJ)+n];hi+=fxb[(tl*16+g+8)*(8*NJ)+n];}
"""
_d49=r"""const int n0=16*mt+gs,e=2*rg+t;
if(n0<m)lg[(size_t)n0*256+e]=s4[0]+s4[1];
if(n0+8<m)lg[(size_t)(n0+8)*256+e]=s4[2]+s4[3];
}
}
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
"""
_d50=r"""const int xr=m<8*NJ?m:8*NJ;
CUtensorMap mx=make_map(x.data_ptr(),m,K,xr);
const int xsb=KC*2*xr*128;
cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);
"""
_d51=r"""asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(su32(b)),"r"(par): "memory");}
__device__ __forceinline__ void bulk(void*dst,const void*src,int bytes,uint64_t*bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(su32(dst)),"l"(src),"r"(bytes),"r"(su32(bar)): "memory");}
__device__ __forceinline__ void tma2d(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(su32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(su32(bar)): "memory");}
"""
_d52=r"""__device__ __forceinline__ uint64_t make_desc(uint32_t a){
return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));return r;}
"""
_d53=r"""}
template<int NT>__device__ __forceinline__ void fence_d(float*d){
#pragma unroll
for(int i=0;i<NT/2;i++)asm volatile("" : "+f"(d[i]):: "memory");
}
__device__ __forceinline__ void keep4(uint32_t(&a)[4][4]){
#pragma unroll
for(int i=0;i<4;i++)asm volatile("" :: "r"(a[i][0]),"r"(a[i][1]),"r"(a[i][2]),"r"(a[i][3]));
}
__device__ __forceinline__ void wg_bar(int id){asm volatile("bar.sync %0, 128;" :: "r"(id): "memory");}
"""
_d54=r"""const uint4 cw= *(const uint4*)(cdb+lane*16);
#pragma unroll
for(int f=0;f<2;f++){
const uint32_t L0=f?lo.z:lo.x,L1=f?lo.w:lo.y;
const uint32_t C=pp?(f?cw.w:cw.z):(f?cw.y:cw.x);
const uint32_t ch=C>>16;
const uint32_t mg=prmt(tg.x,tg.y,C&0x7777u),mh=prmt(th.x,th.y,ch&0x7777u);
const uint32_t pg=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,C),ph=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,ch);
const uint32_t hg=lopf2(mg,pg<<1,0x80808080u),hh=lopf2(mh,ph<<1,0x80808080u);
"""
_d55=r"""const int lane=tid&31;
const int e0=__ldg(fptr+tile),ne=__ldg(fptr+tile+1)-e0;
int pos=0;float wv=0.f,cv=0.f;
if(lane<ne){pos=__ldg(fpos+e0+lane);wv=__ldg(fval+2*(e0+lane));cv=__ldg(fval+2*(e0+lane)+1);}
const int kk=pos&8191;
"""
_d56=r"""const int j=__ffs(msk)-1;
msk&=msk-1;
const int pj=__shfl_sync(0xffffffffu,pos,j);
const float wj=__shfl_sync(0xffffffffu,wv,j),cj=__shfl_sync(0xffffffffu,cv,j);
const int kj=pj&8191;
"""
_d57=r"""__syncwarp();
if(lane==0){
s_tk[2]=cnt;
asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(xbar)): "memory");
}
}
return;
}
"""
_d58=r"""      wgr<NT>(d, A[0], db); wgr<NT>(d, A[1], db + 2); wgr<NT>(d, A[2], db + 4); wgr<NT>(d, A[3], db + 6); \
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); \
      fence_d<NT>(d); \
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory"); \
      keep4(AP); fence_d<NT>(d); \
"""
_d59=r"""if(MODE==0){
asm volatile("{ .reg .pred p; XW_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0; @!p bra XW_%=; }" :: "r"(su32(xbar)): "memory");
const int nf=s_tk[2];
for(int e=0;e<nf;e++){
const int r=s_tk[4+e];
"""
_d60=r"""for(int c=0;c<NT/8;c++)
#pragma unroll
for(int b=0;b<2;b++){
const float v=fixbuf[e*NT+8*c+2*tq+b];
if(hh)d[4*c+2+b]+=v;else d[4*c+b]+=v;
}
}
}
}
if(t==0)(void)0;
"""
_d61=r"""CUtensorMap mp;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={cols*2};
cuuint32_t box[2]={box_cols,box_rows};
cuuint32_t es[2]={1,1};
CUresult r=g_encode(&mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"tensor map encode failed ",(int)r);
return mp;
}

"""
_d62=r"""#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
"""
_d63=r"""for(int s=warp;s<ns;s+=8){
float2 v=ml[(base+s)*R+r];
float2 ov= *reinterpret_cast<const float2*>(p.part_o+((base+s)*R+r)*D+2*lane);
float nm=fmaxf(M,v.x);
float c=ex2(M-nm),w=ex2(v.x-nm);
lsum=lsum*c+v.y*w;a0=a0*c+ov.x*w;a1=a1*c+ov.y*w;M=nm;
}
}else
for(int s0=warp;s0<ns;s0+=8*CU){
float2 v[CU],ov[CU];
#pragma unroll
for(int u=0;u<CU;u++){
const int s=s0+8*u;
if(s<ns){
v[u]=ml[(base+s)*R+r];
ov[u]= *reinterpret_cast<const float2*>(p.part_o+((base+s)*R+r)*D+2*lane);
}else{
"""
_d64=r"""#pragma unroll
for(int u=0;u<CU;u++)bm=fmaxf(bm,v[u].x);
const float c=ex2(M-bm);
lsum*=c;a0*=c;a1*=c;
#pragma unroll
for(int u=0;u<CU;u++){
const float w=ex2(v[u].x-bm);
lsum+=v[u].y*w;a0+=ov[u].x*w;a1+=ov[u].y*w;
}
M=bm;
}
__shared__ float sm[8][68];
sm[warp][2*lane]=a0;sm[warp][2*lane+1]=a1;
if(lane==0){sm[warp][64]=M;sm[warp][65]=lsum;}
__syncthreads();
if(warp)return;
"""
_d65=r"""for(int w=0;w<8;w++)MM=fmaxf(MM,sm[w][64]);
float L2=0.f;a0=a1=0.f;
for(int w=0;w<8;w++){
float c=ex2(sm[w][64]-MM);
L2+=sm[w][65]*c;a0+=sm[w][2*lane]*c;a1+=sm[w][2*lane+1]*c;
}
float inv=vsc/L2;
a0*=inv;a1*=inv;
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
float rn=rsqrtf(ss*(1.f/D)+1e-5f);
float o0=a0*rn/(1.f+__expf(-gv.x));
float o1=a1*rn/(1.f+__expf(-gv.y));
"""
_d66=r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=grid;cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=st;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
"""
_d67=r"""asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
if(mp.out&&blockIdx.x==gridDim.x-1){c6_fa3_meta(mp);return;}
const int tok=blockIdx.x,warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int qkv_w=(2*p.hq+2*p.hkv)*D;
"""
_d68=r"""
const int nw=blockDim.x>>5,nrow=p.hq+p.hkv;
const uint32_t*qrow32=reinterpret_cast<const uint32_t*>(p.qkv+(size_t)tok*qkv_w)+lane;
uint32_t xw=0u,vw=0u;
if(warp<nrow){
xw=qrow32[warp*(D/2)];
if(warp>=p.hq)vw=qrow32[(warp+p.hkv)*(D/2)];
}
const long long cl=p.cache_loc[tok];
const long long pos=p.positions[tok];
const float kscale= *p.k_scale,vscale= *p.v_scale;
const float inv=p.rope_theta>0.f?1.f/powf(p.rope_theta,(float)(2*lane)/D):0.f;
for(int row=warp;row<nrow;row+=nw){
if(row!=warp){
xw=qrow32[row*(D/2)];
vw=row>=p.hq?qrow32[(row+p.hkv)*(D/2)]:0u;
}
float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw));
float ss=x.x*x.x+x.y*x.y;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
float r=rsqrtf(ss*(1.f/D)+1e-5f);
float a=x.x*r,c=x.y*r;
if(p.rope_theta>0.f){
float ang=(float)pos*inv;
float sn,cs;rope_sincos(ang,&sn,&cs);
float a2=a*cs-c*sn,c2=a*sn+c*cs;a=a2;c=c2;
}
if(row<p.hq){
"""
_d69=r"""}else{
int kv=row-p.hq;
size_t rowoff=(size_t)cl*rowb+kv*D;
*reinterpret_cast<uint16_t*>(p.kc+rowoff+2*lane)=(uint16_t)(to_e4m3(a/kscale)|(to_e4m3(c/kscale)<<8));
float2 v=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw));
*reinterpret_cast<uint16_t*>(p.vc+rowoff+2*lane)=(uint16_t)(to_e4m3(v.x/vscale)|(to_e4m3(v.y/vscale)<<8));
}
}
}
"""
_d70=r"""torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor q8,int64_t hq,int64_t hkv,double rope_theta,
torch::Tensor meta,torch::Tensor cu_q,torch::Tensor seqk,std::vector<int64_t>st){
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.hq=hq;p.hkv=hkv;p.rope_theta=rope_theta;
int T=positions.numel();
int threads=32*(int)std::min<int64_t>(hq+hkv,32);
MetaP mp=c6_metap(meta,cu_q,seqk,st);
TORCH_CHECK(!mp.out||mp.B<=threads,"c6 meta: B > CTA threads");
"""
_d71=r"""float x[8];
const uint32_t w[4]={xr[i].x,xr[i].y,xr[i].z,xr[i].w};
#pragma unroll
for(int e=0;e<4;e++){
float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
x[2*e]=f.x;x[2*e+1]=f.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++)ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
if(!ok)continue;
const float r=rsqrtf(ss*(1.f/D)+1e-5f);
uint32_t hv[4];
#pragma unroll
"""
_d72=r"""float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src+2*lane));
float ss=x.x*x.x+x.y*x.y;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
"""
_d73=r"""p.kc[rowoff+2*lane]=to_e4m3(x.x*r/kscale);
p.kc[rowoff+2*lane+1]=to_e4m3(x.y*r/kscale);
float2 v=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(src+p.hkv*D+2*lane));
p.vc[rowoff+2*lane]=to_e4m3(v.x/vscale);
p.vc[rowoff+2*lane+1]=to_e4m3(v.y/vscale);
}
__threadfence();
}
"""
_d74=r"""for(int mt=0;mt<2;mt++)
#pragma unroll
for(int ks=0;ks<4;ks++){
const uint8_t*r0=kt+(mt*16+g)*FR+16*ks+4*t;
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0),ka[mt][ks][0],ka[mt][ks][2]);
fp8x4_h2(*reinterpret_cast<const uint32_t*>(r0+8*FR),ka[mt][ks][1],ka[mt][ks][3]);
}
"""
_d75=r"""#pragma unroll
for(int pr=0;pr<2;pr++){
const int ka0=16*mt+8*pr+2*t;
uint2 wa= *reinterpret_cast<const uint2*>(vt+ka0*FR+8*g);
uint2 wb= *reinterpret_cast<const uint2*>(vt+(ka0+1)*FR+8*g);
uint32_t x;
x=prmt(wa.x,wb.x,0x5140);fp8x4_h2(x,va[mt][0][2*pr],va[mt][1][2*pr]);
x=prmt(wa.x,wb.x,0x7362);fp8x4_h2(x,va[mt][2][2*pr],va[mt][3][2*pr]);
x=prmt(wa.y,wb.y,0x5140);fp8x4_h2(x,va[mt][0][2*pr+1],va[mt][1][2*pr+1]);
x=prmt(wa.y,wb.y,0x7362);fp8x4_h2(x,va[mt][2][2*pr+1],va[mt][3][2*pr+1]);
}
"""
_d76=r"""#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][0]=ex2(fmaf(s[mt][0],sl2,b0));s[mt][1]=ex2(fmaf(s[mt][1],sl2,b1));
s[mt][2]=ex2(fmaf(s[mt][2],sl2,b0));s[mt][3]=ex2(fmaf(s[mt][3],sl2,b1));
sum0+=s[mt][0]+s[mt][2];sum1+=s[mt][1]+s[mt][3];
}
}else{
"""
_d77=r"""#pragma unroll
for(int mt=0;mt<2;mt++){
uint32_t pb0=movtrans(pack_h2(s[mt][0],s[mt][1]));
uint32_t pb1=movtrans(pack_h2(s[mt][2],s[mt][3]));
#pragma unroll
"""
_d78=r"""#pragma unroll
for(int m=4;m<32;m<<=1){
l0+=__shfl_xor_sync(0xffffffffu,l0,m);
l1+=__shfl_xor_sync(0xffffffffu,l1,m);
}
const int r0=2*t,r1=r0+1;
#pragma unroll
for(int dt=0;dt<4;dt++){
"""
_d79=r"""#pragma unroll
for(int w=0;w<NSUB;w++)M=fmaxf(M,mrg[((w*2+hh)*G+r)*66+64]);
float lsum=0.f,acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int w=0;w<NSUB;w++){
"""
_d80=r"""*reinterpret_cast<float4*>(p.part_o+bb*D+d0)=make_float4(acc[0],acc[1],acc[2],acc[3]);
if(d0==0)reinterpret_cast<float2*>(p.part_ml)[bb]=make_float2(M,lsum);
return;
}
"""
_d81=r"""p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
"""
_d82=r"""const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
const int L=p.L;
__shared__ __align__(8)uint64_t full4;
__shared__ __align__(8)uint64_t rbar;
__shared__ float2 rsc4[8][32];
"""
_d83=r"""if(tid==0){
mb_init(&full4,512);
mb_init(&rbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
"""
_d84=r"""const int hi=seq+L;
const int lo=p.window?max(0,seq-p.window+1):0;
const int E=max(0,hi-lo-16*128);
const int k0=lo+E+split*128;
const int k1=min(hi,k0+128);
const bool edge=split==0&&E>0;
extern __shared__ __align__(128)uint8_t smem[];
uint8_t*tk=smem;
uint8_t*tv=tk+SVC_K;
uint8_t*vbuf=tv+8192;
uint8_t*qt=vbuf+4*SVC_VB;
uint8_t*ek=qt+4096;
uint8_t*ev=ek+512;
uint8_t*evb=ev+512;
float*frag=reinterpret_cast<float*>(evb+2048);
float o[32];
#pragma unroll
for(int i=0;i<32;i++)o[i]=0.f;
float pm0=NEG,pm1=NEG,pl0=0.f,pl1=0.f;
"""
_d85=r"""if(k0<hi){
const int rowb=p.hkv*D;
const int*pt=p.page_table+(size_t)b*p.max_pages;
const int gkey=tid>>2,gpiece=tid&3,gps=k0+gkey;
int grow= -1;
if(gps<k1&&gps<seq)grow=p.page==1?pt[gps]:pt[gps/p.page]*p.page+gps%p.page;
int erow= -1;
if(edge&&tid<32&&(tid>>2)<E){
const int es=lo+(tid>>2);
erow=p.page==1?pt[es]:pt[es/p.page]*p.page+es%p.page;
}
{
if(!(gps>=seq&&gps<k1)){
const bool valid=grow>=0;
const size_t ro=(size_t)(valid?grow:0)*rowb+kvh*D+gpiece*16;
cp16(tk+((gkey>>3)*4+gpiece)*128+(gkey&7)*16,p.kc+ro,valid);
"""
_d86=r"""}
if(edge&&tid<32){
const bool valid=erow>=0;
const size_t ro=(size_t)(valid?erow:0)*rowb+kvh*D+gpiece*16;
cp16(ek+gpiece*128+(tid>>2)*16,p.kc+ro,valid);
cp16(ev+(tid>>2)*64+gpiece*16,p.vc+ro,valid);
}
cp_mb_noinc(&full4);
}
"""
_d87=r"""const uint32_t w[4]={xr.x,xr.y,xr.z,xr.w};
#pragma unroll
for(int e=0;e<4;e++){
float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));
x[2*e]=f.x;x[2*e+1]=f.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<8;e++)ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
"""
_d88=r"""const float r=rsqrtf(ss*(1.f/D)+1e-5f);
uint32_t lo2=0,hi2=0;
#pragma unroll
for(int e=0;e<4;e++){
float a=x[2*e]*r,c=x[2*e+1]*r;
if(p.rope_theta>0.f){
const float2 r2=rsc4[j][4*l8+e];
float a2=a*r2.x-c*r2.y,c2=a*r2.y+c*r2.x;a=a2;c=c2;
}
const uint32_t pr=(uint32_t)to_e4m3(a)|((uint32_t)to_e4m3(c)<<8);
if(e<2)lo2|=pr<<(16*e);else hi2|=pr<<(16*(e-2));
}
"""
_d89=r"""if(k1>seq&&warp<L){
const int j=warp;
float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nkr));
float ss=x.x*x.x+x.y*x.y;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
float r=rsqrtf(ss*(1.f/D)+1e-5f);
float a=x.x*r,c=x.y*r;
if(p.rope_theta>0.f){
"""
_d90=r"""float a2=a*r2.x-c*r2.y,c2=a*r2.y+c*r2.x;a=a2;c=c2;
}
const size_t rowoff=(size_t)nloc*rowb+kvh*D;
const uint8_t kb0=to_e4m3(a/kscale),kb1=to_e4m3(c/kscale);
const float2 v=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nvr));
const uint8_t vb0=to_e4m3(v.x/vscale),vb1=to_e4m3(v.y/vscale);
"""
_d91=r"""
const int c=warp>>2,wq=warp&3;
mb_wait(&full4,0);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
if(c){
const int u=tid-128;
for(int i=u;i<512;i+=384){
"""
_d92=r"""const uint32_t ws[4]={w0.x,w0.y,w0.z,w0.w};
uint32_t hv[8];
#pragma unroll
for(int k2=0;k2<4;k2++)fp8x4_h2(ws[k2],hv[2*k2],hv[2*k2+1]);
uint8_t*dst=vbuf+sl*SVC_VB+((kk>>3)*8+2*q4)*128+(kk&7)*16;
*reinterpret_cast<uint4*>(dst)=make_uint4(hv[0],hv[1],hv[2],hv[3]);
*reinterpret_cast<uint4*>(dst+128)=make_uint4(hv[4],hv[5],hv[6],hv[7]);
}
if(edge){
if(u<32){
const int key=u>>2,q4=u&3;
const uint4 w0= *reinterpret_cast<const uint4*>(ev+key*64+q4*16);
const uint32_t ws[4]={w0.x,w0.y,w0.z,w0.w};
uint32_t hv[8];
#pragma unroll
for(int k2=0;k2<4;k2++)fp8x4_h2(ws[k2],hv[2*k2],hv[2*k2+1]);
uint8_t*dst=evb+(2*q4)*128+key*16;
*reinterpret_cast<uint4*>(dst)=make_uint4(hv[0],hv[1],hv[2],hv[3]);
*reinterpret_cast<uint4*>(dst+128)=make_uint4(hv[4],hv[5],hv[6],hv[7]);
}else if(u<96){
*reinterpret_cast<uint4*>(evb+1024+(u-32)*16)=make_uint4(0u,0u,0u,0u);
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
svx_bar_arrive(9,512);
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}else{
uint64_t dqa[2],dk[2];
#pragma unroll
for(int ks=0;ks<2;ks++){dqa[ks]=gdesc4(qt+ks*256,128,512);dk[ks]=gdesc4(tk+ks*256,128,512);}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
"""
_d93=r"""if(edge){
uint64_t dke[2];
#pragma unroll
for(int ks=0;ks<2;ks++)dke[ks]=gdesc4(ek+ks*256,128,512);
wg_fence4();
SVX_S128E(sx,se,dqa,dk,dke);
}else{
wg_fence4();
SVX_S128(sx,dqa,dk);
}
"""
_d94=r"""asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(ra),"f"(v.x),"f"(v.y),"r"(rb): "memory");
}
}
}

if(tid==0)
"""
_d95=r"""const float2 gv_=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gr));
float sg0_=1.f/(1.f+__expf(-gv_.x)),sg1_=1.f/(1.f+__expf(-gv_.y));
asm volatile("" : "+f"(sg0_),"+f"(sg1_));
mb_wait(&rbar,0);
"""
_d96=r"""float2 mlv[16],ovv[16];
#pragma unroll
for(int m=0;m<16;m++){mlv[m]= *reinterpret_cast<const float2*>(&rcv[m][warp][64]);ovv[m]= *reinterpret_cast<const float2*>(&rcv[m][warp][16*(lane&3)+2*(lane>>2)]);}
float Mx;
{
float t_[16];
#pragma unroll
for(int m=0;m<16;m++)t_[m]=mlv[m].x;
t_[0]=fmaxf(t_[0],t_[8]);t_[1]=fmaxf(t_[1],t_[9]);t_[2]=fmaxf(t_[2],t_[10]);t_[3]=fmaxf(t_[3],t_[11]);t_[4]=fmaxf(t_[4],t_[12]);t_[5]=fmaxf(t_[5],t_[13]);t_[6]=fmaxf(t_[6],t_[14]);t_[7]=fmaxf(t_[7],t_[15]);
t_[0]=fmaxf(t_[0],t_[4]);t_[1]=fmaxf(t_[1],t_[5]);t_[2]=fmaxf(t_[2],t_[6]);t_[3]=fmaxf(t_[3],t_[7]);
t_[0]=fmaxf(t_[0],t_[2]);t_[1]=fmaxf(t_[1],t_[3]);
t_[0]=fmaxf(t_[0],t_[1]);
Mx=t_[0];
}
float ls0=0.f,ls1=0.f,a00=0.f,a01=0.f,a10=0.f,a11=0.f;
#pragma unroll
for(int m=0;m<16;m+=2){
const float sc0=mlv[m].x<=0.5f*NEG?0.f:ex2(mlv[m].x-Mx),sc1=mlv[m+1].x<=0.5f*NEG?0.f:ex2(mlv[m+1].x-Mx);
ls0+=mlv[m].y*sc0;a00+=ovv[m].x*sc0;a10+=ovv[m].y*sc0;
ls1+=mlv[m+1].y*sc1;a01+=ovv[m+1].x*sc1;a11+=ovv[m+1].y*sc1;
}
const float a0=a00+a01,a1=a10+a11;
const float inv=vscale/(ls0+ls1);
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float rn=inv*rsqrtf(ss*(inv*inv)*(1.f/D)+1e-5f);
"""
_d97=r"""torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor out,
int64_t B,int64_t L,int64_t hq,int64_t hkv,int64_t page,int64_t window,
double rope_theta,double qk_factor,double sm_scale){
"""
_d98=r"""p.rope_theta=rope_theta;p.qk_factor=qk_factor;p.sm_scale=sm_scale;
p.counter=nullptr;p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
static bool init=false;
if(!init){
"""
_d99=r"""cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=16;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
"""
_d100=r"""asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
const int split=blockIdx.x,b=blockIdx.y,pair=blockIdx.z;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
int seq;asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq): "l"(p.seq_lens+b): "memory");
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const __nv_bfloat16*qrow=p.qkv+(size_t)b*qkv_w;

uint4 qx[2][2];
#pragma unroll
for(int hh=0;hh<2;hh++){
const __nv_bfloat16*qs=qrow+((pair*2+hh)*G+g)*D+16*t;
qx[hh][0]=ds2_ld16(qs);qx[hh][1]=ds2_ld16(qs+8);
}
const float posf=(float)p.positions[b];
const float kscale= *p.k_scale,vscale= *p.v_scale;
const float rinv=p.rope_theta>0.f?1.f/powf(p.rope_theta,(float)(2*lane)/D):0.f;
const int hi=seq+1;
const int lo=p.window?max(0,seq-p.window+1):0;
const int k0=lo+split*p.chunk;
const int k1=min(hi,k0+p.chunk);
if(k0>=hi)return;
"""
_d101=r"""float cs=1.f,sn=0.f;
if(p.rope_theta>0.f)rope_sincos(posf*rinv,&sn,&cs);
float c8[8],s8[8];
#pragma unroll
for(int j=0;j<8;j++){c8[j]=__shfl_sync(0xffffffffu,cs,8*t+j);s8[j]=__shfl_sync(0xffffffffu,sn,8*t+j);}
uint32_t qb[2][4][2];
#pragma unroll
for(int hh=0;hh<2;hh++){
float x[16];
ds2_bf8(qx[hh][0],x);ds2_bf8(qx[hh][1],x+8);
float ss=0.f;
#pragma unroll
for(int e=0;e<16;e++)ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);
#pragma unroll
for(int j=0;j<8;j++){
float a=x[2*j]*r,c=x[2*j+1]*r;
if(p.rope_theta>0.f){const float a2=a*c8[j]-c*s8[j],c2=a*s8[j]+c*c8[j];a=a2;c=c2;}
x[2*j]=a;x[2*j+1]=c;
}
#pragma unroll
for(int ks=0;ks<4;ks++){qb[hh][ks][0]=pack_h2(x[4*ks],x[4*ks+1]);qb[hh][ks][1]=pack_h2(x[4*ks+2],x[4*ks+3]);}
}
"""
_d102=r"""const long long nloc=p.cache_loc[b];

const int nh=lane>>4,nd=4*(lane&15);
const uint2 kx2=__ldg(reinterpret_cast<const uint2*>(qrow+(p.hq+pair*2+nh)*D+nd));
const uint2 vx2=__ldg(reinterpret_cast<const uint2*>(qrow+(p.hq+p.hkv+pair*2+nh)*D+nd));
float kf[4],vf[4];
{
const float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.x)),c=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.y));
kf[0]=a.x;kf[1]=a.y;kf[2]=c.x;kf[3]=c.y;
const float2 va2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.x)),vc2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.y));
vf[0]=va2.x;vf[1]=va2.y;vf[2]=vc2.x;vf[3]=vc2.y;
}
float ss=kf[0]*kf[0]+kf[1]*kf[1]+kf[2]*kf[2]+kf[3]*kf[3];
#pragma unroll
for(int m=1;m<16;m<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);

const float cA=__shfl_sync(0xffffffffu,cs,nd>>1),sA=__shfl_sync(0xffffffffu,sn,nd>>1);
const float cB=__shfl_sync(0xffffffffu,cs,(nd>>1)+1),sB=__shfl_sync(0xffffffffu,sn,(nd>>1)+1);
float k0n=kf[0]*r,k1n=kf[1]*r,k2n=kf[2]*r,k3n=kf[3]*r;
if(p.rope_theta>0.f){
const float a0=k0n*cA-k1n*sA,a1=k0n*sA+k1n*cA,b0=k2n*cB-k3n*sB,b1=k2n*sB+k3n*cB;
k0n=a0;k1n=a1;k2n=b0;k3n=b1;
}
const uint32_t kw32=(uint32_t)to_e4m3(k0n/kscale)|((uint32_t)to_e4m3(k1n/kscale)<<8)|((uint32_t)to_e4m3(k2n/kscale)<<16)|((uint32_t)to_e4m3(k3n/kscale)<<24);
const uint32_t vw32=(uint32_t)to_e4m3(vf[0]/vscale)|((uint32_t)to_e4m3(vf[1]/vscale)<<8)|((uint32_t)to_e4m3(vf[2]/vscale)<<16)|((uint32_t)to_e4m3(vf[3]/vscale)<<24);
{
const size_t no=(size_t)nloc*rowb+(size_t)(pair*2+nh)*D+nd;
*reinterpret_cast<uint32_t*>(p.kc+no)=kw32;
*reinterpret_cast<uint32_t*>(p.vc+no)=vw32;
}
uint32_t knw[2][4],vnw[2][2];
#pragma unroll
for(int hh=0;hh<2;hh++){
#pragma unroll
for(int w4=0;w4<4;w4++)knw[hh][w4]=__shfl_sync(0xffffffffu,kw32,hh*16+4*t+w4);
#pragma unroll
for(int w2=0;w2<2;w2++)vnw[hh][w2]=__shfl_sync(0xffffffffu,vw32,hh*16+2*g+w2);
}
#pragma unroll
for(int hh=0;hh<2;hh++){
const uint4 kn=make_uint4(knw[hh][0],knw[hh][1],knw[hh][2],knw[hh][3]);
"""
_d103=r"""uint32_t ka[4][4];
#pragma unroll
for(int ks=0;ks<4;ks++){
const uint32_t w0=ks==0?kq[hh][0].x:ks==1?kq[hh][0].y:ks==2?kq[hh][0].z:kq[hh][0].w;
const uint32_t w1=ks==0?kq[hh][1].x:ks==1?kq[hh][1].y:ks==2?kq[hh][1].z:kq[hh][1].w;
fp8x4_h2(w0,ka[ks][0],ka[ks][2]);
fp8x4_h2(w1,ka[ks][1],ka[ks][3]);
}
float s[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int ks=0;ks<4;ks++)mma16(s,ka[ks],qb[hh][ks][0],qb[hh][ks][1]);

float mx0=fmaxf(ok0?s[0]:NEG,ok1?s[2]:NEG),mx1=fmaxf(ok0?s[1]:NEG,ok1?s[3]:NEG);
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
const float m0=mx0<=0.5f*NEG?NEG:mx0*sl2,m1=mx1<=0.5f*NEG?NEG:mx1*sl2;
const float e0=ok0?ex2(fmaf(s[0],sl2,-m0)):0.f,e1=ok0?ex2(fmaf(s[1],sl2,-m1)):0.f;
const float e2=ok1?ex2(fmaf(s[2],sl2,-m0)):0.f,e3=ok1?ex2(fmaf(s[3],sl2,-m1)):0.f;
float l0=e0+e2,l1=e1+e3;
#pragma unroll
for(int m=4;m<32;m<<=1){
l0+=__shfl_xor_sync(0xffffffffu,l0,m);
l1+=__shfl_xor_sync(0xffffffffu,l1,m);
}
mm[hh][0]=m0;mm[hh][1]=m1;ll[hh][0]=l0;ll[hh][1]=l1;
uint32_t va[4][4];
#pragma unroll
for(int pr=0;pr<2;pr++){
const uint2 wa=vq[hh][2*pr],wb=vq[hh][2*pr+1];
uint32_t x;
x=prmt(wa.x,wb.x,0x5140);fp8x4_h2(x,va[0][2*pr],va[1][2*pr]);
x=prmt(wa.x,wb.x,0x7362);fp8x4_h2(x,va[2][2*pr],va[3][2*pr]);
x=prmt(wa.y,wb.y,0x5140);fp8x4_h2(x,va[0][2*pr+1],va[1][2*pr+1]);
x=prmt(wa.y,wb.y,0x7362);fp8x4_h2(x,va[2][2*pr+1],va[3][2*pr+1]);
}
const uint32_t pb0=movtrans(pack_h2(e0,e1)),pb1=movtrans(pack_h2(e2,e3));
#pragma unroll
for(int dt=0;dt<4;dt++){
o[hh][dt][0]=o[hh][dt][1]=o[hh][dt][2]=o[hh][dt][3]=0.f;
mma16(o[hh][dt],va[dt],pb0,pb1);
}
}

"""
_d104=r"""__shared__ __align__(16)float mrg[8][2][G][68];
#pragma unroll
for(int hh=0;hh<2;hh++){
float*my= &mrg[warp][hh][0][0];
*reinterpret_cast<float4*>(my+(2*t)*68+8*g)=make_float4(o[hh][0][0],o[hh][1][0],o[hh][2][0],o[hh][3][0]);
*reinterpret_cast<float4*>(my+(2*t)*68+8*g+4)=make_float4(o[hh][0][2],o[hh][1][2],o[hh][2][2],o[hh][3][2]);
*reinterpret_cast<float4*>(my+(2*t+1)*68+8*g)=make_float4(o[hh][0][1],o[hh][1][1],o[hh][2][1],o[hh][3][1]);
*reinterpret_cast<float4*>(my+(2*t+1)*68+8*g+4)=make_float4(o[hh][0][3],o[hh][1][3],o[hh][2][3],o[hh][3][3]);
if(g==0){
*reinterpret_cast<float2*>(my+(2*t)*68+64)=make_float2(mm[hh][0],ll[hh][0]);
*reinterpret_cast<float2*>(my+(2*t+1)*68+64)=make_float2(mm[hh][1],ll[hh][1]);
}
}
__syncthreads();
{
const int hh=tid>>7,r=(tid>>4)&7,d0=(tid&15)*4;
float2 mlw[8];float4 ow[8];
#pragma unroll
for(int w=0;w<8;w++){
mlw[w]= *reinterpret_cast<const float2*>(&mrg[w][hh][r][64]);
ow[w]= *reinterpret_cast<const float4*>(&mrg[w][hh][r][d0]);
}
float M=NEG;
#pragma unroll
for(int w=0;w<8;w++)M=fmaxf(M,mlw[w].x);
float lsum=0.f,acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int w=0;w<8;w++){
const float sc=mlw[w].x<=0.5f*NEG?0.f:ex2(mlw[w].x-M);
lsum+=mlw[w].y*sc;
acc[0]+=ow[w].x*sc;acc[1]+=ow[w].y*sc;acc[2]+=ow[w].z*sc;acc[3]+=ow[w].w*sc;
}
const size_t bb=(((size_t)b*p.hkv+pair*2+hh)*p.splits+split)*G+r;
*reinterpret_cast<float4*>(p.part_o+bb*D+d0)=make_float4(acc[0],acc[1],acc[2],acc[3]);
if(d0==0)reinterpret_cast<float2*>(p.part_ml)[bb]=make_float2(M,lsum);
}
}

"""
_d105=r"""torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor out,
int64_t B,int64_t hq,int64_t hkv,int64_t page,int64_t window,int64_t nsplit,
double rope_theta,double qk_factor,double sm_scale){
TORCH_CHECK(hq==G*hkv&&hkv%2==0,"ds2: heads");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.part_o=part_o.data_ptr<float>();
p.part_ml=part_ml.data_ptr<float>();
p.B=B;p.L=1;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
p.window=window;p.chunk=DS2_KEYS;p.splits=nsplit;p.s_tot=nsplit;
p.rope_theta=rope_theta;p.qk_factor=qk_factor;p.sm_scale=sm_scale;
"""
_d106=r"""if(B>=DS2_COMBB)launch_comb_sv16(dim3(hkv,B),stream,p,reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
else launch_combine(dim3(hq,B),stream,p,reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

"""
_d107=r"""#pragma unroll
for(int bk=0;bk<2;bk++){
const int kr0=__shfl_sync(0xffffffffu,prow,16*bk+g),kr1=__shfl_sync(0xffffffffu,prow,16*bk+g+8);
int vr[4];
vr[0]=__shfl_sync(0xffffffffu,prow,16*bk+2*t);vr[1]=__shfl_sync(0xffffffffu,prow,16*bk+2*t+1);
vr[2]=__shfl_sync(0xffffffffu,prow,16*bk+2*t+8);vr[3]=__shfl_sync(0xffffffffu,prow,16*bk+2*t+9);
#pragma unroll
"""
_d108=r"""const uint2 vn=make_uint2(vnw[hh][0],vnw[hh][1]);
#pragma unroll
for(int bk=0;bk<2;bk++){
if(bk!=nb)continue;
if(g==rn)kq[bk][hh][0]=kn;
if(g+8==rn)kq[bk][hh][1]=kn;
if(2*t==rn)vq[bk][hh][0]=vn;
if(2*t+1==rn)vq[bk][hh][1]=vn;
if(2*t+8==rn)vq[bk][hh][2]=vn;
if(2*t+9==rn)vq[bk][hh][3]=vn;
}
}
}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
bool okb[2][2];
#pragma unroll
for(int bk=0;bk<2;bk++){okb[bk][0]=kw+16*bk+g<k1;okb[bk][1]=kw+16*bk+g+8<k1;}
float mm[2][2],ll[2][2],o[2][4][4];
#pragma unroll
"""
_d109=r"""uint32_t ka[4][4];
#pragma unroll
for(int ks=0;ks<4;ks++){
const uint32_t w0=ks==0?kq[bk][hh][0].x:ks==1?kq[bk][hh][0].y:ks==2?kq[bk][hh][0].z:kq[bk][hh][0].w;
const uint32_t w1=ks==0?kq[bk][hh][1].x:ks==1?kq[bk][hh][1].y:ks==2?kq[bk][hh][1].z:kq[bk][hh][1].w;
fp8x4_h2(w0,ka[ks][0],ka[ks][2]);
fp8x4_h2(w1,ka[ks][1],ka[ks][3]);
}
s[bk][0]=s[bk][1]=s[bk][2]=s[bk][3]=0.f;
#pragma unroll
for(int ks=0;ks<4;ks++)mma16(s[bk],ka[ks],qb[hh][ks][0],qb[hh][ks][1]);
}

float mx0=NEG,mx1=NEG;
#pragma unroll
for(int bk=0;bk<2;bk++){
mx0=fmaxf(mx0,fmaxf(okb[bk][0]?s[bk][0]:NEG,okb[bk][1]?s[bk][2]:NEG));
mx1=fmaxf(mx1,fmaxf(okb[bk][0]?s[bk][1]:NEG,okb[bk][1]?s[bk][3]:NEG));
}
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
const float m0=mx0<=0.5f*NEG?NEG:mx0*sl2,m1=mx1<=0.5f*NEG?NEG:mx1*sl2;
float e[2][4],l0=0.f,l1=0.f;
#pragma unroll
for(int bk=0;bk<2;bk++){
e[bk][0]=okb[bk][0]?ex2(fmaf(s[bk][0],sl2,-m0)):0.f;e[bk][1]=okb[bk][0]?ex2(fmaf(s[bk][1],sl2,-m1)):0.f;
e[bk][2]=okb[bk][1]?ex2(fmaf(s[bk][2],sl2,-m0)):0.f;e[bk][3]=okb[bk][1]?ex2(fmaf(s[bk][3],sl2,-m1)):0.f;
l0+=e[bk][0]+e[bk][2];l1+=e[bk][1]+e[bk][3];
}
#pragma unroll
for(int m=4;m<32;m<<=1){
l0+=__shfl_xor_sync(0xffffffffu,l0,m);
l1+=__shfl_xor_sync(0xffffffffu,l1,m);
}
mm[hh][0]=m0;mm[hh][1]=m1;ll[hh][0]=l0;ll[hh][1]=l1;
#pragma unroll
for(int dt=0;dt<4;dt++)o[hh][dt][0]=o[hh][dt][1]=o[hh][dt][2]=o[hh][dt][3]=0.f;
#pragma unroll
for(int bk=0;bk<2;bk++){
uint32_t va[4][4];
#pragma unroll
for(int pr=0;pr<2;pr++){
const uint2 wa=vq[bk][hh][2*pr],wb=vq[bk][hh][2*pr+1];
uint32_t x;
x=prmt(wa.x,wb.x,0x5140);fp8x4_h2(x,va[0][2*pr],va[1][2*pr]);
x=prmt(wa.x,wb.x,0x7362);fp8x4_h2(x,va[2][2*pr],va[3][2*pr]);
x=prmt(wa.y,wb.y,0x5140);fp8x4_h2(x,va[0][2*pr+1],va[1][2*pr+1]);
x=prmt(wa.y,wb.y,0x7362);fp8x4_h2(x,va[2][2*pr+1],va[3][2*pr+1]);
}
const uint32_t pb0=movtrans(pack_h2(e[bk][0],e[bk][1])),pb1=movtrans(pack_h2(e[bk][2],e[bk][3]));
#pragma unroll
for(int dt=0;dt<4;dt++)mma16(o[hh][dt],va[dt],pb0,pb1);
}
}

"""
_d110=r"""p.window=window;p.chunk=2*DS2_KEYS;p.splits=nsplit;p.s_tot=nsplit;
p.rope_theta=rope_theta;p.qk_factor=qk_factor;p.sm_scale=sm_scale;
p.counter=nullptr;p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
"""
_d111=r"""const int split=blockIdx.x,b=blockIdx.y,kvh0=blockIdx.z;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
int seq;asm volatile("ld.global.b32 %0, [%1];" : "=r"(seq): "l"(p.seq_lens+b): "memory");
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const __nv_bfloat16*qrow=p.qkv+(size_t)b*qkv_w;
uint32_t gr=0u;
"""
_d112=r"""__shared__ __align__(8)uint64_t rbar;
if(tid==0){
mb_init(&rbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
float pM=NEG,pL=0.f,pa0=0.f,pa1=0.f,pa2=0.f,pa3=0.f;
const float rinv=p.rope_theta>0.f?1.f/powf(p.rope_theta,(float)(2*lane)/D):0.f;
const int hi=seq+1;
const int lo=p.window?max(0,seq-p.window+1):0;
const int k0=lo+split*p.chunk;
const int k1=min(hi,k0+p.chunk);
"""
_d113=r"""for(int hh=0;hh<1;hh++){
float x[16];
ds2_bf8(qx[hh][0],x);ds2_bf8(qx[hh][1],x+8);
float ss=0.f;
#pragma unroll
for(int e=0;e<16;e++)ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);
#pragma unroll
for(int j=0;j<8;j++){
float a=x[2*j]*r,c=x[2*j+1]*r;
if(p.rope_theta>0.f){const float a2=a*c8[j]-c*s8[j],c2=a*s8[j]+c*c8[j];a=a2;c=c2;}
x[2*j]=a;x[2*j+1]=c;
}
#pragma unroll
for(int ks=0;ks<4;ks++){qb[hh][ks][0]=pack_h2(x[4*ks],x[4*ks+1]);qb[hh][ks][1]=pack_h2(x[4*ks+2],x[4*ks+3]);}
}
"""
_d114=r"""const size_t no=(size_t)nloc*rowb+(size_t)(kvh0+nh)*D+nd;
if(lane<16){
*reinterpret_cast<uint32_t*>(p.kc+no)=kw32;
*reinterpret_cast<uint32_t*>(p.vc+no)=vw32;
}
}
uint32_t knw[2][4],vnw[2][2];
#pragma unroll
for(int hh=0;hh<1;hh++){
#pragma unroll
for(int w4=0;w4<4;w4++)knw[hh][w4]=__shfl_sync(0xffffffffu,kw32,hh*16+4*t+w4);
#pragma unroll
for(int w2=0;w2<2;w2++)vnw[hh][w2]=__shfl_sync(0xffffffffu,vw32,hh*16+2*g+w2);
}
#pragma unroll
for(int hh=0;hh<1;hh++){
const uint4 kn=make_uint4(knw[hh][0],knw[hh][1],knw[hh][2],knw[hh][3]);
"""
_d115=r"""__shared__ __align__(16)float mrg[8][1][G][68];
#pragma unroll
for(int hh=0;hh<1;hh++){
float*my= &mrg[warp][hh][0][0];
*reinterpret_cast<float4*>(my+(2*t)*68+8*g)=make_float4(o[hh][0][0],o[hh][1][0],o[hh][2][0],o[hh][3][0]);
*reinterpret_cast<float4*>(my+(2*t)*68+8*g+4)=make_float4(o[hh][0][2],o[hh][1][2],o[hh][2][2],o[hh][3][2]);
*reinterpret_cast<float4*>(my+(2*t+1)*68+8*g)=make_float4(o[hh][0][1],o[hh][1][1],o[hh][2][1],o[hh][3][1]);
*reinterpret_cast<float4*>(my+(2*t+1)*68+8*g+4)=make_float4(o[hh][0][3],o[hh][1][3],o[hh][2][3],o[hh][3][3]);
if(g==0){
*reinterpret_cast<float2*>(my+(2*t)*68+64)=make_float2(mm[hh][0],ll[hh][0]);
*reinterpret_cast<float2*>(my+(2*t+1)*68+64)=make_float2(mm[hh][1],ll[hh][1]);
}
}
__syncthreads();
if(tid<128){
const int hh=0,r=(tid>>4)&7,d0=(tid&15)*4;
float2 mlw[8];float4 ow[8];
#pragma unroll
for(int w=0;w<8;w++){
mlw[w]= *reinterpret_cast<const float2*>(&mrg[w][hh][r][64]);
ow[w]= *reinterpret_cast<const float4*>(&mrg[w][hh][r][d0]);
}
float M=NEG;
#pragma unroll
for(int w=0;w<8;w++)M=fmaxf(M,mlw[w].x);
float lsum=0.f,acc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int w=0;w<8;w++){
const float sc=mlw[w].x<=0.5f*NEG?0.f:ex2(mlw[w].x-M);
lsum+=mlw[w].y*sc;
acc[0]+=ow[w].x*sc;acc[1]+=ow[w].y*sc;acc[2]+=ow[w].z*sc;acc[3]+=ow[w].w*sc;
}
pa0=acc[0];pa1=acc[1];pa2=acc[2];pa3=acc[3];pM=M;pL=lsum;
}
}

asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(tid<128){
const int r=(tid>>4)&7,d0=(tid&15)*4,dst=r;
uint32_t ra,rb;
"""
_d116=r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb): "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(dst));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra),"f"(pa0),"f"(pa1),"f"(pa2),"f"(pa3),"r"(rb): "memory");
if(d0==0){
uint32_t rm;
"""
_d117=r"""auto stream=at::cuda::getCurrentCUDAStream();
TORCH_CHECK(nsplit==16,"dsc: 16 splits (full window) required");
static bool init=false;
if(!init){cudaFuncSetAttribute(dsch_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);init=true;}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(nsplit,B,hkv);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=stream;
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=16;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
const cudaError_t e=cudaLaunchKernelEx(&cfg,dsch_kernel,p);
TORCH_CHECK(e==cudaSuccess,"dsch launch: ",cudaGetErrorString(e));
}
"""
_d118=r"""const int s8=lane>>3,d0=8*(lane&7);
#pragma unroll
for(int i=0;i<4;i++){
const int row=4*(warp+8*i)+s8;
if(row<2*G){
if constexpr(EARLY)
asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[i].x),"=r"(xr[i].y),"=r"(xr[i].z),"=r"(xr[i].w)
: "l"(p.qkv+(size_t)row*D+d0));
else
xr[i]= *reinterpret_cast<const uint4*>(p.qkv+(size_t)row*D+d0);
}
}
}
if constexpr(EARLY){
if(warp<2){
asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(knew): "l"(p.qkv+(size_t)(p.hq+warp)*D+2*lane));
asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(vnew): "l"(p.qkv+(size_t)(p.hq+p.hkv+warp)*D+2*lane));
}
}
if constexpr(FIN)if(!p.outf)
asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw.x),"=r"(graw.y)
: "l"(p.qkv+(size_t)(p.hq+2*p.hkv)*D+((tid>>7)*G+((tid>>4)&7))*D+(tid&15)*4));
"""
_d119=r"""const bool edge=(kb+32>qp+1)||(kb+32>kwend);
float sum0=0.f,sum1=0.f;
if(!edge){
float mx0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));
float mx1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
float nm0=fmaxf(m_[0],mx0*sl2),nm1=fmaxf(m_[1],mx1*sl2);
if(__any_sync(0xffffffffu,nm0>m_[0]||nm1>m_[1])){
float c0=ex2(m_[0]-nm0),c1=ex2(m_[1]-nm1);
l_[0]*=c0;l_[1]*=c1;
#pragma unroll
for(int dt=0;dt<4;dt++){o[dt][0]*=c0;o[dt][1]*=c1;o[dt][2]*=c0;o[dt][3]*=c1;}
m_[0]=nm0;m_[1]=nm1;
}
"""
_d120=r"""for(int hh=0;hh<2;hh++){
int key=kb+mt*16+g+hh*8;
bool ok=key<=qp&&key<kwend;
float v0=ok?s[mt][2*hh]*sl2:PFB1_NEG;
float v1=ok?s[mt][2*hh+1]*sl2:PFB1_NEG;
s[mt][2*hh]=v0;s[mt][2*hh+1]=v1;
mx0=fmaxf(mx0,v0);mx1=fmaxf(mx1,v1);
}
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
float nm0=fmaxf(m_[0],mx0),nm1=fmaxf(m_[1],mx1);
float c0=ex2(m_[0]-nm0),c1=ex2(m_[1]-nm1);
m_[0]=nm0;m_[1]=nm1;
l_[0]*=c0;l_[1]*=c1;
#pragma unroll
for(int dt=0;dt<4;dt++){o[dt][0]*=c0;o[dt][1]*=c1;o[dt][2]*=c0;o[dt][3]*=c1;}
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hh=0;hh<2;hh++){
"""
_d121=r"""int64_t variant,torch::Tensor stamps){
pfb1q5f::P1 p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();p.v_scale=v_scale.data_ptr<float>();
p.part_o=part_o.data_ptr<float>();p.part_ml=part_ml.data_ptr<float>();
p.acc=acc.data_ptr<float>();p.sync=sync.data_ptr<int>();
p.stamps=stamps.numel()?reinterpret_cast<unsigned long long*>(stamps.data_ptr()):nullptr;
"""
_d122=r"""p.hq=(int)hq;p.hkv=(int)hkv;p.page=(int)page;p.max_pages=(int)page_table.size(1);
p.chunk=(int)chunk;p.nsplit=(int)nsplit;p.num_rows=(int)(kc.size(0)*kc.size(1));
p.qk_factor=(float)qk_factor;p.sm_scale=(float)sm_scale;
auto st=at::cuda::getCurrentCUDAStream().stream();
switch(variant){
case 1:pfb1q5f::launch_fb1<true,false>(p,st);break;
case 2:pfb1q5f::launch_fb1<false,true>(p,st);break;
case 3:pfb1q5f::launch_fb1<true,true>(p,st);break;
case 10:pfb1q5f::launch_fb1<false,false,true>(p,st);break;
case 11:pfb1q5f::launch_fb1<true,false,true>(p,st);break;
case 12:pfb1q5f::launch_fb1<false,true,true>(p,st);break;
case 13:pfb1q5f::launch_fb1<true,true,true>(p,st);break;
case 6:pfb1q5f::launch_fb1<false,true,false,true>(p,st);break;
case 7:pfb1q5f::launch_fb1<true,true,false,true>(p,st);break;
case 16:pfb1q5f::launch_fb1<false,true,true,true>(p,st);break;
case 17:pfb1q5f::launch_fb1<true,true,true,true>(p,st);break;
default:pfb1q5f::launch_fb1<false,false>(p,st);break;
}
}
"""
_d123=r"""const __nv_bfloat16*v8=reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
for(int i=0;i<8;i++)f[i]=__bfloat162float(v8[i]);
}
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++)sq=rn_fma(f[i],f[i],sq);
#pragma unroll
for(int m=16;m;m>>=1)sq=rn_add(sq,__shfl_xor_sync(0xffffffffu,sq,m));
"""
_d124=r"""const float inv=rn_rsqrt(rn_fma(tot,1.f/4096.f,eps));
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(rn_mul(rn_mul(f[i],inv),ww[i]));
"""
_d125=r"""const unsigned mask=__match_any_sync(0xffffffffu,e);
ec[r]=e;mc[r]=mask;
if(q<nq&&e>=0&&(mask&((1u<<lane)-1u))==0)wcnt[q][e]=(unsigned short)__popc(mask);
}
__syncthreads();
if(warp<NE){
const int e=warp;
int carry=0;
for(int q0=0;q0<nq;q0+=32){
const int q=q0+lane;
int v=q<nq?wcnt[q][e]:0,incl=v;
#pragma unroll
for(int d=1;d<32;d<<=1){int u=__shfl_up_sync(0xffffffffu,incl,d);if(lane>=d)incl+=u;}
if(q<nq)wcnt[q][e]=(unsigned short)(carry+incl-v);
carry+=__shfl_sync(0xffffffffu,incl,31);
}
if(lane==0)cnt[e]=carry;
}
__syncthreads();
"""
_d126=r"""for(int k=lane;k<nce;k+=32){
const int kp=k& ~1;
const bool hp=kp+1<nce&&cbw+kp+2<=lim;
meta->chunk_e[cbw+k]=warp;meta->chunk_tok0[cbw+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)):k*BG_TOK;
}
"""
_d127=r"""auto stream=at::cuda::getCurrentCUDAStream();
static int sms=0;
const int st1=NST1*KPS*(10240+BG_TOK*BG_XROW)+1024;
const int st2=NST2*KPS*(10240+BG_TOK*BG_XROW)+1024;
if(!sms){
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
"""
_d128=r"""{
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(sms);cfg.blockDim=dim3(1024);cfg.dynamicSmemBytes=0;cfg.stream=stream;
cudaLaunchAttribute la[1];
la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed=f32?1:0;
cfg.attrs=la;cfg.numAttrs=1;
"""
_d129=r"""const uint32_t M0=0x81C081C0u;
__nv_bfloat162 sg2= *reinterpret_cast<__nv_bfloat162*>(&spg),s82= *reinterpret_cast<__nv_bfloat162*>(&sp8);
__nv_bfloat162 bg=hsel?__high2bfloat162(sg2):__low2bfloat162(sg2);
__nv_bfloat162 b8=hsel?__high2bfloat162(s82):__low2bfloat162(s82);
"""
_d130=r"""__nv_bfloat162 r0=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0),bg);
__nv_bfloat162 r1=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1),b8);
__nv_bfloat162 r2=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2),bg);
__nv_bfloat162 r3=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3),b8);
a0= *reinterpret_cast<uint32_t*>(&r0);a1= *reinterpret_cast<uint32_t*>(&r1);
a2= *reinterpret_cast<uint32_t*>(&r2);a3= *reinterpret_cast<uint32_t*>(&r3);
}

"""
_d131=r"""uint32_t c0=w&M0,c1=(w<<6)&M0,c2=__funnelshift_l(w,w,10)&M0;
uint32_t c3=((w<<4)^(w>>4))&M0;
__nv_bfloat162 r0=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0),bg);
__nv_bfloat162 r1=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1),b8);
__nv_bfloat162 r2=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2),bg);
__nv_bfloat162 r3=__hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3),b8);
a0= *reinterpret_cast<uint32_t*>(&r0);a1= *reinterpret_cast<uint32_t*>(&r1);
a2= *reinterpret_cast<uint32_t*>(&r2);a3= *reinterpret_cast<uint32_t*>(&r3);
}
"""
_d132=r"""uint32_t ug[TILES],vg[TILES],u8[TILES],v8[TILES];
#pragma unroll
for(int T=0;T<TILES;T++){
ug[T]=sc_lo(sg[T]);vg[T]=sc_hi(sg[T]);u8[T]=sc_lo(s8[T]);v8[T]=sc_hi(s8[T]);
}
"""
_d133=r"""long long a,b;
split_k<(long long)(UNITS/DIV)*KGROUPS,KS>=0?KS:((TILES==2&& !G2P)?SPK1:SPK2)>((long long)(R.base[NE]/DIV)*KGROUPS,a,b);
long long i0=a;
while(i0<b){
int e,ch;long long i1,unit0;
find_segT<DIV>(R,i0,b,e,ch,i1,unit0);
"""
_d134=r"""#pragma unroll
for(int T=0;T<TILES;T++)
#pragma unroll
for(int nn=0;nn<2;nn++)acc[T][nn][0]=acc[T][nn][1]=acc[T][nn][2]=acc[T][nn][3]=0.f;
const float gs=gscale[e];
"""
_d135=r"""int tok0=nn*8+2*t,tok1=tok0+1;
#pragma unroll
for(int T=0;T<TILES;T++){
float*o0=outbuf+(size_t)(slot0+tok0)*OUTW+T*TOFF;
float*o1=outbuf+(size_t)(slot0+tok1)*OUTW+T*TOFF;
if(tok0<nt){red_add(o0+r0,acc[T][nn][0]*gs);red_add(o0+r1,acc[T][nn][2]*gs);}
if(tok1<nt){red_add(o1+r0,acc[T][nn][1]*gs);red_add(o1+r1,acc[T][nn][3]*gs);}
acc[T][nn][0]=acc[T][nn][1]=acc[T][nn][2]=acc[T][nn][3]=0.f;
}
}
}
}
}
}
"""
_d136=r"""consumer_sync();
if(threadIdx.x==0){
unsigned int old;
const unsigned int e3w = (blockIdx.x == 0 ? 257u - gridDim.x : 1u);
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;" : "=r"(old) : "l"(bar), "r"(e3w) : "memory");
unsigned int target = (old / ((gridDim.x & ~0xFFu) | 0x100u) + 1) * ((gridDim.x & ~0xFFu) | 0x100u);
"""
_d137=r"""Y0[k]=__ldcg(reinterpret_cast<const float4*>(yr));Y1[k]=__ldcg(reinterpret_cast<const float4*>(yr+4));
}else{
Y0[k]=make_float4(0.f,0.f,0.f,0.f);Y1[k]=Y0[k];
}
}
"""
_d138=r"""if(!(sl[k]>=0))continue;
float yv[8]={Y0[k].x,Y0[k].y,Y0[k].z,Y0[k].w,Y1[k].x,Y1[k].y,Y1[k].z,Y1[k].w};
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++){const float z=__bfloat162float(__float2bfloat16(yv[i]))*nwf[i];yv[i]=z;sq+=z*z;}
Y0[k]=make_float4(yv[0],yv[1],yv[2],yv[3]);Y1[k]=make_float4(yv[4],yv[5],yv[6],yv[7]);
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
"""
_d139=r"""acc[0]+=Y0[k].x*r;acc[1]+=Y0[k].y*r;acc[2]+=Y0[k].z*r;acc[3]+=Y0[k].w*r;
acc[4]+=Y1[k].x*r;acc[5]+=Y1[k].y*r;acc[6]+=Y1[k].z*r;acc[7]+=Y1[k].w*r;
}
uint4 ov;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(acc[i]);
"""
_d140=r"""cudaLaunchAttribute la[1];
la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=la;cfg.numAttrs=1;
"""
_d141=r"""const int s=id&1;
mbar_wait(empty+s,((id>>1)&1)^1);
mbar_expect_tx(full+s,M1_UNIT_BYTES);
bulk_g2s(ring+s*M1_UNIT_BYTES,P.w1u+((size_t)le[j>>8]*256+(j&255))*M1_UNIT_BYTES,M1_UNIT_BYTES,full+s,pol_first());
}
for(int j=ua;j<ub;j+=2,id++){
const int s=id&1,n2=min(2,ub-j);
mbar_wait(empty+s,((id>>1)&1)^1);
mbar_expect_tx(full+s,n2*M1_SLAB_BYTES);
for(int q=0;q<n2;q++)
bulk_g2s(ring+s*M1_UNIT_BYTES+q*M1_SLAB_BYTES,P.w2t+((size_t)le[(j+q)>>8]*256+((j+q)&255))*M1_SLAB_BYTES,
M1_SLAB_BYTES,full+s,pol_first());
}
}
return;
}
"""
_d142=r"""unsigned int ydb_bar=0;
if(tid==0)asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ydb_bar): "l"(P.bar));
__shared__ int ydb_par_s;
float gsr1=0.f,gsr2=0.f;
if(tid<NE){
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr1): "l"(P.gs1+tid));
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(gsr2): "l"(P.gs2+tid));
}
__shared__ float gs1s[NE],gs2s[NE];
"""
_d143=r"""#pragma unroll
for(int h=0;h<2;h++){
const int f=(warp*4+2*t+h)*64+4*g;
red_add4(yr+f,acc2[0][h]*gsc,acc2[1][h]*gsc,acc2[2][h]*gsc,acc2[3][h]*gsc);
red_add4(yr+f+32,acc2[0][2+h]*gsc,acc2[1][2+h]*gsc,acc2[2][2+h]*gsc,acc2[3][2+h]*gsc);
}
}
"""
_d144=r"""const uint8_t*gp=sl+gq*576;
const uint4 cw= *reinterpret_cast<const uint4*>(gp+lane*16);
const uint2 sw= *reinterpret_cast<const uint2*>(gp+512+g*8);
const uint32_t l0=sc_lo(sw.x),h0=sc_hi(sw.x),l1=sc_lo(sw.y),h1=sc_hi(sw.y);
uint32_t a0,a1,a2,a3;
"""
_d145=r"""const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nvr);
float nwf[8];
#pragma unroll
for(int i=0;i<8;i++)nwf[i]=__bfloat162float(n8[i]);
#pragma unroll
for(int k=0;k<8;k++){
"""
_d146=r"""P.w1u=w1u.data_ptr<uint8_t>();P.w2t=w2t.data_ptr<uint8_t>();
P.x=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());P.ids=ids.data_ptr<int>();P.wts=wts.data_ptr<float>();
P.gs1=gs1.data_ptr<float>();P.gs2=gs2.data_ptr<float>();
P.nw=reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
P.ybuf=ybuf.data_ptr<float>();P.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
"""
_d147=r"""__shared__ int s_tok[4096];
const bool w0=blockIdx.x==0;
__shared__ unsigned short wcnt[(4096+31)/32+1][NE];
__shared__ int cnt[NE],off[NE+1];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,nwarps=blockDim.x>>5;
const int nq=(n+31)>>5;
for(int i=tid;i<nq*NE;i+=blockDim.x)(&wcnt[0][0])[i]=0;
__syncthreads();
"""
_d148=r"""if(e>=0){
s=off[e]+wcnt[q][e]+__popc(mask&((1u<<lane)-1u));
s_tok[s]=i>>3;
if(w0){slot_tok[s]=i>>3;slot_w[s]=wts[i];}
}
if(w0)tok_slot[i]=s;
}
}
__syncthreads();
const int nsl=off[NE];
for(int sl=blockIdx.x*2+(threadIdx.x>>9);sl<nsl;sl+=gridDim.x*2){
const uint4*src=reinterpret_cast<const uint4*>(x+(size_t)s_tok[sl]*4096);
uint4*dst=reinterpret_cast<uint4*>(xg+(size_t)sl*4096);
dst[threadIdx.x&511]=src[threadIdx.x&511];
}
"""
_d149=r"""int sl[8];float swv[8];
#pragma unroll
for(int k=0;k<8;k++){sl[k]=__ldcg(tok_slot+tk*8+k);}
#pragma unroll
for(int k=0;k<8;k++)swv[k]=sl[k]>=0?__ldcg(slot_w+sl[k]):0.f;
const uint4 nv= *reinterpret_cast<const uint4*>(nw+c);
"""
_d150=r"""float*wp=wsp+(size_t)sl[k]*4096+c;
const float4 a=__ldcg(reinterpret_cast<const float4*>(wp)),b=__ldcg(reinterpret_cast<const float4*>(wp+4));
__nv_bfloat162 p0=__floats2bfloat162_rn(a.x,a.y),p1=__floats2bfloat162_rn(a.z,a.w);
__nv_bfloat162 p2=__floats2bfloat162_rn(b.x,b.y),p3=__floats2bfloat162_rn(b.z,b.w);
yv[k]=make_uint4(*reinterpret_cast<uint32_t*>(&p0),*reinterpret_cast<uint32_t*>(&p1),*reinterpret_cast<uint32_t*>(&p2),*reinterpret_cast<uint32_t*>(&p3));
}else{
"""
_d151=r"""#pragma unroll
for(int k=0;k<8;k++){
sq[k]=0.f;
const __nv_bfloat16*y8=reinterpret_cast<const __nv_bfloat16*>(&yv[k]);
if(sl[k]>=0){
#pragma unroll
for(int i=0;i<8;i++){const float z=__bfloat162float(y8[i])*__bfloat162float(n8[i]);sq[k]+=z*z;}
}
}
#pragma unroll
for(int k=0;k<8;k++)
#pragma unroll
for(int m=16;m;m>>=1)sq[k]+=__shfl_xor_sync(0xffffffffu,sq[k],m);
"""
_d152=r"""for(int w=0;w<16;w++)tot+=red[lane][w];
float swl=swv[0];
#pragma unroll
for(int k=1;k<8;k++)if(lane==k)swl=swv[k];
rl=rsqrtf(tot*(1.f/4096.f)+1e-8f)*swl;
}
#pragma unroll
for(int k=0;k<8;k++){
const float r=__shfl_sync(0xffffffffu,rl,k);
if(sl[k]<0)continue;
const __nv_bfloat16*y8=reinterpret_cast<const __nv_bfloat16*>(&yv[k]);
#pragma unroll
for(int i=0;i<8;i++)acc[i]+=(__bfloat162float(y8[i])*__bfloat162float(n8[i]))*r;
}
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out+(size_t)tk*4096+c)=o;
}
"""
_d153=r"""static_assert(!RAW||T3,"main dl raw: raw scales only in the t3 loop");
constexpr int UNIT=RAW?576:640;
constexpr int ITEM=TILES*UNIT;
constexpr int CODE_STRIDE=DUAL?UNIT:512;
constexpr int SC_OFF=DUAL?512:TILES*512;
"""
_d154=r"""for(int i=0;i<4*NJ;i++)d[A][i]=0.f;
if constexpr(T3){

const uint32_t t3_ring=smem_u32(smem),t3_full=smem_u32(full),t3_empty=smem_u32(empty);

const uint32_t g2m_wb=DUAL?(uint32_t)((warp>>2)*(KPS*4*ITEM)+(warp&3)*ITEM):(uint32_t)(warp*ITEM);
const uint32_t t3_wo=g2m_wb+(uint32_t)(lane*16);
const uint32_t t3_so=g2m_wb+(uint32_t)(DUAL?512+g*(RAW?8:16):SC_OFF+g*(TILES*(RAW?8:16)));
uint32_t t3_st=t3_ring+(uint32_t)(cst*(KPS*STAGE));
for(int kg0=kb;kg0<ke;kg0+=KPS){
t3_wait(t3_full+(uint32_t)(cst*8),(uint32_t)cph);
#pragma unroll
for(int sub=0;sub<KPS;sub++){
const uint32_t sb=t3_st+(uint32_t)(sub*(DUAL?4*ITEM:STAGE));
const uint32_t g2m_x=DUAL?t3_st+(uint32_t)(KPS*8*ITEM+sub*(8*NJ*BG_XROW)):sb+(uint32_t)XOFF;
const uint64_t db0=((uint64_t)0x40000040u<<32)|(uint64_t)((g2m_x>>4)|0x10000u);
if constexpr(DUAL){
"""
_d155=r"""#pragma unroll
for(int A=0;A<2;A++){
const uint4 wA=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));
uint32_t ugA,vgA,u8A,v8A;
if constexpr(RAW){
const uint2 rs=t3_ld8(sb+t3_so+(uint32_t)(A*UNIT));
ugA=sc_lo(rs.x);vgA=sc_hi(rs.x);u8A=sc_lo(rs.y);v8A=sc_hi(rs.y);
}else{
const uint4 sc=t3_ld16(sb+t3_so+(uint32_t)(A*640));
ugA=sc.x;vgA=sc.y;u8A=sc.z;v8A=sc.w;
}
#pragma unroll
"""
_d156=r"""asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
}else{
uint4 w[TILES];
uint32_t ug[TILES],vg[TILES],u8[TILES],v8[TILES];
#pragma unroll
for(int A=0;A<TILES;A++){
w[A]=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));
if constexpr(RAW){
const uint2 rs=t3_ld8(sb+t3_so+(uint32_t)(DUAL?A*UNIT:A*8));
ug[A]=sc_lo(rs.x);vg[A]=sc_hi(rs.x);u8[A]=sc_lo(rs.y);v8[A]=sc_hi(rs.y);
}else{
const uint4 sc=t3_ld16(sb+t3_so+(uint32_t)(DUAL?A*640:A*16));
ug[A]=sc.x;vg[A]=sc.y;u8[A]=sc.z;v8[A]=sc.w;
}
}
uint32_t a[2][TILES][4];
#pragma unroll
for(int ks=0;ks<4;ks++){
#pragma unroll
for(int A=0;A<TILES;A++){
uint32_t ws=ks==0?w[A].x:ks==1?w[A].y:ks==2?w[A].z:w[A].w;
dq4xs(ws,(ks&1)?vg[A]:ug[A],(ks&1)?v8[A]:u8[A],ks>>1,
a[ks&1][A][0],a[ks&1][A][1],a[ks&1][A][2],a[ks&1][A][3]);
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int A=0;A<TILES;A++)wg_mma<NJ>(d[A],a[ks&1][A],db0+2*ks);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if(lane==0)t3_arrive(t3_empty+(uint32_t)(cst*8));
if(++cst==NST){cst=0;cph^=1;t3_st=t3_ring;}else{t3_st+=(uint32_t)(KPS*STAGE);}
}
}else{
for(int kg0=kb;kg0<ke;kg0+=KPS){
const int st=cst;
mbar_wait(full+st,cph);
#pragma unroll
for(int sub=0;sub<KPS;sub++){
const uint8_t*base=smem+(st*KPS+sub)*STAGE;
const uint8_t*wi=base+warp*ITEM;
const uint64_t db0=make_desc_sw128(base+XOFF);
uint4 w[TILES];
uint32_t ug[TILES],vg[TILES],u8[TILES],v8[TILES];
#pragma unroll
for(int A=0;A<TILES;A++){
w[A]= *reinterpret_cast<const uint4*>(wi+A*CODE_STRIDE+lane*16);
const uint4 sc= *reinterpret_cast<const uint4*>(DUAL?wi+A*640+512+g*16:wi+SC_OFF+g*(TILES*16)+A*16);
ug[A]=sc.x;vg[A]=sc.y;u8[A]=sc.z;v8[A]=sc.w;
}
uint32_t a[2][TILES][4];
#pragma unroll
for(int ks=0;ks<4;ks++){
#pragma unroll
for(int A=0;A<TILES;A++){
uint32_t ws=ks==0?w[A].x:ks==1?w[A].y:ks==2?w[A].z:w[A].w;
dq4xs(ws,(ks&1)?vg[A]:ug[A],(ks&1)?v8[A]:u8[A],ks>>1,
a[ks&1][A][0],a[ks&1][A][1],a[ks&1][A][2],a[ks&1][A][3]);
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int A=0;A<TILES;A++)wg_mma<NJ>(d[A],a[ks&1][A],db0+2*ks);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if(lane==0)mbar_arrive(empty+st);
if(++cst==NST){cst=0;cph^=1;}
}
}
"""
_d157=r"""const int r0=(ug*BG_UNITS+warp)*16+g,r1=r0+8;
constexpr int WSW=DUAL?4096:TILES*4096;
constexpr int TROWS=DUAL?256:128;
if(nparts>1){

#pragma unroll
for(int j=0;j<NJ;j++){
#pragma unroll
for(int h=0;h<2;h++){
int tk=8*j+2*t+h;
if(tk<ntok){
float*wrow=ws+(size_t)(slot0+tk)*WSW;
"""
_d158=r"""#pragma unroll
for(int A=0;A<TILES;A++){
const int c0=DUAL?(ug*16+2*warp+A)*16+g:A*4096+r0;
red_add(wrow+c0,d[A][4*j+h]*gs);
red_add(wrow+c0+8,d[A][4*j+h+2]*gs);
}
}
}
}
"""
_d159=r"""
constexpr int TPR=256/TROWS,FXB=8;
const int rr=ug*TROWS+(tid%TROWS),tk0=tid/TROWS;
constexpr bool G1=(TILES==2&& !DUAL);
for(int tb=0;tb<ntok;tb+=FXB*TPR){
float vg[FXB],vu[FXB];
#pragma unroll
for(int i=0;i<FXB;i++){
const int tk=tb+tk0+i*TPR;
vg[i]=0.f;vu[i]=0.f;
if(tk<ntok){
const float*wrow=ws+(size_t)(slot0+tk)*WSW;
vg[i]=__ldcg(wrow+rr);
if(G1)vu[i]=__ldcg(wrow+4096+rr);
}
}
#pragma unroll
for(int i=0;i<FXB;i++){
const int tk=tb+tk0+i*TPR;
if(tk<ntok){
float*wrow=ws+(size_t)(slot0+tk)*WSW;
__nv_bfloat16*orow=out+(size_t)(slot0+tk)*4096;
if(G1){
float hg=__bfloat162float(__float2bfloat16(vg[i]));
float hu=__bfloat162float(__float2bfloat16(vu[i]));
orow[rr]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
__stcg(wrow+rr,0.f);__stcg(wrow+4096+rr,0.f);
}else{
orow[rr]=__float2bfloat16(vg[i]);
__stcg(wrow+rr,0.f);
}
}
}
}
if(tid==0)cnt[tile]=0;
}
"""
_d160=r"""#pragma unroll
for(int h=0;h<2;h++){
if(tk[h]<ntok){
__nv_bfloat16*orow=out+(size_t)(slot0+tk[h])*4096;
if(DUAL){
#pragma unroll
for(int A=0;A<2;A++){
const int q0=(ug*16+2*warp+A)*16+g;
orow[q0]=__float2bfloat16(d[A][4*j+h]*gs);
orow[q0+8]=__float2bfloat16(d[A][4*j+h+2]*gs);
}
}else if(TILES==2){
"""
_d161=r"""#pragma unroll
for(int rr=0;rr<2;rr++){
float hg=__bfloat162float(__float2bfloat16(d[0][4*j+h+2*rr]*gs));
float hu=__bfloat162float(__float2bfloat16(d[TILES-1][4*j+h+2*rr]*gs));
orow[rr?r1:r0]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
"""
_d162=r"""const int g2x_hj=(ntok+7)>>3;
const int g=lane>>2,t=lane&3;
const int slot=DUAL?(warp>>1):(warp&3),A=DUAL?(warp&1):(warp>>2);
const int coff=A*(DUAL?UNIT:512)+lane*16;
const int soff=DUAL?A*UNIT+512+g*(RAW?8:16):1024+g*(RAW?16:32)+A*(RAW?8:16);
float d[4*NJ];
#pragma unroll
for(int i=0;i<4*NJ;i++)d[i]=0.f;

const uint32_t t3_ring=smem_u32(smem),t3_full=smem_u32(full),t3_empty=smem_u32(empty);
const uint32_t t3_wo=(uint32_t)(slot*ITEM+coff),t3_so=(uint32_t)(slot*ITEM+soff);
uint32_t t3_st=t3_ring+(uint32_t)(cst*(KPS*STAGE));
for(int kg0=0;kg0<64;kg0+=KPS){
t3_wait(t3_full+(uint32_t)(cst*8),(uint32_t)cph);
#pragma unroll
for(int sub=0;sub<KPS;sub++){
const uint32_t sb=t3_st+(uint32_t)(sub*(DUAL?4*ITEM:STAGE));
const uint32_t g2m_x=DUAL?t3_st+(uint32_t)(KPS*4*ITEM+sub*(8*g2x_hj*BG_XROW)):sb+(uint32_t)XOFF_H;
const uint64_t db0=((uint64_t)0x40000040u<<32)|(uint64_t)((g2m_x>>4)|0x10000u);
const uint4 w=t3_ld16(sb+t3_wo);
uint4 sc;
if constexpr(RAW){
const uint2 rs=t3_ld8(sb+t3_so);
sc.x=sc_lo(rs.x);sc.y=sc_hi(rs.x);sc.z=sc_lo(rs.y);sc.w=sc_hi(rs.y);
}else{
sc=t3_ld16(sb+t3_so);
}
"""
_d163=r"""for(int hh=0;hh<2;hh++){
const int tk=8*j+2*t+hh;
if(tk<ntok){
__nv_bfloat16*orow=out+(size_t)(slot0+tk)*4096;
orow[q0]=__float2bfloat16(d[4*j+hh]*gs);
orow[q0+8]=__float2bfloat16(d[4*j+hh+2]*gs);
}
}
}
return;
}


if(warp>=4){
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int rr=0;rr<2;rr++){
__nv_bfloat162 v=__floats2bfloat162_rn(d[4*j+2*rr]*gs,d[4*j+2*rr+1]*gs);
xch[((warp&3)*16+2*j+rr)*32+lane]= *reinterpret_cast<uint32_t*>(&v);
}
}
"""
_d164=r"""if(warp<4){
const int r0=(ug*BG_UNITS+4*h+warp)*16+g,r1=r0+8;
#pragma unroll
for(int j=0;j<NJ;j++){
#pragma unroll
for(int rr=0;rr<2;rr++){
const uint32_t uv=xch[(warp*16+2*j+rr)*32+lane];
const __nv_bfloat162 u2= *reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
for(int hh=0;hh<2;hh++){
const int tk=8*j+2*t+hh;
if(tk<ntok){
const float hg=__bfloat162float(__float2bfloat16(d[4*j+hh+2*rr]*gs));
const float hu=__bfloat162float(hh?__high2bfloat16(u2):__low2bfloat16(u2));
out[(size_t)(slot0+tk)*4096+(rr?r1:r0)]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
}
}
}
}
}

"""
_d165=r"""const int x=s<16?P-r*s:0;
int ti,p,n;
if(b<x*(s+1)){ti=b/(s+1);p=b-ti*(s+1);n=s+1;}
else{const int bb=b-x*(s+1);ti=x+bb/s;p=bb-(ti-x)*s;n=s;if(ti>=r)return false;}
tile=q*P+ti;kb=KPS*((64/KPS)*p/n);ke=KPS*((64/KPS)*(p+1)/n);np=n;
return true;
}
"""
_d166=r"""constexpr int ITEM=2*(RAW?576:640);
constexpr int STAGE=(BG_UNITS*ITEM+1023)/1024*1024+BG_TOK*BG_XROW;
constexpr int RING=NST1*KPS*STAGE;
static_assert(RING%1024==0,"mdb vg1: ring alignment");
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw))&1023u))&1023u);
__shared__ __align__(8)uint64_t vfull[2][8],vempty[2][8];
__shared__ int vflag[2];
"""
_d167=r"""(int)blockIdx.x+vr*(int)gridDim.x,(int)(threadIdx.x&255u),vfull[vr],vempty[vr],
&vflag[vr],vxch[vr],vr);
}else{
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if(w==24||w==25){
const int vr=__shfl_sync(0xffffffffu,w-24,0);
gemm_t2_body<2,0,HOT,RAW,-1,false,2>(wL,xm,meta,gscale,out,ws,cnt,smem+RING*vr,2*(int)gridDim.x,
(int)blockIdx.x+vr*(int)gridDim.x,256+(int)(threadIdx.x&31u),vfull[vr],vempty[vr],
&vflag[vr],vxch[vr],vr);
"""
_d168=r"""constexpr int ITEM=2*(RAW?576:640);
constexpr int WBYTES=BG_UNITS*ITEM;
constexpr int XOFF=(WBYTES+1023)/1024*1024;
constexpr int STAGE=XOFF+BG_TOK*BG_XROW;
"""
_d169=r"""XMaps m1,m2;
make_xmaps(m1,xg.data_ptr(),nslots);
make_xmaps(m2,inter.data_ptr(),nslots);
BigMeta*bm=reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
"""
_d170=r"""if(zb<0||zb>=nz||dirty<=0)return;
const unsigned n4=(unsigned)dirty*1024u;
const unsigned a=n4*(unsigned)zb/(unsigned)nz,b=n4*(unsigned)(zb+1)/(unsigned)nz;
float4*w4=reinterpret_cast<float4*>(wsz);
for(unsigned i=a+(unsigned)t;i<b;i+=(unsigned)nt)__stcg(w4+i,make_float4(0.f,0.f,0.f,0.f));
}
"""
_d171=r"""if(q>=nq)break;
const int i=32*q+lane;
int e= -1;
if(i<n){const int v=idv[k]-local_start;if(v>=0&&v<NE)e=v;}
const unsigned mask=__match_any_sync(0xffffffffu,e);
"""
_d172=r"""asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int e=blockIdx.x,tid=threadIdx.x,lane=tid&31,warp=tid>>5;
const float4*wr=reinterpret_cast<const float4*>(W+(size_t)e*8192)+tid;
float4 w[8];
#pragma unroll
for(int j=0;j<8;j++)w[j]=__ldg(wr+256*j);
"""
_d173=r"""float b[8];
if(c<nb){
uint4 v= *reinterpret_cast<const uint4*>(br+(size_t)r*nb+c);
const __nv_bfloat16*v8=reinterpret_cast<const __nv_bfloat16*>(&v);
"""
_d174=r"""#pragma unroll
for(int i=0;i<8;i++){st[i]=al[i]*sv[i]+be[i]*(b[i]*invb);ss+=st[i]*st[i];}
float*so=s_out+(size_t)r*8192+c;
*reinterpret_cast<float4*>(so)=make_float4(st[0],st[1],st[2],st[3]);
*reinterpret_cast<float4*>(so+4)=make_float4(st[4],st[5],st[6],st[7]);
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
"""
_d175=r"""const int T=stream.size(0);
auto s_out=torch::empty_like(stream);
auto y=torch::empty({T,8192},br.options());
torch::Tensor y32;
if(want32)y32=torch::empty({T,8192},stream.options());
"""
_d176=r"""}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

const float4 al0= *reinterpret_cast<const float4*>(alpha+c),al1= *reinterpret_cast<const float4*>(alpha+c+4);
const float4 be0= *reinterpret_cast<const float4*>(beta+c),be1= *reinterpret_cast<const float4*>(beta+c+4);
const float4 n0= *reinterpret_cast<const float4*>(next_w+c),n1= *reinterpret_cast<const float4*>(next_w+c+4);
"""
_d177=r"""const float sc[8]={is0.x,is0.y,is0.z,is0.w,is1.x,is1.y,is1.z,is1.w};
#pragma unroll
for(int i=0;i<8;i++)b[i]=__bfloat162float(v8[i])*sc[i];
}else{
#pragma unroll
for(int i=0;i<8;i++)b[i]=0.f;
}
"""
_d178=r"""if(warp==0){
float t=lane<NW?red[1][lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)t+=__shfl_xor_sync(0xffffffffu,t,m);
if(lane<C)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
"""
_d179=r"""const float invs=rsqrtf(ts*(1.f/8192.f)+eps);
const float nw[8]={n0.x,n0.y,n0.z,n0.w,n1.x,n1.y,n1.z,n1.w};
float y[8];
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++){y[i]=st[i]*invs*nw[i];o8[i]=__float2bfloat16(y[i]);}
*reinterpret_cast<uint4*>(y_out+(size_t)r*8192+c)=o;
if(y32){
float*yo=y32+(size_t)r*8192+c;
*reinterpret_cast<float4*>(yo)=make_float4(y[0],y[1],y[2],y[3]);
*reinterpret_cast<float4*>(yo+4)=make_float4(y[4],y[5],y[6],y[7]);
}
}

"""
_d180=r"""}
float*so=s_out+(size_t)r*8192+c;
*reinterpret_cast<float4*>(so)=make_float4(st[0],st[1],st[2],st[3]);
*reinterpret_cast<float4*>(so+4)=make_float4(st[4],st[5],st[6],st[7]);
"""
_d181=r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(8,T);cfg.blockDim=dim3(128);cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=8;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
const float*isp=in_scale.has_value()?in_scale->data_ptr<float>():nullptr;
float*y32p=want32?y32.data_ptr<float>():nullptr;
"""
_d182=r"""asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"""
_d183=r""": "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
"""
_d184=r"""cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute la[1];
la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;la[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=la;cfg.numAttrs=1;
"""

































































































import threading as _threading
from torch.utils.cpp_extension import load_inline as _load_inline_sync


class _Lazy:

 def __init__(self, a, kw):
  self._r, self._e = None, None
  self._t = _threading.Thread(target=self._run, args=(a, kw), daemon=True)
  self._t.start()

 def _run(self, a, kw):
  try:
   self._r = _load_inline_sync(*a, **kw)
  except BaseException as e:
   self._e = e

 def __getattr__(self, name):
  self._t.join()
  if self._e is not None:
   raise self._e
  return getattr(self._r, name)


def _bg_load(*a, **kw):
 return _Lazy(a, kw)



from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

P_CUDA_SRC = (r"""#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace cg=cooperative_groups;

#undef L
#undef LL
#undef R
namespace kg_ln{
"""+_d0+r"""__shared__ int last_flag;
"""+_d1+r"""float*wss=ws+(size_t)s*N*TOK;
#pragma unroll
for(int q=0;q<RT;q++){
const int row0=row_base+(warp*RT+q)*16+g;
#pragma unroll
for(int j=0;j<NJ;j++){
*reinterpret_cast<float2*>(wss+(size_t)row0*TOK+j*8+2*t)=make_float2(acc[q][j][0],acc[q][j][1]);
*reinterpret_cast<float2*>(wss+(size_t)(row0+8)*TOK+j*8+2*t)=make_float2(acc[q][j][2],acc[q][j][3]);
}
}
__threadfence();
__syncthreads();
if(threadIdx.x==0)last_flag=atomicAdd(cnt+blockIdx.y,1)==S-1;
__syncthreads();
if(!last_flag)return;
__threadfence();
constexpr int G4=ROWS*TOK/4;
constexpr int PER=(G4+NTH-1)/NTH;
float4 a[PER];
#pragma unroll
for(int p=0;p<PER;p++)a[p]=make_float4(0.f,0.f,0.f,0.f);
for(int s0=0;s0<S;s0+=4){
float4 v[4][PER];
#pragma unroll
for(int u=0;u<4;u++)
#pragma unroll
for(int p=0;p<PER;p++){
int q=threadIdx.x+NTH*p;
v[u][p]=(s0+u<S&&q<G4)
?__ldcg(reinterpret_cast<const float4*>(ws+(size_t)(s0+u)*N*TOK+(size_t)row_base*TOK+q*4))
:make_float4(0.f,0.f,0.f,0.f);
}
#pragma unroll
for(int u=0;u<4;u++)
#pragma unroll
for(int p=0;p<PER;p++){
a[p].x+=v[u][p].x;a[p].y+=v[u][p].y;a[p].z+=v[u][p].z;a[p].w+=v[u][p].w;
}
}
#pragma unroll
for(int p=0;p<PER;p++){
int q=threadIdx.x+NTH*p;
if(q>=G4)continue;
int r=(q*4)/TOK,tl=(q*4)%TOK;
int row=row_base+r;
float av[4]={a[p].x,a[p].y,a[p].z,a[p].w};
#pragma unroll
"""+_d2+r"""if(threadIdx.x==0)cnt[blockIdx.y]=0;
}
"""+_d3+r"""if(!attr){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,220*1024);attr=true;}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,Y);
cfg.blockDim=dim3(WARPS*32);
cfg.dynamicSmemBytes=smem;
"""+_d4+_d5+r"""void skinny_g(at::Tensor W,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor cnt,
"""+_d6+r"""L(1,4,3,128,1)L(2,4,3,128,2)
TORCH_CHECK(false,"bad config");
}

}

#undef L
#undef LL
#undef R
namespace kc_ln{
"""+_d0+_d1+r"""
__syncthreads();
float*P=reinterpret_cast<float*>(smem);
#pragma unroll
for(int q=0;q<RT;q++){
const int lr=(warp*RT+q)*16+g;
#pragma unroll
for(int j=0;j<NJ;j++){
*reinterpret_cast<float2*>(P+lr*TOK+j*8+2*t)=make_float2(acc[q][j][0],acc[q][j][1]);
*reinterpret_cast<float2*>(P+(lr+8)*TOK+j*8+2*t)=make_float2(acc[q][j][2],acc[q][j][3]);
}
}
cg::cluster_group cluster=cg::this_cluster();
cluster.sync();
constexpr int E4=ROWS*TOK/4;
const int per=E4/S;
const int q0=s*per;
for(int q=q0+threadIdx.x;q<q0+per;q+=NTH){
float4 a=make_float4(0.f,0.f,0.f,0.f);
for(int rk=0;rk<S;rk++){
const float4*rp=reinterpret_cast<const float4*>(cluster.map_shared_rank(P,rk));
float4 v=rp[q];
a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;
}
int r=(q*4)/TOK,tl=(q*4)%TOK;
int row=row_base+r;
float av[4]={a.x,a.y,a.z,a.w};
#pragma unroll
"""+_d2+r"""cluster.sync();
}
"""+_d3+r"""if(!attr){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,220*1024);
cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
attr=true;
}
TORCH_CHECK(((16*WARPS*RT*NJ*8/4)%S)==0,"tile not divisible by S");
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,Y);
cfg.blockDim=dim3(WARPS*32);
"""+_d7+r"""at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
"""+_d5+r"""void skinny_c(at::Tensor W,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor cnt,
"""+_d6+r"""L(1,2,4,128,1)L(1,2,6,128,1)L(2,4,3,128,1)
TORCH_CHECK(false,"bad config");
}

}

#undef L
#undef LL
#undef R
namespace kt_ln{

"""+_d8+r"""__device__ __forceinline__ void mbar_init(uint64_t*b,int cnt){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)),"r"(cnt));
}
__device__ __forceinline__ void mbar_expect(uint64_t*b,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)),"r"(bytes): "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t*b,int parity){
asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }"
:: "r"(smem_u32(b)),"r"(parity): "memory");
}
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t*b,int rank){
asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %0, %1; mbarrier.arrive.shared::cluster.b64 _, [ra]; }"
:: "r"(smem_u32(b)),"r"(rank): "memory");
}
__device__ __forceinline__ void tma2d(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(smem_u32(bar)): "memory");
}
__device__ __forceinline__ void tma2d_mc(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar,uint16_t mask){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;"
:: "r"(smem_u32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(smem_u32(bar)),"h"(mask): "memory");
}
__device__ __forceinline__ void wgmma_n8(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "l"(da),"l"(db));
}
__device__ __forceinline__ void wgmma_n16(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]): "l"(da),"l"(db));
}
"""+_d9+r"""__device__ __forceinline__ void wgmma_n256(float*d,uint64_t da,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %128, %129, p, 1, 1, 0, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]): "l"(da),"l"(db));
}





template<int NT,int WGS,int STAGES,int C,bool OUTF32,int RT>
__global__ void __launch_bounds__(WGS*128+32)
wgt_kernel(const __grid_constant__ CUtensorMap mw,const __grid_constant__ CUtensorMap mx,void*__restrict__ out,
int N,int KX,int m,int Ks){
constexpr int ROWS=64*WGS*RT;
constexpr int WB=ROWS*128;
constexpr int XB=NT*128;
constexpr int SB=WB+XB;
constexpr int XPART=NT/C;
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw)+1023)& ~(uintptr_t)1023);
uint64_t*full=reinterpret_cast<uint64_t*>(smem+STAGES*SB);
uint64_t*empty=full+STAGES;
const int tid=threadIdx.x;
const int s=blockIdx.x,S=gridDim.x;
const int cy=blockIdx.y%C;
const int k0=s*Ks;
const int row_base=blockIdx.y*ROWS;
const int kiters=Ks/64;
cg::cluster_group cluster=cg::this_cluster();
if(tid==0){
for(int i=0;i<STAGES;i++){mbar_init(full+i,1);mbar_init(empty+i,WGS*C);}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cluster.sync();
const int wg=tid>>7;
if(wg==WGS){
if((tid&31)==0){
uint16_t mask=0;
for(int y=0;y<C;y++)mask|=(uint16_t)(1u<<(s+y*S));
for(int it=0;it<kiters;it++){
int st=it%STAGES;
if(it>=STAGES)mbar_wait(empty+st,((it/STAGES)-1)&1);
uint8_t*base=smem+st*SB;
mbar_expect(full+st,SB);
int kk=k0+it*64;
tma2d(base,&mw,kk,row_base,full+st);
int kx=kk%KX;
if(C==1)tma2d(base+WB,&mx,kx,0,full+st);
else tma2d_mc(base+WB+cy*XPART*128,&mx,kx,cy*XPART,full+st,mask);
}
}
}else{
float d[RT][NT/2];
#pragma unroll
for(int q=0;q<RT;q++)
#pragma unroll
for(int i=0;i<NT/2;i++)d[q][i]=0.f;
auto release=[&](int st){
if((tid&127)==0){
if(C==1)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty+st)): "memory");
else for(int y=0;y<C;y++)mbar_arrive_cluster(empty+st,s+y*S);
}
};
for(int it=0;it<kiters;it++){
int st=it%STAGES;
mbar_wait(full+st,(it/STAGES)&1);
const uint8_t*base=smem+st*SB;
uint64_t db=make_desc(base+WB);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int q=0;q<RT;q++){
uint64_t da=make_desc(base+(wg*RT+q)*64*128);
#pragma unroll
for(int kk=0;kk<4;kk++){
if constexpr(NT==8)wgmma_n8(d[q],da+2*kk,db+2*kk);
else if constexpr(NT==16)wgmma_n16(d[q],da+2*kk,db+2*kk);
else if constexpr(NT==32)wgmma_n32(d[q],da+2*kk,db+2*kk);
else if constexpr(NT==64)wgmma_n64(d[q],da+2*kk,db+2*kk);
else if constexpr(NT==128)wgmma_n128(d[q],da+2*kk,db+2*kk);
else wgmma_n256(d[q],da+2*kk,db+2*kk);
}
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if(it>0)release((it-1)%STAGES);
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

asm volatile("bar.sync 1, %0;" :: "r"(WGS*128));
constexpr int CW=(ROWS*NT*4>STAGES*SB)?64:NT;
float*P=reinterpret_cast<float*>(smem);
const int wt=tid&127,warp=wt>>5,lane=tid&31;
const int lrow0=warp*16+(lane>>2);
for(int c0=0;c0<NT;c0+=CW){
if(c0>=m)break;
#pragma unroll
for(int q=0;q<RT;q++)
#pragma unroll
for(int i=0;i<NT/2;i++){
int col=(i>>2)*8+(lane&3)*2+(i&1);
int row=(wg*RT+q)*64+lrow0+8*((i>>1)&1);
if(col>=c0&&col<c0+CW)P[(col-c0)*ROWS+row]=d[q][i];
}
asm volatile("bar.sync 1, %0;" :: "r"(WGS*128));
if(S>1)cluster.sync();
constexpr int E4=ROWS*CW/4;
const int per=(E4+S-1)/S;
const int q0=s*per,q1=min(E4,q0+per);
for(int q=q0+tid;q<q1;q+=WGS*128){
float4 a=make_float4(0.f,0.f,0.f,0.f);
for(int rk=0;rk<S;rk++){
const float4*rp=reinterpret_cast<const float4*>(S>1?cluster.map_shared_rank(P,rk+cy*S):P);
float4 v=rp[q];
a.x+=v.x;a.y+=v.y;a.z+=v.z;a.w+=v.w;
}
int col=(q*4)/ROWS+c0,r=(q*4)%ROWS;
if(col<m){
size_t o=(size_t)col*N+row_base+r;
if(OUTF32)*reinterpret_cast<float4*>(reinterpret_cast<float*>(out)+o)=a;
else{
__nv_bfloat162 lo=__floats2bfloat162_rn(a.x,a.y),hi=__floats2bfloat162_rn(a.z,a.w);
uint2 u;u.x= *reinterpret_cast<uint32_t*>(&lo);u.y= *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out)+o)=u;
}
}
}
if(S>1)cluster.sync();
else asm volatile("bar.sync 1, %0;" :: "r"(WGS*128));
}
}
if(wg==WGS&&S>1){
__syncwarp();
constexpr int CW=(ROWS*NT*4>STAGES*SB)?64:NT;
for(int c0=0;c0<NT&&c0<m;c0+=CW){cluster.sync();cluster.sync();}
}
if(S*C>1)cluster.sync();
"""+_d10+r"""CUtensorMap m;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={row_bytes};
cuuint32_t box[2]={64,box_rows};
cuuint32_t es[2]={1,1};
CUresult r=g_encode(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"tensor map encode failed ",(int)r);
return m;
}

template<int NT,int WGS,int STAGES,int C,bool F32,int RT>
static void launch(const at::Tensor&W,const at::Tensor&x,at::Tensor&out,int N,int KA,int KX,int m,int S){
constexpr int ROWS=64*WGS*RT;
int Ks=KA/S;
CUtensorMap mw=make_map(W.data_ptr(),N,KA,(uint64_t)KA*2,ROWS);
CUtensorMap mx=make_map(x.data_ptr(),m,KX,(uint64_t)KX*2,NT/C);
size_t smem=(size_t)STAGES*(ROWS*128+NT*128)+2048;
auto kern=wgt_kernel<NT,WGS,STAGES,C,F32,RT>;
"""+_d11+r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,N/ROWS);
cfg.blockDim=dim3(WGS*128+32);
cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=S;at[0].val.clusterDim.y=C;at[0].val.clusterDim.z=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,mw,mx,out.data_ptr(),N,KX,m,Ks);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}

void wgemm(at::Tensor W,at::Tensor x,at::Tensor out,int64_t N,int64_t KA,int64_t KX,int64_t m,int64_t S,
int64_t nt,int64_t wgs,int64_t stages,int64_t c,int64_t rt){
bool f32=out.scalar_type()==at::kFloat;
#define L(NT_, WG_, ST_, C_, RT_) \
  if (nt == NT_ && wgs == WG_ && stages == ST_ && c == C_ && rt == RT_) { \
    TORCH_CHECK(!f32, "fp32 output not built"); \
    launch<NT_, WG_, ST_, C_, false, RT_>(W, x, out, N, KA, KX, m, S); return; }
L(32,1,16,1,1)L(32,1,6,1,1)L(128,1,8,1,1)
TORCH_CHECK(false,"bad config");
}

__device__ __forceinline__ void red_add(float*p,float v){
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p),"f"(v): "memory");
}



}

void skinny_g(at::Tensor W,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor cnt,int64_t N,int64_t KA,int64_t KX,
int64_t m,int64_t S,int64_t RPW,int64_t nj,int64_t warps,int64_t stages,int64_t kq){
kg_ln::skinny_g(W,x,out,ws,cnt,N,KA,KX,m,S,RPW,nj,warps,stages,kq);
}
void skinny_c(at::Tensor W,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor cnt,int64_t N,int64_t KA,int64_t KX,
int64_t m,int64_t S,int64_t RPW,int64_t nj,int64_t warps,int64_t stages,int64_t kq){
kc_ln::skinny_c(W,x,out,ws,cnt,N,KA,KX,m,S,RPW,nj,warps,stages,kq);
}
void wgemm(at::Tensor W,at::Tensor x,at::Tensor out,int64_t N,int64_t KA,int64_t KX,int64_t m,int64_t S,
int64_t nt,int64_t wgs,int64_t stages,int64_t c,int64_t rt){
kt_ln::wgemm(W,x,out,N,KA,KX,m,S,nt,wgs,stages,c,rt);
}
""")

P__ext = _bg_load(name="okc_dlpb20_v20_ln", cpp_sources="void skinny_g(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);void skinny_c(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor cnt, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t RPW, int64_t nj, int64_t warps, int64_t stages, int64_t kq);void wgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t N, int64_t KA, int64_t KX, int64_t m, int64_t S, int64_t nt, int64_t wgs, int64_t stages, int64_t c, int64_t rt);",
cuda_sources=P_CUDA_SRC, functions=["skinny_g", "skinny_c", "wgemm"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
P__g = _c = _t = P__ext


class P_Weights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 pooler: torch.Tensor
 unpooler: torch.Tensor
 router: torch.Tensor



P_CFG = {

("qkv_gate", 32): ("t", 4, 32, 1, 6, 1), ("pooler", 32): ("t", 2, 32, 1, 16, 1),
("pooler", 128): ("t", 2, 128, 1, 8, 1),
("pooler", 1): ("g", 4, 1, 4, 3, 128), ("pooler", 8): ("g", 4, 1, 4, 3, 128), ("pooler", 16): ("g", 4, 2, 4, 3, 128),
("unpooler", 1): ("c", 8, 1, 2, 6, 128), ("unpooler", 8): ("c", 8, 1, 2, 4, 128),
("qkv_gate", 1): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 8): ("c", 8, 1, 2, 4, 128), ("qkv_gate", 16): ("c", 8, 1, 4, 3, 128),
}


def P_bucket(m):
 return 1 if m == 1 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0)))))




Z_CUDA_SRC = (r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace zr_zrpw2{
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;}
__device__ __forceinline__ uint32_t lopf2(uint32_t a,uint32_t b,uint32_t c){
uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r): "r"(a),"r"(b),"r"(c));return r;}
__device__ __forceinline__ uint4 ldw(const void*p){
uint4 r;asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3},[%4];"
: "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));return r;}
"""+_d12+r"""__device__ __forceinline__ void mma(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}

struct Blk{uint4 lo[4];uint4 cd[2];uint2 tg,th;};

"""+_d13+_d14+r"""__device__ __forceinline__ void ldblk(Blk&b,const uint8_t*p,int lane,int g){
#pragma unroll
for(int j=0;j<4;j++)b.lo[j]=ldw(p+j*512+lane*16);
#pragma unroll
for(int j=0;j<2;j++)b.cd[j]=ldw(p+2048+j*512+lane*16);
b.tg=ldt(p+3072+g*8);
b.th=ldt(p+3072+64+g*8);
}

template<int NJ,int MODE>
__device__ __forceinline__ void consume(const Blk&b,const uint4(&xb)[4][NJ],float(&acc)[NJ][4]){
#pragma unroll
for(int p=0;p<4;p++){
"""+_d15+r"""uint32_t a0,a1,a2,a3;
if(MODE==0){
"""+_d16+r"""a0=prmt(L0,hg,0x5140);a2=prmt(L0,hg,0x7362);
a1=prmt(L1,hh,0x5140);a3=prmt(L1,hh,0x7362);
}else{
a0=L0;a1=L1;a2=C;a3=b.tg.x;
}
#pragma unroll
for(int j=0;j<NJ;j++)mma(acc[j],a0,a1,a2,a3,f?xb[p][j].z:xb[p][j].x,f?xb[p][j].w:xb[p][j].y);
}
}
}

template<int NJ,int RT,int UK,int MODE,int PW=0,int GX=0>
__global__ void __launch_bounds__(256,PW?3:1)zr_kernel(const uint8_t*__restrict__ Wc,const __nv_bfloat16*__restrict__ x,
__nv_bfloat16*__restrict__ out,const int*__restrict__ fptr,const int*__restrict__ fpos,
const float*__restrict__ fval,int N,int K,int m,const float*__restrict__ gxn,const float*__restrict__ gsg){
extern __shared__ float red[];
__nv_bfloat16*const gxs=reinterpret_cast<__nv_bfloat16*>(red+8*RT*16*8*NJ);
const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
const int KB=K/128,T0=blockIdx.x*RT;
int fb[RT],fe[RT];
#pragma unroll
for(int r=0;r<RT;r++){fb[r]=__ldg(fptr+T0+r);fe[r]=__ldg(fptr+T0+r+1);}
float acc[RT][NJ][4];
#pragma unroll
for(int r=0;r<RT;r++)
#pragma unroll
for(int j=0;j<NJ;j++)acc[r][j][0]=acc[r][j][1]=acc[r][j][2]=acc[r][j][3]=0.f;
if constexpr(PW){
"""+_d17+r"""

const uint4 a=ldx(gxn+warp*128+4*lane);
float s0,s1,s2,s3;
if constexpr(GX==1){
const uint4 s=ldx(gsg+warp*128+4*lane);
s0=__uint_as_float(s.x);s1=__uint_as_float(s.y);s2=__uint_as_float(s.z);s3=__uint_as_float(s.w);
"""+_d18+r"""uint4 xw[4][NJ];
#pragma unroll
for(int p=0;p<4;p++)
#pragma unroll
for(int j=0;j<NJ;j++){
const int n=8*j+g;
xw[p][j]=n<m?(GX? *reinterpret_cast<const uint4*>(gxs+warp*128+32*p+8*t)
:ldx(x+(size_t)n*K+warp*128+32*p+8*t)):make_uint4(0,0,0,0);
}
consume<NJ,MODE>(bw,xw,acc[0]);
}else{

asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int kb0=warp;kb0<KB;kb0+=8*UK){
Blk b[UK][RT];
uint4 xb[UK][4][NJ];
#pragma unroll
for(int u=0;u<UK;u++){
const int kb=min(kb0+8*u,KB-1);
#pragma unroll
for(int r=0;r<RT;r++)ldblk(b[u][r],Wc+((size_t)(T0+r)*KB+kb)*3200,lane,g);
#pragma unroll
for(int p=0;p<4;p++)
#pragma unroll
for(int j=0;j<NJ;j++){
const int n=8*j+g;
xb[u][p][j]=n<m?ldx(x+(size_t)n*K+kb*128+32*p+8*t):make_uint4(0,0,0,0);
}
}
#pragma unroll
for(int u=0;u<UK;u++){
if(kb0+8*u<KB){
#pragma unroll
for(int r=0;r<RT;r++)consume<NJ,MODE>(b[u][r],xb[u],acc[r]);
}
}
}
}
#pragma unroll
for(int r=0;r<RT;r++){
for(int e=fb[r];e<fe[r];e++){
"""+_d19+r"""for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<2;c++){
const int n=8*j+2*t+c;
if(n<m){
const float xv=GX?__bfloat162float(gxs[k]):__bfloat162float(x[(size_t)n*K+k]);
acc[r][j][2*h+c]=fmaf(xv,wv,fmaf(-xv,cv,acc[r][j][2*h+c]));
}
}
}
}
constexpr int R=RT*16,NN=8*NJ;
#pragma unroll
for(int r=0;r<RT;r++)
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int h=0;h<2;h++)
#pragma unroll
for(int c=0;c<2;c++)red[(warp*R+r*16+g+8*h)*NN+8*j+2*t+c]=acc[r][j][2*h+c];
__syncthreads();
for(int i=threadIdx.x;i<R*m;i+=256){
const int n=i/R,rr=i-n*R;
float s=0.f;
#pragma unroll
for(int w=0;w<8;w++)s+=red[(w*R+rr)*NN+n];
out[(size_t)n*N+T0*16+rr]=__float2bfloat16(s);
}
}

template<int NJ,int RT,int UK,int MODE>
void launch(const at::Tensor&Wc,const at::Tensor&x,at::Tensor&out,const at::Tensor&fptr,const at::Tensor&fpos,
const at::Tensor&fval,int N,int K,int m){
const int smem=8*RT*16*8*NJ*4;
auto fn=zr_kernel<NJ,RT,UK,MODE>;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,200*1024);attr=true;}
if constexpr(UK==1&&RT==1){
if(K==1024){
fn=zr_kernel<NJ,RT,UK,MODE,1>;
static bool attrp=false;
if(!attrp){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,200*1024);attrp=true;}
}
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(N/16/RT);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=smem;
"""+_d4+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,fn,(const uint8_t*)Wc.data_ptr<uint8_t>(),(const __nv_bfloat16*)x.data_ptr(),
(__nv_bfloat16*)out.data_ptr(),(const int*)fptr.data_ptr<int>(),(const int*)fpos.data_ptr<int>(),
(const float*)fval.data_ptr<float>(),N,K,m,(const float*)nullptr,(const float*)nullptr);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
}


void zrg_gx(at::Tensor Wc,at::Tensor xn,at::Tensor sg,at::Tensor out,at::Tensor fptr,at::Tensor fpos,at::Tensor fval,
"""+_d20+r"""auto fn=raw?zr_zrpw2::zr_kernel<1,1,1,0,1,2> :zr_zrpw2::zr_kernel<1,1,1,0,1,1>;
"""+_d21+r"""void zrg_gx3(at::Tensor Wc,at::Tensor xn,at::Tensor sg,at::Tensor out,at::Tensor fptr,at::Tensor fpos,at::Tensor fval,
"""+_d20+r"""TORCH_CHECK(raw,"zrg_gx3: BF16 gate rows");
auto fn=zr_zrpw2::zr_kernel<1,1,1,0,1,3>;
"""+_d21+r"""void zrg(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor fptr,at::Tensor fpos,at::Tensor fval,
int64_t N,int64_t K,int64_t m,int64_t UK){
const int NJ=m<=8?1:2;
TORCH_CHECK(m<=16&&N%16==0&&K%128==0&&K<=8192,"zrg shape");
if(NJ==1&&UK==1){zr_zrpw2::launch<1,1,1,0>(Wc,x,out,fptr,fpos,fval,N,K,m);return;}
if(NJ==1&&UK==4){zr_zrpw2::launch<1,1,4,0>(Wc,x,out,fptr,fpos,fval,N,K,m);return;}
if(NJ==2&&UK==1){zr_zrpw2::launch<2,1,1,0>(Wc,x,out,fptr,fpos,fval,N,K,m);return;}
TORCH_CHECK(false,"no zrg config");
}
""")

Z__ext = _bg_load(name="okc_dl_z1pdl_e_zrpw2_zgx3", cpp_sources="void zrg(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t m, int64_t UK); void zrg_gx(at::Tensor Wc, at::Tensor xn, at::Tensor sg, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t m); void zrg_gx3(at::Tensor Wc, at::Tensor xn, at::Tensor sg, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t m);",
cuda_sources=Z_CUDA_SRC, functions=["zrg", "zrg_gx", "zrg_gx3"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)







def Z_pack(W):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
 dev = W.device
 u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
 KB, T = K // 128, N // 16
 e1b = e1.view(N, KB, 128).long()
 cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
 cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
 tab = cnt.topk(8, dim=2).indices
 idx = torch.empty_like(e1b)
 esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
 for r0 in range(0, N, 1024):
  eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
  eq = eb == tb
  found = eq.any(-1)
  near = (eb - tb).abs().argmin(-1)
  idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
  esc[r0:r0 + 1024] = ~found
 e1d = tab.gather(2, idx).view(N, K)
 ud = (s << 15) | (e1d.int() << 8) | lo
 vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
 escv = esc.view(N, K)
 assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
 rows, ks = escv.nonzero(as_tuple=True)
 fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
 if rows.numel() == 0:
  fd = torch.zeros(2, dtype=torch.float32, device=dev)
 code = (s << 3) | idx.view(N, K).int()
 lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
 c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
 cb = c[..., 0] | (c[..., 1] << 4)
 tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
 wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
 fptr_t = torch.zeros(T + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  fptr_t[1:] = torch.cumsum(torch.bincount(rows // 16, minlength=T), 0).int()
  fpos = (((rows % 16) << 13) | ks).int().contiguous()
 else:
  fpos = torch.zeros(1, dtype=torch.int32, device=dev)
 return {"wc": wc, "fptr": fptr_t, "fpos": fpos, "fval": fd, "nfix": int(rows.numel()), "N": N, "K": K}




Z_CFG = {("pooler", 1): 1, ("pooler", 8): 1, ("pooler", 16): 1, ("qkv_gate", 8): 1, ("o", 1): 1, ("o", 8): 1,
("unpooler", 8): 4, ("qkv_gate", 1): 1, ("unpooler", 1): 4, ("unpooler", 16): 1}


def Z_prepare(weights, state):
 for name in ("qkv_gate", "o", "pooler", "unpooler"):
  z = Z_pack(weights[name].contiguous())
  if z["nfix"] <= weights[name].numel() // 10000:
   state["z_" + name] = z


def Z_gated_o(xn, sg, state):
 z = state.get("z_o")
 if Z_CFG.get(("o", 1)) != 1 or z is None or z["K"] != 1024 or xn.numel() != 1024 or sg.numel() != 1024:
  return None
 out = torch.empty((1, z["N"]), dtype=torch.bfloat16, device=xn.device)
 Z__ext.zrg_gx(z["wc"], xn.contiguous().view(-1), sg.contiguous().view(-1), out, z["fptr"], z["fpos"], z["fval"], z["N"], z["K"], 1)
 return out


def Z_gated_o_div(xn, g, state):
 z = state.get("z_o")
 if Z_CFG.get(("o", 1)) != 1 or z is None or z["K"] != 1024 or xn.numel() != 1024 or g.numel() != 1024 or g.dtype != torch.bfloat16:
  return None
 out = torch.empty((1, z["N"]), dtype=torch.bfloat16, device=xn.device)
 Z__ext.zrg_gx3(z["wc"], xn.contiguous().view(-1), g.contiguous().view(-1), out, z["fptr"], z["fpos"], z["fval"], z["N"], z["K"], 1)
 return out


def Z_kernel_fn(x, layer, m, n, k, state):
 zc = Z_CFG.get((layer, P_bucket(m)))
 if zc is None or ("z_" + layer) not in state or x.shape[1] != k:
  return None
 if not x.is_contiguous() or x.data_ptr() % 16:
  x = x.contiguous()
 z = state["z_" + layer]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 Z__ext.zrg(z["wc"], x, out, z["fptr"], z["fpos"], z["fval"], n, z["K"], m, zc)
 return out


def P_prepare(weights):
 state = {name: w.contiguous() for name, w in weights.items() if name != "router"}
 r = weights["router"]
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 state["router"] = torch.cat([hi, lo], dim=1).contiguous()
 dev = r.device
 state["ws"] = torch.zeros(32 * 8192 * 32, dtype=torch.float32, device=dev)
 state["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
 state["rws"] = torch.zeros(256 * 256, dtype=torch.float32, device=dev)
 state["rcnt"] = torch.zeros(64, dtype=torch.int32, device=dev)
 Z_prepare(weights, state)
 Q_prepare(weights, state)
 VJ_prepare(weights, state)
 QCG_prepare(weights, state)
 LW0_prepare(state)
 QKB_prepare(state)
 OLY_prepare(state)
 return state







LT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <vector>

#define LT_OK(call) TORCH_CHECK((call) == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure: ", #call)

using Config=std::array<int64_t,9>;

Config config_of(const cublasLtMatmulAlgo_t&a){
Config c{};
for(int i=0;i<9;++i){
size_t written=0;
if(i>=7){
uint16_t value=0;
cublasLtMatmulAlgoConfigGetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,
&value,sizeof(value),&written);
c[i]=value;
}else{
uint32_t value=0;
cublasLtMatmulAlgoConfigGetAttribute(&a,(cublasLtMatmulAlgoConfigAttributes_t)i,
&value,sizeof(value),&written);
c[i]=value;
}
}
return c;
}

bool set_config(cublasLtMatmulAlgo_t&a,int attr,int value){
if(attr>=7){
uint16_t v=value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr,&v,sizeof(v))==CUBLAS_STATUS_SUCCESS;
}
uint32_t v=value;
return cublasLtMatmulAlgoConfigSetAttribute(&a,
(cublasLtMatmulAlgoConfigAttributes_t)attr,&v,sizeof(v))==CUBLAS_STATUS_SUCCESS;
}

std::vector<uint32_t>cap_list(const cublasLtMatmulAlgo_t&a,cublasLtMatmulAlgoCapAttributes_t attr){
size_t bytes=0;
cublasLtMatmulAlgoCapGetAttribute(&a,attr,nullptr,0,&bytes);
if(!bytes)return{0};
std::vector<uint32_t>values(bytes/sizeof(uint32_t));
if(cublasLtMatmulAlgoCapGetAttribute(&a,attr,values.data(),bytes,&bytes)!=CUBLAS_STATUS_SUCCESS)
return{0};
return values;
}

uint32_t cap_int(const cublasLtMatmulAlgo_t&a,cublasLtMatmulAlgoCapAttributes_t attr){
uint32_t v=0;
size_t written=0;
cublasLtMatmulAlgoCapGetAttribute(&a,attr,&v,sizeof(v),&written);
return v;
}

struct LtContext{
cublasLtHandle_t handle=nullptr;
torch::Tensor workspace;
explicit LtContext(torch::Tensor ws):workspace(ws){
c10::cuda::CUDAGuard guard(ws.device());
LT_OK(cublasLtCreate(&handle));
}
~LtContext(){if(handle)cublasLtDestroy(handle);}
};

struct LtPlan{
std::shared_ptr<LtContext>context;
cublasLtMatmulDesc_t operation=nullptr;
cublasLtMatrixLayout_t a_layout=nullptr,b_layout=nullptr,d_layout=nullptr;
torch::Tensor weight,bias;
int m,n,k,layout,epilogue;
std::vector<cublasLtMatmulAlgo_t>algorithms;
std::vector<size_t>workspaces;
std::set<Config>seen;
std::vector<std::vector<int64_t>>diagnostics;
int checked=0,heuristic_count=0,id_count=0;

LtPlan(std::shared_ptr<LtContext>ctx,torch::Tensor w,int rows,int cols,
int inner,int variant,int epi)
:context(ctx),weight(w),m(rows),n(cols),k(inner),layout(variant),epilogue(epi){
c10::cuda::CUDAGuard guard(w.device());
LT_OK(cublasLtMatmulDescCreate(&operation,CUBLAS_COMPUTE_32F,CUDA_R_32F));
int8_t fast=0;
LT_OK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_FAST_ACCUM,&fast,sizeof(fast)));
bool is_row=layout%2;
bool is_packed=layout>=2;
cublasOperation_t trans_a= !is_row&& !is_packed?CUBLAS_OP_T:CUBLAS_OP_N;
cublasOperation_t trans_b=is_row&& !is_packed?CUBLAS_OP_T:CUBLAS_OP_N;
LT_OK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSA,&trans_a,sizeof(trans_a)));
LT_OK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_TRANSB,&trans_b,sizeof(trans_b)));
if(is_row){
LT_OK(cublasLtMatrixLayoutCreate(&a_layout,CUDA_R_16BF,m,k,k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout,CUDA_R_16BF,is_packed?k:n,
is_packed?n:k,is_packed?n:k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout,(epi&2)?CUDA_R_32F:CUDA_R_16BF,m,n,n));
cublasLtOrder_t order=CUBLASLT_ORDER_ROW;
for(auto d:{a_layout,b_layout,d_layout})
LT_OK(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
}else{
LT_OK(cublasLtMatrixLayoutCreate(&a_layout,CUDA_R_16BF,is_packed?n:k,
is_packed?k:n,is_packed?n:k));
LT_OK(cublasLtMatrixLayoutCreate(&b_layout,CUDA_R_16BF,k,m,k));
LT_OK(cublasLtMatrixLayoutCreate(&d_layout,(epi&2)?CUDA_R_32F:CUDA_R_16BF,n,m,n));
}
cublasLtEpilogue_t e=(epi&1)?CUBLASLT_EPILOGUE_BIAS:CUBLASLT_EPILOGUE_DEFAULT;
LT_OK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_EPILOGUE,&e,sizeof(e)));
if(epi&1){
bias=torch::zeros({std::max(m,n)},w.options());
void*ptr=bias.data_ptr();
LT_OK(cublasLtMatmulDescSetAttribute(operation,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&ptr,sizeof(ptr)));
}
}

~LtPlan(){
if(operation)cublasLtMatmulDescDestroy(operation);
if(a_layout)cublasLtMatrixLayoutDestroy(a_layout);
if(b_layout)cublasLtMatrixLayoutDestroy(b_layout);
if(d_layout)cublasLtMatrixLayoutDestroy(d_layout);
}

bool add(const cublasLtMatmulAlgo_t&algo){
Config c=config_of(algo);
if(seen.count(c))return false;
seen.insert(c);
++checked;
if(diagnostics.size()<32){
uint64_t flags=0;
size_t written=0;
int status=cublasLtMatmulAlgoCapGetAttribute(&algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags,sizeof(flags),&written);
std::vector<int64_t>row(c.begin(),c.end());
row.push_back(flags);
row.push_back(status);
diagnostics.push_back(row);
}
if(c[3]!=CUBLASLT_REDUCTION_SCHEME_NONE&&c[3]!=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
return false;
if(c[2]>1&&c[3]!=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)return false;
uint64_t flags=0;
size_t written=0;
if(cublasLtMatmulAlgoCapGetAttribute(&algo,CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
&flags,sizeof(flags),&written)!=CUBLAS_STATUS_SUCCESS)return false;
if((flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK)!=CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
return false;


if(flags&CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32)
return false;
cublasLtMatmulHeuristicResult_t result{};
if(cublasLtMatmulAlgoCheck(context->handle,operation,a_layout,b_layout,
d_layout,d_layout,&algo,&result)!=CUBLAS_STATUS_SUCCESS)return false;
if(result.state!=CUBLAS_STATUS_SUCCESS||result.workspaceSize>size_t(context->workspace.numel()))return false;
algorithms.push_back(algo);
workspaces.push_back(result.workspaceSize);
return true;
}

int restore(std::vector<int64_t>values){
TORCH_CHECK(values.size()==9,"expected nine cuBLASLt configuration fields");
cublasLtMatmulAlgo_t algo{};
if(cublasLtMatmulAlgoInit(context->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,
CUDA_R_16BF,CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,values[0],&algo)!=CUBLAS_STATUS_SUCCESS)return-1;
for(int i=1;i<9;++i){
if(!set_config(algo,i,values[i])&&values[i]!=0)return-1;
}
if(!add(algo))return-1;
return algorithms.size()-1;
}

void enumerate(bool exhaustive){
c10::cuda::CUDAGuard guard(weight.device());
cublasLtMatmulPreference_t pref;
LT_OK(cublasLtMatmulPreferenceCreate(&pref));
uint32_t reduction=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
&reduction,sizeof(reduction)));
for(size_t ws:{size_t(0),size_t(4<<20),size_t(32<<20),size_t(128<<20)}){
ws=std::min(ws,size_t(context->workspace.numel()));
LT_OK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)));
std::vector<cublasLtMatmulHeuristicResult_t>result(256);
int count=0;
auto rc=cublasLtMatmulAlgoGetHeuristic(context->handle,operation,a_layout,b_layout,
d_layout,d_layout,pref,256,result.data(),&count);
if(rc!=CUBLAS_STATUS_SUCCESS)continue;
heuristic_count+=count;
for(int i=0;i<count;++i)if(result[i].state==CUBLAS_STATUS_SUCCESS)add(result[i].algo);
}
cublasLtMatmulPreferenceDestroy(pref);
if(!exhaustive)return;
std::array<int,256>ids{};
LT_OK(cublasLtMatmulAlgoGetIds(context->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,
CUDA_R_16BF,CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,ids.size(),ids.data(),&id_count));
for(int i=0;i<id_count;++i){
cublasLtMatmulAlgo_t a{};
if(cublasLtMatmulAlgoInit(context->handle,CUBLAS_COMPUTE_32F,CUDA_R_32F,
CUDA_R_16BF,CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,(epilogue&2)?CUDA_R_32F:CUDA_R_16BF,ids[i],&a)!=CUBLAS_STATUS_SUCCESS)continue;
auto tiles=cap_list(a,CUBLASLT_ALGO_CAP_TILE_IDS);
auto stages=cap_list(a,CUBLASLT_ALGO_CAP_STAGES_IDS);
for(auto tile:tiles)for(auto stage:stages){
auto b=a;
if(!set_config(b,1,tile)|| !set_config(b,6,stage))continue;
add(b);
if(tiles.size()>100){
for(int cluster:{2,3,4,5,6,7,8,9,11,12}){
auto s=b;
if(set_config(s,8,cluster))add(s);
}
}
}
}
}

void expand(std::vector<int>indices){
for(int index:indices){
auto a=algorithms.at(index);
if(cap_int(a,CUBLASLT_ALGO_CAP_SPLITK_SUPPORT)&&
(cap_int(a,CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK)&CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)){
for(int split:{2,3,4,6,8,12,16}){
auto b=a;
if(set_config(b,2,split)&&set_config(b,3,CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))add(b);
}
}
auto stages=cap_list(a,CUBLASLT_ALGO_CAP_STAGES_IDS);
for(auto stage:stages){
auto b=a;
if(set_config(b,6,stage))add(b);
}
for(int swizzle=0;swizzle<=int(cap_int(a,CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT));++swizzle){
for(int custom=0;custom<=int(cap_int(a,CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX));++custom){
for(int cluster:{0,2,3,4,5,6,7,8,9,11,12}){
auto b=a;
if(set_config(b,4,swizzle)&&set_config(b,5,custom)&&set_config(b,8,cluster))add(b);
}
}
}
}
}

std::vector<std::vector<int64_t>>metadata()const{
std::vector<std::vector<int64_t>>result;
for(size_t i=0;i<algorithms.size();++i){
Config c=config_of(algorithms[i]);
std::vector<int64_t>row(c.begin(),c.end());
row.push_back(workspaces[i]);
result.push_back(row);
}
return result;
}

int run(torch::Tensor x,torch::Tensor out,int index){
const float alpha=1.0f,beta=0.0f;
const void*a=layout%2?x.data_ptr():weight.data_ptr();
const void*b=layout%2?weight.data_ptr():x.data_ptr();
return int(cublasLtMatmul(context->handle,operation,&alpha,a,a_layout,b,b_layout,
&beta,out.data_ptr(),d_layout,out.data_ptr(),d_layout,&algorithms.at(index),
context->workspace.data_ptr(),workspaces.at(index),at::cuda::getCurrentCUDAStream(x.get_device())));
}
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
m.def("version",[](){return cublasLtGetVersion();});
pybind11::class_<LtContext,std::shared_ptr<LtContext>>(m,"Context")
.def(pybind11::init<torch::Tensor>());
pybind11::class_<LtPlan,std::shared_ptr<LtPlan>>(m,"Plan")
.def(pybind11::init<std::shared_ptr<LtContext>,torch::Tensor,int,int,int,int,int>())
.def("enumerate",&LtPlan::enumerate).def("expand",&LtPlan::expand)
.def("metadata",&LtPlan::metadata).def("restore",&LtPlan::restore).def("run",&LtPlan::run)
.def_readonly("checked",&LtPlan::checked).def_readonly("heuristic_count",&LtPlan::heuristic_count)
.def_readonly("diagnostics",&LtPlan::diagnostics)
.def_readonly("id_count",&LtPlan::id_count);
}
"""


_LICENSE_NATHEN = r"""
MIT License

Copyright (c) 2026 Nathen Fernandes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
LT__ext = _bg_load(name="okc_dl_lt_v12", cpp_sources=LT_CPP, with_cuda=True, extra_cflags=["-O3", "-std=c++20"],
extra_ldflags=["-l:libcublasLt.so.13"], verbose=False)
LT_VERSION = 130101
LT_WS = 32 << 20
LT_PINS = {('pr_cat', 256): (0, 2, [66, 183, 1, 0, 0, 0, 35, 0, 2]), ('unpooler', 256): (1, 0, [66, 20, 1, 0, 0, 0, 35, 0, 5]), ('o', 256): (3, 0, [66, 20, 1, 0, 0, 4, 35, 0, 2]), ('qkv_gate', 256): (1, 0, [66, 124, 1, 0, 0, 0, 35, 0, 2]), ('qkv_gate', 128): (1, 0, [66, 80, 1, 0, 0, 0, 35, 0, 5]), ('o', 128): (1, 0, [66, 15, 1, 0, 0, 2, 35, 0, 5])}


def LT_prepare(wts, state):
 pins = {}
 try:
  if LT__ext.version() != LT_VERSION:
   raise RuntimeError("cuBLASLt version")
  dev = next(iter(wts.values())).device
  ws = torch.empty(LT_WS, dtype=torch.uint8, device=dev)
  ctx = LT__ext.Context(ws)
  g = torch.Generator(device=dev).manual_seed(20261028)
  for (layer, m), (layout, epi, cfg) in LT_PINS.items():
   w = wts.get(layer)
   if w is None or w.dtype != torch.bfloat16 or not w.is_contiguous():
    continue
   n, k = w.shape
   plan = LT__ext.Plan(ctx, w.t().contiguous() if layout >= 2 else w, m, n, k, layout, epi)
   idx = plan.restore(list(cfg))
   if idx < 0 or list(plan.metadata()[idx][:9]) != list(cfg) or plan.metadata()[idx][9] > LT_WS:
    continue
   x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
   x[0].zero_(); x[0, 17] = 32.0
   y = torch.empty((m, n), dtype=torch.float32 if epi & 2 else torch.bfloat16, device=dev)
   if plan.run(x, y, idx) != 0:
    continue
   ref = x.double() @ w.double().t()
   err = ((y.double() - ref).norm() / ref.norm()).item()
   if err < 5e-3 and torch.equal(y[0], (w[:, 17].double() * 32.0).to(y.dtype)):
    pins[(layer, m)] = (plan, idx, n, k, epi)
  state["lt_ctx"] = (ctx, ws)
 except Exception:
  pins = {}
 state["lt_pins"] = pins


def LT_run(x, key, n, pins):
 p = pins.get(key)
 if (p is None or p[2] != n or x.dtype != torch.bfloat16 or not x.is_contiguous() or tuple(x.shape) != (key[1], p[3])
or x.data_ptr() % 256):
  return None
 out = torch.empty((key[1], p[2]), dtype=torch.float32 if p[4] & 2 else torch.bfloat16, device=x.device)
 return out if p[0].run(x, out, p[1]) == 0 else None




LW0__SRC = r"""
#include <torch/extension.h>
#include <cublasLt.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
namespace lw0{
static cublasLtHandle_t H=nullptr;
struct Plan{cublasLtMatmulDesc_t op;cublasLtMatrixLayout_t a,b,c;std::vector<cublasLtMatmulHeuristicResult_t>res;};
static std::vector<Plan>plans;
}
int64_t lw0_plan(int64_t M,int64_t N,int64_t K,int64_t want){
using namespace lw0;
if(!H)cublasLtCreate(&H);
Plan p;
cublasLtMatmulDescCreate(&p.op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
cublasOperation_t t=CUBLAS_OP_T,n=CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t));
cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_TRANSB,&n,sizeof(n));
cublasLtMatrixLayoutCreate(&p.a,CUDA_R_16BF,K,N,K);
cublasLtMatrixLayoutCreate(&p.b,CUDA_R_16BF,K,M,K);
cublasLtMatrixLayoutCreate(&p.c,CUDA_R_16BF,N,M,N);
cublasLtMatmulPreference_t pref;cublasLtMatmulPreferenceCreate(&pref);
size_t w=0;cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&w,sizeof(w));
p.res.resize(want);int got=0;
cublasStatus_t s=cublasLtMatmulAlgoGetHeuristic(H,p.op,p.a,p.b,p.c,p.c,pref,(int)want,p.res.data(),&got);
if(s!=CUBLAS_STATUS_SUCCESS)got=0;
p.res.resize(got);
cublasLtMatmulPreferenceDestroy(pref);
plans.push_back(p);
return((int64_t)(plans.size()-1)<<16)|got;
}
void lw0_run(int64_t pid,int64_t ai,torch::Tensor x,torch::Tensor W,torch::Tensor y){
using namespace lw0;
Plan&p=plans[pid];
float one=1.f,zero=0.f;
cublasStatus_t s=cublasLtMatmul(H,p.op,&one,W.data_ptr(),p.a,x.data_ptr(),p.b,&zero,y.data_ptr(),p.c,
y.data_ptr(),p.c,&p.res[ai].algo,nullptr,0,at::cuda::getCurrentCUDAStream());
TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,"lw0 cublasLtMatmul failed ",(int)s);
}
std::vector<int64_t>lw0_info(int64_t pid,int64_t ai){
using namespace lw0;
Plan&p=plans[pid];int v[3]={0,0,0};size_t sz;
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo,CUBLASLT_ALGO_CONFIG_ID,&v[0],sizeof(int),&sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo,CUBLASLT_ALGO_CONFIG_TILE_ID,&v[1],sizeof(int),&sz);
cublasLtMatmulAlgoConfigGetAttribute(&p.res[ai].algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&v[2],sizeof(int),&sz);
return{v[0],v[1],v[2],(int64_t)p.res[ai].workspaceSize};
}
"""
LW0__ext = _bg_load(name="pfb_dl_lw0_v2", cpp_sources=LW0__SRC, functions=["lw0_plan", "lw0_run", "lw0_info"], with_cuda=True,
extra_ldflags=["-lcublasLt"], extra_cflags=["-O2"], verbose=False)
LW0_PICKS = {('qkv_gate', 128): 92, ('qkv_gate', 256): 134}


def LW0_prepare(state):
 pins = {}
 try:
  dev = state["pooler"].device
  g = torch.Generator(device=dev).manual_seed(20261027)
  for (layer, m), tile in LW0_PICKS.items():
   w = state.get(layer)
   if w is None or w.dtype != torch.bfloat16 or not w.is_contiguous():
    continue
   n, k = w.shape
   code = LW0__ext.lw0_plan(m, n, k, 128)
   pid, got = code >> 16, code & 0xFFFF
   ai = next((a for a in range(got) if list(LW0__ext.lw0_info(pid, a))[1:4] == [tile, 1, 0]), None)
   if ai is None:
    continue
   x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
   x[0].zero_(); x[0, 17] = 32.0
   y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
   LW0__ext.lw0_run(pid, ai, x, w, y)
   ref = (x.double() @ w.double().t())
   err = ((y.double() - ref).norm() / ref.norm()).item()
   rows = ((y.double() - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30))
   if err < 5e-3 and rows.max().item() < 2e-2 and torch.equal(y[0], (w[:, 17].double() * 32.0).to(torch.bfloat16)):
    pins[(layer, m)] = (pid, ai, n, k)
 except Exception:
  pins = {}
 state["lw0_pins"] = pins



P_ROUTER_CFG = [(1, (64, 16, 4, 1)), (16, (16, 16, 8, 1)), (32, (16, 32, 8, 1)), (64, (16, 64, 6, 0)),
(128, (16, 128, 6, 0)), (256, (8, 128, 6, 0))]




def tt_v14_qkv_qbig_mma(n):
 regs = ','.join((f'%{i}' for i in range(n // 2)))
 outs = ','.join((f'"+f"(a[{i}])' for i in range(n // 2)))
 return f'__device__ __forceinline__ void q_mma_{n}(float* a,uint64_t x,uint64_t w) {{\n      asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, 1, 1, 1, 0, 0;" : {outs} : "l"(x),"l"(w));\n    }}'

tt_v14_qkv_QKVBIG_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
QD void q_init(uint32_t p,int n){asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_expect(uint32_t p,int n){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"::"r"(p),"r"(n):"memory");}
QD void q_wait(uint32_t p,int phase){
asm volatile("{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}"::"r"(p),"r"(phase):"memory");
}
QD void q_sync(){asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;":::"memory");}
QD uint32_t q_map(uint32_t p,int rank){uint32_t d;asm("mapa.shared::cluster.u32 %0,%1,%2;":"=r"(d):"r"(p),"r"(rank));return d;}
QD void q_push(uint32_t p,float4 v,uint32_t b){
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];"::"r"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(b):"memory");
}
QD uint64_t q_desc(uint32_t p){return uint64_t((p&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
QD uint64_t q_time(){uint64_t t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
QD void q_tma(uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k),"r"(r),"r"(b),"l"(policy):"memory");
}
QD void q_tma3(uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;"::"r"(p),"l"(tm),"r"(k/64),"r"(r),"r"(b),"l"(policy):"memory");
}
@@MMA@@
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
__global__ __launch_bounds__((PIPE&2)?256:128)void qb_kernel(const __grid_constant__ CUtensorMap tw,
const __grid_constant__ CUtensorMap tx,__nv_bfloat16*out,int m,unsigned long long*stamps){
constexpr int KT=(PIPE&32)?2:1,LR=(2304+G-1)/G,WB=NR*128,XB=TM*128,SB=KT*(WB+XB);
constexpr int NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
constexpr int RB=ST*SB+ST*16,RECV=RED==3?0:RB+16;
extern __shared__ __align__(1024)unsigned char sm[];
if constexpr(PIPE&8192)asm volatile("griddepcontrol.launch_dependents;":::"memory");
const int tid=threadIdx.x,lane=tid&31,rank=blockIdx.x%S,group=blockIdx.x/S;
const int tok=blockIdx.y*TM,row=group*2304/G,rows=(group+1)*2304/G-row;
const int kb=(128/KT)*rank/S,nkb=(128/KT)*(rank+1)/S-kb,own=RED>=4?((NV/128+S-1-rank)/S)*128:min(OWN,NV-rank*OWN);
const uint32_t base=q_addr(sm),bars=base+ST*SB,empty=bars+ST*8,rb=base+RB;
uint64_t begin=0,stream_end=0;
if constexpr(PROFILE)begin=q_time();
if constexpr(LR<NR){
for(int i=tid;i<ST*(NR-LR)*32;i+=blockDim.x){
int stage=i/((NR-LR)*32),j=i%((NR-LR)*32);
((uint32_t*)(sm+stage*SB+LR*128))[j]=0;
}
asm volatile("fence.proxy.async.shared::cta;":::"memory");
__syncthreads();
}
uint64_t pw,px;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;":"=l"(px));
auto tma=[&](uint32_t p,const void*tm,int k,int r,uint32_t b,uint64_t policy){
if constexpr(PIPE&2048)q_tma3(p,tm,k,r,b,policy);else q_tma(p,tm,k,r,b,policy);
};
if constexpr(PIPE&4096)asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;":"=l"(pw));
auto load=[&](int i){
const int stage=i%ST;
q_expect(bars+stage*8,KT*(LR*128+XB));
if constexpr(KT==2)tma(base+stage*SB,&tw,0,(group*128+(kb+i)*KT)*NR,bars+stage*8,pw);
else if constexpr(PIPE&131072){
const size_t ch=(PIPE&262144)?((size_t)(kb+i)*G+group):((size_t)group*128+kb+i);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;"
::"r"(base+stage*SB),"l"(reinterpret_cast<const unsigned char*>(stamps)+ch*8192),"r"(8192),"r"(bars+stage*8),"l"(pw):"memory");
}
else tma(base+stage*SB,&tw,(kb+i)*64,group*LR,bars+stage*8,pw);
#pragma unroll
for(int q=0;q<KT;q++)tma(base+stage*SB+KT*WB+q*XB,&tx,((kb+i)*KT+q)*64,tok,bars+stage*8,px);
};
if(tid==((PIPE&2)?128:0)){
#pragma unroll
for(int i=0;i<ST;i++){q_init(bars+i*8,1);if constexpr(PIPE&2)q_init(empty+i*8,4);}
if constexpr(S>1)q_init(rb,1);
asm volatile("fence.proxy.async.shared::cta;":::"memory");
if constexpr(S>1&&RED<4){q_expect(rb,(S-1)*own*16);asm volatile("fence.mbarrier_init.release.cluster;":::"memory");}
#pragma unroll
for(int i=0;i<ST;i++)if(i<nkb)load(i);
}
__syncthreads();
if constexpr(S>1&&RED>=4){
if(tid==((PIPE&2)?128:0)){
q_expect(rb,(S-1)*own*16);
asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
}
__syncthreads();
}
if constexpr(S>1&&RED!=3)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
if constexpr(PIPE&2){
if(tid>=128){
if(tid==128)for(int i=ST;i<nkb;i++){q_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
if constexpr(S>1){
if constexpr(RED==3)asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
if constexpr(RED==1||RED==3)q_sync();
}
return;
}
}
float a[(TM/64)*(NR/2)];
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)asm volatile("mov.b32 %0, 0;":"=f"(a[h*(NR/2)+j]));
if constexpr(PIPE&64)asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll 1
for(int i=0;i<nkb;i++){
const int stage=i%ST;
q_wait(bars+stage*8,(i/ST)&1);
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)if constexpr(!(PIPE&128))asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
if constexpr(!(PIPE&64))asm volatile("wgmma.fence.sync.aligned;":::"memory");
#pragma unroll
for(int k=0;k<4*KT;k++){
if constexpr(PIPE&8){
uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
@@SWAP@@
}else{
#pragma unroll
for(int h=0;h<TM/64;h++){
uint64_t dx=q_desc(base+stage*SB+KT*WB+(k/4)*XB+h*8192+(k%4)*32),dw=q_desc(base+stage*SB+(k/4)*WB+(k%4)*32);
@@CALL@@
}
}
}
asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
if constexpr(PIPE&1)asm volatile("wgmma.wait_group.sync.aligned %0;"::"n"(((PIPE>>8)&7)?((PIPE>>8)&7):1):"memory");
else asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/2;j++)if constexpr(!(PIPE&128))asm volatile("":"+f"(a[h*(NR/2)+j])::"memory");
int done=i-((PIPE&1)?(((PIPE>>8)&7)?((PIPE>>8)&7):1):0);
if(done>=0&&done+ST<nkb){
if constexpr(PIPE&2){if(lane==0)asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];"::"r"(empty+(done%ST)*8):"memory");}
else if(tid==0)load(done+ST);
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");
if constexpr(PROFILE)stream_end=q_time();
auto emit=[&](int v,float4 z){
int t=v%128,j=(v/128)%(NR/8),h=(v/128)/(NR/8);
int rr=h*64+(t/32)*16+(t%32)/4,cc=j*8+(t%4)*2;
float vv[4]={z.x,z.y,z.z,z.w};
#pragma unroll
for(int c=0;c<4;c++){
int tr,wc;
if constexpr(PIPE&8){tr=tok+(v/128)*8+(t%4)*2+(c&1);wc=(t/32)*16+(t%32)/4+(c/2)*8;}
else{tr=tok+rr+(c/2)*8;wc=cc+(c&1);}
if(tr<m&&wc<rows)out[tr*2304+row+wc]=__float2bfloat16_rn(vv[c]);
}
};
if constexpr(S==1){
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++)emit((h*(NR/8)+j)*128+tid,make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]));
}else if constexpr(RED>=4){
static_assert(NR==64&&(PIPE&8));
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++){
int dst=j%S,local=(j/S)*128+tid,slot=rank-(rank>dst);
if(dst!=rank)q_push(q_map(base+RECV+(slot*OWN+local)*16,dst),
make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]),q_map(rb,dst));
}
q_wait(rb,0);
#pragma unroll
for(int j=0;j<TM/8;j++)if(j%S==rank){
float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++){
float4 z=r==rank?make_float4(a[4*j],a[4*j+1],a[4*j+2],a[4*j+3]):
*(float4*)(sm+RECV+((r-(r>rank))*OWN+(j/S)*128+tid)*16);
sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
}
if constexpr(RED==4)emit(j*128+tid,sum);
else{
a[4*j]=sum.x;a[4*j+1]=sum.y;a[4*j+2]=sum.z;a[4*j+3]=sum.w;
}
}
if constexpr(RED==5){
asm volatile("bar.sync 1,128;":::"memory");
#pragma unroll
for(int j=0;j<TM/8;j++)if(j%S==rank){
__nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]),hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
int rr=(tid/32)*16+((tid%16)/8)*8,cc=8*j+tid%8;
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};"::
"r"(base+2*(cc*72+rr)),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi):"memory");
}
asm volatile("bar.sync 1,128;":::"memory");
for(int q=tid;q<(own/128)*64;q+=128){
int token=(rank+(q/64)*S)*8+(q/8)%8,rr=(q%8)*8;
if(tok+token<m)*(uint4*)(out+(tok+token)*2304+row+rr)=*(uint4*)((__nv_bfloat16*)sm+token*72+rr);
}
}
}else{
if constexpr(RED==3)asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
#pragma unroll
for(int h=0;h<TM/64;h++)
#pragma unroll
for(int j=0;j<NR/8;j++){
int v=(h*(NR/8)+j)*128+tid,dst=v/OWN,local=v%OWN;
float4 z=make_float4(a[h*(NR/2)+j*4],a[h*(NR/2)+j*4+1],a[h*(NR/2)+j*4+2],a[h*(NR/2)+j*4+3]);
uint32_t p=base+RECV+(rank*OWN+local)*16;
if(dst==rank)*(float4*)(sm+RECV+(rank*OWN+local)*16)=z;
else q_push(q_map(p,dst),z,q_map(rb,dst));
}
if constexpr(PIPE&2)asm volatile("bar.sync 1, 128;":::"memory");else __syncthreads();
q_wait(rb,0);
for(int t=tid;t<own;t+=128){
float4 sum=make_float4(0,0,0,0);
#pragma unroll
for(int r=0;r<S;r++){
float4 z=*(float4*)(sm+RECV+(r*OWN+t)*16);
sum.x+=z.x;sum.y+=z.y;sum.z+=z.z;sum.w+=z.w;
}
emit(rank*OWN+t,sum);
}
if constexpr(RED==1||RED==3)q_sync();
}
if constexpr(PROFILE)if(lane==0){
unsigned smid;asm volatile("mov.u32 %0, %%smid;":"=r"(smid));
int idx=((blockIdx.y*gridDim.x+blockIdx.x)*4+tid/32)*4;
stamps[idx]=smid;stamps[idx+1]=begin;stamps[idx+2]=stream_end;stamps[idx+3]=q_time();
}
}
using QEncode=decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap*tm,int64_t p,int inner,int rows,int box,bool map3){
static QEncode encode=nullptr;
if(!encode){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);if(!encode)return-100;}
if(map3){
uint64_t dims[3]={64,(uint64_t)inner/64,(uint64_t)rows},stride[2]={128,(uint64_t)inner*2};
uint32_t box3[3]={64,1,(uint32_t)box},es[3]={1,1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)p,dims,stride,box3,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
uint64_t dims[2]={(uint64_t)inner,(uint64_t)rows},stride[1]={(uint64_t)inner*2};uint32_t b[2]={64,(uint32_t)box},es[2]={1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)p,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,
CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR,int G,int TM,int S,int ST,int PIPE,int RED,bool PROFILE>
int qb_launch_t(int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats){
constexpr int LR=(2304+G-1)/G,NV=NR*TM/4,OWN=RED>=4?((NV/128+S-1)/S)*128:((PIPE&16)?(NV+S-1)/S:((NV+128*S-1)/(128*S))*128);
constexpr int KT=(PIPE&32)?2:1;
constexpr int bytes=ST*KT*(NR+TM)*128+ST*16+16+(S>1&&RED!=3?(RED>=4?S-1:S)*OWN*16:0);
auto fn=qb_kernel<NR,G,TM,S,ST,PIPE,RED,PROFILE>;
static bool ready=false;
if(!ready){cudaError_t e=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(e!=cudaSuccess)return-(int)e;
e=cudaFuncSetAttribute(fn,cudaFuncAttributeNonPortableClusterSizeAllowed,1);if(e!=cudaSuccess)return-(int)e;ready=true;}
if(query==2){cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,fn);return fa.numRegs*1000+fa.localSizeBytes;}
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(G*S,(m+TM-1)/TM);cfg.blockDim=dim3((PIPE&2)?256:128);cfg.dynamicSmemBytes=bytes;cfg.stream=(cudaStream_t)stream;
cudaLaunchAttribute attr={};attr.id=cudaLaunchAttributeClusterDimension;attr.val.clusterDim={S,1,1};if(S>1){cfg.attrs=&attr;cfg.numAttrs=1;}
if(query==1){int v=0;cudaError_t e=S>1?cudaOccupancyMaxActiveClusters(&v,fn,&cfg):cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v,fn,cfg.blockDim.x,bytes);return e==cudaSuccess?v:-(int)e;}
CUtensorMap tw,tx;int e=q_tensor_map(&tw,w,KT==2?64:8192,KT==2?G*128*NR:G*LR,KT==2?KT*NR:LR,PIPE&2048);if(e)return e;e=q_tensor_map(&tx,x,8192,m,TM,PIPE&2048);if(e)return e;
return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(__nv_bfloat16*)out,m,(unsigned long long*)stats));
}
int qb_launch(int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats){
switch(id){@@CASES@@default:return-99;}
}
"""


QKB_ON = 1
QKB_TRIG = 2
QKB_FULL = [False]
QKB_CONFIGS = [(64, 36, 128, 3, 8, 539, 5), (64, 36, 128, 3, 8, 539 | 8192, 5), (64, 36, 128, 3, 8, 539 | 393216, 5),
(64, 36, 128, 3, 8, 539 | 8192 | 393216, 5)]


def _qkb_source(configs):
 ns = sorted({c[0] for c in configs} | {c[2] for c in configs if c[5] & 8})
 s = tt_v14_qkv_QKVBIG_CUDA.replace("@@MMA@@", "\n".join(tt_v14_qkv_qbig_mma(n) for n in ns))
 s = s.replace("@@CALL@@", " ".join(f"if constexpr(NR=={n})q_mma_{n}(a+h*(NR/2),dx,dw);" for n in ns))
 s = s.replace("@@SWAP@@", " ".join(f"if constexpr(TM=={n})q_mma_{n}(a,dw,dx);" for n in ns))
 s = s.replace("@@CASES@@", "\n".join(f"case {i}: return qb_launch_t<{','.join(map(str, c))},false>(w,x,out,m,stream,query,stats);"
for i, c in enumerate(configs)))
 b0 = s.index("#define QD")
 sig = "int id,int64_t w,int64_t x,int64_t out,int m,int64_t stream,int query,int64_t stats"
 return (s[:b0] + "namespace bfa_qkb {\n" + s[b0:] + "\n}\nint qb_launch(" + sig + ") {return bfa_qkb::qb_launch(id,w,x,out,m,stream,"
"query,stats);}")


QKB__ext = _bg_load(name="e2_qkb_dq393216_v1", cpp_sources="#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qb_launch(int,int64_t,int64_t,"
"int64_t,int,int64_t,int,int64_t);", cuda_sources=_qkb_source(QKB_CONFIGS), functions=["qb_launch"],
no_implicit_headers=True, with_pytorch_error_handling=False,
extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def QKB_run(x, state):
 q = state.get("qkb")
 if q is None or x.dtype != torch.bfloat16 or tuple(x.shape) != (128, 8192) or not x.is_contiguous() or x.data_ptr() % 16:
  return None
 out = torch.empty((128, 2304), dtype=torch.bfloat16, device=x.device)
 trig = QKB_TRIG == 1 or (QKB_TRIG == 2 and QKB_FULL[0])
 pk = q.get("pk")
 rc = QKB__ext.qb_launch((1 if trig else 0) + (2 if pk is not None else 0), q["w"].data_ptr(), x.data_ptr(), out.data_ptr(), 128,
torch.cuda.current_stream(x.device).cuda_stream, 0, pk.data_ptr() if pk is not None else 0)
 if rc:
  raise RuntimeError(f"qkb launch failed: {rc}")
 return out



def QKB_late(state):
 q = state.get("proj", {}).get("qkb")
 if q is None:
  return
 try:
  w = q["w"]
  a = torch.arange(64, device=w.device)
  pk = w.view(36, 64, 128, 64).permute(2, 0, 1, 3).gather(-1, (a[None, :] ^ (a[:, None] & 7) * 8).expand(128, 36, 64, 64))
  g = torch.Generator(device=w.device).manual_seed(1209)
  x = torch.randn((128, 8192), generator=g, device=w.device).to(torch.bfloat16)
  st = torch.cuda.current_stream(w.device).cuda_stream
  for trig in (0, 1):
   y0 = torch.empty((128, 2304), dtype=torch.bfloat16, device=w.device)
   y1 = torch.empty_like(y0)
   rc0 = QKB__ext.qb_launch(trig, w.data_ptr(), x.data_ptr(), y0.data_ptr(), 128, st, 0, 0)
   rc1 = QKB__ext.qb_launch(2 + trig, w.data_ptr(), x.data_ptr(), y1.data_ptr(), 128, st, 0, pk.data_ptr())
   torch.cuda.synchronize(w.device)
   if rc0 or rc1 or not torch.equal(y0, y1):
    raise RuntimeError(f"packed {trig}: {rc0} {rc1}")
  q["pk"] = pk
 except Exception as e:
  q.pop("pk", None)
  print("E2 dq qkb pack: off:", type(e).__name__, str(e)[:120], flush=True)
 torch.cuda.empty_cache()


def QKB_prepare(state):
 """The P_ state's plain qkv_gate weights ([2304, 8192] BF16, 16-B aligned) serve as the kernel's operand (36 groups divide 2304,
    so NathenFernandes's pack is the tensor itself). Checked against an FP32 torch.mm on a fixed random input; any failure leaves LT_."""
 w = state.get("qkv_gate")
 if (w is None or tuple(w.shape) != (2304, 8192) or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous()
or w.data_ptr() % 16 or torch.cuda.get_device_capability(w.device) != (9, 0)):
  return
 try:
  state["qkb"] = {"w": w}
  g = torch.Generator(device=w.device).manual_seed(1209)
  x = torch.randn((128, 8192), generator=g, device=w.device).to(torch.bfloat16)
  ref = torch.mm(x.float(), w.float().t())
  for trig in (0, 1):
   out = QKB__ext.qb_launch(trig, w.data_ptr(), x.data_ptr(), 0, 128, 0, 1, 0)
   if out < 36:
    raise RuntimeError(f"qkb: {out} co-resident clusters")
   y = torch.empty((128, 2304), dtype=torch.bfloat16, device=w.device)
   rc = QKB__ext.qb_launch(trig, w.data_ptr(), x.data_ptr(), y.data_ptr(), 128, torch.cuda.current_stream(w.device).cuda_stream, 0, 0)
   torch.cuda.synchronize(w.device)
   err = float((y.float() - ref).norm() / ref.norm())
   if rc or not err < 4e-3:
    raise RuntimeError(f"qkb check: rc {rc}, rel err {err}")
 except Exception as e:
  state.pop("qkb", None)
  print("bf16-A qkb: off:", type(e).__name__, str(e)[:120], flush=True)





OLAYER_CUDA = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define OD __device__ __forceinline__
OD uint32_t ol_addr(void*p){return(uint32_t)__cvta_generic_to_shared(p);}
OD void ol_wait(uint32_t b,int ph){
asm volatile("{.reg .pred p; W: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],%1; @!p bra W;}" :: "r"(b),"r"(ph): "memory");
}
OD void ol_arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(b): "memory");}
OD uint64_t ol_desc(uint32_t a){return uint64_t((a&0x3ffff)>>4)|(uint64_t(64)<<32)|(uint64_t(1)<<62);}
OD void ol_tma(uint32_t d,const void*map,int row,int kb,uint32_t b,uint64_t p){
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{0,%2,%3}],[%4],%5;" :: "r"(d),"l"(map),"r"(row),"r"(kb),"r"(b),"l"(p): "memory");
}
@@MMA@@

template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
__global__ __launch_bounds__(128*TW+((PIPE&2)?128:0))void ol_projection(
const __grid_constant__ CUtensorMap tw,const __grid_constant__ CUtensorMap tx,
const uint8_t*w,__nv_bfloat16*out,int m){
constexpr int T=BN*TW,R=PACK==2?32:64,CT=128*TW;
constexpr int AB=64*BK*2,SB=(64+T)*BK*2,IT=1024/BK,TH=CT+((PIPE&2)?128:0);
extern __shared__ __align__(1024)uint8_t sm[];
if constexpr(PIPE&16)asm volatile("griddepcontrol.wait;" ::: "memory");
uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8;
int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
uint64_t pw,px;
if constexpr(HINT){
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
}else{
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));px=pw;
}
auto load=[&](int i){
int s=i%ST;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB): "memory");
if constexpr(PACK==1){
const uint8_t*src=w+((long)nt*IT+i)*AB;
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(AB),"r"(full+s*8),"l"(pw): "memory");
}else if constexpr(PACK==2)ol_tma(base+s*SB,&tw,0,nt*16+i*(BK/64),full+s*8,pw);
else ol_tma(base+s*SB,&tw,nt*64,i*(BK/64),full+s*8,pw);
ol_tma(base+s*SB+AB,&tx,mt*T,i*(BK/64),full+s*8,px);
};
if(tid==((PIPE&2)?CT:0)){
#pragma unroll
for(int s=0;s<ST;s++){
asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8): "memory");
if constexpr(PIPE&2)asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(TW): "memory");
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#pragma unroll
for(int i=0;i<ST&&i<IT;i++)load(i);
}
__syncthreads();
if((PIPE&2)&&tid>=CT){
if(tid==CT){
#pragma unroll 1
for(int i=ST;i<IT;i++){ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i);}
}
}else{
float a[BN/2];
#pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]):: "memory");
#pragma unroll 1
for(int i=0;i<IT;i++){
int s=i%ST;
ol_wait(full+s*8,(i/ST)&1);
#pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("" : "+f"(a[j]):: "memory");
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int kk=0;kk<BK/16;kk++){
uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*T*128+(tid/128)*BN*128+(kk%4)*32);
@@CALL@@
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
if constexpr(PIPE&1)asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
else asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("" : "+f"(a[j]):: "memory");
int done=i-((PIPE&1)?1:0);
if(done>=0&&done+ST<IT&&tid%128==0){
if constexpr(PIPE&2)ol_arrive(empty+(done%ST)*8);
else load(done+ST);
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
for(int j=0;j<BN/2;j++)asm volatile("" : "+f"(a[j]):: "memory");
asm volatile("bar.sync 1,%0;" :: "n"(CT): "memory");
#pragma unroll
for(int j=0;j<BN/8;j++){
__nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
__nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=(tid/128)*BN+8*j+(tid%8);
uint32_t d=base+2*(cb*72+rb);
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi): "memory");
}
}
__syncthreads();
for(int q=tid;q<T*(R/8);q+=TH){
int token=q/(R/8),row=(q%(R/8))*8;
if(mt*T+token<m)*(uint4*)(out+(long)(mt*T+token)*8192+nt*R+row)=*(uint4*)((__nv_bfloat16*)sm+token*72+row);
}
}

using OLEncode=decltype(&cuTensorMapEncodeTiled);
int ol_map(CUtensorMap*tm,const void*ptr,int rows,int box,int bk,bool tiled=false){
static OLEncode encode=nullptr;
if(!encode){
cudaDriverEntryPointQueryResult q;
auto rc=cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",(void**)&encode,12000,cudaEnableDefault,&q);
if(rc!=cudaSuccess|| !encode)return-100;
}
uint64_t dims[]={64,uint64_t(tiled?32:rows),uint64_t(tiled?4096:16)},stride[]={uint64_t(tiled?128:2048),uint64_t(tiled?4096:128)};
uint32_t b[]={64,uint32_t(box),uint32_t(bk/64)},es[]={1,1,1};
return int(encode(tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,(void*)ptr,dims,stride,b,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int BN,int BK,int ST,int PIPE,int PACK,int HINT,int TW>
int ol_launch_t(int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query){
constexpr int T=BN*TW,R=PACK==2?32:64;
constexpr int MAIN=ST*((64+T)*BK*2+16),EPI=T*72*2,SMEM=MAIN>EPI?MAIN:EPI;
auto fn=ol_projection<BN,BK,ST,PIPE,PACK,HINT,TW>;
static bool configured=false;
if(!configured){
int rc=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);if(rc)return rc;
configured=true;
}
if(query){cudaFuncAttributes a;int rc=cudaFuncGetAttributes(&a,fn);return rc?-rc:a.numRegs*10000+a.localSizeBytes;}
CUtensorMap tw,tx;
int rc=ol_map(&tw,(void*)w,8192,64,BK,PACK==2);if(rc)return rc;
rc=ol_map(&tx,(void*)x,m,T,BK);if(rc)return rc;
if constexpr(PIPE&16){
cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(8192/R,(m+T-1)/T);cfg.blockDim=dim3(128*TW+((PIPE&2)?128:0));cfg.dynamicSmemBytes=SMEM;
cfg.stream=(cudaStream_t)stream;cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[0].val.programmaticStreamSerializationAllowed=1;cfg.attrs=at;cfg.numAttrs=1;
return int(cudaLaunchKernelEx(&cfg,fn,tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m));
}
fn<<<dim3(8192/R,(m+T-1)/T),128*TW+((PIPE&2)?128:0),SMEM,(cudaStream_t)stream>>>(tw,tx,(const uint8_t*)w,(__nv_bfloat16*)out,m);
return int(cudaGetLastError());
}
int ol_launch(int id,int64_t x,int64_t w,int64_t out,int m,int64_t stream,int query){
switch(id){@@CASES@@default:return-99;}
}
"""

OLAYER_CPP = '''#include <pybind11/pybind11.h>
#include <stdint.h>
int ol_launch(int,int64_t,int64_t,int64_t,int,int64_t,int);
'''

def olayer_source(configs) -> str:
 ns = sorted({c[0] for c in configs})
 functions = []
 for n in ns:
  regs = ','.join(f'%{i}' for i in range(n // 2))
  outs = ','.join(f'"+f"(a[{i}])' for i in range(n // 2))
  functions.append(f'''OD void ol_mma{n}(float* a,uint64_t w,uint64_t x) {{
          asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n//2}, %{n//2+1}, 1, 1, 1, 0, 0;" : {outs} : "l"(w),"l"(x));
        }}''')
 cases = '\n'.join(f'case {i}: return ol_launch_t<{",".join(map(str,tuple(c)+(1,) if len(c)==6 else c))}>(x,w,out,m,stream,query);' for i,c in enumerate(configs))
 calls = '\n'.join(f'if constexpr(BN=={n}) ol_mma{n}(a,aw,ax);' for n in ns)
 return OLAYER_CUDA.replace('@@MMA@@','\n'.join(functions)).replace('@@CASES@@',cases).replace('@@CALL@@',calls)


def pack_olayer(weight) -> torch.Tensor:
 columns = torch.arange(64,device=weight.device)[None,:] ^ ((torch.arange(64,device=weight.device)[:,None]&7)*8)
 tiled = weight.reshape(128,64,16,64).permute(0,2,1,3)
 return tiled.gather(-1,columns.expand(128,16,64,64)).contiguous()




OLY_ON = 1
OLY_PDL = 1
OLY_CONFIGS = [(128, 64, 8, 3, 1, 1), (128, 64, 8, 3 | 16, 1, 1), (256, 64, 5, 3, 1, 1), (256, 64, 5, 3 | 16, 1, 1)]
OLY256 = 1
OLY__ext = _bg_load(name="e2_oly_dq_v1", cpp_sources=OLAYER_CPP, cuda_sources=olayer_source(OLY_CONFIGS), functions=["ol_launch"],
no_implicit_headers=True, with_pytorch_error_handling=False,
extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def OLY_run(x, state):
 q = state.get("oly")
 if q is None or x.dtype != torch.bfloat16 or tuple(x.shape) not in ((128, 1024), (256, 1024)) or not x.is_contiguous() or x.data_ptr() % 16:
  return None
 m = x.shape[0]
 out = torch.empty((m, 8192), dtype=torch.bfloat16, device=x.device)
 rc = OLY__ext.ol_launch((2 if m == 256 else 0) + (1 if OLY_PDL else 0), x.data_ptr(), q["packed"].data_ptr(), out.data_ptr(), m,
torch.cuda.current_stream(x.device).cuda_stream, 0)
 if rc:
  raise RuntimeError(f"oly launch failed: {rc}")
 return out


def OLY_prepare(state):
 w = state.get("o")
 if (w is None or tuple(w.shape) != (8192, 1024) or w.dtype != torch.bfloat16 or not w.is_cuda or not w.is_contiguous()
or torch.cuda.get_device_capability(w.device) != (9, 0)):
  return
 try:
  packed = pack_olayer(w)
  state["oly"] = {"packed": packed}
  g = torch.Generator(device=w.device).manual_seed(1209)
  for i in (0, 1, 2, 3):
   mm_ = 256 if i >= 2 else 128
   x = torch.randn((mm_, 1024), generator=g, device=w.device).to(torch.bfloat16)
   ref = torch.mm(x.float(), w.float().t())
   y = torch.empty((mm_, 8192), dtype=torch.bfloat16, device=w.device)
   rc = OLY__ext.ol_launch(i, x.data_ptr(), packed.data_ptr(), y.data_ptr(), mm_, torch.cuda.current_stream(w.device).cuda_stream, 0)
   torch.cuda.synchronize(w.device)
   err = float((y.float() - ref).norm() / ref.norm())
   if rc or not err < 4e-3:
    raise RuntimeError(f"oly check {i}: rc {rc}, rel err {err}")
 except Exception as e:
  state.pop("oly", None)
  print("bf16-A oly: off:", type(e).__name__, str(e)[:120], flush=True)



def P_kernel_fn(data, state):
 x, cfg = data["x"], data["config"]
 layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
 w = state[layer]
 if QKB_ON and layer == "qkv_gate" and m == 128:
  qo = QKB_run(x, state)
  if qo is not None:
   return qo
 if OLY_ON and layer == "o" and (m == 128 or (m == 256 and OLY256)):
  oo = OLY_run(x, state)
  if oo is not None:
   return oo
 lo = LT_run(x, (layer, m), n, state.get("lt_pins", {})) if m in (128, 256) else None
 if lo is not None:
  return lo
 lw = state.get("lw0_pins", {}).get((layer, m))
 if (lw is not None and n == lw[2] and k == lw[3] and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16 and x.is_contiguous()
and x.data_ptr() % 16 == 0):
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  LW0__ext.lw0_run(lw[0], lw[1], x, w, out)
  return out
 qo = Q_kernel_fn(x, layer, m, n, k, state)
 if qo is not None:
  return qo
 zo = Z_kernel_fn(x, layer, m, n, k, state)
 if zo is not None:
  return zo
 c = P_CFG.get((layer, P_bucket(m)))
 if c is None:
  if layer == "router":
   return torch.mm(torch.cat([x, x], dim=1), w.t(), out_dtype=torch.float32)
  return torch.mm(x, w[:n].t())
 if c[0] == "t":
  _, S, nt, wgs, stages, cc = c
  out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
  _t.wgemm(w, x, out, n, w.shape[1], k, m, S, nt, wgs, stages, cc, 1)
  return out
 kind, S, rt, warps, stages, kq = c
 nj = 1 if m <= 8 else (2 if m <= 16 else 4)
 out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
 fn = P__g.skinny_g if kind == "g" else _c.skinny_c
 fn(w, x, out, state["ws"], state["cnt"], n, w.shape[1], k, m, S, rt, nj, warps, stages, kq)
 return out




R32_CUDA_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#include <torch/extension.h>
namespace r32s_b3dsb4{
__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));return r;}
__device__ __forceinline__ float4 ldw(const float*p){
float4 r;asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4];"
: "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w): "l"(p));return r;}

constexpr int S=8;
constexpr int RE=8;
constexpr int KS=8192/S;
constexpr int NV=KS/128;

template<int T>struct NP2T{static constexpr int v=T<=1?1:T<=2?2:T<=4?4:8;};


template<int VP,int ST>
__device__ __forceinline__ void bfly_step(float(&v)[VP],int lane,int&base){
constexpr int m=16>>ST;
constexpr int n=VP>>ST;
if constexpr(n>1){
constexpr int h=n/2;
const bool up=(lane&m)!=0;
if(up)base+=h;
#pragma unroll
for(int i=0;i<h;i++){
const float keep=up?v[i+h]:v[i];
const float send=up?v[i]:v[i+h];
v[i]=keep+__shfl_xor_sync(0xffffffffu,send,m);
}
}else{
v[0]+=__shfl_xor_sync(0xffffffffu,v[0],m);
}
}
template<int T,int SB>
__global__ void __launch_bounds__(256,SB==2?1:2)r32e_kernel(const float*__restrict__ x,const float*__restrict__ W,float*__restrict__ out){
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
constexpr int KSB=8192/SB,KW=KSB/8,NC=KW/128;
constexpr int NP2=NP2T<T>::v,VP=RE*NP2;
constexpr int E=RE*T;
constexpr int PER=E/SB;
__shared__ float wred[8][E];
__shared__ __align__(16)float inbox[SB*PER];
__shared__ __align__(8)uint64_t inbar;
const int s=blockIdx.x,rg=blockIdx.y;
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
if(threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&inbar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&inbar)),"r"(SB*PER*4): "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int kb=s*KSB+warp*KW+lane*4;
float v[VP];
#pragma unroll
for(int i=0;i<VP;i++)v[i]=0.f;
#pragma unroll 1
for(int c=0;c<NC;c++){
float4 xv[T];
#pragma unroll
for(int t=0;t<T;t++)xv[t]=__ldg(reinterpret_cast<const float4*>(x+(size_t)t*8192+kb+128*c));
#pragma unroll
for(int r=0;r<RE;r++){
const float4 wv=ldw(W+(size_t)(rg*RE+r)*8192+kb+128*c);
#pragma unroll
for(int t=0;t<T;t++){
float a=v[r*NP2+t];
a=fmaf(wv.x,xv[t].x,a);a=fmaf(wv.y,xv[t].y,a);a=fmaf(wv.z,xv[t].z,a);a=fmaf(wv.w,xv[t].w,a);
v[r*NP2+t]=a;
}
}
}
int base=0;
bfly_step<VP,0>(v,lane,base);bfly_step<VP,1>(v,lane,base);bfly_step<VP,2>(v,lane,base);
bfly_step<VP,3>(v,lane,base);bfly_step<VP,4>(v,lane,base);
constexpr int L=VP>=32?VP/32:1;
constexpr int HB=VP>=32?0:(VP==16?1:2);
if((lane&((1<<HB)-1))==0){
#pragma unroll
for(int i=0;i<L;i++){
const int e=base+i,r=e/NP2,t=e%NP2;
if(t<T)wred[warp][t*RE+r]=v[i];
}
}
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(threadIdx.x<E){
const int e=threadIdx.x,owner=e/PER;
float acc=0.f;
#pragma unroll
for(int w=0;w<8;w++)acc+=wred[w][e];
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
:: "r"(mapa(su32(&inbox[s*PER+(e-owner*PER)]),owner)),"f"(acc),"r"(mapa(su32(&inbar),owner)): "memory");
}
asm volatile("{ .reg .pred p; IWE_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IWE_%=; }"
:: "r"(su32(&inbar)): "memory");
if(threadIdx.x<PER){
const int q=threadIdx.x;
float acc=0.f;
#pragma unroll
for(int src=0;src<SB;src++)acc+=inbox[src*PER+q];
const int e=s*PER+q,t=e/RE,r=e%RE;
out[(size_t)t*256+rg*RE+r]=acc;
}
}
template<int T,int SB>
static cudaLaunchConfig_t cfge(cudaLaunchAttribute*at){
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(SB,256/RE);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=SB;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
cfg.attrs=at;cfg.numAttrs=1;
return cfg;
}
template<int T,int SB>
static void launche(const at::Tensor&x,const at::Tensor&W,at::Tensor&out){
cudaLaunchAttribute at[1];
cudaLaunchConfig_t cfg=cfge<T,SB>(at);
cudaError_t e=cudaLaunchKernelEx(&cfg,r32e_kernel<T,SB>,(const float*)x.data_ptr<float>(),(const float*)W.data_ptr<float>(),out.data_ptr<float>());
TORCH_CHECK(e==cudaSuccess,"r32e launch: ",cudaGetErrorString(e));
}
template<int T,int SB>
static int64_t infoe(){
auto kern=r32e_kernel<T,SB>;
cudaFuncAttributes fa;cudaFuncGetAttributes(&fa,kern);
cudaLaunchAttribute at[1];
cudaLaunchConfig_t cfg=cfge<T,SB>(at);
int ncl= -1;cudaOccupancyMaxActiveClusters(&ncl,kern,&cfg);
return(int64_t)fa.numRegs*10000000+(int64_t)fa.localSizeBytes*1000+ncl;
}
}
torch::Tensor r32e_router(torch::Tensor x,torch::Tensor W){
TORCH_CHECK(x.is_contiguous()&&W.is_contiguous()&&x.scalar_type()==at::kFloat&&W.scalar_type()==at::kFloat,"r32e dtype/layout");
TORCH_CHECK(x.size(1)==8192&&W.size(0)==256&&W.size(1)==8192&&x.size(0)>=5&&x.size(0)<=8,"r32e shape");
TORCH_CHECK((uintptr_t)x.data_ptr()%16==0&&(uintptr_t)W.data_ptr()%16==0,"r32e alignment");
const int T=x.size(0);
auto out=torch::empty({T,256},x.options());
switch(T){case 5:r32s_b3dsb4::launche<5,4>(x,W,out);break;case 6:r32s_b3dsb4::launche<6,4>(x,W,out);break;
case 7:r32s_b3dsb4::launche<7,4>(x,W,out);break;default:r32s_b3dsb4::launche<8,4>(x,W,out);break;}
return out;
}
"""
R32__ext = _bg_load(name="okc_dl_r32e_b3dsb4_r32t", cpp_sources="torch::Tensor r32e_router(torch::Tensor x, torch::Tensor W);",
cuda_sources=R32_CUDA_SRC, functions=["r32e_router"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)




X_CUDA_SRC = (r"""#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#include <cuda_bf16.h>
#include <vector>
#include <torch/extension.h>
namespace rlid_q5c{
#define RT_NEG_INF (-__builtin_huge_valf())
__device__ __forceinline__ float rt_ex2(float x){float r;asm("ex2.approx.f32 %0, %1;" : "=f"(r): "f"(x));return r;}
__device__ __forceinline__ float rt_div(float a,float b){float r;asm("div.full.f32 %0, %1, %2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rt_sigmoid(float x){return rt_div(1.0f,rt_ex2((0.0f-x)*1.4426950408889634f)+1.0f);}
__device__ __forceinline__ float rt_wmax(float v){
#pragma unroll
for(int m=16;m;m>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,m));
return v;
}
struct RouteArgs{const float*bias;float*tw;int*ti;float mult,scale,deps;};
__global__ void __launch_bounds__(128)routing_lid(const float*__restrict__ g,const float*__restrict__ bias,
float*__restrict__ tw,int*__restrict__ ti,int*__restrict__ lids,const int*__restrict__ lstart,int T,float mult,float scale,
float deps){
"""+_d22+r"""const float*lrow=g+(size_t)token*256;
const RouteArgs ra{bias,tw,ti,mult,scale,deps};
constexpr int kEPL=8,kTopK=8,kVecs=2,kGroup=128;
float score[kEPL];int expert[kEPL];
#pragma unroll
for(int v=0;v<kVecs;++v){
const int base=v*kGroup+lane*4;
const float4 h= *reinterpret_cast<const float4*>(lrow+base);
const float4 l=make_float4(0.f,0.f,0.f,0.f);
"""+_d23+r"""for(int s=0;s<kEPL;++s)score[s]=__fmul_rn(score[s],ra.mult);
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=rt_sigmoid(score[s]);
float biased[kEPL];
#pragma unroll
for(int v=0;v<kVecs;++v){
const float4 b= *reinterpret_cast<const float4*>(ra.bias+v*kGroup+lane*4);
"""+_d24+r"""const float round_max=rt_wmax(key[0]);
"""+_d25+r"""if(kEPL-1+k<=kTopK-2)key[kEPL-1]=pop?RT_NEG_INF:key[kEPL-1];
score_sum=__fadd_rn(score_sum,selected);
if(lane==k){out_id=winner;out_score=selected;}
"""+_d26+r"""lids[token*8+lane]=(out_id- *lstart)&255;
}
}


__device__ __forceinline__ float4 prt_ldf4(const float*p){
float4 r;asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x),"=f"(r.y),"=f"(r.z),"=f"(r.w): "l"(p): "memory");return r;}
__device__ __forceinline__ uint4 prt_ldu4(const void*p){
uint4 r;asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p): "memory");return r;}

__device__ __forceinline__ uint32_t rbp_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void rbp_stage(void*dst,const void*src,int bytes,uint64_t*bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(rbp_su32(dst)),"l"(src),"r"(bytes),"r"(rbp_su32(bar)): "memory");}
__device__ __forceinline__ void rbp_wait(uint64_t*bar){
asm volatile("{ .reg .pred p; RBPW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra RBPW_%=; }"
:: "r"(rbp_su32(bar)): "memory");}
__device__ __forceinline__ void prt_route_tok(const float*g,const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,
int*__restrict__ lids,const int ls,int token,float mult,float scale,float deps,const float*bsm){

"""+_d27+r"""score_sum=__fadd_rn(score_sum,ra.deps);
const float inv=rt_div(ra.scale,score_sum);
if(lane<kTopK){
ra.ti[token*8+lane]=out_id;ra.tw[token*8+lane]=__fmul_rn(out_score,inv);
lids[token*8+lane]=(out_id-ls)&255;
}
}
__global__ void __launch_bounds__(128)routing_lid_p(const float*g,const float*__restrict__ bias,float*__restrict__ tw,
int*__restrict__ ti,int*__restrict__ lids,const int*__restrict__ lstart,int T,float mult,float scale,float deps){
__shared__ __align__(16)float bsm[256];
__shared__ __align__(8)uint64_t bbar;
"""+_d28+_d29+r"""rbp_wait(&bbar);
prt_route_tok(g,bias,tw,ti,lids,ls,token,mult,scale,deps,bsm);
}

__device__ __forceinline__ void prt_route_tok_e3w(const float*g,const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,
int*__restrict__ lids,const int ls,int token,float mult,float scale,float deps,const float*bsm,unsigned long long*rword,unsigned ep){

"""+_d27+r"""{
const int lid=(out_id-ls)&255;
const unsigned f=(lane<kTopK&&lid<32)?(32u|(unsigned)lid):0u;
const unsigned lo=__reduce_or_sync(0xffffffffu,lane<5?f<<(6*lane):0u);
const unsigned hi=__reduce_or_sync(0xffffffffu,(lane>=5&&lane<kTopK)?f<<(6*(lane-5)):0u);
if(lane==0)
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(rword),
"l"((unsigned long long)lo|((unsigned long long)hi<<30)|((unsigned long long)ep<<48)): "memory");
"""+_d26+r"""lids[token*8+lane]=(out_id-ls)&255;
}
}
__global__ void __launch_bounds__(128)routing_lid_pw2(const float*g,const float*__restrict__ bias,float*__restrict__ tw,
int*__restrict__ ti,int*__restrict__ lids,const int*__restrict__ lstart,int T,float mult,float scale,float deps,
unsigned long long*rword,const unsigned*m1bar){
__shared__ __align__(16)float bsm[256];
__shared__ __align__(8)uint64_t bbar;
unsigned ep=0;
"""+_d28+r"""
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ep): "l"(m1bar): "memory");
"""+_d29+r"""ep=__shfl_sync(0xffffffffu,ep,0);
rbp_wait(&bbar);
prt_route_tok_e3w(g,bias,tw,ti,lids,ls,token,mult,scale,deps,bsm,rword,0x8000u|(ep&0x7FFFu));
}
__global__ void __launch_bounds__(544)rms_route(const __nv_bfloat16*x,const float*__restrict__ w,__nv_bfloat16*__restrict__ y,
float eps,const float*g,const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,int*__restrict__ lids,
const int*__restrict__ lstart,float mult,float scale,float deps){
__shared__ float red[16];
__shared__ __align__(16)float wsm[4096];
__shared__ __align__(16)float bsm[256];
__shared__ __align__(8)uint64_t sbar;
const int r=blockIdx.x;
if(threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(rbp_su32(&sbar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(rbp_su32(&sbar)),"r"(16384+1024): "memory");
rbp_stage(wsm,w,16384,&sbar);
rbp_stage(bsm,bias,1024,&sbar);
}
__syncthreads();
if(threadIdx.x>=512){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int ls= *lstart;
rbp_wait(&sbar);
prt_route_tok(g,bias,tw,ti,lids,ls,r,mult,scale,deps,bsm);
return;
}
const int c=threadIdx.x*8;
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
uint4 v=prt_ldu4(x+(size_t)r*4096+c);
rbp_wait(&sbar);
const float4 w0= *reinterpret_cast<const float4*>(wsm+c),w1= *reinterpret_cast<const float4*>(wsm+c+4);
"""+_d30+r"""asm volatile("bar.sync 1, 512;" ::: "memory");
"""+_d31+r"""}
std::vector<torch::Tensor>routing_lid_run(torch::Tensor g,torch::Tensor bias,double mult,double scale,double deps,torch::Tensor ls){
TORCH_CHECK(g.is_contiguous()&&g.scalar_type()==at::kFloat&&g.dim()==2&&g.size(1)==256,"routing_lid logits");
TORCH_CHECK(bias.is_contiguous()&&bias.scalar_type()==at::kFloat&&bias.numel()==256,"routing_lid bias");
TORCH_CHECK(ls.scalar_type()==at::kInt&&ls.numel()>=1&&ls.is_cuda(),"routing_lid local_start");
"""+_d32+r"""rlid_q5c::routing_lid<<<(T+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),li.data_ptr<int>(),ls.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps);
return{tw,ti,li};
}

static void prt_pdl_cfg(cudaLaunchConfig_t&cfg,cudaLaunchAttribute*at,int grid,int block){
cfg={};
cfg.gridDim=dim3(grid);cfg.blockDim=dim3(block);cfg.dynamicSmemBytes=0;cfg.stream=at::cuda::getCurrentCUDAStream();
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
}
std::vector<torch::Tensor>routing_lid_pdl_run(torch::Tensor g,torch::Tensor bias,double mult,double scale,double deps,torch::Tensor ls){

TORCH_CHECK(g.is_contiguous()&&g.scalar_type()==at::kFloat&&g.dim()==2&&g.size(1)==256,"routing_lid_p logits");
TORCH_CHECK(bias.is_contiguous()&&bias.scalar_type()==at::kFloat&&bias.numel()==256,"routing_lid_p bias");
TORCH_CHECK(((uintptr_t)bias.data_ptr()%16)==0,"routing_lid_p bias alignment (bulk copy)");
TORCH_CHECK(ls.scalar_type()==at::kInt&&ls.numel()>=1&&ls.is_cuda(),"routing_lid_p local_start");
"""+_d32+r"""cudaLaunchConfig_t cfg;cudaLaunchAttribute at[1];
prt_pdl_cfg(cfg,at,(T+3)/4,128);
cudaError_t e=cudaLaunchKernelEx(&cfg,rlid_q5c::routing_lid_p,(const float*)g.data_ptr<float>(),(const float*)bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),li.data_ptr<int>(),(const int*)ls.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps);
TORCH_CHECK(e==cudaSuccess,"routing_lid_p: ",cudaGetErrorString(e));
return{tw,ti,li};
}
std::vector<torch::Tensor>routing_lid_pw2_run(torch::Tensor g,torch::Tensor bias,double mult,double scale,double deps,torch::Tensor ls,
torch::Tensor rword,torch::Tensor m1bar){
TORCH_CHECK(g.is_contiguous()&&g.scalar_type()==at::kFloat&&g.dim()==2&&g.size(1)==256&&g.size(0)==1,"routing_lid_pw2 logits");
TORCH_CHECK(bias.is_contiguous()&&bias.scalar_type()==at::kFloat&&bias.numel()==256,"routing_lid_pw2 bias");
TORCH_CHECK(((uintptr_t)bias.data_ptr()%16)==0,"routing_lid_pw2 bias alignment (bulk copy)");
TORCH_CHECK(ls.scalar_type()==at::kInt&&ls.numel()>=1&&ls.is_cuda(),"routing_lid_pw2 local_start");
TORCH_CHECK(rword.is_cuda()&&rword.scalar_type()==at::kLong&&rword.numel()>=1&&((uintptr_t)rword.data_ptr()%8)==0,"routing_lid_pw2 word");
TORCH_CHECK(m1bar.is_cuda()&&m1bar.scalar_type()==at::kInt&&m1bar.numel()>=1,"routing_lid_pw2 moe_m1 barrier");
const int T=1;
"""+_d33+r"""prt_pdl_cfg(cfg,at,1,128);
cudaError_t e=cudaLaunchKernelEx(&cfg,rlid_q5c::routing_lid_pw2,(const float*)g.data_ptr<float>(),(const float*)bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),li.data_ptr<int>(),(const int*)ls.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps,
reinterpret_cast<unsigned long long*>(rword.data_ptr<int64_t>()),reinterpret_cast<const unsigned*>(m1bar.data_ptr<int>()));
TORCH_CHECK(e==cudaSuccess,"routing_lid_pw2: ",cudaGetErrorString(e));
return{tw,ti,li};
}
std::vector<torch::Tensor>rms_routing_run(torch::Tensor x,torch::Tensor w,double eps,torch::Tensor g,torch::Tensor bias,double mult,
double scale,double deps,torch::Tensor ls){

TORCH_CHECK(x.is_contiguous()&&x.scalar_type()==at::kBFloat16&&x.dim()==2&&x.size(1)==4096,"rms_route x");
TORCH_CHECK(w.is_contiguous()&&w.scalar_type()==at::kFloat&&w.numel()==4096,"rms_route w");
TORCH_CHECK(g.is_contiguous()&&g.scalar_type()==at::kFloat&&g.dim()==2&&g.size(1)==256&&g.size(0)==x.size(0),"rms_route logits");
TORCH_CHECK(bias.is_contiguous()&&bias.scalar_type()==at::kFloat&&bias.numel()==256,"rms_route bias");
TORCH_CHECK(((uintptr_t)bias.data_ptr()%16)==0&&((uintptr_t)w.data_ptr()%16)==0,"rms_route alignment (bulk copy)");
TORCH_CHECK(ls.scalar_type()==at::kInt&&ls.numel()>=1&&ls.is_cuda(),"rms_route local_start");
const int T=x.size(0);
auto y=torch::empty_like(x);
"""+_d33+r"""prt_pdl_cfg(cfg,at,T,544);
cudaError_t e=cudaLaunchKernelEx(&cfg,rlid_q5c::rms_route,reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),(const float*)w.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),(float)eps,(const float*)g.data_ptr<float>(),(const float*)bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),li.data_ptr<int>(),(const int*)ls.data_ptr<int>(),(float)mult,(float)scale,(float)deps);
TORCH_CHECK(e==cudaSuccess,"rms_route: ",cudaGetErrorString(e));
return{y,tw,ti,li};
}
""")
X__ext = _bg_load(name="mda_dl_q5f_x_e3w2", cpp_sources="std::vector<torch::Tensor> routing_lid_pw2_run(torch::Tensor g, torch::Tensor bias, double mult, double scale, double deps, torch::Tensor ls, torch::Tensor rword, torch::Tensor m1bar);std::vector<torch::Tensor> routing_lid_run(torch::Tensor g, torch::Tensor bias, double mult, double scale, double deps, torch::Tensor ls);std::vector<torch::Tensor> routing_lid_pdl_run(torch::Tensor g, torch::Tensor bias, double mult, double scale, double deps, torch::Tensor ls);std::vector<torch::Tensor> rms_routing_run(torch::Tensor x, torch::Tensor w, double eps, torch::Tensor g, torch::Tensor bias, double mult, double scale, double deps, torch::Tensor ls);",
cuda_sources=X_CUDA_SRC, functions=["routing_lid_run", "routing_lid_pdl_run", "rms_routing_run", "routing_lid_pw2_run"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
RMSX_MIN = 5





Q_CUDA_SRC = (_d34+r"""namespace qns_prtcr_efe4_zcv1_ln{
"""+_d35+r"""namespace kr{


__device__ __forceinline__ float2 bf2f(uint32_t u){
return make_float2(__uint_as_float(u<<16),__uint_as_float(u&0xffff0000u));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4*p){
uint4 r;
asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));
return r;
}
__device__ __forceinline__ float dot8(uint4 w,const float*xf){
float2 a=bf2f(w.x),b=bf2f(w.y),c=bf2f(w.z),d=bf2f(w.w);
"""+_d36+r"""}
namespace rq{
__device__ __forceinline__ uint4 ldw(const void*p){
uint4 r;asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));return r;}
__device__ __forceinline__ uint4 ldx(const void*p){
uint4 r;asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p));return r;}
__device__ __forceinline__ void mma(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));return r;}
__device__ __forceinline__ void st_cluster(uint32_t a,float v){
asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a),"f"(v): "memory");}


template<int AT,int NJ,int KW,int XPF,int TAIL>
__global__ void __launch_bounds__(256,1)rq_kernel(const uint4*__restrict__ Wp,const __nv_bfloat16*__restrict__ x,
float*__restrict__ out,int m){
constexpr int E=AT*8*NJ*8;
__shared__ __align__(16)float red[8][E];
__shared__ __align__(16)float inbox[E];
__shared__ __align__(8)uint64_t inbar;
const int s=blockIdx.x,S=gridDim.x,rg=blockIdx.y;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
if(TAIL&&S>1&&threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&inbar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&inbar)),"r"(E*4): "memory");
}
if(S>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int kw0=s*(8192/S)+warp*(KW*32);
const uint4*wp=Wp+((((size_t)rg*S+s)*8+warp)*KW)*(AT*64)+lane;
uint4 wv[KW][AT][2];
#pragma unroll
for(int i=0;i<KW;i++)
#pragma unroll
for(int a=0;a<AT;a++){
wv[i][a][0]=ldw(wp+((i*AT+a)*2+0)*32);
wv[i][a][1]=ldw(wp+((i*AT+a)*2+1)*32);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
float acc[AT][NJ][4];
#pragma unroll
for(int a=0;a<AT;a++)
#pragma unroll
for(int j=0;j<NJ;j++)acc[a][j][0]=acc[a][j][1]=acc[a][j][2]=acc[a][j][3]=0.f;
uint4 xa[XPF?KW:1][NJ];
if(XPF){
#pragma unroll
for(int i=0;i<KW;i++)
#pragma unroll
for(int j=0;j<NJ;j++){
const int n=8*j+g;
xa[XPF?i:0][j]=n<m?ldx(x+(size_t)n*8192+kw0+32*i+8*t):make_uint4(0u,0u,0u,0u);
}
}
#pragma unroll
for(int i=0;i<KW;i++){
uint4 xv[NJ];
#pragma unroll
for(int j=0;j<NJ;j++){
const int n=8*j+g;
if(XPF)xv[j]=xa[XPF?i:0][j];
else xv[j]=n<m?ldx(x+(size_t)n*8192+kw0+32*i+8*t):make_uint4(0u,0u,0u,0u);
}
#pragma unroll
for(int a=0;a<AT;a++)
#pragma unroll
for(int j=0;j<NJ;j++){
mma(acc[a][j],wv[i][a][0].x,wv[i][a][1].x,wv[i][a][0].y,wv[i][a][1].y,xv[j].x,xv[j].y);
mma(acc[a][j],wv[i][a][0].z,wv[i][a][1].z,wv[i][a][0].w,wv[i][a][1].w,xv[j].z,xv[j].w);
}
}

#pragma unroll
for(int a=0;a<AT;a++)
#pragma unroll
for(int j=0;j<NJ;j++){
const int n0=8*j+2*t,r=8*a+g;
red[warp][n0*(8*AT)+r]=acc[a][j][0]+acc[a][j][2];
red[warp][(n0+1)*(8*AT)+r]=acc[a][j][1]+acc[a][j][3];
}
__syncthreads();
const int per=E/S;
if(S>1)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(TAIL==2&&S>1){
for(int e=4*threadIdx.x;e<E;e+=1024){
float4 v=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int w=0;w<8;w++){
const float4 q= *reinterpret_cast<const float4*>(&red[w][e]);
v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;
}
const int owner=e/per;
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(mapa(su32(&inbox[s*per+(e-owner*per)]),owner)),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),
"r"(mapa(su32(&inbar),owner)): "memory");
}
}
for(int e=threadIdx.x;e<(TAIL==2&&S>1?0:E);e+=256){
float v=0.f;
#pragma unroll
for(int w=0;w<8;w++)v+=red[w][e];
const int owner=e/per;
if(S>1&&TAIL)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
:: "r"(mapa(su32(&inbox[s*per+(e-owner*per)]),owner)),"f"(v),"r"(mapa(su32(&inbar),owner)): "memory");
else if(S>1)st_cluster(mapa(su32(&inbox[s*per+(e-owner*per)]),owner),v);
else inbox[e]=v;
}
if(S>1&&TAIL){
asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
:: "r"(su32(&inbar)): "memory");
}else if(S>1){
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}else{
__syncthreads();
}
for(int q=threadIdx.x;q<per;q+=256){
float v=0.f;
for(int src=0;src<S;src++)v+=inbox[src*per+q];
const int e=s*per+q,n=e/(8*AT),r=e%(8*AT);
if(n<m)out[(size_t)n*256+rg*8*AT+r]=v;
}
}

template<int AT,int NJ,int KW,int XPF,int TAIL>
static void launch(const at::Tensor&Wp,const at::Tensor&x,at::Tensor&out,int m,int S){
auto kern=rq_kernel<AT,NJ,KW,XPF,TAIL>;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);attr=true;}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,256/(8*AT));
cfg.blockDim=dim3(256);
cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=S;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,(const uint4*)Wp.data_ptr(),(const __nv_bfloat16*)x.data_ptr(),
out.data_ptr<float>(),m);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
}
void q_rqgemm(at::Tensor Wp,at::Tensor x,at::Tensor out,int64_t m,int64_t S,int64_t AT,int64_t NJ,int64_t XPF){
TORCH_CHECK(x.is_contiguous()&&x.size(1)==8192&&(x.data_ptr<at::BFloat16>()!=nullptr)&&((uintptr_t)x.data_ptr()%16==0),"rq x");
TORCH_CHECK(m<=8*NJ&&256%(8*AT)==0&&(256/(8*AT))*S<=1024,"rq cfg");
const int KW=8192/((int)S*256);
#define RQ(at_, nj_, kw_, xp_, tl_) if (AT == at_ && NJ == nj_ && KW == kw_ && XPF == xp_) { TORCH_CHECK(tl_ != 2 || ((at_ * 64 * nj_) / S) % 4 == 0, "rq tail"); rq::launch<at_, nj_, kw_, xp_, tl_>(Wp, x, out, (int)m, (int)S); return; }
RQ(1,1,4,1,2)RQ(2,1,4,1,2)RQ(2,2,4,1,2)
TORCH_CHECK(false,"no rq config");
}

namespace rtp{
"""+_d8+r"""__device__ __forceinline__ void mbar_init(uint64_t*b,int cnt){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)),"r"(cnt));}
__device__ __forceinline__ void mbar_expect(uint64_t*b,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)),"r"(bytes): "memory");}
__device__ __forceinline__ void mbar_wait(uint64_t*b,int parity){
asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra WAIT_%=; }" :: "r"(smem_u32(b)),"r"(parity): "memory");}
__device__ __forceinline__ void tma2d(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(smem_u32(bar)): "memory");}
__device__ __forceinline__ uint32_t mapa(uint32_t a,int rank){uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));return r;}
"""+_d9+r"""
template<int NT,int STAGES,int S,int TAIL>
__global__ void __launch_bounds__(160)
rtp_kernel(const __grid_constant__ CUtensorMap mw,const __grid_constant__ CUtensorMap mx,float*__restrict__ out,int m,int Ks){
constexpr int WB=64*128,XB=NT*128,SB=2*WB+XB,CPO=NT/S;
static_assert(CPO>=2&&CPO%2==0,"cols per owner");
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u);
float*inbox=reinterpret_cast<float*>(smem+STAGES*SB);
uint64_t*full=reinterpret_cast<uint64_t*>(inbox+64*NT);
uint64_t*empty=full+STAGES;
uint64_t*inbar=empty+STAGES;
const int tid=threadIdx.x;
const int s=blockIdx.x;
const int row_base=blockIdx.y*64;
const int tok0=blockIdx.z*NT;
const int k0=s*Ks;
const int kiters=Ks/64;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(!TAIL)asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const int wg=tid>>7;
if(TAIL){
if(tid==128){
mbar_init(inbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(inbar,S*64*CPO*4);
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
if(tid==128){
for(int i=0;i<STAGES;i++){mbar_init(full+i,1);mbar_init(empty+i,1);}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
const int npre=(STAGES<kiters?STAGES:kiters)<0?(STAGES<kiters?STAGES:kiters):0;
for(int it=0;it<npre;it++){
"""+_d37+r"""}
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int it=0;it<npre;it++)tma2d(smem+it*SB+2*WB,&mx,k0+it*64,tok0,full+it);
for(int it=npre;it<STAGES&&it<kiters;it++){
"""+_d37+r"""tma2d(base+2*WB,&mx,kk,tok0,full+it);
}
}
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
float d[NT/2];
if(wg==1){
if(tid==128){
for(int it=STAGES;it<kiters;it++){
const int st=it%STAGES;
mbar_wait(empty+st,((it/STAGES)-1)&1);
uint8_t*base=smem+st*SB;
mbar_expect(full+st,SB);
const int kk=k0+it*64;
tma2d(base,&mw,kk,row_base,full+st);
tma2d(base+WB,&mw,8192+kk,row_base,full+st);
tma2d(base+2*WB,&mx,kk,tok0,full+st);
}
}
__syncwarp();
}else{
#pragma unroll
for(int i=0;i<NT/2;i++)d[i]=0.f;
for(int it=0;it<kiters;it++){
const int st=it%STAGES;
mbar_wait(full+st,(it/STAGES)&1);
const uint8_t*base=smem+st*SB;
const uint64_t dh=make_desc(base),dl=make_desc(base+WB),db=make_desc(base+2*WB);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int kk=0;kk<4;kk++){
if constexpr(NT==128){wgmma_n128(d,dh+2*kk,db+2*kk);wgmma_n128(d,dl+2*kk,db+2*kk);}
else if constexpr(NT==64){wgmma_n64(d,dh+2*kk,db+2*kk);wgmma_n64(d,dl+2*kk,db+2*kk);}
else{wgmma_n32(d,dh+2*kk,db+2*kk);wgmma_n32(d,dl+2*kk,db+2*kk);}
}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if(it>0&&tid==0)asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty+(it-1)%STAGES)): "memory");
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(wg==0){
const int warp=tid>>5,lane=tid&31;
#pragma unroll
for(int i=0;i<NT/2;i+=2){
const int c0=(i>>2)*8+(lane&3)*2;
const int row=warp*16+(lane>>2)+8*((i>>1)&1);
const int owner=c0/CPO,lc=c0-owner*CPO;
const uint32_t a=mapa(smem_u32(inbox+((s*64+row)*CPO+lc)),owner);
if(TAIL)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
:: "r"(a),"f"(d[i]),"f"(d[i+1]),"r"(mapa(smem_u32(inbar),owner)): "memory");
else asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(a),"f"(d[i]),"f"(d[i+1]): "memory");
}
}
if(TAIL){
asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
:: "r"(smem_u32(inbar)): "memory");
}else{
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
for(int idx=tid;idx<64*CPO;idx+=160){
const int row=idx/CPO,lc=idx-row*CPO;
float v=0.f;
#pragma unroll
for(int src=0;src<S;src++)v+=inbox[(src*64+row)*CPO+lc];
const int tok=tok0+s*CPO+lc;
if(tok<m)out[(size_t)tok*256+row_base+row]=v;
}
"""+_d10+r"""CUtensorMap mp;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={row_bytes};
"""+_d38+r"""template<int NT,int STAGES,int S,int TAIL>
static void launch(const at::Tensor&W,const at::Tensor&x,at::Tensor&out,int m){
CUtensorMap mw=make_map(W.data_ptr(),256,16384,16384*2,64);
CUtensorMap mx=make_map(x.data_ptr(),m,8192,8192*2,NT);
const size_t smem=(size_t)STAGES*(2*64*128+NT*128)+64*NT*4+16*STAGES+8+1024;
auto kern=rtp_kernel<NT,STAGES,S,TAIL>;
"""+_d11+r"""TORCH_CHECK(smem<=227*1024&&(8192/S)%64==0,"rtp cfg");
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(S,4,(m+NT-1)/NT);
cfg.blockDim=dim3(160);
"""+_d7+r"""at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,mw,mx,out.data_ptr<float>(),m,8192/S);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
}
void q_rtpgemm(at::Tensor W,at::Tensor x,at::Tensor out,int64_t m,int64_t NT,int64_t STAGES,int64_t S){
TORCH_CHECK(x.is_contiguous()&&x.size(1)==8192&&((uintptr_t)x.data_ptr()%16==0),"rtp x");
#define RP(nt, st, s) if (NT == nt && STAGES == st && S == s) { rtp::launch<nt, st, s, (nt <= 64 ? 1 : 0)>(W, x, out, (int)m); return; }
RP(32,4,16)RP(64,6,16)RP(128,5,16)RP(128,6,8)
TORCH_CHECK(false,"no rtp config");
}

}
void q_rqgemm(at::Tensor Wp,at::Tensor x,at::Tensor out,int64_t m,int64_t S,int64_t AT,int64_t NJ,int64_t XPF){qns_prtcr_efe4_zcv1_ln::q_rqgemm(Wp,x,out,m,S,AT,NJ,XPF);}
void q_rtpgemm(at::Tensor W,at::Tensor x,at::Tensor out,int64_t m,int64_t NT,int64_t STAGES,int64_t S){qns_prtcr_efe4_zcv1_ln::q_rtpgemm(W,x,out,m,NT,STAGES,S);}
""")

Q_ZROW_SRC = (r"""

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <stdint.h>
"""+_d34+r"""
namespace pfc_er{

__device__ __forceinline__ float rt_ex2(float x){float r;asm("ex2.approx.f32 %0, %1;" : "=f"(r): "f"(x));return r;}
__device__ __forceinline__ float rt_div(float a,float b){float r;asm("div.full.f32 %0, %1, %2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rt_sigmoid(float x){return rt_div(1.0f,rt_ex2((0.0f-x)*1.4426950408889634f)+1.0f);}
struct RouteArgs{const float*bias;float*tw;int*ti;float mult,scale,deps;};

__device__ __forceinline__ void st_rlx_u64(unsigned long long*p,unsigned long long v){
asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p),"l"(v): "memory");}
__device__ __forceinline__ unsigned long long ld_rlx_u64(const unsigned long long*p){
unsigned long long v;asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v): "l"(p): "memory");return v;}

__device__ __forceinline__ void prt_route_tok_s(const float*lrow,const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,
int*__restrict__ lids,const int ls,int token,float mult,float scale,float deps,const float*bsm,
unsigned long long*rt64=nullptr,unsigned tag=0u){
const int lane=threadIdx.x&31;
const RouteArgs ra{bias,tw,ti,mult,scale,deps};
constexpr int kEPL=8,kTopK=8;
float score[kEPL];
#pragma unroll
for(int v=0;v<2;++v){
const float4 h= *reinterpret_cast<const float4*>(lrow+lane*8+v*4);
const float4 l=make_float4(0.f,0.f,0.f,0.f);
score[v*4+0]=__fadd_rn(h.x,l.x);score[v*4+1]=__fadd_rn(h.y,l.y);
score[v*4+2]=__fadd_rn(h.z,l.z);score[v*4+3]=__fadd_rn(h.w,l.w);
}
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=__fmul_rn(score[s],ra.mult);
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=rt_sigmoid(score[s]);
unsigned uk[kEPL];
int sl[kEPL];
#pragma unroll
for(int v=0;v<2;++v){
const float4 b= *reinterpret_cast<const float4*>(bsm+lane*8+v*4);
const float bb[4]={b.x,b.y,b.z,b.w};
#pragma unroll
for(int j=0;j<4;++j){
const float key=__fadd_rn(bb[j],score[v*4+j]);
const unsigned u=__float_as_uint(key==0.f?0.f:key);
uk[v*4+j]=(u&0x80000000u)? ~u:(u|0x80000000u);
sl[v*4+j]=v*4+j;
}
}
#define RX2_CS(i, j) { const bool sw = uk[j] > uk[i] || (uk[j] == uk[i] && sl[j] < sl[i]); \
    const unsigned ua = sw ? uk[j] : uk[i], ub = sw ? uk[i] : uk[j]; const int sa = sw ? sl[j] : sl[i], sb = sw ? sl[i] : sl[j]; \
    uk[i] = ua; uk[j] = ub; sl[i] = sa; sl[j] = sb; }
RX2_CS(0,1)RX2_CS(2,3)RX2_CS(4,5)RX2_CS(6,7)
RX2_CS(0,2)RX2_CS(1,3)RX2_CS(4,6)RX2_CS(5,7)
RX2_CS(1,2)RX2_CS(5,6)
RX2_CS(0,4)RX2_CS(1,5)RX2_CS(2,6)RX2_CS(3,7)
RX2_CS(2,4)RX2_CS(3,5)
RX2_CS(1,2)RX2_CS(3,4)RX2_CS(5,6)
#undef RX2_CS
float score_sum=0.0f,out_score=0.0f;
int out_id=0;
#pragma unroll
for(int k=0;k<kTopK;++k){
const int hsl=sl[0];
float hs=score[0];
#pragma unroll
for(int q=1;q<kEPL;++q)hs=hsl==q?score[q]:hs;
const unsigned round_max=__reduce_max_sync(0xffffffffu,uk[0]);
const int owner=__ffs(__ballot_sync(0xffffffffu,uk[0]==round_max))-1;
const int winner=owner*8+__shfl_sync(0xffffffffu,hsl,owner);
const float selected=__shfl_sync(0xffffffffu,hs,owner);
const bool pop=lane==owner;
#pragma unroll
for(int s=0;s+1<kEPL;++s)
if(s+k<=kTopK-2){uk[s]=pop?uk[s+1]:uk[s];sl[s]=pop?sl[s+1]:sl[s];}
score_sum=__fadd_rn(score_sum,selected);
if(lane==k){out_id=winner;out_score=selected;}
}
score_sum=__fadd_rn(score_sum,ra.deps);
const float inv=rt_div(ra.scale,score_sum);
if(lane<kTopK){
const float wgt=__fmul_rn(out_score,inv);
ra.ti[token*8+lane]=out_id;ra.tw[token*8+lane]=wgt;
lids[token*8+lane]=(out_id-ls)&255;
if(rt64)st_rlx_u64(rt64+token*8+lane,((unsigned long long)((tag<<8)|(unsigned)(out_id&0xFF))<<32)|__float_as_uint(wgt));
}
}

constexpr int NE=32,BG_TOK=32,MDIRTY_OFF=1103;
struct BigMeta{
int cnt[NE];int off[NE+1];
int nchunks;int chunk_e[512];int chunk_tok0[512];
};
struct PfcErArgs{
const float*rp;
const unsigned long long*pcnt;
unsigned*tflag;
unsigned*rsync;
const float*bias;const int*lsp;int T;float mult,scale,deps;
float*tw;int*ti;int*lids;
int*slot_tok;float*slot_w;int*tok_slot;BigMeta*meta;float*ws;int p1,p2;
int first,nrt;
int npub;
unsigned long long*stamps;
int no_zero_ws;
unsigned long long*rt64;
};
__device__ __forceinline__ unsigned long long ld_acq_u64(const unsigned long long*p){
unsigned long long v;asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ unsigned ld_acq_u32(const unsigned*p){
unsigned v;asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ unsigned ld_rlx_u32(const unsigned*p){
unsigned v;asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ void red_rel_u32(unsigned*p,unsigned v){
asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p),"r"(v): "memory");}
__device__ __forceinline__ void st_rel_u32(unsigned*p,unsigned v){
asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p),"r"(v): "memory");}
__device__ __forceinline__ int ld_cg_s32(const int*p){
int v;asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ float ld_cg_f32(const float*p){
float v;asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ unsigned long long gtime(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;}
__device__ __forceinline__ uint32_t s32a(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}

template<typename F>
__device__ __forceinline__ void spin_until(F ready){
const unsigned long long t0=gtime();
while(!ready()){
__nanosleep(32);
if(gtime()-t0>20000000ull)__trap();
}
}
#define PFC_ER_STAMP(k) do { if (a.stamps && tid == 0) a.stamps[rb * 16 + (k)] = gtime(); } while (0)


__device__ void route_tables(const PfcErArgs&a,uint8_t*smem){
const int rb=(int)blockIdx.x-a.first,nrt=a.nrt;
const int tid=threadIdx.x,nthr=blockDim.x,warp=tid>>5,lane=tid&31,nwarps=nthr>>5;
float*bsm=reinterpret_cast<float*>(smem);
uint64_t*sbar=reinterpret_cast<uint64_t*>(smem+1024);
unsigned*s_epoch=reinterpret_cast<unsigned*>(smem+1040);
unsigned short(*wcnt)[NE+1]=reinterpret_cast<unsigned short(*)[NE+1]>(smem+1088);
int*cnt=reinterpret_cast<int*>(smem+1664);
float*lgs=reinterpret_cast<float*>(smem+2048);
float*stg=reinterpret_cast<float*>(smem+10240);
const int T=a.T,tpc=(T+nrt-1)/nrt;
const int t0=rb*tpc,ntl=max(0,min(T,t0+tpc)-t0);
PFC_ER_STAMP(0);
for(int i=tid;i<256;i+=nthr)bsm[i]=a.bias[i];
const int ls= *a.lsp;
if(tid==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(s32a(sbar)): "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}


asm volatile("griddepcontrol.wait;" ::: "memory");
if(tid==0)*s_epoch=ld_rlx_u32(a.tflag)+1u;
const int dirty=ld_cg_s32(reinterpret_cast<const int*>(a.meta)+MDIRTY_OFF);


if(!a.no_zero_ws&&dirty>0){
const unsigned n4=(unsigned)dirty*1024u;
const unsigned lo=n4*(unsigned)rb/(unsigned)nrt,hi=n4*(unsigned)(rb+1)/(unsigned)nrt;
float4*w4=reinterpret_cast<float4*>(a.ws);
for(unsigned i=lo+tid;i<hi;i+=nthr)__stcg(w4+i,make_float4(0.f,0.f,0.f,0.f));
}
PFC_ER_STAMP(7);
__syncthreads();
const unsigned ep= *s_epoch;
if(tid==0){
spin_until([&]{return ld_acq_u64(a.pcnt)>=(unsigned long long)a.npub*ep;});
asm volatile("fence.proxy.async;" ::: "memory");
if(ntl>0){
const uint32_t bytes=(uint32_t)ntl*1024u;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s32a(sbar)),"r"(16u*bytes): "memory");
for(int s=0;s<16;++s)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(s32a(stg+(size_t)s*tpc*256)),"l"(a.rp+((size_t)s*T+t0)*256),"r"(bytes),"r"(s32a(sbar)): "memory");
}
}
PFC_ER_STAMP(1);
if(ntl>0){
asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0; @!p bra W_%=; }" :: "r"(s32a(sbar)): "memory");
PFC_ER_STAMP(2);

for(int idx=tid;idx<ntl*256;idx+=nthr){
float acc=stg[idx];
#pragma unroll
for(int s=1;s<16;++s)acc=__fadd_rn(acc,stg[(size_t)s*tpc*256+idx]);
lgs[idx]=acc;
}
__syncthreads();
PFC_ER_STAMP(8);
for(int j=warp;j<ntl;j+=nwarps)
prt_route_tok_s(lgs+j*256,a.bias,a.tw,a.ti,a.lids,ls,t0+j,a.mult,a.scale,a.deps,bsm,a.rt64,ep&0xFFFFFFu);
}
__syncthreads();
if(!a.rt64&&tid==0)red_rel_u32(a.rsync,1u);
PFC_ER_STAMP(3);
int*sti=reinterpret_cast<int*>(smem+10240);
float*stw=reinterpret_cast<float*>(smem+10240+1024);
if(rb==0){
if(!a.rt64){
if(tid==0)spin_until([&]{return ld_acq_u32(a.rsync)>=(unsigned)nrt*ep;});
}else{
const unsigned tag=ep&0xFFFFFFu;
for(int i=tid;i<8*T;i+=nthr){
unsigned long long v;
const unsigned long long tq=gtime();
while(true){
v=ld_rlx_u64(a.rt64+i);
if((unsigned)(v>>40)==tag)break;
__nanosleep(32);
if(gtime()-tq>20000000ull)__trap();
}
sti[i]=(int)((v>>32)&0xFFull);stw[i]=__uint_as_float((unsigned)v);
}
}
__syncthreads();
PFC_ER_STAMP(4);

const int n=8*T,nq=(n+31)>>5;
for(int i=tid;i<nq*(NE+1);i+=nthr)(&wcnt[0][0])[i]=0;
__syncthreads();
int ec= -1;unsigned mc=0;float wv=0.f;
if(warp<nq){
const int q=warp,i=q*32+lane;
int e= -1;
if(i<n){
const int v=(a.rt64?sti[i]:ld_cg_s32(a.ti+i))-ls;if(v>=0&&v<NE)e=v;
wv=a.rt64?stw[i]:ld_cg_f32(a.tw+i);
}
const unsigned mask=__match_any_sync(0xffffffffu,e);
ec=e;mc=mask;
if(e>=0&&(mask&((1u<<lane)-1u))==0)wcnt[q][e]=(unsigned short)__popc(mask);
}
__syncthreads();
PFC_ER_STAMP(9);
for(int e=warp;e<NE;e+=nwarps){
const int q=lane;
const int v=q<nq?wcnt[q][e]:0;
int incl=v;
#pragma unroll
for(int d=1;d<32;d<<=1){const int u=__shfl_up_sync(0xffffffffu,incl,d);if(lane>=d)incl+=u;}
if(q<nq)wcnt[q][e]=(unsigned short)(incl-v);
const int tot_e=__shfl_sync(0xffffffffu,incl,31);
if(lane==0)cnt[e]=tot_e;
}
__syncthreads();
PFC_ER_STAMP(10);
const int cl=cnt[lane];
int exw;
{
int iw=cl;
#pragma unroll
for(int d=1;d<32;d<<=1){const int u=__shfl_up_sync(0xffffffffu,iw,d);if(lane>=d)iw+=u;}
exw=iw-cl;
}
if(warp<nq){
const int q=warp,i=q*32+lane,e=ec;
const int offe=__shfl_sync(0xffffffffu,exw,e<0?0:e);
if(i<n){
int s= -1;
if(e>=0){
s=offe+wcnt[q][e]+__popc(mc&((1u<<lane)-1u));
a.slot_tok[s]=i>>3;a.slot_w[s]=wv;
}
a.tok_slot[i]=s;
}
}
__syncthreads();
PFC_ER_STAMP(12);
if(tid==0)st_rel_u32(a.tflag,ep);
PFC_ER_STAMP(5);
const int nl=(cl+BG_TOK-1)/BG_TOK;
for(int ew=warp;ew<NE;ew+=nwarps){
const int ce=cnt[ew],nce=(ce+BG_TOK-1)/BG_TOK;
const int offw=__shfl_sync(0xffffffffu,exw,ew);

const int cbw=__reduce_add_sync(0xffffffffu,((cl>ce)||(cl==ce&&lane<ew))?nl:0);
if(__any_sync(0xffffffffu,nl>1)){
const int totc=__reduce_add_sync(0xffffffffu,nl);
int lim=totc;
{const int TT=totc*32,q=TT/a.p1,r=TT-q*a.p1;if(r!=0&&2*r<=a.p1)lim=min(lim,q*a.p1/32);}
{const int TT=totc*16,q=TT/a.p2,r=TT-q*a.p2;if(r!=0&&2*r<=a.p2)lim=min(lim,q*a.p2/16);}
for(int k=lane;k<nce;k+=32){
const int kp=k& ~1;
const bool hp=kp+1<nce&&cbw+kp+2<=lim;
a.meta->chunk_e[cbw+k]=ew;a.meta->chunk_tok0[cbw+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)):k*BG_TOK;
}
}else if(lane<nce){
a.meta->chunk_e[cbw]=ew;a.meta->chunk_tok0[cbw]=0;
}
if(lane==0){a.meta->off[ew]=offw;a.meta->cnt[ew]=ce;}
}
if(warp==0){
const int tot=__reduce_add_sync(0xffffffffu,cl),totc0=__reduce_add_sync(0xffffffffu,nl);
if(lane==0){a.meta->off[NE]=tot;a.meta->nchunks=totc0;}
}
PFC_ER_STAMP(11);
}
PFC_ER_STAMP(6);
}
#undef PFC_ER_STAMP
}

namespace qns_prtcr_efe4_zcv1_ln_bx_pre3b{
"""+_d35+r"""namespace zw{
"""+_d39+r"""__device__ __forceinline__ void tma2d(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(su32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(su32(bar)): "memory");}

__device__ __forceinline__ uint32_t cl_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));return r;}
__device__ __forceinline__ uint32_t cl_id(){uint32_t r;asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(r));return r;}
__device__ __forceinline__ void cl_sync(){
asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");}





template<int NJ,int NT,int KC,int ST,int MODE,int CS,int SG,int PK,int LS,int FX,int SBK,int DA,int SA,int WF,int PRT=0,int CVX=0>
__global__ void __launch_bounds__(8*32+32+FX*32)zrow_kernel(const __grid_constant__ CUtensorMap mx,
const uint8_t*__restrict__ Wc,__nv_bfloat16*__restrict__ out,const int*__restrict__ tptr,
const int*__restrict__ tpos,const float*__restrict__ tval,const __nv_bfloat16*__restrict__ xg,int N,int K,int m,
const uint8_t*__restrict__ Wr,float*__restrict__ lg,int xsb){
"""+_d40+_d41+r"""if(threadIdx.x==0){
for(int s=0;s<ST;s++){mbar_init(full+s,1);mbar_init(empty+s,CW);}
"""+_d42+_d43+r"""const int s=li%ST,rg=rg0+(li/nkc)*rgs,kc=kc0+li%nkc;
"""+_d44+r"""const int s=li%ST,kc=kc0+li%nkc;
"""+_d45+r"""const int pre=total<1?total:1;
for(int li=0;li<pre;li++){mbar_expect(full+li,(MODE>=1?xsb:0)+WS+RS);wcopy(li);}
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int li=0;li<pre;li++)xcopy(li);
for(int li=pre;li<total;li++){
const int s=li%ST;
mbar_wait(empty+s,((li/ST)-1)&1);
"""+_d46+_d47+r"""if constexpr(PRT){


#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)red[(warp*(NJ*4)+j*4+c)*32+lane]=acc[j][c];
#pragma unroll
for(int mt=0;mt<NJ/2;mt++)
#pragma unroll
for(int c=0;c<4;c++)rred[(warp*(NJ/2*4)+mt*4+c)*32+lane]=racc[mt][c];
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if(ksl==0){
for(int k2=1;k2<KS;k2++){
"""+_d48+r"""out[(size_t)n*N+row0]=__float2bfloat16(lo);out[(size_t)n*N+row0+8]=__float2bfloat16(hi);
}
}
}else if(warp==NT&&t<2){
#pragma unroll
for(int mt=0;mt<NJ/2;mt++){
float s4[4]={0.f,0.f,0.f,0.f};
for(int w=0;w<CW;w++)
#pragma unroll
for(int c=0;c<4;c++)s4[c]+=rred[(w*(NJ/2*4)+mt*4+c)*32+lane];
"""+_d49+r"""}else{
float*myr=red+(warp*32+lane)*(NJ*4);
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)myr[j*4+c]=acc[j][c];
if(CS>1&&DA)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if(ksl==0){
for(int k2=1;k2<KS;k2++){
const float*o=red+((tl+k2*NT)*32+lane)*(NJ*4);
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)acc[j][c]+=o[j*4+c];
}
bool write=true;
if(CS>1){
if(rank!=0){
float*dst=cbuf+(((rank-1)*NT+tl)*32+lane)*(NJ*4);
uint32_t ra,rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"(su32(dst)),"r"(0));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb): "r"(su32(cbar)),"r"(0));
if(SA){
#pragma unroll
for(int j=0;j<NJ;j++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra+j*16),"f"(acc[j][0]),"f"(acc[j][1]),"f"(acc[j][2]),"f"(acc[j][3]),"r"(rb): "memory");
}else{
#pragma unroll
for(int j=0;j<NJ;j++)
asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};"
:: "r"(ra+j*16),"f"(acc[j][0]),"f"(acc[j][1]),"f"(acc[j][2]),"f"(acc[j][3]): "memory");
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rb): "memory");
}
write=false;
}else{
asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
:: "r"(su32(cbar)),"r"(0): "memory");
for(int r2=1;r2<CS;r2++){
const float*o=cbuf+(((r2-1)*NT+tl)*32+lane)*(NJ*4);
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)acc[j][c]+=o[j*4+c];
}
}
}
if(write){
const int row0=T*16+g;
if(FX)asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
:: "r"(su32(fxbar)),"r"(0): "memory");
#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<2;c++){
const int n=8*j+(SG?(t+4*c):(2*t+c));
if(n<m){
float lo=acc[j][c],hi=acc[j][2+c];
if(FX){lo+=fxb[(tl*16+g)*(8*NJ)+n];hi+=fxb[(tl*16+g+8)*(8*NJ)+n];}
out[(size_t)n*N+row0]=__float2bfloat16(lo);out[(size_t)n*N+row0+8]=__float2bfloat16(hi);
}
}
}
}
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if(PRT){
float*rr=rred+(warp*32+lane)*(NJ/2*4);
#pragma unroll
for(int mt=0;mt<NJ/2;mt++)
#pragma unroll
for(int c=0;c<4;c++)rr[mt*4+c]=racc[mt][c];
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if(warp==0&&t<2){
#pragma unroll
for(int mt=0;mt<NJ/2;mt++){
float s4[4]={0.f,0.f,0.f,0.f};
for(int w=0;w<CW;w++)
#pragma unroll
for(int c=0;c<4;c++)s4[c]+=rred[(w*32+lane)*(NJ/2*4)+mt*4+c];
"""+_d49+r"""}
}
}
}
if(MODE<3&&sink==0x9e3779b9u)out[0]=__float2bfloat16(1.f);
}


struct ErP{
const uint8_t*wr2;
float*rp;
unsigned long long*pcnt;
unsigned*tflag;
float*ss;
float*p8;
unsigned long long*scnt;
unsigned*icnt;
float*inv;
__nv_bfloat16*xg;
const float*nw;
const int*tok_slot;
unsigned long long*stamps;
float eps;
int npool,nrt,stub,wout;
int zws;
int diag;

pfc_er::PfcErArgs ra;
};
__device__ __forceinline__ unsigned long long er_gtime(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;}
__device__ __forceinline__ void er_red_rel_u64(unsigned long long*p,unsigned long long v){
asm volatile("red.release.gpu.global.add.u64 [%0], %1;" :: "l"(p),"l"(v): "memory");}
__device__ __forceinline__ int er_ld_cg_s32(const int*p){int v;asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v): "l"(p): "memory");return v;}
__device__ __forceinline__ float er_rn_fma(float a,float b,float c){float r;asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r): "f"(a),"f"(b),"f"(c));return r;}
__device__ __forceinline__ float er_rn_mul(float a,float b){float r;asm("mul.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float er_rn_add(float a,float b){float r;asm("add.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float er_rn_rsqrt(float a){float r;asm("rsqrt.approx.f32 %0,%1;" : "=f"(r): "f"(a));return r;}
__device__ __forceinline__ void er_ldsm4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3): "r"(addr));}

__device__ __forceinline__ void er_stub_route(const ErP&p,unsigned ep){
if(threadIdx.x==0&&(int)blockIdx.x==p.npool){
pfc_er::spin_until([&]{return pfc_er::ld_acq_u64(p.pcnt)>=(unsigned long long)p.npool*ep;});
pfc_er::st_rel_u32(p.tflag,ep);
}
}


__device__ __forceinline__ void er_rms_inv(const ErP&p,unsigned ep,int T){
if(threadIdx.x==0)pfc_er::spin_until([&]{return pfc_er::ld_acq_u64(p.scnt)>=(unsigned long long)p.npool*ep;});
__syncthreads();
const int rb=(int)blockIdx.x-p.npool,nwp=(int)(blockDim.x>>5),w=(int)(threadIdx.x>>5),ln=(int)(threadIdx.x&31);
for(int t=rb*nwp+w;t<T;t+=p.nrt*nwp){
float v[16];
#pragma unroll
for(int h=0;h<16;h++)v[h]=pfc_er::ld_cg_f32(p.p8+(size_t)t*512+h*32+ln);
float tot=0.f;
#pragma unroll
for(int h=0;h<16;h++){
float sq=v[h];
#pragma unroll
for(int k=16;k;k>>=1)sq=er_rn_add(sq,__shfl_xor_sync(0xffffffffu,sq,k));
tot=er_rn_add(tot,sq);
}
if(ln==0)p.inv[t]=er_rn_rsqrt(er_rn_fma(tot,1.f/4096.f,p.eps));
}
__syncthreads();
if(threadIdx.x==0)pfc_er::red_rel_u32(p.icnt,1u);
}

template<int NJ,int NT,int KC,int ST,int MODE,int CS,int SG,int PK,int LS,int FX,int SBK,int DA,int SA,int WF,int PRT=0,int CVX=0,int ERF=0>
__global__ void __launch_bounds__(8*32+64+FX*32)zrow_kernel_er(const __grid_constant__ CUtensorMap mx,
const uint8_t*__restrict__ Wc,__nv_bfloat16*__restrict__ out,const int*__restrict__ tptr,
const int*__restrict__ tpos,const float*__restrict__ tval,const __nv_bfloat16*__restrict__ xg,int N,int K,int m,
const uint8_t*__restrict__ Wr,float*__restrict__ lg,int xsb,const __grid_constant__ ErP erp){
"""+_d40+r"""static_assert(PRT==0&&MODE==7&&CS==1&&NJ%2==0&&ST>=3&&2*XB+32768<=SB,
"erp: exact mode, no cluster, whole 16-token tiles, two router stages + one pooler stage in the ring");
"""+_d41+r"""if((int)blockIdx.x>=erp.npool){
unsigned*s_ep=reinterpret_cast<unsigned*>(smem+4096);
asm volatile("griddepcontrol.wait;" ::: "memory");
if(threadIdx.x==0){
*s_ep=pfc_er::ld_rlx_u32(erp.tflag)+1u;
if(erp.stamps)erp.stamps[blockIdx.x*8+0]=er_gtime();
}
__syncthreads();
const unsigned rep= *s_ep;
__syncthreads();
if(erp.stub)er_stub_route(erp,rep);
else pfc_er::route_tables(erp.ra,smem);
if(threadIdx.x==0&&erp.stamps)erp.stamps[blockIdx.x*8+1]=er_gtime();
if constexpr(ERF==1)er_rms_inv(erp,rep,m);
if(threadIdx.x==0&&erp.stamps)erp.stamps[blockIdx.x*8+2]=er_gtime();
return;
}
if(threadIdx.x==0){
for(int s=0;s<ST;s++){mbar_init(full+s,1);mbar_init(empty+s,CW);}
mbar_init(reinterpret_cast<uint64_t*>(rred)+0,1);mbar_init(reinterpret_cast<uint64_t*>(rred)+1,32);
"""+_d42+r"""if(warp==CW+1+FX){






constexpr int NRW=4*(NJ/2);
uint64_t*erb=reinterpret_cast<uint64_t*>(rred);
float*s_nw=reinterpret_cast<float*>(erb+4)+256+32;
s_nw[lane]=erp.nw[32*rg0+lane];
asm volatile("bar.sync 2, %0;" :: "r"((NRW+1)*32): "memory");
if(lane==0){
er_red_rel_u64(erp.pcnt,1ull);
if(erp.stamps)erp.stamps[blockIdx.x*8+3]=er_gtime();
}
asm volatile("griddepcontrol.wait;" ::: "memory");
if(erp.zws){
int dirty;
asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(dirty): "l"(reinterpret_cast<const int*>(erp.ra.meta)+pfc_er::MDIRTY_OFF): "memory");
if(dirty>0){
const unsigned n4=(unsigned)dirty*1024u;
const unsigned lo=n4*(unsigned)rg0/(unsigned)erp.npool,hi=n4*(unsigned)(rg0+1)/(unsigned)erp.npool;
float4*w4=reinterpret_cast<float4*>(erp.ra.ws);
for(unsigned i=lo+lane;i<hi;i+=32)__stcg(w4+i,make_float4(0.f,0.f,0.f,0.f));
}
}
unsigned ep2=0;
if(lane==0){mbar_wait(erb+0,0);ep2= *reinterpret_cast<volatile unsigned*>(erb+2);}
ep2=__shfl_sync(0xffffffffu,ep2,0);
pfc_er::spin_until([&]{return pfc_er::ld_acq_u32(erp.tflag)>=ep2;});
if(lane==0&&erp.stamps)erp.stamps[blockIdx.x*8+7]=er_gtime();
int*s_ts=reinterpret_cast<int*>(erb+4);
for(int i=lane;i<8*m;i+=32)s_ts[i]=er_ld_cg_s32(erp.tok_slot+i);
asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(erb+1)): "memory");
return;
}
"""+_d43+r"""const int s=(li+2)%ST,rg=rg0+(li/nkc)*rgs,kc=kc0+li%nkc;
"""+_d44+r"""const int s=(li+2)%ST,kc=kc0+li%nkc;
"""+_d45+r"""

const int pre=total<1?total:1;
const int rxs=2*xsb/KC;
const bool rcp= !(erp.diag&2);
#pragma unroll
for(int r=0;r<2;r++){
mbar_expect(full+r,rcp?rxs+32768:0);
if(rcp)bulk_ef(smem+r*SB+2*XB,erp.wr2+((size_t)rg0*2+r)*32768,32768,full+r,wpol);
}
for(int li=0;li<pre;li++){mbar_expect(full+(li+2)%ST,(MODE>=1?xsb:0)+WS+RS);wcopy(li);}
asm volatile("griddepcontrol.wait;" ::: "memory");
if(rcp)
#pragma unroll
for(int r=0;r<2;r++)
#pragma unroll
for(int q=0;q<4;q++)tma2d(smem+r*SB+q*(XB/2),&mx,512*(rg0&15)+256*r+64*q,0,full+r);
for(int li=0;li<pre;li++)xcopy(li);
for(int li=pre;li<total;li++){
const int P=li+2,s=P%ST;
if(P>=ST)mbar_wait(empty+s,((P/ST)-1)&1);
"""+_d46+r"""



unsigned ep=0;
uint64_t*erb=reinterpret_cast<uint64_t*>(rred);
if(threadIdx.x==0){
ep=pfc_er::ld_rlx_u32(erp.tflag)+1u;
*reinterpret_cast<volatile unsigned*>(erb+2)=ep;
asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(erb+0)): "memory");
if(erp.stamps)erp.stamps[blockIdx.x*8+0]=er_gtime();
}
{
constexpr int NRW=4*(NJ/2);
const int nt=warp&3,mt=warp>>2;
const bool rwp=mt<NJ/2,rmm=rwp&& !(erp.diag&1);


float ah[4][4],al[4][4];
#pragma unroll
for(int q=0;q<4;q++)
#pragma unroll
for(int c=0;c<4;c++)ah[q][c]=al[q][c]=0.f;
#pragma unroll
for(int r=0;r<2;r++){
mbar_wait(full+r,0);
if(threadIdx.x==0&&erp.stamps)erp.stamps[blockIdx.x*8+1+r]=er_gtime();
if(rmm){
const uint8_t*st=smem+r*SB;
const uint4*wsrc=reinterpret_cast<const uint4*>(st+2*XB)+nt*16*32+lane;
const int row=16*mt+(lane&7)+8*((lane>>3)&1);
const uint8_t*xrow=st+row*128;
#pragma unroll
for(int j=0;j<16;j++){
const uint4 bw=wsrc[j*32];
const int ch=2*(j&3)+(lane>>4);
uint32_t a0,a1,a2,a3;
er_ldsm4(su32(xrow+(j>>2)*(XB/2)+((ch^(row&7))<<4)),a0,a1,a2,a3);
mma(ah[j&3],a0,a1,a2,a3,bw.x,bw.y);
mma(al[j&3],a0,a1,a2,a3,bw.z,bw.w);
}
}
__syncwarp();
if(lane==0)mbar_arrive(empty+r);
}
if(rwp){
float ra[4];
#pragma unroll
for(int c=0;c<4;c++)
ra[c]=__fadd_rn(__fadd_rn(__fadd_rn(ah[0][c],ah[1][c]),__fadd_rn(ah[2][c],ah[3][c])),
__fadd_rn(__fadd_rn(al[0][c],al[1][c]),__fadd_rn(al[2][c],al[3][c])));
const int e=32*(rg0>>4)+8*nt+2*t,t0=16*mt+g;
float*rpp=erp.rp+(size_t)(rg0&15)*m*256;
if(rmm&&t0<m)*reinterpret_cast<float2*>(rpp+(size_t)t0*256+e)=make_float2(ra[0],ra[1]);
if(rmm&&t0+8<m)*reinterpret_cast<float2*>(rpp+(size_t)(t0+8)*256+e)=make_float2(ra[2],ra[3]);
asm volatile("bar.arrive 2, %0;" :: "r"((NRW+1)*32): "memory");
}
}
li=2;
"""+_d47+r"""{



#pragma unroll
for(int j=0;j<NJ;j++)
#pragma unroll
for(int c=0;c<4;c++)red[(warp*(NJ*4)+j*4+c)*32+lane]=acc[j][c];
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
__nv_bfloat16*yb=reinterpret_cast<__nv_bfloat16*>(smem);
if(ksl==0){
for(int k2=1;k2<KS;k2++){
"""+_d48+r"""const __nv_bfloat16 bl=__float2bfloat16(lo),bh=__float2bfloat16(hi);
if(erp.wout){out[(size_t)n*N+row0]=bl;out[(size_t)n*N+row0+8]=bh;}
yb[(tl*16+g)*32+n]=bl;yb[(tl*16+g+8)*32+n]=bh;
}
}
}
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
const int tid=threadIdx.x;
const int*s_ts=reinterpret_cast<const int*>(erb+4);
float*s_inv=reinterpret_cast<float*>(erb+4)+256;
if(tid==0&&erp.stamps)erp.stamps[blockIdx.x*8+4]=er_gtime();
if(!(erp.diag&4)){
if constexpr(ERF==0){
if(tid<m){
float ss=0.f;
#pragma unroll 8
for(int r=0;r<32;r++){const float v=__bfloat162float(yb[r*32+tid]);ss=__fmaf_rn(v,v,ss);}
erp.ss[(size_t)rg0*m+tid]=ss;
}
}else{
if(tid<4*m){
const int tk=tid>>2,q=tid&3;
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++){const float v=__bfloat162float(yb[(8*q+i)*32+tk]);sq=er_rn_fma(v,v,sq);}
erp.p8[(size_t)tk*512+4*rg0+q]=sq;
}
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if(tid==0)er_red_rel_u64(erp.scnt,1ull);
}
if(tid==0){
mbar_wait(erb+1,0);
if constexpr(ERF==1)pfc_er::spin_until([&]{return pfc_er::ld_acq_u32(erp.icnt)>=(unsigned)erp.nrt*ep;});
if(erp.stamps)erp.stamps[blockIdx.x*8+5]=er_gtime();
}
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
if constexpr(ERF==1){
if(tid<m)s_inv[tid]=pfc_er::ld_cg_f32(erp.inv+tid);
asm volatile("bar.sync 1, %0;" :: "r"(CW*32));
}
const float*s_nw=reinterpret_cast<const float*>(erb+4)+256+32;
const float4 wa= *reinterpret_cast<const float4*>(s_nw+8*(tid&3));
const float4 wb= *reinterpret_cast<const float4*>(s_nw+8*(tid&3)+4);
const float ww[8]={wa.x,wa.y,wa.z,wa.w,wb.x,wb.y,wb.z,wb.w};
for(int task=tid;task<32*m;task+=CW*32){
const int tk=task>>2,q=task&3;
const int sl=s_ts[tk];
if(sl>=0){
const int tok=tk>>3;
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
if constexpr(ERF==0){
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(__fmul_rn(__bfloat162float(yb[(8*q+i)*32+tok]),ww[i]));
}else{
const float iv=s_inv[tok];
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(er_rn_mul(er_rn_mul(__bfloat162float(yb[(8*q+i)*32+tok]),iv),ww[i]));
}
*reinterpret_cast<uint4*>(erp.xg+(size_t)sl*4096+32*rg0+8*q)=o;
}
}
}
if(tid==0&&erp.stamps)erp.stamps[blockIdx.x*8+6]=er_gtime();
}
}
}
if(MODE<3&&sink==0x9e3779b9u)out[0]=__float2bfloat16(1.f);
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode=nullptr;
static CUtensorMap make_map(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows){
if(!g_encode){
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_encode,cudaEnableDefault,&q);
TORCH_CHECK(g_encode,"no cuTensorMapEncodeTiled");
}
CUtensorMap mp;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={cols*2};
"""+_d38+r"""template<int NJ,int NT,int KC,int ST,int MODE,int CS,int SG,int PK,int LS,int FX,int SBK,int DA,int SA,int WF,int PRT=0>
int64_t launch(const at::Tensor&Wc,const at::Tensor&x,at::Tensor&out,const at::Tensor&tptr,const at::Tensor&tpos,
const at::Tensor&tval,int N,int K,int m,const uint8_t*wr=nullptr,float*lgp=nullptr){
constexpr int XB=2*8*NJ*128,XS=KC*XB,WS=NT*(KC/SBK)*(SBK*3072+128),SB=(XS+WS+(PRT?KC*1024:0)+1023)/1024*1024;
const int smem=ST*SB+1024+(2*ST+2)*8+8*32*NJ*16+(CS-1)*NT*32*NJ*16+(FX?NT*16*8*NJ*4:0)
+(PRT?8*32*NJ*8:0);
auto fn=zrow_kernel<NJ,NT,KC,ST,MODE,CS,SG,PK,LS,FX,SBK,DA,SA,WF,PRT>;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);attr=true;}
if constexpr(((2>>NJ)&1)&&NT==4&&KC==2&&CS==3&&PRT==0){


if(N==2304&&K==8192){
fn=zrow_kernel<NJ,NT,KC,ST,MODE,CS,SG,PK,LS,FX,SBK,DA,SA,WF,PRT,1>;
static bool attrq=false;
if(!attrq){
cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
const int caps[10]={0,8,16,32,64,100,132,164,196,228};
const int need=(smem+1024+24576+1023)/1024;
int cap=228;
for(int i=0;i<10;++i)if(caps[i]>=need){cap=caps[i];break;}
cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,cap*100/228);
attrq=true;
}
}
}
if constexpr(NJ==4&&NT==4&&KC==2&&ST==4&&CS==1&&FX==1&&SBK==1&&PRT==0){



if(N==8192&&K==1024){
fn=zrow_kernel<NJ,NT,KC,ST,MODE,CS,SG,PK,LS,FX,SBK,DA,SA,WF,PRT,2>;
static bool attro=false;
if(!attro){
cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
cudaFuncSetAttribute(fn,cudaFuncAttributePreferredSharedMemoryCarveout,100);
attro=true;
}
}
}
int per=0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,fn,8*32+32+FX*32,smem);
const int NRG=N/(16*NT);
"""+_d50+r"""int G,ncl=0;
auto stream=at::cuda::getCurrentCUDAStream();
const uint8_t*wc=Wc.data_ptr<uint8_t>();
__nv_bfloat16*o=(__nv_bfloat16*)out.data_ptr();
const int*tp=tptr.data_ptr<int>();const int*tq=tpos.data_ptr<int>();const float*tv=tval.data_ptr<float>();
const __nv_bfloat16*xp=(const __nv_bfloat16*)x.data_ptr();
if(CS==1){
G=per*132;if(G>NRG)G=NRG;
TORCH_CHECK(!FX||G==NRG,"zrow FX needs one row group per CTA");
TORCH_CHECK(!PRT||(G==NRG&&NRG==128&&wr&&lgp),"zrow prt: 128 row groups (2 experts each), one per CTA");
q_launch(fn,dim3(G),dim3(8*32+32+FX*32),smem,stream,mx,wc,o,tp,tq,tv,xp,N,K,m,wr,lgp,xsb);
}else{
G=NRG*CS;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G);cfg.blockDim=dim3(8*32+32+FX*32);cfg.dynamicSmemBytes=smem;cfg.stream=stream;
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=CS;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
cudaOccupancyMaxActiveClusters(&ncl,fn,&cfg);
TORCH_CHECK(ncl>=NRG,"zrow4: only ",ncl," co-resident clusters of ",CS," for ",NRG," row groups");
cudaError_t e=cudaLaunchKernelEx(&cfg,fn,mx,wc,o,tp,tq,tv,xp,N,K,m,(const uint8_t*)nullptr,(float*)nullptr,xsb);
TORCH_CHECK(e==cudaSuccess,"zrow4 launch: ",cudaGetErrorString(e));
}
return((int64_t)ncl<<48)|((int64_t)per<<40)|((int64_t)fa.localSizeBytes<<24)|((int64_t)fa.numRegs<<12)|G;
}



template<int NJ,int NT,int KC,int ST,int MODE,int CS,int SG,int PK,int LS,int FX,int SBK,int DA,int SA,int WF,int ERF>
int64_t launch_er(const at::Tensor&Wc,const at::Tensor&x,at::Tensor&out,const at::Tensor&tptr,const at::Tensor&tpos,
const at::Tensor&tval,int N,int K,int m,const ErP&erp,bool coop){
constexpr int XB=2*8*NJ*128,XS=KC*XB,WS=NT*(KC/SBK)*(SBK*3072+128),SB=(XS+WS+1023)/1024*1024;
const int smem=ST*SB+1024+(2*ST+2)*8+8*32*NJ*16+(FX?NT*16*8*NJ*4:0)
+2048;
auto fn=zrow_kernel_er<NJ,NT,KC,ST,MODE,CS,SG,PK,LS,FX,SBK,DA,SA,WF,0,0,ERF>;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);attr=true;}
int per=0,dev=0,sms=0;
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per,fn,8*32+64+FX*32,smem);
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
const int G=erp.npool+erp.nrt;
if(per!=1||sms!=G||N/(16*NT)!=erp.npool)return-1;
"""+_d50+r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(G);cfg.blockDim=dim3(8*32+64+FX*32);cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
int na=0;
at[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[na].val.programmaticStreamSerializationAllowed=1;++na;
if(coop){at[na].id=cudaLaunchAttributeCooperative;at[na].val.cooperative=1;++na;}
cfg.attrs=at;cfg.numAttrs=na;
cudaError_t e=cudaLaunchKernelEx(&cfg,fn,mx,(const uint8_t*)Wc.data_ptr<uint8_t>(),(__nv_bfloat16*)out.data_ptr(),
(const int*)tptr.data_ptr<int>(),(const int*)tpos.data_ptr<int>(),(const float*)tval.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(),N,K,m,(const uint8_t*)nullptr,(float*)nullptr,xsb,erp);
TORCH_CHECK(e==cudaSuccess,"zrow4e launch: ",cudaGetErrorString(e));
return((int64_t)per<<40)|((int64_t)fa.localSizeBytes<<24)|((int64_t)fa.numRegs<<12)|G;
}
}

int64_t q_zrow4(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,
int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t CS,int64_t mode,int64_t SGN,int64_t PKN,int64_t LSN,int64_t FXN,int64_t SBKN,int64_t DAN,int64_t SAN,int64_t WFN){
const int NJ=m<=8?1:(m<=16?2:4);
TORCH_CHECK(m<=32&&N%(16*NT)==0&&K%(128*KC)==0,"zrow4 shape");
#define ZL(nj, nt, kc, st, md, cs, sg, pk, ls, fx, sbk, da, sa, wf) if (NJ == nj && NT == nt && KC == kc && ST == st && mode == md && CS == cs && SGN == sg && PKN == pk && LSN == ls && FXN == fx && SBKN == sbk && DAN == da && SAN == sa && WFN == wf) return zw::launch<nj, nt, kc, st, md, cs, sg, pk, ls, fx, sbk, da, sa, wf>(Wc, x, out, tptr, tpos, tval, N, K, m);
ZL(2,4,2,4,7,1,1,0,1,0,1,0,0,1)ZL(2,2,4,4,7,1,1,1,1,0,1,0,0,1)ZL(2,4,2,4,7,3,1,0,1,0,1,0,1,1)ZL(4,2,4,3,7,1,1,1,1,1,4,0,0,1)
ZL(1,4,2,4,7,3,1,0,1,1,1,0,1,1)ZL(4,4,2,4,7,1,1,1,1,1,1,0,0,1)ZL(4,4,2,4,7,3,1,1,1,1,1,1,1,1)ZL(1,2,4,4,7,1,1,1,1,1,4,0,0,1)ZL(1,1,8,2,7,2,1,0,1,1,1,1,1,1)ZL(1,4,2,4,7,1,1,0,1,1,1,0,0,1)ZL(2,4,2,6,7,1,1,0,1,1,1,0,0,1)
TORCH_CHECK(false,"no zrow4 config");
return 0;
}

int64_t q_zrow4r(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,at::Tensor Wr,at::Tensor lg,
int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t FXN,int64_t SBKN){
TORCH_CHECK(m>=9&&m<=32&&N==4096&&K==8192&&NT==2&&KC==4,"zrow4r shape");
TORCH_CHECK(Wr.is_cuda()&&Wr.is_contiguous()&&Wr.scalar_type()==at::kByte&&Wr.numel()==(int64_t)128*4*8192*2,"zrow4r router pack");
TORCH_CHECK(lg.is_contiguous()&&lg.scalar_type()==at::kFloat&&lg.dim()==2&&lg.size(0)==m&&lg.size(1)==256,"zrow4r logits");
const uint8_t*wr=Wr.data_ptr<uint8_t>();
float*lgp=lg.data_ptr<float>();
if(m<=16&&ST==4&&FXN==0&&SBKN==1)
return zw::launch<2,2,4,4,7,1,1,1,1,0,1,0,0,1,1>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,wr,lgp);
if(m>16&&ST==3&&FXN==1&&SBKN==4)
return zw::launch<4,2,4,3,7,1,1,1,1,1,4,0,0,1,1>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,wr,lgp);
TORCH_CHECK(false,"no zrow4r config");
return 0;
}

int64_t q_zrow4e(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t FXN,int64_t SBKN,std::vector<at::Tensor>er,std::vector<double>fs,std::vector<int64_t>is){




TORCH_CHECK(m>=9&&m<=32&&N==4096&&K==8192&&NT==2&&KC==4,"zrow4e shape");
TORCH_CHECK((er.size()==24||er.size()==25)&&fs.size()==4&&is.size()==9,"zrow4e argument lists");
TORCH_CHECK(!is[5]||(er[12].numel()>=132*8&&er[13].numel()>=4*16),"zrow4e stamps");
for(size_t i=0;i<er.size();i++)TORCH_CHECK(er[i].is_cuda()&&er[i].is_contiguous(),"zrow4e: argument ",i);
TORCH_CHECK(er[0].scalar_type()==at::kByte&&er[0].numel()==(int64_t)8<<20,"zrow4e router pack");
TORCH_CHECK(er[1].numel()>=16*m*256&&er[4].numel()>=128*m&&er[5].numel()>=512*m&&er[8].numel()>=m,"zrow4e scratch");
TORCH_CHECK(er[9].scalar_type()==at::kBFloat16&&er[10].numel()==4096&&er[11].numel()>=8*m,"zrow4e xg / nw / tok_slot");
const int ERF=(int)is[0];
zw::ErP p={};
p.wr2=er[0].data_ptr<uint8_t>();p.rp=er[1].data_ptr<float>();
p.pcnt=reinterpret_cast<unsigned long long*>(er[2].data_ptr<int64_t>());p.tflag=reinterpret_cast<unsigned*>(er[3].data_ptr<int>());
p.ss=er[4].data_ptr<float>();p.p8=er[5].data_ptr<float>();
p.scnt=reinterpret_cast<unsigned long long*>(er[6].data_ptr<int64_t>());p.icnt=reinterpret_cast<unsigned*>(er[7].data_ptr<int>());
p.inv=er[8].data_ptr<float>();p.xg=reinterpret_cast<__nv_bfloat16*>(er[9].data_ptr());p.nw=er[10].data_ptr<float>();
p.tok_slot=er[11].data_ptr<int>();
p.stamps=is[5]?reinterpret_cast<unsigned long long*>(er[12].data_ptr<int64_t>()):nullptr;
p.eps=(float)fs[0];p.npool=128;p.nrt=4;p.stub=(int)is[1];p.wout=(int)is[6];p.zws=(int)is[7];p.diag=(int)is[8];
pfc_er::PfcErArgs&a=p.ra;
a.rp=p.rp;a.pcnt=p.pcnt;a.tflag=p.tflag;a.rsync=reinterpret_cast<unsigned*>(er[14].data_ptr<int>());
a.stamps=is[5]?reinterpret_cast<unsigned long long*>(er[13].data_ptr<int64_t>()):nullptr;
a.bias=er[15].data_ptr<float>();a.lsp=er[16].data_ptr<int>();a.T=(int)m;
a.mult=(float)fs[1];a.scale=(float)fs[2];a.deps=(float)fs[3];
a.tw=er[17].data_ptr<float>();a.ti=er[18].data_ptr<int>();a.lids=er[19].data_ptr<int>();
a.slot_tok=er[20].data_ptr<int>();a.slot_w=er[21].data_ptr<float>();a.tok_slot=er[11].data_ptr<int>();
a.meta=reinterpret_cast<pfc_er::BigMeta*>(er[22].data_ptr<int>());a.ws=er[23].data_ptr<float>();a.p1=(int)is[3];a.p2=(int)is[4];
a.first=128;a.nrt=4;a.npub=128;
a.no_zero_ws=p.zws;
if(er.size()>24){TORCH_CHECK(er[24].scalar_type()==at::kLong&&er[24].numel()>=8*m,"zrow4e rt64");a.rt64=reinterpret_cast<unsigned long long*>(er[24].data_ptr<int64_t>());}
const bool coop=is[2]!=0;
if(m<=16&&ST==4&&FXN==0&&SBKN==1){
if(ERF==0)return zw::launch_er<2,2,4,4,7,1,1,1,1,0,1,0,0,1,0>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,p,coop);
return zw::launch_er<2,2,4,4,7,1,1,1,1,0,1,0,0,1,1>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,p,coop);
}
if(m>16&&ST==3&&FXN==1&&SBKN==4){
if(ERF==0)return zw::launch_er<4,2,4,3,7,1,1,1,1,1,4,0,0,1,0>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,p,coop);
return zw::launch_er<4,2,4,3,7,1,1,1,1,1,4,0,0,1,1>(Wc,x,out,tptr,tpos,tval,(int)N,(int)K,(int)m,p,coop);
}
TORCH_CHECK(false,"no zrow4e config");
return 0;
}


}
int64_t q_zrow4(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t CS,int64_t mode,int64_t SGN,int64_t PKN,int64_t LSN,int64_t FXN,int64_t SBKN,int64_t DAN,int64_t SAN,int64_t WFN){
return qns_prtcr_efe4_zcv1_ln_bx_pre3b::q_zrow4(Wc,x,out,tptr,tpos,tval,N,K,m,NT,KC,ST,CS,mode,SGN,PKN,LSN,FXN,SBKN,DAN,SAN,WFN);}
int64_t q_zrow4r(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,at::Tensor Wr,at::Tensor lg,int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t FXN,int64_t SBKN){
return qns_prtcr_efe4_zcv1_ln_bx_pre3b::q_zrow4r(Wc,x,out,tptr,tpos,tval,Wr,lg,N,K,m,NT,KC,ST,FXN,SBKN);}
int64_t q_zrow4e(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor tptr,at::Tensor tpos,at::Tensor tval,int64_t N,int64_t K,int64_t m,int64_t NT,int64_t KC,int64_t ST,int64_t FXN,int64_t SBKN,std::vector<at::Tensor>er,std::vector<double>fs,std::vector<int64_t>is){
return qns_prtcr_efe4_zcv1_ln_bx_pre3b::q_zrow4e(Wc,x,out,tptr,tpos,tval,N,K,m,NT,KC,ST,FXN,SBKN,er,fs,is);}
""")

Q__ext = _bg_load(name="okc_dlq_m_prtcr_efe4_zcv1_ln", cpp_sources="void q_rqgemm(at::Tensor Wp, at::Tensor x, at::Tensor out, int64_t m, int64_t S, int64_t AT, int64_t NJ, int64_t XPF);void q_rtpgemm(at::Tensor W, at::Tensor x, at::Tensor out, int64_t m, int64_t NT, int64_t STAGES, int64_t S);",
cuda_sources=Q_CUDA_SRC, functions=["q_rqgemm", "q_rtpgemm"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
Q__zrow = _bg_load(name="okc_dlq_z_prtcr_efe4_zcv1_ln_bxbox2_pre3b_er2", cpp_sources="int64_t q_zrow4(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor tptr, at::Tensor tpos, at::Tensor tval, int64_t N, int64_t K, int64_t m, int64_t NT, int64_t KC, int64_t ST, int64_t CS, int64_t mode, int64_t SGN, int64_t PKN, int64_t LSN, int64_t FXN, int64_t SBKN, int64_t DAN, int64_t SAN, int64_t WFN);"
"int64_t q_zrow4r(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor tptr, at::Tensor tpos, at::Tensor tval, at::Tensor Wr, at::Tensor lg, int64_t N, int64_t K, int64_t m, int64_t NT, int64_t KC, int64_t ST, int64_t FXN, int64_t SBKN);" "int64_t q_zrow4e(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor tptr, at::Tensor tpos, at::Tensor tval, int64_t N, int64_t K, int64_t m, int64_t NT, int64_t KC, int64_t ST, int64_t FXN, int64_t SBKN, std::vector<at::Tensor> er, std::vector<double> fs, std::vector<int64_t> is);",
cuda_sources=Q_ZROW_SRC, functions=["q_zrow4", "q_zrow4r", "q_zrow4e"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)

def Q__zk_pack(W, natural=False):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
 dev = W.device
 u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
 KB, T = K // 128, N // 16
 e1b = e1.view(N, KB, 128).long()
 cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
 cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
 tab = cnt.topk(8, dim=2).indices
 idx = torch.empty_like(e1b)
 esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
 for r0 in range(0, N, 1024):
  eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
  eq = eb == tb
  found = eq.any(-1)
  near = (eb - tb).abs().argmin(-1)
  idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
  esc[r0:r0 + 1024] = ~found
 e1d = tab.gather(2, idx).view(N, K)
 ud = (s << 15) | (e1d.int() << 8) | lo
 vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
 escv = esc.view(N, K)
 assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
 rows, ks = escv.nonzero(as_tuple=True)
 fptr = torch.zeros(N + 1, dtype=torch.int32, device=dev)
 fptr[1:] = torch.cumsum(torch.bincount(rows, minlength=N), 0).int()
 fk = ks.int().contiguous()
 fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
 if fk.numel() == 0:
  fk = torch.zeros(1, dtype=torch.int32, device=dev); fd = torch.zeros(2, dtype=torch.float32, device=dev)
 code = (s << 3) | idx.view(N, K).int()
 if natural:
  lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
  c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
 else:
  lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
  c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
 cb = c[..., 0] | (c[..., 1] << 4)
 tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
 wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
 return {"wc": wc, "fptr": fptr, "fk": fk, "fd": fd, "nfix": int(rows.numel()), "N": N, "K": K,
"fix_rows": rows, "fix_ks": ks}



def Q__zrow_pack(W):
 P = Q__zk_pack(W)
 N, K = W.shape
 T, KB = N // 16, K // 128
 dev = W.device
 rows, ks = P["fix_rows"], P["fix_ks"]
 tb = (rows // 16) * KB + ks // 128
 order = torch.argsort(tb, stable=True)
 tb, rows, ks = tb[order], rows[order], ks[order]
 fptr = torch.zeros(T * KB + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  fptr[1:] = torch.cumsum(torch.bincount(tb, minlength=T * KB), 0).int()
  fpos = (((rows % 16) << 7) | (ks % 128)).int().contiguous()
  fval = P["fd"][order].contiguous()
 else:
  fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)

 tt = rows // 16
 tptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  tptr[1:] = torch.cumsum(torch.bincount(tt, minlength=T), 0).int()
  tpos = (((rows % 16) << 16) | ks).int().contiguous()
  tval = fval
 else:
  tpos = torch.zeros(1, dtype=torch.int32, device=dev); tval = torch.zeros(2, dtype=torch.float32, device=dev)
 return {"wc": P["wc"].contiguous(), "fptr": fptr, "fpos": fpos, "fval": fval, "tptr": tptr, "tpos": tpos, "tval": tval,
"nfix": P["nfix"], "N": N, "K": K}

def Q__zrow_pack_sb(W, SBK):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % (128 * SBK) == 0
 dev = W.device
 u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
 KB, T, NSB = K // 128, N // 16, K // (128 * SBK)
 e1b = e1.view(N, NSB, 128 * SBK).long()
 cnt = torch.zeros(N, NSB, 128, dtype=torch.int32, device=dev)
 cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
 tab = cnt.topk(8, dim=2).indices
 idx = torch.empty_like(e1b)
 esc = torch.empty(N, NSB, 128 * SBK, dtype=torch.bool, device=dev)
 for r0 in range(0, N, 512):
  eb, tb = e1b[r0:r0 + 512].unsqueeze(-1), tab[r0:r0 + 512].unsqueeze(-2)
  eq = eb == tb
  found = eq.any(-1)
  near = (eb - tb).abs().argmin(-1)
  idx[r0:r0 + 512] = torch.where(found, eq.int().argmax(-1), near)
  esc[r0:r0 + 512] = ~found
 e1d = tab.gather(2, idx).view(N, K)
 ud = (s << 15) | (e1d.int() << 8) | lo
 vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
 escv = esc.view(N, K)
 assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
 rows, ks = escv.nonzero(as_tuple=True)
 code = (s << 3) | idx.view(N, K).int()
 lo8 = lo.view(T, 2, 8, KB, 4, 4, 2, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).reshape(T, KB, 2048)
 c = code.view(T, 2, 8, KB, 2, 2, 4, 2, 4).permute(0, 3, 4, 2, 6, 5, 7, 1, 8).reshape(T, KB, 1024, 2)
 cb = c[..., 0] | (c[..., 1] << 4)
 blk = torch.cat([lo8, cb], -1).view(T, NSB, SBK * 3072)
 tabb = tab.view(T, 2, 8, NSB, 8).permute(0, 3, 1, 2, 4).reshape(T, NSB, 128).int()
 wc = torch.cat([blk, tabb], -1).to(torch.uint8).contiguous()
 fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
 tile = rows // 16
 ptr = torch.zeros(T + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  order = torch.argsort(tile, stable=True)
  rows, ks, fd, tile = rows[order], ks[order], fd[order], tile[order]
  ptr[1:] = torch.cumsum(torch.bincount(tile, minlength=T), 0).int()
  tpos = (((rows % 16) << 16) | ks).int().contiguous()
  fpos = (((rows % 16) << 13) | ks).int().contiguous()
 else:
  tpos = torch.zeros(1, dtype=torch.int32, device=dev); fpos = tpos.clone(); fd = torch.zeros(2, dtype=torch.float32, device=dev)
 return {"wc": wc, "tptr": ptr, "tpos": tpos, "tval": fd, "fptr": ptr, "fpos": fpos, "fval": fd, "nfix": int(rows.numel()),
"N": N, "K": K, "SBK": SBK}



QCZ = True
def Q__cz_wg(n):
 nd = n // 2
 d = ",".join(f"%{i}" for i in range(nd))
 a = ",".join(f"%{nd + i}" for i in range(4))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
 return (f'__device__ __forceinline__ void wgrs{n}(float* d, const uint32_t* a, uint64_t db) {{\n'
f'  asm volatile("{{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 '
f'{{{d}}}, {{{a}}}, %{nd + 4}, p, 1, 1, 0; }}"\n'
f'    : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}}\n')


Q_CZ_SRC = (r"""
"""+_d34+r"""namespace qczxp{
__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;}
__device__ __forceinline__ uint32_t lopf2(uint32_t a,uint32_t b,uint32_t c){
uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r): "r"(a),"r"(b),"r"(c));return r;}
__device__ __forceinline__ void mbar_init(uint64_t*b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)),"r"(c));}
__device__ __forceinline__ void mbar_expect(uint64_t*b,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)),"r"(bytes): "memory");}
__device__ __forceinline__ void mbar_arrive(uint64_t*b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)): "memory");}
__device__ __forceinline__ void mbar_wait(uint64_t*b,int par){
"""+_d51+r"""__device__ __forceinline__ void bulk_ef(void*dst,const void*src,int bytes,uint64_t*bar,uint64_t pol){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(su32(dst)),"l"(src),"r"(bytes),"r"(su32(bar)),"l"(pol): "memory");}
"""+_d52+r"""@@WG@@
template<int NT>__device__ __forceinline__ void wgr(float*d,const uint32_t*a,uint64_t db){
if constexpr(NT==128)wgrs128(d,a,db);else wgrs256(d,a,db);
"""+_d53+r"""__device__ __forceinline__ long long gtime(){long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;}

template<int MODE>
__device__ __forceinline__ void decode4(const uint8_t*lob,const uint8_t*cdb,uint2 tg,uint2 th,int lane,uint32_t(&a)[4][4],uint32_t&sink){
#pragma unroll
for(int pp=0;pp<2;pp++){
const uint4 lo= *(const uint4*)(lob+pp*512+lane*16);
if(MODE==1){a[2*pp][0]=lo.x;a[2*pp][1]=lo.y;a[2*pp][2]=lo.z;a[2*pp][3]=lo.w;
a[2*pp+1][0]=lo.y;a[2*pp+1][1]=lo.z;a[2*pp+1][2]=lo.w;a[2*pp+1][3]=lo.x;continue;}
"""+_d54+r"""if(MODE==3){
sink^=prmt(L0,hg,0x5140)^prmt(L0,hg,0x7362)^prmt(L1,hh,0x5140)^prmt(L1,hh,0x7362);
a[2*pp+f][0]=L0;a[2*pp+f][1]=L1;a[2*pp+f][2]=C;a[2*pp+f][3]=ch;
}else{
a[2*pp+f][0]=prmt(L0,hg,0x5140);a[2*pp+f][2]=prmt(L0,hg,0x7362);
a[2*pp+f][1]=prmt(L1,hh,0x5140);a[2*pp+f][3]=prmt(L1,hh,0x7362);
}
}
}
}

constexpr int MAXF=8;
template<int NT,int ST,int MODE,int L1B,int OUT>
__global__ void __launch_bounds__(384,1)bgz_kernel(const __grid_constant__ CUtensorMap mx,const __grid_constant__ CUtensorMap mo,const uint8_t*__restrict__ Wc,
__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ sy,const int*__restrict__ fptr,
const int*__restrict__ fpos,const float*__restrict__ fval,const __nv_bfloat16*__restrict__ xg,int N,int K,int m,int S,
long long*__restrict__ stamps,const float*__restrict__ pfs,const float*__restrict__ pfv0,const float*__restrict__ pfv1,
const float*__restrict__ pfv2,const float*__restrict__ pfv3){
constexpr int G=8,XB=NT*128,W0=G*1664,W1=G*1536,SB=(XB+W0+1023)/1024*1024,NV=NT/2,IB=64*NT*4;
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u);
uint8_t*inbox=smem+ST*SB;
uint64_t*full=reinterpret_cast<uint64_t*>(inbox+IB);
uint64_t*empty=full+ST;
uint64_t*ibar=empty+ST;
uint64_t*xbar=ibar+1;
uint64_t*ibar1=xbar+1;
int*s_tk=reinterpret_cast<int*>(ibar1+1);
float*fixbuf=reinterpret_cast<float*>(s_tk+4+MAXF);
long long*stp=stamps+8*(size_t)((blockIdx.z*gridDim.y+blockIdx.y)*2+blockIdx.x);
static_assert(OUT==1&&L1B==0,"bf16-N XS: token-split exchange, TMA store, no bulk L1 path");
if(threadIdx.x==0)(void)0;
const int tid=threadIdx.x,wg=tid>>7;
const int rank=blockIdx.x&1,tile=blockIdx.y,pair=blockIdx.z;
const int s=2*pair+rank,KB=K/128,nblk=KB/S,kb0=s*nblk,nk=2*nblk,row_base=tile*128;
if(tid==0){
for(int i=0;i<ST;i++){mbar_init(full+i,1);mbar_init(empty+i,8);}
mbar_init(ibar,1);
mbar_init(xbar,1);
mbar_init(ibar1,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect(ibar,IB/2);mbar_expect(ibar1,IB/2);
}
__syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if(wg==2){
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if(tid==256){
const uint8_t*wsrc=Wc+((size_t)tile*KB+kb0)*(G*3200);
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
for(int i=0;i<nk;i++){
const int sl=i%ST,h=i&1;
if(i>=ST)mbar_wait(empty+sl,((i/ST)-1)&1);
uint8_t*st=smem+sl*SB;
mbar_expect(full+sl,XB+(h?W1:W0));
bulk_ef(st+XB,wsrc+(size_t)(i>>1)*(G*3200)+(h?W0:0),h?W1:W0,full+sl,wpol);
tma2d(st,&mx,(kb0+(i>>1))*128+64*h,0,full+sl);
}
if(pfs!=nullptr){
const int nt=m-64*rank<64?m-64*rank:64;
const char*sp=reinterpret_cast<const char*>(pfs+(size_t)(64*rank)*N+row_base);
for(int j=0;j<nt;j++)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(sp+(size_t)j*N*4): "memory");
if(rank==0){
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(pfv0+row_base): "memory");
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(pfv1+row_base): "memory");
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(pfv2+row_base): "memory");
asm volatile("cp.async.bulk.prefetch.L2.global [%0], 512;" :: "l"(pfv3+row_base): "memory");
}
}
(void)0;
}else if(MODE==0&&(tid>>5)==9){
"""+_d55+r"""unsigned msk=__ballot_sync(0xffffffffu,lane<ne&&(kk>>7)>=kb0&&(kk>>7)<kb0+nblk);
int cnt=0;
while(msk){
"""+_d56+r"""#pragma unroll
for(int i=0;i<NT/32;i++){
const int n=lane+32*i;
const float xv=n<m?__bfloat162float(xg[(size_t)n*K+kj]):0.f;
fixbuf[cnt*NT+n]=fmaf(xv,wj,-xv*cj);
}
if(lane==0)s_tk[4+cnt]=pj>>13;
cnt++;
}
"""+_d57+r"""asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
const int t=tid&127,warp=t>>5,lane=tid&31,g=lane>>2,tq=lane&3,tl=wg*4+warp;
float d[NV];
#pragma unroll
for(int i=0;i<NV;i++)d[i]=0.f;
uint32_t a0[4][4],a1[4][4];
uint32_t sink=0;
uint2 tg=make_uint2(0,0),th=make_uint2(0,0);
#define BZ_STEP(I, A, AP) do { \
    const int sl = (I) % ST, h = (I) & 1; \
    mbar_wait(full + sl, ((I) / ST) & 1); \
    if ((I) == 0 && t == 0) (void)0; \
    const uint8_t* stg_ = smem + sl * SB; \
    if (MODE != 2) { \
      const uint8_t* wp = stg_ + XB + tl * (h ? 1536 : 1664); \
      if (h == 0) { tg = *(const uint2*)(wp + 1536 + g * 8); th = *(const uint2*)(wp + 1536 + 64 + g * 8); } \
      decode4<MODE>(wp, wp + 1024, tg, th, lane, A, sink); \
      fence_d<NT>(d); \
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
      const uint64_t db = make_desc(su32(stg_)); \
"""+_d58+r"""      if ((I) > 0 && lane == 0) mbar_arrive(empty + ((I) - 1) % ST); \
    } else { __syncwarp(); if (lane == 0) mbar_arrive(empty + sl); } \
  } while (0)
for(int i=0;i+1<nk;i+=2){BZ_STEP(i,a0,a1);BZ_STEP(i+1,a1,a0);}
#undef BZ_STEP
if(MODE!=2){asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");keep4(a0);keep4(a1);fence_d<NT>(d);}
if(MODE==3&&sink==0x9E3779B9u)d[0]+=1.f;
"""+_d59+r"""if((r>>6)==wg&&((r>>4)&3)==warp&&(r&7)==g){
const int hh=(r>>3)&1;
#pragma unroll
"""+_d60+r"""asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(L1B)asm volatile("bar.sync 3, 256;" ::: "memory");
if(wg!=rank&&L1B){
float4*sg=reinterpret_cast<float4*>(smem);
#pragma unroll
for(int j=0;j<NV/4;j++)sg[j*128+t]=make_float4(d[4*j],d[4*j+1],d[4*j+2],d[4*j+3]);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
wg_bar(1+wg);
if(t==0){
const uint32_t dst=mapa(su32(inbox),rank^1),bb=mapa(su32(ibar),rank^1);
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst),"r"(su32(smem)),"r"(IB),"r"(bb): "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
return;
}
{
uint8_t*myin=inbox+wg*(IB/2);
const uint32_t ib=mapa(su32(myin),rank^1),bb=mapa(su32(wg?ibar1:ibar),rank^1);
#define XS_PUSH(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) { \
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" \
                   :: "r"(ib + (jj * 128 + t) * 16), "f"(d[4 * ((OFF) + jj)]), "f"(d[4 * ((OFF) + jj) + 1]), "f"(d[4 * ((OFF) + jj) + 2]), \
                      "f"(d[4 * ((OFF) + jj) + 3]), "r"(bb) : "memory"); }
if(rank==0){XS_PUSH(NV/8)}else{XS_PUSH(0)}
#undef XS_PUSH
asm volatile("{ .reg .pred p; IX_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IX_%=; }"
:: "r"(su32(wg?ibar1:ibar)): "memory");
const float4*ip=reinterpret_cast<const float4*>(myin);
#define XS_ADD(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) { const float4 v = ip[jj * 128 + t]; \
      d[4 * ((OFF) + jj)] += v.x; d[4 * ((OFF) + jj) + 1] += v.y; d[4 * ((OFF) + jj) + 2] += v.z; d[4 * ((OFF) + jj) + 3] += v.w; }
if(rank==0){XS_ADD(0)}else{XS_ADD(NV/8)}
#undef XS_ADD
}
if(S>2){
const int key=tile*2+rank;
int*tick=sy+key;
int*flag=sy+4096+key;
float4*wsp=reinterpret_cast<float4*>(ws)+(size_t)key*(NV/4)*128;
if(t==0)s_tk[0]=atomicAdd(tick,1);
wg_bar(1+wg);
if(s_tk[0]==0){
#pragma unroll
for(int j=0;j<NV/4;j++)__stcg(wsp+j*128+t,make_float4(d[4*j],d[4*j+1],d[4*j+2],d[4*j+3]));
__threadfence();
wg_bar(1+wg);
if(t==0){__threadfence();asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flag),"r"(1): "memory");}
return;
}
if(t==0){
int v;
do{asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(flag): "memory");}while(v==0);
}
wg_bar(1+wg);
#pragma unroll
for(int j=0;j<NV/4;j++){
const float4 v=__ldcg(wsp+j*128+t);
d[4*j]+=v.x;d[4*j+1]+=v.y;d[4*j+2]+=v.z;d[4*j+3]+=v.w;
}
if(t==0){flag[0]=0;tick[0]=0;}
}
wg_bar(1+wg);
const int row0=row_base+64*wg;
if(OUT==1){
uint8_t*T=inbox+wg*(IB/2);
const int r=16*warp+g;
#define XS_STAGE(OFF) _Pragma("unroll") for (int jj = 0; jj < NV / 8; jj++) _Pragma("unroll") for (int b = 0; b < 2; b++) { \
        const int n = 8 * jj + 2 * tq + b; \
        _Pragma("unroll") for (int hh = 0; hh < 2; hh++) { \
          const int rr = r + 8 * hh, ch = (rr >> 3) ^ (n & 7); \
          *reinterpret_cast<__nv_bfloat16*>(T + n * 128 + ch * 16 + (rr & 7) * 2) = __float2bfloat16(d[4 * ((OFF) + jj) + 2 * hh + b]); } }
if(rank==0){XS_STAGE(0)}else{XS_STAGE(NV/8)}
#undef XS_STAGE
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
wg_bar(1+wg);
if(t==0){
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"(&mo),"r"(row0),"r"(64*rank),"r"(su32(T)): "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}else{
__nv_bfloat16*T=reinterpret_cast<__nv_bfloat16*>(inbox);
{
const int r=16*warp+g;
#pragma unroll
for(int j=0;j<NV/4;j++)
#pragma unroll
for(int b=0;b<2;b++){
const int n=8*j+2*tq+b;
T[n*72+r]=__float2bfloat16(d[4*j+b]);
T[n*72+r+8]=__float2bfloat16(d[4*j+2+b]);
}
}
wg_bar(1+wg);
for(int idx=t;idx<NT*8;idx+=128){
const int n=idx>>3,c=idx&7;
if(n<m)*reinterpret_cast<uint4*>(out+(size_t)n*N+row0+c*8)= *reinterpret_cast<const uint4*>(T+n*72+c*8);
}
}
wg_bar(1+wg);
if(t==0)(void)0;
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode=nullptr;
static CUtensorMap make_map(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows,uint32_t box_cols=64){
if(!g_encode){
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_encode,cudaEnableDefault,&q);
TORCH_CHECK(g_encode,"no cuTensorMapEncodeTiled");
}
"""+_d61+r"""template<int NT,int ST,int MODE,int L1B,int OUT>
void launch(const at::Tensor&Wc,const at::Tensor&x,at::Tensor&out,at::Tensor&ws,at::Tensor&sy,const at::Tensor&fptr,
const at::Tensor&fpos,const at::Tensor&fval,int N,int K,int S,at::Tensor&stamps,const float*pfs,
const float*pfv0,const float*pfv1,const float*pfv2,const float*pfv3){
constexpr int SB=(NT*128+8*1664+1023)/1024*1024,IB=64*NT*4;
const int m=x.size(0);
TORCH_CHECK(N%128==0&&(S==2||S==4)&&K%(S*128)==0&&m<=NT&&x.size(1)==K&&K<=8192,"bgz shape");
TORCH_CHECK((N/128)*S<=132&&ws.numel()>=(N/128)*2*(NT/2)*128,"bgz grid");
const int smem=1024+ST*SB+IB+16*ST+16+16+16+4*(4+qczxp::MAXF)+4*qczxp::MAXF*NT+16;
TORCH_CHECK(smem<=227*1024&&(!L1B||ST*SB>=IB),"bgz smem");
TORCH_CHECK(stamps.numel()>=8*2*(N/128)*(S/2),"bgz stamps");
auto kern=bgz_kernel<NT,ST,MODE,L1B,OUT>;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);attr=true;}
CUtensorMap mx=make_map(x.data_ptr(),m,K,NT),mo=make_map(out.data_ptr(),m,N,64);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(2,N/128,S/2);
cfg.blockDim=dim3(384);
cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=2;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,mx,mo,Wc.data_ptr<uint8_t>(),(__nv_bfloat16*)out.data_ptr(),ws.data_ptr<float>(),
sy.data_ptr<int>(),fptr.data_ptr<int>(),fpos.data_ptr<int>(),fval.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(),N,K,m,S,(long long*)stamps.data_ptr<int64_t>(),
pfs,pfv0,pfv1,pfv2,pfv3);
TORCH_CHECK(e==cudaSuccess,"bgz launch: ",cudaGetErrorString(e));
}
}

void q_cz_run(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor ws,at::Tensor sy,at::Tensor fptr,at::Tensor fpos,at::Tensor fval,
int64_t N,int64_t K,int64_t NT,int64_t ST,int64_t S,int64_t MODE,int64_t L1B,at::Tensor stamps,int64_t OUT,
int64_t pfon,at::Tensor pfs,at::Tensor pfv0,at::Tensor pfv1,at::Tensor pfv2,at::Tensor pfv3){
TORCH_CHECK(S==2,"bf16-N XS: S 2 only (both warpgroups would share the S > 2 ticket)");
const float*ps=nullptr;const float*pv[4]={nullptr,nullptr,nullptr,nullptr};
if(pfon){
TORCH_CHECK(pfs.is_cuda()&&pfs.is_contiguous()&&pfs.scalar_type()==at::kFloat&&pfs.dim()==2&&pfs.size(0)==x.size(0)
&&pfs.size(1)==N,"bf16-N pf: stream");
const at::Tensor*vv[4]={&pfv0,&pfv1,&pfv2,&pfv3};
for(int i=0;i<4;i++){
TORCH_CHECK(vv[i]->is_cuda()&&vv[i]->is_contiguous()&&vv[i]->scalar_type()==at::kFloat&&vv[i]->numel()==N,"bf16-N pf: vector");
pv[i]=vv[i]->data_ptr<float>();
}
ps=pfs.data_ptr<float>();
}
#define ZL(nt, st, md, lb, ot) if (NT == nt && ST == st && MODE == md && L1B == lb && OUT == ot) { \
    qczxp::launch<nt, st, md, lb, ot>(Wc, x, out, ws, sy, fptr, fpos, fval, (int)N, (int)K, (int)S, stamps, ps, pv[0], pv[1], pv[2], pv[3]); return; }
ZL(128,6,0,0,1)
#undef ZL
TORCH_CHECK(false,"no bgz config");
}
""")
Q_CZ_SRC = Q_CZ_SRC.replace("@@WG@@", Q__cz_wg(128) + Q__cz_wg(256))
_QCZ_PF = [None]
import os as _bfnxp_os, tempfile as _bfnxp_tmp
_BFN_XP_MAP = _bfnxp_os.path.join(_bfnxp_tmp.gettempdir(), "bfn_xspf_sym_v1.map")
_bfnxp_part = "%s.%d" % (_BFN_XP_MAP, _bfnxp_os.getpid())
with open(_bfnxp_part, "w") as _bfnxp_f:
 _bfnxp_f.write("{ global: PyInit_*; local: *; };\n")
_bfnxp_os.replace(_bfnxp_part, _BFN_XP_MAP)
Q__cz = _bg_load(name="bfa_dl_qcz_v1_efxp", cpp_sources="void q_cz_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor sy, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t S, int64_t MODE, int64_t L1B, at::Tensor stamps, int64_t OUT, int64_t pfon, at::Tensor pfs, at::Tensor pfv0, at::Tensor pfv1, at::Tensor pfv2, at::Tensor pfv3);",
cuda_sources=Q_CZ_SRC, functions=["q_cz_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
extra_ldflags=["-lcuda", "-Wl,--version-script=" + _BFN_XP_MAP], verbose=False)


def Q__cz_zk_pack(W):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
 dev = W.device
 u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
 KB, T = K // 128, N // 16
 e1b = e1.view(N, KB, 128).long()
 cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
 cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
 tab = cnt.topk(8, dim=2).indices
 idx = torch.empty_like(e1b)
 esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
 for r0 in range(0, N, 1024):
  eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
  eq = eb == tb
  found = eq.any(-1)
  near = (eb - tb).abs().argmin(-1)
  idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
  esc[r0:r0 + 1024] = ~found
 e1d = tab.gather(2, idx).view(N, K)
 ud = (s << 15) | (e1d.int() << 8) | lo
 vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
 escv = esc.view(N, K)
 assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
 rows, ks = escv.nonzero(as_tuple=True)
 code = (s << 3) | idx.view(N, K).int()
 lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
 c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
 cb = c[..., 0] | (c[..., 1] << 4)
 tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
 wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
 fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
 return wc, rows, ks, fd


def Q__cz_pack(W):
 N, K = W.shape
 wc, rows, ks, fd = Q__cz_zk_pack(W)
 T, KB, G = N // 16, K // 128, 8
 blk = wc.view(T // G, G, KB, 3200).permute(0, 2, 1, 3)
 h0 = torch.cat([blk[..., 0:1024], blk[..., 2048:2560], blk[..., 3072:3200]], -1).reshape(T // G, KB, G * 1664)
 h1 = torch.cat([blk[..., 1024:2048], blk[..., 2560:3072]], -1).reshape(T // G, KB, G * 1536)
 wcp = torch.cat([h0, h1], -1).contiguous()
 dev = W.device
 T128 = N // 128
 fptr = torch.zeros(T128 + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  order = torch.argsort(rows // 128, stable=True)
  rows, ks, fd = rows[order], ks[order], fd[order]
  fptr[1:] = torch.cumsum(torch.bincount(rows // 128, minlength=T128), 0).int()
  fpos = (((rows % 128) << 13) | ks).int().contiguous()
  fval = fd.contiguous()
  assert int(torch.bincount(rows // 128).max()) <= 8, "more escapes in one 128-row tile than the kernel's MAXF"
 else:
  fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)
 return {"wc": wcp, "fptr": fptr, "fpos": fpos, "fval": fval, "nfix": int(rows.numel()), "N": N, "K": K}




QZS_CFG = {('o', 32): (32, 12, 1), ('qkv_gate', 16): (16, 18, 3), ('qkv_gate', 32): (32, 16, 3)}
QZS_SRC = (r"""
"""+_d34+r"""#define QZS_PRE 4
namespace bfcqzsPk{
__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0,%1,%2,%3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;}
__device__ __forceinline__ uint32_t lopf2(uint32_t a,uint32_t b,uint32_t c){
uint32_t r;asm("lop3.b32 %0,%1,%2,%3,0xF2;" : "=r"(r): "r"(a),"r"(b),"r"(c));return r;}
__device__ __forceinline__ void mbar_init(uint64_t*b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)),"r"(c));}
__device__ __forceinline__ void mbar_expect(uint64_t*b,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(b)),"r"(bytes): "memory");}
__device__ __forceinline__ void mbar_arrive(uint64_t*b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)): "memory");}
__device__ __forceinline__ void mbar_wait(uint64_t*b,int par){
"""+_d51+_d52+r"""__device__ __forceinline__ long long gtime(){long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;}
__device__ __forceinline__ void wgrs8(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs16(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs32(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}

template<int NT>__device__ __forceinline__ void wgr(float*d,const uint32_t*a,uint64_t db){
if constexpr(NT==8)wgrs8(d,a,db);else if constexpr(NT==16)wgrs16(d,a,db);else wgrs32(d,a,db);
"""+_d53+r"""__device__ __forceinline__ void decode4(const uint8_t*lob,const uint8_t*cdb,uint2 tg,uint2 th,int lane,uint32_t(&a)[4][4]){
#pragma unroll
for(int pp=0;pp<2;pp++){
const uint4 lo= *(const uint4*)(lob+pp*512+lane*16);
"""+_d54+r"""a[2*pp+f][0]=prmt(L0,hg,0x5140);a[2*pp+f][2]=prmt(L0,hg,0x7362);
a[2*pp+f][1]=prmt(L1,hh,0x5140);a[2*pp+f][3]=prmt(L1,hh,0x7362);
}
}
}


__device__ __forceinline__ void decode4l(const uint8_t*lob,const uint8_t*cdb,uint2 tg,uint2 th,uint32_t(&a)[4][4]){
const uint4 cw= *(const uint4*)cdb;
#pragma unroll
for(int pp=0;pp<2;pp++){
const uint4 lo= *(const uint4*)(lob+pp*512);
#pragma unroll
for(int f=0;f<2;f++){
const uint32_t L0=f?lo.z:lo.x,L1=f?lo.w:lo.y;
const uint32_t C=pp?(f?cw.w:cw.z):(f?cw.y:cw.x);
const uint32_t ch=C>>16;
const uint32_t mg=prmt(tg.x,tg.y,C&0x7777u),mh=prmt(th.x,th.y,ch&0x7777u);
const uint32_t pg=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,C),ph=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,ch);
const uint32_t hg=lopf2(mg,pg<<1,0x80808080u),hh=lopf2(mh,ph<<1,0x80808080u);
a[2*pp+f][0]=prmt(L0,hg,0x5140);a[2*pp+f][2]=prmt(L0,hg,0x7362);
a[2*pp+f][1]=prmt(L1,hh,0x5140);a[2*pp+f][3]=prmt(L1,hh,0x7362);
}
}
}
__device__ __forceinline__ void mbar_wait_a(uint32_t b,int par){
asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }" :: "r"(b),"r"(par): "memory");}
__device__ __forceinline__ void mbar_arrive_a(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b): "memory");}
constexpr int MAXF=8;
template<int NT,int ST,int CS,int MODE,int RK=0>
__global__ void __launch_bounds__(384,1)zs_kernel(const __grid_constant__ CUtensorMap mx,const __grid_constant__ CUtensorMap mo,
const uint8_t*__restrict__ Wc,const int*__restrict__ fptr,const int*__restrict__ fpos,const float*__restrict__ fval,
const __nv_bfloat16*__restrict__ xg,int N,int K,int m,long long*__restrict__ stamps){
constexpr int G=4,XB=NT*128,W0=G*1664,W1=G*1536,SB=(XB+W0+1023)/1024*1024,NV=NT/2,PB=64*NT*4;
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u);
uint8_t*inbox=smem+ST*SB;
uint8_t*wgx=inbox+(CS>1?(CS-1):1)*PB;
uint64_t*full=reinterpret_cast<uint64_t*>(wgx+(PB>NT*128?PB:NT*128));
uint64_t*empty=full+ST;
uint64_t*ibar=empty+ST;
uint64_t*xbar=ibar+1;
int*s_tk=reinterpret_cast<int*>(xbar+1);
float*fixbuf=reinterpret_cast<float*>(s_tk+4+MAXF);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int tid=threadIdx.x,wg=tid>>7;
const int rank=CS>1?(int)(blockIdx.x%CS):0,tile=blockIdx.y;
long long*stp=stamps+8*(size_t)(blockIdx.y*CS+rank);
if(tid==0)(void)0;
const int KB=K/128,q_=KB/CS,r_=KB-q_*CS;
const int kb0=RK?(rank==0?0:r_+rank*q_):rank*KB/CS,kb1=RK?r_+(rank+1)*q_:(rank+1)*KB/CS;
const int nk=2*(kb1-kb0),row_base=tile*64;
if(tid==0){
for(int i=0;i<ST;i++){mbar_init(full+i,1);mbar_init(empty+i,4);}
mbar_init(ibar,1);
mbar_init(xbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
if(CS>1&&rank==0)mbar_expect(ibar,(CS-1)*PB);
}
__syncthreads();
if(CS>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if(wg==2){
if(tid==256){
const uint8_t*wsrc=Wc+((size_t)tile*KB+kb0)*(G*3200);

static_assert(QZS_PRE<=ST,"qzs: pre-wait stages must fit the ring");
const int pre=nk<QZS_PRE?nk:QZS_PRE;
for(int i=0;i<pre;i++){
const int sl=i,h=i&1;
uint8_t*st=smem+sl*SB;
mbar_expect(full+sl,XB+(h?W1:W0));
bulk(st+XB,wsrc+(size_t)(i>>1)*(G*3200)+(h?W0:0),h?W1:W0,full+sl);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int i=0;i<pre;i++)tma2d(smem+i*SB,&mx,(kb0+(i>>1))*128+64*(i&1),0,full+i);
for(int i=pre;i<nk;i++){
const int sl=i%ST,h=i&1;
if(i>=ST)mbar_wait(empty+sl,((i/ST)-1)&1);
uint8_t*st=smem+sl*SB;
mbar_expect(full+sl,XB+(h?W1:W0));
bulk(st+XB,wsrc+(size_t)(i>>1)*(G*3200)+(h?W0:0),h?W1:W0,full+sl);
tma2d(st,&mx,(kb0+(i>>1))*128+64*h,0,full+sl);
}
(void)0;
}else if(MODE==0&&(tid>>5)==9){
asm volatile("griddepcontrol.wait;" ::: "memory");
"""+_d55+r"""unsigned msk=__ballot_sync(0xffffffffu,lane<ne&&(kk>>7)>=kb0&&(kk>>7)<kb1);
int cnt=0;
while(msk){
"""+_d56+r"""if(lane<NT){
const float xv=lane<m?__bfloat162float(xg[(size_t)lane*K+kj]):0.f;
fixbuf[cnt*NT+lane]=fmaf(xv,wj,-xv*cj);
}
if(lane==0)s_tk[4+cnt]=pj>>13;
cnt++;
}
"""+_d57+r"""asm volatile("griddepcontrol.wait;" ::: "memory");
const int t=tid&127,warp=t>>5,lane=tid&31,g=lane>>2,tq=lane&3,tl=warp;
float d[NV];
#pragma unroll
for(int i=0;i<NV;i++)d[i]=0.f;
uint32_t a0[4][4],a1[4][4];
uint2 tg=make_uint2(0,0),th=make_uint2(0,0);


static_assert(ST%2==0&&ST>=4,"zs3 needs an even ring depth");
const int wgu=__shfl_sync(0xffffffffu,wg,0);
const uint32_t sm0=su32(smem),fb0=su32(full),eb0=su32(empty);
const uint32_t o0=XB+tl*1664+lane*16,o1=XB+tl*1536+lane*16,ot=XB+tl*1664+1536+g*8;
int s0=2*wgu,ph=0,sp= -1;
const int nb=nk>>1;
#define ZS3_HALF(SL, H, A, AP, ARR) do { \
    mbar_wait_a(fb0 + 8 * (SL), ph); \
    const uint8_t* sg = smem + (SL) * SB; \
    if (MODE == 0) { \
      if ((H) == 0) { tg = *(const uint2*)(sg + ot); th = *(const uint2*)(sg + ot + 64); } \
      const uint8_t* wp = sg + ((H) ? o1 : o0); \
      decode4l(wp, wp + 1024, tg, th, A); \
      fence_d<NT>(d); \
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); \
      const uint64_t db = make_desc(sm0 + (SL) * SB); \
"""+_d58+r"""      if ((ARR) >= 0 && lane == 0) mbar_arrive_a(eb0 + 8 * (ARR)); \
    } else { __syncwarp(); if (lane == 0) mbar_arrive_a(eb0 + 8 * (SL)); } \
  } while (0)
for(int b=wgu;b<nb;b+=2){
ZS3_HALF(s0,0,a0,a1,sp);
ZS3_HALF(s0+1,1,a1,a0,s0);
sp=s0+1;
s0+=4;
if(s0>=ST){s0-=ST;ph^=1;}
}
#undef ZS3_HALF
if(MODE==0){asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");keep4(a0);keep4(a1);fence_d<NT>(d);}
if(MODE==0&&sp>=0&&lane==0)mbar_arrive_a(eb0+8*sp);

float4*wx=reinterpret_cast<float4*>(wgx);
if(wg==1){
#pragma unroll
for(int j=0;j<NV/4;j++)wx[j*128+t]=make_float4(d[4*j],d[4*j+1],d[4*j+2],d[4*j+3]);
}
asm volatile("bar.sync 3, 256;" ::: "memory");
if(wg==1)return;
#pragma unroll
for(int j=0;j<NV/4;j++){
const float4 v=wx[j*128+t];
d[4*j]+=v.x;d[4*j+1]+=v.y;d[4*j+2]+=v.z;d[4*j+3]+=v.w;
}
"""+_d59+r"""if(((r>>4)&3)==warp&&(r&7)==g){
const int hh=(r>>3)&1;
#pragma unroll
"""+_d60+r"""if(CS>1){
if(rank!=0){
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
const uint32_t ib=mapa(su32(inbox+(rank-1)*PB),0),bb=mapa(su32(ibar),0);
#pragma unroll
for(int j=0;j<NV/4;j++)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ib+(j*128+t)*16),"f"(d[4*j]),"f"(d[4*j+1]),"f"(d[4*j+2]),"f"(d[4*j+3]),"r"(bb): "memory");
return;
}
asm volatile("{ .reg .pred p; IW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra IW_%=; }"
:: "r"(su32(ibar)): "memory");
if(t==0)(void)0;
for(int r2=0;r2<CS-1;r2++){
const float4*ip=reinterpret_cast<const float4*>(inbox+r2*PB);
#pragma unroll
for(int j=0;j<NV/4;j++){
const float4 v=ip[j*128+t];
d[4*j]+=v.x;d[4*j+1]+=v.y;d[4*j+2]+=v.z;d[4*j+3]+=v.w;
}
}
}

wg_bar(1);
uint8_t*T=wgx;
{
const int r=16*warp+g;
#pragma unroll
for(int j=0;j<NV/4;j++)
#pragma unroll
for(int b=0;b<2;b++){
const int n=8*j+2*tq+b;
#pragma unroll
for(int hh=0;hh<2;hh++){
const int rr=r+8*hh,ch=(rr>>3)^(n&7);
*reinterpret_cast<__nv_bfloat16*>(T+n*128+ch*16+(rr&7)*2)=__float2bfloat16(d[4*j+2*hh+b]);
}
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
wg_bar(1);
if(t==0){
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" :: "l"(&mo),"r"(row_base),"r"(0),"r"(su32(T)): "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
(void)0;
}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode=nullptr;
static CUtensorMap make_map(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows,uint32_t box_cols){
if(!g_encode){
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_encode,cudaEnableDefault,&q);
TORCH_CHECK(g_encode,"no cuTensorMapEncodeTiled");
}
"""+_d61+r"""template<int NT,int ST,int CS,int MODE,int RK=(CS==3?1:0)>
void launch(const at::Tensor&Wc,const at::Tensor&x,at::Tensor&out,const at::Tensor&fptr,const at::Tensor&fpos,
const at::Tensor&fval,int N,int K,at::Tensor&stamps){
constexpr int SB=(NT*128+4*1664+1023)/1024*1024,PB=64*NT*4;
const int m=x.size(0);
TORCH_CHECK(N%64==0&&K%128==0&&(K/128)>=2*CS&&m<=NT&&x.size(1)==K&&K<=8192,"zs shape");
TORCH_CHECK((N/64)*CS<=132,"zs grid");
const int smem=1024+ST*SB+(CS>1?CS-1:1)*PB+(PB>NT*128?PB:NT*128)+16*ST+16+16+4*(4+bfcqzsPk::MAXF)+4*bfcqzsPk::MAXF*NT+16;
TORCH_CHECK(smem<=227*1024,"zs smem");
TORCH_CHECK(stamps.numel()>=8*(N/64)*CS,"zs stamps");
auto kern=zs_kernel<NT,ST,CS,MODE,RK>;
static bool attr=false;
if(!attr){
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
if(CS>1)cudaFuncSetAttribute(kern,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
attr=true;
}
CUtensorMap mx=make_map(x.data_ptr(),m,K,NT,64),mo=make_map(out.data_ptr(),m,N,NT,64);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(CS,N/64,1);
cfg.blockDim=dim3(384);
cfg.dynamicSmemBytes=smem;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=CS;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=(CS>1)?at:at+1;cfg.numAttrs=(CS>1)?2:1;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,mx,mo,(const uint8_t*)Wc.data_ptr<uint8_t>(),(const int*)fptr.data_ptr<int>(),
(const int*)fpos.data_ptr<int>(),(const float*)fval.data_ptr<float>(),
(const __nv_bfloat16*)x.data_ptr(),N,K,m,(long long*)stamps.data_ptr<int64_t>());
TORCH_CHECK(e==cudaSuccess,"zs launch: ",cudaGetErrorString(e));
}
}

void qzs_run(at::Tensor Wc,at::Tensor x,at::Tensor out,at::Tensor fptr,at::Tensor fpos,at::Tensor fval,int64_t N,int64_t K,
int64_t NT,int64_t ST,int64_t CS,int64_t MODE,at::Tensor stamps){
#define ZL(nt, st, cs, md) if (NT == nt && ST == st && CS == cs && MODE == md) { bfcqzsPk::launch<nt, st, cs, md>(Wc, x, out, fptr, fpos, fval, (int)N, (int)K, stamps); return; }
ZL(16,18,3,0)ZL(32,12,1,0)ZL(32,16,3,0)
#undef ZL
TORCH_CHECK(false,"no zs config");
}
""")
import os as _bfczrk_os, tempfile as _bfczrk_tmp
_BFC_ZRK_MAP = _bfczrk_os.path.join(_bfczrk_tmp.gettempdir(), "bfc_zrk_sym_v1.map")
_bfczrk_part = "%s.%d" % (_BFC_ZRK_MAP, _bfczrk_os.getpid())
with open(_bfczrk_part, "w") as _bfczrk_f:
 _bfczrk_f.write("{ global: PyInit_*; local: *; };\n")
_bfczrk_os.replace(_bfczrk_part, _BFC_ZRK_MAP)
QZS__ext = _bg_load(name="bfc_dl_qzs_dcfcff19ddk", cpp_sources="void qzs_run(at::Tensor Wc, at::Tensor x, at::Tensor out, at::Tensor fptr, at::Tensor fpos, at::Tensor fval, int64_t N, int64_t K, int64_t NT, int64_t ST, int64_t CS, int64_t MODE, at::Tensor stamps);",
cuda_sources=QZS_SRC, functions=["qzs_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
extra_ldflags=["-lcuda", "-Wl,--version-script=" + _BFC_ZRK_MAP], verbose=False)


def QZS__zk_pack(W):
 N, K = W.shape
 assert W.dtype == torch.bfloat16 and N % 16 == 0 and K % 128 == 0
 dev = W.device
 u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 lo, e1, s = u & 0xFF, (u >> 8) & 0x7F, u >> 15
 KB, T = K // 128, N // 16
 e1b = e1.view(N, KB, 128).long()
 cnt = torch.zeros(N, KB, 128, dtype=torch.int32, device=dev)
 cnt.scatter_add_(2, e1b, torch.ones_like(e1b, dtype=torch.int32))
 tab = cnt.topk(8, dim=2).indices
 idx = torch.empty_like(e1b)
 esc = torch.empty(N, KB, 128, dtype=torch.bool, device=dev)
 for r0 in range(0, N, 1024):
  eb, tb = e1b[r0:r0 + 1024].unsqueeze(-1), tab[r0:r0 + 1024].unsqueeze(-2)
  eq = eb == tb
  found = eq.any(-1)
  near = (eb - tb).abs().argmin(-1)
  idx[r0:r0 + 1024] = torch.where(found, eq.int().argmax(-1), near)
  esc[r0:r0 + 1024] = ~found
 e1d = tab.gather(2, idx).view(N, K)
 ud = (s << 15) | (e1d.int() << 8) | lo
 vd = (ud - (ud >= 32768).int() * 65536).to(torch.int16).view(torch.bfloat16)
 escv = esc.view(N, K)
 assert torch.equal(vd[~escv], W[~escv]), "table decode not exact"
 rows, ks = escv.nonzero(as_tuple=True)
 code = (s << 3) | idx.view(N, K).int()
 lo8 = lo.view(T, 2, 8, KB, 4, 2, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).reshape(T, KB, 2048)
 c = code.view(T, 2, 8, KB, 2, 2, 2, 2, 4, 2).permute(0, 3, 4, 2, 8, 5, 6, 1, 7, 9).reshape(T, KB, 1024, 2)
 cb = c[..., 0] | (c[..., 1] << 4)
 tabb = tab.view(T, 2, 8, KB, 8).permute(0, 3, 1, 2, 4).reshape(T, KB, 128).int()
 wc = torch.cat([lo8, cb, tabb], -1).to(torch.uint8).contiguous()
 fd = torch.stack([W[rows, ks].float(), vd[rows, ks].float()], 1).contiguous()
 return wc, rows, ks, fd


def QZS__pack(W, G=4):
 N, K = W.shape
 wc, rows, ks, fd = QZS__zk_pack(W)
 T, KB, RT = N // 16, K // 128, 16 * G
 blk = wc.view(T // G, G, KB, 3200).permute(0, 2, 1, 3)
 h0 = torch.cat([blk[..., 0:1024], blk[..., 2048:2560], blk[..., 3072:3200]], -1).reshape(T // G, KB, G * 1664)
 h1 = torch.cat([blk[..., 1024:2048], blk[..., 2560:3072]], -1).reshape(T // G, KB, G * 1536)
 wcp = torch.cat([h0, h1], -1).contiguous()
 dev = W.device
 NTL = N // RT
 fptr = torch.zeros(NTL + 1, dtype=torch.int32, device=dev)
 if rows.numel():
  order = torch.argsort(rows // RT, stable=True)
  rows, ks, fd = rows[order], ks[order], fd[order]
  fptr[1:] = torch.cumsum(torch.bincount(rows // RT, minlength=NTL), 0).int()
  fpos = (((rows % RT) << 13) | ks).int().contiguous()
  fval = fd.contiguous()
  assert int(torch.bincount(rows // RT).max()) <= 8, "more escapes in one tile than the kernel's MAXF"
 else:
  fpos = torch.zeros(1, dtype=torch.int32, device=dev); fval = torch.zeros(2, dtype=torch.float32, device=dev)
 return {"wc": wcp, "fptr": fptr, "fpos": fpos, "fval": fval, "nfix": int(rows.numel()), "N": N, "K": K}


def QZS_late(state):
 p = state["proj"]
 p["qzs"] = {}
 for layer in sorted({l for l, _m in QZS_CFG}):
  try:
   p["qzs"][layer] = QZS__pack(p[layer].contiguous())
  except AssertionError:
   pass
 p["qzs_st"] = torch.zeros(8 * 264, dtype=torch.int64, device=p["cnt"].device)
 if "proj_side" in state:
  state["proj_side"]["qzs"], state["proj_side"]["qzs_st"] = p["qzs"], p["qzs_st"]
 torch.cuda.empty_cache()


Q_ZR7_CFG = {('unpooler', 16): (4, 2, 4, 1, 1, 0, 1, 0, 1, 0, 0, 1), ('pooler', 16): (2, 4, 4, 1, 1, 1, 1, 0, 1, 0, 0, 1), ('qkv_gate', 16): (4, 2, 4, 3, 1, 0, 1, 0, 1, 0, 1, 1), ('pooler', 32): (2, 4, 3, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('qkv_gate', 8): (4, 2, 4, 3, 1, 0, 1, 1, 1, 0, 1, 1), ('unpooler', 32): (4, 2, 4, 1, 1, 1, 1, 1, 1, 0, 0, 1), ('qkv_gate', 32): (4, 2, 4, 3, 1, 1, 1, 1, 1, 1, 1, 1), ('pooler', 8): (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('qkv_gate', 1): (4, 2, 4, 3, 1, 0, 1, 1, 1, 0, 1, 1), ('pooler', 1): (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1), ('unpooler', 8): (1, 8, 2, 2, 1, 0, 1, 1, 1, 1, 1, 1), ('o', 8): (4, 2, 4, 1, 1, 0, 1, 1, 1, 0, 0, 1), ('o', 16): (4, 2, 6, 1, 1, 0, 1, 1, 1, 0, 0, 1), ('o', 32): (4, 2, 4, 1, 1, 1, 1, 1, 1, 0, 0, 1)}
Q_ZR2_CFG = {("qkv_gate", 1): (1, 1, 1, 2, 2)}

Q_RTP_CFG = [(32, 4, 16), (64, 6, 16), (128, 5, 16), (128, 6, 8)]


def Q_prepare(weights, state):
 r = weights["router"]
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)


 _R4 = torch.stack([hi[0::2], lo[0::2], hi[1::2], lo[1::2]], 1).contiguous()
 state["q_prt_w"] = _R4.view(128, 4, 16, 4, 4, 32).permute(0, 2, 3, 4, 1, 5).contiguous().view(torch.uint8).view(-1)




 _H = torch.stack([hi, lo], 0).contiguous().view(2, 16, 2, 8, 8, 8, 4, 4, 8)
 state["q_rq_w"] = _H.permute(1, 4, 5, 6, 2, 0, 3, 7, 8).contiguous().view(-1)

 _H1 = torch.stack([hi, lo], 0).contiguous().view(2, 32, 1, 8, 8, 8, 4, 4, 8)
 state["q_rq_w1"] = _H1.permute(1, 4, 5, 6, 2, 0, 3, 7, 8).contiguous().view(-1)
 state["q_zr7"] = {layer: Q__zrow_pack(weights[layer].contiguous()) for layer in sorted({l for l, _ in Q_ZR7_CFG})}
 state["q_zr7sb"] = {key: Q__zrow_pack_sb(weights[key[0]].contiguous(), key[1]) for key in sorted({(l, c[8]) for (l, _m), c in Q_ZR7_CFG.items() if c[8] > 1})}
 state["q_zr7pk"] = {}
 for (layer, _m), c in Q_ZR7_CFG.items():
  if c[5] and (layer, c[0], c[8]) not in state["q_zr7pk"]:
   P = state["q_zr7"][layer] if c[8] == 1 else state["q_zr7sb"][(layer, c[8])]
   T = P["N"] // 16
   state["q_zr7pk"][(layer, c[0], c[8])] = P["wc"].view(T // c[0], c[0], P["wc"].shape[1], -1).permute(0, 2, 1, 3).contiguous()
 if ("unpooler", 8) in Q_ZR7_CFG:
  Pu = state["q_zr7"]["unpooler"]
  state["q_zr7s"] = {"unpooler": dict(Pu, wc=Pu["wc"][:64].contiguous(), tptr=Pu["tptr"][:65].contiguous(), N=1024)}
 wu = weights["unpooler"]
 if QCZ and tuple(wu.shape) == (8192, 4096) and wu.dtype == torch.bfloat16:
  try:
   state["q_cz_up"] = Q__cz_pack(wu.contiguous())
   state["q_cz_ws"] = torch.zeros(64 * 2 * 64 * 128, dtype=torch.float32, device=wu.device)
   state["q_cz_sy"] = torch.zeros(8192, dtype=torch.int32, device=wu.device)
   state["q_cz_st"] = torch.zeros(8 * 264, dtype=torch.int64, device=wu.device)
  except AssertionError:
   state.pop("q_cz_up", None)


def Q_pooler_router(x, m, state):
 zc7 = Q_ZR7_CFG[("pooler", m if m in (16, 32) else (16 if m <= 16 else 32))]
 P = state["q_zr7"]["pooler"] if zc7[8] == 1 else state["q_zr7sb"][("pooler", zc7[8])]
 if not x.is_contiguous() or x.data_ptr() % 16:
  x = x.clone(memory_format=torch.contiguous_format)
 out = torch.empty((m, P["N"]), dtype=torch.bfloat16, device=x.device)
 lg = torch.empty((m, 256), dtype=torch.float32, device=x.device)
 wc = state["q_zr7pk"][("pooler", zc7[0], zc7[8])] if zc7[5] else P["wc"]
 Q__zrow.q_zrow4r(wc, x, out, P["tptr"], P["tpos"], P["tval"], state["q_prt_w"], lg, P["N"], P["K"], m,
zc7[0], zc7[1], zc7[2], zc7[7], zc7[8])
 return out, lg



def ER_prepare(weights, state):
 r = weights["router"]
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 _HLe = torch.stack([hi, lo], 0).view(2, 8, 4, 8, 16, 2, 16, 2, 4, 2)
 state["q_er_w"] = _HLe.permute(1, 4, 5, 2, 6, 3, 8, 0, 7, 9).contiguous().view(torch.uint8).view(-1)
 _dv = hi.device
 _zi = lambda n, dt: torch.zeros(n, dtype=dt, device=_dv)
 state["q_er"] = {"pcnt": _zi(1, torch.int64), "tflag": _zi(1, torch.int32), "rsync": _zi(1, torch.int32),
"scnt": _zi(1, torch.int64), "icnt": _zi(1, torch.int32), "rp": _zi(16 * 32 * 256, torch.float32),
"ss": _zi(128 * 32, torch.float32), "p8": _zi(32 * 512, torch.float32), "inv": _zi(32, torch.float32),
"tw": _zi(32 * 8, torch.float32), "ti": _zi(32 * 8, torch.int32), "lids": _zi(32 * 8, torch.int32),
"stamps": _zi(1, torch.int64), "rst": _zi(1, torch.int64), "rt64": _zi(256, torch.int64),
"sms": torch.cuda.get_device_properties(_dv).multi_processor_count}


def Q_pooler_router_er(x, m, state, moe, rt, lsp, nrm, erf=0, write_y=True, zws=True, rt64=False):
 E = state["q_er"]
 zc7 = Q_ZR7_CFG[("pooler", m if m in (16, 32) else (16 if m <= 16 else 32))]
 P = state["q_zr7"]["pooler"] if zc7[8] == 1 else state["q_zr7sb"][("pooler", zc7[8])]
 if not x.is_contiguous() or x.data_ptr() % 16:
  x = x.clone(memory_format=torch.contiguous_format)
 out = torch.empty((m, P["N"]), dtype=torch.bfloat16, device=x.device)
 wc = state["q_zr7pk"][("pooler", zc7[0], zc7[8])] if zc7[5] else P["wc"]
 er = [state["q_er_w"], E["rp"], E["pcnt"], E["tflag"], E["ss"], E["p8"], E["scnt"], E["icnt"], E["inv"], moe["b_xg"], nrm,
moe["b_tok_slot"], E["stamps"], E["rst"], E["rsync"], rt.expert_bias, lsp, E["tw"], E["ti"], E["lids"], moe["b_slot_tok"],
moe["b_slot_w"], moe["b_meta"], moe["b_ws"]] + ([E["rt64"]] if rt64 else [])
 fs = [RMS_EPS, rt.router_output_multiplier, rt.route_scale, rt.router_score_division_eps]
 sms = E["sms"]
 r = Q__zrow.q_zrow4e(wc, x, out, P["tptr"], P["tpos"], P["tval"], P["N"], P["K"], m, zc7[0], zc7[1], zc7[2], zc7[7], zc7[8],
er, fs, [erf, 0, 1, 2 * sms, 3 * sms, 0, 1 if write_y else 0, 1 if zws else 0, 0])
 if r == -1:
  return None
 return (out, E["ss"][:128 * m].view(128, m), E["tw"][:8 * m].view(m, 8), E["ti"][:8 * m].view(m, 8), E["lids"][:8 * m].view(m, 8))




# ======================= BEGIN vjeux okc-2026 f35a41e muse_decode_layer.py (sk2 parts; Apache-2.0; changes listed in the license block at the top of this file) =======================
bfp_CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3): "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d): "r"(a),"r"(b),"r"(sel));
return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a,uint32_t b,uint32_t c){

uint32_t d;
asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d): "r"(a),"r"(b),"r"(c));
return d;
}




__device__ __forceinline__ void decode8(uint32_t lw0,uint32_t lw1,uint32_t nw,uint32_t base4,uint32_t*r){
uint32_t ha=lop3_sel(nw&0x07070707u,nw<<4,0x80808080u)+base4;
uint32_t hb=lop3_sel((nw>>4)&0x07070707u,nw,0x80808080u)+base4;
r[0]=prmt(lw0,ha,0x5140);
r[1]=prmt(lw0,ha,0x7362);
r[2]=prmt(lw1,hb,0x5140);
r[3]=prmt(lw1,hb,0x7362);
}

template<typename T>__device__ __forceinline__ T cvt_out(float v);
template<>__device__ __forceinline__ float cvt_out<float>(float v){return v;}
template<>__device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v){return __float2bfloat16_rn(v);}








@@MBAR@@


__device__ __noinline__ void okc_spin_trap(){asm volatile("trap;");}
__device__ __forceinline__ void okc_spin_ge(const int*p,int target,int ns){
for(unsigned it=0;;++it){
if(*((volatile const int*)p)-target>=0)return;
if(ns>0)__nanosleep(ns);
if(it>=(1u<<24))okc_spin_trap();
}
}
@@BODY@@
"""

bfp_MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar,int count){
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar),"r"(count): "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar,uint32_t parity){
uint32_t ok;
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar),"r"(parity): "memory");
return ok!=0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar,uint32_t parity){
while(!mbar_test(bar,parity)){}
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar,uint32_t parity){
uint32_t ok=0;
do{
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok): "r"(bar),"r"(parity),"r"(0x989680u): "memory");
}while(!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar){
asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar): "memory");
}
__device__ __forceinline__ void named_bar(int id,int n){
asm volatile("bar.sync %0, %1;" :: "r"(id),"r"(n): "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar,uint32_t bytes){
asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar),"r"(bytes): "memory");
}
// L2 policies (v86y = v86r + bf16_proj v131's hints): weight streams are read once per call -> evict_first; x tiles
// are re-read by every CTA -> evict_last
__device__ __forceinline__ uint64_t l2_pol_ef(){
uint64_t p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));return p;
}
__device__ __forceinline__ uint64_t l2_pol_el(){
uint64_t p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst,const void*src,uint32_t bytes,uint32_t bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(l2_pol_ef()): "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar,uint32_t parity){
uint32_t ok=0;
do{
asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
" selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok): "r"(bar),"r"(parity): "memory");
}while(!ok);
}

"""

bfp_MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,uint64_t pol){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
:: "r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"l"(pol): "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1){
tma_load_2d_pol(dst,map,bar,c0,c1,l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1){
tma_load_2d_pol(dst,map,bar,c0,c1,l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst,const CUtensorMap*map,uint32_t bar,int c0,int c1,int c2){
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
:: "r"(dst),"l"(map),"r"(bar),"r"(c0),"r"(c1),"r"(c2),"l"(l2_pol_el()): "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode(){
static PFN_cuTensorMapEncodeTiled_v12000 fn=nullptr;
if(!fn){
cudaDriverEntryPointQueryResult q;
void*p=nullptr;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",&p,cudaEnableDefault,&q);
TORCH_CHECK(p!=nullptr,"cuTensorMapEncodeTiled not found");
fn=reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}
return fn;
}


static CUtensorMap make_map_x3d(const void*ptr,uint64_t m,uint64_t k,uint32_t box_rows,uint32_t units){
CUtensorMap mp;
cuuint64_t dims[3]={64,m,k/64};
cuuint64_t strides[2]={k*2,128};
cuuint32_t box[3]={64,box_rows,units};
cuuint32_t estr[3]={1,1,1};
CUresult r=get_encode()(&mp,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,estr,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled (3d) failed: ",(int)r);
return mp;
}

static CUtensorMap make_map_2d(const void*ptr,uint64_t rows,uint64_t cols,uint32_t box_rows){
CUtensorMap m;
cuuint64_t dims[2]={cols,rows};
cuuint64_t strides[1]={cols*2};
cuuint32_t box[2]={64,box_rows};
cuuint32_t estr[2]={1,1};
CUresult r=get_encode()(&m,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,estr,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"cuTensorMapEncodeTiled failed: ",(int)r);
return m;
}

"""

bfp_SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))


static int g_sk2_pdl=0;
void sk2_set_pdl(int64_t n){g_sk2_pdl=(int)n;}
#define SK2_DIAG 0





template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,bool COMP,bool HL,int NACC,int CL,typename OutT,
bool PK,bool FUSE>
__global__ void __launch_bounds__((NWR*WSK+1+(COMP?(NSTAGE>=4?4:NSTAGE):1))*32,1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap,const uint8_t*__restrict__ Ws,
const __nv_bfloat16*__restrict__ x,OutT*__restrict__ out,
const int2*__restrict__ ptab,int pmax,uint32_t base4,int M,int N,int K,int dg,
unsigned long long*__restrict__ dbg,const uint8_t*__restrict__ Wsr,float*__restrict__ outr,
float*__restrict__ part,int*__restrict__ rcnt,int pdl,const uint8_t*__restrict__ rbase){
const int dgv=SK2_DIAG?dg:0;
auto gtime=[](){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;};
const unsigned other_cta=CL>1?1u:gridDim.x/2;
const bool trace=(dgv&32)&&dbg!=nullptr&&(blockIdx.x==0||blockIdx.x==other_cta);
unsigned long long*tr=trace?dbg+(blockIdx.x==0?0:4096):nullptr;
const unsigned long long t_start=(dgv&32)?gtime():0ull;
if(trace&&threadIdx.x==0)tr[0]=t_start;
constexpr int NW=NWR*WSK;
constexpr int NC=NW*32;
constexpr int R=NWR*NT*8;
constexpr int UPS=WSK*UPW;
constexpr int TU=COMP?768:(HL?2048:1024);
constexpr int WBY=NW*UPW*NT*TU;
constexpr int XT=TOKR*128;
constexpr int XBY=UPS*XT;
constexpr int SST=((XBY+WBY)+1023)& ~1023;

constexpr int TOKS=16*MT;
constexpr int RP=R+((40-(R%32))%32);
constexpr int CP=R+1;
extern __shared__ __align__(1024)unsigned char smem_raw[];
const uint32_t sraw=(uint32_t)__cvta_generic_to_shared(smem_raw);
const uint32_t sbase=(sraw+1023u)& ~1023u;
unsigned char*gbase=smem_raw+(sbase-sraw);
const uint32_t bars=sbase+NSTAGE*SST;
const uint32_t full0=bars,empty0=bars+8*NSTAGE,pbar=bars+16*NSTAGE,cbar=pbar+8,qbar=pbar+16;

constexpr int NESC=COMP?(NSTAGE>=4?4:NSTAGE):1;
static_assert(NESC<=NSTAGE,"sk2: escape warps need NESC <= NSTAGE");
float*corr=reinterpret_cast<float*>(gbase+NSTAGE*SST+16*NSTAGE+32);
constexpr int CSZ=(TOKS*CP+3)& ~3;
float*peer=corr+NESC*CSZ;
int2*ptab_s=reinterpret_cast<int2*>(peer+(CL>1?(CL-1)*WSK*TOKS*RP:0));
const uint32_t zrow=(uint32_t)__cvta_generic_to_shared(ptab_s+pmax);



const int Mb=PK?M:TOKR;
const uint32_t XU=(uint32_t)Mb*128u;
const uint32_t XBYr=UPS*XU;
float*red=reinterpret_cast<float*>(gbase);

const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;

const int cta=blockIdx.x/CL,crank=CL>1?(int)(blockIdx.x%CL):0;
const int tst=K/(UPS*64);
const int gs0=(crank*tst)/CL;
const int nst=((crank+1)*tst)/CL-gs0;

const uint8_t*wsrc=Ws+(size_t)cta*WBY;
const size_t wstride=(size_t)(gridDim.x/CL)*WBY;



constexpr int NSTR=FUSE?4:0;
constexpr int WBYR=NW*2048;
static_assert(!FUSE||(COMP&&CL==1&&UPW==1&&UPS==8&&WBYR<=WBY),"sk2 fused: pooler-like config only");
const int rt=cta>>2,rq=cta&3;
const uint8_t*wsr=FUSE?Wsr+(size_t)rt*WBYR:nullptr;
const int nstt=nst+NSTR;

const int P=(CL==1&&pdl>0)?min(pdl,min(NSTAGE,nst)):1;

if(tid==0){




asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap): "memory");
mbar_init(full0,1);
if constexpr(CL==1)
for(int i=1;i<P;++i)mbar_init(full0+8*i,1);
if constexpr(CL>1){
mbar_init(empty0,NW+(COMP?NESC:0));
for(int i=1;i<NSTAGE;++i){mbar_init(full0+8*i,1);mbar_init(empty0+8*i,NW+(COMP?NESC:0));}
mbar_init(pbar,1);
mbar_init(cbar,32*NESC);
mbar_init(qbar,1);
if(crank==0)mbar_expect_tx(qbar,(CL-1)*NC*MT*NT*16);
}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");


for(int st=0;st<P;++st){
mbar_expect_tx(full0+8*st,((dgv&4)?0:XBYr)+WBY);
bulk_g2s(sbase+st*SST+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*st);
}
if(pdl)asm volatile("griddepcontrol.wait;" ::: "memory");
if(!(dgv&4))
for(int st=0;st<P;++st)tma_load_3d(sbase+st*SST,&xmap,full0+8*st,0,0,(gs0+st)*UPS);
if(COMP){
if constexpr(CL==1){
mbar_init(pbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
mbar_expect_tx(pbar,pmax*8);
bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s),ptab+(size_t)cta*pmax,pmax*8,pbar);
}
if constexpr(CL==1){
mbar_init(empty0,NW+(COMP?NESC:0));
for(int i=1;i<NSTAGE;++i){
if(i>=P)mbar_init(full0+8*i,1);
mbar_init(empty0+8*i,NW+(COMP?NESC:0));
}
if(!COMP)mbar_init(pbar,1);
mbar_init(cbar,32*NESC);
mbar_init(qbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
}
if(tid>=32&&tid<64)reinterpret_cast<uint32_t*>(ptab_s+pmax)[tid-32]=0u;


__syncthreads();
if(pdl)asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr(CL>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

if(warp==NW){

if(lane==0){
for(int st=P;st<nstt;++st){
const int slot=st%NSTAGE;
if(st>=NSTAGE)SK2_WAIT(empty0+8*slot,((st/NSTAGE)-1)&1);
if(trace)tr[16+3*st]=gtime();
const uint32_t s0=sbase+slot*SST;
if(!FUSE||st<nst){
mbar_expect_tx(full0+8*slot,((dgv&4)?0:XBYr)+WBY);
bulk_g2s(s0+XBY,wsrc+(size_t)(gs0+st)*wstride,WBY,full0+8*slot);
if(!(dgv&4))tma_load_3d(s0,&xmap,full0+8*slot,0,0,(gs0+st)*UPS);
}else{
const int gsr=rq*NSTR+(st-nst);
mbar_expect_tx(full0+8*slot,XBYr+WBYR);
bulk_g2s(s0+XBY,wsr+(size_t)gsr*(32*WBYR),WBYR,full0+8*slot);
tma_load_3d(s0,&xmap,full0+8*slot,0,0,gsr*UPS);
}
}
}
__syncwarp();
if constexpr(CL>1)asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
return;
}
if(warp>=NW+1){



const int ew=warp-(NW+1);
if(COMP){
float*cr=corr+ew*CSZ;
for(int i=lane;i<TOKS*CP;i+=32)cr[i]=0.f;
mbar_wait_sleep(pbar,0);
const int cnt=ptab_s[0].x;
constexpr int KST=UPS*64;
int pe=1;
for(int st=0;st<nstt;++st){
const int slot=st%NSTAGE;
if(FUSE&&st>=nst){
SK2_WAIT(full0+8*slot,(st/NSTAGE)&1);
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
continue;
}
const int kbeg=(gs0+st)*KST,kend=kbeg+KST;




SK2_WAIT(full0+8*slot,(st/NSTAGE)&1);
if((st%NESC)!=ew){
while(pe<=cnt&&(ptab_s[pe].x&0xFFFF)<kend)++pe;
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
continue;
}
const unsigned char*xs=gbase+slot*SST;
while(pe<=cnt){
const int2 e=ptab_s[pe];
const int kk=e.x&0xFFFF;
if(kk>=kend)break;
if(lane<M&&kk>=kbeg){
const int kl=kk-kbeg,u=kl>>6,kc=kl&63;
const __nv_bfloat16 v= *reinterpret_cast<const __nv_bfloat16*>(
xs+u*XU+lane*128+(((kc>>3)^((u*Mb+lane)&7))<<4)+(kc&7)*2);
cr[lane*CP+(e.x>>16)]+=__int_as_float(e.y)*__bfloat162float(v);
}
++pe;
}
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
}
}
mbar_arrive(cbar);
__syncwarp();
if constexpr(CL>1)asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
return;
}


const int wr=warp/WSK,wk=warp%WSK;
const int g=lane>>2,t4=lane&3;
uint32_t b4r[NT];
#pragma unroll
for(int nt=0;nt<NT;++nt)
b4r[nt]=rbase?(uint32_t)__ldg(rbase+(size_t)cta*R+(wr*NT+nt)*8+g)*0x01010101u:base4;
const int q=lane>>3;
const int chi=q>>1;
int trow[MT];
#pragma unroll
for(int mt=0;mt<MT;++mt)trow[mt]=TOKR>=16?mt*16+(lane&7)+8*(q&1):(lane&7);
float acc[NACC][MT][NT][4];
#pragma unroll
for(int c=0;c<NACC;++c)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt)acc[c][mt][nt][0]=acc[c][mt][nt][1]=acc[c][mt][nt][2]=acc[c][mt][nt][3]=0.f;

for(int st=0;st<nst;++st){
const int slot=st%NSTAGE;
mbar_wait(full0+8*slot,(st/NSTAGE)&1);
if(trace&&warp==0&&lane==0)tr[16+3*st+1]=gtime();
const uint32_t s0=sbase+slot*SST;
if(dgv&2){__syncwarp();if(lane==0)mbar_arrive(empty0+8*slot);continue;}
#pragma unroll
for(int uu=0;uu<UPW;++uu){
const int ui=wk*UPW+uu;
const uint32_t xt=s0+ui*XU;
const uint32_t wb=s0+XBY+(warp*UPW+uu)*NT*TU;

uint4 lw[NT];
uint2 cw[NT];
uint32_t b[NT][8];
uint32_t bl[HL?NT:1][8];
#pragma unroll
for(int nt=0;nt<NT;++nt){
if constexpr(COMP){
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x),"=r"(lw[nt].y),"=r"(lw[nt].z),"=r"(lw[nt].w): "r"(wb+nt*TU+lane*16));
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x),"=r"(cw[nt].y): "r"(wb+nt*TU+512+lane*8));
}else{
const uint32_t a0=wb+nt*TU+lane*32;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]),"=r"(b[nt][1]),"=r"(b[nt][2]),"=r"(b[nt][3]): "r"(a0));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]),"=r"(b[nt][5]),"=r"(b[nt][6]),"=r"(b[nt][7]): "r"(a0+16));
if constexpr(HL){
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]),"=r"(bl[nt][1]),"=r"(bl[nt][2]),"=r"(bl[nt][3]): "r"(a0+1024));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]),"=r"(bl[nt][5]),"=r"(bl[nt][6]),"=r"(bl[nt][7]): "r"(a0+1040));
}
}
}
uint32_t a[4][MT][4];
if(dgv&16){
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)a[j][mt][0]=a[j][mt][1]=a[j][mt][2]=a[j][mt][3]=0x3f803f80u;
}else{
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)
ldsm_x4((PK&&trow[mt]>=M)?zrow
:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),
a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3]);
}

if(UPW==1&&uu==0){
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
}

if constexpr(COMP){
#pragma unroll
for(int nt=0;nt<NT;++nt){
decode8(lw[nt].x,lw[nt].y,cw[nt].x,b4r[nt],&b[nt][0]);
decode8(lw[nt].z,lw[nt].w,cw[nt].y,b4r[nt],&b[nt][4]);
}
}

if(dgv&8){
const int nh=0;
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int nt=0;nt<NT;++nt){
if(j<nh)mma_bf16(acc[j%NACC][0][nt],a[j][0][0],a[j][0][1],a[j][0][2],a[j][0][3],b[nt][2*j],b[nt][2*j+1]);
else acc[j%NACC][0][nt][0]+=__uint_as_float((b[nt][2*j]^b[nt][2*j+1])&a[j][0][0]&0x007fffffu);
}
continue;
}
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){
constexpr int HM=HL?2:1;
mma_bf16(acc[((uu*4+j)*HM)%NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],b[nt][2*j],b[nt][2*j+1]);
if constexpr(HL)
mma_bf16(acc[((uu*4+j)*HM+1)%NACC][mt][nt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bl[nt][2*j],bl[nt][2*j+1]);
}
}
if(UPW>1){
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
}
if(trace&&warp==0&&lane==0)tr[16+3*st+2]=gtime();
}
if(pdl)asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if constexpr(FUSE){

float accr[2][MT][4];
#pragma unroll
for(int h=0;h<2;++h)
#pragma unroll
for(int mt=0;mt<MT;++mt)accr[h][mt][0]=accr[h][mt][1]=accr[h][mt][2]=accr[h][mt][3]=0.f;
for(int st=nst;st<nstt;++st){
const int slot=st%NSTAGE;
mbar_wait(full0+8*slot,(st/NSTAGE)&1);
const uint32_t s0=sbase+slot*SST;
const int ui=wk;
const uint32_t xt=s0+ui*XU;
const uint32_t a0=s0+XBY+warp*2048+lane*32;
uint32_t bh[8],bo[8];
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]),"=r"(bh[1]),"=r"(bh[2]),"=r"(bh[3]): "r"(a0));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]),"=r"(bh[5]),"=r"(bh[6]),"=r"(bh[7]): "r"(a0+16));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]),"=r"(bo[1]),"=r"(bo[2]),"=r"(bo[3]): "r"(a0+1024));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]),"=r"(bo[5]),"=r"(bo[6]),"=r"(bo[7]): "r"(a0+1040));
uint32_t a[4][MT][4];
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt)
ldsm_x4((PK&&trow[mt]>=M)?zrow
:xt+trow[mt]*128+(((2*j+chi)^((ui*Mb+trow[mt])&7))<<4),
a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3]);
__syncwarp();
if(lane==0)mbar_arrive(empty0+8*slot);
#pragma unroll
for(int j=0;j<4;++j)
#pragma unroll
for(int mt=0;mt<MT;++mt){
mma_bf16(accr[0][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bh[2*j],bh[2*j+1]);
mma_bf16(accr[1][mt],a[j][mt][0],a[j][mt][1],a[j][mt][2],a[j][mt][3],bo[2*j],bo[2*j+1]);
}
}

if constexpr(COMP)mbar_wait(cbar,0);
named_bar(1,NC);
float*redr=reinterpret_cast<float*>(gbase);
#pragma unroll
for(int mt=0;mt<MT;++mt){
const int row=2*t4,tok=mt*16+g;
redr[(wk*TOKS+tok)*8+row]=accr[0][mt][0]+accr[1][mt][0];
redr[(wk*TOKS+tok)*8+row+1]=accr[0][mt][1]+accr[1][mt][1];
redr[(wk*TOKS+tok+8)*8+row]=accr[0][mt][2]+accr[1][mt][2];
redr[(wk*TOKS+tok+8)*8+row+1]=accr[0][mt][3]+accr[1][mt][3];
}
named_bar(1,NC);


float*pp=part+((size_t)rt*4+rq)*32*8;
for(int i=tid;i<TOKS*8;i+=NC){
float v=0.f;
#pragma unroll
for(int w=0;w<WSK;++w)v+=redr[(w*TOKS+(i>>3))*8+(i&7)];
__stcg(pp+i,v);
}
named_bar(1,NC);
__shared__ int s_rlast;
if(tid==0){
int old;
asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old): "l"(rcnt+rt): "memory");
s_rlast=(old&3)==3;
if(s_rlast)asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
named_bar(1,NC);
if(s_rlast){
const float*pr=part+(size_t)rt*4*32*8;
for(int i=tid;i<M*8;i+=NC){
const float v=__ldcg(pr+i)+__ldcg(pr+256+i)+__ldcg(pr+512+i)+__ldcg(pr+768+i);
outr[(size_t)(i>>3)*256+rt*8+(i&7)]=v;
}
}
named_bar(1,NC);
}
if(trace&&lane==0)tr[1+warp]=gtime();


if(dgv&1){
if(acc[0][0][0][0]==1.2345e-30f)out[tid]=cvt_out<OutT>(acc[NACC-1][0][0][1]);
return;
}
if constexpr(COMP)mbar_wait(cbar,0);
if(CL>1&&crank>0){
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");


const uint32_t peer_l=(uint32_t)__cvta_generic_to_shared(peer+(crank-1)*WSK*TOKS*RP);
uint32_t peer_r,qbar_r;
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r): "r"(peer_l));
asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r): "r"(qbar));
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){
const int row=(wr*NT+nt)*8+2*t4;
const int tok=mt*16+g;
float v[4];
#pragma unroll
for(int e=0;e<4;++e){
v[e]=acc[0][mt][nt][e];
#pragma unroll
for(int c=1;c<NACC;++c)v[e]+=acc[c][mt][nt][e];
}
if(COMP&&wk==0){
v[0]+=corr[tok*CP+row];
v[1]+=corr[tok*CP+row+1];
if(tok+8<32){
v[2]+=corr[(tok+8)*CP+row];
v[3]+=corr[(tok+8)*CP+row+1];
}
}
const uint32_t a0=peer_r+(uint32_t)(((wk*TOKS+tok)*RP+row)*4);
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
:: "r"(a0),"r"(__float_as_uint(v[0])),"r"(__float_as_uint(v[1])),"r"(qbar_r): "memory");
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
:: "r"(a0+8*RP*4),"r"(__float_as_uint(v[2])),"r"(__float_as_uint(v[3])),"r"(qbar_r): "memory");
}
if(trace&&tid==0)tr[15]=gtime();
return;
}
named_bar(1,NC);
if(trace&&tid==0)tr[9]=gtime();
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int nt=0;nt<NT;++nt){
const int row=(wr*NT+nt)*8+2*t4;
const int tok=mt*16+g;
float*r0=red+(wk*TOKS+tok)*RP+row;
float v[4];
#pragma unroll
for(int e=0;e<4;++e){
v[e]=acc[0][mt][nt][e];
#pragma unroll
for(int c=1;c<NACC;++c)v[e]+=acc[c][mt][nt][e];
}
if(trace&&mt==0&&nt==0){
asm volatile("" :: "f"(v[0]),"f"(v[1]),"f"(v[2]),"f"(v[3]));
if(tid==0)tr[12]=gtime();
}
*reinterpret_cast<float2*>(r0)=make_float2(v[0],v[1]);
*reinterpret_cast<float2*>(r0+8*RP)=make_float2(v[2],v[3]);
}
if(trace&&tid==0)tr[11]=gtime();
named_bar(1,NC);
if(trace&&tid==0)tr[10]=gtime();
if(trace&&tid==0)tr[13]=gtime();
if constexpr(CL>1){
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
mbar_wait_cluster(qbar,0);
}
if(trace&&tid==0)tr[14]=gtime();
constexpr int R4=R/4;
for(int idx=tid;idx<R4*M;idx+=NC){
const int tt=idx/R4,row=(idx-tt*R4)*4;
float4 v=make_float4(0.f,0.f,0.f,0.f);
if constexpr(COMP){
#pragma unroll
for(int c=0;c<NESC;++c){
v.x+=corr[c*CSZ+tt*CP+row];
v.y+=corr[c*CSZ+tt*CP+row+1];
v.z+=corr[c*CSZ+tt*CP+row+2];
v.w+=corr[c*CSZ+tt*CP+row+3];
}
}
#pragma unroll
for(int w=0;w<WSK;++w){
const float4 p= *reinterpret_cast<const float4*>(red+(w*TOKS+tt)*RP+row);
v.x+=p.x;v.y+=p.y;v.z+=p.z;v.w+=p.w;
#pragma unroll
for(int c=0;c<CL-1;++c){
const float4 q= *reinterpret_cast<const float4*>(peer+((c*WSK+w)*TOKS+tt)*RP+row);
v.x+=q.x;v.y+=q.y;v.z+=q.z;v.w+=q.w;
}
}
OutT*o=out+(size_t)tt*N+cta*R+row;
if constexpr(sizeof(OutT)==4){
*reinterpret_cast<float4*>(o)=v;
}else{
__nv_bfloat162 lo=__floats2bfloat162_rn(v.x,v.y),hi=__floats2bfloat162_rn(v.z,v.w);
uint2 pk;
pk.x= *reinterpret_cast<uint32_t*>(&lo);
pk.y= *reinterpret_cast<uint32_t*>(&hi);
*reinterpret_cast<uint2*>(o)=pk;
}
}
if(trace&&tid==0)tr[15]=gtime();
if((dgv&32)&&dbg!=nullptr&&tid==0){
unsigned smid;asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
dbg[8192+3*cta]=smid;dbg[8192+3*cta+1]=t_start;dbg[8192+3*cta+2]=gtime();
}
}

template<int MT,int TOKR,int NT,int NWR,int WSK,int UPW,int NSTAGE,bool COMP,bool HL,int NACC,int CL,typename OutT,
bool FUSE=false>
static void launch_sk2(const at::Tensor&Ws,const at::Tensor&x,at::Tensor&out,const at::Tensor&ptab,
int64_t pmax,int64_t base4,int M,int N,int K,int64_t dg,unsigned long long*dbg,
const uint8_t*wsr=nullptr,float*outr=nullptr,float*part=nullptr,int*rcnt=nullptr,const uint8_t*rbase=nullptr){
constexpr int NW=NWR*WSK;
constexpr int R=NWR*NT*8;
constexpr int UPS=WSK*UPW;
constexpr int TU=COMP?768:(HL?2048:1024);
constexpr int WBY=NW*UPW*NT*TU;
constexpr int XBY=UPS*TOKR*128;
constexpr int SST=((XBY+WBY)+1023)& ~1023;
constexpr int TOKS=16*MT;
constexpr int RP=R+((40-(R%32))%32);
constexpr int CP=R+1;
constexpr int NESC=COMP?(NSTAGE>=4?4:NSTAGE):1;
const size_t smem=1024+(size_t)NSTAGE*SST+16*NSTAGE+32+(size_t)NESC*((TOKS*CP+3)& ~3)*4+
(CL>1?(size_t)(CL-1)*WSK*TOKS*RP*4:0)+(size_t)pmax*8+128;
auto go=[&](auto pkc){
constexpr bool PK=decltype(pkc)::value;
auto kern=sk2_kernel<MT,TOKR,NT,NWR,WSK,UPW,NSTAGE,COMP,HL,NACC,CL,OutT,PK,FUSE>;
static bool attr_done=false;
if(!attr_done){
int dev=0,optin=0;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&optin,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev);
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa,kern);
cudaFuncSetAttribute(kern,cudaFuncAttributeMaxDynamicSharedMemorySize,optin-(int)fa.sharedSizeBytes);
attr_done=true;
}
CUtensorMap xm=make_map_x3d(x.data_ptr(),(uint64_t)M,(uint64_t)K,PK?(uint32_t)M:(uint32_t)TOKR,UPS);
const uint8_t*wsp=reinterpret_cast<const uint8_t*>(Ws.data_ptr());
const __nv_bfloat16*xp=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
OutT*op=reinterpret_cast<OutT*>(out.data_ptr());
const int2*tp=reinterpret_cast<const int2*>(ptab.data_ptr());
const int pdl=g_sk2_pdl;
if(CL>1||pdl>0){
cudaLaunchConfig_t lc={};
lc.gridDim=dim3(N/R*CL);
lc.blockDim=dim3((NW+1+NESC)*32);
lc.dynamicSmemBytes=smem;
lc.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at_[2];
int na=0;
if(CL>1){
at_[na].id=cudaLaunchAttributeClusterDimension;
at_[na].val.clusterDim.x=CL;
at_[na].val.clusterDim.y=1;
at_[na].val.clusterDim.z=1;
++na;
}
if(pdl>0){
at_[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at_[na].val.programmaticStreamSerializationAllowed=1;
++na;
}
lc.attrs=at_;
lc.numAttrs=na;
C10_CUDA_CHECK(cudaLaunchKernelEx(&lc,kern,xm,wsp,xp,op,tp,(int)pmax,(uint32_t)base4,M,N,K,(int)dg,dbg,
wsr,outr,part,rcnt,pdl,rbase));
}else{
kern<<<N/R,(NW+1+NESC)*32,smem,at::cuda::getCurrentCUDAStream()>>>(xm,wsp,xp,op,tp,(int)pmax,
(uint32_t)base4,M,N,K,(int)dg,dbg,
wsr,outr,part,rcnt,0,rbase);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
};
if(TOKR==8||M<TOKR)go(std::true_type{});else go(std::false_type{});
}

void sk2f(at::Tensor Ws,at::Tensor Wsr,at::Tensor x,at::Tensor out,at::Tensor outr,at::Tensor ptab,int64_t pmax,
int64_t base4,at::Tensor part,at::Tensor rcnt,int64_t M,int64_t tokr){
@@SK2F_DISPATCH@@
TORCH_CHECK(false,"sk2f: no config");
}

void sk2(at::Tensor Ws,at::Tensor x,at::Tensor out,at::Tensor ptab,int64_t pmax,int64_t base4,
int64_t M,int64_t N,int64_t K,int64_t cfg,int64_t tokr,int64_t dg,at::Tensor dbgt,int64_t rbase_ptr){
unsigned long long*dbg=dbgt.numel()>=8192+3*1024?reinterpret_cast<unsigned long long*>(dbgt.data_ptr()):nullptr;
@@SK2_DISPATCH@@
TORCH_CHECK(false,"sk2: no config");
}
"""

bfp_SK2_CONFIGS = [
('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1),
('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]
bfp_SK2_PICK = {
('unpooler', 16): 'unpooler16h_r100',
('unpooler', 32): 'unpooler32_r144',
}
bfp_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}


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


def bfp__sk2_src(sm90):
 lines = []
 for ci, cfg in enumerate(bfp_SK2_CONFIGS):
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  for tokr in (8, 16, 32):
   if bfp_SK2_PICK.get((layer, tokr)) != name:
    continue
   hl, nstage = bfp__sk2_geom(cfg, tokr)
   mt = 2 if tokr == 32 else 1
   ot = "float" if hl else "__nv_bfloat16"
   lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg, nullptr, nullptr, nullptr, nullptr, "
f"reinterpret_cast<const uint8_t*>(rbase_ptr)); return; }}")
 flines = []
 for ci, cfg in enumerate(bfp_SK2_CONFIGS):
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  if name != "pooler":
   continue
  for tokr in (8, 16, 32):
   hl, nstage = bfp__sk2_geom(cfg, tokr)
   mt = 2 if tokr == 32 else 1
   nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
   flines.append(f"if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, "
f"{nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, "
f"reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), "
f"rcnt.data_ptr<int>()); return; }}")
 return (bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))
.replace("@@SK2F_DISPATCH@@", "\n  ".join(flines)))


def bfp_sk2_tileunits(w):
 n, k = w.shape
 t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
 return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def bfp_sk2_compress(w):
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
# ======================= END vjeux okc-2026 f35a41e muse_decode_layer.py (sk2 parts) =======================


VJ_CPP = ("void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4, "
"int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt, int64_t rbase_ptr);\nvoid sk2_set_pdl(int64_t n);\n")
VJ__ext = _bg_load(name="okc_dl_vjsk2_v1u_rw2", cpp_sources="#include <torch/extension.h>\n" + VJ_CPP,
cuda_sources=bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", "") + bfp_MAP_SRC + bfp__sk2_src(True),
functions=["sk2", "sk2_set_pdl"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
no_implicit_headers=True, verbose=False)
VJ_PDL_N = 2
VJ_M = {"unpooler": (9, 32)}


def VJ_compress_rw(w):
 n, k = w.shape
 tu = bfp_sk2_tileunits(w)
 bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 hi = bits >> 8
 low = bits & 0xFF
 e71 = hi & 0x7F
 sign = hi >> 7
 T, U = n // 8, k // 64
 row = (torch.arange(T, device=w.device, dtype=torch.int32).view(T, 1, 1, 1) * 8
+ (torch.arange(32, device=w.device, dtype=torch.int32) >> 2).view(1, 1, 32, 1)).expand(T, U, 32, 16)
 hist = torch.bincount((row.reshape(-1).long() * 128 + e71.reshape(-1).long()), minlength=n * 128).view(n, 128)
 cs = torch.nn.functional.pad(hist.cumsum(1), (1, 0))
 rb = (cs[:, 8:129] - cs[:, 0:121]).argmax(1)
 base = rb.to(torch.int32)[row.long()]
 o = (e71 - base).clamp(0, 7)
 code = (sign << 3) | o
 esc = (e71 < base) | (e71 > base + 7)
 if int(esc.sum()) > n * k // 200:
  return None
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
 return {"packed": packed, "base4": 0, "rbase": rb.to(torch.uint8).contiguous(), "rows": rows, "cols": cols,
"delta": delta.contiguous()}


def VJ_prepare(weights, state):
 state["vj"] = {}
 state["vj_dummy"] = torch.zeros(8, dtype=torch.int64, device=weights["o"].device)
 comps, shared = {}, {}
 for ci, cfg in enumerate(bfp_SK2_CONFIGS):
  name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
  if layer not in VJ_M:
   continue
  if layer not in comps:
   comps[layer] = VJ_compress_rw(weights[layer].contiguous())
  comp = comps[layer]
  if comp is None:
   continue
  lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
  if lkey not in shared:
   shared[lkey] = (bfp_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(bfp_sk2_table(comp, n_rows, R))
  stream, tab, pmax = shared[lkey]
  state["vj"][name] = (ci, stream, tab, pmax, comp["base4"], n_rows, comp["rbase"])


def VJ_run(x, layer, m, n, k, state):
 ci, stream, tab, pmax, b4, n_rows, rbase = state["vj"][bfp__sk2_name(layer, m)]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 VJ__ext.sk2_set_pdl(VJ_PDL_N)
 VJ__ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), 0, state["vj_dummy"], rbase.data_ptr())
 return out





# ======================= BEGIN vjeux okc-2026 f35a41e muse_bf16_proj.py (cgemv parts; Apache-2.0; changes listed in the license block at the top of this file) =======================
QCG_CUDA_PUB = r"""__device__ __forceinline__ float esc_delta(uint32_t t,uint32_t bq){
const uint32_t hi=(t>>8)&0xFFu,e71=hi&0x7Fu;
const uint32_t dhi=(hi&0x80u)|(e71<bq?bq:bq+7u);
return __uint_as_float(t<<16)-__uint_as_float(((dhi<<8)|(t&0xFFu))<<16);
}






__device__ __forceinline__ uint32_t cg_hib(uint32_t c,uint32_t base4){
return((c&0x07070707u)+base4)|((c<<4)&0x80808080u);
}
template<int ROWS,int NTH,int K>
__global__ void __launch_bounds__(NTH+32)cgemv_kernel(const uint8_t*__restrict__ L,const uint8_t*__restrict__ C,
const __nv_bfloat16*__restrict__ x,const int2*__restrict__ etab,int pmax,
__nv_bfloat16*__restrict__ out,uint32_t base4,const uint8_t*__restrict__ rbase){
constexpr int PER=K/(16*NTH);
constexpr int NWARP=NTH/32;
static_assert(PER>=1,"cgemv: K >= 16 NTH");
const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int r0=blockIdx.x*ROWS;
__shared__ float red[ROWS][NWARP+1];
if(warp==NWARP){
const int2*tb=etab+(size_t)blockIdx.x*pmax;
int2 mine=make_int2(0,0);
if(lane<pmax)mine=__ldg(&tb[lane]);
const int cnt=__shfl_sync(0xffffffffu,mine.x,0);
float ec[ROWS];
#pragma unroll
for(int r=0;r<ROWS;++r)ec[r]=0.f;
for(int i0=0;i0<=cnt;i0+=32){
const int i=i0+lane;
int2 en=mine;
if(i0>0)en=(i<=cnt)?__ldg(&tb[i]):make_int2(0,0);
if(i>=1&&i<=cnt){
const float c=__bfloat162float(x[en.x&0xFFFF])*(rbase?__int_as_float(en.y):esc_delta((uint32_t)en.y,base4&0xFFu));
const int rl=en.x>>16;
#pragma unroll
for(int r=0;r<ROWS;++r)ec[r]+=(rl==r)?c:0.f;
}
}
#pragma unroll
for(int r=0;r<ROWS;++r){
float v=ec[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);
if(lane==0)red[r][NWARP]=v;
}
__syncthreads();
return;
}
uint4 lw[ROWS][PER];uint2 cw[ROWS][PER];uint4 xv[PER][2];
uint32_t b4r[ROWS];
#pragma unroll
for(int r=0;r<ROWS;++r)b4r[r]=rbase?(uint32_t)__ldg(rbase+r0+r)*0x01010101u:base4;
#pragma unroll
for(int r=0;r<ROWS;++r)
#pragma unroll
for(int j=0;j<PER;++j){
const size_t e0=(size_t)(r0+r)*K+(size_t)j*16*NTH+16*tid;
lw[r][j]=__ldg(reinterpret_cast<const uint4*>(L+e0));
cw[r][j]=__ldg(reinterpret_cast<const uint2*>(C+e0/2));
}
#pragma unroll
for(int j=0;j<PER;++j){
const __nv_bfloat16*xp=x+j*16*NTH+16*tid;
xv[j][0]=__ldg(reinterpret_cast<const uint4*>(xp));
xv[j][1]=__ldg(reinterpret_cast<const uint4*>(xp+8));
}
float acc[ROWS];
#pragma unroll
for(int r=0;r<ROWS;++r)acc[r]=0.f;
#pragma unroll
for(int j=0;j<PER;++j){
float xf[16];
#pragma unroll
for(int h=0;h<2;++h){
const uint32_t*xw=reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
for(int e=0;e<4;++e){xf[8*h+2*e]=__uint_as_float(xw[e]<<16);xf[8*h+2*e+1]=__uint_as_float(xw[e]&0xFFFF0000u);}
}
#pragma unroll
for(int r=0;r<ROWS;++r){
const uint32_t lws[4]={lw[r][j].x,lw[r][j].y,lw[r][j].z,lw[r][j].w};
const uint32_t cws[2]={cw[r][j].x,cw[r][j].y};
float v=acc[r];
#pragma unroll
for(int g=0;g<2;++g){
const uint32_t ha=cg_hib(cws[g]&0x0F0F0F0Fu,b4r[r]);
const uint32_t hb=cg_hib((cws[g]>>4)&0x0F0F0F0Fu,b4r[r]);
const uint32_t la=lws[2*g],lb=lws[2*g+1];
const uint32_t p01=__byte_perm(la,ha,0x5140),p23=__byte_perm(la,ha,0x7362);
const uint32_t p45=__byte_perm(lb,hb,0x5140),p67=__byte_perm(lb,hb,0x7362);
const float*xg=xf+8*g;
v=fmaf(__uint_as_float(p01<<16),xg[0],v);v=fmaf(__uint_as_float(p01&0xFFFF0000u),xg[1],v);
v=fmaf(__uint_as_float(p23<<16),xg[2],v);v=fmaf(__uint_as_float(p23&0xFFFF0000u),xg[3],v);
v=fmaf(__uint_as_float(p45<<16),xg[4],v);v=fmaf(__uint_as_float(p45&0xFFFF0000u),xg[5],v);
v=fmaf(__uint_as_float(p67<<16),xg[6],v);v=fmaf(__uint_as_float(p67&0xFFFF0000u),xg[7],v);
}
acc[r]=v;
}
}
#pragma unroll
for(int r=0;r<ROWS;++r){
float v=acc[r];
#pragma unroll
for(int o=16;o>0;o>>=1)v+=__shfl_xor_sync(0xffffffffu,v,o);
if(lane==0)red[r][warp]=v;
}
__syncthreads();
if(tid<ROWS){
float v=0.f;
#pragma unroll
for(int q=0;q<=NWARP;++q)v+=red[tid][q];
out[r0+tid]=__float2bfloat16_rn(v);
}
}
"""
# ======================= END vjeux okc-2026 f35a41e muse_bf16_proj.py (cgemv parts) =======================

QCG_CUDA_SRC = ("#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n\n"
+ QCG_CUDA_PUB + r'''
// prefill-A qcg (Concept): launch of the K = 8192 / 2 rows per CTA / 256 threads instantiation (the qkv_gate projection, T = 1). A plain
// stream-ordered launch, no PDL attribute: cgemv_kernel has no griddepcontrol.wait, so it must not start before the kernel ahead of it in
// the stream completes. Its launch_dependents at entry still lets the next kernel (the attention, launched with PDL) start early.
void qcg_run(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t rbase_ptr) {
  const int N = out.size(1), K = L.size(1);
  TORCH_CHECK(K == 8192 && x.size(0) == 1 && x.size(1) == K && N % 2 == 0 && N <= L.size(0) && rbase_ptr != 0, "qcg: m = 1, K = 8192");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 2); cfg.blockDim = dim3(256 + 32); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
  cfg.attrs = nullptr; cfg.numAttrs = 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cgemv_kernel<2, 256, 8192>, (const uint8_t*)L.data_ptr<uint8_t>(), (const uint8_t*)C.data_ptr<uint8_t>(),
                                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const int2*>(etab.data_ptr<int>()),
                                    (int)pmax, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 0u, reinterpret_cast<const uint8_t*>(rbase_ptr)));
}
''')
QCG__ext = _bg_load(name="pfa_dl_qcg_t_09e9902c", cpp_sources="void qcg_run(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t rbase_ptr);",
cuda_sources=QCG_CUDA_SRC, functions=["qcg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
QCG_LAYERS = ("qkv_gate",)
QCG_MAX_ESCAPE_DENOMINATOR = 200



def QCG__rw_windows(e71, rows, n):
 hist = torch.bincount(rows.reshape(-1).long() * 128 + e71.reshape(-1).long(), minlength=n * 128).view(n, 128)
 cs = torch.nn.functional.pad(hist.cumsum(1), (1, 0))
 return (cs[:, 8:129] - cs[:, 0:121]).argmax(1).to(torch.int32)


def QCG_compress_rw(w, rows_per_cta):
 n, k = w.shape
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 hi, low = bits >> 8, bits & 0xFF
 e71, sign = hi & 0x7F, hi >> 7
 row = torch.arange(n, device=w.device, dtype=torch.int32).view(n, 1).expand(n, k)
 rb = QCG__rw_windows(e71, row, n)
 base = rb.view(n, 1)
 o = (e71 - base).clamp(0, 7)
 code = ((sign << 3) | o).to(torch.uint8)
 esc = (e71 < base) | (e71 > base + 7)
 if int(esc.sum()) > n * k // QCG_MAX_ESCAPE_DENOMINATOR:
  return None
 g = code.view(n, k // 8, 8)
 C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
 L = low.to(torch.uint8).contiguous()
 rows, cols = esc.nonzero(as_tuple=True)
 dec = ((((sign[rows, cols] << 7) | (base[rows, 0] + o[rows, cols])) << 8) | low[rows, cols]).to(torch.int16).view(torch.bfloat16).float()
 wtrue = w[rows, cols].float()
 delta = (wtrue - dec).contiguous()
 if not bool(((dec + delta) == wtrue).all()):
  return None
 ncta = n // rows_per_cta
 cta = rows // rows_per_cta
 counts = torch.bincount(cta, minlength=ncta)
 pmax = int(counts.max()) + 1 if rows.numel() else 1
 start = torch.cumsum(counts, 0) - counts
 pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
 tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
 tab[:, 0, 0] = counts.to(torch.int32)
 tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
 tab[cta, pos, 1] = delta.view(torch.int32)
 rbt = rb.to(torch.uint8).contiguous()
 return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": 0, "rbase": rbt, "rbase_ptr": rbt.data_ptr()}


def QCG_prepare(weights, state):
 state["qcg"] = {}
 for layer in QCG_LAYERS:
  cg = QCG_compress_rw(weights[layer].contiguous(), 2)
  if cg is not None:
   cg["n"] = weights[layer].shape[0]
   state["qcg"][layer] = cg


def QCG_run(x, layer, state):
 cg = state["qcg"][layer]
 out = torch.empty((1, cg["n"]), dtype=torch.bfloat16, device=x.device)
 QCG__ext.qcg_run(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["rbase_ptr"])
 return out


def Q_kernel_fn(x, layer, m, n, k, state):
 if "q_zr7" not in state:
  return None
 vm = VJ_M.get(layer)
 if (vm is not None and vm[0] <= m <= vm[1] and state.get("vj") and k == bfp_SK2_K[layer] and x.dim() == 2
and bfp__sk2_name(layer, m) in state["vj"] and n == state["vj"][bfp__sk2_name(layer, m)][5]):
  if not x.is_contiguous() or x.data_ptr() % 16:
   x = x.clone(memory_format=torch.contiguous_format)
  return VJ_run(x, layer, m, n, k, state)
 if not x.is_contiguous() or x.data_ptr() % 16:
  x = x.clone(memory_format=torch.contiguous_format)
 if m == 1 and layer in state.get("qcg", {}) and n == state["qcg"][layer]["n"] and tuple(x.shape) == (1, k) and k == 8192:
  return QCG_run(x, layer, state)
 if layer == "unpooler" and m == 128 and n == 8192 and k == 4096 and "q_cz_up" in state and tuple(x.shape) == (128, 4096):
  P = state["q_cz_up"]
  out = torch.empty((128, 8192), dtype=torch.bfloat16, device=x.device)
  pf = _QCZ_PF[0]
  pfon = int(pf is not None and tuple(pf[0].shape) == (128, 8192) and pf[0].dtype == torch.float32 and pf[0].is_contiguous()
and all(v.dtype == torch.float32 and v.is_contiguous() and v.numel() == 8192 for v in pf[1:]))
  pft = pf if pfon else (x, x, x, x, x)
  Q__cz.q_cz_run(P["wc"], x, out, state["q_cz_ws"], state["q_cz_sy"], P["fptr"], P["fpos"], P["fval"], 8192, 4096, 128, 6, 2, 0, 0,
state["q_cz_st"], 1, pfon, *pft)
  return out
 if 9 <= m <= 32 and layer in state.get("qzs", {}):
  zq = QZS_CFG.get((layer, 16 if m <= 16 else 32))
  Pz = state["qzs"][layer]
  if zq is not None and n == Pz["N"] and k == Pz["K"] and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16:
   out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
   QZS__ext.qzs_run(Pz["wc"], x, out, Pz["fptr"], Pz["fpos"], Pz["fval"], n, k, zq[0], zq[1], zq[2], 0, state["qzs_st"])
   return out
 if (GV8_ON[0] and layer == "qkv_gate" and 2 <= m <= 8 and "gv8" in state and tuple(x.shape) == (m, k) and x.dtype == torch.bfloat16
and n == state["gv8"]["N"] and k == state["gv8"]["K"]):
  _gv8o = GV8_run(x, state)
  if _gv8o is not None:
   return _gv8o
 zc7 = Q_ZR7_CFG.get((layer, m))
 if zc7 is None and 2 <= m <= 31:
  zc7 = Q_ZR7_CFG.get((layer, 8 if m <= 8 else (16 if m <= 16 else 32)))
 if zc7 is not None:
  P = state["q_zr7"][layer] if zc7[8] == 1 else state["q_zr7sb"][(layer, zc7[8])]
  if n != P["N"] and zc7[8] == 1 and layer in state.get("q_zr7s", {}):
   P = state["q_zr7s"][layer]
  if n == P["N"] and k == P["K"] and tuple(x.shape) == (m, k):
   out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
   wc = state["q_zr7pk"][(layer, zc7[0], zc7[8])] if zc7[5] else P["wc"]
   Q__zrow.q_zrow4(wc, x, out, P["tptr"], P["tpos"], P["tval"], P["N"], P["K"], m, *zc7[:4], 7, *zc7[4:])
   return out
 w = state.get(layer)
 if layer == "router" and 2 <= m <= 256 and tuple(x.shape) == (m, 8192):
  out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  if m <= 8:
   Q__ext.q_rqgemm(state["q_rq_w1"], x, out, m, 8, 1, 1, 1)
  elif m <= 16:
   Q__ext.q_rqgemm(state["q_rq_w"], x, out, m, 8, 2, 2, 1)
  else:
   nt, st, s = Q_RTP_CFG[0 if m <= 32 else 1 if m <= 64 else 2 if m <= 128 else 3]
   Q__ext.q_rtpgemm(state["router"], x, out, m, nt, st, s)
  return out
 return None

































































from typing import TypedDict

import types
import torch
from torch.utils.cpp_extension import load_inline

A9_CUDA_SRC = (r"""
"""+_d62+r"""
template<typename K,typename... A>
static void a9_pdl(K kern,dim3 grid,dim3 block,size_t smem,cudaStream_t st,A... args){
cudaLaunchConfig_t cfg={};cfg.gridDim=grid;cfg.blockDim=block;cfg.dynamicSmemBytes=smem;cfg.stream=st;
cudaLaunchAttribute la[1];
la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;la[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=la;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,kern,args...);
}

#define D 64
#define G 8
#define TILE 32
#define STAGE_KEYS 128
#define NSTAGE 3
#define ROWB 80
#define NEG (-1e30f)

__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x){
uint32_t r;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r): "r"(x));return r;
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void cp16(void*smem,const void*gmem,bool valid){
uint32_t s=(uint32_t)__cvta_generic_to_shared(smem);
int n=valid?16:0;
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(s),"l"(gmem),"r"(n));
}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;");}
template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;" :: "n"(N));}

__device__ __forceinline__ float ex2(float x){
float r;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r): "f"(x));return r;
}
__device__ __forceinline__ void fp8x4_h2(uint32_t w,uint32_t&lo,uint32_t&hi){
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }" : "=r"(lo),"=r"(hi): "r"(w));
}
__device__ __forceinline__ void mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

__device__ __forceinline__ void rope_sincos(float ang,float*sn,float*cs){
double a=(double)ang;
double r=a-rint(a*0.15915494309189535)*6.283185307179586;
__sincosf((float)r,sn,cs);
}
__device__ __forceinline__ uint8_t to_e4m3(float x){
return __nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);
}

struct Params{
const __nv_bfloat16*qkv;
const int64_t*positions;
const int64_t*cache_loc;
const int*page_table;
const int*seq_lens;
uint8_t*kc;uint8_t*vc;
const float*k_scale;const float*v_scale;
float*part_o;
float*part_ml;
int B,L,hq,hkv,page,max_pages,window,chunk,splits,s_tot;
float rope_theta,qk_factor,sm_scale;
int*counter;
__nv_bfloat16*out;
float*outf;
};




#define RS 144



__global__ void __launch_bounds__(256)combine_kernel(Params p,__nv_bfloat16*__restrict__ out){
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int h=blockIdx.x,bj=blockIdx.y;
const int b=bj/p.L,j=bj%p.L;
const int kvh=h/G,r=j*G+h%G,R=p.L*G;
const int seq=p.seq_lens[b];
const int hi=seq+p.L;
const int lo=p.window?max(0,seq-p.window+1):0;
const int ns=(hi-lo+p.chunk-1)/p.chunk;
const size_t base=((size_t)b*p.hkv+kvh)*p.splits;
const float2*ml=reinterpret_cast<const float2*>(p.part_ml);
float M=NEG,lsum=0.f,a0=0.f,a1=0.f;

const int qkv_w=(2*p.hq+2*p.hkv)*D;
const float2 gv=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
p.qkv+(size_t)(b*p.L+j)*qkv_w+(p.hq+2*p.hkv)*D+h*D+2*lane));
const float vsc= *p.v_scale;
asm volatile("griddepcontrol.wait;" ::: "memory");

constexpr int CU=8;
if(p.splits<=32){
"""+_d63+r"""v[u]=make_float2(NEG,0.f);ov[u]=make_float2(0.f,0.f);
}
}
float bm=M;
"""+_d64+r"""float MM=NEG;
"""+_d65+r"""*reinterpret_cast<__nv_bfloat162*>(out+(size_t)(b*p.L+j)*p.hq*D+h*D+2*lane)=
__floats2bfloat162_rn(o0,o1);
}


static void launch_combine(dim3 grid,cudaStream_t st,const Params&p,__nv_bfloat16*out){
"""+_d66+r"""cudaLaunchKernelEx(&cfg,combine_kernel,p,out);
}






struct MetaP{
int*out;const int*cu_q;const int*seqk;
int B,qpk,num_head,num_sm,nss,BM,BN,packgqa,sort,causal,max_l2,off_m,off_vb,off_nh,off_sem,nomargin;
};
__device__ __forceinline__ float c6_fdiv_full(float a,float b){float r;asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ int c6_nheads(int n,const MetaP&m){
int nh=n*16<=m.max_l2?16:n*8<=m.max_l2?8:n*4<=m.max_l2?4:n*2<=m.max_l2?2:1;
if(!m.packgqa)nh*=m.qpk;
return min(nh,m.num_head);
}
__device__ void c6_fa3_meta(const MetaP&m){
__shared__ int s_tot;
__shared__ int s_key[1024];
const int i=threadIdx.x;
const bool valid=i<m.B;
if(i==0)s_tot=0;
__syncthreads();
int mb=0,nb=0,sp=1;
if(valid){
int sq=m.cu_q[i+1]-m.cu_q[i];
if(m.packgqa)sq*=m.qpk;
mb=(sq+m.BM-1)/m.BM;
nb=(m.seqk[i]+m.BN-1)/m.BN;
}
if(m.nomargin==3){
sp=max(m.nss,1);
nb=(nb+sp-1)/sp;
}else if(m.nss!=1){
if(valid)atomicAdd(&s_tot,mb*nb);
__syncthreads();
const int total=s_tot;


const int bps=m.nomargin?(total*m.num_head+m.num_sm-1)/m.num_sm
:(int)ceilf(c6_fdiv_full(__fmul_rn(__fmul_rn((float)total,1.1f),(float)m.num_head),(float)m.num_sm));
if(m.nomargin==4&&m.B<=32&&i<32){
int mx=valid?nb:0;
for(int o=16;o;o>>=1)mx=max(mx,__shfl_xor_sync(0xffffffffu,mx,o));
int lo=max(1,(total*m.num_head+m.num_sm-1)/m.num_sm),hi=max(lo,mx);
while(lo<hi){
const int mid=(lo+hi)>>1;
int c=valid?mb*m.num_head*min((nb+mid-1)/mid,m.nss):0;
for(int o=16;o;o>>=1)c+=__shfl_xor_sync(0xffffffffu,c,o);
if(c<=m.num_sm)hi=mid;else lo=mid+1;
}
sp=max(min((nb+lo-1)/lo,m.nss),1);
}else
sp=max(min((nb+bps-1)/bps,m.nss),1);
nb=(nb+sp-1)/sp;
}
if(m.sort){
const int key=m.causal?nb*m.BN-mb*m.BM:nb;
if(valid)s_key[i]=key;
__syncthreads();
if(valid){
int r=0;
for(int j=0;j<m.B;j++){const int kj=s_key[j];r+=(kj>key)||(kj==key&&j<i);}
const int nbs=m.causal?(key+mb*m.BM)/m.BN:key;
m.out[r]=sp;m.out[m.off_m+r]=mb;m.out[m.off_vb+r]=i;
if(m.off_nh>=0)m.out[m.off_nh+r]=c6_nheads(max(nbs,1),m);
}
}else if(valid){
m.out[i]=sp;m.out[m.off_m+i]=mb;
if(m.off_nh>=0)m.out[m.off_nh+i]=c6_nheads(max(nb,1),m);
}
if(i==0&&m.off_sem>=0)m.out[m.off_sem]=0;
}
static MetaP c6_metap(torch::Tensor meta,torch::Tensor cu_q,torch::Tensor seqk,std::vector<int64_t>st){
MetaP m{};
if(meta.numel()==0)return m;
m.out=meta.data_ptr<int>();m.cu_q=cu_q.data_ptr<int>();m.seqk=seqk.data_ptr<int>();
TORCH_CHECK(st.size()==16,"c6 meta statics");
m.B=st[0];m.qpk=st[1];m.num_head=st[2];m.num_sm=st[3];m.nss=st[4];m.BM=st[5];m.BN=st[6];m.packgqa=st[7];
m.sort=st[8];m.causal=st[9];m.max_l2=st[10];m.off_m=st[11];m.off_vb=st[12];m.off_nh=st[13];m.off_sem=st[14];m.nomargin=st[15];
return m;
}
__global__ void pre_kernel(Params p,uint8_t*__restrict__ q8,MetaP mp){
"""+_d67+r"""const int rowb=p.hkv*D;
"""+_d68+r"""*reinterpret_cast<uint16_t*>(q8+((size_t)tok*p.hq+row)*D+2*lane)=(uint16_t)(to_e4m3(a)|(to_e4m3(c)<<8));
"""+_d69+r"""
void pre(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
"""+_d70+r"""a9_pdl(pre_kernel,dim3(T+(mp.out?1:0)),dim3(threads),0,at::cuda::getCurrentCUDAStream(),p,reinterpret_cast<uint8_t*>(q8.data_ptr()),mp);
}





#define FR 144
#define FST 4
#define FSTAGE_B (2 * 32 * FR)
__device__ __forceinline__ void bar_sync(int id,int n){asm volatile("bar.sync %0, %1;" :: "r"(id),"r"(n));}
template<int NT,int NWX=8>
__global__ void __launch_bounds__(NWX*32,1)full_kernel(Params p){
constexpr int FSX=NWX==12?3:FST;
constexpr int GW=(NT==1)?2:4;
constexpr int NSUB=NWX/GW;
const int split=blockIdx.x,b=blockIdx.y,pair=blockIdx.z;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
const int hl=warp&1;
const int tg=(NT==1)?0:((warp>>1)&1);
const int sub=warp/GW;
const int wig=warp%GW;
const int kvh=pair*2+hl;
const int L=p.L;
const int seq=p.seq_lens[b];
const int hi=seq+L;
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const int rowb=p.hkv*D;
const int c0k=split*NSUB*p.chunk;
const int c1k=min(hi,c0k+NSUB*p.chunk);
if(c0k>=hi)return;
const int kw0=c0k+sub*p.chunk;
const int kw1=min(hi,kw0+p.chunk);

int prow[FSX-1];
{
const int nt0=kw0<kw1?(kw1-kw0+31)/32:0;
const int*pt0=p.page_table+(size_t)b*p.max_pages;
#pragma unroll
for(int t2=0;t2<FSX-1;t2++){
const int pos=kw0+t2*32+lane;
prow[t2]= -1;
if(warp%GW==0&&t2<nt0&&pos<kw1)prow[t2]=p.page==1?pt0[pos]:pt0[pos/p.page]*p.page+pos%p.page;
}
}

__shared__ __align__(16)__half qs[2][8*G*D];
extern __shared__ __align__(16)uint8_t ring[];
uint8_t*myring=ring+sub*FSX*FSTAGE_B;
const int ntile=kw0<kw1?(kw1-kw0+31)/32:0;
const int*pt=p.page_table+(size_t)b*p.max_pages;
auto rowof=[&](int it)->int{
int pos=kw0+it*32+lane;
if(it>=ntile||pos>=kw1)return-1;
return p.page==1?pt[pos]:pt[pos/p.page]*p.page+pos%p.page;
};


__shared__ int ptq[NSUB][8][32];
constexpr int PF=FSX-1;
if(wig==0)
for(int t2=0;t2<PF;t2++)ptq[sub][t2][lane]=prow[t2];
bar_sync(1+sub,32*GW);
const int gl=wig*32+lane;
auto issue=[&](int it){
if(it<ntile){
int myrow=ptq[sub][it&7][lane];
if(wig==0){
const int tf=it+PF,pos=kw0+tf*32+lane;
int*dst= &ptq[sub][tf&7][lane];
if(p.page==1&&tf<ntile&&pos<kw1)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)),"l"(pt+pos));
else
*dst=rowof(tf);
}
uint8_t*stg=myring+(it%FSX)*FSTAGE_B;
if constexpr(NT==1&&NWX==8){
constexpr int NI=512/(32*GW)/2;
const int kq=gl>>3,piece=gl&7;
#pragma unroll
for(int i=0;i<NI;i++){
const int key=i*(4*GW)+kq;
const int row=__shfl_sync(0xffffffffu,myrow,key);
const bool valid=row>=0;
const size_t off=(size_t)(valid?row:0)*rowb+pair*2*D+piece*16;
uint8_t*dk=stg+key*FR+piece*16;
cp16(dk,p.kc+off,valid);
cp16(dk+32*FR,p.vc+off,valid);
}
}else{
#pragma unroll
for(int i=0;i<512/(32*GW);i++){
const int P=i*32*GW+gl;
const int key=(P>>3)&31,mat=P>>8,piece=P&7;
int row=__shfl_sync(0xffffffffu,myrow,key);
bool valid=row>=0;
const uint8_t*src=(mat?p.vc:p.kc)+(size_t)(valid?row:0)*rowb+pair*2*D+piece*16;
cp16(stg+mat*32*FR+key*FR+piece*16,src,valid);
}
}
}
cp_commit();
};

const bool early=c1k<=seq;
if(early){
#pragma unroll
for(int s=0;s<FSX-1;s++)issue(s);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;");
uint4 xr[4];
{
const int qkv_w0=(2*p.hq+2*p.hkv)*D,sub=lane>>3,d0=8*(lane&7);
#pragma unroll
for(int i=0;i<4;i++){
const int row=4*(warp+8*i)+sub;
if(row<2*L*G){
const int hh=row/(L*G),rr=row%(L*G),j=rr/G,h=rr%G;
xr[i]= *reinterpret_cast<const uint4*>(p.qkv+(size_t)(b*L+j)*qkv_w0+((pair*2+hh)*G+h)*D+d0);
}
}
}
const float kscale= *p.k_scale,vscale= *p.v_scale;
{
const int l8=lane&7,sub=lane>>3,d0=8*l8;
#pragma unroll
for(int i=0;i<4;i++){
const int row=4*(warp+8*i)+sub;
if(4*(warp+8*i)>=2*L*G)break;
const bool ok=row<2*L*G;
const int hh=row/(L*G),rr=row%(L*G),j=rr/G;
"""+_d71+r"""for(int e=0;e<4;e++){
float a=x[2*e]*r,c=x[2*e+1]*r;
hv[e]=pack_h2(a,c);
}
*reinterpret_cast<uint4*>(&qs[hh][rr*D+d0])=make_uint4(hv[0],hv[1],hv[2],hv[3]);
}
}
if(c1k>seq){
for(int row=warp;row<2*L;row+=8){
int hh=row/L,j=row%L;
int kv=pair*2+hh;
const __nv_bfloat16*src=p.qkv+(size_t)(b*L+j)*qkv_w+(p.hq+kv)*D;
"""+_d72+r"""float r=rsqrtf(ss*(1.f/D)+1e-5f);
size_t rowoff=(size_t)p.cache_loc[b*L+j]*rowb+kv*D;
"""+_d73+r"""__syncthreads();


uint32_t qb[NT][4][2];
#pragma unroll
for(int n=0;n<NT;n++){
int j=min(tg*NT+n,L-1);
const __half*qr=qs[hl]+(j*G+g)*D;
#pragma unroll
for(int ks=0;ks<4;ks++){
uint2 x= *reinterpret_cast<const uint2*>(qr+16*ks+4*t);
qb[n][ks][0]=x.x;qb[n][ks][1]=x.y;
}
}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
float m_[NT][2],l_[NT][2],o[NT][4][4];
#pragma unroll
for(int n=0;n<NT;n++){
m_[n][0]=m_[n][1]=NEG;l_[n][0]=l_[n][1]=0.f;
#pragma unroll
for(int dt=0;dt<4;dt++)o[n][dt][0]=o[n][dt][1]=o[n][dt][2]=o[n][dt][3]=0.f;
}

if(!early){
#pragma unroll
for(int s=0;s<FSX-1;s++)issue(s);
}

for(int it=0;it<ntile;it++){
cp_wait<FSX-2>();
bar_sync(1+sub,32*GW);
issue(it+FSX-1);
const uint8_t*kt=myring+(it%FSX)*FSTAGE_B+hl*D;
const uint8_t*vt=kt+32*FR;
const int kb=kw0+it*32;

uint32_t ka[2][4][4];
#pragma unroll
"""+_d74+r"""
uint32_t va[2][4][4];
#pragma unroll
for(int mt=0;mt<2;mt++)
"""+_d75+r"""#pragma unroll
for(int n=0;n<NT;n++){
const int j=tg*NT+n;
if(j>=L)break;
const int qp=seq+j;
if(kb>qp)break;
float s[2][4];
#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][0]=s[mt][1]=s[mt][2]=s[mt][3]=0.f;
#pragma unroll
for(int ks=0;ks<4;ks++)mma16(s[mt],ka[mt][ks],qb[n][ks][0],qb[n][ks][1]);
}
const bool edge=(kb+32>qp+1)||(kb+32>kw1);
float sum0=0.f,sum1=0.f;
if(!edge){
float mx0=fmaxf(fmaxf(s[0][0],s[0][2]),fmaxf(s[1][0],s[1][2]));
float mx1=fmaxf(fmaxf(s[0][1],s[0][3]),fmaxf(s[1][1],s[1][3]));
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
float nm0=fmaxf(m_[n][0],mx0*sl2),nm1=fmaxf(m_[n][1],mx1*sl2);
if(__any_sync(0xffffffffu,nm0>m_[n][0]||nm1>m_[n][1])){
float c0=ex2(m_[n][0]-nm0),c1=ex2(m_[n][1]-nm1);
l_[n][0]*=c0;l_[n][1]*=c1;
#pragma unroll
for(int dt=0;dt<4;dt++){o[n][dt][0]*=c0;o[n][dt][1]*=c1;o[n][dt][2]*=c0;o[n][dt][3]*=c1;}
m_[n][0]=nm0;m_[n][1]=nm1;
}
const float b0= -m_[n][0],b1= -m_[n][1];
"""+_d76+r"""float mx0=NEG,mx1=NEG;
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hh=0;hh<2;hh++){
int key=kb+mt*16+g+hh*8;
bool ok=key<=qp&&key<kw1;
float v0=ok?s[mt][2*hh]*sl2:NEG;
float v1=ok?s[mt][2*hh+1]*sl2:NEG;
s[mt][2*hh]=v0;s[mt][2*hh+1]=v1;
mx0=fmaxf(mx0,v0);mx1=fmaxf(mx1,v1);
}
#pragma unroll
for(int m=4;m<32;m<<=1){
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,m));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,m));
}
float nm0=fmaxf(m_[n][0],mx0),nm1=fmaxf(m_[n][1],mx1);
float c0=ex2(m_[n][0]-nm0),c1=ex2(m_[n][1]-nm1);
m_[n][0]=nm0;m_[n][1]=nm1;
l_[n][0]*=c0;l_[n][1]*=c1;
#pragma unroll
for(int dt=0;dt<4;dt++){o[n][dt][0]*=c0;o[n][dt][1]*=c1;o[n][dt][2]*=c0;o[n][dt][3]*=c1;}
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
for(int hh=0;hh<2;hh++){
float e0=s[mt][2*hh]<=0.5f*NEG?0.f:ex2(s[mt][2*hh]-nm0);
float e1=s[mt][2*hh+1]<=0.5f*NEG?0.f:ex2(s[mt][2*hh+1]-nm1);
s[mt][2*hh]=e0;s[mt][2*hh+1]=e1;
sum0+=e0;sum1+=e1;
}
}
l_[n][0]+=sum0;
l_[n][1]+=sum1;
"""+_d77+r"""for(int dt=0;dt<4;dt++)mma16(o[n][dt],va[mt][dt],pb0,pb1);
}
}
}
cp_wait<0>();
const int R=L*G;
if constexpr(NT==1){

__syncthreads();
float*mrg=reinterpret_cast<float*>(ring);
float*my=mrg+(sub*2+hl)*G*66;
float l0=l_[0][0],l1=l_[0][1];
"""+_d78+r"""my[r0*66+8*g+dt]=o[0][dt][0];my[r1*66+8*g+dt]=o[0][dt][1];
my[r0*66+8*g+4+dt]=o[0][dt][2];my[r1*66+8*g+4+dt]=o[0][dt][3];
}
if(g==0){my[r0*66+64]=m_[0][0];my[r0*66+65]=l0;my[r1*66+64]=m_[0][1];my[r1*66+65]=l1;}
__syncthreads();
if constexpr(NWX>8){if(tid>=256)return;}
const int hh=tid>>7,r=(tid>>4)&7,d0=(tid&15)*4;
float M=NEG;
"""+_d79+r"""const float*src=mrg+((w*2+hh)*G+r)*66;
const float sc=ex2(src[64]-M);
lsum+=src[65]*sc;
#pragma unroll
for(int i=0;i<4;i++)acc[i]+=src[d0+i]*sc;
}
const size_t bb=(((size_t)b*p.hkv+pair*2+hh)*p.splits+split)*R+r;
"""+_d80+r"""if(kw0>=hi)return;
const int sidx=split*NSUB+sub;
const size_t base=(((size_t)b*p.hkv+kvh)*p.splits+sidx)*R;
#pragma unroll
for(int n=0;n<NT;n++){
const int j=tg*NT+n;
if(j>=L)break;
float l0=l_[n][0],l1=l_[n][1];
#pragma unroll
for(int m=4;m<32;m<<=1){
l0+=__shfl_xor_sync(0xffffffffu,l0,m);
l1+=__shfl_xor_sync(0xffffffffu,l1,m);
}
int r0=j*G+2*t,r1=r0+1;
float4*d0=reinterpret_cast<float4*>(p.part_o+(base+r0)*D+8*g);
float4*d1=reinterpret_cast<float4*>(p.part_o+(base+r1)*D+8*g);
d0[0]=make_float4(o[n][0][0],o[n][1][0],o[n][2][0],o[n][3][0]);
d0[1]=make_float4(o[n][0][2],o[n][1][2],o[n][2][2],o[n][3][2]);
d1[0]=make_float4(o[n][0][1],o[n][1][1],o[n][2][1],o[n][3][1]);
d1[1]=make_float4(o[n][0][3],o[n][1][3],o[n][2][3],o[n][3][3]);
if(g==0){
reinterpret_cast<float2*>(p.part_ml)[base+r0]=make_float2(m_[n][0],l0);
reinterpret_cast<float2*>(p.part_ml)[base+r1]=make_float2(m_[n][1],l1);
}
}
}




void attention_full(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor page_table,
torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor out,
int64_t B,int64_t L,int64_t hq,int64_t hkv,int64_t page,int64_t subchunk,
int64_t nsplit,int64_t s_tot,double qk_factor,double sm_scale){
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=nullptr;
p.cache_loc=cache_loc.data_ptr<int64_t>();
"""+_d81+r"""p.part_o=part_o.data_ptr<float>();
p.part_ml=part_ml.data_ptr<float>();
p.B=B;p.L=L;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
p.window=0;p.chunk=subchunk;p.splits=s_tot;p.s_tot=s_tot;
p.rope_theta=0.f;p.qk_factor=qk_factor;p.sm_scale=sm_scale;
auto stream=at::cuda::getCurrentCUDAStream();
int smem=(L==1?4:2)*FST*FSTAGE_B;
dim3 grid(nsplit,B,hkv/2);
if(L==1&&B>=2){
constexpr int smem12=6*3*FSTAGE_B;
static bool init12=false;
if(!init12){cudaFuncSetAttribute(full_kernel<1,12>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem12);init12=true;}
p.splits=nsplit;
a9_pdl(full_kernel<1,12>,grid,dim3(12*32),smem12,stream,p);
p.chunk=subchunk*6;
}else if(L==1){
static bool init=false;
if(!init){cudaFuncSetAttribute(full_kernel<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);init=true;}
p.splits=nsplit;
a9_pdl(full_kernel<1>,grid,dim3(256),smem,stream,p);
p.chunk=subchunk*4;
}else{
static bool init=false;
if(!init){cudaFuncSetAttribute(full_kernel<4>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);init=true;}
a9_pdl(full_kernel<4>,grid,dim3(256),smem,stream,p);
}
dim3 cgrid(hq,B*L);
launch_combine(cgrid,stream,p,reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}







#define VST 8







#define R4ST 4
#define F4ST 3
#define T4RAW 16384
#define T4F16 8192
__device__ __forceinline__ uint64_t gdesc4(const void*p,uint32_t lbo,uint32_t sbo){
uint32_t a=(uint32_t)__cvta_generic_to_shared(p);
return(uint64_t)((a>>4)&0x3FFF)|((uint64_t)((lbo>>4)&0x3FFF)<<16)|((uint64_t)((sbo>>4)&0x3FFF)<<32);
}
__device__ __forceinline__ void mb_init(uint64_t*b,int n){
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(b)),"r"(n));
}
__device__ __forceinline__ void mb_wait(uint64_t*b,int parity){
asm volatile("{ .reg .pred p; WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1; @!p bra WAIT_%=; }"
:: "r"((uint32_t)__cvta_generic_to_shared(b)),"r"(parity): "memory");
}
__device__ __forceinline__ void wg_fence4(){asm volatile("wgmma.fence.sync.aligned;" ::: "memory");}
#define W4_S(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %36, pf, 1, 1, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %33, %37, pt, 1, 1, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %34, %38, pt, 1, 1, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %35, %39, pt, 1, 1, 0, 0;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "l"(DA[0]), "l"(DA[1]), "l"(DA[2]), "l"(DA[3]), "l"(DB[0]), "l"(DB[1]), "l"(DB[2]), "l"(DB[3]) : "memory")
#define W4_PV(D, A, DB) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %48, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %49, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %50, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %51, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "l"(DB[0]), "l"(DB[1]), "l"(DB[2]), "l"(DB[3]) : "memory")

#define W5_S8(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %34, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %33, %35, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]) : "memory")
#define N5ST 6
#define S5SLOT 32768




__global__ void __launch_bounds__(256)comb_sv16(Params p,__nv_bfloat16*__restrict__ out){
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int kvh=blockIdx.x,bj=blockIdx.y;
const int b=bj/p.L,j=bj%p.L;
const int h=kvh*G+warp,r=j*G+warp,R=p.L*G;
const int seq=p.seq_lens[b];
const int hi=seq+p.L;
const int lo=p.window?max(0,seq-p.window+1):0;
const int ns=(hi-lo+p.chunk-1)/p.chunk;
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const float2 gv=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
p.qkv+(size_t)bj*qkv_w+(p.hq+2*p.hkv)*D+h*D+2*lane));
const float vsc= *p.v_scale;
asm volatile("griddepcontrol.wait;" ::: "memory");
const size_t base=((size_t)b*p.hkv+kvh)*p.splits;
const float2*ml=reinterpret_cast<const float2*>(p.part_ml);
float M=NEG,lsum=0.f,a0=0.f,a1=0.f;
constexpr int CU=8;
float2 v2[2*CU],ov2[2*CU];
#pragma unroll
for(int u=0;u<2*CU;u++){
if(u<ns){
v2[u]=ml[(base+u)*R+r];
ov2[u]= *reinterpret_cast<const float2*>(p.part_o+((base+u)*R+r)*D+2*lane);
}else{
v2[u]=make_float2(NEG,0.f);ov2[u]=make_float2(0.f,0.f);
}
}
for(int s0=0;s0<ns;s0+=CU){
float2 v[CU],ov[CU];
#pragma unroll
for(int u=0;u<CU;u++){
const int s=s0+u;
if(s0<2*CU){
v[u]=s0==0?v2[u]:v2[CU+u];ov[u]=s0==0?ov2[u]:ov2[CU+u];
}else if(s<ns){
v[u]=ml[(base+s)*R+r];
ov[u]= *reinterpret_cast<const float2*>(p.part_o+((base+s)*R+r)*D+2*lane);
}else{
v[u]=make_float2(NEG,0.f);ov[u]=make_float2(0.f,0.f);
}
}
float bm=M;
#pragma unroll
for(int u=0;u<CU;u++)bm=fmaxf(bm,v[u].x);
const float c=ex2(M-bm);
lsum*=c;a0*=c;a1*=c;
#pragma unroll
for(int u=0;u<CU;u++){
const float w=ex2(v[u].x-bm);
lsum+=v[u].y*w;a0+=ov[u].x*w;a1+=ov[u].y*w;
}
M=bm;
}
const float inv=vsc/lsum;
a0*=inv;a1*=inv;
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float rn=rsqrtf(ss*(1.f/D)+1e-5f);
*reinterpret_cast<__nv_bfloat162*>(out+(size_t)bj*p.hq*D+h*D+2*lane)=
__floats2bfloat162_rn(a0*rn/(1.f+__expf(-gv.x)),a1*rn/(1.f+__expf(-gv.y)));
}
static void launch_comb_sv16(dim3 grid,cudaStream_t st,const Params&p,__nv_bfloat16*out){
"""+_d66+r"""cudaLaunchKernelEx(&cfg,comb_sv16,p,out);
}





#define SVT 16384
#define SVF 8192
#define SV_MAXT 9
#define SV_MRG (2 * 128 * 36 * 4)
__device__ __forceinline__ void cp_mb_noinc(uint64_t*b){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"((uint32_t)__cvta_generic_to_shared(b)): "memory");
}







#define VSL_MAXC 4
#define VSL_CH 32768
#define VSL_SLOT 32768
#define VSL_SMEM(nc) ((nc) * VSL_CH + 1024 + 1024 + 2 * VSL_SLOT + 4096 + 8192)
#define VSL_S128(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %66, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %65, %67, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]) : "memory")
#define VSL_S128E(D, E, DA, DB, DE) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %68, %70, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %69, %71, pt, 1, 1;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%64,%65,%66,%67}, %68, %72, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%64,%65,%66,%67}, %69, %73, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(E[0]), "+f"(E[1]), "+f"(E[2]), "+f"(E[3]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]), "l"(DE[0]), "l"(DE[1]) : "memory")
#define VSL_PV9(D, A, AE, DB, DBE) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %68, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %69, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %70, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %71, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%48,%49,%50,%51}, %72, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%52,%53,%54,%55}, %73, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%56,%57,%58,%59}, %74, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%60,%61,%62,%63}, %75, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %76, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "r"(A[4][0]), "r"(A[4][1]), "r"(A[4][2]), "r"(A[4][3]), "r"(A[5][0]), "r"(A[5][1]), "r"(A[5][2]), "r"(A[5][3]), "r"(A[6][0]), "r"(A[6][1]), "r"(A[6][2]), "r"(A[6][3]), "r"(A[7][0]), "r"(A[7][1]), "r"(A[7][2]), "r"(A[7][3]), "r"(AE[0]), "r"(AE[1]), "r"(AE[2]), "r"(AE[3]), "l"(DB[0]), "l"(DB[1]), "l"(DB[2]), "l"(DB[3]), "l"(DB[4]), "l"(DB[5]), "l"(DB[6]), "l"(DB[7]), "l"(DBE) : "memory")
#define VSL_FENCE64(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]), "+f"(X[4]), "+f"(X[5]), "+f"(X[6]), "+f"(X[7]), "+f"(X[8]), "+f"(X[9]), "+f"(X[10]), "+f"(X[11]), "+f"(X[12]), "+f"(X[13]), "+f"(X[14]), "+f"(X[15]), "+f"(X[16]), "+f"(X[17]), "+f"(X[18]), "+f"(X[19]), "+f"(X[20]), "+f"(X[21]), "+f"(X[22]), "+f"(X[23]), "+f"(X[24]), "+f"(X[25]), "+f"(X[26]), "+f"(X[27]), "+f"(X[28]), "+f"(X[29]), "+f"(X[30]), "+f"(X[31]), "+f"(X[32]), "+f"(X[33]), "+f"(X[34]), "+f"(X[35]), "+f"(X[36]), "+f"(X[37]), "+f"(X[38]), "+f"(X[39]), "+f"(X[40]), "+f"(X[41]), "+f"(X[42]), "+f"(X[43]), "+f"(X[44]), "+f"(X[45]), "+f"(X[46]), "+f"(X[47]), "+f"(X[48]), "+f"(X[49]), "+f"(X[50]), "+f"(X[51]), "+f"(X[52]), "+f"(X[53]), "+f"(X[54]), "+f"(X[55]), "+f"(X[56]), "+f"(X[57]), "+f"(X[58]), "+f"(X[59]), "+f"(X[60]), "+f"(X[61]), "+f"(X[62]), "+f"(X[63]) :: "memory")
#define VSL_FENCE32(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]), "+f"(X[4]), "+f"(X[5]), "+f"(X[6]), "+f"(X[7]), "+f"(X[8]), "+f"(X[9]), "+f"(X[10]), "+f"(X[11]), "+f"(X[12]), "+f"(X[13]), "+f"(X[14]), "+f"(X[15]), "+f"(X[16]), "+f"(X[17]), "+f"(X[18]), "+f"(X[19]), "+f"(X[20]), "+f"(X[21]), "+f"(X[22]), "+f"(X[23]), "+f"(X[24]), "+f"(X[25]), "+f"(X[26]), "+f"(X[27]), "+f"(X[28]), "+f"(X[29]), "+f"(X[30]), "+f"(X[31]) :: "memory")
#define VSL_FENCE4(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]) :: "memory")
#define VSL_FENCEU32(X) asm volatile("" : "+r"(X[0][0]), "+r"(X[0][1]), "+r"(X[0][2]), "+r"(X[0][3]), "+r"(X[1][0]), "+r"(X[1][1]), "+r"(X[1][2]), "+r"(X[1][3]), "+r"(X[2][0]), "+r"(X[2][1]), "+r"(X[2][2]), "+r"(X[2][3]), "+r"(X[3][0]), "+r"(X[3][1]), "+r"(X[3][2]), "+r"(X[3][3]), "+r"(X[4][0]), "+r"(X[4][1]), "+r"(X[4][2]), "+r"(X[4][3]), "+r"(X[5][0]), "+r"(X[5][1]), "+r"(X[5][2]), "+r"(X[5][3]), "+r"(X[6][0]), "+r"(X[6][1]), "+r"(X[6][2]), "+r"(X[6][3]), "+r"(X[7][0]), "+r"(X[7][1]), "+r"(X[7][2]), "+r"(X[7][3]) :: "memory")
#define VSL_FENCEU4(X) asm volatile("" : "+r"(X[0]), "+r"(X[1]), "+r"(X[2]), "+r"(X[3]) :: "memory")
#define VSL_WAIT(N) asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory")

#define W5_S8N32(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %18, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %17, %19, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]) : "memory")
#define W2_PV(D, A, DB) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %40, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %41, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "l"(DB[0]), "l"(DB[1]) : "memory")


#define S4VB 4096






#define SVC_K 8192
#define SVC_VB 4096
#define SVC_FR (64 * 68)
#define SVC_SMEM (SVC_K + 8192 + 4 * SVC_VB + 4096 + 512 + 512 + 2048 + 2048 + 12288)
#define W5_S8N8(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %6, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %5, %7, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]) : "memory")
#define W1_PV(D, A, DB) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "l"(DB) : "memory")
__device__ __forceinline__ void svx_bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;" :: "r"(id),"r"(n): "memory");}
#define SVX_S128(D, DA, DB) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %66, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %65, %67, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]) : "memory")
#define SVX_S128E(D, E, DA, DB, DE) asm volatile("{\n .reg .pred pf, pt;\n setp.ne.b32 pf, 0, 0;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %68, %70, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %69, %71, pt, 1, 1;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%64,%65,%66,%67}, %68, %72, pf, 1, 1;\n wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%64,%65,%66,%67}, %69, %73, pt, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(E[0]), "+f"(E[1]), "+f"(E[2]), "+f"(E[3]) : "l"(DA[0]), "l"(DA[1]), "l"(DB[0]), "l"(DB[1]), "l"(DE[0]), "l"(DE[1]) : "memory")
#define SVX_PV8(D, A, DB) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %64, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %65, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %66, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %67, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%48,%49,%50,%51}, %68, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%52,%53,%54,%55}, %69, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%56,%57,%58,%59}, %70, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%60,%61,%62,%63}, %71, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "r"(A[4][0]), "r"(A[4][1]), "r"(A[4][2]), "r"(A[4][3]), "r"(A[5][0]), "r"(A[5][1]), "r"(A[5][2]), "r"(A[5][3]), "r"(A[6][0]), "r"(A[6][1]), "r"(A[6][2]), "r"(A[6][3]), "r"(A[7][0]), "r"(A[7][1]), "r"(A[7][2]), "r"(A[7][3]), "l"(DB[0]), "l"(DB[1]), "l"(DB[2]), "l"(DB[3]), "l"(DB[4]), "l"(DB[5]), "l"(DB[6]), "l"(DB[7]) : "memory")
#define SVX_PV9(D, A, AE, DB, DBE) asm volatile("{\n .reg .pred pt;\n setp.eq.b32 pt, 0, 0;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %68, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%36,%37,%38,%39}, %69, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%40,%41,%42,%43}, %70, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%44,%45,%46,%47}, %71, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%48,%49,%50,%51}, %72, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%52,%53,%54,%55}, %73, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%56,%57,%58,%59}, %74, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%60,%61,%62,%63}, %75, pt, 1, 1, 1;\n wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%64,%65,%66,%67}, %76, pt, 1, 1, 1;\n wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n}\n" : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]) : "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]), "r"(A[2][0]), "r"(A[2][1]), "r"(A[2][2]), "r"(A[2][3]), "r"(A[3][0]), "r"(A[3][1]), "r"(A[3][2]), "r"(A[3][3]), "r"(A[4][0]), "r"(A[4][1]), "r"(A[4][2]), "r"(A[4][3]), "r"(A[5][0]), "r"(A[5][1]), "r"(A[5][2]), "r"(A[5][3]), "r"(A[6][0]), "r"(A[6][1]), "r"(A[6][2]), "r"(A[6][3]), "r"(A[7][0]), "r"(A[7][1]), "r"(A[7][2]), "r"(A[7][3]), "r"(AE[0]), "r"(AE[1]), "r"(AE[2]), "r"(AE[3]), "l"(DB[0]), "l"(DB[1]), "l"(DB[2]), "l"(DB[3]), "l"(DB[4]), "l"(DB[5]), "l"(DB[6]), "l"(DB[7]), "l"(DBE) : "memory")
__global__ void __launch_bounds__(512,1)svc_kernel(Params p){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int split=blockIdx.x,b=blockIdx.y,kvh=blockIdx.z;
"""+_d82+r"""__shared__ __align__(16)float rcv[16][4][68];
"""+_d83+r"""int seq;asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(seq): "l"(p.seq_lens+b): "memory");
const int qkv_w=(2*p.hq+2*p.hkv)*D;
uint32_t nkr=0u,nvr=0u;long long nloc=0;
if(warp<L){
const __nv_bfloat16*s0=p.qkv+(size_t)(b*L+warp)*qkv_w+(p.hq+kvh)*D;
asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(nkr): "l"(s0+2*lane));
asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(nvr): "l"(s0+p.hkv*D+2*lane));
nloc=p.cache_loc[b*L+warp];
}
const int qr=4*warp+(lane>>3),l8=lane&7;
uint4 xr=make_uint4(0u,0u,0u,0u);
if(qr<L*G)xr= *reinterpret_cast<const uint4*>(p.qkv+(size_t)(b*L+(qr>>3))*qkv_w+(kvh*G+(qr&7))*D+8*l8);
const long long posl=(p.rope_theta>0.f&&warp<L)?p.positions[b*L+warp]:0;
const float kscale= *p.k_scale,vscale= *p.v_scale;
const float rinv=(p.rope_theta>0.f&&warp<L)?1.f/powf(p.rope_theta,(float)(2*lane)/D):0.f;
const int frow=4*split+warp;
uint32_t gr=0u;
if(warp<4&&frow<L*G)
asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(gr): "l"(p.qkv+(size_t)(b*L+(frow>>3))*qkv_w+(p.hq+2*p.hkv)*D
+(kvh*G+(frow&7))*D+2*lane));
__syncthreads();
"""+_d84+_d85+r"""cp16(tv+gkey*64+gpiece*16,p.vc+ro,valid);
"""+_d86+r"""if(p.rope_theta>0.f&&warp<L){
float sn,cs;
rope_sincos((float)posl*rinv,&sn,&cs);
rsc4[warp][lane]=make_float2(cs,sn);
}
__syncthreads();
{
float x[8];
"""+_d87+r"""if(qr<L*G){
const int j=qr>>3;
"""+_d88+r"""uint8_t*qd=qt+((qr>>3)*4+(l8>>1))*128+(qr&7)*16+(l8&1)*8;
*reinterpret_cast<uint2*>(qd)=make_uint2(lo2,hi2);
}
}
"""+_d89+r"""const float2 r2=rsc4[j][lane];
"""+_d90+r"""p.kc[rowoff+2*lane]=kb0;p.kc[rowoff+2*lane+1]=kb1;
p.vc[rowoff+2*lane]=vb0;p.vc[rowoff+2*lane+1]=vb1;
const int keyj=seq+j-k0;
if(keyj>=0&&seq+j<k1){
const int d=2*lane;
uint8_t*kd=tk+((keyj>>3)*4+(d>>4))*128+(keyj&7)*16+(d&15);
kd[0]=kb0;kd[1]=kb1;
uint8_t*vd=tv+keyj*64+d;
vd[0]=vb0;vd[1]=vb1;
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();


"""+_d91+r"""const int key=i>>2,q4=i&3,sl=key>>5,kk=key&31;
const uint4 w0= *reinterpret_cast<const uint4*>(tv+key*64+q4*16);
"""+_d92+r"""const int qp0=seq+2*wq,qp1=qp0+1;
const int lw0=p.window?qp0-p.window+1:0,lw1=p.window?qp1-p.window+1:0;
const int hw0=min(qp0,k1-1),hw1=min(qp1,k1-1);
float sx[64];
float se[4]={0.f,0.f,0.f,0.f};
"""+_d93+r"""float mx0=NEG,mx1=NEG;
#pragma unroll
for(int j=0;j<16;j++)
#pragma unroll
for(int e=0;e<2;e++){
const int key=k0+8*j+2*t+e;
const float v0=(key>=lw0&&key<=hw0)?sx[4*j+e]:NEG;
const float v1=(key>=lw1&&key<=hw1)?sx[4*j+2+e]:NEG;
sx[4*j+e]=v0;sx[4*j+2+e]=v1;
mx0=fmaxf(mx0,v0);mx1=fmaxf(mx1,v1);
}
if(edge){
#pragma unroll
for(int e=0;e<2;e++){
const int key=lo+2*t+e;
const bool in=2*t+e<E;
const float v0=(in&&key>=lw0)?se[e]:NEG;
const float v1=(in&&key>=lw1)?se[2+e]:NEG;
se[e]=v0;se[2+e]=v1;
mx0=fmaxf(mx0,v0);mx1=fmaxf(mx1,v1);
}
}
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,1));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,1));
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,2));
mx1=fmaxf(mx1,__shfl_xor_sync(0xffffffffu,mx1,2));
const float m0=mx0<=0.5f*NEG?NEG:mx0*sl2,m1=mx1<=0.5f*NEG?NEG:mx1*sl2;
const float b0=m0<=0.5f*NEG?0.f: -m0,b1=m1<=0.5f*NEG?0.f: -m1;
float l0[4],l1[4];
uint32_t pa[8][4];
#pragma unroll
for(int c4=0;c4<4;c4++){
l0[c4]=0.f;l1[c4]=0.f;
#pragma unroll
for(int jj=0;jj<4;jj++){
const int j=4*c4+jj;
sx[4*j]=ex2(fmaf(sx[4*j],sl2,b0));sx[4*j+1]=ex2(fmaf(sx[4*j+1],sl2,b0));
sx[4*j+2]=ex2(fmaf(sx[4*j+2],sl2,b1));sx[4*j+3]=ex2(fmaf(sx[4*j+3],sl2,b1));
l0[c4]+=sx[4*j]+sx[4*j+1];l1[c4]+=sx[4*j+2]+sx[4*j+3];
}
#pragma unroll
for(int h=0;h<2;h++){
const int ks=2*c4+h;
pa[ks][0]=pack_h2(sx[8*ks],sx[8*ks+1]);
pa[ks][1]=pack_h2(sx[8*ks+2],sx[8*ks+3]);
pa[ks][2]=pack_h2(sx[8*ks+4],sx[8*ks+5]);
pa[ks][3]=pack_h2(sx[8*ks+6],sx[8*ks+7]);
}
}
uint32_t pe[4]={0u,0u,0u,0u};
if(edge){
se[0]=ex2(fmaf(se[0],sl2,b0));se[1]=ex2(fmaf(se[1],sl2,b0));
se[2]=ex2(fmaf(se[2],sl2,b1));se[3]=ex2(fmaf(se[3],sl2,b1));
l0[0]+=se[0]+se[1];l1[0]+=se[2]+se[3];
pe[0]=pack_h2(se[0],se[1]);pe[1]=pack_h2(se[2],se[3]);
}
#pragma unroll
for(int c4=0;c4<4;c4++){
l0[c4]+=__shfl_xor_sync(0xffffffffu,l0[c4],1);l1[c4]+=__shfl_xor_sync(0xffffffffu,l1[c4],1);
l0[c4]+=__shfl_xor_sync(0xffffffffu,l0[c4],2);l1[c4]+=__shfl_xor_sync(0xffffffffu,l1[c4],2);
}
uint64_t dv[8];
#pragma unroll
for(int ks=0;ks<8;ks++)dv[ks]=gdesc4(vbuf+(ks>>1)*SVC_VB+(ks&1)*2048,1024,128);
bar_sync(9,512);
wg_fence4();
if(edge){
const uint64_t dve=gdesc4(evb,1024,128);
SVX_PV9(o,pa,pe,dv,dve);
}else{
SVX_PV8(o,pa,dv);
}
pm0=m0;pm1=m1;
pl0=l0[0]+l0[1]+l0[2]+l0[3];
pl1=l1[0]+l1[1]+l1[2]+l1[3];
}
}
float*stg=reinterpret_cast<float*>(smem);
if(warp<4){
#pragma unroll
for(int rr=0;rr<2;rr++){
const int row=16*warp+g+8*rr;
float*sr=stg+(row>>2)*(4*68)+(row&3)*68;
#pragma unroll
for(int q=0;q<4;q++)
*reinterpret_cast<float4*>(sr+16*t+4*q)=make_float4(o[8*q+2*rr],o[8*q+2*rr+1],o[8*q+4+2*rr],o[8*q+4+2*rr+1]);
if(t==0)*reinterpret_cast<float2*>(sr+64)=make_float2(rr?pm1:pm0,rr?pl1:pl0);
}
}
if(k0>=hi&&warp>=4)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
if(warp>=4){
const int u=tid-128;
for(int it=u;it<1024+64;it+=384){
const int row=it<1024?(it>>4):(it-1024),dst=row>>2;
uint32_t ra,rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb): "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(dst));
if(it<1024){
const int qd=it&15;
const float4 v= *reinterpret_cast<const float4*>(stg+dst*(4*68)+(row&3)*68+4*qd);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][row&3][4*qd])),"r"(dst));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rb): "memory");
}else{
const float2 v= *reinterpret_cast<const float2*>(stg+dst*(4*68)+(row&3)*68+64);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][row&3][64])),"r"(dst));
"""+_d94+r"""asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(16*4*264): "memory");
if(warp<4){
"""+_d95+r"""if(frow<L*G){
"""+_d96+r"""*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)(b*L+(frow>>3))*p.hq*D+(kvh*G+(frow&7))*D+2*lane)=
__floats2bfloat162_rn(a0*rn*sg0_,a1*rn*sg1_);
}
}
}

void attention_svc(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
"""+_d97+r"""TORCH_CHECK(L>=1&&L<=8&&hq==G*hkv&&window>0&&window<=2048,"svc: shape");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
"""+_d81+r"""p.part_o=nullptr;p.part_ml=nullptr;
p.B=B;p.L=L;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
p.window=window;p.chunk=128;p.splits=16;p.s_tot=16;
"""+_d98+r"""cudaFuncSetAttribute(svc_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,SVC_SMEM);
cudaFuncSetAttribute(svc_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(16,B,hkv);cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=SVC_SMEM;cfg.stream=stream;
"""+_d99+r"""const cudaError_t e=cudaLaunchKernelEx(&cfg,svc_kernel,p);
TORCH_CHECK(e==cudaSuccess,"svc launch: ",cudaGetErrorString(e));
}


#define SVHP_PIN64(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]), "+f"(X[4]), "+f"(X[5]), "+f"(X[6]), "+f"(X[7]), "+f"(X[8]), "+f"(X[9]), "+f"(X[10]), "+f"(X[11]), "+f"(X[12]), "+f"(X[13]), "+f"(X[14]), "+f"(X[15]), "+f"(X[16]), "+f"(X[17]), "+f"(X[18]), "+f"(X[19]), "+f"(X[20]), "+f"(X[21]), "+f"(X[22]), "+f"(X[23]), "+f"(X[24]), "+f"(X[25]), "+f"(X[26]), "+f"(X[27]), "+f"(X[28]), "+f"(X[29]), "+f"(X[30]), "+f"(X[31]), "+f"(X[32]), "+f"(X[33]), "+f"(X[34]), "+f"(X[35]), "+f"(X[36]), "+f"(X[37]), "+f"(X[38]), "+f"(X[39]), "+f"(X[40]), "+f"(X[41]), "+f"(X[42]), "+f"(X[43]), "+f"(X[44]), "+f"(X[45]), "+f"(X[46]), "+f"(X[47]), "+f"(X[48]), "+f"(X[49]), "+f"(X[50]), "+f"(X[51]), "+f"(X[52]), "+f"(X[53]), "+f"(X[54]), "+f"(X[55]), "+f"(X[56]), "+f"(X[57]), "+f"(X[58]), "+f"(X[59]), "+f"(X[60]), "+f"(X[61]), "+f"(X[62]), "+f"(X[63]) :: "memory")
#define SVHP_PIN32(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]), "+f"(X[4]), "+f"(X[5]), "+f"(X[6]), "+f"(X[7]), "+f"(X[8]), "+f"(X[9]), "+f"(X[10]), "+f"(X[11]), "+f"(X[12]), "+f"(X[13]), "+f"(X[14]), "+f"(X[15]), "+f"(X[16]), "+f"(X[17]), "+f"(X[18]), "+f"(X[19]), "+f"(X[20]), "+f"(X[21]), "+f"(X[22]), "+f"(X[23]), "+f"(X[24]), "+f"(X[25]), "+f"(X[26]), "+f"(X[27]), "+f"(X[28]), "+f"(X[29]), "+f"(X[30]), "+f"(X[31]) :: "memory")
#define SVHP_PIN4(X) asm volatile("" : "+f"(X[0]), "+f"(X[1]), "+f"(X[2]), "+f"(X[3]) :: "memory")
#define SVHP_PINU32(X) asm volatile("" : "+r"(X[0][0]), "+r"(X[0][1]), "+r"(X[0][2]), "+r"(X[0][3]), "+r"(X[1][0]), "+r"(X[1][1]), "+r"(X[1][2]), "+r"(X[1][3]), "+r"(X[2][0]), "+r"(X[2][1]), "+r"(X[2][2]), "+r"(X[2][3]), "+r"(X[3][0]), "+r"(X[3][1]), "+r"(X[3][2]), "+r"(X[3][3]), "+r"(X[4][0]), "+r"(X[4][1]), "+r"(X[4][2]), "+r"(X[4][3]), "+r"(X[5][0]), "+r"(X[5][1]), "+r"(X[5][2]), "+r"(X[5][3]), "+r"(X[6][0]), "+r"(X[6][1]), "+r"(X[6][2]), "+r"(X[6][3]), "+r"(X[7][0]), "+r"(X[7][1]), "+r"(X[7][2]), "+r"(X[7][3]) :: "memory")
#define SVHP_PINU4(X) asm volatile("" : "+r"(X[0]), "+r"(X[1]), "+r"(X[2]), "+r"(X[3]) :: "memory")
__global__ void __launch_bounds__(512,1)svh_kernel(Params p){
const int split=blockIdx.x,b=blockIdx.y;
const int kvh=p.s_tot==2?(int)(blockIdx.z>>1):(int)blockIdx.z,half=p.s_tot==2?(int)(blockIdx.z&1):0;
"""+_d82+r"""__shared__ __align__(16)float rcv[16][2][68];
"""+_d83+r"""int seq;asm volatile("ld.global.b32 %0, [%1];" : "=r"(seq): "l"(p.seq_lens+b): "memory");
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const int qr=4*warp+(lane>>3),l8=lane&7;
const int qtok=4*half+(qr>>3);
const bool qok=qr<32&&qtok<L;
const int frow=2*split+warp,ftok=4*half+(frow>>3);
const bool fok=warp<2&&ftok<L;
__syncthreads();

uint32_t nkr=0u,nvr=0u;long long nloc=0;
if(warp<L)nloc=p.cache_loc[b*L+warp];
uint4 xr=make_uint4(0u,0u,0u,0u);
const long long posl=(p.rope_theta>0.f&&warp<L)?p.positions[b*L+warp]:0;
const float kscale= *p.k_scale,vscale= *p.v_scale;
uint32_t gr=0u;
const float rinv=(p.rope_theta>0.f&&warp<L)?1.f/powf(p.rope_theta,(float)(2*lane)/D):0.f;
"""+_d84+r"""
"""+_d85+r"""cp16(tv+gkey*64+((gpiece^((gkey>>1)&3))<<4),p.vc+ro,valid);
"""+_d86+r"""}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(warp<L){
const __nv_bfloat16*s0=p.qkv+(size_t)(b*L+warp)*qkv_w+(p.hq+kvh)*D;
asm volatile("ld.global.b32 %0, [%1];" : "=r"(nkr): "l"(s0+2*lane): "memory");
asm volatile("ld.global.b32 %0, [%1];" : "=r"(nvr): "l"(s0+p.hkv*D+2*lane): "memory");
}
if(qok)asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(xr.x),"=r"(xr.y),"=r"(xr.z),"=r"(xr.w)
: "l"(p.qkv+(size_t)(b*L+qtok)*qkv_w+(kvh*G+(qr&7))*D+8*l8): "memory");
if(fok)asm volatile("ld.global.b32 %0, [%1];" : "=r"(gr): "l"(p.qkv+(size_t)(b*L+ftok)*qkv_w+(p.hq+2*p.hkv)*D
+(kvh*G+(frow&7))*D+2*lane): "memory");
if(k0<hi){
const int rowb=p.hkv*D;
float cs_nt=1.f,sn_nt=0.f;
if(p.rope_theta>0.f&&warp<L)rope_sincos((float)posl*rinv,&sn_nt,&cs_nt);
asm volatile("" ::: "memory");
"""+_d89+r"""const float2 r2=make_float2(cs_nt,sn_nt);
"""+_d90+r"""if(half==0){
p.kc[rowoff+2*lane]=kb0;p.kc[rowoff+2*lane+1]=kb1;
p.vc[rowoff+2*lane]=vb0;p.vc[rowoff+2*lane+1]=vb1;
}
const int keyj=seq+j-k0;
if(keyj>=0&&seq+j<k1){
const int d=2*lane;
uint8_t*kd=tk+((keyj>>3)*4+(d>>4))*128+(keyj&7)*16+(d&15);
kd[0]=kb0;kd[1]=kb1;
uint8_t*vd=tv+keyj*64+((((d>>4)^((keyj>>1)&3))<<4)|(d&15));
vd[0]=vb0;vd[1]=vb1;
}
}
if(p.rope_theta>0.f&&warp<L)rsc4[warp][lane]=make_float2(cs_nt,sn_nt);
__syncthreads();
{
float x[8];
"""+_d87+r"""if(qok){
const int j=qtok;
"""+_d88+r"""uint8_t*qd=qt+((2*(qr>>3))*4+(l8>>1))*128+(qr&7)*16+(l8&1)*8;
*reinterpret_cast<uint2*>(qd)=make_uint2(lo2,hi2);
}
}
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();


"""+_d91+r"""const int key=((i>>5)<<3)|(i&7),q4=(i>>3)&3,sl=key>>5,kk=key&31;
const uint4 w0= *reinterpret_cast<const uint4*>(tv+key*64+((q4^((key>>1)&3))<<4));
"""+_d92+r"""const int qp0=seq+4*half+wq;
const int lw0=p.window?qp0-p.window+1:0;
const int hw0=min(qp0,k1-1);
float sx[64];
float se[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int i=0;i<64;i++)sx[i]=0.f;
SVHP_PIN64(sx);SVHP_PIN4(se);
"""+_d93+r"""SVHP_PIN64(sx);SVHP_PIN4(se);

if(!(k0>=lw0&&k0+119<=hw0)){
#pragma unroll
for(int j=0;j<16;j++)
#pragma unroll
for(int e=0;e<2;e++){
const int key=k0+8*j+2*t+e;
sx[4*j+e]=(key>=lw0&&key<=hw0)?sx[4*j+e]:NEG;
}
}else if(k0+127>hw0){
#pragma unroll
for(int e=0;e<2;e++){
const int key=k0+120+2*t+e;
sx[60+e]=key<=hw0?sx[60+e]:NEG;
}
}
float mx0;
{
float t0[16];
#pragma unroll
for(int j=0;j<16;j++)t0[j]=fmaxf(sx[4*j],sx[4*j+1]);
#pragma unroll
for(int i=0;i<8;i++)t0[i]=fmaxf(t0[i],t0[i+8]);
#pragma unroll
for(int i=0;i<4;i++)t0[i]=fmaxf(t0[i],t0[i+4]);
t0[0]=fmaxf(t0[0],t0[2]);t0[1]=fmaxf(t0[1],t0[3]);
mx0=fmaxf(fmaxf(t0[0],t0[1]),NEG);
}
if(edge){
#pragma unroll
for(int e=0;e<2;e++){
const int key=lo+2*t+e;
const bool in=2*t+e<E;
const float v0=(in&&key>=lw0)?se[e]:NEG;
se[e]=v0;
mx0=fmaxf(mx0,v0);
}
}
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,1));
mx0=fmaxf(mx0,__shfl_xor_sync(0xffffffffu,mx0,2));
const float m0=mx0<=0.5f*NEG?NEG:mx0*sl2;
const float b0=m0<=0.5f*NEG?0.f: -m0;
float l0[4];
uint32_t pa[8][4];
#pragma unroll
for(int c4=0;c4<4;c4++){
l0[c4]=0.f;
#pragma unroll
for(int jj=0;jj<4;jj++){
const int j=4*c4+jj;
sx[4*j]=ex2(fmaf(sx[4*j],sl2,b0));sx[4*j+1]=ex2(fmaf(sx[4*j+1],sl2,b0));
l0[c4]+=sx[4*j]+sx[4*j+1];
}
#pragma unroll
for(int h=0;h<2;h++){
const int ks=2*c4+h;
pa[ks][0]=pack_h2(sx[8*ks],sx[8*ks+1]);
pa[ks][1]=0u;
pa[ks][2]=pack_h2(sx[8*ks+4],sx[8*ks+5]);
pa[ks][3]=0u;
}
}
uint32_t pe[4]={0u,0u,0u,0u};
if(edge){
se[0]=ex2(fmaf(se[0],sl2,b0));se[1]=ex2(fmaf(se[1],sl2,b0));
l0[0]+=se[0]+se[1];
pe[0]=pack_h2(se[0],se[1]);
}
#pragma unroll
for(int c4=0;c4<4;c4++){
l0[c4]+=__shfl_xor_sync(0xffffffffu,l0[c4],1);
l0[c4]+=__shfl_xor_sync(0xffffffffu,l0[c4],2);
}
uint64_t dv[8];
#pragma unroll
for(int ks=0;ks<8;ks++)dv[ks]=gdesc4(vbuf+(ks>>1)*SVC_VB+(ks&1)*2048,1024,128);
bar_sync(9,512);
SVHP_PIN32(o);SVHP_PINU32(pa);SVHP_PINU4(pe);
wg_fence4();
if(edge){
const uint64_t dve=gdesc4(evb,1024,128);
SVX_PV9(o,pa,pe,dv,dve);
}else{
SVX_PV8(o,pa,dv);
}
SVHP_PIN32(o);SVHP_PINU32(pa);SVHP_PINU4(pe);
pm0=m0;
pl0=l0[0]+l0[1]+l0[2]+l0[3];
}
}
float*stg=reinterpret_cast<float*>(smem);
if(warp<4){
const int row=8*warp+g;
float*sr=stg+(row>>1)*(2*68)+(row&1)*68;
#pragma unroll
for(int q=0;q<4;q++)
*reinterpret_cast<float4*>(sr+16*t+4*q)=make_float4(o[8*q],o[8*q+1],o[8*q+4],o[8*q+5]);
if(t==0)*reinterpret_cast<float2*>(sr+64)=make_float2(pm0,pl0);
}
if(k0>=hi&&warp>=4)asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
if(warp>=4){
const int u=tid-128;
for(int it=u;it<512+32;it+=384){
const int row=it<512?(it>>4):(it-512),dst=row>>1;
uint32_t ra,rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb): "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(dst));
if(it<512){
const int qd=it&15;
const float4 v= *reinterpret_cast<const float4*>(stg+dst*(2*68)+(row&1)*68+4*qd);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][row&1][4*qd])),"r"(dst));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(ra),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"r"(rb): "memory");
}else{
const float2 v= *reinterpret_cast<const float2*>(stg+dst*(2*68)+(row&1)*68+64);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][row&1][64])),"r"(dst));
"""+_d94+r"""asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(16*2*264): "memory");
if(warp<2){
asm volatile("" : "+r"(gr));
"""+_d95+r"""if(fok){
"""+_d96+r"""*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)(b*L+ftok)*p.hq*D+(kvh*G+(frow&7))*D+2*lane)=
__floats2bfloat162_rn(a0*rn*sg0_,a1*rn*sg1_);
}
}
}

void attention_svh(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
"""+_d97+r"""TORCH_CHECK(L>=1&&L<=8&&hq==G*hkv&&window>0&&window<=2048,"svh: shape");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
"""+_d81+r"""p.part_o=nullptr;p.part_ml=nullptr;
p.B=B;p.L=L;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
p.window=window;p.chunk=128;p.splits=16;p.s_tot=L>4?2:1;
"""+_d98+r"""cudaFuncSetAttribute(svh_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,SVC_SMEM);
cudaFuncSetAttribute(svh_kernel,cudaFuncAttributeNonPortableClusterSizeAllowed,1);
init=true;
}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(16,B,hkv*p.s_tot);cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=SVC_SMEM;cfg.stream=stream;
"""+_d99+r"""const cudaError_t e=cudaLaunchKernelEx(&cfg,svh_kernel,p);
TORCH_CHECK(e==cudaSuccess,"svh launch: ",cudaGetErrorString(e));
}







#define DS2_KEYS 128
#ifndef DS2_COMBB
#define DS2_COMBB 8
#endif
__device__ __forceinline__ uint4 ds2_ld16(const void*p){return __ldg(reinterpret_cast<const uint4*>(p));}
__device__ __forceinline__ uint2 ds2_ld8(const void*p){return __ldg(reinterpret_cast<const uint2*>(p));}
__device__ __forceinline__ void ds2_bf8(const uint4 v,float*x){
const uint32_t w[4]={v.x,v.y,v.z,v.w};
#pragma unroll
for(int e=0;e<4;e++){float2 f=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[e]));x[2*e]=f.x;x[2*e+1]=f.y;}
}
__global__ void __launch_bounds__(256,2)ds2_kernel(Params p){
"""+_d100+r"""const int kw=k0+16*warp;
const int rowb=p.hkv*D;

int prow= -1;
{
const int*pt=p.page_table+(size_t)b*p.max_pages;
const int ps=kw+(lane&15);
if(lane<16&&ps<k1&&ps<seq)prow=p.page==1?__ldg(pt+ps):__ldg(pt+ps/p.page)*p.page+ps%p.page;
}

"""+_d101+r"""const int kr0=__shfl_sync(0xffffffffu,prow,g),kr1=__shfl_sync(0xffffffffu,prow,g+8);
int vr[4];
vr[0]=__shfl_sync(0xffffffffu,prow,2*t);vr[1]=__shfl_sync(0xffffffffu,prow,2*t+1);
vr[2]=__shfl_sync(0xffffffffu,prow,2*t+8);vr[3]=__shfl_sync(0xffffffffu,prow,2*t+9);
uint4 kq[2][2];uint2 vq[2][4];
#pragma unroll
for(int hh=0;hh<2;hh++){
const size_t ho=(size_t)(pair*2+hh)*D;
kq[hh][0]=make_uint4(0,0,0,0);kq[hh][1]=kq[hh][0];
if(kr0>=0)kq[hh][0]=ds2_ld16(p.kc+(size_t)kr0*rowb+ho+16*t);
if(kr1>=0)kq[hh][1]=ds2_ld16(p.kc+(size_t)kr1*rowb+ho+16*t);
#pragma unroll
for(int j=0;j<4;j++){
vq[hh][j]=make_uint2(0,0);
if(vr[j]>=0)vq[hh][j]=ds2_ld8(p.vc+(size_t)vr[j]*rowb+ho+8*g);
}
}

const int rn=seq-kw;
if(rn>=0&&rn<16&&seq<k1){
"""+_d102+r"""if(g==rn)kq[hh][0]=kn;
if(g+8==rn)kq[hh][1]=kn;
const uint2 vn=make_uint2(vnw[hh][0],vnw[hh][1]);
if(2*t==rn)vq[hh][0]=vn;
if(2*t+1==rn)vq[hh][1]=vn;
if(2*t+8==rn)vq[hh][2]=vn;
if(2*t+9==rn)vq[hh][3]=vn;
}
}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
const bool ok0=kw+g<k1,ok1=kw+g+8<k1;
float mm[2][2],ll[2][2],o[2][4][4];
#pragma unroll
for(int hh=0;hh<2;hh++){
"""+_d103+_d104+r"""void attention_ds2(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
"""+_d105+r"""p.counter=nullptr;p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
auto stream=at::cuda::getCurrentCUDAStream();
a9_pdl(ds2_kernel,dim3(nsplit,B,hkv/2),dim3(256),0,stream,p);
"""+_d106+r"""__device__ __forceinline__ void dsx_ld16(uint4&v,const void*ptr,bool ok){
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%5];\n}"
: "+r"(v.x),"+r"(v.y),"+r"(v.z),"+r"(v.w): "r"((int)ok),"l"(ptr));
}
__device__ __forceinline__ void dsx_ld8(uint2&v,const void*ptr,bool ok){
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.nc.v2.u32 {%0, %1}, [%3];\n}" : "+r"(v.x),"+r"(v.y): "r"((int)ok),"l"(ptr));
}
__global__ void __launch_bounds__(256,2)ds2x_kernel(Params p){
"""+_d100+r"""const int kw=k0+32*warp;
const int rowb=p.hkv*D;

int prow= -1;
{
const int*pt=p.page_table+(size_t)b*p.max_pages;
const int ps=kw+lane;
if(ps<k1&&ps<seq)prow=p.page==1?__ldg(pt+ps):__ldg(pt+ps/p.page)*p.page+ps%p.page;
}

"""+_d101+r"""uint4 kq[2][2][2];uint2 vq[2][2][4];
"""+_d107+r"""for(int hh=0;hh<2;hh++){
const size_t ho=(size_t)(pair*2+hh)*D;
kq[bk][hh][0]=make_uint4(0,0,0,0);kq[bk][hh][1]=kq[bk][hh][0];
dsx_ld16(kq[bk][hh][0],p.kc+(size_t)max(kr0,0)*rowb+ho+16*t,kr0>=0);
dsx_ld16(kq[bk][hh][1],p.kc+(size_t)max(kr1,0)*rowb+ho+16*t,kr1>=0);
#pragma unroll
for(int j=0;j<4;j++){
vq[bk][hh][j]=make_uint2(0,0);
dsx_ld8(vq[bk][hh][j],p.vc+(size_t)max(vr[j],0)*rowb+ho+8*g,vr[j]>=0);
}
}
}

const int rn32=seq-kw;
if(rn32>=0&&rn32<32&&seq<k1){
const int rn=rn32&15,nb=rn32>>4;
"""+_d102+_d108+r"""for(int hh=0;hh<2;hh++){
float s[2][4];
#pragma unroll
for(int bk=0;bk<2;bk++){
"""+_d109+_d104+r"""void attention_ds2x(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor out,
int64_t B,int64_t hq,int64_t hkv,int64_t page,int64_t window,int64_t nsplit,
double rope_theta,double qk_factor,double sm_scale){
TORCH_CHECK(hq==G*hkv&&hkv%2==0,"ds2: heads");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.part_o=part_o.data_ptr<float>();
p.part_ml=part_ml.data_ptr<float>();
p.B=B;p.L=1;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
"""+_d110+r"""a9_pdl(ds2x_kernel,dim3(nsplit,B,hkv/2),dim3(256),0,stream,p);
"""+_d106+r"""
__device__ __forceinline__ uint32_t dlpw_ld4(const void*p){uint32_t v;asm volatile("ld.global.b32 %0, [%1];" : "=r"(v): "l"(p));return v;}
__device__ __forceinline__ uint2 dlpw_ld8(const void*p){
uint2 v;asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x),"=r"(v.y): "l"(p));return v;
}
__device__ __forceinline__ uint4 dlpw_ld16(const void*p){
uint4 v;asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w): "l"(p));return v;
}
__device__ __forceinline__ void dlpw_kv16(uint4&v,const void*ptr,bool ok){
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.v4.u32 {%0, %1, %2, %3}, [%5];\n}"
: "+r"(v.x),"+r"(v.y),"+r"(v.z),"+r"(v.w): "r"((int)ok),"l"(ptr));
}
__device__ __forceinline__ void dlpw_kv8(uint2&v,const void*ptr,bool ok){
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q ld.global.v2.u32 {%0, %1}, [%3];\n}" : "+r"(v.x),"+r"(v.y): "r"((int)ok),"l"(ptr));
}
__device__ __forceinline__ void dlpw_ld4p(int&v,const void*ptr,bool ok){
asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %1, 0;\n @q ld.global.b32 %0, [%2];\n}" : "+r"(v): "r"((int)ok),"l"(ptr));
}
__global__ void __launch_bounds__(256,2)dsch_kernel(Params p){
"""+_d111+r"""uint2 ntk2_=make_uint2(0u,0u),ntv2_=ntk2_;long long ntl_;
asm volatile("ld.global.nc.b64 %0, [%1];" : "=l"(ntl_): "l"(p.cache_loc+b));
uint4 qx[2][2];
const float posf=(float)p.positions[b];
const float kscale= *p.k_scale,vscale= *p.v_scale;
__shared__ __align__(16)float rcv[16][68];
"""+_d112+r"""if(k0>=hi){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(warp==0&&split<8&& !p.outf)gr=dlpw_ld4(qrow+(p.hq+2*p.hkv)*D+(kvh0*G+split)*D+2*lane);
}
if(k0<hi){
const int kw=k0+16*warp;
const int rowb=p.hkv*D;

int prow= -1;
{
const int*pt=p.page_table+(size_t)b*p.max_pages;
const int ps=kw+(lane&15);
const bool pok=lane<16&&ps<k1&&ps<seq;
int pv=0;dlpw_ld4p(pv,pt+(p.page==1?ps:ps/p.page),pok);
if(pok)prow=p.page==1?pv:pv*p.page+ps%p.page;
}
const int kr0=__shfl_sync(0xffffffffu,prow,g),kr1=__shfl_sync(0xffffffffu,prow,g+8);
int vr[4];
vr[0]=__shfl_sync(0xffffffffu,prow,2*t);vr[1]=__shfl_sync(0xffffffffu,prow,2*t+1);
vr[2]=__shfl_sync(0xffffffffu,prow,2*t+8);vr[3]=__shfl_sync(0xffffffffu,prow,2*t+9);
uint4 kq[2][2];uint2 vq[2][4];
#pragma unroll
for(int hh=0;hh<1;hh++){
const size_t ho=(size_t)(kvh0+hh)*D;
kq[hh][0]=make_uint4(0,0,0,0);kq[hh][1]=kq[hh][0];
dlpw_kv16(kq[hh][0],p.kc+(size_t)max(kr0,0)*rowb+ho+16*t,kr0>=0);
dlpw_kv16(kq[hh][1],p.kc+(size_t)max(kr1,0)*rowb+ho+16*t,kr1>=0);
#pragma unroll
for(int j=0;j<4;j++){
vq[hh][j]=make_uint2(0,0);
dlpw_kv8(vq[hh][j],p.vc+(size_t)max(vr[j],0)*rowb+ho+8*g,vr[j]>=0);
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(warp==0&&split<8&& !p.outf)gr=dlpw_ld4(qrow+(p.hq+2*p.hkv)*D+(kvh0*G+split)*D+2*lane);
ntk2_=dlpw_ld8(qrow+(p.hq+kvh0)*D+4*(lane&15));
ntv2_=dlpw_ld8(qrow+(p.hq+p.hkv+kvh0)*D+4*(lane&15));
{
const __nv_bfloat16*qs=qrow+(kvh0*G+g)*D+16*t;
qx[0][0]=dlpw_ld16(qs);qx[0][1]=dlpw_ld16(qs+8);
}

float cs=1.f,sn=0.f;
if(p.rope_theta>0.f)rope_sincos(posf*rinv,&sn,&cs);
float c8[8],s8[8];
#pragma unroll
for(int j=0;j<8;j++){c8[j]=__shfl_sync(0xffffffffu,cs,8*t+j);s8[j]=__shfl_sync(0xffffffffu,sn,8*t+j);}
uint32_t qb[2][4][2];
#pragma unroll
"""+_d113+r"""
const int rn=seq-kw;
if(rn>=0&&rn<16&&seq<k1){
const long long nloc=ntl_;

const int nh=0,nd=4*(lane&15);
const uint2 kx2=ntk2_;
const uint2 vx2=ntv2_;
float kf[4],vf[4];
{
const float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.x)),c=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.y));
kf[0]=a.x;kf[1]=a.y;kf[2]=c.x;kf[3]=c.y;
const float2 va2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.x)),vc2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.y));
vf[0]=va2.x;vf[1]=va2.y;vf[2]=vc2.x;vf[3]=vc2.y;
}
float ss=kf[0]*kf[0]+kf[1]*kf[1]+kf[2]*kf[2]+kf[3]*kf[3];
#pragma unroll
for(int m=1;m<16;m<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);

const float cA=__shfl_sync(0xffffffffu,cs,nd>>1),sA=__shfl_sync(0xffffffffu,sn,nd>>1);
const float cB=__shfl_sync(0xffffffffu,cs,(nd>>1)+1),sB=__shfl_sync(0xffffffffu,sn,(nd>>1)+1);
float k0n=kf[0]*r,k1n=kf[1]*r,k2n=kf[2]*r,k3n=kf[3]*r;
if(p.rope_theta>0.f){
const float a0=k0n*cA-k1n*sA,a1=k0n*sA+k1n*cA,b0=k2n*cB-k3n*sB,b1=k2n*sB+k3n*cB;
k0n=a0;k1n=a1;k2n=b0;k3n=b1;
}
const uint32_t kw32=(uint32_t)to_e4m3(k0n/kscale)|((uint32_t)to_e4m3(k1n/kscale)<<8)|((uint32_t)to_e4m3(k2n/kscale)<<16)|((uint32_t)to_e4m3(k3n/kscale)<<24);
const uint32_t vw32=(uint32_t)to_e4m3(vf[0]/vscale)|((uint32_t)to_e4m3(vf[1]/vscale)<<8)|((uint32_t)to_e4m3(vf[2]/vscale)<<16)|((uint32_t)to_e4m3(vf[3]/vscale)<<24);
{
"""+_d114+r"""if(g==rn)kq[hh][0]=kn;
if(g+8==rn)kq[hh][1]=kn;
const uint2 vn=make_uint2(vnw[hh][0],vnw[hh][1]);
if(2*t==rn)vq[hh][0]=vn;
if(2*t+1==rn)vq[hh][1]=vn;
if(2*t+8==rn)vq[hh][2]=vn;
if(2*t+9==rn)vq[hh][3]=vn;
}
}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
const bool ok0=kw+g<k1,ok1=kw+g+8<k1;
float mm[2][2],ll[2][2],o[2][4][4];
#pragma unroll
for(int hh=0;hh<1;hh++){
"""+_d103+_d115+r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][d0])),"r"(dst));
"""+_d116+r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][64])),"r"(dst));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(rm),"f"(pM),"f"(pL),"r"(rb): "memory");
}
}
if(warp==0&&split<8){
const int hh=0,row=split;
if(lane==0)
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(16*264): "memory");
"""+_d95+r"""float2 mlv[16],ovv[16];
#pragma unroll
for(int m=0;m<16;m++){mlv[m]= *reinterpret_cast<const float2*>(&rcv[m][64]);ovv[m]= *reinterpret_cast<const float2*>(&rcv[m][2*lane]);}
float Mx;
{
float t_[16];
#pragma unroll
for(int m=0;m<16;m++)t_[m]=mlv[m].x;
t_[0]=fmaxf(t_[0],t_[8]);t_[1]=fmaxf(t_[1],t_[9]);t_[2]=fmaxf(t_[2],t_[10]);t_[3]=fmaxf(t_[3],t_[11]);t_[4]=fmaxf(t_[4],t_[12]);t_[5]=fmaxf(t_[5],t_[13]);t_[6]=fmaxf(t_[6],t_[14]);t_[7]=fmaxf(t_[7],t_[15]);
t_[0]=fmaxf(t_[0],t_[4]);t_[1]=fmaxf(t_[1],t_[5]);t_[2]=fmaxf(t_[2],t_[6]);t_[3]=fmaxf(t_[3],t_[7]);
t_[0]=fmaxf(t_[0],t_[2]);t_[1]=fmaxf(t_[1],t_[3]);
t_[0]=fmaxf(t_[0],t_[1]);
Mx=t_[0];
}
float ls0=0.f,ls1=0.f,a00=0.f,a01=0.f,a10=0.f,a11=0.f;
#pragma unroll
for(int m=0;m<16;m+=2){
const float sc0=mlv[m].x<=0.5f*NEG?0.f:ex2(mlv[m].x-Mx),sc1=mlv[m+1].x<=0.5f*NEG?0.f:ex2(mlv[m+1].x-Mx);
ls0+=mlv[m].y*sc0;a00+=ovv[m].x*sc0;a10+=ovv[m].y*sc0;
ls1+=mlv[m+1].y*sc1;a01+=ovv[m+1].x*sc1;a11+=ovv[m+1].y*sc1;
}
const float a0=a00+a01,a1=a10+a11;
const float inv=vscale/(ls0+ls1);
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float rn=inv*rsqrtf(ss*(inv*inv)*(1.f/D)+1e-5f);
const int qh=(kvh0+hh)*G+row;
if(p.outf)*reinterpret_cast<float2*>(p.outf+(size_t)b*p.hq*D+qh*D+2*lane)=make_float2(a0*rn,a1*rn);
else*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)b*p.hq*D+qh*D+2*lane)=
__floats2bfloat162_rn(a0*rn*sg0_,a1*rn*sg1_);
}
}

void attention_dsch(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
"""+_d105+r"""p.counter=nullptr;p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.outf=nullptr;
"""+_d117+r"""void attention_dsch_ng(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor out,torch::Tensor outf,
int64_t B,int64_t hq,int64_t hkv,int64_t page,int64_t window,int64_t nsplit,
double rope_theta,double qk_factor,double sm_scale){
TORCH_CHECK(hq==G*hkv&&hkv%2==0,"ds2: heads");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.part_o=part_o.data_ptr<float>();
p.part_ml=part_ml.data_ptr<float>();
p.B=B;p.L=1;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
p.window=window;p.chunk=DS2_KEYS;p.splits=nsplit;p.s_tot=nsplit;
p.rope_theta=rope_theta;p.qk_factor=qk_factor;p.sm_scale=sm_scale;
p.counter=nullptr;p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.outf=outf.data_ptr<float>();
"""+_d117+r"""
__global__ void __launch_bounds__(256,3)dsx8ch_kernel(Params p){
"""+_d111+r"""
uint4 qx[2][2];
const float posf=(float)p.positions[b];
const float kscale= *p.k_scale,vscale= *p.v_scale;
__shared__ __align__(16)float rcv[8][2][68];
"""+_d112+r"""
const int kw=k0+32*warp;
const int rowb=p.hkv*D;
int prow= -1;
uint4 kq[2][2][2];uint2 vq[2][2][4];
if(k0<hi){

{
const int*pt=p.page_table+(size_t)b*p.max_pages;
const int ps=kw+lane;
if(ps<k1&&ps<seq)prow=p.page==1?(int)dlpw_ld4(pt+ps):(int)dlpw_ld4(pt+ps/p.page)*p.page+ps%p.page;
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(warp==0)gr=dlpw_ld4(qrow+(p.hq+2*p.hkv)*D+(kvh0*G+split)*D+2*lane);
#pragma unroll
for(int hh=0;hh<1;hh++){
const __nv_bfloat16*qs=qrow+((kvh0+hh)*G+g)*D+16*t;
qx[hh][0]=dlpw_ld16(qs);qx[hh][1]=dlpw_ld16(qs+8);
}
if(k0<hi){

float cs=1.f,sn=0.f;
if(p.rope_theta>0.f)rope_sincos(posf*rinv,&sn,&cs);
float c8[8],s8[8];
#pragma unroll
for(int j=0;j<8;j++){c8[j]=__shfl_sync(0xffffffffu,cs,8*t+j);s8[j]=__shfl_sync(0xffffffffu,sn,8*t+j);}
uint32_t qb[2][4][2];
#pragma unroll
"""+_d113+_d107+r"""for(int hh=0;hh<1;hh++){
const size_t ho=(size_t)(kvh0+hh)*D;
kq[bk][hh][0]=make_uint4(0,0,0,0);kq[bk][hh][1]=kq[bk][hh][0];
dsx_ld16(kq[bk][hh][0],p.kc+(size_t)max(kr0,0)*rowb+ho+16*t,kr0>=0);
dsx_ld16(kq[bk][hh][1],p.kc+(size_t)max(kr1,0)*rowb+ho+16*t,kr1>=0);
#pragma unroll
for(int j=0;j<4;j++){
vq[bk][hh][j]=make_uint2(0,0);
dsx_ld8(vq[bk][hh][j],p.vc+(size_t)max(vr[j],0)*rowb+ho+8*g,vr[j]>=0);
}
}
}

const int rn32=seq-kw;
if(rn32>=0&&rn32<32&&seq<k1){
const int rn=rn32&15,nb=rn32>>4;
const long long nloc=p.cache_loc[b];

const int nh=0,nd=4*(lane&15);
const uint2 kx2=dlpw_ld8(qrow+(p.hq+kvh0+nh)*D+nd);
const uint2 vx2=dlpw_ld8(qrow+(p.hq+p.hkv+kvh0+nh)*D+nd);
float kf[4],vf[4];
{
const float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.x)),c=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kx2.y));
kf[0]=a.x;kf[1]=a.y;kf[2]=c.x;kf[3]=c.y;
const float2 va2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.x)),vc2=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vx2.y));
vf[0]=va2.x;vf[1]=va2.y;vf[2]=vc2.x;vf[3]=vc2.y;
}
float ss=kf[0]*kf[0]+kf[1]*kf[1]+kf[2]*kf[2]+kf[3]*kf[3];
#pragma unroll
for(int m=1;m<16;m<<=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);

const float cA=__shfl_sync(0xffffffffu,cs,nd>>1),sA=__shfl_sync(0xffffffffu,sn,nd>>1);
const float cB=__shfl_sync(0xffffffffu,cs,(nd>>1)+1),sB=__shfl_sync(0xffffffffu,sn,(nd>>1)+1);
float k0n=kf[0]*r,k1n=kf[1]*r,k2n=kf[2]*r,k3n=kf[3]*r;
if(p.rope_theta>0.f){
const float a0=k0n*cA-k1n*sA,a1=k0n*sA+k1n*cA,b0=k2n*cB-k3n*sB,b1=k2n*sB+k3n*cB;
k0n=a0;k1n=a1;k2n=b0;k3n=b1;
}
const uint32_t kw32=(uint32_t)to_e4m3(k0n/kscale)|((uint32_t)to_e4m3(k1n/kscale)<<8)|((uint32_t)to_e4m3(k2n/kscale)<<16)|((uint32_t)to_e4m3(k3n/kscale)<<24);
const uint32_t vw32=(uint32_t)to_e4m3(vf[0]/vscale)|((uint32_t)to_e4m3(vf[1]/vscale)<<8)|((uint32_t)to_e4m3(vf[2]/vscale)<<16)|((uint32_t)to_e4m3(vf[3]/vscale)<<24);
{
"""+_d114+_d108+r"""for(int hh=0;hh<1;hh++){
float s[2][4];
#pragma unroll
for(int bk=0;bk<2;bk++){
"""+_d109+_d115+r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][0][d0])),"r"(dst));
"""+_d116+r"""asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rm): "r"((uint32_t)__cvta_generic_to_shared(&rcv[split][0][64])),"r"(dst));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(rm),"f"(pM),"f"(pL),"r"(rb): "memory");
}
}
if(warp==0){
const int hh=0,row=split;
if(lane==0)
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((uint32_t)__cvta_generic_to_shared(&rbar)),"r"(8*264): "memory");
"""+_d95+r"""float2 mlv[8],ovv[8];
#pragma unroll
for(int m=0;m<8;m++){mlv[m]= *reinterpret_cast<const float2*>(&rcv[m][0][64]);ovv[m]= *reinterpret_cast<const float2*>(&rcv[m][0][2*lane]);}
float Mx;
{
float t_[8];
#pragma unroll
for(int m=0;m<8;m++)t_[m]=mlv[m].x;
t_[0]=fmaxf(t_[0],t_[4]);t_[1]=fmaxf(t_[1],t_[5]);t_[2]=fmaxf(t_[2],t_[6]);t_[3]=fmaxf(t_[3],t_[7]);
t_[0]=fmaxf(t_[0],t_[2]);t_[1]=fmaxf(t_[1],t_[3]);
t_[0]=fmaxf(t_[0],t_[1]);
Mx=t_[0];
}
float ls0=0.f,ls1=0.f,a00=0.f,a01=0.f,a10=0.f,a11=0.f;
#pragma unroll
for(int m=0;m<8;m+=2){
const float sc0=mlv[m].x<=0.5f*NEG?0.f:ex2(mlv[m].x-Mx),sc1=mlv[m+1].x<=0.5f*NEG?0.f:ex2(mlv[m+1].x-Mx);
ls0+=mlv[m].y*sc0;a00+=ovv[m].x*sc0;a10+=ovv[m].y*sc0;
ls1+=mlv[m+1].y*sc1;a01+=ovv[m+1].x*sc1;a11+=ovv[m+1].y*sc1;
}
const float a0=a00+a01,a1=a10+a11;
const float inv=vscale/(ls0+ls1);
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float rn=inv*rsqrtf(ss*(inv*inv)*(1.f/D)+1e-5f);
const int qh=(kvh0+hh)*G+row;
*reinterpret_cast<__nv_bfloat162*>(p.out+(size_t)b*p.hq*D+qh*D+2*lane)=
__floats2bfloat162_rn(a0*rn*sg0_,a1*rn*sg1_);
}
}

void attention_dsx8ch(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor page_table,
torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,torch::Tensor k_scale,
torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor out,
int64_t B,int64_t hq,int64_t hkv,int64_t page,int64_t window,int64_t nsplit,
double rope_theta,double qk_factor,double sm_scale){
TORCH_CHECK(hq==G*hkv&&hkv%2==0,"ds2: heads");
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.positions=positions.data_ptr<int64_t>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.page_table=page_table.data_ptr<int>();
p.seq_lens=seq_lens.data_ptr<int>();
p.kc=reinterpret_cast<uint8_t*>(kc.data_ptr());
p.vc=reinterpret_cast<uint8_t*>(vc.data_ptr());
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.part_o=part_o.data_ptr<float>();
p.part_ml=part_ml.data_ptr<float>();
p.B=B;p.L=1;p.hq=hq;p.hkv=hkv;p.page=page;p.max_pages=page_table.size(1);
"""+_d110+r"""TORCH_CHECK(nsplit==8,"dsx8c: 8 splits (full window) required");
static bool init=false;

cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(nsplit,B,hkv);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=stream;
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=8;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
const cudaError_t e=cudaLaunchKernelEx(&cfg,dsx8ch_kernel,p);
TORCH_CHECK(e==cudaSuccess,"dsx8ch launch: ",cudaGetErrorString(e));
}







__global__ void pre128_kernel(Params p,uint8_t*__restrict__ q8,MetaP mp){
"""+_d67+r"""const int rowb=p.hkv*D,G2=p.hq/p.hkv;
"""+_d68+r"""uint16_t*qrow=reinterpret_cast<uint16_t*>(q8+((size_t)tok*p.hq+row)*rowb);
const int mine=row/G2;
for(int h2=0;h2<p.hkv;h2++)
qrow[h2*32+lane]=h2==mine?(uint16_t)(to_e4m3(a)|(to_e4m3(c)<<8)):(uint16_t)0;
"""+_d69+r"""__device__ __forceinline__ float to_f(__nv_bfloat16 x){return __bfloat162float(x);}
__device__ __forceinline__ float to_f(__half x){return __half2float(x);}

template<typename OT>
__global__ void ng128_kernel(const OT*__restrict__ o,const __nv_bfloat16*__restrict__ qkv,__nv_bfloat16*__restrict__ out,
int hq,int hkv){
const int tok=blockIdx.x,h=threadIdx.x>>5,lane=threadIdx.x&31;
if(h>=hq)return;
const int G2=hq/hkv;
const OT*src=o+((size_t)tok*hq+h)*(hkv*D)+(h/G2)*D+2*lane;
float a0=to_f(src[0]),a1=to_f(src[1]);
float ss=a0*a0+a1*a1;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
float rn=rsqrtf(ss*(1.f/D)+1e-5f);
const int qkv_w=(2*hq+2*hkv)*D;
const __nv_bfloat16*gate=qkv+(size_t)tok*qkv_w+(hq+2*hkv)*D+h*D;
float2 gv=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate+2*lane));
*reinterpret_cast<__nv_bfloat162*>(out+((size_t)tok*hq+h)*D+2*lane)=
__floats2bfloat162_rn(a0*rn/(1.f+__expf(-gv.x)),a1*rn/(1.f+__expf(-gv.y)));
}
void pre128(torch::Tensor qkv,torch::Tensor positions,torch::Tensor cache_loc,torch::Tensor kc,torch::Tensor vc,
"""+_d70+r"""a9_pdl(pre128_kernel,dim3(T+(mp.out?1:0)),dim3(threads),0,at::cuda::getCurrentCUDAStream(),p,reinterpret_cast<uint8_t*>(q8.data_ptr()),mp);
}
void ng128(torch::Tensor o,torch::Tensor qkv,torch::Tensor out,int64_t hq,int64_t hkv){
int T=out.size(0);
auto st=at::cuda::getCurrentCUDAStream();
auto q=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
auto ob=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if(o.scalar_type()==at::kBFloat16)
ng128_kernel<__nv_bfloat16><<<T,32*hq,0,st>>>(reinterpret_cast<const __nv_bfloat16*>(o.data_ptr()),q,ob,hq,hkv);
else
ng128_kernel<__half><<<T,32*hq,0,st>>>(reinterpret_cast<const __half*>(o.data_ptr()),q,ob,hq,hkv);
}

""")

A9_CPP_SRC = r"""
void attention_svh(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor out,
                   int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_svc(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor out,
                   int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t window,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_ds2(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                   int64_t B, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t nsplit,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_ds2x(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                   int64_t B, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t nsplit,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_dsch(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                   int64_t B, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t nsplit,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_dsch_ng(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out, torch::Tensor outf,
                   int64_t B, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t nsplit,
                   double rope_theta, double qk_factor, double sm_scale);
void attention_dsx8ch(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor page_table,
                   torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                   torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                   int64_t B, int64_t hq, int64_t hkv, int64_t page, int64_t window, int64_t nsplit,
                   double rope_theta, double qk_factor, double sm_scale);
void pre128(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
            torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, int64_t hq, int64_t hkv, double rope_theta,
         torch::Tensor meta, torch::Tensor cu_q, torch::Tensor seqk, std::vector<int64_t> st);
void ng128(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t hq, int64_t hkv);
void attention_full(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor page_table,
                    torch::Tensor seq_lens, torch::Tensor kc, torch::Tensor vc, torch::Tensor k_scale,
                    torch::Tensor v_scale, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor out,
                    int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page, int64_t subchunk,
                    int64_t nsplit, int64_t s_tot, double qk_factor, double sm_scale);
void pre(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc,
         torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, int64_t hq, int64_t hkv, double rope_theta,
         torch::Tensor meta, torch::Tensor cu_q, torch::Tensor seqk, std::vector<int64_t> st);
"""

A9_ext = _bg_load(name="okc_attn_fb1_attB_int25f_dsmh_dlpw_atclp_gs_svhw_dsxpt_prn2s", cpp_sources=A9_CPP_SRC, cuda_sources=A9_CUDA_SRC, functions=["attention_svh", "pre", "attention_full", "pre128", "ng128", "attention_ds2", "attention_svc", "attention_ds2x", "attention_dsch", "attention_dsch_ng", "attention_dsx8ch"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)

A9_SMS = torch.cuda.get_device_properties(0).multi_processor_count

A9_COUNTER = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")




A9_C6_FA3META_SRC = '"""Lane c6: FA3 (sgl-attn f89bc2306632, SGLang\'s pin) varlen scheduler metadata, reproduced for the attention board\'s FA3 calls.\nPure Python, no torch: imported by att_c6_meta.py (host statics only) and by fa3meta_check.py (CPU self-tests of the device-model).\n\nhost_statics(): mirrors flash_api.cpp mha_fwd (lines ~759-1020) + heuristics.h + tile_size.h for the call shapes P19 uses\n  (flash_attn_with_kvcache, FP8 q/k/v, paged KV, cu_seqlens_q varlen q, cache_seqlens as seqused_k, causal=True, optional window,\n   no k_new / leftpad / softcap, num_splits=0, pack_gqa=None, sm_margin=0). Returns None outside that domain.\nprepare_ref(): mirrors flash_prepare_scheduler.cu prepare_varlen_num_blocks_kernel<NumWarps, Sort> lane/warp by lane/warp, with a\n  stable descending merge sort for the Sort branch (cub::BlockMergeSort; stability is an assumption, see fa3meta_check.py).\ndevice_model(): the single-CTA rank formulation that att_c6_meta.py\'s CUDA writer implements.\nFloat ops that feed integers are emulated in float32 (FA3 is built with --use_fast_math: \'/\' = div.full.ftz.f32, assumed ~correctly rounded here)."""\nimport math, struct\n\nINT_MIN = -(2 ** 31)\n\n\ndef f32(x):\n    return struct.unpack("f", struct.pack("f", x))[0]\n\n\ndef tile_size_fwd_sm90(d, dv, causal, local, elem, v_colmajor, paged_non_tma, softcap, one_wg):\n    assert elem == 1, "FP8 only"\n    if d <= 64:\n        return (64, 128) if one_wg else (192, 160)\n    if d <= 96:\n        return (192, 128)\n    if d <= 128:\n        if one_wg:\n            return (64, 96)\n        return (128, 160 if paged_non_tma else (192 if (v_colmajor or (softcap and local)) else 224))\n    if d <= 192:\n        return (128, 128 if ((paged_non_tma or softcap) and local) else 160)\n    return (128, 64 if local else 128)\n\n\ndef num_splits_heuristic(total_mblocks, num_sms, num_n_blocks, num_m_blocks, size_one_kv_head, causal_or_local, max_splits):\n    if total_mblocks >= f32(0.8 * num_sms):\n        size_l2 = 50 * 1024 * 1024\n        if size_one_kv_head > size_l2 and num_m_blocks >= num_sms * 2 and not causal_or_local:\n            return min((size_one_kv_head + size_l2 - 1) // size_l2, max_splits)\n        return 1\n    if num_n_blocks <= 4:\n        return 1\n    max_splits = min(max_splits, num_sms, num_n_blocks)\n    eff = []\n    for s in range(1, max_splits + 1):\n        n_waves = f32(f32(total_mblocks * s) / f32(num_sms))\n        eff.append(f32(n_waves / math.ceil(n_waves)))\n    mx = max(eff) if eff else 0.0\n    for s in range(1, max_splits + 1):\n        if eff[s - 1] >= 0.85 * mx:\n            return s\n    return 1\n\n\ndef host_statics(B, L, h, h_k, d, page, pt_cols, window, num_sm, total_q=None):\n    """h/h_k/d as FA3 sees them (wide path: h=16, h_k=1, d=128). window = 0 for full layers."""\n    if B > 992 or B < 1:\n        return None\n    dv = d\n    total_q = B * L if total_q is None else total_q\n    seqlen_q, seqlen_k = L, pt_cols * page\n    wl, wr = (window - 1, 0) if window else (-1, 0)\n    if wl >= seqlen_k - 1:\n        wl = -1\n    causal = wl < 0 and wr == 0\n    local = (wl >= 0 or wr >= 0) and not causal\n    one_wg = d in (64, 128) and seqlen_q * (h // h_k) <= 64\n    # get_pagedkv_tma (tile size with paged_kv_non_TMA = False)\n    bm0, bn0 = tile_size_fwd_sm90(d, dv, causal, local, 1, False, False, False, one_wg)\n    pagedkv_tma = (not local) and page % bn0 == 0 and seqlen_q * (h // h_k) > bm0\n    paged_non_tma = not pagedkv_tma\n    BM, BN = tile_size_fwd_sm90(d, dv, causal, local, 1, False, paged_non_tma, False, one_wg)\n    # get_num_splits (varlen)\n    seqlen_k_loaded = seqlen_k if not local else max(0, min(seqlen_k, wr + wl + 1 + BM))\n    n_blocks = (seqlen_k_loaded + BN - 1) // BN\n    m_blocks = (seqlen_q * (h // h_k) + BM - 1) // BM\n    size_one_kv_head = seqlen_k * (d + dv) * 1\n    total_mblocks = ((total_q * (h // h_k) + BM - 1) // BM) * h_k\n    nss = num_splits_heuristic(total_mblocks, num_sm, n_blocks, m_blocks, size_one_kv_head, causal or local, 128)\n    packgqa = True  # get_pack_gqa: page_table && !pagedkv_tma, or num_splits > 1\n    if pagedkv_tma and nss == 1:\n        return None  # pack_gqa would need should_pack_gqa; not a P19 shape\n    has_sem = True  # arch >= 90 and varlen\n    sort = not local\n    head_swizzle = causal or local\n    b_r = (B + 3) // 4 * 4\n    vec = 2 + int(sort) + int(head_swizzle)\n    off_nh = b_r * (3 if sort else 2) if head_swizzle else -1\n    off_sem = b_r * vec\n    return dict(BM=BM, BN=BN, nss=nss, packgqa=packgqa, causal=causal, local=local, sort=sort, b_r=b_r,\n                off_m=b_r, off_vb=2 * b_r if sort else -1, off_nh=off_nh, off_sem=off_sem, size=int(has_sem) + off_sem,\n                qpk=-(-h // h_k), num_head=h_k if packgqa else h, num_sm=num_sm,\n                max_l2=(8 * 1024 * 1024) // (BN * (d + dv) * 1))\n\n\ndef _bps(total, num_head, num_sm):\n    return int(math.ceil(f32(f32(f32(f32(float(total)) * f32(1.1)) * f32(float(num_head))) / f32(float(num_sm)))))\n\n\ndef _nheads(n, st):\n    m = st["max_l2"]\n    nh = 16 if n * 16 <= m else 8 if n * 8 <= m else 4 if n * 4 <= m else 2 if n * 2 <= m else 1\n    if not st["packgqa"]:\n        nh *= st["qpk"]\n    return min(nh, st["num_head"])\n\n\ndef prepare_ref(st, cu_q, seqk):\n    """FA3\'s kernel, per lane/warp: batch b on lane b % 31 of warp b // 31; lane 31 of every warp is idle."""\n    B = len(seqk)\n    nw = min(32, -(-B // 31))\n    nthreads = 32 * nw\n    out = {}\n    lanes = []\n    for t in range(nthreads):\n        w, lane = divmod(t, 32)\n        b = lane + 31 * w\n        valid = b < B and lane < 31\n        m = n = 0\n        if valid:\n            sq = cu_q[b + 1] - cu_q[b]\n            if st["packgqa"]:\n                sq *= st["qpk"]\n            m = (sq + st["BM"] - 1) // st["BM"]\n            n = (seqk[b] + st["BN"] - 1) // st["BN"]\n        lanes.append([t, b, valid, m, n])\n    if st["nss"] == 1:\n        for x in lanes:\n            x.append(1)\n    else:\n        total = sum(x[3] * x[4] for x in lanes)\n        bps = _bps(total, st["num_head"], st["num_sm"])\n        for x in lanes:\n            s = max(min((x[4] + bps - 1) // bps, st["nss"]), 1)\n            x[4] = -(-x[4] // s)\n            x.append(s)\n    if st["sort"]:\n        items = []\n        for t, b, valid, m, n, s in lanes:\n            key = INT_MIN if not valid else (n * st["BN"] - m * st["BM"] if st["causal"] else n)\n            items.append((key, m, s, b))\n        items = sorted(items, key=lambda it: -it[0])  # Python sort is stable\n        for pos, (key, m, s, b) in enumerate(items):\n            if pos < B:\n                nb = (key + m * st["BM"]) // st["BN"] if st["causal"] else key\n                out[(0, pos)] = s\n                out[(st["off_m"], pos)] = m\n                out[(st["off_vb"], pos)] = b\n                if st["off_nh"] >= 0:\n                    out[(st["off_nh"], pos)] = _nheads(max(nb, 1), st)\n    else:\n        for t, b, valid, m, n, s in lanes:\n            if valid:\n                out[(0, b)] = s\n                out[(st["off_m"], b)] = m\n                if st["off_nh"] >= 0:\n                    out[(st["off_nh"], b)] = _nheads(max(n, 1), st)\n    out[(st["off_sem"], 0)] = 0\n    return {k[0] + k[1]: v for k, v in out.items()}\n\n\ndef device_model(st, cu_q, seqk):\n    """What att_c6_meta.py\'s CUDA writer does: thread i <-> batch i, one CTA, rank by (key desc, index asc)."""\n    B = len(seqk)\n    m = [((cu_q[i + 1] - cu_q[i]) * (st["qpk"] if st["packgqa"] else 1) + st["BM"] - 1) // st["BM"] for i in range(B)]\n    n = [(seqk[i] + st["BN"] - 1) // st["BN"] for i in range(B)]\n    if st["nss"] == 1:\n        s = [1] * B\n    else:\n        bps = _bps(sum(a * b for a, b in zip(m, n)), st["num_head"], st["num_sm"])\n        s = [max(min((n[i] + bps - 1) // bps, st["nss"]), 1) for i in range(B)]\n        n = [-(-n[i] // s[i]) for i in range(B)]\n    out = {}\n    if st["sort"]:\n        key = [(n[i] * st["BN"] - m[i] * st["BM"]) if st["causal"] else n[i] for i in range(B)]\n        for i in range(B):\n            r = sum(1 for j in range(B) if key[j] > key[i] or (key[j] == key[i] and j < i))\n            nb = (key[i] + m[i] * st["BM"]) // st["BN"] if st["causal"] else key[i]\n            out[r] = s[i]; out[st["off_m"] + r] = m[i]; out[st["off_vb"] + r] = i\n            if st["off_nh"] >= 0:\n                out[st["off_nh"] + r] = _nheads(max(nb, 1), st)\n    else:\n        for i in range(B):\n            out[i] = s[i]; out[st["off_m"] + i] = m[i]\n            if st["off_nh"] >= 0:\n                out[st["off_nh"] + i] = _nheads(max(n[i], 1), st)\n    out[st["off_sem"]] = 0\n    return out\n'
A9_c6m = types.ModuleType("c6_fa3meta"); exec(compile(A9_C6_FA3META_SRC, "c6_fa3meta", "exec"), A9_c6m.__dict__)
A9_C6_NSM = None
A9_C6_EMPTY = {}


def A9_c6_meta(data, B, L, h, h_k, d, page, window, dev, nsm_mult=1):
 global A9_C6_NSM
 if data.get("scheduler_metadata") is not None:
  return None
 if A9_C6_NSM is None:
  A9_C6_NSM = torch.cuda.get_device_properties(dev).multi_processor_count
 st = A9_c6m.host_statics(B, L, h, h_k, d, page, data["page_table"].shape[1], window, A9_C6_NSM * nsm_mult)
 if st is None or B > 576:
  return None
 if data["cu_seqlens_q"].dtype != torch.int32 or data["cache_seqlens"].dtype != torch.int32:
  return None
 meta = torch.empty(st["size"], dtype=torch.int32, device=dev)
 nss, nomargin, ns_arg = st["nss"], 0, None
 if B == 1 and st["causal"] and nss > 1:
  n_max = -(-(data["page_table"].shape[1] * page) // st["BN"])
  tiles = st["num_head"] * (-(-(L * st["qpk"]) // st["BM"]))
  s_static = -(-n_max // -(-(n_max * tiles) // st["num_sm"]))
  if s_static > nss:
   nss, nomargin, ns_arg = s_static, 1, s_static
 lst = [B, st["qpk"], st["num_head"], st["num_sm"], nss, st["BM"], st["BN"], int(st["packgqa"]), int(st["sort"]),
int(st["causal"]), st["max_l2"], st["off_m"], st["off_vb"], st["off_nh"], st["off_sem"], nomargin]
 return meta, lst, ns_arg


def A9_c6_none(dev):
 e = A9_C6_EMPTY.get(dev)
 if e is None:
  e = A9_C6_EMPTY[dev] = torch.empty(0, dtype=torch.int32, device=dev)
 return e


def A9_fa3_path(data):
 from sgl_kernel.flash_attn import flash_attn_with_kvcache
 from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], 64
 T = B * L
 qkv = data["qkv"].view(T, -1)
 q8 = torch.empty((T, hq, d), dtype=torch.float8_e4m3fn, device=qkv.device)
 window = cfg["window"]
 use64 = A9_C64_ON and L == 8 and hq == 16 and hkv == 2 and cfg["kv_scale"] == 1.0
 if use64 and A9_C64_BN != 128:
  _ts0 = A9_c6m.tile_size_fwd_sm90
  A9_c6m.tile_size_fwd_sm90 = lambda d_, dv_, c_, l_, e_, vc_, pn_, sc_, ow_: (64, A9_C64_BN) if (d_ <= 64 and ow_) else _ts0(d_, dv_, c_, l_, e_, vc_, pn_, sc_, ow_)
  try:
   c6 = A9_c6_meta(data, B, L, hq, hkv, d, cfg["page_size"], window, qkv.device)
  finally:
   A9_c6m.tile_size_fwd_sm90 = _ts0
 elif use64:
  _ts0 = A9_c6m.tile_size_fwd_sm90
  if window:
   A9_c6m.tile_size_fwd_sm90 = lambda d_, dv_, c_, l_, e_, vc_, pn_, sc_, ow_: (64, 64) if (d_ <= 64 and ow_ and l_) else _ts0(d_, dv_, c_, l_, e_, vc_, pn_, sc_, ow_)
  try:
   c6 = A9_c6_meta(data, B, L, hq, hkv, d, cfg["page_size"], window, qkv.device, nsm_mult=2)
   if not (c6 and 1 < int(c6[2] or c6[1][4]) <= 128):
    c6 = A9_c6_meta(data, B, L, hq, hkv, d, cfg["page_size"], window, qkv.device)
  finally:
   A9_c6m.tile_size_fwd_sm90 = _ts0
 else:
  c6 = A9_c6_meta(data, B, L, hq, hkv, d, cfg["page_size"], window, qkv.device)
 if c6 and use64 and B == 1:
  _b1l = list(c6[1]); _b1l[15] = 3
  c6 = (c6[0], _b1l, c6[2])
 e = A9_c6_none(qkv.device)
 A9_ext.pre(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
data["v_scale"], q8, hq, hkv, float(cfg["rope_theta"]),
c6[0] if c6 else e, data["cu_seqlens_q"] if c6 else e, data["cache_seqlens"] if c6 else e, c6[1] if c6 else [])
 descale = {}
 if cfg["kv_scale"] != 1.0:
  descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, hkv),
v_descale=data["v_scale"].reshape(1, 1).expand(B, hkv))
 if c6 and use64 and int(c6[2] or c6[1][4]) > 1:
  st = c6[1]
  out = A9_E64.fwd64(q8, data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], data["cu_seqlens_q"], data["k_scale"], data["v_scale"],
float(cfg["sm_scale"] * cfg["qk_scale_factor"]), int(window or 0), int(c6[2] or st[4]), c6[0], st[11], st[12], st[13], st[14], qkv.contiguous())
  return out.view(B, L, hq * d)
 else:
  out = flash_attn_with_kvcache(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=L,
softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
window_size=(window - 1, 0) if window else (-1, -1),
scheduler_metadata=c6[0] if c6 else data["scheduler_metadata"],
**({"num_splits": c6[2]} if c6 and c6[2] else {}), **descale)
 if isinstance(out, tuple):
  out = out[0]
 gate = qkv[:, (hq + 2 * hkv) * d:]
 o = rms_norm_gate(out.reshape(T, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=1e-5, has_norm=True)
 return o.view(B, L, hq * d)



A9_PFB1_SRC = (r"""
"""+_d62+r"""namespace pfb1q5f{
constexpr int D=64,G=8,FR=144,FSTAGE_B=2*32*FR,FSX=4,NSUB=4,PF=FSX-1,GW=2;
#define PFB1_NEG (-1e30f)
#define PFB1_NCOPY 2
#define PFB1_FINALL 1
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t s){
uint32_t r;asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r): "r"(a),"r"(b),"r"(s));return r;}
__device__ __forceinline__ uint32_t movtrans(uint32_t x){
uint32_t r;asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r): "r"(x));return r;}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);return*reinterpret_cast<uint32_t*>(&h);}
__device__ __forceinline__ void cp16(void*smem,const void*gmem,bool valid){
uint32_t s=(uint32_t)__cvta_generic_to_shared(smem);int n=valid?16:0;
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" :: "r"(s),"l"(gmem),"r"(n));}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;");}
template<int N>__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;" :: "n"(N));}
__device__ __forceinline__ float ex2(float x){float r;asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r): "f"(x));return r;}
__device__ __forceinline__ void fp8x4_h2(uint32_t w,uint32_t&lo,uint32_t&hi){
asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.rn.f16x2.e4m3x2 %0, l; cvt.rn.f16x2.e4m3x2 %1, h; }" : "=r"(lo),"=r"(hi): "r"(w));}
__device__ __forceinline__ void mma16(float*c,const uint32_t*a,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));}
__device__ __forceinline__ uint8_t to_e4m3(float x){return __nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);}
__device__ __forceinline__ void bar_sync(int id,int n){asm volatile("bar.sync %0, %1;" :: "r"(id),"r"(n));}
__device__ __forceinline__ void mma_fp8(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]): "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));}
__device__ __forceinline__ uint32_t h2_e4m3(uint32_t h){uint16_t r;asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r): "r"(h));return r;}
__device__ __forceinline__ uint32_t f2_e4m3(float lo,float hi){
uint16_t r;asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r): "f"(hi),"f"(lo));return r;}
__device__ __forceinline__ uint32_t ld32s(const uint8_t*q){return*reinterpret_cast<const uint32_t*>(q);}

__device__ __forceinline__ void tr4(uint32_t w0,uint32_t w1,uint32_t w2,uint32_t w3,uint32_t*o){
const uint32_t a=prmt(w0,w1,0x5140),b=prmt(w0,w1,0x7362),c=prmt(w2,w3,0x5140),d=prmt(w2,w3,0x7362);
o[0]=prmt(a,c,0x5410);o[1]=prmt(a,c,0x7632);o[2]=prmt(b,d,0x5410);o[3]=prmt(b,d,0x7632);
}

struct P1{
const __nv_bfloat16*qkv;const int64_t*cache_loc;const int*page_table;const int*seq_lens;
uint8_t*kc;uint8_t*vc;const float*k_scale;const float*v_scale;
float*part_o;float*part_ml;
float*acc;int*sync;
unsigned long long*stamps;
__nv_bfloat16*out;
float*outf;
int hq,hkv,page,max_pages,chunk,nsplit,num_rows;
float qk_factor,sm_scale;
};



__device__ __forceinline__ unsigned long long gtime(){unsigned long long t;asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));return t;}
template<bool EARLY,bool FIN,bool STAMP=false,bool F8=false>
__global__ void __launch_bounds__(256,1)fb1_kernel(P1 p){
if constexpr(!EARLY){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#define ST(k) do { if constexpr (STAMP) p.stamps[blockIdx.x * 16 + (k)] = gtime(); } while (0)
if(STAMP&&threadIdx.x==0)ST(0);
if constexpr(!FIN)asm volatile("griddepcontrol.launch_dependents;");
extern __shared__ __align__(16)uint8_t ring[];
__shared__ __align__(16)__half qs[2][G*D];
__shared__ __align__(16)uint8_t q8s[F8?2:1][F8?G*D:16];
__shared__ int ptq[NSUB][8][32];
__shared__ __align__(16)uint8_t syn[EARLY?FSTAGE_B:16];
const int split=blockIdx.x;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
const int hl=warp&1,sub=warp>>1,wig=warp&1;
const int qkv_w=(2*p.hq+2*p.hkv)*D;
const int rowb=p.hkv*D;
const int*pt=p.page_table;
const int keys_max=p.max_pages*p.page;
const int c0k=split*NSUB*p.chunk;
const int kw0=c0k+sub*p.chunk;
uint8_t*myring=ring+sub*FSX*FSTAGE_B;
const int gl=wig*32+lane,kq=gl>>3,piece=gl&7;

int seq_early=0;float ksc_e=1.f,vsc_e=1.f;
if constexpr(EARLY){
asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(seq_early): "l"(p.seq_lens));
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ksc_e): "l"(p.k_scale));
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(vsc_e): "l"(p.v_scale));
}
uint4 xr[4];
uint2 graw=make_uint2(0u,0u);
int epoch0=0;
if constexpr(FIN)asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(epoch0): "l"(p.sync+1));
uint32_t knew=0u,vnew=0u;long long cloc=0;
if constexpr(EARLY){
if(warp<2)asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(cloc): "l"(p.cache_loc));
}
auto issue_tile=[&](int stage,int myrow){
uint8_t*stg=myring+stage*FSTAGE_B;
#pragma unroll
for(int i=0;i<4;i++){
const int key=i*(4*GW)+kq;
const int row=__shfl_sync(0xffffffffu,myrow,key);
const bool valid=row>=0&&row<p.num_rows;
const size_t off=(size_t)(valid?row:0)*rowb+piece*16;
uint8_t*dk=stg+key*FR+piece*16;
cp16(dk,p.kc+off,valid);
cp16(dk+32*FR,p.vc+off,valid);
}
};
int prow[PF];
if constexpr(EARLY){
const int kw1s=min(keys_max,kw0+p.chunk);
#pragma unroll
for(int t2=0;t2<PF;t2++){
const int pos=kw0+t2*32+lane;
int e= -1;
if(pos<kw1s)asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(e): "l"(pt+(p.page==1?pos:pos/p.page)));
prow[t2]=e;
}
{
uint32_t sink=(uint32_t)seq_early^(uint32_t)cloc^__float_as_uint(ksc_e)^__float_as_uint(vsc_e)^(uint32_t)epoch0;
#pragma unroll
for(int t2=0;t2<PF;t2++)sink^=(uint32_t)prow[t2];
asm volatile("mov.b32 %0, %0;" : "+r"(sink));
}
#pragma unroll
for(int t2=0;t2<PF;t2++)
if(p.page!=1&&prow[t2]>=0)prow[t2]=prow[t2]*p.page+(kw0+t2*32+lane)%p.page;
asm volatile("griddepcontrol.wait;" ::: "memory");
{
"""+_d118+r"""#pragma unroll
for(int t2=0;t2<PF;t2++){
if(wig==0){
const int tf=t2+PF,pos=kw0+tf*32+lane;
int*dst= &ptq[sub][tf&7][lane];
if(p.page==1&&pos<kw1s)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)),"l"(pt+pos));
else if(pos<kw1s){const int e=__ldg(pt+pos/p.page);*dst=e<0? -1:e*p.page+pos%p.page;}
else*dst= -1;
}
issue_tile(t2,prow[t2]);
cp_commit();
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
if constexpr(!EARLY){
{
"""+_d118+r"""}
const int seq=EARLY?seq_early:p.seq_lens[0];
if(STAMP&&threadIdx.x==0&&seq>=0)ST(1);
const int hi=seq+1;
const int c1k=min(hi,c0k+NSUB*p.chunk);

const int kwc=EARLY?min(seq,kw0+p.chunk):min(hi,kw0+p.chunk);
const int ntile=kw0<kwc?(kwc-kw0+31)/32:0;
if constexpr(!EARLY){
if(c0k>=hi&& !FIN)return;
#pragma unroll
for(int t2=0;t2<PF;t2++){
const int pos=kw0+t2*32+lane;
prow[t2]= -1;
if(wig==0&&t2<ntile&&pos<kwc)prow[t2]=p.page==1?pt[pos]:pt[pos/p.page]*p.page+pos%p.page;
}
}
float kscale,vscale;
if constexpr(EARLY){kscale=ksc_e;vscale=vsc_e;}else{kscale= *p.k_scale;vscale= *p.v_scale;}
{
const int l8=lane&7,s8=lane>>3,d0=8*l8;
#pragma unroll
for(int i=0;i<4;i++){
const int row=4*(warp+8*i)+s8;
if(4*(warp+8*i)>=2*G)break;
const bool ok=row<2*G;
const int hh=row/G,rr=row%G;
"""+_d71+r"""for(int e=0;e<4;e++)hv[e]=pack_h2(x[2*e]*r,x[2*e+1]*r);
if constexpr(F8){
const uint32_t e0=f2_e4m3(x[0]*r,x[1]*r)|(f2_e4m3(x[2]*r,x[3]*r)<<16);
const uint32_t e1=f2_e4m3(x[4]*r,x[5]*r)|(f2_e4m3(x[6]*r,x[7]*r)<<16);
*reinterpret_cast<uint2*>(&q8s[hh][rr*D+d0])=make_uint2(e0,e1);
}else{
*reinterpret_cast<uint4*>(&qs[hh][rr*D+d0])=make_uint4(hv[0],hv[1],hv[2],hv[3]);
}
}
}
const bool has_new=c0k<=seq&&seq<c0k+NSUB*p.chunk;
if constexpr(EARLY){
if(has_new){

for(int i=tid;i<FSTAGE_B/16;i+=256){
const int byte=i*16;
const bool row0=(byte<2*D)||(byte>=32*FR&&byte<32*FR+2*D);
if(!row0)*reinterpret_cast<uint4*>(syn+byte)=make_uint4(0u,0u,0u,0u);
}
if(warp<2){
const int kv=warp;
float2 x=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&knew));
float ss=x.x*x.x+x.y*x.y;
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
const float r=rsqrtf(ss*(1.f/D)+1e-5f);
const uint8_t k0=to_e4m3(x.x*r/kscale),k1=to_e4m3(x.y*r/kscale);
float2 v=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vnew));
const uint8_t v0=to_e4m3(v.x/vscale),v1=to_e4m3(v.y/vscale);
syn[kv*D+2*lane]=k0;syn[kv*D+2*lane+1]=k1;
syn[32*FR+kv*D+2*lane]=v0;syn[32*FR+kv*D+2*lane+1]=v1;
const size_t rowoff=(size_t)cloc*rowb+kv*D;
p.kc[rowoff+2*lane]=k0;p.kc[rowoff+2*lane+1]=k1;
p.vc[rowoff+2*lane]=v0;p.vc[rowoff+2*lane+1]=v1;
}
}
}else{
if(c1k>seq){
for(int row=warp;row<2;row+=8){
const int kv=row;
const __nv_bfloat16*src=p.qkv+(size_t)(p.hq+kv)*D;
"""+_d72+r"""const float r=rsqrtf(ss*(1.f/D)+1e-5f);
const size_t rowoff=(size_t)p.cache_loc[0]*rowb+kv*D;
"""+_d73+r"""}
__syncthreads();
uint32_t qb[4][2];
uint32_t qb8[2][2];
if constexpr(F8){
const uint8_t*qr=q8s[hl]+g*D;
#pragma unroll
for(int ks=0;ks<2;ks++){qb8[ks][0]=ld32s(qr+32*ks+4*t);qb8[ks][1]=ld32s(qr+32*ks+16+4*t);}
}else{
const __half*qr=qs[hl]+g*D;
#pragma unroll
for(int ks=0;ks<4;ks++){
uint2 x= *reinterpret_cast<const uint2*>(qr+16*ks+4*t);
qb[ks][0]=x.x;qb[ks][1]=x.y;
}
}
const float sl2=p.sm_scale*p.qk_factor*kscale*1.4426950408889634f;
float m_[2]={PFB1_NEG,PFB1_NEG},l_[2]={0.f,0.f},o[4][4];
#pragma unroll
for(int dt=0;dt<4;dt++)o[dt][0]=o[dt][1]=o[dt][2]=o[dt][3]=0.f;
auto rowof=[&](int it)->int{
const int pos=kw0+it*32+lane;
if(it>=ntile||pos>=kwc)return-1;
return p.page==1?pt[pos]:pt[pos/p.page]*p.page+pos%p.page;
};
if constexpr(!EARLY){
if(wig==0)
for(int t2=0;t2<PF;t2++)ptq[sub][t2][lane]=prow[t2];
bar_sync(1+sub,32*GW);
}
auto issue=[&](int it){
if(it<ntile){
const int myrow=ptq[sub][it&7][lane];
if(wig==0){
const int tf=it+PF,pos=kw0+tf*32+lane;
int*dst= &ptq[sub][tf&7][lane];
if(p.page==1&&tf<ntile&&pos<kwc)
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((uint32_t)__cvta_generic_to_shared(dst)),"l"(pt+pos));
else
*dst=rowof(tf);
}
issue_tile(it%FSX,myrow);
}
cp_commit();
};
if constexpr(!EARLY){
#pragma unroll
for(int s=0;s<PF;s++)issue(s);
}
if(STAMP&&threadIdx.x==0)ST(2);
auto tile8=[&](const uint8_t*kt,int kb,int kwend){
const uint8_t*vt=kt+32*FR;
const int qp=seq;
if(kb>qp)return;
float s[2][4];
#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][0]=s[mt][1]=s[mt][2]=s[mt][3]=0.f;
const uint8_t*r0=kt+(mt*16+g)*FR+4*t;
const uint8_t*r1=r0+8*FR;
#pragma unroll
for(int ks=0;ks<2;ks++)
mma_fp8(s[mt],ld32s(r0+32*ks),ld32s(r1+32*ks),ld32s(r0+32*ks+16),ld32s(r1+32*ks+16),qb8[ks][0],qb8[ks][1]);
}

uint2 w[8];
#pragma unroll
for(int j=0;j<8;j++){
const int key=(j&1)+2*t+((j>>1)&1)*8+(j>>2)*16;
w[j]= *reinterpret_cast<const uint2*>(vt+key*FR+8*g);
}
"""+_d119+r"""const float b0=8.f-m_[0],b1=8.f-m_[1];
"""+_d76+r"""float mx0=PFB1_NEG,mx1=PFB1_NEG;
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
"""+_d120+r"""float e0=s[mt][2*hh]<=0.5f*PFB1_NEG?0.f:ex2(s[mt][2*hh]-nm0+8.f);
float e1=s[mt][2*hh+1]<=0.5f*PFB1_NEG?0.f:ex2(s[mt][2*hh+1]-nm1+8.f);
s[mt][2*hh]=e0;s[mt][2*hh+1]=e1;
sum0+=e0;sum1+=e1;
}
}
l_[0]+=sum0;
l_[1]+=sum1;

uint32_t pb[2];
#pragma unroll
for(int mt=0;mt<2;mt++)
pb[mt]=h2_e4m3(movtrans(pack_h2(s[mt][0],s[mt][1])))|(h2_e4m3(movtrans(pack_h2(s[mt][2],s[mt][3])))<<16);

uint32_t a0[4],a1[4],a2[4],a3[4];
tr4(w[0].x,w[1].x,w[2].x,w[3].x,a0);tr4(w[0].y,w[1].y,w[2].y,w[3].y,a1);
tr4(w[4].x,w[5].x,w[6].x,w[7].x,a2);tr4(w[4].y,w[5].y,w[6].y,w[7].y,a3);
#pragma unroll
for(int dt=0;dt<4;dt++)mma_fp8(o[dt],a0[dt],a1[dt],a2[dt],a3[dt],pb[0],pb[1]);
};
auto tile=[&](const uint8_t*kt,int kb,int kwend){
const uint8_t*vt=kt+32*FR;
uint32_t ka[2][4][4];
#pragma unroll
"""+_d74+r"""uint32_t va[2][4][4];
#pragma unroll
for(int mt=0;mt<2;mt++)
"""+_d75+r"""const int qp=seq;
if(kb>qp)return;
float s[2][4];
#pragma unroll
for(int mt=0;mt<2;mt++){
s[mt][0]=s[mt][1]=s[mt][2]=s[mt][3]=0.f;
#pragma unroll
for(int ks=0;ks<4;ks++)mma16(s[mt],ka[mt][ks],qb[ks][0],qb[ks][1]);
}
"""+_d119+r"""const float b0= -m_[0],b1= -m_[1];
"""+_d76+r"""float mx0=PFB1_NEG,mx1=PFB1_NEG;
#pragma unroll
for(int mt=0;mt<2;mt++)
#pragma unroll
"""+_d120+r"""float e0=s[mt][2*hh]<=0.5f*PFB1_NEG?0.f:ex2(s[mt][2*hh]-nm0);
float e1=s[mt][2*hh+1]<=0.5f*PFB1_NEG?0.f:ex2(s[mt][2*hh+1]-nm1);
s[mt][2*hh]=e0;s[mt][2*hh+1]=e1;
sum0+=e0;sum1+=e1;
}
}
l_[0]+=sum0;
l_[1]+=sum1;
"""+_d77+r"""for(int dt=0;dt<4;dt++)mma16(o[dt],va[mt][dt],pb0,pb1);
}
};
for(int it=0;it<ntile;it++){
cp_wait<FSX-2>();
bar_sync(1+sub,32*GW);
if(STAMP&&it==0&&threadIdx.x==0)ST(3);
issue(it+PF);
if constexpr(F8)tile8(myring+(it%FSX)*FSTAGE_B+hl*D,kw0+it*32,kwc);
else tile(myring+(it%FSX)*FSTAGE_B+hl*D,kw0+it*32,kwc);
}
if constexpr(EARLY){
if(kw0<=seq&&seq<kw0+p.chunk){if constexpr(F8)tile8(syn+hl*D,seq,seq+1);else tile(syn+hl*D,seq,seq+1);}
}
if(STAMP&&lane==0&&wig==0)ST(4+sub);
if constexpr(FIN){
constexpr int NC=PFB1_NCOPY,AN=2*G*D+2*G;
float*oacc=p.acc+(1-(epoch0&1))*NC*AN;
for(int i=split*256+tid;i<NC*AN;i+=(int)gridDim.x*256)oacc[i]=0.f;
if(split==0&&tid==0)p.sync[4+(1-(epoch0&1))*514]=0;
}
cp_wait<0>();

__syncthreads();
float*mrg=reinterpret_cast<float*>(ring);
{
float*my=mrg+(sub*2+hl)*G*66;
float l0=l_[0],l1=l_[1];
"""+_d78+r"""my[r0*66+8*g+dt]=o[dt][0];my[r1*66+8*g+dt]=o[dt][1];
my[r0*66+8*g+4+dt]=o[dt][2];my[r1*66+8*g+4+dt]=o[dt][3];
}
if(g==0){my[r0*66+64]=m_[0];my[r0*66+65]=l0;my[r1*66+64]=m_[1];my[r1*66+65]=l1;}
}
__syncthreads();
const int hh=tid>>7,r=(tid>>4)&7,d0=(tid&15)*4;
float M=PFB1_NEG;
"""+_d79+r"""const float*srcp=mrg+((w*2+hh)*G+r)*66;
const float sc=ex2(srcp[64]-M);
lsum+=srcp[65]*sc;
#pragma unroll
for(int i=0;i<4;i++)acc[i]+=srcp[d0+i]*sc;
}
if(STAMP&&tid==0)ST(8);
const size_t bb=((size_t)hh*p.nsplit+split)*G+r;
if constexpr(!FIN){
"""+_d80+r"""

constexpr int NCOPY=PFB1_NCOPY,ACCN=2*G*D+2*G;
const int ridx=hh*G+r;
const int nct=(int)gridDim.x;
float*const regacc=p.acc+(epoch0&1)*NCOPY*ACCN;
int*const rs=p.sync+4+(epoch0&1)*514;
const bool none= !(lsum>0.f);
const bool inr=none||(M> -80.f&&M<80.f);
const int anybad=__syncthreads_or(!inr);
if(!anybad){
if(!none){
const float w=ex2(M);
float*myacc=regacc+(split%NCOPY)*ACCN;
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(myacc+ridx*D+d0),"f"(acc[0]*w),"f"(acc[1]*w),
"f"(acc[2]*w),"f"(acc[3]*w): "memory");
if(d0==0)atomicAdd(myacc+2*G*D+ridx,lsum*w);
}
}else{
*reinterpret_cast<float4*>(p.part_o+bb*D+d0)=make_float4(acc[0],acc[1],acc[2],acc[3]);
if(d0==0)reinterpret_cast<float2*>(p.part_ml)[bb]=make_float2(M,lsum);
if(tid==0)rs[2+atomicAdd(rs,1)]=split;
}
__syncthreads();
if(STAMP&&tid==0)ST(9);
__shared__ int s_arrive;
if(tid==0){
int old;
asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;" : "=r"(old): "l"(p.sync): "memory");
if(old==nct-1){
p.sync[0]=0;
asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p.sync+1),"r"(epoch0+1): "memory");
}
s_arrive=old;
}
__syncthreads();
if(STAMP&&tid==0)ST(10);
const int arrive=s_arrive;
#if PFB1_FINALL
if(arrive!=nct-1)return;
#else
const int nf=nct>=16?16:1;
if(arrive<nct-nf)return;
if(nct>=16&&ridx!=nct-1-arrive)return;
if(arrive!=nct-1){
int v;
do{asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(p.sync+1): "memory");}while(v==epoch0);
}
#endif
if(STAMP&&(tid&15)==0)ST(12);
float a[4];
{
float4 gv[NCOPY];float lv[NCOPY];
#pragma unroll
for(int c2=0;c2<NCOPY;c2++){
gv[c2]=__ldcg(reinterpret_cast<const float4*>(regacc+c2*ACCN+ridx*D+d0));
lv[c2]=__ldcg(regacc+c2*ACCN+2*G*D+ridx);
}
float ls=0.f,ac[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int c2=0;c2<NCOPY;c2++){ls+=lv[c2];ac[0]+=gv[c2].x;ac[1]+=gv[c2].y;ac[2]+=gv[c2].z;ac[3]+=gv[c2].w;}
const int nbad=__ldcg(rs);
if(nbad>0){
float Mx=ls>0.f?0.f:PFB1_NEG;
for(int q=0;q<nbad;q++){
const int s2=__ldcg(rs+2+q);
const size_t b2=((size_t)hh*p.nsplit+s2)*G+r;
const float2 ml=__ldcg(reinterpret_cast<const float2*>(p.part_ml)+b2);
if(!(ml.y>0.f))continue;
const float4 ov=__ldcg(reinterpret_cast<const float4*>(p.part_o+b2*D+d0));
const float nm=fmaxf(Mx,ml.x),c=ex2(Mx-nm),w=ex2(ml.x-nm);
ls=ls*c+ml.y*w;
ac[0]=ac[0]*c+ov.x*w;ac[1]=ac[1]*c+ov.y*w;ac[2]=ac[2]*c+ov.z*w;ac[3]=ac[3]*c+ov.w*w;
Mx=nm;
}
}
const float inv=vscale/ls;
#pragma unroll
for(int i=0;i<4;i++)a[i]=ac[i]*inv;
if(STAMP&&(tid&15)==0&&inv==inv)ST(13);
}
const unsigned hm=0xffffu<<(lane&16);
float ss=a[0]*a[0]+a[1]*a[1]+a[2]*a[2]+a[3]*a[3];
#pragma unroll
for(int m=1;m<16;m<<=1)ss+=__shfl_xor_sync(hm,ss,m);
const float rn=rsqrtf(ss*(1.f/D)+1e-5f);
const __nv_bfloat162*gp=reinterpret_cast<const __nv_bfloat162*>(&graw);
const float2 g01=__bfloat1622float2(gp[0]),g23=__bfloat1622float2(gp[1]);
__nv_bfloat162 o2[2];
if(p.outf){
*reinterpret_cast<float4*>(p.outf+ridx*D+d0)=make_float4(a[0]*rn,a[1]*rn,a[2]*rn,a[3]*rn);
}else{
o2[0]=__floats2bfloat162_rn(a[0]*rn/(1.f+__expf(-g01.x)),a[1]*rn/(1.f+__expf(-g01.y)));
o2[1]=__floats2bfloat162_rn(a[2]*rn/(1.f+__expf(-g23.x)),a[3]*rn/(1.f+__expf(-g23.y)));
*reinterpret_cast<uint2*>(p.out+ridx*D+d0)= *reinterpret_cast<uint2*>(o2);
}
if(STAMP&&(tid&15)==0)ST(14);
}
#undef ST


template<bool STAMP=false>
__global__ void __launch_bounds__(256)fb1_combine(P1 p){
if(STAMP&&threadIdx.x==0)p.stamps[p.nsplit*16+blockIdx.x*4+0]=gtime();
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int h=blockIdx.x;
const int kvh=h/G,r=h%G,R=G;
const int seq=p.seq_lens[0];
const int hi=seq+1;
const int ch=p.chunk*NSUB;
const int ns=(hi+ch-1)/ch;
const size_t base=(size_t)kvh*p.nsplit;
const float2*ml=reinterpret_cast<const float2*>(p.part_ml);
float M=PFB1_NEG,lsum=0.f,a0=0.f,a1=0.f;
const float2 gv=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p.qkv+(size_t)(p.hq+2*p.hkv)*D+h*D+2*lane));
const float vsc= *p.v_scale;
asm volatile("griddepcontrol.wait;" ::: "memory");
if(STAMP&&threadIdx.x==0)p.stamps[p.nsplit*16+blockIdx.x*4+1]=gtime();
constexpr int CU=8;
if(p.nsplit<=32){
"""+_d63+r"""v[u]=make_float2(PFB1_NEG,0.f);ov[u]=make_float2(0.f,0.f);
}
}
float bm=M;
"""+_d64+r"""float MM=PFB1_NEG;
"""+_d65+r"""*reinterpret_cast<__nv_bfloat162*>(p.out+h*D+2*lane)=__floats2bfloat162_rn(o0,o1);
if(STAMP&&lane==0)p.stamps[p.nsplit*16+blockIdx.x*4+2]=gtime();
}

template<bool E,bool F,bool S=false,bool F8=false>
static void launch_fb1(const P1&p,cudaStream_t st){
constexpr int smem=NSUB*FSX*FSTAGE_B;
static bool init=false;
if(!init){cudaFuncSetAttribute(fb1_kernel<E,F,S,F8>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);init=true;}
{cudaLaunchConfig_t c1={};c1.gridDim=dim3(p.nsplit);c1.blockDim=dim3(256);c1.dynamicSmemBytes=smem;c1.stream=st;
cudaLaunchAttribute l1[1];l1[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;l1[0].val.programmaticStreamSerializationAllowed=1;
c1.attrs=l1;c1.numAttrs=1;cudaLaunchKernelEx(&c1,fb1_kernel<E,F,S,F8>,p);}
if constexpr(!F){
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(p.hq);cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=0;cfg.stream=st;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaLaunchKernelEx(&cfg,fb1_combine<S>,p);
}
}
}

void fb1(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor acc,torch::Tensor sync,
torch::Tensor out,int64_t hq,int64_t hkv,int64_t page,int64_t chunk,int64_t nsplit,double qk_factor,double sm_scale,
"""+_d121+r"""p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.outf=nullptr;
"""+_d122+r"""void fb1_ng(torch::Tensor qkv,torch::Tensor cache_loc,torch::Tensor page_table,torch::Tensor seq_lens,torch::Tensor kc,torch::Tensor vc,
torch::Tensor k_scale,torch::Tensor v_scale,torch::Tensor part_o,torch::Tensor part_ml,torch::Tensor acc,torch::Tensor sync,
torch::Tensor out,torch::Tensor outf,int64_t hq,int64_t hkv,int64_t page,int64_t chunk,int64_t nsplit,double qk_factor,double sm_scale,
"""+_d121+r"""p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());p.outf=outf.data_ptr<float>();
"""+_d122)
A9_PFB1 = _bg_load(name="pfb_att_fb1_v7c2f1q5f_gsf", cpp_sources="void fb1(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, double, double, int64_t, torch::Tensor); void fb1_ng(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, double, double, int64_t, torch::Tensor);",
cuda_sources=A9_PFB1_SRC, functions=["fb1", "fb1_ng"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
A9_PFB1_VARIANT = 3
A9_PFB1_ACC = torch.zeros(2 * 8 * (2 * 8 * 64 + 2 * 8), dtype=torch.float32, device="cuda")
A9_PFB1_SYNC = torch.zeros(4 + 2 * 514, dtype=torch.int32, device="cuda")
A9_PFB1_STAMPS = torch.zeros(132 * 16 + 16 * 4 + 64, dtype=torch.int64, device="cuda") if A9_PFB1_VARIANT >= 10 else torch.empty(0, dtype=torch.int64, device="cuda")


def A9_fb1_path(data):
 cfg = data["config"]
 hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
 pt = data["page_table"]
 keys_max = pt.shape[1] * page
 nsub = 4
 sub = -(-keys_max // (A9_SMS * nsub))
 sub = -(-sub // 32) * 32
 nsplit = -(-keys_max // (sub * nsub))
 dev = data["qkv"].device
 part_o = torch.empty((hkv, nsplit, 8, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((hkv, nsplit, 8, 2), dtype=torch.float32, device=dev)
 out = torch.empty((1, 1, hq * 64), dtype=torch.bfloat16, device=dev)
 A9_PFB1.fb1(data["qkv"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
part_o, part_ml, A9_PFB1_ACC, A9_PFB1_SYNC, out, hq, hkv, page, sub, nsplit, float(cfg["qk_factor"] if "qk_factor" in cfg else cfg["qk_scale_factor"]),
float(cfg["sm_scale"]), A9_PFB1_VARIANT, A9_PFB1_STAMPS)
 return out


def A9_full_path(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 if (A9_PFB1_VARIANT >= 0 and B == 1 and L == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
and data["page_table"].shape[1] * cfg["page_size"] >= 4 * 32 * A9_SMS):
  return A9_fb1_path(data)


 hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
 pt = data["page_table"]
 keys_max = pt.shape[1] * page
 nsub = (6 if B >= 2 else 4) if L == 1 else 2
 ctas = B * (hkv // 2)
 nsplit = max(1, A9_SMS // ctas)
 sub = -(-keys_max // (nsplit * nsub))
 sub = -(-sub // 32) * 32
 nsplit = -(-keys_max // (sub * nsub))
 s_tot = nsplit * nsub
 dev = data["qkv"].device
 R = L * 8
 part_o = torch.empty((B, hkv, s_tot, R, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((B, hkv, s_tot, R, 2), dtype=torch.float32, device=dev)
 out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
 A9_ext.attention_full(data["qkv"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"], data["v_cache"],
data["k_scale"], data["v_scale"], part_o, part_ml, out, B, L, hq, hkv, page, sub, nsplit,
s_tot, float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
 return out

A9_SVC_ON = True
A9_SVC_MAXBH = 4


def A9_svc_path(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=data["qkv"].device)
 A9_ext.attention_svc(data["qkv"], data["positions"], data["cache_loc"], data["page_table"], data["seq_lens"], data["k_cache"],
data["v_cache"], data["k_scale"], data["v_scale"], out, B, L, hq, hkv, page, window,
float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
 return out

A9_SVH_ON = True
A9_SVH_MAXCL = 7


def A9_svh_path(data):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, page, window = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=data["qkv"].device)
 A9_ext.attention_svh(data["qkv"], data["positions"], data["cache_loc"], data["page_table"], data["seq_lens"], data["k_cache"],
data["v_cache"], data["k_scale"], data["v_scale"], out, B, L, hq, hkv, page, window,
float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
 return out

A9_DS2_ON = True
A9_DS2_MAXB = 32
A9_DSX8C_ON = True
A9_DSX8C_MINB, A9_DSX8C_MAXB = 9, 16
A9_DS2X_MINB = 17


A9_DSC_ON = True
A9_DSC_MAXB = 8


A9_DSCH_ON = True
A9_DSCH_MAXBH = 16


A9_DSX8CH_ON = True
A9_DSX8CH_MINB, A9_DSX8CH_MAXB = 9, 16




def A9_ds2_path(data):
 cfg = data["config"]
 B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 pt = data["page_table"]
 keys_max = min(pt.shape[1] * page, window)
 dsx8c = A9_DSX8C_ON and A9_DSX8C_MINB <= B <= A9_DSX8C_MAXB
 ds2x = B >= A9_DS2X_MINB or dsx8c
 nsplit = -(-keys_max // (256 if ds2x else 128))
 dev = data["qkv"].device
 part_o = torch.empty((B, hkv, nsplit, 8, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((B, hkv, nsplit, 8, 2), dtype=torch.float32, device=dev)
 out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)



 if dsx8c and nsplit == 8:
  fn = A9_ext.attention_dsx8ch if (A9_DSX8CH_ON and A9_DSX8CH_MINB <= B <= A9_DSX8CH_MAXB) else A9_ext.attention_ds2x
 elif ds2x:
  fn = A9_ext.attention_ds2x
 elif A9_DSC_ON and nsplit == 16 and B <= A9_DSC_MAXB:
  fn = A9_ext.attention_dsch if (A9_DSCH_ON and B * hkv <= A9_DSCH_MAXBH) else A9_ext.attention_ds2
 else:
  fn = A9_ext.attention_ds2
 fn(data["qkv"], data["positions"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"], data["v_cache"],
data["k_scale"], data["v_scale"], part_o, part_ml, out, B, hq, hkv, page, window, nsplit,
float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
 return out



A9_WIDE_MIN_BATCH = 16


def A9_wide_path(data):

 from sgl_kernel.flash_attn import flash_attn_with_kvcache
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], 64, cfg["page_size"]
 T = B * L
 qkv = data["qkv"].view(T, -1)
 q8 = torch.empty((T, hq, hkv * d), dtype=torch.float8_e4m3fn, device=qkv.device)
 window = cfg["window"]
 c6 = A9_c6_meta(data, B, L, hq, 1, hkv * d, page, window, qkv.device)
 e = A9_c6_none(qkv.device)
 A9_ext.pre128(qkv, data["positions"], data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"],
data["v_scale"], q8, hq, hkv, float(cfg["rope_theta"]),
c6[0] if c6 else e, data["cu_seqlens_q"] if c6 else e, data["cache_seqlens"] if c6 else e, c6[1] if c6 else [])
 descale = {}
 if cfg["kv_scale"] != 1.0:
  descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(B, 1),
v_descale=data["v_scale"].reshape(1, 1).expand(B, 1))
 o = flash_attn_with_kvcache(q=q8, k_cache=data["k_cache"].view(-1, page, 1, hkv * d),
v_cache=data["v_cache"].view(-1, page, 1, hkv * d), page_table=data["page_table"],
cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=L,
softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
window_size=(window - 1, 0) if window else (-1, -1),
scheduler_metadata=c6[0] if c6 else None,
**({"num_splits": c6[2]} if c6 and c6[2] else {}), **descale)
 if isinstance(o, tuple):
  o = o[0]
 out = torch.empty((T, hq * d), dtype=torch.bfloat16, device=qkv.device)
 A9_ext.ng128(o, qkv, out, hq, hkv)
 return out.view(B, L, hq * d)


def A9_use_wide(cfg):
 return (cfg["q_len"] > 1 and not cfg["window"] and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16
and cfg["batch"] >= A9_WIDE_MIN_BATCH)

def A_kernel_fn(data):
 cfg = data["config"]
 if A9_use_wide(cfg):
  return A9_wide_path(data)
 if not cfg["window"] and cfg["q_len"] == 1 and cfg["num_kv_heads"] % 2 == 0:
  return A9_full_path(data)
 if (A9_SVH_ON and cfg["q_len"] > 1 and cfg["q_len"] <= 8 and cfg["window"] and cfg["window"] <= 2048
and cfg["batch"] * cfg["num_kv_heads"] * (2 if cfg["q_len"] > 4 else 1) <= A9_SVH_MAXCL and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]):
  return A9_svh_path(data)
 if (A9_SVC_ON and cfg["q_len"] > 1 and cfg["q_len"] <= 8 and cfg["window"] and cfg["window"] <= 2048
and cfg["batch"] * cfg["num_kv_heads"] <= A9_SVC_MAXBH and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]):
  return A9_svc_path(data)

 if (A9_DS2_ON and cfg["q_len"] == 1 and cfg["window"] and cfg["batch"] <= A9_DS2_MAXB and cfg["num_kv_heads"] % 2 == 0
and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]):
  return A9_ds2_path(data)


 return A9_fa3_path(data)




A9_C64_BN, A9_C64_ON = 128, False



from typing import TypedDict
import types

import torch
from torch.utils.cpp_extension import load_inline

M_N_EXPERTS = 256
M_TOP_K = 8
M_LOCAL = 32
M_H = 4096
M_I = 4096
M_NT = 16
M_SMALL_MAX = 32
M_BIG_MAX = 512

RGN_SRC = (r"""
#ifdef T2_HOT
#define RGN_T2(a, b) gemm_t2<a, b, 1>
#define RGN_T2R(a, b) gemm_t2<a, b, 1, 1>
#define RGN_T2SR(a, b) gemm_t2<a, b, 0, 1>
#define RGN_T2S(a, b) gemm_t2<a, b, 0>
#else
#define RGN_T2(a, b) gemm_t2<a, b>
#define RGN_T2S(a, b) gemm_t2<a, b>
#endif

__device__ __forceinline__ float rn_fma(float a,float b,float c){float r;asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r): "f"(a),"f"(b),"f"(c));return r;}
__device__ __forceinline__ float rn_mul(float a,float b){float r;asm("mul.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rn_add(float a,float b){float r;asm("add.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rn_rsqrt(float a){float r;asm("rsqrt.approx.f32 %0,%1;" : "=f"(r): "f"(a));return r;}
template<bool F32>
__global__ void __launch_bounds__(1024)route_gather_n(const int*__restrict__ ids,const float*__restrict__ wts,int n,
const int*__restrict__ lsp,int*__restrict__ slot_tok,float*__restrict__ slot_w,
int*__restrict__ tok_slot,BigMeta*__restrict__ meta,const void*__restrict__ xsrc,
int64_t sstride,const float*__restrict__ nw,float eps,__nv_bfloat16*__restrict__ xg,
int p1,int p2,float*__restrict__ wsz){
const int Tq=n>>3;
const bool rsp=8*Tq<=2*(int)gridDim.x&&4*Tq<=(int)gridDim.x-1;
const int rows_n=rsp?4*Tq:(Tq+1)/2;
const bool rlt=rows_n<=(int)gridDim.x-1;
const bool w0=rlt?((int)blockIdx.x==(int)gridDim.x-1):(blockIdx.x==0);
__shared__ unsigned short wcnt[(4096+31)/32+1][NE+1];
__shared__ int cnt[NE],off[NE+1];
__shared__ float nred[2][2][16];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,nwarps=blockDim.x>>5;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int nq=(n+31)>>5;
const int local_start= *lsp;
__shared__ int s_ts[4096];


const int half=tid>>9,ht=tid&511,hw=ht>>5,c=ht*8,T=n>>3;
const float4 w0v= *reinterpret_cast<const float4*>(nw+c),w1v= *reinterpret_cast<const float4*>(nw+c+4);
const float ww[8]={w0v.x,w0v.y,w0v.z,w0v.w,w1v.x,w1v.y,w1v.z,w1v.w};
int par=0;
auto norm_row=[&](int tk)->uint4{
float f[8];
if constexpr(F32){
const float*row=reinterpret_cast<const float*>(xsrc)+(size_t)tk*sstride+c;
const float4 a= *reinterpret_cast<const float4*>(row),b= *reinterpret_cast<const float4*>(row+4);
const float g[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
for(int i=0;i<8;i++)f[i]=__bfloat162float(__float2bfloat16(g[i]));
}else{
const uint4 v= *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(xsrc)+(size_t)tk*sstride+c);
"""+_d123+r"""if(lane==0)nred[half][par][hw]=sq;
asm volatile("bar.sync %0, 512;" :: "r"(1+half): "memory");
float tot=0.f;
#pragma unroll
for(int i=0;i<16;i++)tot=rn_add(tot,nred[half][par][i]);
par^=1;
"""+_d124+r"""return o;
};
const int rsp_h=blockIdx.x*2+half;
const int t0=rsp?(rsp_h>>3):rsp_h;
uint4 o0=make_uint4(0,0,0,0);
if(t0<T)o0=norm_row(t0);
for(int i=tid;i<nq*(NE+1);i+=blockDim.x)(&wcnt[0][0])[i]=0;
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
const int rsc2_d=rsc2_dirty_load(meta);
if((int)blockIdx.x>=rows_n&& !w0){rsc2_zero(rsc2_d,wsz,rows_n);return;}

int idv[4];float wv[4];
#pragma unroll
for(int r=0;r<4;r++){
const int q=warp+r*nwarps,i=q*32+lane;
idv[r]= -1;wv[r]=0.f;
if(q<nq&&i<n){idv[r]=ids[i];if(w0)wv[r]=wts[i];}
}
rsc2_zero(rsc2_d,wsz,rows_n);
int ec[4];unsigned mc[4];
#pragma unroll
for(int r=0;r<4;r++){
const int q=warp+r*nwarps;
int i=q*32+lane,e= -1;
if(q<nq&&i<n){int v=idv[r]-local_start;if(v>=0&&v<NE)e=v;}
"""+_d125+r"""static_assert(NE==32,"mdb rlt4: warp = expert, lane = expert");
const int cl=cnt[lane];
int exw;
{
int iw=cl;
#pragma unroll
for(int d=1;d<32;d<<=1){const int u=__shfl_up_sync(0xffffffffu,iw,d);if(lane>=d)iw+=u;}
exw=iw-cl;
}
if(w0){
const int nl=(cl+BG_TOK-1)/BG_TOK;
const int ce=cnt[warp],nce=(ce+BG_TOK-1)/BG_TOK;
const int offw=__shfl_sync(0xffffffffu,exw,warp);
#ifdef T2_HOT

const int cbw=__reduce_add_sync(0xffffffffu,((cl>ce)||(cl==ce&&lane<warp))?nl:0);
if(__any_sync(0xffffffffu,nl>1)){



const int totc=__reduce_add_sync(0xffffffffu,nl);
int lim=totc;
{const int T=totc*32,q=T/p1,r=T-q*p1;if(r!=0&&2*r<=p1)lim=min(lim,q*p1/32);}
{const int T=totc*16,q=T/p2,r=T-q*p2;if(r!=0&&2*r<=p2)lim=min(lim,q*p2/16);}
"""+_d126+r"""}else if(lane<nce){
meta->chunk_e[cbw]=warp;meta->chunk_tok0[cbw]=0;
}
#else
const int cbw=__reduce_add_sync(0xffffffffu,lane<warp?nl:0);
for(int k=lane;k<nce;k+=32){meta->chunk_e[cbw+k]=warp;meta->chunk_tok0[cbw+k]=k*BG_TOK;}
#endif
if(lane==0){meta->off[warp]=offw;meta->cnt[warp]=ce;}
if(warp==0){
const int tot=__reduce_add_sync(0xffffffffu,cl),totc0=__reduce_add_sync(0xffffffffu,nl);
if(lane==0){meta->off[NE]=tot;meta->nchunks=totc0;}
}
}

#pragma unroll
for(int r=0;r<4;r++){
const int q=warp+r*nwarps;
if(q>=nq)break;
const int i=q*32+lane,e=ec[r];
const unsigned mask=mc[r];
const int offe=__shfl_sync(0xffffffffu,exw,e<0?0:e);
if(i<n){
int s= -1;
if(e>=0){
s=offe+wcnt[q][e]+__popc(mask&((1u<<lane)-1u));
if(w0){slot_tok[s]=i>>3;slot_w[s]=wv[r];}
}
s_ts[i]=s;
if(w0)tok_slot[i]=s;
}
}

if((int)blockIdx.x>=rows_n)return;
__syncthreads();
if(rsp){
if(t0<T){const int sl=s_ts[t0*8+(rsp_h&7)];if(sl>=0)*reinterpret_cast<uint4*>(xg+(size_t)sl*4096+c)=o0;}
}else
for(int t=t0;t<T;t+=gridDim.x*2){
const uint4 o=t==t0?o0:norm_row(t);
#pragma unroll
for(int k=0;k<8;k++){
const int sl=s_ts[t*8+k];
if(sl>=0)*reinterpret_cast<uint4*>(xg+(size_t)sl*4096+c)=o;
}
}

}


template<typename... KA,typename... AA>
static inline void bfa_pdlk(void(*k)(KA...),int grid,int block,int smem,cudaStream_t st,AA... a){
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(grid);cfg.blockDim=dim3(block);cfg.dynamicSmemBytes=smem;cfg.stream=st;
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
const cudaError_t e=cudaLaunchKernelEx(&cfg,k,a...);
TORCH_CHECK(e==cudaSuccess,"bf16-A pdl launch: ",cudaGetErrorString(e));
}

void moe_big3(torch::Tensor xsrc,int64_t sstride,int64_t f32,torch::Tensor nrm,double eps,torch::Tensor ids,
torch::Tensor wts,torch::Tensor lsp,int64_t M,
torch::Tensor w1L,torch::Tensor w2L,torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,
torch::Tensor slot_tok,torch::Tensor slot_w,torch::Tensor tok_slot,torch::Tensor meta,
torch::Tensor xg,torch::Tensor inter,torch::Tensor ybf,torch::Tensor out,torch::Tensor ws,torch::Tensor cnt,int64_t raw){
"""+_d127+r"""cudaFuncSetAttribute(RGN_T2(2,0),cudaFuncAttributeMaxDynamicSharedMemorySize,st1);
cudaFuncSetAttribute(RGN_T2(1,1),cudaFuncAttributeMaxDynamicSharedMemorySize,st2);
cudaFuncSetAttribute(RGN_T2S(2,0),cudaFuncAttributeMaxDynamicSharedMemorySize,st1);
cudaFuncSetAttribute(RGN_T2S(1,1),cudaFuncAttributeMaxDynamicSharedMemorySize,st2);
cudaFuncSetAttribute(RGN_T2R(2,0),cudaFuncAttributeMaxDynamicSharedMemorySize,st1);
cudaFuncSetAttribute(RGN_T2R(1,1),cudaFuncAttributeMaxDynamicSharedMemorySize,st2);
cudaFuncSetAttribute(RGN_T2SR(2,0),cudaFuncAttributeMaxDynamicSharedMemorySize,st1);
cudaFuncSetAttribute(RGN_T2SR(1,1),cudaFuncAttributeMaxDynamicSharedMemorySize,st2);
cudaFuncSetAttribute(gemm_t2v<1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2v<1,0>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2v<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2v<0,0>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2vg<1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(gemm_t2vg<1,0>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(gemm_t2vg<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(gemm_t2vg<0,1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
}
int n=ids.numel();
int nslots=xg.size(0);
XMaps m1,m2;
make_xmaps(m1,xg.data_ptr(),nslots);
make_xmaps(m2,inter.data_ptr(),nslots);
XMaps m2x;make_xmaps3(m2x,inter.data_ptr(),nslots);
BigMeta*bm=reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
auto rg=f32==1?route_gather_n<true> :route_gather_n<false>;
"""+_d128+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,rg,(const int*)ids.data_ptr<int>(),(const float*)wts.data_ptr<float>(),n,
(const int*)lsp.data_ptr<int>(),slot_tok.data_ptr<int>(),slot_w.data_ptr<float>(),tok_slot.data_ptr<int>(),bm,
(const void*)xsrc.data_ptr(),(int64_t)sstride,(const float*)nrm.data_ptr<float>(),(float)eps,
reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),(int)(2*sms),(int)(RGN_G2*sms),ws.data_ptr<float>());
TORCH_CHECK(e==cudaSuccess,"route_gather_n: ",cudaGetErrorString(e));
}
if(M>32&&raw){
bfa_pdlk(gemm_t2v<1,1>,sms,896,2*st1,stream,w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>());
bfa_pdlk(gemm_t2vg<1,1>,sms,896,3*(st2-1024)+1024,stream,w2L.data_ptr<uint8_t>(),m2x,bm,gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
}else if(M>32){
bfa_pdlk(gemm_t2v<1,0>,sms,896,2*st1,stream,w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>());
bfa_pdlk(gemm_t2vg<1,0>,sms,896,3*(st2-1024)+1024,stream,w2L.data_ptr<uint8_t>(),m2x,bm,gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
}else if(raw){
bfa_pdlk(gemm_t2v<0,1>,sms,896,2*st1,stream,w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>());
bfa_pdlk(M<=16?gemm_t2vg<0,1,1> :gemm_t2vg<0,1>,sms,896,3*(st2-1024)+1024,stream,w2L.data_ptr<uint8_t>(),m2x,bm,gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
}else{
gemm_t2v<0,0><<<sms,896,2*st1,stream>>>(w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>());
RGN_T2S(1,1)<<<RGN_G2*sms,288,st2,stream>>>(w2L.data_ptr<uint8_t>(),m2,bm,gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
}
static bool cbx_attr=false;
if(!cbx_attr){cudaFuncSetAttribute(combine_big2<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);
cudaFuncSetAttribute(combine_big2<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);cbx_attr=true;}
const bool rsc=M<=32&&raw;
bfa_pdlk(rsc?combine_big2<true> :combine_big2<false>,(int)M,512,M<=132?120*1024:0,stream,reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()),tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),ws.data_ptr<float>(),(const BigMeta*)bm,
(int)(RGN_G2*sms)|(M<=16&&raw?(1<<24):0));
}



void moe_big3e(torch::Tensor ss,double eps,int64_t M,torch::Tensor w1L,torch::Tensor w2L,torch::Tensor gs1,torch::Tensor gs2,
torch::Tensor nw,torch::Tensor slot_tok,torch::Tensor slot_w,torch::Tensor tok_slot,torch::Tensor meta,
torch::Tensor xg,torch::Tensor inter,torch::Tensor ybf,torch::Tensor out,torch::Tensor ws,torch::Tensor cnt){
TORCH_CHECK(M>=1&&M<=32,"moe_big3e: M <= 32 only");
TORCH_CHECK(ss.scalar_type()==at::kFloat&&ss.is_contiguous()&&ss.numel()>=128*M&&M%4==0&&
(reinterpret_cast<uintptr_t>(ss.data_ptr())&15)==0,"moe_big3e: ss float [128][M], M % 4 == 0, 16-B aligned");
"""+_d127+r"""cudaFuncSetAttribute(gemm_t2v_er<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2vg<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(gemm_t2vg<0,1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(combine_big2<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);
}
int nslots=xg.size(0);
XMaps m1;
make_xmaps(m1,xg.data_ptr(),nslots);
XMaps m2x;make_xmaps3(m2x,inter.data_ptr(),nslots);
BigMeta*bm=reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
const ErArgs ea{ss.data_ptr<float>(),slot_tok.data_ptr<int>(),(int)M,(float)eps};
bfa_pdlk(gemm_t2v_er<0,1>,sms,896,2*st1,stream,w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>(),ea);
bfa_pdlk(M<=16?gemm_t2vg<0,1,1> :gemm_t2vg<0,1>,sms,896,3*(st2-1024)+1024,stream,w2L.data_ptr<uint8_t>(),m2x,bm,
gs2.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
bfa_pdlk(combine_big2<true>,(int)M,512,M<=132?120*1024:0,stream,reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()),
tok_slot.data_ptr<int>(),slot_w.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),ws.data_ptr<float>(),(const BigMeta*)bm,
(int)(RGN_G2*sms)|(M<=16?(1<<24):0));
}
""")
RGN_CPP = 'void moe_big3(torch::Tensor xsrc, int64_t sstride, int64_t f32, torch::Tensor nrm, double eps, torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, int64_t M, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t raw);\nvoid moe_big3e(torch::Tensor ss, double eps, int64_t M, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt);\n'

M_CUDA_SRC = (r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>











#ifndef NTOK
#define NTOK 16
#endif
#ifndef CW
#define CW 16
#endif
#ifndef STAGES
#define STAGES 4
#endif
#ifndef L2PF_BYTES
#define L2PF_BYTES (0u)
#endif
#define NE 32
#define KGROUPS 64
#define UNITS 256
#define XS_STRIDE (4096 + 8)
#define MAXN 512
#ifndef IPW
#define IPW 1
#endif
#define DM_KB 16
#define DM_LB 4
#define DM_NKB 4
#define DM_SH (11)
#ifndef SPK1
#define SPK1 96
#endif
#ifndef SPK2
#define SPK2 384
#endif
#define STAGE_BYTES (CW * IPW * 1152)

struct Params{
const uint8_t*w1p;const uint8_t*w2p;
const __nv_bfloat16*x;const int*ids;const float*wts;
const float*gs1;const float*gs2;const __nv_bfloat16*nw;
float*hbuf;float*ybuf;__nv_bfloat16*out;
unsigned int*bar;int*tok_slot_g;int*seg_cnt;
int M;int local_start;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t r;asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r): "r"(a),"r"(b),"r"(sel));return r;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a,uint32_t b){
uint32_t r;asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r): "r"(a),"r"(b));return r;
}
__device__ __forceinline__ void mma16816(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__device__ __forceinline__ uint32_t fp4pair(uint32_t q){return(q&0x80008000u)|((q>>6)&0x01C001C0u);}
__device__ __forceinline__ uint32_t scale2(uint32_t s,int ks){
uint32_t v=prmt(s,0u,0x4040u+0x0101u*ks);
return v*16u+0x6C006C00u;
}

__device__ __forceinline__ uint32_t imul(uint32_t a,uint32_t b){uint32_t r;asm("mul.lo.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(b));return r;}
__device__ __forceinline__ uint32_t imulhi(uint32_t a,uint32_t b){uint32_t r;asm("mul.hi.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(b));return r;}
__device__ __forceinline__ uint32_t imad(uint32_t a,uint32_t b,uint32_t c){uint32_t r;asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r): "r"(a),"r"(b),"r"(c));return r;}

__device__ __forceinline__ void dq4(uint32_t w,uint32_t scg,uint32_t sc8,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
const uint32_t M0=0x81C081C0u;
a0=hmul2(w&M0,scg);
a1=hmul2(imul(w,8u)&M0,sc8);
a2=hmul2(imul(w,64u)&M0,scg);
uint32_t t=(imul(w,2u)&0x80008000u)|(imulhi(w,1u<<29)&0x01800180u)|(imulhi(w,1u<<25)&0x00400040u);
a3=hmul2(t,sc8);
}
__device__ __forceinline__ uint32_t scale2m(uint32_t s,int ks){
uint32_t v=prmt(s,0u,0x4040u+0x0101u*ks);
return imad(v,16u,0x6C006C00u);
}


__device__ __forceinline__ void dq4b(uint32_t w,uint32_t spg,uint32_t sp8,int hsel,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
"""+_d129+r"""uint32_t c0=w&M0,c1=(w<<3)&M0,c2=(w<<6)&M0;
uint32_t c3=((w<<1)&0x80008000u)|((w>>3)&0x01800180u)|((w>>7)&0x00400040u);
"""+_d130+r"""__device__ __forceinline__ void dq4x(uint32_t w,uint32_t spg,uint32_t sp8,int hsel,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
"""+_d129+r"""uint32_t c0=w&M0,c1=__funnelshift_l(w,w,6)&M0,c2=__funnelshift_l(w,w,10)&M0;
uint32_t c3=((w<<4)^(w>>4))&M0;
"""+_d130+r"""
__device__ __forceinline__ void dq4xs(uint32_t w,uint32_t spg,uint32_t sp8,int hsel,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
"""+_d129+_d131+r"""

__constant__ uint32_t g_mdbk[4]={16u,64u,1u<<28,1024u};
__device__ __forceinline__ uint32_t sc_lo(uint32_t s){return(s&0x00FF00FFu)*g_mdbk[0]+0x6C006C00u;}
__device__ __forceinline__ uint32_t sc_hi(uint32_t s){return __byte_perm(s,0u,0x4341)*g_mdbk[0]+0x6C006C00u;}
template<int X>
__device__ __forceinline__ void dq4s(uint32_t w,uint32_t spg,uint32_t sp8,int hsel,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
if constexpr(X)dq4xs(w,spg,sp8,hsel,a0,a1,a2,a3);else dq4b(w,spg,sp8,hsel,a0,a1,a2,a3);
}
__device__ __forceinline__ uint32_t smem_u32_(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void ldsm_x4s(uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3,const void*p){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3): "r"(smem_u32_(p)));
}
__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void mbar_init(uint64_t*b,int count){
asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(smem_u32(b)),"r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t*b,uint32_t bytes){
asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(b)),"r"(bytes));
}
__device__ __forceinline__ void mbar_arrive(uint64_t*b){
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(smem_u32(b)): "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t*b,uint32_t parity){
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(smem_u32(b)),"r"(parity),"n"(20000): "memory");
}
__device__ __forceinline__ uint64_t pol_first(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));return p;}
__device__ __forceinline__ uint64_t pol_last(){uint64_t p;asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));return p;}
__device__ __forceinline__ void bulk_g2s(void*dst,const void*src,uint32_t bytes,uint64_t*bar,uint64_t pol){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)),"l"(pol): "memory");
}
__device__ __forceinline__ void l2_prefetch(const void*src,uint32_t bytes){
uint64_t pol=pol_last();
asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" :: "l"(src),"r"(bytes),"l"(pol): "memory");
}
__device__ __forceinline__ void red_add(float*p,float v){
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p),"f"(v): "memory");
}
__device__ __forceinline__ void consumer_sync(){asm volatile("bar.sync 1, %0;" :: "n"(CW*32));}

#define MAXL 2112
#define MAXQ (MAXL / 32 + 2)
struct Route{
int cnt[NE];
int off[NE+1];
int base[NE+1];
short slot_tok[MAXL];
float slot_w[MAXL];
unsigned short wcnt[MAXQ][NE];
short tok_slot_s[MAXL];
};


__device__ __forceinline__ void cp_async16(void*smem_dst,const void*gsrc){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(smem_dst)),"l"(gsrc): "memory");
}
__device__ __forceinline__ void cp_async_wait_all(){
asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void split(long long total,long long&a,long long&b){
const uint32_t t=(uint32_t)total;
a=(long long)(t*blockIdx.x/gridDim.x);
b=(long long)(t*(blockIdx.x+1)/gridDim.x);
}


__device__ __forceinline__ long long split_inv(long long c,long long segsz,long long K){
const uint32_t cc=(uint32_t)c,sz=(uint32_t)segsz,k=(uint32_t)K;
const uint32_t s=cc/(sz+k),x=cc-k*s,cap=(s+1u)*sz;
return(long long)(x<cap?x:cap);
}
template<long long SEGSZ,int K>
__device__ __forceinline__ void split_k(long long total,long long&a,long long&b){
if constexpr(K==0){split(total,a,b);return;}
const uint32_t t=(uint32_t)total,nseg=t/(uint32_t)SEGSZ,tc=t+(uint32_t)K*(nseg>0?nseg-1u:0u);
a=split_inv((long long)(tc*blockIdx.x/gridDim.x),SEGSZ,K);
b=split_inv((long long)(tc*(blockIdx.x+1)/gridDim.x),SEGSZ,K);
}

__device__ __forceinline__ void find_seg(const Route&R,long long i0,long long b,int&e,int&ch,
long long&i1,long long&unit0){
int u=(int)(i0/KGROUPS);
e=0;
#pragma unroll
for(int st=NE/2;st>=1;st>>=1)if(e+st<=NE-1&&R.base[e+st]<=u)e+=st;
ch=(u-R.base[e])/UNITS;
unit0=(long long)(R.base[e]+ch*UNITS);
long long seg_end=(unit0+UNITS)*KGROUPS;
i1=b<seg_end?b:seg_end;
}


template<int DIV>
__device__ __forceinline__ void find_segT(const Route&R,long long i0,long long b,int&e,int&ch,
long long&i1,long long&unit0){
constexpr int UPS=UNITS/DIV;
int u=(int)(i0/KGROUPS);
e=0;
#pragma unroll
for(int st=NE/2;st>=1;st>>=1)if(e+st<=NE-1&&R.base[e+st]/DIV<=u)e+=st;
ch=(u-R.base[e]/DIV)/UPS;
unit0=(long long)(R.base[e]/DIV+ch*UPS);
long long seg_end=(unit0+UPS)*KGROUPS;
i1=b<seg_end?b:seg_end;
}



template<int TILES>
__device__ __forceinline__ void f2v_item(const uint8_t*st,const __nv_bfloat16*xp,int lane,int g,bool rel,uint64_t*emp,
float(&acc)[TILES][2][4]){
uint4 w[TILES];
#pragma unroll
for(int T=0;T<TILES;T++)w[T]= *reinterpret_cast<const uint4*>(st+T*512+lane*16);
uint32_t sg[TILES],s8[TILES],dl;
if constexpr(TILES==2){
const uint4 sc= *reinterpret_cast<const uint4*>(st+1024+g*16);
sg[0]=sc.x;s8[0]=sc.y;sg[1]=sc.z;s8[1]=sc.w;dl=sc.w;
}else{
const uint2 sc= *reinterpret_cast<const uint2*>(st+512+g*8);
sg[0]=sc.x;s8[0]=sc.y;dl=sc.y;
}
uint32_t bb[8];
ldsm_x4s(bb[0],bb[1],bb[2],bb[3],xp);
ldsm_x4s(bb[4],bb[5],bb[6],bb[7],xp+32);
if(rel){
uint32_t dep;asm volatile("lop3.b32 %0, %1, %2, %3, 0x80;" : "=r"(dep): "r"(w[0].x),"r"(w[TILES-1].x),"r"(dl));
__syncwarp();if(lane==0)mbar_arrive(emp);
}
"""+_d132+r"""#pragma unroll
for(int ks=0;ks<4;ks++){
#pragma unroll
for(int T=0;T<TILES;T++){
const uint32_t ws=ks==0?w[T].x:ks==1?w[T].y:ks==2?w[T].z:w[T].w;
uint32_t a0,a1,a2,a3;
dq4xs(ws,(ks&1)?vg[T]:ug[T],(ks&1)?v8[T]:u8[T],ks>>1,a0,a1,a2,a3);
mma16816(acc[T][0],a0,a1,a2,a3,bb[2*ks],bb[2*ks+1]);
}
}
}

template<int TILES,bool G2P=false,int KS= -1>
__device__ __forceinline__ void produce(const Route&R,const uint8_t*wp,uint8_t*ring,uint64_t*full,
uint64_t*empty,uint32_t&chunk_id){
constexpr int ITEM=TILES*576;
constexpr int CHUNK=CW*IPW*ITEM;
constexpr int DIV=G2P?2:1;
"""+_d133+r"""int nitems=(int)(i1-i0);
int nchunks=(nitems+CW*IPW-1)/(CW*IPW);
const uint8_t*src=wp+((long long)e*(UNITS/DIV)*KGROUPS+(i0-unit0*KGROUPS))*ITEM;
for(int c=0;c<nchunks;c++){
uint32_t id=chunk_id+c;
int s=id%STAGES;
mbar_wait(empty+s,((id/STAGES)&1)^1);
uint32_t bytes=min(CW*IPW,nitems-c*CW*IPW)*ITEM;
mbar_expect_tx(full+s,bytes);
bulk_g2s(ring+s*STAGE_BYTES,src+(long long)c*CHUNK,bytes,full+s,TILES==2?pol_first():pol_first());
}
chunk_id+=nchunks;
i0=i1;
}
}

template<int TILES,bool G2P=false,int KS= -1,bool FP=false>
__device__ __forceinline__ void consume(const Route&R,const Params&P,__nv_bfloat16*xs,uint8_t*ring,
uint64_t*full,uint64_t*empty,uint32_t&chunk_id){
constexpr int ITEM=TILES*576;
constexpr int CHUNK=CW*IPW*ITEM;
constexpr bool G1=TILES==2&& !G2P;
constexpr int DIV=G2P?2:1;
constexpr int OUTW=G2P?4096:TILES*4096;
constexpr int TOFF=G2P?16:4096,JW=G2P?32:16;
static_assert(CW==16&&KGROUPS==64,"mdb f2u: item order assumes 16-unit blocks of CW warps");
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
const int g=lane>>2,t=lane&3;
float*outbuf=G1?P.hbuf:P.ybuf;
const float*gscale=G1?P.gs1:P.gs2;
"""+_d133+r"""int nt=min(NTOK,R.cnt[e]-ch*NTOK);
int slot0=R.off[e]+ch*NTOK;
int nitems=(int)(i1-i0);
int nchunks=(nitems+CW*IPW-1)/(CW*IPW);
const int segid=(int)(unit0/(UNITS/DIV));
if(!G1&&threadIdx.x==0){

while(true){
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(P.seg_cnt+segid): "memory");
if(v>=UNITS*KGROUPS)break;
__nanosleep(64);
}
}
consumer_sync();
if(G1){
for(int idx=threadIdx.x;idx<nt*512;idx+=CW*32){
const int r=idx>>9,c8=(idx&511)*8;
cp_async16(xs+r*XS_STRIDE+c8,P.x+(size_t)R.slot_tok[slot0+r]*4096+c8);
}
cp_async_wait_all();
}else{

const long long l0=i0-unit0*KGROUPS,l1=i1-unit0*KGROUPS;
const int kb0=G2P?(int)(l0>>DM_SH):0,kb1=G2P?(int)((l1-1)>>DM_SH):DM_NKB-1;
const int nck=(kb1-kb0+1)*DM_KB*8;
for(int idx=threadIdx.x;idx<nt*nck;idx+=CW*32){
const int r=idx/nck,c8=kb0*DM_KB*64+(idx-r*nck)*8;
uint4 v;
{
const float*hr=P.hbuf+(size_t)(slot0+r)*8192;
float4 g0=__ldcg(reinterpret_cast<const float4*>(hr+c8)),g1=__ldcg(reinterpret_cast<const float4*>(hr+c8+4));
float4 u0=__ldcg(reinterpret_cast<const float4*>(hr+4096+c8)),u1=__ldcg(reinterpret_cast<const float4*>(hr+4100+c8));
float gg[8]={g0.x,g0.y,g0.z,g0.w,g1.x,g1.y,g1.z,g1.w};
float uu[8]={u0.x,u0.y,u0.z,u0.w,u1.x,u1.y,u1.z,u1.w};
__nv_bfloat16*vb=reinterpret_cast<__nv_bfloat16*>(&v);
#pragma unroll
for(int k=0;k<8;k++){
float hg=__bfloat162float(__float2bfloat16(gg[k]));
float hu=__bfloat162float(__float2bfloat16(uu[k]));
vb[k]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
}
*reinterpret_cast<uint4*>(xs+r*XS_STRIDE+c8)=v;
}
}
consumer_sync();
if constexpr(FP){
const int ntiles=(nt+7)>>3;
static_assert(NTOK<=8,"mdb f2v: one token tile per item");
float acc[TILES][2][4];
"""+_d134+r"""const __nv_bfloat16*xb=xs+(lane&7)*XS_STRIDE+(lane>>3)*8;
const uint8_t*rb=ring+warp*ITEM;
for(int c=0;c<nchunks;c++){
uint32_t id=chunk_id+c;
int s=id%STAGES;
const int it0=c*CW*IPW+warp;
const int kg0=G1?(int)(((i0+it0)>>4)&(KGROUPS-1))
:(int)((((i0+it0)>>DM_SH)&(DM_NKB-1))*DM_KB+(((i0+it0)>>4)&(DM_KB-1)));
const uint8_t*st0=rb+s*STAGE_BYTES;
mbar_wait(full+s,(id/STAGES)&1);
if(it0+IPW*CW<nitems&&(G1?kg0+IPW<KGROUPS:(kg0&(DM_KB-1))+IPW<DM_KB)){
const __nv_bfloat16*xp=xb+kg0*64;
#pragma unroll
for(int sub=0;sub<IPW;sub++)f2v_item<TILES>(st0+sub*CW*ITEM,xp+sub*64,lane,g,sub==IPW-1,empty+s,acc);
continue;
}
#pragma unroll
for(int sub=0;sub<IPW;sub++){
const int it=it0+sub*CW;
if(it<nitems){
long long gi=i0+it;
int kg=G1?(int)((gi>>4)&(KGROUPS-1)):(int)(((gi>>DM_SH)&(DM_NKB-1))*DM_KB+((gi>>4)&(DM_KB-1)));
f2v_item<TILES>(st0+sub*CW*ITEM,xb+kg*64,lane,g,sub==IPW-1,empty+s,acc);
bool last=(G1?kg==KGROUPS-1:(kg&(DM_KB-1))==DM_KB-1)||(it+CW>=nitems);
if(last){
const long long li=gi-unit0*KGROUPS;
int jt=G1?(int)((li>>10)*16+(li&15)):(int)(((li>>(4+DM_LB))&7)*16+(li&15));
int r0=jt*JW+g,r1=r0+8;
#pragma unroll
for(int nn=0;nn<2;nn++){
if(nn<ntiles){
"""+_d135+r"""if(it0+(IPW-1)*CW>=nitems){__syncwarp();if(lane==0)mbar_arrive(empty+s);}
}
}else{
const int ntiles=(nt+7)>>3;
float acc[TILES][2][4];
"""+_d134+r"""for(int c=0;c<nchunks;c++){
uint32_t id=chunk_id+c;
int s=id%STAGES;
mbar_wait(full+s,(id/STAGES)&1);
#pragma unroll
for(int sub=0;sub<IPW;sub++){
const int it=c*CW*IPW+sub*CW+warp;
if(it<nitems){
long long gi=i0+it;
int kg=(int)((gi>>4)&(KGROUPS-1));
const uint8_t*st=ring+s*STAGE_BYTES+(sub*CW+warp)*ITEM;
uint4 w[TILES];
uint32_t sg[TILES],s8[TILES];
#pragma unroll
for(int T=0;T<TILES;T++){
w[T]= *reinterpret_cast<const uint4*>(st+T*512+lane*16);
}
if(TILES==2){
uint4 sc= *reinterpret_cast<const uint4*>(st+1024+g*16);
sg[0]=sc.x;s8[0]=sc.y;sg[TILES-1]=sc.z;s8[TILES-1]=sc.w;
}else{
uint2 sc= *reinterpret_cast<const uint2*>(st+512+g*8);
sg[0]=sc.x;s8[0]=sc.y;
}
"""+_d132+r"""const __nv_bfloat16*xrow=xs+g*XS_STRIDE+kg*64+2*t;
uint32_t bb[8];
{
const int mi=lane>>3,rr=lane&7;
const __nv_bfloat16*p0=xs+rr*XS_STRIDE+kg*64+mi*8;
ldsm_x4s(bb[0],bb[1],bb[2],bb[3],p0);
ldsm_x4s(bb[4],bb[5],bb[6],bb[7],p0+32);
}
if(sub==IPW-1){
uint32_t dep;asm volatile("lop3.b32 %0, %1, %2, 0, 0xC0;" : "=r"(dep): "r"(w[0].x),"r"(w[TILES-1].x));
__syncwarp();if(lane==0)mbar_arrive(empty+s);
}
#pragma unroll
for(int ks=0;ks<4;ks++){
uint32_t b00=bb[2*ks],b01=bb[2*ks+1];
uint32_t b10=0,b11=0;
#pragma unroll
for(int T=0;T<TILES;T++){
uint32_t ws=ks==0?w[T].x:ks==1?w[T].y:ks==2?w[T].z:w[T].w;
uint32_t a0,a1,a2,a3;
dq4xs(ws,(ks&1)?vg[T]:ug[T],(ks&1)?v8[T]:u8[T],ks>>1,a0,a1,a2,a3);
mma16816(acc[T][0],a0,a1,a2,a3,b00,b01);
if(ntiles>1)mma16816(acc[T][1],a0,a1,a2,a3,b10,b11);
}
}
bool last=(kg==KGROUPS-1)||(it+CW>=nitems);
if(last){
const long long li=gi-unit0*KGROUPS;
int jt=(int)((li>>10)*16+(li&15));
int r0=jt*JW+g,r1=r0+8;
#pragma unroll
for(int nn=0;nn<2;nn++){
if(nn<ntiles){
"""+_d135+r"""if(c*CW*IPW+(IPW-1)*CW+warp>=nitems){__syncwarp();if(lane==0)mbar_arrive(empty+s);}
}
}
if(G1){
{
const long long sbeg=unit0*KGROUPS;
const int c_lo=(int)((i0-sbeg)/4),c_hi=(int)((i1-sbeg)/4),w=c_hi-c_lo;
for(int idx=threadIdx.x;idx<nt*w;idx+=CW*32)
P.ybuf[(size_t)(slot0+idx/w)*4096+c_lo+idx%w]=0.f;
}
consumer_sync();
if(threadIdx.x==0){__threadfence();atomicAdd(P.seg_cnt+segid,nitems);}
}
chunk_id+=nchunks;
i0=i1;
}
}


__device__ __forceinline__ void grid_barrier(unsigned int*bar){
"""+_d136+r"""while(true){
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v): "l"(bar): "memory");
if((int)(v-target)>=0)break;
}
}
consumer_sync();
}

__device__ __forceinline__ bool grid_barrier_last(unsigned int*bar){
__shared__ int lc_last;
"""+_d136+r"""lc_last = (old + e3w == target);
if(!lc_last){
while(true){
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v): "l"(bar): "memory");
if((int)(v-target)>=0)break;
}
}
}
consumer_sync();
return lc_last!=0;
}

template<bool PG>
__global__ void __launch_bounds__(CW*32+32,1)moe_fused(Params P){
extern __shared__ __align__(128)uint8_t smem[];
uint64_t*full=reinterpret_cast<uint64_t*>(smem);
uint64_t*empty=full+STAGES;
Route&R= *reinterpret_cast<Route*>(smem+128);
__nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(smem+128+((sizeof(Route)+127)/128)*128);
uint8_t*ring=reinterpret_cast<uint8_t*>(xs)+NTOK*XS_STRIDE*2;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int n=P.M*8;

asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

__shared__ uint4 nws[512];
const int i0=warp*32+lane;
int e0= -1;float w0v=0.f;
if(warp<CW&&i0<n){const int v=P.ids[i0]-P.local_start;if(v>=0&&v<NE)e0=v;w0v=P.wts[i0];}
uint4 nvr=make_uint4(0u,0u,0u,0u);
if(tid<512)nvr=__ldg(reinterpret_cast<const uint4*>(P.nw)+tid);
if(tid==0){
const unsigned long long xb=(unsigned long long)P.M*8192ull;
const unsigned long long per=((xb+gridDim.x-1)/gridDim.x+15ull)& ~15ull;
const unsigned long long off=per*blockIdx.x;
if(off<xb)l2_prefetch(reinterpret_cast<const uint8_t*>(P.x)+off,(uint32_t)(per<xb-off?per:xb-off));
}
if(tid==0){
for(int s=0;s<STAGES;s++){mbar_init(full+s,1);mbar_init(empty+s,CW);}
asm volatile("fence.mbarrier_init.release.cluster;");
}

{
static_assert(NE==32,"mdb rt: warp 0's lanes are the local experts");
const int nq=(n+31)>>5;
unsigned mask0=0;
if(warp<nq){
R.wcnt[warp][lane]=0;
__syncwarp();
mask0=__match_any_sync(0xffffffffu,e0);
if(e0>=0&&(mask0&((1u<<lane)-1u))==0)R.wcnt[warp][e0]=(unsigned short)__popc(mask0);
}
__syncthreads();
if(warp==0){
int c=0;
for(int q=0;q<nq;q++){const int v=R.wcnt[q][lane];R.wcnt[q][lane]=(unsigned short)c;c+=v;}
R.cnt[lane]=c;
const int un=((c+NTOK-1)/NTOK)*UNITS;
int ic=c,iu=un;
#pragma unroll
for(int dd=1;dd<32;dd<<=1){
const int t1=__shfl_up_sync(0xffffffffu,ic,dd),t2=__shfl_up_sync(0xffffffffu,iu,dd);
if(lane>=dd){ic+=t1;iu+=t2;}
}
R.off[lane]=ic-c;R.base[lane]=iu-un;
if(lane==31){R.off[NE]=ic;R.base[NE]=iu;}
}
__syncthreads();
if(warp<nq&&i0<n){
int s= -1;
if(e0>=0){
s=R.off[e0]+R.wcnt[warp][e0]+__popc(mask0&((1u<<lane)-1u));
R.slot_tok[s]=(short)(i0>>3);R.slot_w[s]=w0v;
}
R.tok_slot_s[i0]=(short)s;
if(blockIdx.x==0)P.tok_slot_g[i0]=s;
}
__syncthreads();
}
if(tid<512)nws[tid]=nvr;

bool lc_last=false;
if(warp==CW){
if(lane==0){
#if L2PF_BYTES > 0

long long a,b;
split((long long)R.base[NE]*KGROUPS,a,b);
long long cap=(long long)(L2PF_BYTES/gridDim.x)/576;
long long i0=a;
long long lim=a+cap<b?a+cap:b;
while(i0<lim){
int e,ch;long long i1,unit0;
find_seg(R,i0,lim,e,ch,i1,unit0);
if(ch==0){
const uint8_t*src=P.w2p+((long long)e*UNITS*KGROUPS+(i0-unit0*KGROUPS))*576;
long long bytes=(i1-i0)*576;
for(long long o=0;o<bytes;o+=65536)l2_prefetch(src+o,(uint32_t)min(65536LL,bytes-o));
}
i0=i1;
}
#endif
uint32_t chunk_id=0;
produce<2,false,PG?SPK1:0>(R,P.w1p,ring,full,empty,chunk_id);
if constexpr(PG)produce<2,true>(R,P.w2p,ring,full,empty,chunk_id);
else produce<1,false,0>(R,P.w2p,ring,full,empty,chunk_id);
}
__syncwarp();
}else{
uint32_t chunk_id=0;
consume<2,false,PG?SPK1:0,PG>(R,P,xs,ring,full,empty,chunk_id);
if constexpr(PG)consume<2,true,-1,true>(R,P,xs,ring,full,empty,chunk_id);
else consume<1,false,0>(R,P,xs,ring,full,empty,chunk_id);
lc_last=grid_barrier_last(P.bar);

{
const int nslots=R.off[NE];
const int z0=(P.M==1||P.M>=(int)gridDim.x)?0:P.M,nz=(int)gridDim.x-z0;
if((int)blockIdx.x==(int)gridDim.x-1)
for(int i=tid;i<R.base[NE]/UNITS;i+=CW*32)P.seg_cnt[i]=0;
const size_t nfl4=(size_t)nslots*8192/4;
float4 zero=make_float4(0.f,0.f,0.f,0.f);
if((int)blockIdx.x>=z0)
for(size_t i=(size_t)(blockIdx.x-z0)*(CW*32)+tid;i<nfl4;i+=(size_t)nz*(CW*32))
reinterpret_cast<float4*>(P.hbuf)[i]=zero;
}
}
__shared__ float red[2][8][CW];
__shared__ float cscale[2][8];


const bool dry=warp==CW;
const int rt=dry?lane:tid;

for(int tk=P.M==1?((lc_last||dry)?0:1):blockIdx.x;tk<P.M;tk+=gridDim.x){
const int c=rt*8;
int sl[8];
#pragma unroll
for(int k=0;k<8;k++)sl[k]=R.tok_slot_s[tk*8+k];
const uint4 nv=nws[rt];
float4 Y0[8],Y1[8];
#pragma unroll
for(int k=0;k<8;k++){
if(sl[k]>=0){
const float*yr=P.ybuf+(size_t)(sl[k])*4096+c;
"""+_d137+r"""const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nv);
float nwf[8];
#pragma unroll
for(int i=0;i<8;i++)nwf[i]=__bfloat162float(n8[i]);
#pragma unroll
for(int k=0;k<8;k++){
"""+_d138+r"""if(lane==0)red[dry][k][dry?0:warp]=sq;
}
asm volatile("bar.sync %0, %1;" :: "r"(dry?2:1),"r"(dry?32:CW*32));
if(rt<8){
float r=0.f;
if(R.tok_slot_s[tk*8+rt]>=0){
float tot=0.f;
#pragma unroll
for(int w=0;w<CW;w++)tot+=red[dry][rt][w];
r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*R.slot_w[R.tok_slot_s[tk*8+rt]];
}
cscale[dry][rt]=r;
}
asm volatile("bar.sync %0, %1;" :: "r"(dry?2:1),"r"(dry?32:CW*32));
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
for(int k=0;k<8;k++){
if(!(sl[k]>=0))continue;
const float r=cscale[dry][k];
"""+_d139+r"""if(!dry)*reinterpret_cast<uint4*>(P.out+(size_t)tk*4096+c)=ov;
asm volatile("bar.sync %0, %1;" :: "r"(dry?2:1),"r"(dry?32:CW*32));
}
}

static int g_sms=0;
static size_t smem_bytes(){
return 128+((sizeof(Route)+127)/128)*128+(size_t)NTOK*XS_STRIDE*2+(size_t)STAGES*STAGE_BYTES;
}

void moe_small(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,
torch::Tensor w1p,torch::Tensor w2p,torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,
torch::Tensor hbuf,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor tok_slot,torch::Tensor segcnt,torch::Tensor out){
auto stream=at::cuda::getCurrentCUDAStream();
if(!g_sms){
cudaDeviceGetAttribute(&g_sms,cudaDevAttrMultiProcessorCount,0);
cudaFuncSetAttribute(moe_fused<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem_bytes());
cudaFuncSetAttribute(moe_fused<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smem_bytes());
}
Params P;
P.w1p=w1p.data_ptr<uint8_t>();P.w2p=w2p.data_ptr<uint8_t>();
P.x=reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());P.ids=ids.data_ptr<int>();P.wts=wts.data_ptr<float>();
P.gs1=gs1.data_ptr<float>();P.gs2=gs2.data_ptr<float>();
P.nw=reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
P.hbuf=hbuf.data_ptr<float>();P.ybuf=ybuf.data_ptr<float>();
P.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
P.bar=reinterpret_cast<unsigned int*>(bar.data_ptr<int>());
P.tok_slot_g=tok_slot.data_ptr<int>();
P.seg_cnt=segcnt.data_ptr<int>();
P.M=x.size(0);P.local_start=(int)local_start;
TORCH_CHECK(P.M<=64,"hx2 moe_fused: M <= 64 (one routing group per warp)");
{
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(g_sms);cfg.blockDim=dim3(CW*32+32);cfg.dynamicSmemBytes=smem_bytes();cfg.stream=stream;
"""+_d140+r"""void(*kern)(Params)=P.M>4?moe_fused<true> :moe_fused<false>;
cudaError_t e=cudaLaunchKernelEx(&cfg,kern,P);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}
}



__device__ __forceinline__ void m1_item(const uint8_t*st,const __nv_bfloat16*xp,int lane,int g,bool rel,uint64_t*emp,
float(&acc)[2][2][4]){
uint4 w[2];
w[0]= *reinterpret_cast<const uint4*>(st+lane*16);
w[1]= *reinterpret_cast<const uint4*>(st+512+lane*16);
const uint4 sc= *reinterpret_cast<const uint4*>(st+1024+g*16);
uint32_t sg[2]={sc.x,sc.z},s8[2]={sc.y,sc.w};
uint32_t bb[8];
ldsm_x4s(bb[0],bb[1],bb[2],bb[3],xp);
ldsm_x4s(bb[4],bb[5],bb[6],bb[7],xp+32);
if(rel){
uint32_t dep;asm volatile("lop3.b32 %0, %1, %2, %3, 0x80;" : "=r"(dep): "r"(w[0].x),"r"(w[1].x),"r"(sc.w));
__syncwarp();if(lane==0)mbar_arrive(emp);
}
uint32_t ug[2],vg[2],u8[2],v8[2];
#pragma unroll
for(int T=0;T<2;T++){
ug[T]=(sg[T]&0x00FF00FFu)*16u+0x6C006C00u;vg[T]=((sg[T]>>8)&0x00FF00FFu)*16u+0x6C006C00u;
u8[T]=(s8[T]&0x00FF00FFu)*16u+0x6C006C00u;v8[T]=((s8[T]>>8)&0x00FF00FFu)*16u+0x6C006C00u;
}
#pragma unroll
for(int ks=0;ks<4;ks++){
#pragma unroll
for(int T=0;T<2;T++){
const uint32_t ws=ks==0?w[T].x:ks==1?w[T].y:ks==2?w[T].z:w[T].w;
uint32_t a0,a1,a2,a3;
dq4x(ws,(ks&1)?vg[T]:ug[T],(ks&1)?v8[T]:u8[T],ks>>1,a0,a1,a2,a3);
mma16816(acc[T][0],a0,a1,a2,a3,bb[2*ks],bb[2*ks+1]);
}
}
}
__device__ __forceinline__ bool m1_barrier_last(unsigned int*bar){
__shared__ int m1_last;
"""+_d136+r"""m1_last = (old + e3w == target);
if(!m1_last){
while(true){
unsigned int v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v): "l"(bar): "memory");
if((int)(v-target)>=0)break;
}
}
}
consumer_sync();
return m1_last!=0;
}


__device__ __forceinline__ void red_add4(float*p,float a,float b,float c,float d){
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p),"f"(a),"f"(b),"f"(c),"f"(d): "memory");
}
#define M1_UNIT_BYTES (64 * 1152)
#define M1_SLAB_BYTES (256 * 144)
#define M1_MAXU 16
#define M1_PART_OFF (128 + 8192)
#define M1_INTER_OFF (M1_PART_OFF + M1_MAXU * 16 * 32 * 4)
#define M1_RING_OFF (((M1_INTER_OFF + M1_MAXU * 16 * 2) + 1023) / 1024 * 1024)
#define M1_SMEM (M1_RING_OFF + 2 * M1_UNIT_BYTES)
struct M1Params{
const uint8_t*w1u;const uint8_t*w2t;
const __nv_bfloat16*x;const int*ids;const float*wts;
const float*gs1;const float*gs2;const __nv_bfloat16*nw;
float*ybuf;__nv_bfloat16*out;unsigned int*bar;int local_start;
const float*pew;float eps;
const __nv_bfloat16*wu;__nv_bfloat16*uout;int uearly;
const float*bzs1;const float*bzal;const float*bzbe;const float*bzis;double*bzacc;
const unsigned long long*rword;int rwmode;
};

__device__ __forceinline__ float2 mu1_bf2f(uint32_t u){
return make_float2(__uint_as_float(u<<16),__uint_as_float(u&0xffff0000u));
}
__device__ __forceinline__ float mu1_dot8(uint4 w,const float*xf){
float2 a=mu1_bf2f(w.x),b=mu1_bf2f(w.y),c=mu1_bf2f(w.z),d=mu1_bf2f(w.w);
"""+_d36+r"""__device__ __forceinline__ void mu1_stage(uint8_t*ring,const __nv_bfloat16*wu,uint64_t*bar){
mbar_init(bar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
mbar_expect_tx(bar,8*4096*2);
#pragma unroll
for(int r=0;r<8;r++)
bulk_g2s(ring+r*8192,wu+((size_t)blockIdx.x*8+r)*4096,8192,bar,pol_first());
}





__device__ __noinline__ void e4_mu1_t(const uint4 xv,const uint8_t*ring,float*red,const int warp,const int lane,const int tid){
const float2 xa=mu1_bf2f(xv.x),xb=mu1_bf2f(xv.y),xc=mu1_bf2f(xv.z),xd=mu1_bf2f(xv.w);
const float xf[8]={xa.x,xa.y,xb.x,xb.y,xc.x,xc.y,xd.x,xd.y};
float s[8];
#pragma unroll
for(int r=0;r<8;r++)s[r]=mu1_dot8(*reinterpret_cast<const uint4*>(ring+r*8192+tid*16),xf);
const bool h4=(lane&16)!=0,h3=(lane&8)!=0,h2=(lane&4)!=0;
float t[4];
#pragma unroll
for(int j=0;j<4;j++){
const float snd=h4?s[j]:s[j+4],kp=h4?s[j+4]:s[j];
t[j]=kp+__shfl_xor_sync(0xffffffffu,snd,16);
}
float u[2];
#pragma unroll
for(int j=0;j<2;j++){
const float snd=h3?t[j]:t[j+2],kp=h3?t[j+2]:t[j];
u[j]=kp+__shfl_xor_sync(0xffffffffu,snd,8);
}
float v;
{
const float snd=h2?u[0]:u[1],kp=h2?u[1]:u[0];
v=kp+__shfl_xor_sync(0xffffffffu,snd,4);
}
v+=__shfl_xor_sync(0xffffffffu,v,2);
v+=__shfl_xor_sync(0xffffffffu,v,1);
if((lane&3)==0)red[((h4?4:0)+(h3?2:0)+(h2?1:0))*CW+warp]=v;
}




__device__ __noinline__ void e4_bzq_part(const __nv_bfloat16 u,const float4 v,double*acc,const int tid){
const float b=__fmul_rn(__bfloat162float(u),v.w);
const double A=(double)v.y*(double)v.x,B=(double)v.z*(double)b;
double p0=(double)b*(double)b,p1=A*B,p2=B*B;
#pragma unroll
for(int mm=4;mm;mm>>=1){
p0+=__shfl_xor_sync(0xffu,p0,mm);p1+=__shfl_xor_sync(0xffu,p1,mm);p2+=__shfl_xor_sync(0xffu,p2,mm);
}
if(tid==0){
asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" :: "l"(acc),"d"(p0): "memory");
asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" :: "l"(acc+16),"d"(p1): "memory");
asm volatile("red.relaxed.gpu.global.add.f64 [%0], %1;" :: "l"(acc+32),"d"(p2): "memory");
}
}
template<int RW>

__global__ void __launch_bounds__(CW*32+32,1)moe_m1_kernel_sb4m1(M1Params P){
extern __shared__ __align__(1024)uint8_t m1smem[];
uint64_t*full=reinterpret_cast<uint64_t*>(m1smem);
uint64_t*empty=full+2;
__nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(m1smem+128);
float*part=reinterpret_cast<float*>(m1smem+M1_PART_OFF);
__nv_bfloat16*inter=reinterpret_cast<__nv_bfloat16*>(m1smem+M1_INTER_OFF);
uint8_t*ring=m1smem+M1_RING_OFF;
__shared__ int le[8];__shared__ float lw[8];__shared__ int nloc_s;
__shared__ float m1red[8][CW];
__shared__ float m1scale[8];
__shared__ float m1rr[16];
__shared__ __align__(8)uint64_t mu1_bar;
__shared__ float mu1_red[8][4];
__shared__ __align__(8)uint64_t rw_rt,rw_x;
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
if constexpr(RW!=0){
if(tid==0){
mbar_init(full,1);mbar_init(full+1,1);mbar_init(empty,CW);mbar_init(empty+1,CW);
mbar_init(&rw_rt,1);mbar_init(&rw_x,1);
asm volatile("fence.mbarrier_init.release.cluster;");
}
__syncthreads();
if(warp==CW){
unsigned long long w=0ull;
if(lane==0){
unsigned b0;
asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(b0): "l"(P.bar): "memory");
const unsigned ep=0x8000u|(b0&0x7FFFu);
unsigned spins=0;
do{
asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(w): "l"(P.rword): "memory");
if(++spins>(1u<<22))__trap();
}while((unsigned)(w>>48)!=ep);
}
w=__shfl_sync(0xffffffffu,w,0);
const int f=lane<8?(int)((w>>(6*lane))&63ull):0;
const unsigned mk=__ballot_sync(0xffffffffu,(f&32)!=0);
if(f&32)le[__popc(mk&((1u<<lane)-1u))]=f&31;
const int nl=__popc(mk),Ur=nl*256;
const int ua=(int)((uint32_t)Ur*blockIdx.x/gridDim.x),ub=(int)((uint32_t)Ur*(blockIdx.x+1)/gridDim.x);
__syncwarp();
if(lane==0){nloc_s=nl;mbar_arrive(&rw_rt);}
int j0=ua;
uint32_t id0=0;
if constexpr(RW==2){
if(ua<ub){
if(lane==0){
mbar_expect_tx(full,M1_UNIT_BYTES);
bulk_g2s(ring,P.w1u+((size_t)le[ua>>8]*256+(ua&255))*M1_UNIT_BYTES,M1_UNIT_BYTES,full,pol_first());
}
j0=ua+1;id0=1;
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(lane==0){
asm volatile("fence.proxy.async.global;" ::: "memory");
mbar_expect_tx(&rw_x,8192u+16384u);
bulk_g2s(xs,P.x,8192,&rw_x,pol_last());
bulk_g2s(part,P.pew,16384,&rw_x,pol_last());
uint32_t id=id0;
for(int j=j0;j<ub;j++,id++){
"""+_d141+r"""}

asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
int e0= -1;float w0=0.f;
float4 e4bz=make_float4(0.f,0.f,0.f,1.f);
if(P.bzacc!=nullptr&&P.wu!=nullptr&&blockIdx.x<128&&tid<8){
const int cc=blockIdx.x*8+tid;
e4bz=make_float4(P.bzs1[cc],P.bzal[cc],P.bzbe[cc],P.bzis!=nullptr?P.bzis[cc]:1.f);
}
if(tid<8){const int v=P.ids[tid]-P.local_start;if(v>=0&&v<NE)e0=v;w0=P.wts[tid];}
"""+_d142+r"""uint4 nvr=make_uint4(0u,0u,0u,0u);
if(tid<512){
if(P.pew==nullptr)cp_async16(xs+tid*8,P.x+tid*8);
nvr=__ldg(reinterpret_cast<const uint4*>(P.nw)+tid);
}
if(RW==0&&tid==0){
mbar_init(full,1);mbar_init(full+1,1);mbar_init(empty,CW);mbar_init(empty+1,CW);
asm volatile("fence.mbarrier_init.release.cluster;");
}
if(RW==0&&warp==0){
const unsigned m=__ballot_sync(0xffffffffu,lane<8&&e0>=0);
if(lane<8&&e0>=0){const int k=__popc(m&((1u<<lane)-1u));le[k]=e0;lw[k]=w0;}
if(lane==0)nloc_s=__popc(m);
}
if constexpr(RW==0)__syncthreads();else mbar_wait(&rw_rt,0);
const int nloc=nloc_s,U=nloc*256;
const int ua=(int)((uint32_t)U*blockIdx.x/gridDim.x),ub=(int)((uint32_t)U*(blockIdx.x+1)/gridDim.x);
const int nu=ub-ua;
if(RW==0&&warp==CW){
if(lane==0){
uint32_t id=0;
for(int j=ua;j<ub;j++,id++){
"""+_d141+r"""if(P.pew!=nullptr){
uint4 v;
if constexpr(RW!=0){
mbar_wait(&rw_x,0);
v= *reinterpret_cast<const uint4*>(xs+tid*8);
}else{
asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w): "l"(P.x+tid*8): "memory");
}
const __nv_bfloat16*v8=reinterpret_cast<const __nv_bfloat16*>(&v);
float f[8],sq=0.f;
#pragma unroll
for(int i=0;i<8;i++){f[i]=__bfloat162float(v8[i]);sq+=f[i]*f[i];}
#pragma unroll
for(int mm=16;mm;mm>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,mm);
if(lane==0)m1rr[warp]=sq;
consumer_sync();
float tot=0.f;
#pragma unroll
for(int i=0;i<16;i++)tot+=m1rr[i];
const float inv=rsqrtf(tot*(1.f/4096.f)+P.eps);
float4 w0,w1;
if constexpr(RW!=0){
w0= *reinterpret_cast<const float4*>(part+tid*8);w1= *reinterpret_cast<const float4*>(part+tid*8+4);
}else{
w0= *reinterpret_cast<const float4*>(P.pew+tid*8);w1= *reinterpret_cast<const float4*>(P.pew+tid*8+4);
}
const float ww[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(f[i]*inv*ww[i]);
*reinterpret_cast<uint4*>(xs+tid*8)=o;
}
cp_async_wait_all();
consumer_sync();
const int g=lane>>2,t=lane&3;
uint32_t id=0;
for(int j=0;j<nu;j++,id++){
const int s=id&1;
mbar_wait(full+s,(id>>1)&1);
float acc[2][2][4];
#pragma unroll
for(int T=0;T<2;T++)
#pragma unroll
for(int q=0;q<4;q++)acc[T][0][q]=acc[T][1][q]=0.f;
const uint8_t*st=ring+s*M1_UNIT_BYTES+(warp*4)*1152;
#pragma unroll
for(int sub=0;sub<4;sub++)
m1_item(st+sub*1152,xs+(warp*4+sub)*64+(lane>>3)*8,lane,g,sub==3,empty+s,acc);
if(t==0){
float*pp=part+(j*16+warp)*32;
pp[g]=acc[0][0][0];pp[g+8]=acc[0][0][2];pp[16+g]=acc[1][0][0];pp[24+g]=acc[1][0][2];
}
}
if(tid<NE){gs1s[tid]=gsr1;gs2s[tid]=gsr2;}
if(tid==0)ydb_par_s=(int)((ydb_bar / ((gridDim.x & ~0xFFu) | 0x100u)) & 1u);
consumer_sync();
for(int i=tid;i<nu*16;i+=CW*32){
const int j=i>>4,d=i&15;
const float gsc=gs1s[le[(ua+j)>>8]];
float hg=0.f,hu=0.f;
#pragma unroll
for(int w=0;w<16;w++){hg+=part[(j*16+w)*32+d];hu+=part[(j*16+w)*32+16+d];}
hg=__bfloat162float(__float2bfloat16(hg*gsc));hu=__bfloat162float(__float2bfloat16(hu*gsc));
inter[j*16+d]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
consumer_sync();
const int ypar=ydb_par_s;
float*const yb=P.ybuf+(size_t)ypar*8*4096;
{
float4*const yo=reinterpret_cast<float4*>(P.ybuf+(size_t)(ypar^1)*8*4096);
const int n4=8*1024,a4=(int)((uint32_t)n4*blockIdx.x/gridDim.x),b4=(int)((uint32_t)n4*(blockIdx.x+1)/gridDim.x);
for(int i=a4+tid;i<b4;i+=CW*32)yo[i]=make_float4(0.f,0.f,0.f,0.f);
}
float acc2[4][4];
#pragma unroll
for(int p=0;p<4;p++)acc2[p][0]=acc2[p][1]=acc2[p][2]=acc2[p][3]=0.f;
int cur= -1;
for(int jj=0;jj<nu;jj+=2,id++){
const int s=id&1,n2=min(2,nu-jj);
mbar_wait(full+s,(id>>1)&1);
for(int q=0;q<n2;q++){
const int j=jj+q,qe=(ua+j)>>8;
if(qe!=cur){
if(cur>=0){
const float gsc=gs2s[le[cur]];
float*yr=yb+(size_t)cur*4096;
if(t<2){
"""+_d143+r"""#pragma unroll
for(int p=0;p<4;p++)acc2[p][0]=acc2[p][1]=acc2[p][2]=acc2[p][3]=0.f;
}
cur=qe;
}
const uint32_t b0= *reinterpret_cast<const uint32_t*>(inter+j*16+2*t);
const uint32_t b1= *reinterpret_cast<const uint32_t*>(inter+j*16+8+2*t);
uint32_t bq0[8],bq1[8];
#pragma unroll
for(int n=0;n<4;n++){bq0[n]=g==n?b0:0u;bq1[n]=g==n?b1:0u;}
const uint8_t*sl=ring+s*M1_UNIT_BYTES+q*M1_SLAB_BYTES+(warp*4)*576;
#pragma unroll
for(int gq=0;gq<4;gq++){
"""+_d144+r"""
dq4x(cw.x,l0,h0,0,a0,a1,a2,a3);mma16816(acc2[0],a0,a1,a2,a3,bq0[gq],bq1[gq]);
dq4x(cw.y,l0,h0,1,a0,a1,a2,a3);mma16816(acc2[1],a0,a1,a2,a3,bq0[gq],bq1[gq]);
dq4x(cw.z,l1,h1,0,a0,a1,a2,a3);mma16816(acc2[2],a0,a1,a2,a3,bq0[gq],bq1[gq]);
dq4x(cw.w,l1,h1,1,a0,a1,a2,a3);mma16816(acc2[3],a0,a1,a2,a3,bq0[gq],bq1[gq]);
}
}
__syncwarp();if(lane==0)mbar_arrive(empty+s);
}
if(cur>=0){
const float gsc=gs2s[le[cur]];
float*yr=yb+(size_t)cur*4096;
if(t<2){
"""+_d143+r"""}
const bool mu1=P.wu!=nullptr,mu1a=mu1&&blockIdx.x<128;
if(mu1a&&P.uearly){
consumer_sync();
if(tid==0)mu1_stage(ring,P.wu,&mu1_bar);
}
if constexpr(RW!=0){
if(warp==0){
const bool loc=lane<8&&e0>=0;
const unsigned mk=__ballot_sync(0xffffffffu,loc);
bool bad=__popc(mk)!=nloc;
if(loc){const int k=__popc(mk&((1u<<lane)-1u));bad=bad||le[k]!=e0;lw[k]=w0;}
if(__any_sync(0xffffffffu,bad))__trap();
}
}
if(P.bzacc!=nullptr&&blockIdx.x==0&&tid==0){
P.bzacc[0]=0.0;P.bzacc[16]=0.0;P.bzacc[32]=0.0;
}
const bool m1last=m1_barrier_last(P.bar);
if(!m1last&& !mu1a)return;
if(mu1a&& !P.uearly&&tid==0)mu1_stage(ring,P.wu,&mu1_bar);
uint4 e4x=make_uint4(0u,0u,0u,0u);
{
const int c=tid*8;
float4 Y0[8],Y1[8];
#pragma unroll
for(int k=0;k<8;k++){
if(k<nloc){
const float*yr=yb+(size_t)(k)*4096+c;
"""+_d137+_d145+r"""if(!(k<nloc))break;
float yv[8]={Y0[k].x,Y0[k].y,Y0[k].z,Y0[k].w,Y1[k].x,Y1[k].y,Y1[k].z,Y1[k].w};
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++){const float z=__bfloat162float(__float2bfloat16(yv[i]))*nwf[i];yv[i]=z;sq+=z*z;}
Y0[k]=make_float4(yv[0],yv[1],yv[2],yv[3]);Y1[k]=make_float4(yv[4],yv[5],yv[6],yv[7]);
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if(lane==0)m1red[k][warp]=sq;
}
consumer_sync();
if(tid<8){
float r=0.f;
if(tid<nloc){
float tot=0.f;
#pragma unroll
for(int w=0;w<CW;w++)tot+=m1red[tid][w];
r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*lw[tid];
}
m1scale[tid]=r;
}
consumer_sync();
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
for(int k=0;k<8;k++){
if(!(k<nloc))break;
const float r=m1scale[k];
"""+_d139+r"""if(m1last)*reinterpret_cast<uint4*>(P.out+c)=ov;
e4x=ov;

}
if(mu1a){
mbar_wait(&mu1_bar,0);
e4_mu1_t(e4x,ring,&m1red[0][0],warp,lane,tid);
consumer_sync();
if(tid<8){
float s=0.f;
#pragma unroll
for(int w=0;w<CW;w++)s+=m1red[tid][w];
const __nv_bfloat16 e4u=__float2bfloat16(s);
P.uout[blockIdx.x*8+tid]=e4u;
if(P.bzacc!=nullptr)e4_bzq_part(e4u,e4bz,P.bzacc,tid);
}
}
}

static const float*m1_pew=nullptr;static float m1_eps=0.f;
static const __nv_bfloat16*m1_wu=nullptr;static __nv_bfloat16*m1_uout=nullptr;static int m1_uearly=0;
static const float*m1_bz[4]={nullptr,nullptr,nullptr,nullptr};static double*m1_bzacc=nullptr;
static const unsigned long long*m1_rw=nullptr;static int m1_rwmode=0;
void moe_m1(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,torch::Tensor w1u,torch::Tensor w2t,
torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor out){
auto stream=at::cuda::getCurrentCUDAStream();
static int m1_sms=0;
if(!m1_sms){
cudaDeviceGetAttribute(&m1_sms,cudaDevAttrMultiProcessorCount,0);
cudaFuncSetAttribute(moe_m1_kernel_sb4m1<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)M1_SMEM);
cudaFuncSetAttribute(moe_m1_kernel_sb4m1<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)M1_SMEM);
cudaFuncSetAttribute(moe_m1_kernel_sb4m1<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)M1_SMEM);
}
TORCH_CHECK(x.size(0)==1,"moe_m1: M == 1");
M1Params P;
"""+_d146+r"""P.bar=reinterpret_cast<unsigned int*>(bar.data_ptr<int>());P.local_start=(int)local_start;
P.pew=m1_pew;P.eps=m1_eps;
P.wu=m1_wu;P.uout=m1_uout;P.uearly=m1_uearly;
P.bzs1=m1_bz[0];P.bzal=m1_bz[1];P.bzbe=m1_bz[2];P.bzis=m1_bz[3];P.bzacc=m1_bzacc;
P.rword=m1_rw;P.rwmode=m1_rwmode;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(m1_sms);cfg.blockDim=dim3(CW*32+32);cfg.dynamicSmemBytes=M1_SMEM;cfg.stream=stream;
"""+_d140+r"""cudaError_t e=P.rwmode==1?cudaLaunchKernelEx(&cfg,moe_m1_kernel_sb4m1<1>,P)
:P.rwmode==2?cudaLaunchKernelEx(&cfg,moe_m1_kernel_sb4m1<2>,P)
:cudaLaunchKernelEx(&cfg,moe_m1_kernel_sb4m1<0>,P);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}

void moe_m1n(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,torch::Tensor w1u,torch::Tensor w2t,
torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor out,
torch::Tensor pew,double eps){
TORCH_CHECK(pew.is_contiguous()&&pew.scalar_type()==at::kFloat&&pew.numel()==4096&&x.size(1)==4096,"moe_m1n norm");
m1_pew=pew.data_ptr<float>();m1_eps=(float)eps;
moe_m1(x,ids,wts,local_start,w1u,w2t,gs1,gs2,nw,ybuf,bar,out);
m1_pew=nullptr;m1_eps=0.f;
}
void moe_m1nu(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,torch::Tensor w1u,torch::Tensor w2t,
torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor out,
torch::Tensor pew,double eps,torch::Tensor wu,torch::Tensor uout,int64_t uearly){
TORCH_CHECK(wu.is_contiguous()&&wu.scalar_type()==at::kBFloat16&&wu.dim()==2&&wu.size(0)>=1024&&wu.size(1)==4096,"moe_m1nu wu");
TORCH_CHECK(uout.is_contiguous()&&uout.scalar_type()==at::kBFloat16&&uout.numel()==1024,"moe_m1nu uout");
TORCH_CHECK(((uintptr_t)wu.data_ptr()%16)==0,"moe_m1nu wu alignment");
int sms=0;cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
TORCH_CHECK(sms>=128,"moe_m1nu: needs >= 128 CTAs (one per SM)");
m1_wu=reinterpret_cast<const __nv_bfloat16*>(wu.data_ptr());m1_uout=reinterpret_cast<__nv_bfloat16*>(uout.data_ptr());
m1_uearly=(int)uearly;
moe_m1n(x,ids,wts,local_start,w1u,w2t,gs1,gs2,nw,ybuf,bar,out,pew,eps);
m1_wu=nullptr;m1_uout=nullptr;m1_uearly=0;
}
void moe_m1nuw(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,torch::Tensor w1u,torch::Tensor w2t,
torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor out,
torch::Tensor pew,double eps,torch::Tensor wu,torch::Tensor uout,int64_t uearly,torch::Tensor rword,int64_t rwmode){
TORCH_CHECK(rwmode==1||rwmode==2,"moe_m1nuw mode");
TORCH_CHECK(rword.is_cuda()&&rword.scalar_type()==at::kLong&&rword.numel()>=1&&((uintptr_t)rword.data_ptr()%8)==0,"moe_m1nuw word");
TORCH_CHECK(x.is_contiguous()&&x.numel()==4096&&((uintptr_t)x.data_ptr()%16)==0,"moe_m1nuw x (bulk copy)");
TORCH_CHECK(pew.is_contiguous()&&pew.numel()==4096&&((uintptr_t)pew.data_ptr()%16)==0,"moe_m1nuw norm weights (bulk copy)");
m1_rw=reinterpret_cast<const unsigned long long*>(rword.data_ptr<int64_t>());m1_rwmode=(int)rwmode;
moe_m1nu(x,ids,wts,local_start,w1u,w2t,gs1,gs2,nw,ybuf,bar,out,pew,eps,wu,uout,uearly);
m1_rw=nullptr;m1_rwmode=0;
}

void moe_m1_bzq(torch::Tensor s1,torch::Tensor al,torch::Tensor be,torch::Tensor inw,torch::Tensor acc){
for(auto*t:{&s1,&al,&be})
TORCH_CHECK(t->is_cuda()&&t->is_contiguous()&&t->scalar_type()==at::kFloat&&t->numel()==8192,"moe_m1_bzq: FP32 [8192]");
TORCH_CHECK(inw.is_cuda()&&inw.is_contiguous()&&inw.scalar_type()==at::kFloat&&inw.numel()>=1024,"moe_m1_bzq post_ffn_w");
TORCH_CHECK(acc.is_cuda()&&acc.is_contiguous()&&acc.scalar_type()==at::kDouble&&acc.numel()>=48&&
((uintptr_t)acc.data_ptr()%128)==0,"moe_m1_bzq acc");
m1_bz[0]=s1.data_ptr<float>();m1_bz[1]=al.data_ptr<float>();m1_bz[2]=be.data_ptr<float>();m1_bz[3]=inw.data_ptr<float>();
m1_bzacc=acc.data_ptr<double>();
}
void moe_m1_bzq_off(){for(int i=0;i<4;i++)m1_bz[i]=nullptr;m1_bzacc=nullptr;}


#define MF_STAGE (32 * 1152)
#define MF_NST 3
#define MF_MAXU 64
#define MF_XS_OFF 256
#define MF_PART_OFF (MF_XS_OFF + 8 * XS_STRIDE * 2)
#define MF_INTER_OFF (MF_PART_OFF + 2 * 16 * 32 * 8 * 4)
#define MF_RING_OFF (((MF_INTER_OFF + MF_MAXU * 8 * 16 * 2) + 1023) / 1024 * 1024)
#define MF_SMEM (MF_RING_OFF + MF_NST * MF_STAGE)
#define MF_NRW 1

template<int C>
__device__ __forceinline__ void mf_g2seg(int jl0,int jl1,const uint8_t*ring,uint64_t*full,uint64_t*empty,int&s2,uint32_t&ph2,
const __nv_bfloat16*inter,float*yb,int cnt,int s0,float gsc,int warp,int lane){
constexpr int P=8/C,NA=2*C;
const int g=lane>>2,t=lane&3;
float acc[NA][4];
#pragma unroll
for(int a=0;a<NA;a++)acc[a][0]=acc[a][1]=acc[a][2]=acc[a][3]=0.f;
const int myt=g%C,mycg=g/C;
for(int jl=jl0;jl<jl1;jl++){
mbar_wait(full+s2,ph2);
const uint32_t bb0= *reinterpret_cast<const uint32_t*>(inter+(jl*8+myt)*16+2*t);
const uint32_t bb1= *reinterpret_cast<const uint32_t*>(inter+(jl*8+myt)*16+8+2*t);
const uint8_t*sl=ring+s2*MF_STAGE+(warp*4)*576;
#pragma unroll
for(int gq=0;gq<4;gq++){
const bool on=P==1||mycg==gq%P;
const uint32_t b0=on?bb0:0u,b1=on?bb1:0u;
const int ab=(gq/P)*4;
"""+_d144+r"""dq4x(cw.x,l0,h0,0,a0,a1,a2,a3);mma16816(acc[ab+0],a0,a1,a2,a3,b0,b1);
dq4x(cw.y,l0,h0,1,a0,a1,a2,a3);mma16816(acc[ab+1],a0,a1,a2,a3,b0,b1);
dq4x(cw.z,l1,h1,0,a0,a1,a2,a3);mma16816(acc[ab+2],a0,a1,a2,a3,b0,b1);
dq4x(cw.w,l1,h1,1,a0,a1,a2,a3);mma16816(acc[ab+3],a0,a1,a2,a3,b0,b1);
}
__syncwarp();if(lane==0)mbar_arrive(empty+s2);
if(++s2==3){s2=0;ph2^=1;}
}


const int cg=(2*t)/C,tk0=(2*t)%C,tk1=(2*t+1)%C;
#pragma unroll
for(int G4=0;G4<NA/4;G4++){
const int f=(warp*4+G4*P+cg)*64+g*4;
if(tk0<cnt){
float*yr=yb+(size_t)(s0+tk0)*4096+f;
red_add4(yr,acc[4*G4][0]*gsc,acc[4*G4+1][0]*gsc,acc[4*G4+2][0]*gsc,acc[4*G4+3][0]*gsc);
red_add4(yr+32,acc[4*G4][2]*gsc,acc[4*G4+1][2]*gsc,acc[4*G4+2][2]*gsc,acc[4*G4+3][2]*gsc);
}
if(tk1<cnt){
float*yr=yb+(size_t)(s0+tk1)*4096+f;
red_add4(yr,acc[4*G4][1]*gsc,acc[4*G4+1][1]*gsc,acc[4*G4+2][1]*gsc,acc[4*G4+3][1]*gsc);
red_add4(yr+32,acc[4*G4][3]*gsc,acc[4*G4+1][3]*gsc,acc[4*G4+2][3]*gsc,acc[4*G4+3][3]*gsc);
}
}
}
struct MFParams{
const uint8_t*w1u;const uint8_t*w2t;
const __nv_bfloat16*x;const int*ids;const float*wts;
const float*gs1;const float*gs2;const __nv_bfloat16*nw;
float*ybuf;__nv_bfloat16*out;unsigned int*bar;int M;int local_start;
};
__global__ void __launch_bounds__(CW*32+32+32*MF_NRW,1)moe_mf_kernel(MFParams P){
extern __shared__ __align__(1024)uint8_t mfsmem[];
uint64_t*full=reinterpret_cast<uint64_t*>(mfsmem);
uint64_t*empty=full+3;
uint64_t*pf=full+6;
uint64_t*pe=full+8;
__nv_bfloat16*xs=reinterpret_cast<__nv_bfloat16*>(mfsmem+MF_XS_OFF);
float*part=reinterpret_cast<float*>(mfsmem+MF_PART_OFF);
__nv_bfloat16*inter=reinterpret_cast<__nv_bfloat16*>(mfsmem+MF_INTER_OFF);
uint8_t*ring=mfsmem+MF_RING_OFF;
__shared__ int tok_slot[64],slot_tok[64],qe[NE],qcnt[NE],qoff[NE];
__shared__ unsigned short wc[2][NE];
__shared__ float slot_w[64];
__shared__ int nexp_s;
__shared__ float mfred[8][CW];
__shared__ float mfscale[8];

asm volatile("griddepcontrol.wait;" ::: "memory");

const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int n=P.M*8;
int ei= -1;float wi=0.f;
if(tid<n){const int v=P.ids[tid]-P.local_start;if(v>=0&&v<NE)ei=v;wi=P.wts[tid];}
"""+_d142+r"""if(tid<64)asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(P.nw)+tid*128));
if(tid<2*NE)(&wc[0][0])[tid]=0;
if(tid==0){
for(int s=0;s<3;s++){mbar_init(full+s,1);mbar_init(empty+s,CW);}
mbar_init(pf,CW);mbar_init(pf+1,CW);mbar_init(pe,1);mbar_init(pe+1,1);
asm volatile("fence.mbarrier_init.release.cluster;");
}
__syncthreads();
unsigned mk=0;
if(warp<2){
mk=__match_any_sync(0xffffffffu,ei);
if(ei>=0&&(mk&((1u<<lane)-1u))==0)wc[warp][ei]=(unsigned short)__popc(mk);
}
__syncthreads();
if(warp==0){
const int c0=wc[0][lane],cnt=c0+wc[1][lane];
int incl=cnt;
#pragma unroll
for(int d=1;d<32;d<<=1){const int v=__shfl_up_sync(0xffffffffu,incl,d);if(lane>=d)incl+=v;}
const int off=incl-cnt;
const unsigned am=__ballot_sync(0xffffffffu,cnt>0);
if(cnt>0){const int qi=__popc(am&((1u<<lane)-1u));qe[qi]=lane;qcnt[qi]=cnt;qoff[qi]=off;}
wc[0][lane]=(unsigned short)off;
wc[1][lane]=(unsigned short)(off+c0);
if(lane==0)nexp_s=__popc(am);
}
__syncthreads();
if(tid<n){
int s= -1;
if(ei>=0){s=wc[warp][ei]+__popc(mk&((1u<<lane)-1u));slot_tok[s]=tid>>3;slot_w[s]=wi;}
tok_slot[tid]=s;
}
__syncthreads();
if(tid<NE){gs1s[tid]=gsr1;gs2s[tid]=gsr2;}
if(tid==0)ydb_par_s=(int)((ydb_bar / ((gridDim.x & ~0xFFu) | 0x100u)) & 1u);
const int nexp=nexp_s,U=nexp*256;
const int ua=(int)((uint32_t)U*blockIdx.x/gridDim.x),ub=(int)((uint32_t)U*(blockIdx.x+1)/gridDim.x);
const int nu=ub-ua;
if(warp==CW){
if(lane==0){
uint32_t id=0;
for(int u=ua;u<ub;u++)
for(int h=0;h<2;h++,id++){
const int s=id%3;
mbar_wait(empty+s,((id/3)&1)^1);
mbar_expect_tx(full+s,MF_STAGE);
bulk_g2s(ring+s*MF_STAGE,P.w1u+((size_t)qe[u>>8]*256+(u&255))*(2*MF_STAGE)+h*MF_STAGE,MF_STAGE,full+s,pol_first());
}
for(int u=ua;u<ub;u++,id++){
const int s=id%3;
mbar_wait(empty+s,((id/3)&1)^1);
mbar_expect_tx(full+s,MF_STAGE);
bulk_g2s(ring+s*MF_STAGE,P.w2t+((size_t)qe[u>>8]*256+(u&255))*MF_STAGE,MF_STAGE,full+s,pol_first());
}
}
return;
}
if(warp>CW){
const int g=lane>>2,t=lane&3;
for(int jl=warp-CW-1;jl<nu;jl+=MF_NRW){
const int b=jl&1,q=(ua+jl)>>8;
mbar_wait(pf+b,(jl>>1)&1);
float sg0=0.f,sg1=0.f,sg2=0.f,sg3=0.f,su0=0.f,su1=0.f,su2=0.f,su3=0.f;
#pragma unroll
for(int w=0;w<16;w++){
const float4*rp=reinterpret_cast<const float4*>(part+((b*16+w)*32+lane)*8);
const float4 a=rp[0],c=rp[1];
sg0+=a.x;sg1+=a.y;sg2+=a.z;sg3+=a.w;su0+=c.x;su1+=c.y;su2+=c.z;su3+=c.w;
}
const float gsc=gs1s[qe[q]];
const float sgv[4]={sg0,sg1,sg2,sg3},suv[4]={su0,su1,su2,su3};
__nv_bfloat16*ib=inter+jl*8*16;
#pragma unroll
for(int c=0;c<4;c++){
const float hg=__bfloat162float(__float2bfloat16(sgv[c]*gsc)),hu=__bfloat162float(__float2bfloat16(suv[c]*gsc));
ib[(2*t+(c&1))*16+g+(c>>1)*8]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
__syncwarp();if(lane==0)mbar_arrive(pe+b);
}
return;
}
const int g=lane>>2,t=lane&3;
const __nv_bfloat16*xb=xs+(lane&7)*XS_STRIDE+(lane>>3)*8;
uint32_t id=0;
for(int jl=0;jl<nu;jl++){
const int u=ua+jl,q=u>>8;
if(jl==0||(u&255)==0){
consumer_sync();
const int cnt=qcnt[q],s0=qoff[q];
int i0=tid;asm volatile("" : "+r"(i0));
for(int idx=i0;idx<cnt*512;idx+=CW*32)
cp_async16(xs+(idx>>9)*XS_STRIDE+(idx&511)*8,P.x+(size_t)slot_tok[s0+(idx>>9)]*4096+(idx&511)*8);
cp_async_wait_all();
consumer_sync();
}
float acc[2][2][4];
#pragma unroll
for(int T=0;T<2;T++)
#pragma unroll
for(int c=0;c<4;c++)acc[T][0][c]=acc[T][1][c]=0.f;
#pragma unroll
for(int h=0;h<2;h++,id++){
const int s=id%3;
mbar_wait(full+s,(id/3)&1);
const uint8_t*st=ring+s*MF_STAGE+(warp*2)*1152;
#pragma unroll
for(int sub=0;sub<2;sub++)
m1_item(st+sub*1152,xb+(h*32+warp*2+sub)*64,lane,g,sub==1,empty+s,acc);
}
const int b=jl&1;
mbar_wait(pe+b,((jl>>1)&1)^1);
float4*pp=reinterpret_cast<float4*>(part+((b*16+warp)*32+lane)*8);
pp[0]=make_float4(acc[0][0][0],acc[0][0][1],acc[0][0][2],acc[0][0][3]);
pp[1]=make_float4(acc[1][0][0],acc[1][0][1],acc[1][0][2],acc[1][0][3]);
__syncwarp();if(lane==0)mbar_arrive(pf+b);
}
if(nu>0)mbar_wait(pe+((nu-1)&1),((nu-1)>>1)&1);
if(nu>1)mbar_wait(pe+((nu-2)&1),((nu-2)>>1)&1);
consumer_sync();
const int ypar=ydb_par_s;
float*const yb=P.ybuf+(size_t)ypar*64*4096;
{
float4*const yo=reinterpret_cast<float4*>(P.ybuf+(size_t)(ypar^1)*64*4096);
const int n4=64*1024,a4=(int)((uint32_t)n4*blockIdx.x/gridDim.x),b4=(int)((uint32_t)n4*(blockIdx.x+1)/gridDim.x);
for(int i=a4+tid;i<b4;i+=CW*32)yo[i]=make_float4(0.f,0.f,0.f,0.f);
}
int s2=(int)(id%3);uint32_t ph2=(id/3)&1;
for(int jl0=0;jl0<nu;){
const int q=(ua+jl0)>>8,jl1=min(nu,((q+1)<<8)-ua),cnt=qcnt[q],s0=qoff[q];
const float gsc=gs2s[qe[q]];
if(cnt<=2)mf_g2seg<2>(jl0,jl1,ring,full,empty,s2,ph2,inter,yb,cnt,s0,gsc,warp,lane);
else if(cnt<=4)mf_g2seg<4>(jl0,jl1,ring,full,empty,s2,ph2,inter,yb,cnt,s0,gsc,warp,lane);
else mf_g2seg<8>(jl0,jl1,ring,full,empty,s2,ph2,inter,yb,cnt,s0,gsc,warp,lane);
jl0=jl1;
}
grid_barrier(P.bar);
for(int tk=blockIdx.x;tk<P.M;tk+=gridDim.x){
const int c=tid*8;
const uint4 nvr=__ldg(reinterpret_cast<const uint4*>(P.nw)+tid);
int sl[8];
#pragma unroll
for(int k=0;k<8;k++)sl[k]=tok_slot[tk*8+k];
float4 Y0[8],Y1[8];
#pragma unroll
for(int k=0;k<8;k++){
if(sl[k]>=0){
const float*yr=yb+(size_t)(sl[k])*4096+c;
"""+_d137+r"""asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
"""+_d145+_d138+r"""if(lane==0)mfred[k][warp]=sq;
}
consumer_sync();
if(tid<8){
float r=0.f;
if(tok_slot[tk*8+tid]>=0){
float tot=0.f;
#pragma unroll
for(int w=0;w<CW;w++)tot+=mfred[tid][w];
r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*slot_w[tok_slot[tk*8+tid]];
}
mfscale[tid]=r;
}
consumer_sync();
float acc[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#pragma unroll
for(int k=0;k<8;k++){
if(!(sl[k]>=0))continue;
const float r=mfscale[k];
"""+_d139+r"""*reinterpret_cast<uint4*>(P.out+(size_t)tk*4096+c)=ov;

consumer_sync();
}
}

void moe_mf(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,torch::Tensor w1u,torch::Tensor w2t,
torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,torch::Tensor ybuf,torch::Tensor bar,torch::Tensor out){
auto stream=at::cuda::getCurrentCUDAStream();
static int mf_sms=0;
if(!mf_sms){
cudaDeviceGetAttribute(&mf_sms,cudaDevAttrMultiProcessorCount,0);
cudaFuncSetAttribute(moe_mf_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)MF_SMEM);
}
TORCH_CHECK(x.size(0)>=1&&x.size(0)<=8,"moe_mf: 1 <= M <= 8");
MFParams P;
"""+_d146+r"""P.bar=reinterpret_cast<unsigned int*>(bar.data_ptr<int>());P.M=(int)x.size(0);P.local_start=(int)local_start;
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(mf_sms);cfg.blockDim=dim3(CW*32+32+32*MF_NRW);cfg.dynamicSmemBytes=MF_SMEM;cfg.stream=stream;
"""+_d140+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,moe_mf_kernel,P);
TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));
}


#define BG_UNITS 8
#define BG_TOK 32
#define BG_STAGES 5
#define BG_XROW 128

struct BigMeta{
int cnt[NE];int off[NE+1];
int nchunks;int chunk_e[512];int chunk_tok0[512];
};
#define MDIRTY_OFF 1103


__device__ __forceinline__ int rsc2_dirty_load(const void*meta){
int v;asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v): "l"(reinterpret_cast<const int*>(meta)+MDIRTY_OFF): "memory");
return v;
}
__device__ __forceinline__ void rsc2_zero(int dirty,float*__restrict__ wsz,int row_ctas,const void*meta_ld=nullptr){
const int rows=row_ctas<(int)gridDim.x?row_ctas:(int)gridDim.x;
const int idle=(int)gridDim.x-rows;
const int nz=idle>=16?idle:(int)gridDim.x;
const int zb=(int)blockIdx.x-((int)gridDim.x-nz);
if(zb<0)return;
if(meta_ld)dirty=rsc2_dirty_load(meta_ld);
if(dirty<=0)return;
const unsigned n4=(unsigned)dirty*1024u;
const unsigned a=n4*(unsigned)zb/(unsigned)nz,b=n4*(unsigned)(zb+1)/(unsigned)nz;
float4*w4=reinterpret_cast<float4*>(wsz);
for(unsigned i=a+threadIdx.x;i<b;i+=blockDim.x)__stcg(w4+i,make_float4(0.f,0.f,0.f,0.f));
}



__global__ void __launch_bounds__(1024)route_gather(const int*__restrict__ ids,const float*__restrict__ wts,int n,int local_start,
int*__restrict__ slot_tok,float*__restrict__ slot_w,int*__restrict__ tok_slot,
BigMeta*__restrict__ meta,const __nv_bfloat16*__restrict__ x,__nv_bfloat16*__restrict__ xg){
"""+_d147+r"""for(int q=warp;q<nq;q+=nwarps){
int i=q*32+lane,e= -1;
if(i<n){int v=ids[i]-local_start;if(v>=0&&v<NE)e=v;}
unsigned mask=__match_any_sync(0xffffffffu,e);
if(e>=0&&(mask&((1u<<lane)-1u))==0)wcnt[q][e]=(unsigned short)__popc(mask);
}
__syncthreads();
if(tid<NE){
int c=0;
for(int q=0;q<nq;q++){int v=wcnt[q][tid];wcnt[q][tid]=(unsigned short)c;c+=v;}
cnt[tid]=c;
}
__syncthreads();
if(tid==0){
int o=0,nc=0;
for(int e=0;e<NE;e++){
off[e]=o;
if(w0){meta->off[e]=o;meta->cnt[e]=cnt[e];
for(int t0=0;t0<cnt[e];t0+=BG_TOK){meta->chunk_e[nc]=e;meta->chunk_tok0[nc]=t0;nc++;}}
o+=cnt[e];
}
off[NE]=o;if(w0){meta->off[NE]=o;meta->nchunks=nc;}
}
__syncthreads();
for(int q=warp;q<nq;q+=nwarps){
int i=q*32+lane,e= -1;
if(i<n){int v=ids[i]-local_start;if(v>=0&&v<NE)e=v;}
unsigned mask=__match_any_sync(0xffffffffu,e);
if(i<n){
int s= -1;
"""+_d148+r"""}



__global__ void __launch_bounds__(1024)route_gather3(const int*__restrict__ ids,const float*__restrict__ wts,int n,int local_start,
int*__restrict__ slot_tok,float*__restrict__ slot_w,int*__restrict__ tok_slot,
BigMeta*__restrict__ meta,const __nv_bfloat16*__restrict__ x,__nv_bfloat16*__restrict__ xg,float*__restrict__ wsz){
const int rsc2_dirty=rsc2_dirty_load(meta);
"""+_d147+r"""
int ec[4];unsigned mc[4];
#pragma unroll
for(int r=0;r<4;r++){
const int q=warp+r*nwarps;
int i=q*32+lane,e= -1;
if(q<nq&&i<n){int v=ids[i]-local_start;if(v>=0&&v<NE)e=v;}
"""+_d125+r"""if(warp==0){
const int c=lane<NE?cnt[lane]:0,nch=(c+BG_TOK-1)/BG_TOK;
int io=c,ic=nch;
#pragma unroll
for(int d=1;d<32;d<<=1){
int u=__shfl_up_sync(0xffffffffu,io,d),w=__shfl_up_sync(0xffffffffu,ic,d);
if(lane>=d){io+=u;ic+=w;}
}
const int o=io-c,cb=ic-nch;
if(lane<NE){
off[lane]=o;
if(w0){
meta->off[lane]=o;meta->cnt[lane]=c;
for(int k=0;k<nch;k++){meta->chunk_e[cb+k]=lane;meta->chunk_tok0[cb+k]=k*BG_TOK;}
}
}
const int tot=__shfl_sync(0xffffffffu,io,31),totc=__shfl_sync(0xffffffffu,ic,31);
if(lane==0){off[NE]=tot;if(w0){meta->off[NE]=tot;meta->nchunks=totc;}}
}
__syncthreads();
#pragma unroll
for(int r=0;r<4;r++){
const int q=warp+r*nwarps;
if(q>=nq)break;
const int i=q*32+lane,e=ec[r];
const unsigned mask=mc[r];
if(i<n){
int s= -1;
"""+_d148+r"""rsc2_zero(rsc2_dirty,wsz,0);
}




template<bool RSC>
__global__ void __launch_bounds__(512,2)combine_big2(const __nv_bfloat16*__restrict__ ybuf,const int*__restrict__ tok_slot,
const float*__restrict__ slot_w,const __nv_bfloat16*__restrict__ nw,__nv_bfloat16*__restrict__ out,
float*ws,const BigMeta*meta,int P2){
__shared__ float red[8][16];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int tk=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int c=tid*8;
"""+_d149+r"""unsigned spl=0u;
if constexpr(RSC){
const bool skf=(P2>>24)&1;
P2&=0xFFFFFF;
__shared__ int s_off[NE+1],s_fc[NE];
const int nch=__ldcg(&meta->nchunks);
if(tid<=NE)s_off[tid]=__ldcg(&meta->off[tid]);
for(int cc=tid;cc<nch;cc+=512){
const int e=__ldcg(&meta->chunk_e[cc]);
if(cc==0||__ldcg(&meta->chunk_e[cc-1])!=e)s_fc[e]=cc;
}
__syncthreads();
const int T2=nch*16,q2=T2/P2,r2=T2-q2*P2;
int s2=r2?P2/r2:1;s2=s2>16?16:(s2<1?1:s2);
const int x2=s2<16?P2-r2*s2:0;
constexpr int Usk=32;
const int Wsk=(Usk*T2+P2-1)/P2;
#pragma unroll
for(int k=0;k<8;k++){
if(sl[k]<0||r2==0)continue;
int e=0;
#pragma unroll
for(int st=NE/2;st>=1;st>>=1)if(e+st<=NE-1&&s_off[e+st]<=sl[k])e+=st;
const int ti=(s_fc[e]+((sl[k]-s_off[e])>>5))*16+warp-q2*P2;
if(skf&&q2==0){if((Usk*(ti+1)-1)/Wsk-(Usk*ti)/Wsk>0)spl|=1u<<k;}
else if(ti>=0&&(ti<x2?s2+1:s2)>1)spl|=1u<<k;
}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
const __nv_bfloat16*yb=ybuf;
asm volatile("" : "+l"(yb):: "memory");
float*wsp=ws;
asm volatile("" : "+l"(wsp):: "memory");
if(blockIdx.x==0&&tid==0&&meta!=nullptr)
reinterpret_cast<int*>(const_cast<BigMeta*>(meta))[MDIRTY_OFF]=RSC?__ldcg(&meta->off[NE]):0;
const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nv);
uint4 yv[8];
#pragma unroll
for(int k=0;k<8;k++){
if(RSC&&(spl>>k)&1u){
"""+_d150+r"""yv[k]=sl[k]>=0? *reinterpret_cast<const uint4*>(yb+(size_t)sl[k]*4096+c):make_uint4(0,0,0,0);
}
}
float sq[8];
"""+_d151+r"""if(lane<8){
float v=sq[0];
#pragma unroll
for(int k=1;k<8;k++)if(lane==k)v=sq[k];
red[lane][warp]=v;
}
__syncthreads();
float acc[8]={0,0,0,0,0,0,0,0};
float rl=0.f;
if(lane<8){
float tot=0.f;
#pragma unroll
"""+_d152+r"""

__device__ __forceinline__ uint64_t make_desc_sw128(const void*p){
uint32_t a=smem_u32(p);
return(uint64_t)((a&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
__device__ __forceinline__ void wgrs_n8(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n16(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n24(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n32(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n40(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n48(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n56(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}
__device__ __forceinline__ void wgrs_n64(float*d,const uint32_t*a,uint64_t db){
asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]): "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));
}

template<int NJ>
__device__ __forceinline__ void wg_mma(float*d,const uint32_t*a,uint64_t db){
if constexpr(NJ==1)wgrs_n8(d,a,db);
else if constexpr(NJ==2)wgrs_n16(d,a,db);
else if constexpr(NJ==3)wgrs_n24(d,a,db);
else if constexpr(NJ==4)wgrs_n32(d,a,db);
else if constexpr(NJ==5)wgrs_n40(d,a,db);
else if constexpr(NJ==6)wgrs_n48(d,a,db);
else if constexpr(NJ==7)wgrs_n56(d,a,db);
else wgrs_n64(d,a,db);
}



__global__ void __launch_bounds__(512)combine_big(const __nv_bfloat16*__restrict__ ybuf,const int*__restrict__ tok_slot,
const float*__restrict__ slot_w,const __nv_bfloat16*__restrict__ nw,__nv_bfloat16*__restrict__ out){
__shared__ float red[8][16];
const int tk=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
const int c=tid*8;
int sl[8];
#pragma unroll
for(int k=0;k<8;k++)sl[k]=tok_slot[tk*8+k];
uint4 nv= *reinterpret_cast<const uint4*>(nw+c);
const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nv);
float z[8][8],sq[8];
#pragma unroll
for(int k=0;k<8;k++){
sq[k]=0.f;
if(sl[k]>=0){
uint4 yv= *reinterpret_cast<const uint4*>(ybuf+(size_t)sl[k]*4096+c);
const __nv_bfloat16*y8=reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
for(int i=0;i<8;i++){z[k][i]=__bfloat162float(y8[i])*__bfloat162float(n8[i]);sq[k]+=z[k][i]*z[k][i];}
}else{
#pragma unroll
for(int i=0;i<8;i++)z[k][i]=0.f;
}
}
#pragma unroll
for(int k=0;k<8;k++)
#pragma unroll
for(int m=16;m;m>>=1)sq[k]+=__shfl_xor_sync(0xffffffffu,sq[k],m);
if(lane<8){
float v=sq[0];
#pragma unroll
for(int k=1;k<8;k++)if(lane==k)v=sq[k];
red[lane][warp]=v;
}
__syncthreads();
float acc[8]={0,0,0,0,0,0,0,0};
#pragma unroll
for(int k=0;k<8;k++){
if(sl[k]<0)continue;
float tot=0.f;
#pragma unroll
for(int w=0;w<16;w++)tot+=red[k][w];
float r=rsqrtf(tot*(1.f/4096.f)+1e-8f)*slot_w[sl[k]];
#pragma unroll
for(int i=0;i<8;i++)acc[i]+=z[k][i]*r;
}
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(acc[i]);
*reinterpret_cast<uint4*>(out+(size_t)tk*4096+c)=o;
}


#include <cudaTypedefs.h>
__device__ __forceinline__ void tma3d_bf(void*dst,const CUtensorMap*map,int c0,int c1,int c2,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
:: "r"(smem_u32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(c2),"r"(smem_u32(bar)): "memory");
}
__device__ __forceinline__ void tma2d_bf(void*dst,const CUtensorMap*map,int c0,int c1,uint64_t*bar){
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(smem_u32(dst)),"l"(map),"r"(c0),"r"(c1),"r"(smem_u32(bar)): "memory");
}
__device__ __forceinline__ void bulk_g2s_nc(void*dst,const void*src,uint32_t bytes,uint64_t*bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)): "memory");
}

__device__ __forceinline__ void bulk_g2s_ef(void*dst,const void*src,uint32_t bytes,uint64_t*bar,uint64_t pol){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)),"l"(pol): "memory");
}
struct XMaps{CUtensorMap m[8];};

#ifndef KPS
#define KPS 2
#endif
#define T2_STAGES 5
#ifndef NST1
#define NST1 3
#endif
#ifndef NST2
#define NST2 2
#endif

__device__ __forceinline__ void t3_wait(uint32_t a,uint32_t parity){
asm volatile(
"{\n .reg .pred p;\n WAIT_%=:\n"
" mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
" @!p bra WAIT_%=;\n}\n" :: "r"(a),"r"(parity),"n"(20000): "memory");
}
__device__ __forceinline__ void t3_arrive(uint32_t a){
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(a): "memory");
}
__device__ __forceinline__ uint4 t3_ld16(uint32_t a){
uint4 v;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w): "r"(a): "memory");
return v;
}
__device__ __forceinline__ uint2 t3_ld8(uint32_t a){
uint2 v;
asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x),"=r"(v.y): "r"(a): "memory");
return v;
}

__shared__ __align__(8)uint64_t g_er_bar;
__shared__ float g_er_r[256];
template<int TILES,int NJ,int DUAL,int NST,int T3=0,int RAW=0,int TB=0,int BB=1,int ER=0>
__device__ __forceinline__ void t2_consume(const uint8_t*smem,int STAGE,int XOFF,uint64_t*full,uint64_t*empty,
int&cst,int&cph,float gs,int ug,int slot0,int ntok,__nv_bfloat16*__restrict__ out,
int kb,int ke,int nparts,float*__restrict__ ws,int*__restrict__ cnt,int tile,
int*s_flag,int rb=0){
static_assert(!ER||(TILES==2&& !DUAL),"mdb er: gemm1 only");
"""+_d153+r"""const int tid=TB<0?(int)(threadIdx.x&255u):(int)threadIdx.x-TB,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t=lane&3;
float d[TILES][4*NJ];
#pragma unroll
for(int A=0;A<TILES;A++)
#pragma unroll
"""+_d154+r"""uint32_t a[2][4];
"""+_d155+r"""for(int ks=0;ks<4;ks++){
uint32_t ws=ks==0?wA.x:ks==1?wA.y:ks==2?wA.z:wA.w;
dq4xs(ws,(ks&1)?vgA:ugA,(ks&1)?v8A:u8A,ks>>1,a[ks&1][0],a[ks&1][1],a[ks&1][2],a[ks&1][3]);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
wg_mma<NJ>(d[A],a[ks&1],db0+2*ks);
"""+_d156+r"""if constexpr(ER)mbar_wait(&g_er_bar,0);
"""+_d157+r"""if constexpr(ER){
const float gq=gs*g_er_r[slot0+tk];
#pragma unroll
for(int A=0;A<TILES;A++){
const int c0=A*4096+r0;
red_add(wrow+c0,d[A][4*j+h]*gq);
red_add(wrow+c0+8,d[A][4*j+h+2]*gq);
}
}else{
"""+_d158+r"""}
__threadfence();
{if constexpr(BB<0)asm volatile("bar.sync %0, 256;" :: "r"(rb): "memory");else asm volatile("bar.sync %0, 256;" :: "n"(BB): "memory");}
if(tid==0)*s_flag=atomicAdd(cnt+tile,1)==nparts-1;
{if constexpr(BB<0)asm volatile("bar.sync %0, 256;" :: "r"(rb): "memory");else asm volatile("bar.sync %0, 256;" :: "n"(BB): "memory");}
if(*s_flag){
__threadfence();

"""+_d159+r"""{if constexpr(BB<0)asm volatile("bar.sync %0, 256;" :: "r"(rb): "memory");else asm volatile("bar.sync %0, 256;" :: "n"(BB): "memory");}
return;
}
#pragma unroll
for(int j=0;j<NJ;j++){
int tk[2]={8*j+2*t,8*j+2*t+1};
"""+_d160+r"""if constexpr(ER){
const float gq=gs*g_er_r[slot0+tk[h]];
#pragma unroll
for(int rr=0;rr<2;rr++){
float hg=__bfloat162float(__float2bfloat16(d[0][4*j+h+2*rr]*gq));
float hu=__bfloat162float(__float2bfloat16(d[TILES-1][4*j+h+2*rr]*gq));
orow[rr?r1:r0]=__float2bfloat16(hg/(1.f+__expf(-hg))*hu);
}
}else{
"""+_d161+r"""}
}else{
orow[r0]=__float2bfloat16(d[0][4*j+h]*gs);
orow[r1]=__float2bfloat16(d[0][4*j+h+2]*gs);
}
}
}
}
}






template<int DUAL,int NJ,int NST,int RAW=0,int TB=0,int BB=2>
__device__ __forceinline__ void t2_hot(const uint8_t*smem,int STAGE,int XOFF_H,uint64_t*full,uint64_t*empty,
int&cst,int&cph,float gs,int ug,int h,int slot0,int ntok,
__nv_bfloat16*__restrict__ out,uint32_t*xch,int rb=0){
constexpr int UNIT=RAW?576:640;
constexpr int ITEM=2*UNIT;
const int tid=TB<0?(int)(threadIdx.x&255u):(int)threadIdx.x-TB,warp=tid>>5,lane=tid&31;
"""+_d162+r"""uint32_t a[2][4];
#pragma unroll
for(int ks=0;ks<4;ks++){
const uint32_t wsv=ks==0?w.x:ks==1?w.y:ks==2?w.z:w.w;
dq4xs(wsv,(ks&1)?sc.y:sc.x,(ks&1)?sc.w:sc.z,ks>>1,a[ks&1][0],a[ks&1][1],a[ks&1][2],a[ks&1][3]);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
wg_mma<NJ>(d,a[ks&1],db0+2*ks);
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if(lane==0)t3_arrive(t3_empty+(uint32_t)(cst*8));
if(++cst==NST){cst=0;cph^=1;t3_st=t3_ring;}else{t3_st+=(uint32_t)(KPS*STAGE);}
}
if constexpr(DUAL){
const int q0=(ug*16+8*h+warp)*16+g;
#pragma unroll
for(int j=0;j<NJ;j++){
#pragma unroll
"""+_d163+r"""{if constexpr(BB<0)asm volatile("bar.sync %0, 256;" :: "r"(rb): "memory");else asm volatile("bar.sync %0, 256;" :: "n"(BB): "memory");}
"""+_d164+r"""#if defined(D1K_G2G) || defined(D1_G2G)

__device__ int g_g1done[512];
__device__ int g_g2gerr;
__shared__ unsigned g1s_cnt[2];
__shared__ int g2g_gated[3];


__device__ __forceinline__ int d1g2_tsig(int nch,int P1){
const int T1=nch*32,q=T1/P1,r=T1-q*P1;
if(r==0)return(q-1)*P1;
int s=P1/r;if(s>16)s=16;if(s<1)s=1;
const int t=s<16?q*P1:(q-1)*P1+16*r;
return t>0?t:0;
}
__device__ __forceinline__ void d1g2_wait(int c){
for(int it2=0;;it2++){
int v;asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(g_g1done+c): "memory");
if(v>=32)return;
__nanosleep(256);
if(it2>(1<<22)){g_g2gerr=1+c;return;}
}
}
#endif


__device__ __forceinline__ bool t2_item(int i,int T,int&tile,int&kb,int&ke,int&np,int P,int b){
const int q=T/P,r=T-q*P;
if(i<q){tile=b+i*P;kb=0;ke=64;np=1;return true;}
if(i>q||r==0)return false;
int s=P/r;if(s>16)s=16;if(s<1)s=1;

"""+_d165+r"""

template<int TILES,int DUAL,int HOT,int RAW,int V,bool NAT,int ROLE=0,int ER=0>
__device__ __forceinline__ void gemm_t2_body(const uint8_t*__restrict__ wL,const XMaps&xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ cnt,
uint8_t*smem,int VP,int VB,int ltid,uint64_t*full,uint64_t*empty,int*s_flag_p,uint32_t*xch,int vr=0){
constexpr int TB=NAT?0:(V<0? -1:256*V);
constexpr int CB=NAT?1:(V<0? -1:1+3*V),HB=NAT?2:(V<0? -1:2+3*V);
const int rcb=1+3*vr,rhb=2+3*vr;
constexpr int ITEM=(DUAL?2:TILES)*(RAW?576:640);
constexpr int WBYTES=BG_UNITS*ITEM;
constexpr int XOFF=(WBYTES+1023)/1024*1024;
constexpr int STAGE=XOFF+BG_TOK*BG_XROW;
constexpr int XOFF_H=(WBYTES/2+1023)/1024*1024;
static_assert(XOFF_H+2*BG_TOK*BG_XROW<=STAGE,"hot stage");
static_assert(!DUAL||KPS==2,"bf16-A g2x: the 3D x box covers two k-groups");
static_assert(!DUAL||(KPS*WBYTES+KPS*BG_TOK*BG_XROW<=KPS*STAGE&&(KPS*WBYTES)%1024==0),"bf16-A g2m stage");
static_assert(!DUAL||(KPS*(WBYTES/2)+KPS*2*BG_TOK*BG_XROW<=KPS*STAGE&&(KPS*(WBYTES/2))%1024==0),"bf16-A g2m hot stage");
constexpr int UG=DUAL?16:32;
constexpr int NST=(TILES==2&& !DUAL)?NST1:NST2;
const int tid=ltid,warp=tid>>5;
if(tid==0){
for(int i=0;i<NST;i++){mbar_init(full+i,1);mbar_init(empty+i,8);}
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if constexpr(NAT)__syncthreads();
else if constexpr(V<0)asm volatile("bar.sync %0, 288;" :: "r"(3+3*vr): "memory");
else asm volatile("bar.sync %0, 288;" :: "n"(3+3*V): "memory");
constexpr bool G1Q= !DUAL&& !NAT&&V<0&&RAW==1;
static_assert(!ER||(G1Q&& !HOT&&ROLE==1),"mdb er: gemm_t2v_er consumers only");
if constexpr(G1Q){
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
const int ntiles_total=meta->nchunks*UG;
if(ROLE==2||(ROLE==0&&warp==8)){
int q_e=0,q_tok0=0,q_cnt=0,q_off=0;
bool q_ok=false;
if constexpr(G1Q){
const int ln=tid&31;
const int vce=__ldcg(&meta->chunk_e[ln]),vct=__ldcg(&meta->chunk_tok0[ln]);
const int vcn=__ldcg(&meta->cnt[ln]),vof=__ldcg(&meta->off[ln]);
int tq,kbq,keq,npq;
const int ci0=t2_item(0,ntiles_total,tq,kbq,keq,npq,VP,VB)?tq/UG:0;
q_ok=ci0<32;
q_e=__shfl_sync(0xffffffffu,vce,ci0&31);q_tok0=__shfl_sync(0xffffffffu,vct,ci0&31);
q_cnt=__shfl_sync(0xffffffffu,vcn,q_e&31);q_off=__shfl_sync(0xffffffffu,vof,q_e&31);
}
if((tid&31)==0){
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
int pst=0,pph=1,pwait=0;
int tile,kb,ke,np;
for(int item=0;t2_item(item,ntiles_total,tile,kb,ke,np,VP,VB);item++){
const int ci=tile/UG,ug=tile%UG;
const bool q0=G1Q&&q_ok&&item==0;
const int e=q0?q_e:meta->chunk_e[ci],tok0=q0?q_tok0:meta->chunk_tok0[ci];
if(HOT&&tok0>=65536){
const int h=(tok0>>16)-1,t0=tok0&0xFFFF;
const int hj=(min(2*BG_TOK,(q0?q_cnt:meta->cnt[e])-t0)+7)>>3;
const CUtensorMap*hmap= &xm.m[hj-1];
const int hs0=(q0?q_off:meta->off[e])+t0;
const uint8_t*hb=wL+((size_t)(e*32+(DUAL?2*ug+h:ug))*64)*(DUAL?WBYTES/2:WBYTES)+(DUAL?0:h*(WBYTES/2));
const uint32_t hbytes=WBYTES/2+hj*8*128;
for(int kg0=0;kg0<64;kg0+=KPS){
const int st=pst;
if(pwait)mbar_wait(empty+st,pph);
mbar_expect_tx(full+st,hbytes*KPS);
if constexpr(DUAL){
uint8_t*sbase=smem+st*KPS*STAGE;
bulk_g2s_ef(sbase,hb+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
tma3d_bf(sbase+KPS*(WBYTES/2),hmap,0,hs0,kg0,full+st);
}else{
#pragma unroll
for(int sub=0;sub<KPS;sub++){
const int kg=kg0+sub;
uint8_t*base=smem+(st*KPS+sub)*STAGE;
bulk_g2s_ef(base,hb+(size_t)kg*(DUAL?WBYTES/2:WBYTES),WBYTES/2,full+st,wpol);
tma2d_bf(base+XOFF_H,hmap,kg*64,hs0,full+st);
}
}
if(++pst==NST){pst=0;pph^=1;pwait=1;}
}
continue;
}
const int ntok=min(BG_TOK,(q0?q_cnt:meta->cnt[e])-tok0);
const int slot0=(q0?q_off:meta->off[e])+tok0;
const int nj=(ntok+7)>>3;
const CUtensorMap*map= &xm.m[nj-1];
const uint8_t*wbase=wL+((size_t)(e*32+(DUAL?2*ug:ug))*64)*(DUAL?WBYTES/2:WBYTES);
const uint32_t bytes=WBYTES+nj*8*128;
for(int kg0=kb;kg0<ke;kg0+=KPS){
const int st=pst;
if(pwait)mbar_wait(empty+st,pph);
mbar_expect_tx(full+st,bytes*KPS);
if constexpr(DUAL&&(HOT||RAW)){
uint8_t*sbase=smem+st*KPS*STAGE;
bulk_g2s_ef(sbase,wbase+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
bulk_g2s_ef(sbase+KPS*(WBYTES/2),wbase+(size_t)(64+kg0)*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
tma3d_bf(sbase+KPS*WBYTES,map,0,slot0,kg0,full+st);
}else{
for(int sub=0;sub<KPS;sub++){
const int kg=kg0+sub;
uint8_t*base=smem+(st*KPS+sub)*STAGE;
if(DUAL){
bulk_g2s_ef(base,wbase+(size_t)kg*(WBYTES/2),WBYTES/2,full+st,wpol);
bulk_g2s_ef(base+WBYTES/2,wbase+(size_t)(64+kg)*(WBYTES/2),WBYTES/2,full+st,wpol);
}else{
bulk_g2s_ef(base,wbase+(size_t)kg*WBYTES,WBYTES,full+st,wpol);
}
tma2d_bf(base+XOFF,map,kg*64,slot0,full+st);
}
}
if(++pst==NST){pst=0;pph^=1;pwait=1;}
}
}
}
return;
}
int&s_flag= *s_flag_p;
int cst=0,cph=0;
int tile,kb,ke,np;
for(int item=0;t2_item(item,ntiles_total,tile,kb,ke,np,VP,VB);item++){
const int ci=tile/UG,ug=tile%UG;
const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];
if(HOT&&tok0>=65536){
const int t0=tok0&0xFFFF;
t2_hot<DUAL,8,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,(tok0>>16)-1,meta->off[e]+t0,
min(2*BG_TOK,meta->cnt[e]-t0),out,xch,rhb);
#ifdef D1K_G2G
if constexpr(HOT&&RAW==1&& !DUAL&& !NAT&&V<0&& !ER){__syncwarp();if((tid&31)==0){__threadfence_block();atomicAdd(&g1s_cnt[vr],1u);}}
#endif
continue;
}
const int ntok=min(BG_TOK,meta->cnt[e]-tok0);
const int slot0=meta->off[e]+tok0;
const int nj=(ntok+7)>>3;
const float gs=gscale[e];
switch(nj){
case 1:t2_consume<(DUAL?2:TILES),1,DUAL,NST,(HOT||RAW),RAW,TB,CB,ER>(smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,&s_flag,rcb);break;
case 2:t2_consume<(DUAL?2:TILES),2,DUAL,NST,(HOT||RAW),RAW,TB,CB,ER>(smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,&s_flag,rcb);break;
case 3:t2_consume<(DUAL?2:TILES),3,DUAL,NST,(HOT||RAW),RAW,TB,CB,ER>(smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,&s_flag,rcb);break;
default:t2_consume<(DUAL?2:TILES),4,DUAL,NST,(HOT||RAW),RAW,TB,CB,ER>(smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,&s_flag,rcb);break;
}
#if defined(D1K_G2G) || defined(D1_G2G)
if constexpr(RAW==1&& !DUAL&& !NAT&&V<0&& !ER){
__syncwarp();if((tid&31)==0){__threadfence_block();atomicAdd(&g1s_cnt[vr],1u);}}
#endif
}
}

template<int TILES,int DUAL,int HOT=0,int RAW=0>
__global__ void __launch_bounds__(288,(TILES==2&& !DUAL)?2:3)
gemm_t2(const uint8_t*__restrict__ wL,const __grid_constant__ XMaps xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ cnt){
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw))&1023u))&1023u);
__shared__ __align__(8)uint64_t full[8],empty[8];
__shared__ int s_flag;
__shared__ __align__(16)uint32_t xch[(DUAL|| !HOT)?4:4*16*32];
gemm_t2_body<TILES,DUAL,HOT,RAW,0,true>(wL,xm,meta,gscale,out,ws,cnt,smem,(int)gridDim.x,(int)blockIdx.x,
(int)threadIdx.x,full,empty,&s_flag,xch);
}
#if defined(D1K_G2G) || defined(D1_G2G)


__device__ __forceinline__ void d1g1_signal(const BigMeta*__restrict__ meta,int vr){
asm volatile("griddepcontrol.wait;" ::: "memory");
const int lane=(int)(threadIdx.x&31u);
const int ntiles_total=__ldcg(&meta->nchunks)*32;
const int VP=2*(int)gridDim.x,VB=(int)blockIdx.x+vr*(int)gridDim.x;
int tile,kb,ke,np,n=0;
while(t2_item(n,ntiles_total,tile,kb,ke,np,VP,VB))n++;
if(n<2||lane!=0)return;
const unsigned target=8u*(unsigned)(n-1);
for(int it2=0;*reinterpret_cast<volatile unsigned*>(&g1s_cnt[vr])<target;it2++){__nanosleep(256);if(it2>(1<<21)){g_g2gerr= -1;break;}}
__threadfence_block();
__threadfence();
for(int item=0;item<n-1;item++){
t2_item(item,ntiles_total,tile,kb,ke,np,VP,VB);
atomicAdd(&g_g1done[tile/32],1);
}
}
#endif


template<int HOT,int RAW>
__global__ void __launch_bounds__(896,1)
gemm_t2v(const uint8_t*__restrict__ wL,const __grid_constant__ XMaps xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ cnt){
"""+_d166+r"""__shared__ __align__(16)uint32_t vxch[2][HOT?4*16*32:4];
const int w=(int)(threadIdx.x>>5);
if constexpr(RAW!=1)asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr(RAW!=1)asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#if defined(D1K_G2G) || defined(D1_G2G)
if constexpr(RAW==1){
if(threadIdx.x==0){g1s_cnt[0]=0u;g1s_cnt[1]=0u;}
__syncthreads();
}
#endif
if(w<16){
asm volatile("setmaxnreg.inc.sync.aligned.u32 96;" ::: "memory");
const int vr=__shfl_sync(0xffffffffu,w>>3,0);
gemm_t2_body<2,0,HOT,RAW,-1,false,1>(wL,xm,meta,gscale,out,ws,cnt,smem+RING*vr,2*(int)gridDim.x,
"""+_d167+r"""}
#if defined(D1K_G2G) || defined(D1_G2G)
else if(RAW==1&&(w==26||w==27))d1g1_signal(meta,w-26);
#endif
}
}



struct ErArgs{const float*ss;const int*slot_tok;int T;float eps;};
__device__ __forceinline__ float er_add(float a,float b){float r;asm("add.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float er_fma(float a,float b,float c){float r;asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(r): "f"(a),"f"(b),"f"(c));return r;}
__device__ __forceinline__ float er_rsqrt(float a){float r;asm("rsqrt.approx.f32 %0,%1;" : "=f"(r): "f"(a));return r;}
template<int HOT,int RAW>
__global__ void __launch_bounds__(896,1)
gemm_t2v_er(const uint8_t*__restrict__ wL,const __grid_constant__ XMaps xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ cnt,const ErArgs er){
static_assert(!HOT&&RAW==1,"mdb er: T <= 32 raw gemm1 only");
"""+_d166+r"""__shared__ __align__(16)uint32_t vxch[2][4];
__shared__ float er_rt[32];
__shared__ float er_ss[128*33];
const int w=(int)(threadIdx.x>>5);
if(threadIdx.x==0){mbar_init(&g_er_bar,1);asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");}
__syncthreads();
if(w<16){
asm volatile("setmaxnreg.inc.sync.aligned.u32 96;" ::: "memory");
const int vr=__shfl_sync(0xffffffffu,w>>3,0);
gemm_t2_body<2,0,HOT,RAW,-1,false,1,1>(wL,xm,meta,gscale,out,ws,cnt,smem+RING*vr,2*(int)gridDim.x,
"""+_d167+r"""}else if(w<24){
const int it=(int)threadIdx.x-512,lane=it&31,wv=it>>5;
asm volatile("griddepcontrol.wait;" ::: "memory");
const int T=er.T,TP=T+1;


for(int i=it;i<32*T;i+=256){
const float4 v=__ldcg(reinterpret_cast<const float4*>(er.ss)+i);
const int c=(4*i)/T,t0=(4*i)-c*T;
er_ss[c*TP+t0]=v.x;er_ss[c*TP+t0+1]=v.y;er_ss[c*TP+t0+2]=v.z;er_ss[c*TP+t0+3]=v.w;
}
asm volatile("bar.sync 7, 256;" ::: "memory");
for(int t=wv;t<T;t+=8){
float a=er_ss[lane*TP+t];
a=er_add(a,er_ss[(lane+32)*TP+t]);
a=er_add(a,er_ss[(lane+64)*TP+t]);
a=er_add(a,er_ss[(lane+96)*TP+t]);
#pragma unroll
for(int m=16;m;m>>=1)a=er_add(a,__shfl_xor_sync(0xffffffffu,a,m));
if(lane==0)er_rt[t]=er_rsqrt(er_fma(a,1.f/4096.f,er.eps));
}
asm volatile("bar.sync 7, 256;" ::: "memory");
const int ns=__ldcg(&meta->off[NE]);
for(int s=it;s<ns;s+=256)g_er_r[s]=er_rt[__ldcg(er.slot_tok+s)];
asm volatile("bar.sync 7, 256;" ::: "memory");
if(it==0)mbar_arrive(&g_er_bar);
}
}
}


template<int TILES,int NJ,int DUAL,int NST,int T3,int RAW,int RSC=0>
__device__ __forceinline__ void t2_consume_v(const int V,const uint8_t*smem,int STAGE,int XOFF,uint64_t*full,uint64_t*empty,
int&cst,int&cph,float gs,int ug,int slot0,int ntok,__nv_bfloat16*__restrict__ out,
int kb,int ke,int nparts,float*__restrict__ ws,int*__restrict__ cnt,int tile,
int*s_flag){
"""+_d153+r"""const int tid=(int)threadIdx.x-256*V,warp=tid>>5,lane=tid&31;
const int g=lane>>2,t=lane&3;
float d[TILES][4*NJ];
#pragma unroll
for(int A=0;A<TILES;A++)
#pragma unroll
"""+_d154+r"""constexpr int KG=(NJ<=2)?4:2;
uint32_t a[2][KG][4];
"""+_d155+r"""for(int kq=0;kq<4/KG;kq++){
const int bq=(KG==4)?A:kq;
#pragma unroll
for(int kk=0;kk<KG;kk++){
const int ks=KG*kq+kk;
uint32_t ws=ks==0?wA.x:ks==1?wA.y:ks==2?wA.z:wA.w;
dq4xs(ws,(ks&1)?vgA:ugA,(ks&1)?v8A:u8A,ks>>1,
a[bq&1][kk][0],a[bq&1][kk][1],a[bq&1][kk][2],a[bq&1][kk][3]);
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int kk=0;kk<KG;kk++)wg_mma<NJ>(d[A],a[bq&1][kk],db0+2*(KG*kq+kk));
"""+_d156+_d157+_d158+r"""if constexpr(RSC&&DUAL)return;
__threadfence();
asm volatile("bar.sync %0, 256;" :: "r"(1+V): "memory");
if(tid==0)*s_flag=atomicAdd(cnt+tile,1)==nparts-1;
asm volatile("bar.sync %0, 256;" :: "r"(1+V): "memory");
if(*s_flag){
__threadfence();

"""+_d159+r"""asm volatile("bar.sync %0, 256;" :: "r"(1+V): "memory");
return;
}
#pragma unroll
for(int j=0;j<NJ;j++){
int tk[2]={8*j+2*t,8*j+2*t+1};
"""+_d160+_d161+r"""}else{
orow[r0]=__float2bfloat16(d[0][4*j+h]*gs);
orow[r1]=__float2bfloat16(d[0][4*j+h+2]*gs);
}
}
}
}
}
template<int DUAL,int NJ,int NST,int RAW>
__device__ __forceinline__ void t2_hot_v(const int V,const uint8_t*smem,int STAGE,int XOFF_H,uint64_t*full,uint64_t*empty,
int&cst,int&cph,float gs,int ug,int h,int slot0,int ntok,
__nv_bfloat16*__restrict__ out,uint32_t*xch){
constexpr int UNIT=RAW?576:640;
constexpr int ITEM=2*UNIT;
static_assert(DUAL,"bf16-A g2v: gemm2 (DUAL) hot tiles only");
const int tid=(int)threadIdx.x-256*V,warp=tid>>5,lane=tid&31;
"""+_d162+r"""constexpr int HKG=2;
uint32_t a[2][HKG][4];
#pragma unroll
for(int kq=0;kq<4/HKG;kq++){
const int bq=(HKG==4)?sub:kq;
#pragma unroll
for(int kk=0;kk<HKG;kk++){
const int ks=HKG*kq+kk;
const uint32_t wsv=ks==0?w.x:ks==1?w.y:ks==2?w.z:w.w;
dq4xs(wsv,(ks&1)?sc.y:sc.x,(ks&1)?sc.w:sc.z,ks>>1,
a[bq&1][kk][0],a[bq&1][kk][1],a[bq&1][kk][2],a[bq&1][kk][3]);
}
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
for(int kk=0;kk<HKG;kk++)wg_mma<NJ>(d,a[bq&1][kk],db0+2*(HKG*kq+kk));
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
if(lane==0)t3_arrive(t3_empty+(uint32_t)(cst*8));
if(++cst==NST){cst=0;cph^=1;t3_st=t3_ring;}else{t3_st+=(uint32_t)(KPS*STAGE);}
}
if constexpr(DUAL){
const int q0=(ug*16+8*h+warp)*16+g;
#pragma unroll
for(int j=0;j<NJ;j++){
#pragma unroll
"""+_d163+r"""asm volatile("bar.sync 2, 256;" ::: "memory");
"""+_d164+r"""
__device__ __forceinline__ bool t2_item_v(int i,int T,int b,int P,int&tile,int&kb,int&ke,int&np,const bool sk=false){
if(sk&&T<P){
constexpr int U=64/KPS;
const int W=(U*T+P-1)/P,u0=b*W,u1=min(u0+W,U*T);
if(u0>=u1)return false;
const int t=u0/U+i;
if(t*U>=u1)return false;
const int a0=max(u0,t*U),a1=min(u1,(t+1)*U);
tile=t;kb=KPS*(a0-t*U);ke=KPS*(a1-t*U);
np=(U*(t+1)-1)/W-(U*t)/W+1;
return true;
}
const int q=T/P,r=T-q*P;
if(i<q){tile=b+i*P;kb=0;ke=64;np=1;return true;}
if(i>q||r==0)return false;
int s=P/r;if(s>16)s=16;if(s<1)s=1;
"""+_d165+r"""__device__ __forceinline__ int g2p_ldcg(const int*p){int v;asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v): "l"(p));return v;}
#ifdef D1K_G2G
template<int HOT,int RAW,int PRE,int SK=0,int G2G=0>
#else
template<int HOT,int RAW,int PRE,int SK=0>
#endif
__device__ __forceinline__ void g2v_producer(const int V,uint8_t*smem,uint64_t*full,uint64_t*empty,const uint8_t*__restrict__ wL,
const XMaps&xm,const BigMeta*__restrict__ meta,int ntiles_total){
"""+_d168+r"""constexpr int NST=NST2;
const int P=3*(int)gridDim.x,bv=(int)blockIdx.x+V*(int)gridDim.x;
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
int pst=0,pph=1,pwait=0;
int tile,kb,ke,np;
int skip=0;
if constexpr(PRE){
for(int it=0;skip<NST&&t2_item_v(it,ntiles_total,bv,P,tile,kb,ke,np,SK!=0);it++){
const int ci=tile/16,ug=tile%16;
const int e=g2p_ldcg(&meta->chunk_e[ci]),tok0=g2p_ldcg(&meta->chunk_tok0[ci]);
if(HOT&&tok0>=65536){
const int h=(tok0>>16)-1,t0=tok0&0xFFFF;
const int hj=(min(2*BG_TOK,g2p_ldcg(&meta->cnt[e])-t0)+7)>>3;
const uint8_t*hb=wL+((size_t)(e*32+2*ug+h)*64)*(WBYTES/2);
const uint32_t hbytes=WBYTES/2+hj*8*128;
for(int kg0=0;kg0<64&&skip<NST;kg0+=KPS,skip++){
mbar_expect_tx(full+skip,hbytes*KPS);
bulk_g2s_ef(smem+skip*KPS*STAGE,hb+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+skip,wpol);
}
}else{
const int nj=(min(BG_TOK,g2p_ldcg(&meta->cnt[e])-tok0)+7)>>3;
const uint8_t*wbase=wL+((size_t)(e*32+2*ug)*64)*(WBYTES/2);
const uint32_t bytes=WBYTES+nj*8*128;
for(int kg0=kb;kg0<ke&&skip<NST;kg0+=KPS,skip++){
uint8_t*sbase=smem+skip*KPS*STAGE;
mbar_expect_tx(full+skip,bytes*KPS);
bulk_g2s_ef(sbase,wbase+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+skip,wpol);
bulk_g2s_ef(sbase+KPS*(WBYTES/2),wbase+(size_t)(64+kg0)*(WBYTES/2),KPS*(WBYTES/2),full+skip,wpol);
}
}
}
}
#ifdef D1K_G2G
if constexpr(!G2G)
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef D1K_G2G
int g2_tsig=0,g2_ngated=0;
bool g2_waited=false;
if constexpr(G2G)g2_tsig=d1g2_tsig(__ldcg(&meta->chunk_tok0[511]),2*(int)gridDim.x);
#endif
for(int item=0;t2_item_v(item,ntiles_total,bv,P,tile,kb,ke,np,SK!=0);item++){
const int ci=tile/16,ug=tile%16;
const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];
#ifdef D1K_G2G
if constexpr(G2G){
const int hh=(HOT&&tok0>=65536)?(tok0>>16)-1:0;
const int c0=ci-hh,c1=(HOT&&tok0>=65536)?c0+1:c0;
const int m0=__ldcg(&meta->chunk_tok0[256+c0]),m1=__ldcg(&meta->chunk_tok0[256+c1]);
const int f=m0&0xFFFF,l=m1>>16;
if((l+1)*32<=g2_tsig){for(int c=f;c<=l;c++)d1g2_wait(c);asm volatile("fence.proxy.async.global;" ::: "memory");}
else if(!g2_waited){asm volatile("griddepcontrol.wait;" ::: "memory");g2_waited=true;}
__threadfence_block();
*reinterpret_cast<volatile int*>(&g2g_gated[V])= ++g2_ngated;
}
#endif
if(HOT&&tok0>=65536){
const int h=(tok0>>16)-1,t0=tok0&0xFFFF;
const int hj=(min(2*BG_TOK,meta->cnt[e]-t0)+7)>>3;
const CUtensorMap*hmap= &xm.m[hj-1];
const int hs0=meta->off[e]+t0;
const uint8_t*hb=wL+((size_t)(e*32+2*ug+h)*64)*(WBYTES/2);
const uint32_t hbytes=WBYTES/2+hj*8*128;
for(int kg0=0;kg0<64;kg0+=KPS){
const int st=pst;
if(pwait)mbar_wait(empty+st,pph);
const bool pre=skip>0;if(pre)skip--;
if(!pre)mbar_expect_tx(full+st,hbytes*KPS);
uint8_t*sbase=smem+st*KPS*STAGE;
if(!pre)bulk_g2s_ef(sbase,hb+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
tma3d_bf(sbase+KPS*(WBYTES/2),hmap,0,hs0,kg0,full+st);
if(++pst==NST){pst=0;pph^=1;pwait=1;}
}
continue;
}
const int ntok=min(BG_TOK,meta->cnt[e]-tok0);
const int slot0=meta->off[e]+tok0;
const int nj=(ntok+7)>>3;
const CUtensorMap*map= &xm.m[nj-1];
const uint8_t*wbase=wL+((size_t)(e*32+2*ug)*64)*(WBYTES/2);
const uint32_t bytes=WBYTES+nj*8*128;
for(int kg0=kb;kg0<ke;kg0+=KPS){
const int st=pst;
if(pwait)mbar_wait(empty+st,pph);
const bool pre=skip>0;if(pre)skip--;
if(!pre)mbar_expect_tx(full+st,bytes*KPS);
uint8_t*sbase=smem+st*KPS*STAGE;
if(!pre){
bulk_g2s_ef(sbase,wbase+(size_t)kg0*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
bulk_g2s_ef(sbase+KPS*(WBYTES/2),wbase+(size_t)(64+kg0)*(WBYTES/2),KPS*(WBYTES/2),full+st,wpol);
}
tma3d_bf(sbase+KPS*WBYTES,map,0,slot0,kg0,full+st);
if(++pst==NST){pst=0;pph^=1;pwait=1;}
}
}
}
#ifdef D1K_G2G
template<int HOT,int RAW,int SK=0,int G2G=0>
#else
template<int HOT,int RAW,int SK=0>
#endif
__device__ __forceinline__ void g2v_consumer(const int V,uint8_t*smem,uint64_t*full,uint64_t*empty,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,
int*__restrict__ cnt,int ntiles_total,int*s_flag,uint32_t*xch){
"""+_d168+r"""constexpr int XOFF_H=(WBYTES/2+1023)/1024*1024;
constexpr int NST=NST2;
const int P=3*(int)gridDim.x,bv=(int)blockIdx.x+V*(int)gridDim.x;
int cst=0,cph=0;
int tile,kb,ke,np;
for(int item=0;t2_item_v(item,ntiles_total,bv,P,tile,kb,ke,np,SK!=0);item++){
#ifdef D1K_G2G
if constexpr(G2G){
if(np>1){while(*reinterpret_cast<volatile int*>(&g2g_gated[V])<=item)__nanosleep(32);__threadfence_block();}
}
#endif
const int ci=tile/16,ug=tile%16;
const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];
if(HOT&&tok0>=65536){
const int t0=tok0&0xFFFF;
t2_hot_v<1,8,NST,RAW>(V,smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,(tok0>>16)-1,meta->off[e]+t0,
min(2*BG_TOK,meta->cnt[e]-t0),out,xch);
continue;
}
const int ntok=min(BG_TOK,meta->cnt[e]-tok0);
const int slot0=meta->off[e]+tok0;
const int nj=(ntok+7)>>3;
const float gs=gscale[e];
switch(nj){
case 1:t2_consume_v<2,1,1,NST,1,RAW,(HOT?0:1)>(V,smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,s_flag);break;
case 2:t2_consume_v<2,2,1,NST,1,RAW,(HOT?0:1)>(V,smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,s_flag);break;
case 3:t2_consume_v<2,3,1,NST,1,RAW,(HOT?0:1)>(V,smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,s_flag);break;
default:t2_consume_v<2,4,1,NST,1,RAW,(HOT?0:1)>(V,smem,STAGE,XOFF,full,empty,cst,cph,gs,ug,slot0,ntok,out,kb,ke,np,ws,cnt,tile,s_flag);break;
}
}
}

#ifdef D1K_G2G
template<int HOT,int RAW,int SK=0,int G2G=0>
#else
template<int HOT,int RAW,int SK=0>
#endif
__global__ void __launch_bounds__(896,1)
gemm_t2vg(const uint8_t*__restrict__ wL,const __grid_constant__ XMaps xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,__nv_bfloat16*__restrict__ out,float*__restrict__ ws,int*__restrict__ cnt){
constexpr int ITEM=2*(RAW?576:640);
constexpr int STAGE=(BG_UNITS*ITEM+1023)/1024*1024+BG_TOK*BG_XROW;
constexpr int RING=NST2*KPS*STAGE;
static_assert(RING%1024==0,"bf16-A g2f: ring alignment");
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw))&1023u))&1023u);
__shared__ __align__(8)uint64_t full[3][8],empty[3][8];
__shared__ int s_flag[3];
__shared__ __align__(16)uint32_t xch[4];
const int tid=threadIdx.x,warp=tid>>5;
if(tid==0){
for(int v=0;v<3;v++)
for(int i=0;i<NST2;i++){mbar_init(&full[v][i],1);mbar_init(&empty[v][i],8);}
#ifdef D1K_G2G
g2g_gated[0]=g2g_gated[1]=g2g_gated[2]=0;
#endif
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int ntiles_total=g2p_ldcg(&meta->nchunks)*16;
if(warp<24){
asm volatile("setmaxnreg.inc.sync.aligned.u32 80;" ::: "memory");
#ifdef D1K_G2G
if constexpr(!G2G)
#endif
asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int cv=__shfl_sync(0xffffffffu,warp>>3,0);
#ifdef D1K_G2G
g2v_consumer<HOT,RAW,SK,G2G>(cv,smem+cv*RING,full[cv],empty[cv],meta,gscale,out,ws,cnt,ntiles_total,&s_flag[cv],xch);
#else
g2v_consumer<HOT,RAW,SK>(cv,smem+cv*RING,full[cv],empty[cv],meta,gscale,out,ws,cnt,ntiles_total,&s_flag[cv],xch);
#endif
}else{
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
if(warp<27){
const int pv=__shfl_sync(0xffffffffu,warp-24,0);
#ifdef D1K_G2G
if((tid&31)==0)g2v_producer<HOT,RAW,1,SK,G2G>(pv,smem+pv*RING,full[pv],empty[pv],wL,xm,meta,ntiles_total);
#else
if((tid&31)==0)g2v_producer<HOT,RAW,1,SK>(pv,smem+pv*RING,full[pv],empty[pv],wL,xm,meta,ntiles_total);
#endif
}
}
}

static PFN_cuTensorMapEncodeTiled_v12000 g_enc=nullptr;
static void make_xmaps3(XMaps&xm,const void*ptr,int rows){
if(!g_enc){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_enc,cudaEnableDefault,&q);}
for(int j=0;j<8;j++){
cuuint64_t dims[3]={64,(cuuint64_t)rows,64};
cuuint64_t strides[2]={4096*2,64*2};
cuuint32_t box[3]={64,(cuuint32_t)(8*(j+1)),2};
cuuint32_t es[3]={1,1,1};
CUresult r=g_enc(&xm.m[j],CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<void*>(ptr),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"tensor map 3D encode failed: ",(int)r);
}
}
static void make_xmaps(XMaps&xm,const void*ptr,int rows){
if(!g_enc){cudaDriverEntryPointQueryResult q;cudaGetDriverEntryPoint("cuTensorMapEncodeTiled",(void**)&g_enc,cudaEnableDefault,&q);}
for(int j=0;j<8;j++){
cuuint64_t dims[2]={4096,(cuuint64_t)rows};
cuuint64_t strides[1]={4096*2};
cuuint32_t box[2]={64,(cuuint32_t)(8*(j+1))};
cuuint32_t es[2]={1,1};
CUresult r=g_enc(&xm.m[j],CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<void*>(ptr),dims,strides,box,es,
CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r==CUDA_SUCCESS,"tensor map encode failed");
}
}

void moe_big2(torch::Tensor x,torch::Tensor ids,torch::Tensor wts,int64_t local_start,
torch::Tensor w1L,torch::Tensor w2L,torch::Tensor gs1,torch::Tensor gs2,torch::Tensor nw,
torch::Tensor slot_tok,torch::Tensor slot_w,torch::Tensor tok_slot,torch::Tensor meta,
torch::Tensor xg,torch::Tensor inter,torch::Tensor ybf,torch::Tensor out,int64_t g1,int64_t g2,torch::Tensor ws,torch::Tensor cnt){
"""+_d127+r"""cudaFuncSetAttribute(gemm_t2<2,0>,cudaFuncAttributeMaxDynamicSharedMemorySize,st1);
cudaFuncSetAttribute(gemm_t2<1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,st2);
}
int n=ids.numel(),M=x.size(0);
int nslots=xg.size(0);
"""+_d169+r"""route_gather3<<<sms,1024,0,stream>>>(ids.data_ptr<int>(),wts.data_ptr<float>(),n,(int)local_start,
slot_tok.data_ptr<int>(),slot_w.data_ptr<float>(),tok_slot.data_ptr<int>(),bm,
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),ws.data_ptr<float>());
gemm_t2<2,0><<<g1>0?(int)g1:2*sms,288,st1,stream>>>(w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>());
gemm_t2<1,1><<<g2>0?(int)g2:3*sms,288,st2,stream>>>(w2L.data_ptr<uint8_t>(),m2,bm,gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+8192);
combine_big2<false><<<M,512,0,stream>>>(reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()),tok_slot.data_ptr<int>(),
slot_w.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),ws.data_ptr<float>(),bm,0);
}
""")

M_CPP_SRC = r"""
void moe_mf(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1u, torch::Tensor w2t,
            torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out);
void moe_m1(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1u, torch::Tensor w2t,
            torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out);
void moe_m1n(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1u, torch::Tensor w2t,
             torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out,
             torch::Tensor pew, double eps);
void moe_m1nu(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1u, torch::Tensor w2t,
              torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out,
              torch::Tensor pew, double eps, torch::Tensor wu, torch::Tensor uout, int64_t uearly);
void moe_m1nuw(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1u, torch::Tensor w2t,
               torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor out,
               torch::Tensor pew, double eps, torch::Tensor wu, torch::Tensor uout, int64_t uearly, torch::Tensor rword, int64_t rwmode);
void moe_small(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start,
               torch::Tensor w1p, torch::Tensor w2p, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw,
               torch::Tensor hbuf, torch::Tensor ybuf, torch::Tensor bar, torch::Tensor tok_slot, torch::Tensor segcnt, torch::Tensor out);
void moe_big2(torch::Tensor x, torch::Tensor ids, torch::Tensor wts, int64_t local_start, torch::Tensor w1L, torch::Tensor w2L, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, int64_t g1, int64_t g2, torch::Tensor ws, torch::Tensor cnt);
"""

M__ext = _bg_load(name="mdb_dl_vg1f_m_g2f72_pdl_kg2h2_r8024_cbxpsr_m1te_rsc2t_sk16_rlt24_g1s6_g1t_mft3_er3_e3w2_e3v4_e4mut_e4bzqe_e3x", cpp_sources=M_CPP_SRC + RGN_CPP + "void moe_m1_bzq(torch::Tensor s1, torch::Tensor al, torch::Tensor be, torch::Tensor inw, torch::Tensor acc);void moe_m1_bzq_off();", cuda_sources=M_CUDA_SRC + "#define RGN_G2 3\n#define RGN_COFF 8192\n#define T2_HOT 1\n" + RGN_SRC, functions=["moe_small", "moe_big2", "moe_big3", "moe_m1", "moe_mf", "moe_m1n", "moe_m1nu", "moe_big3e", "moe_m1nuw", "moe_m1_bzq", "moe_m1_bzq_off"],
extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=16", "-DSTAGES=2", "-DIPW=3",
"-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
extra_ldflags=["-lcuda"], verbose=False)



D1_BPW = True

def _d1_re(src, pat, repl, after=None):


 import re as _re
 start = 0
 if after is not None:
  start = _re.search(after, src).end()
 if after is None:
  ms = list(_re.finditer(pat, src))
  assert len(ms) == 1, ("D1 patch", pat[:60], len(ms))
  m = ms[0]
 else:
  m = _re.compile(pat).search(src, start)
  assert m is not None, ("D1 patch", pat[:60])
 return src[:m.start()] + repl(m) + src[m.end():]


_D1_DEV = "_{2}device_{2}"
_D1_FIC = _D1_DEV + r"\s+_{2}forceinline_{2}\s+void\s+t2_consume\("


def _d1_patch(src):

 src = _d1_re(src, r"int\s*TB\s*=\s*0\s*,\s*int\s*BB\s*=\s*1\s*((?:,\s*int\s+\w+\s*=\s*\d+\s*)*)>([^\n]*)\n(\s*" + _D1_FIC + ")",
lambda m: "int TB = 0, int BB = 1" + m.group(1) + ", int G2 = 0>" + m.group(2) + "\n" + m.group(3))
 src = _d1_re(src, r"\n(\s*const\s+int\s+r0\s*=\s*\(\s*ug\s*\*\s*BG_UNITS\s*\+\s*warp\s*\)\s*\*\s*16\s*\+\s*g\s*,\s*r1\s*=\s*r0\s*\+\s*8\s*;)",
lambda m: "\n" + D1_G2_EPI + m.group(1), after=_D1_FIC)
 src = _d1_re(src, r"(if\s+constexpr\s*\(\s*RSC\s*\)\s*\{\s*const\s+bool\s+skf\s*=)",
lambda m: "const bool d1all = RSC && ((P2 >> 25) & 1);   // D1 bpw: every slot's FP32 sum in ws\n" + m.group(1))
 src = _d1_re(src, r"(asm\s+volatile\s*\(\s*\"griddepcontrol\.wait;\"\s*:::\s*\"memory\"\s*\)\s*;[^\n]*\n\s*const\s+_{2}nv_bfloat16\s*\*\s*yb\s*=\s*ybuf\s*;)",
lambda m: "if (d1all) {   // D1 bpw\n  spl = 0u;\n#pragma unroll\n  for (int k = 0; k < 8; k++) if (sl[k] >= 0) spl |= 1u << k;\n}\n" + m.group(1),
after=r"combine_big2\s*\(")
 return src

D1_G2_EPI = r'''  if constexpr (G2) {   // D1 bpw: gemm2 piece on gemm1's consumer: gs x the FP32 partial into ws's rsc rows; combine reads them, no fixup
    const int q0 = ug * 256 + warp * 16 + g;   // output row of d[0][4 j + h]: A1's rows are 128 further, the fragment's second row 8
#pragma unroll
    for (int j = 0; j < NJ; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int tk = 8 * j + 2 * t + h;
        if (tk < ntok) {
          float* wrow = ws + (size_t)(slot0 + tk) * 4096 + q0;
#pragma unroll
          for (int A = 0; A < 2; A++) {
            red_add(wrow + 128 * A, d[A][4 * j + h] * gs);
            red_add(wrow + 128 * A + 8, d[A][4 * j + h + 2] * gs);
          }
        }
      }
    }
    return;
  }
'''

D1_CUDA = (r"""






__device__ __forceinline__ bool d1_item_sk2(int i,int T,int b,int P,int&tile,int&kb,int&ke){
const int S=T*32,s0=S*b/P,s1=S*(b+1)/P;
tile=s0/32+i;
const int lo=max(s0,tile*32),hi=min(s1,tile*32+32);
if(lo>=hi)return false;
kb=KPS*(lo-tile*32);ke=KPS*(hi-tile*32);
return true;
}
__shared__ int g2t_gated[2];
template<int G2T=0>
__device__ __forceinline__ void d1g2_producer(uint8_t*smem,uint64_t*full,uint64_t*empty,const uint8_t*__restrict__ wL,
const XMaps&xm,const BigMeta*__restrict__ meta,int ntiles_total,int P,int bv){
constexpr int ITEM=2*576,WBYTES=BG_UNITS*ITEM,XOFF=(WBYTES+1023)/1024*1024,STAGE=XOFF+BG_TOK*BG_XROW;
constexpr int NST=NST1;
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
int pst=0,pph=1,pwait=0,skip=0,tile,kb,ke;


for(int it=0;skip<NST&&d1_item_sk2(it,ntiles_total,bv,P,tile,kb,ke);it++){
const int ci=tile>>4,v=tile&15;
const int e=g2p_ldcg(&meta->chunk_e[ci]),tok0=g2p_ldcg(&meta->chunk_tok0[ci]);
const int nj=(min(BG_TOK,g2p_ldcg(&meta->cnt[e])-tok0)+7)>>3;
const uint8_t*wbase=wL+((size_t)(e*16+v)*64)*WBYTES;
const uint32_t bytes=WBYTES+nj*8*128;
for(int kg0=kb;kg0<ke&&skip<NST;kg0+=KPS,skip++){
mbar_expect_tx(full+skip,bytes*KPS);
#pragma unroll
for(int sub=0;sub<KPS;sub++)
bulk_g2s_ef(smem+(skip*KPS+sub)*STAGE,wbase+(size_t)(kg0+sub)*WBYTES,WBYTES,full+skip,wpol);
}
}
if constexpr(!G2T)asm volatile("griddepcontrol.wait;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int g2t_v=bv/(int)gridDim.x;
int g2t_ts=0,g2t_n=0;
bool g2t_w=false;
if constexpr(G2T)g2t_ts=d1g2_tsig(__ldcg(&meta->nchunks),P);
for(int item=0;d1_item_sk2(item,ntiles_total,bv,P,tile,kb,ke);item++){
const int ci=tile>>4,v=tile&15;
if constexpr(G2T){
if((ci+1)*32<=g2t_ts){d1g2_wait(ci);asm volatile("fence.proxy.async.global;" ::: "memory");}
else if(!g2t_w){asm volatile("griddepcontrol.wait;" ::: "memory");g2t_w=true;}
__threadfence_block();
*reinterpret_cast<volatile int*>(&g2t_gated[g2t_v])= ++g2t_n;
}
const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];
const int ntok=min(BG_TOK,meta->cnt[e]-tok0),slot0=meta->off[e]+tok0,nj=(ntok+7)>>3;
const CUtensorMap*map= &xm.m[nj-1];
const uint8_t*wbase=wL+((size_t)(e*16+v)*64)*WBYTES;
const uint32_t bytes=WBYTES+nj*8*128;
for(int kg0=kb;kg0<ke;kg0+=KPS){
const int st=pst;
if(pwait)mbar_wait(empty+st,pph);
const bool pre=skip>0;if(pre)skip--;
if(!pre)mbar_expect_tx(full+st,bytes*KPS);
#pragma unroll
for(int sub=0;sub<KPS;sub++){
uint8_t*base=smem+(st*KPS+sub)*STAGE;
if(!pre)bulk_g2s_ef(base,wbase+(size_t)(kg0+sub)*WBYTES,WBYTES,full+st,wpol);
tma2d_bf(base+XOFF,map,(kg0+sub)*64,slot0,full+st);
}
if(++pst==NST){pst=0;pph^=1;pwait=1;}
}
}
}
template<int G2T=0>
__device__ __forceinline__ void d1g2_consumer(uint8_t*smem,uint64_t*full,uint64_t*empty,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,float*__restrict__ ws,int ntiles_total,int P,int bv,
int*s_flag,int rb){
constexpr int ITEM=2*576,WBYTES=BG_UNITS*ITEM,XOFF=(WBYTES+1023)/1024*1024,STAGE=XOFF+BG_TOK*BG_XROW;
int cst=0,cph=0,tile,kb,ke;
for(int item=0;d1_item_sk2(item,ntiles_total,bv,P,tile,kb,ke);item++){
if constexpr(G2T){
const int g2t_v=bv/(int)gridDim.x;
while(*reinterpret_cast<volatile int*>(&g2t_gated[g2t_v])<=item)__nanosleep(32);
__threadfence_block();
}
const int ci=tile>>4,v=tile&15;
const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];
const int ntok=min(BG_TOK,meta->cnt[e]-tok0),slot0=meta->off[e]+tok0,nj=(ntok+7)>>3;
const float gs=gscale[e];
switch(nj){
case 1:t2_consume<2,1,0,NST1,1,1,D1_TA(1)>(smem,STAGE,XOFF,full,empty,cst,cph,gs,v,slot0,ntok,nullptr,kb,ke,2,ws,nullptr,tile,s_flag,rb);break;
case 2:t2_consume<2,2,0,NST1,1,1,D1_TA(1)>(smem,STAGE,XOFF,full,empty,cst,cph,gs,v,slot0,ntok,nullptr,kb,ke,2,ws,nullptr,tile,s_flag,rb);break;
case 3:t2_consume<2,3,0,NST1,1,1,D1_TA(1)>(smem,STAGE,XOFF,full,empty,cst,cph,gs,v,slot0,ntok,nullptr,kb,ke,2,ws,nullptr,tile,s_flag,rb);break;
default:t2_consume<2,4,0,NST1,1,1,D1_TA(1)>(smem,STAGE,XOFF,full,empty,cst,cph,gs,v,slot0,ntok,nullptr,kb,ke,2,ws,nullptr,tile,s_flag,rb);break;
}
}
}
template<int G2T=0>
__global__ void __launch_bounds__(896,1)
gemm_t2w(const uint8_t*__restrict__ wL,const __grid_constant__ XMaps xm,const BigMeta*__restrict__ meta,
const float*__restrict__ gscale,float*__restrict__ ws){
constexpr int ITEM=2*576;
constexpr int STAGE=(BG_UNITS*ITEM+1023)/1024*1024+BG_TOK*BG_XROW;
constexpr int RING=NST1*KPS*STAGE;
static_assert(RING%1024==0,"D1 bpw: ring alignment");
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw))&1023u))&1023u);
__shared__ __align__(8)uint64_t vfull[2][8],vempty[2][8];
__shared__ int vflag[2];
const int tid=(int)threadIdx.x,w=tid>>5;
if(tid==0){
for(int v=0;v<2;v++)
for(int i=0;i<NST1;i++){mbar_init(&vfull[v][i],1);mbar_init(&vempty[v][i],8);}
g2t_gated[0]=g2t_gated[1]=0;
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
const int ntiles_total=g2p_ldcg(&meta->nchunks)*16;
const int P=2*(int)gridDim.x;
if(w<16){
asm volatile("setmaxnreg.inc.sync.aligned.u32 96;" ::: "memory");
if constexpr(!G2T)asm volatile("griddepcontrol.wait;" ::: "memory");
const int vr=__shfl_sync(0xffffffffu,w>>3,0);
d1g2_consumer<G2T>(smem+RING*vr,vfull[vr],vempty[vr],meta,gscale,ws,ntiles_total,P,(int)blockIdx.x+vr*(int)gridDim.x,
&vflag[vr],1+3*vr);
}else{
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
if(w==24||w==25){
const int vr=__shfl_sync(0xffffffffu,w-24,0);
if((tid&31)==0)
d1g2_producer<G2T>(smem+RING*vr,vfull[vr],vempty[vr],wL,xm,meta,ntiles_total,P,(int)blockIdx.x+vr*(int)gridDim.x);
}
}
}


__device__ __forceinline__ void rtf4_zero(int dirty,float*__restrict__ wsz,int zb,int nz,int t,int nt){
"""+_d170+r"""template<bool F32,bool PF>
__global__ void __launch_bounds__(1024)route_gather_f4(const int*__restrict__ ids,const float*__restrict__ wts,int n,
const int*__restrict__ lsp,int*__restrict__ slot_tok,float*__restrict__ slot_w,
int*__restrict__ tok_slot,BigMeta*__restrict__ meta,const void*__restrict__ xsrc,
int64_t sstride,const float*__restrict__ nw,float eps,__nv_bfloat16*__restrict__ xg,
float*__restrict__ wsz){
const int rows_n=n>>2;
const bool w0=(int)blockIdx.x==(int)gridDim.x-1;
const bool row=(int)blockIdx.x<rows_n;
__shared__ uint4 s_o[512];
__shared__ int s_id[256];
__shared__ int cnt[NE];
__shared__ float nred[16];
__shared__ int s_slot[4];
__shared__ float s_wr[4];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(w0&&tid<512)g_g1done[tid]=0;
const int local_start= *lsp;

const int rsc2_d=rsc2_dirty_load(meta);

const int nidle=(int)gridDim.x-1-rows_n;
const bool zidle=nidle>=16;
const int zb=zidle?(int)blockIdx.x-rows_n:(int)blockIdx.x,nz=zidle?nidle:(int)gridDim.x;
if(row){
const int rb=(int)blockIdx.x*4;
if(warp<16){
const int c=tid*8,t0=rb>>3;
const float4 w0v= *reinterpret_cast<const float4*>(nw+c),w1v= *reinterpret_cast<const float4*>(nw+c+4);
const float ww[8]={w0v.x,w0v.y,w0v.z,w0v.w,w1v.x,w1v.y,w1v.z,w1v.w};
float f[8];
asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr(F32){
const float*rp=reinterpret_cast<const float*>(xsrc)+(size_t)t0*sstride+c;
const float4 a= *reinterpret_cast<const float4*>(rp),b= *reinterpret_cast<const float4*>(rp+4);
const float g[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
#pragma unroll
for(int i=0;i<8;i++)f[i]=__bfloat162float(__float2bfloat16(g[i]));
}else{
const uint4 v= *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(xsrc)+(size_t)t0*sstride+c);
"""+_d123+r"""if(lane==0)nred[warp]=sq;
asm volatile("bar.sync 1, 512;" ::: "memory");
float tot=0.f;
#pragma unroll
for(int i=0;i<16;i++)tot=rn_add(tot,nred[i]);
"""+_d124+r"""s_o[tid]=o;
}else{
if constexpr(PF){
if(warp==20&&lane<17){
const void*pa=lane<8?(const void*)(ids+32*lane):lane==8?(const void*)(wts+rb):lane==9?(const void*)(tok_slot+rb)
:lane<13?(const void*)(slot_tok+32*(lane-10)):lane<16?(const void*)(slot_w+32*(lane-13))
:(const void*)xg;
if(lane>=8||32*lane<n)asm volatile("prefetch.global.L2 [%0];" :: "l"(pa));
}
}
if(warp<20){
asm volatile("griddepcontrol.wait;" ::: "memory");
if(warp==16){
#pragma unroll
for(int j=0;j<8;j++){
const int i=32*j+lane;
int v= -1;
if(i<n){v=__ldcg(ids+i)-local_start;if(v<0||v>=NE)v= -1;}
s_id[i]=v;
}
}else if(warp==17&&lane<4){
s_wr[lane]=__ldcg(wts+rb+lane);
}
asm volatile("bar.sync 2, 128;" ::: "memory");
{
const int q=warp-16,r=rb+q;
const int e=s_id[r];
int s=0;
#pragma unroll
for(int j=0;j<8;j++){
const int v=s_id[32*j+lane];
const int lim=r-32*j;
const unsigned mk=lim>=32?0xffffffffu:(lim<=0?0u:(1u<<lim)-1u);
s+=__popc(__ballot_sync(0xffffffffu,v>=0&&v<e))+__popc(__ballot_sync(0xffffffffu,v==e)&mk);
}
if(lane==0){
s=e>=0?s: -1;
s_slot[q]=s;
tok_slot[r]=s;
if(s>=0){slot_tok[s]=r>>3;slot_w[s]=s_wr[q];}
}
}
}else if(!zidle){
asm volatile("griddepcontrol.wait;" ::: "memory");
rtf4_zero(rsc2_d,wsz,zb,nz,tid-640,384);
}
}
__syncthreads();
{
const uint4 o=s_o[tid&511];
const int c=(tid&511)*8,q0=(tid>>9)*2;
#pragma unroll
for(int k=0;k<2;k++){
const int sl=s_slot[q0+k];
if(sl>=0)*reinterpret_cast<uint4*>(xg+(size_t)sl*4096+c)=o;
}
}
return;
}
if(!w0){
asm volatile("griddepcontrol.wait;" ::: "memory");
rtf4_zero(rsc2_d,wsz,zb,nz,tid,1024);
return;
}

if constexpr(PF){
if(warp==20&&lane<8&&32*lane<n)asm volatile("prefetch.global.L2 [%0];" :: "l"((const void*)(ids+32*lane)));
}
if(warp>=8){
if(!zidle){
asm volatile("griddepcontrol.wait;" ::: "memory");
rtf4_zero(rsc2_d,wsz,zb,nz,tid-256,768);
}
return;
}
asm volatile("griddepcontrol.wait;" ::: "memory");
{
if(tid<NE)cnt[tid]=0;
int v= -1;
if(tid<n){v=__ldcg(ids+tid)-local_start;if(v<0||v>=NE)v= -1;}
asm volatile("bar.sync 3, 256;" ::: "memory");
const unsigned m=__match_any_sync(0xffffffffu,v);
if(v>=0&&(m&((1u<<lane)-1u))==0)atomicAdd(&cnt[v],__popc(m));
asm volatile("bar.sync 3, 256;" ::: "memory");
}
if(warp==0){
const int cl=cnt[lane],nl=(cl+BG_TOK-1)/BG_TOK;
int iw=cl;
#pragma unroll
for(int d=1;d<32;d<<=1){const int u=__shfl_up_sync(0xffffffffu,iw,d);if(lane>=d)iw+=u;}
const int exw=iw-cl;
int cbw=0;
#pragma unroll
for(int e2=0;e2<NE;e2++){
const int c2=__shfl_sync(0xffffffffu,cl,e2),n2=__shfl_sync(0xffffffffu,nl,e2);
if(c2>cl||(c2==cl&&e2<lane))cbw+=n2;
}
if(nl>0){meta->chunk_e[cbw]=lane;meta->chunk_tok0[cbw]=0;}
meta->off[lane]=exw;meta->cnt[lane]=cl;
const int tot=__reduce_add_sync(0xffffffffu,cl),totc0=__reduce_add_sync(0xffffffffu,nl);
if(lane==0){meta->off[NE]=tot;meta->nchunks=totc0;}
}
}


template<int CS>
__global__ void __launch_bounds__(512/CS)combine_cl(const int*__restrict__ tok_slot,const float*__restrict__ slot_w,
const __nv_bfloat16*__restrict__ nw,__nv_bfloat16*__restrict__ out,float*ws,const BigMeta*meta){
static_assert(CS==2||CS==4||CS==8,"D1 cmb: 2, 4 or 8 CTAs per token");
constexpr int NW=16/CS;
__shared__ float red[8][16];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
unsigned rank;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
const int tk=(int)blockIdx.x/CS,tid=threadIdx.x,lane=tid&31,warp=(int)rank*NW+(tid>>5);
const int c=(warp*32+lane)*8;
"""+_d149+r"""asm volatile("griddepcontrol.wait;" ::: "memory");
float*wsp=ws;
asm volatile("" : "+l"(wsp):: "memory");
if(blockIdx.x==0&&tid==0&&meta!=nullptr)
reinterpret_cast<int*>(const_cast<BigMeta*>(meta))[MDIRTY_OFF]=__ldcg(&meta->off[NE]);
const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nv);
uint4 yv[8];
#pragma unroll
for(int k=0;k<8;k++){
if(sl[k]>=0){
"""+_d150+r"""yv[k]=make_uint4(0,0,0,0);
}
}
float sq[8];
"""+_d151+r"""asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(lane<8){
float v=sq[0];
#pragma unroll
for(int k=1;k<8;k++)if(lane==k)v=sq[k];
const uint32_t la=smem_u32(&red[lane][warp]);
#pragma unroll
for(int q=0;q<CS;q++){
uint32_t ra;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra): "r"(la),"r"(q));
asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(ra),"f"(v): "memory");
}
}
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
float acc[8]={0,0,0,0,0,0,0,0};
float rl=0.f;
if(lane<8){
float tot=0.f;
#pragma unroll
"""+_d152+r"""template<int CS>
static void d1_cmb_cl(int M,bool pad,cudaStream_t st,const int*tok_slot,const float*slot_w,const __nv_bfloat16*nw,
__nv_bfloat16*out,float*ws,const BigMeta*bm){
static bool attr=false;
if(!attr){cudaFuncSetAttribute(combine_cl<CS>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);attr=true;}
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(M*CS);cfg.blockDim=dim3(512/CS);cfg.dynamicSmemBytes=pad?120*1024:0;cfg.stream=st;
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
at[1].id=cudaLaunchAttributeClusterDimension;at[1].val.clusterDim.x=CS;at[1].val.clusterDim.y=1;at[1].val.clusterDim.z=1;
cfg.attrs=at;cfg.numAttrs=2;
const cudaError_t e=cudaLaunchKernelEx(&cfg,combine_cl<CS>,tok_slot,slot_w,nw,out,ws,bm);
TORCH_CHECK(e==cudaSuccess,"D1 cmb launch: ",cudaGetErrorString(e));
}
static int g_d1_cmb=0x0004;
static void d1_cmb(int M,int sms,cudaStream_t st,torch::Tensor&ybf,torch::Tensor&tok_slot,torch::Tensor&slot_w,torch::Tensor&nw,
torch::Tensor&out,torch::Tensor&ws,BigMeta*bm){
const int mode=(M<=16?g_d1_cmb:g_d1_cmb>>8)&0xFF,cs=mode&15;
const bool pad= !(mode&16);
const int*ts=tok_slot.data_ptr<int>();
const float*sw=slot_w.data_ptr<float>();
const __nv_bfloat16*nwp=reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
__nv_bfloat16*op=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
if(cs==2)d1_cmb_cl<2>(M,pad,st,ts,sw,nwp,op,ws.data_ptr<float>(),bm);
else if(cs==4)d1_cmb_cl<4>(M,pad,st,ts,sw,nwp,op,ws.data_ptr<float>(),bm);
else if(cs==8)d1_cmb_cl<8>(M,pad,st,ts,sw,nwp,op,ws.data_ptr<float>(),bm);
else bfa_pdlk(combine_big2<true>,(int)M,512,M<=132?120*1024:0,st,reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()),
ts,sw,nwp,op,ws.data_ptr<float>(),(const BigMeta*)bm,(int)(RGN_G2*sms)|(1<<25));
}

void d1_big_impl(torch::Tensor xsrc,int64_t sstride,int64_t f32,torch::Tensor nrm,double eps,torch::Tensor ids,torch::Tensor wts,
torch::Tensor lsp,int64_t M,torch::Tensor w1L,torch::Tensor w2U,torch::Tensor gs1,torch::Tensor gs2,
torch::Tensor nw,torch::Tensor slot_tok,torch::Tensor slot_w,torch::Tensor tok_slot,torch::Tensor meta,
torch::Tensor xg,torch::Tensor inter,torch::Tensor ybf,torch::Tensor out,torch::Tensor ws,torch::Tensor cnt){
TORCH_CHECK(M>=1&&M<=32,"d1_big: M <= 32 only");
auto stream=at::cuda::getCurrentCUDAStream();
static int sms=0;
const int st1=NST1*KPS*(10240+BG_TOK*BG_XROW)+1024;
if(!sms){
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
cudaFuncSetAttribute(gemm_t2v<0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2w<0>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);cudaFuncSetAttribute(gemm_t2w<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(combine_big2<true>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);
}
const int n=ids.numel(),nslots=xg.size(0);
"""+_d169+r"""auto rg=f32==1?route_gather_n<true> :route_gather_n<false>;
auto rgf=f32==1?route_gather_f4<true,false> :route_gather_f4<false,false>;
const int rtf_t=n>>3;
const bool rtf=8*rtf_t<=2*sms&&4*rtf_t<=sms-1;
"""+_d128+r"""cudaError_t e=rtf?cudaLaunchKernelEx(&cfg,rgf,(const int*)ids.data_ptr<int>(),(const float*)wts.data_ptr<float>(),n,
(const int*)lsp.data_ptr<int>(),slot_tok.data_ptr<int>(),slot_w.data_ptr<float>(),tok_slot.data_ptr<int>(),bm,
(const void*)xsrc.data_ptr(),(int64_t)sstride,(const float*)nrm.data_ptr<float>(),(float)eps,
reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),ws.data_ptr<float>())
:cudaLaunchKernelEx(&cfg,rg,(const int*)ids.data_ptr<int>(),(const float*)wts.data_ptr<float>(),n,
(const int*)lsp.data_ptr<int>(),slot_tok.data_ptr<int>(),slot_w.data_ptr<float>(),tok_slot.data_ptr<int>(),bm,
(const void*)xsrc.data_ptr(),(int64_t)sstride,(const float*)nrm.data_ptr<float>(),(float)eps,
reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),(int)(2*sms),(int)(RGN_G2*sms),ws.data_ptr<float>());
TORCH_CHECK(e==cudaSuccess,"d1 route_gather_n / f4: ",cudaGetErrorString(e));
}
bfa_pdlk(gemm_t2v<0,1>,sms,896,2*st1,stream,w1L.data_ptr<uint8_t>(),m1,bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>()+((rtf)?(1<<20):0),cnt.data_ptr<int>());
bfa_pdlk((rtf)?gemm_t2w<1> :gemm_t2w<0>,sms,896,2*st1,stream,w2U.data_ptr<uint8_t>(),m2,(const BigMeta*)bm,gs2.data_ptr<float>(),ws.data_ptr<float>());
d1_cmb((int)M,sms,stream,ybf,tok_slot,slot_w,nw,out,ws,bm);
}
""")

D1_CUDA_ER = r'''
// D1 bpw + early route (bases whose MoE source has gemm_t2v_er): moe_big3e with gemm2 = gemm_t2w (w2U) and the combine reading every slot
// from ws; gemm1, its ErArgs and the rsc2 zeroing in R are the base's
void d1_big3e_impl(torch::Tensor ss, double eps, int64_t M, torch::Tensor w1L, torch::Tensor w2U, torch::Tensor gs1, torch::Tensor gs2,
                   torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta,
                   torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {
  TORCH_CHECK(M >= 1 && M <= 32, "d1_big3e: M <= 32 only");
  TORCH_CHECK(ss.scalar_type() == at::kFloat && ss.is_contiguous() && ss.numel() >= 128 * M && M % 4 == 0 &&
              (reinterpret_cast<uintptr_t>(ss.data_ptr()) & 15) == 0, "d1_big3e: ss float [128][M], M % 4 == 0, 16-B aligned");
  auto stream = at::cuda::getCurrentCUDAStream();
  static int sms = 0;
  const int st1 = NST1 * KPS * (10240 + BG_TOK * BG_XROW) + 1024;
  if (!sms) {
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaFuncSetAttribute(gemm_t2v_er<0, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * st1);
    cudaFuncSetAttribute(gemm_t2w<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * st1); cudaFuncSetAttribute(gemm_t2w<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * st1);   // D1 g2t
    cudaFuncSetAttribute(combine_big2<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120 * 1024);
  }
  const int nslots = xg.size(0);
  XMaps m1, m2;
  make_xmaps(m1, xg.data_ptr(), nslots);
  make_xmaps(m2, inter.data_ptr(), nslots);
  BigMeta* bm = reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
  const ErArgs ea{ss.data_ptr<float>(), slot_tok.data_ptr<int>(), (int)M, (float)eps};
  bfa_pdlk(gemm_t2v_er<0, 1>, sms, 896, 2 * st1, stream, w1L.data_ptr<uint8_t>(), m1, bm, gs1.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), ws.data_ptr<float>(), cnt.data_ptr<int>(), ea);
  bfa_pdlk(gemm_t2w<0>, sms, 896, 2 * st1, stream, w2U.data_ptr<uint8_t>(), m2, (const BigMeta*)bm, gs2.data_ptr<float>(), ws.data_ptr<float>());
  d1_cmb((int)M, sms, stream, ybf, tok_slot, slot_w, nw, out, ws, bm);   // D1 cmb
}
'''

D1_ER = "gemm_t2v_er" in RGN_SRC

D1_CPP = 'void d1_big(torch::Tensor xsrc, int64_t sstride, int64_t f32, torch::Tensor nrm, double eps, torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, int64_t M, torch::Tensor w1L, torch::Tensor w2U, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor s5m);\n' + ('void d1_big3e(torch::Tensor ss, double eps, int64_t M, torch::Tensor w1L, torch::Tensor w2U, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt);\n' if D1_ER else '')


def _d1_src0():
 import re as _re
 body = M_CUDA_SRC + "#define RGN_G2 3\n#define RGN_COFF 8192\n#define T2_HOT 1\n" + RGN_SRC
 incs = []
 for m in _re.finditer(r'^[ \t]*#[ \t]*include[^\n]*$', body, _re.M):
  if m.group(0).strip() not in incs:
   incs.append(m.group(0).strip())
 body = _re.sub(r'^[ \t]*#[ \t]*include[^\n]*$', '', body, flags=_re.M)
 pb = _d1_patch(body)
 tl = _re.search(r"int TB = 0, int BB = 1(.*?), int G2 = 0>", pb).group(1)
 ta = "#define D1_TA(g2) -1, -1, " + "0, " * tl.count("int ") + "g2\n"
 return ("\n".join(incs) + "\n" + ta + "#define D1_G2G 1\n" + "namespace d1bp {\n" + pb + D1_CUDA + (D1_CUDA_ER if D1_ER else "")
+ "\n}  // namespace d1bp\n"
+ "void d1_big(torch::Tensor xsrc, int64_t sstride, int64_t f32, torch::Tensor nrm, double eps, torch::Tensor ids, torch::Tensor wts, torch::Tensor lsp, int64_t M, torch::Tensor w1L, torch::Tensor w2U, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {\n  d1bp::d1_big_impl(xsrc, sstride, f32, nrm, eps, ids, wts, lsp, M, w1L, w2U, gs1, gs2, nw, slot_tok, slot_w, tok_slot, meta, xg, inter, ybf, out, ws, cnt);\n}\n"
+ ("void d1_big3e(torch::Tensor ss, double eps, int64_t M, torch::Tensor w1L, torch::Tensor w2U, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt) {\n  d1bp::d1_big3e_impl(ss, eps, M, w1L, w2U, gs1, gs2, nw, slot_tok, slot_w, tok_slot, meta, xg, inter, ybf, out, ws, cnt);\n}\n" if D1_ER else ""))


D1_KP_HELP = r'''__device__ __forceinline__ uint32_t kp_ld4(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
__device__ __forceinline__ void dq4k(uint32_t w, uint32_t p, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M0 = 0x81C081C0u;
  const __nv_bfloat162 s2 = *reinterpret_cast<__nv_bfloat162*>(&p);
  const __nv_bfloat162 bg = __low2bfloat162(s2), b8 = __high2bfloat162(s2);
  uint32_t c0 = w & M0, c1 = (w << 6) & M0, c2 = __funnelshift_l(w, w, 10) & M0;
  uint32_t c3 = ((w << 4) ^ (w >> 4)) & M0;
  __nv_bfloat162 r0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c0), bg);
  __nv_bfloat162 r1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c1), b8);
  __nv_bfloat162 r2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c2), bg);
  __nv_bfloat162 r3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&c3), b8);
  a0 = *reinterpret_cast<uint32_t*>(&r0); a1 = *reinterpret_cast<uint32_t*>(&r1);
  a2 = *reinterpret_cast<uint32_t*>(&r2); a3 = *reinterpret_cast<uint32_t*>(&r3);
}
'''

D1_KP = True
_KC, _KR, _KH = ("void t2_consume(", "void t2_consume_v("), ("route_gather_f4(const int*", "combine_cl("), ("void d1_big_impl(", "void d1_big3e_impl(")
D1_KP_E = [
(None, "template<int TILES,int NJ,int DUAL,int NST,int T3=0", D1_KP_HELP + "@@", 1),
(_KC, "SC_OFF+g*(TILES*(RAW?8:16)));", "@@\nconst uint32_t t3_sok=g2m_wb+(uint32_t)(SC_OFF+g*16+t*4);", 1),
(_KC, "#pragma unroll\nfor(int A=0;A<TILES;A++){\nw[A]=t3_ld16(", "uint32_t kpw=0;\nif constexpr((G2&16)!=0)kpw=kp_ld4(sb+t3_sok);\n@@", 1),
(_KC, "w[A]=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));", "@@\nif constexpr((G2&16)!=0){ug[A]=A?sc_hi(kpw):sc_lo(kpw);vg[A]=u8[A]=v8[A]=ug[A];}\nelse", 1),
(_KC, "dq4xs(ws,(ks&1)?vg[A]", "if constexpr((G2&16)!=0)dq4k(ws,ug[A],a[ks&1][A][0],a[ks&1][A][1],a[ks&1][A][2],a[ks&1][A][3]);\nelse @@", 2),
(_KC, "if constexpr(G2){", "if constexpr((G2&1)!=0){", 1),
(None, "int ROLE=0,int ER=0>", "int ROLE=0,int ER=0,int KPG=0>", 1),
(None, "TB,CB,ER>(smem,", "TB,CB,ER,KPG>(smem,", 4),
(None, "int RAW>\n__global__ void __launch_bounds__(896,1)\ngemm_t2v(", "int RAW,int KPG=0>\n__global__ void __launch_bounds__(896,1)\ngemm_t2v(", 1),
(None, "-1,false,1>(wL,xm,", "-1,false,1,0,KPG>(wL,xm,", 1),
(None, "int G2T=0>\n__device__ __forceinline__ void d1g2_consumer(", "int G2T=0,int KPW=0>\n__device__ __forceinline__ void d1g2_consumer(", 1),
(None, "D1_TA(1)>(", "D1_TA(1+KPW)>(", 4),
(None, "int G2T=0>\n__global__ void __launch_bounds__(896,1)\ngemm_t2w(", "int G2T=0,int KPW=0>\n__global__ void __launch_bounds__(896,1)\ngemm_t2w(", 1),
(None, "d1g2_consumer<G2T>(", "d1g2_consumer<G2T,KPW>(", 1),
(None, "bool PF>\n__global__ void __launch_bounds__(1024) route_gather_f4(", "bool PF,bool KP=false>\n__global__ void __launch_bounds__(1024) route_gather_f4(", 1),
(_KR, "w1v.x,w1v.y,w1v.z,w1v.w};", "@@\nconst int kp_b=(c&~63)+2*((c&63)>>3);float wwp[8];\nif constexpr(KP){for(int u=0;u<4;u++){const float2 q=*reinterpret_cast<const "
"float2*>(nw+kp_b+16*u);wwp[2*u]=q.x;wwp[2*u+1]=q.y;}}else{for(int i=0;i<8;i++)wwp[i]=ww[i];}", 1),
(_KR, "float sq=0.f;", "float fp[8];\nif constexpr(KP){if constexpr(F32){const float*rq=reinterpret_cast<const float*>(xsrc)+(size_t)t0*sstride+kp_b;"
"for(int u=0;u<4;u++){const float2 q=*reinterpret_cast<const float2*>(rq+16*u);fp[2*u]=__bfloat162float(__float2bfloat16(q.x));"
"fp[2*u+1]=__bfloat162float(__float2bfloat16(q.y));}}else{const uint32_t*rq=reinterpret_cast<const uint32_t*>(reinterpret_cast<const "
"__nv_bfloat16*>(xsrc)+(size_t)t0*sstride+kp_b);for(int u=0;u<4;u++){const uint32_t q=rq[8*u];const __nv_bfloat162 h=*reinterpret_cast<"
"const __nv_bfloat162*>(&q);fp[2*u]=__low2float(h);fp[2*u+1]=__high2float(h);}}}else{for(int i=0;i<8;i++)fp[i]=f[i];}\n@@", 1),
(_KR, "rn_mul(rn_mul(f[i],inv),ww[i])", "rn_mul(rn_mul(fp[i],inv),wwp[i])", 1),
(_KH, "int64_t f32,torch::Tensor nrm,", "int64_t f32k,torch::Tensor nrm,", 1),
(_KH, "\"d1_big: M <= 32 only\");", "@@\nconst int64_t f32=f32k&3;", 1),
(_KH, "auto rgf=f32==1?route_gather_f4<true,false>:route_gather_f4<false,false>;",
"const bool kp=(f32k&4)!=0&&8*(n>>3)<=2*sms&&4*(n>>3)<=sms-1;\nTORCH_CHECK((f32k&4)==0||kp,\"d1_big: KPERM banks need the T <= 32 route\");\nauto rgf=f32==1?(kp?route_gather_f4<true,false,true>:route_gather_f4<true,false>)"
":(kp?route_gather_f4<false,false,true>:route_gather_f4<false,false>);", 1),
(_KH, "cudaFuncSetAttribute(gemm_t2w<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);",
"@@cudaFuncSetAttribute(gemm_t2v<0,1,16>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);"
"cudaFuncSetAttribute(gemm_t2w<1,16>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);", 1),
(_KH, "bfa_pdlk(gemm_t2v<0,1>,sms,", "bfa_pdlk(kp?gemm_t2v<0,1,16>:gemm_t2v<0,1>,sms,", 1),
(_KH, "(rtf)?gemm_t2w<1>:", "(rtf)?(kp?gemm_t2w<1,16>:gemm_t2w<1>):", 1),
]


def _d1_kp(s):

 import re as _re
 def x(t):
  k = _re.findall(r"[\w.]+|\S", _re.sub(r"//[^\n]*", "", t))
  return "".join(((r"(?:\s|//[^\n]*)+" if _re.match(r"\w", k[i - 1][-1]) and _re.match(r"\w", w[0]) else r"(?:\s|//[^\n]*)*") if i else "")
+ _re.escape(w) for i, w in enumerate(k))
 for r, old, new, n in D1_KP_E:
  i, j = 0, len(s)
  if r:
   i = _re.search(x(r[0]), s).start()
   j = _re.search(x(r[1]), s[i + 1:]).start() + i + 1
  seg, k = _re.subn(x(old), lambda m: new.replace("@@", m.group(0)), s[i:j])
  assert k == n, ("D1 kp32 edit", old[:60], k, n)
  s = s[:i] + seg + s[j:]
 return s


def _d1_src():
 return _s5k_post(_d1_kp(_d1_src0()))


def _d1_w2uk(w2K):
 E = w2K.shape[0]
 o = torch.empty((E, 16, 64, 8, 1152), dtype=torch.uint8, device=w2K.device)
 for e in range(E):
  v = w2K[e].view(16, 2, 64, 8, 576)
  o[e, ..., :1024] = v[..., :512].permute(0, 2, 3, 1, 4).reshape(16, 64, 8, 1024)
  o[e, ..., 1024:] = v[..., 512:].reshape(16, 2, 64, 8, 8, 4, 2).permute(0, 2, 3, 4, 5, 6, 1).reshape(16, 64, 8, 128)
  assert torch.equal(o[e, ..., :1024].reshape(16, 64, 8, 2, 512).permute(0, 3, 1, 2, 4), v[..., :512]) and torch.equal(
o[e, ..., 1024:].reshape(16, 64, 8, 8, 4, 2, 2).permute(0, 6, 1, 2, 3, 4, 5).reshape(16, 2, 64, 8, 64), v[..., 512:]), "D1 w2uk"
 return o



S5K_ON = True   # moe-N s5k (gen_s5k.py): T 17..32 gemm1 on w1S (5-bit W13 tiles where every code >= 0x60) after D1 kp32
S5K_MODE = 1    # 1 = w1S + s5m; 0 = w1K + zero s5m (today's KPERM bytes through the same kernel)


def _s5k_items(bank):
    """moe-N s5k (the board's _s5_items, gen_s5g3.py): a KPERM W13 bank [E][32 T][64 kg][8 item][1152] in place: every tile whose
    scale codes are all >= 0x60 -> the 5-bit half-block layout; others unchanged. bool [E, T] (True = 5-bit)."""
    E, T = bank.shape[:2]
    dev = bank.device
    flags = torch.zeros(E, T, dtype=torch.bool, device=dev)
    L = torch.arange(32, device=dev)
    rot = ((4 - 5 * (L % 3)) & 31).view(1, 1, 1, 32, 1)
    u = torch.arange(8, device=dev).view(1, 1, 8, 1, 1)
    A = torch.arange(2, device=dev).view(1, 1, 1, 1, 2)
    Lv = L.view(1, 1, 1, 32, 1)
    so = (u >> 2) * 4448 + 4096 + (u & 3) * 88 + (Lv // 3) * 8 + A * 4                 # [1, 1, 8, 32, 2] scale word offsets
    wo = ((u >> 2) * 4448 + (u & 3) * 1024 + A * 512 + Lv * 16).unsqueeze(-1) + torch.arange(16, device=dev)   # code bytes
    sh = (5 * (L % 3)).view(1, 1, 1, 32, 1)
    for e in range(E):
        b = bank[e]
        sc = b[..., 1024:].reshape(T, 64, 8, 32, 4).long()
        five = (sc >= 0x60).reshape(T, -1).all(1)
        flags[e] = five
        idx = five.nonzero().flatten()
        n = int(idx.numel())
        if n == 0:
            continue
        bt = b.index_select(0, idx)                                  # [n, 64, 8, 1152]
        st = sc.index_select(0, idx)
        lo = torch.stack([st[..., 0], st[..., 1]], -1)              # pair A: (T_A row g, T_A row g + 8)
        hi = torch.stack([st[..., 2], st[..., 3]], -1)
        f = ((lo - 0x60) << sh) | ((hi - 0x60) << (sh + 16))        # [n, 64, 8, 32, 2]
        wq = torch.zeros(n, 64, 8, 11, 2, dtype=torch.int64, device=dev).index_add_(3, L // 3, f)   # disjoint fields: add == or
        w32 = wq & 0xFFFFFFFF
        b5 = torch.where(w32 >= 2 ** 31, w32 - 2 ** 32, w32).to(torch.int32).contiguous().view(torch.uint8).reshape(n, 64, 2, 4 * 88)
        new = torch.zeros(n, 64, 9216, dtype=torch.uint8, device=dev)
        new[..., :8896] = torch.cat([bt[..., :1024].reshape(n, 64, 2, 4096), b5], -1).reshape(n, 64, 8896)
        nb = new.long()
        sok = so.expand(n, 64, 8, 32, 2).reshape(n, 64, -1)
        wd = sum(torch.gather(nb, 2, sok + k).reshape(n, 64, 8, 32, 2) << (8 * k) for k in range(4))
        x = ((wd << rot) | (wd >> ((32 - rot) & 31))) & 0xFFFFFFFF
        dec = (x & 0x03F003F0) | 0x72007200
        assert torch.equal(dec, (lo * 16 + 0x6C00) | ((hi * 16 + 0x6C00) << 16)), ("moe-N s5k: scale decode mismatch", e)
        got = torch.gather(new, 2, wo.expand(n, 64, 8, 32, 2, 16).reshape(n, 64, -1)).reshape(n, 64, 8, 32, 2, 16)
        assert torch.equal(got, bt[..., :1024].reshape(n, 64, 8, 2, 32, 16).transpose(3, 4)), ("moe-N s5k: code move mismatch", e)
        b.index_copy_(0, idx, new.view(n, 64, 8, 1152))
        del bt, st, lo, hi, f, wq, w32, b5, new, nb, sok, wd, x, dec, got
    return flags


def S5K_prepare(state):
    """moe-N s5k: w1S (5-bit copy of D1K's w1K) + s5m, allocated last so every earlier buffer keeps its placement."""
    st = state.get("moe") if isinstance(state, dict) else None
    if not st or "w1K" not in st:
        return
    st["s5m0"] = torch.zeros(32, dtype=torch.int32, device=st["w1K"].device)   # every tile on today's KPERM bytes
    if not (S5K_ON and st.get("fast") and "w2UK" in st):
        return
    w1S = st["w1K"].clone()
    f = _s5k_items(w1S)
    bits = (f.long() << torch.arange(f.shape[1], device=f.device)).sum(1)
    st["s5m"] = torch.where(bits >= 2 ** 31, bits - 2 ** 32, bits).to(torch.int32).contiguous()
    st["w1S"] = w1S
    st["s5_tiles"] = int(f.sum())   # tiles in the 5-bit layout (of M_LOCAL x 32)
    torch.cuda.synchronize()


S5K_HELP = r"""__constant__ uint32_t g_s5k[1]={0x72007200u};
__device__ __forceinline__ uint32_t s5dk(uint32_t w,uint32_t r){const uint32_t x=__funnelshift_l(w,w,r);uint32_t y;asm("lop3.b32 %0, %1, %2, %3, 0xEA;":"=r"(y):"r"(x),"n"(0x03F003F0),"r"(g_s5k[0]));return y;}
"""
_SC, _SB, _SG, _SH, _SW = (("void t2_consume(", "void t2_consume_v("), ("void gemm_t2_body(", "gemm_t2(const uint8_t*"),
                           ("gemm_t2v(const uint8_t*", "struct ErArgs"), ("void d1_big_impl(", "void d1_big3e_impl("), ("void d1_big(", "void d1_big3e("))
S5K_E = [   # moe-N s5k: (region, C snippet, replacement with @@ = the match, count), token-regex matched as D1's _d1_kp
    (None, "template<int TILES,int NJ,int DUAL,int NST,int T3=0", S5K_HELP + "@@", 1),
    (None, "int TB=0,int BB=1,int ER=0,int G2=0>", "int TB=0,int BB=1,int ER=0,int G2=0,int S5F=0>", 1),
    (_SC, "const uint32_t t3_sok=g2m_wb+(uint32_t)(SC_OFF+g*16+t*4);",
     "@@\nstatic_assert(!S5F||(RAW&&!DUAL&&(G2&16)&&TILES==2),\"moe-N s5k: KPERM gemm1 only\");"
     "\nconst uint32_t s5_wo=(uint32_t)((warp>>2)*4448+(warp&3)*1024+lane*16);"
     "\nconst uint32_t s5_so=(uint32_t)((warp>>2)*4448+4096+(warp&3)*88+(lane/3)*8);"
     "\nconst uint32_t s5_rot=(uint32_t)((4-5*(lane%3))&31);", 1),
    (_SC, "if constexpr((G2&16)!=0)kpw=kp_ld4(sb+t3_sok);", "uint2 s5w=make_uint2(0u,0u);\nif constexpr(S5F)s5w=t3_ld8(sb+s5_so);else @@", 1),
    (_SC, "w[A]=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));", "w[A]=t3_ld16(sb+(S5F?s5_wo:t3_wo)+(uint32_t)(A*CODE_STRIDE));", 1),
    (_SC, "if constexpr((G2&16)!=0){ug[A]=A?sc_hi(kpw):sc_lo(kpw);",
     "if constexpr(S5F){ug[A]=s5dk(A?s5w.y:s5w.x,s5_rot);vg[A]=u8[A]=v8[A]=ug[A];}\nelse @@", 1),
    (_SB, "int*s_flag_p,uint32_t*xch,int vr=0){",
     "int*s_flag_p,uint32_t*xch,int vr=0,const uint32_t*__restrict__ s5m=nullptr,uint32_t*s5s=nullptr){", 1),
    (_SB, "constexpr int UG=DUAL?16:32;", "@@\nconstexpr bool S5=(KPG&32)!=0&&!DUAL&&!HOT&&!NAT;", 1),   # KPG 48 = gemm_t2v_s5 only
    (_SB, "asm volatile(\"fence.mbarrier_init.release.cluster;\":::\"memory\");\n}",
     "@@\nif constexpr(S5){if(tid<32)s5s[tid]=__ldg(s5m+tid);}", 1),
    (_SB, "const int e=q0?q_e:meta->chunk_e[ci],tok0=q0?q_tok0:meta->chunk_tok0[ci];",
     "@@\nconst bool s5t=S5&&((s5s[e]>>ug)&1u);\nconst uint32_t s5wb=s5t?8896u:(uint32_t)WBYTES;", 1),
    (_SB, "const uint32_t bytes=WBYTES+nj*8*128;", "const uint32_t bytes=s5wb+nj*8*128;", 1),
    (_SB, "bulk_g2s_ef(base,wbase+(size_t)kg*WBYTES,WBYTES,full+st,wpol);", "bulk_g2s_ef(base,wbase+(size_t)kg*WBYTES,s5wb,full+st,wpol);", 1),
    (_SB, "const int e=meta->chunk_e[ci],tok0=meta->chunk_tok0[ci];", "@@\nconst bool s5t=S5&&((s5s[e]>>ug)&1u);", 1),
    (_SH, "torch::Tensor ws,torch::Tensor cnt){",
     "torch::Tensor ws,torch::Tensor cnt,torch::Tensor s5m){\nTORCH_CHECK(s5m.numel()==32&&s5m.scalar_type()==torch::kInt32,\"moe-N s5k: s5m\");"
     "\nconst uint32_t*s5p=reinterpret_cast<const uint32_t*>(s5m.data_ptr<int>());", 1),
    (_SH, "cudaFuncSetAttribute(gemm_t2v<0,1,16>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);",
     "@@cudaFuncSetAttribute(gemm_t2v_s5<0,1,48>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);", 1),
    (_SW, "torch::Tensor ws,torch::Tensor cnt){", "torch::Tensor ws,torch::Tensor cnt,torch::Tensor s5m){", 1),
    (_SW, "ws,cnt);", "ws,cnt,s5m);", 1),
]
S5K_G = [   # moe-N s5k: on the copy of gemm_t2v that becomes gemm_t2v_s5
    (None, "gemm_t2v(const uint8_t*", "gemm_t2v_s5(const uint8_t*", 1),
    (None, "int*__restrict__ cnt){", "int*__restrict__ cnt,const uint32_t*__restrict__ s5m){", 1),
    (None, "__shared__ int vflag[2];", "@@\n__shared__ uint32_t vs5[2][32];", 1),
    (None, "&vflag[vr],vxch[vr],vr);", "&vflag[vr],vxch[vr],vr,s5m,vs5[vr]);", 2),
    (None, "-1,false,2>(wL,xm,", "-1,false,2,0,KPG>(wL,xm,", 1),
]


def _s5k_x(t):
    import re
    k = re.findall(r"[\w.]+|\S", re.sub(r"//[^\n]*", "", t))
    return "".join(((r"(?:\s|//[^\n]*)+" if re.match(r"\w", k[i - 1][-1]) and re.match(r"\w", w[0]) else r"(?:\s|//[^\n]*)*") if i else "")
                   + re.escape(w) for i, w in enumerate(k))


def _s5k_apply(s, edits):
    import re
    for r, old, new, n in edits:
        i, j = 0, len(s)
        if r:
            i = re.search(_s5k_x(r[0]), s).start()
            j = re.search(_s5k_x(r[1]), s[i + 1:]).start() + i + 1
        seg, k = re.subn(_s5k_x(old), lambda m: new.replace("@@", m.group(0)), s[i:j])
        assert k == n, ("moe-N s5k edit", old[:60], k, n)
        s = s[:i] + seg + s[j:]
    return s


def _s5k_block(s, i):
    """index just past the brace block that starts at the first '{' at or after i"""
    j = s.index("{", i)
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{":
            d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0:
                return k + 1
    raise AssertionError("moe-N s5k: unbalanced block")


def _s5k_post(s):
    """moe-N s5k (gen_s5k.py): T 17..32 gemm1's 5-bit W13 tiles on D1__ext after D1 kp32 (see S5K_prepare)."""
    import re
    s = _s5k_apply(s, S5K_E)
    # gemm_t2_body: the nj switch twice under S5 (S5F 1 calls on 5-bit tiles)
    b0 = re.search(_s5k_x(_SB[0]), s).start()
    b1 = re.search(_s5k_x(_SB[1]), s[b0 + 1:]).start() + b0 + 1
    seg = s[b0:b1]
    m = re.search(_s5k_x("switch(nj){"), seg)
    assert m and len(re.findall(_s5k_x("switch(nj){"), seg)) == 1, "moe-N s5k: nj switch"
    e = _s5k_block(seg, m.start())
    sw = seg[m.start():e]
    sw5, k = re.subn(_s5k_x("TB,CB,ER,KPG>("), "TB,CB,ER,KPG,1>(", sw)
    assert k == 4, ("moe-N s5k: S5F calls", k)
    seg = seg[:m.start()] + "if constexpr(S5){if(s5t){" + sw5 + "}else{" + sw + "}}else{" + sw + "}" + seg[e:]
    s = s[:b0] + seg + s[b1:]
    # gemm_t2v_s5: a copy of gemm_t2v (template line .. its closing brace) with s5m
    g = re.search(_s5k_x("template<int HOT,int RAW,int KPG=0>__global__ void __launch_bounds__(896,1)gemm_t2v(const uint8_t*"), s)
    assert g, "moe-N s5k: gemm_t2v"
    ge = _s5k_block(s, g.end())
    cp = _s5k_apply(s[g.start():ge], S5K_G)
    s = s[:ge] + "\n" + cp + s[ge:]
    # d1_big_impl: the kp launch -> gemm_t2v_s5<0, 1, 16> with s5m
    h0 = re.search(_s5k_x(_SH[0]), s).start()
    h1 = re.search(_s5k_x(_SH[1]), s[h0 + 1:]).start() + h0 + 1
    seg = s[h0:h1]
    m = re.search(_s5k_x("bfa_pdlk(kp?gemm_t2v<0,1,16>:gemm_t2v<0,1>,"), seg)
    assert m, "moe-N s5k: kp launch"
    d, k = 1, m.end()
    while d:
        d += {"(": 1, ")": -1}.get(seg[k], 0)
        k += 1
    assert seg[k] == ";", seg[k - 5:k + 5]
    args = seg[m.end():k - 1]
    seg = (seg[:m.start()] + "if(kp)bfa_pdlk(gemm_t2v_s5<0,1,48>," + args + ",s5p);else bfa_pdlk(gemm_t2v<0,1>," + args + ")" + seg[k:])
    s = s[:h0] + seg + s[h1:]
    return s

# ===== E4 cbns decode port (ops/clean-max/E4/cbn/gen_dlcbns.py --file; moe-C's gen_cbns.py ns + gen_cmbp.py helpers, verbatim): in D1__ext
# and D1K__ext's assembled sources only, combine_big2 runs moe-C's ns form (the token's occupied slots only; bitwise by construction).
# Rewritten in place, so every D1_ / D1K_ combine_big2 launch runs it; M__ext's own copy is unchanged. Each anchor must occur once.
_E4CBN_A = {'T': 'template<bool RSC>\n__global__ void __launch_bounds__(512,2)combine_big2(', 'E': '*reinterpret_cast<uint4*>(out+(size_t)tk*4096+c)=o;\n}\n', 'W': 'asm volatile("griddepcontrol.wait;" ::: "memory");\nconst __nv_bfloat16*yb=ybuf;\n', 'B': 'const __nv_bfloat16*n8=reinterpret_cast<const __nv_bfloat16*>(&nv);\nuint4 yv[8];\n'}
_E4CBN_E = {'BODY': "// ===== moe-C cbns (T-1209): combine_big2's work for exactly the token's NS occupied slots (compacted in slot order) =====\ntemplate <bool RSC, int NS>\n__device__ __forceinline__ void cb2_ns(const int* cs_sl, const float* cs_sw, unsigned splc, const uint4& nv, const __nv_bfloat16* yb,\n                                       const float* wsp, __nv_bfloat16* __restrict__ out, int tk, int c, float (*red)[16], int lane, int warp) {\n  constexpr int A = NS > 0 ? NS : 1;\n  if constexpr (NS == 0) {   // no local slot: today's body sums nothing and stores +0\n    uint4 o;\n    __nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);\n#pragma unroll\n    for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(0.f);\n    *reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;\n  } else {\n    const __nv_bfloat16* n8 = reinterpret_cast<const __nv_bfloat16*>(&nv);\n    int slc[A];\n#pragma unroll\n    for (int j = 0; j < NS; j++) slc[j] = cs_sl[j];\n    uint4 yv[A];\n#pragma unroll\n    for (int j = 0; j < NS; j++) yv[j] = make_uint4(0, 0, 0, 0);\n    if constexpr (RSC) {   // as today: split tiles' FP32 sums from ws, the rest from ybuf, all issued before any is used\n      float4 fa[A], fb[A];\n#pragma unroll\n      for (int j = 0; j < NS; j++) {\n        fa[j] = make_float4(0.f, 0.f, 0.f, 0.f); fb[j] = fa[j];\n        const int fp = (int)((splc >> j) & 1u), bp = fp ? 0 : 1;\n        const size_t row = (size_t)slc[j] * 4096 + c;\n        cmbp_ldf4(fa[j], wsp + row, fp); cmbp_ldf4(fb[j], wsp + row + 4, fp);\n        cmbp_ldu4(yv[j], yb + row, bp);\n      }\n#pragma unroll\n      for (int j = 0; j < NS; j++) {\n        if ((splc >> j) & 1u) {\n          const float4 a = fa[j], b = fb[j];\n          __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y), p1 = __floats2bfloat162_rn(a.z, a.w);\n          __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y), p3 = __floats2bfloat162_rn(b.z, b.w);\n          yv[j] = make_uint4(*reinterpret_cast<uint32_t*>(&p0), *reinterpret_cast<uint32_t*>(&p1), *reinterpret_cast<uint32_t*>(&p2), *reinterpret_cast<uint32_t*>(&p3));\n        }\n      }\n    } else {\n#pragma unroll\n      for (int j = 0; j < NS; j++) cmbp_ldu4(yv[j], yb + (size_t)slc[j] * 4096 + c, 1);\n    }\n    float sq[A];\n#pragma unroll\n    for (int j = 0; j < NS; j++) {\n      sq[j] = 0.f;\n      const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv[j]);\n#pragma unroll\n      for (int i = 0; i < 8; i++) { const float z = __bfloat162float(y8[i]) * __bfloat162float(n8[i]); sq[j] += z * z; }\n    }\n#pragma unroll\n    for (int j = 0; j < NS; j++)\n#pragma unroll\n      for (int m = 16; m; m >>= 1) sq[j] += __shfl_xor_sync(0xffffffffu, sq[j], m);\n    if (lane < NS) {\n      float v = sq[0];\n#pragma unroll\n      for (int j = 1; j < NS; j++) if (lane == j) v = sq[j];\n      red[lane][warp] = v;\n    }\n    __syncthreads();\n    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};\n    float rl = 0.f;   // lane j (< NS) forms slot j's r in red's order, as today's lane k did for slot k\n    if (lane < NS) {\n      float tot = 0.f;\n#pragma unroll\n      for (int w = 0; w < 16; w++) tot += red[lane][w];\n      rl = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * cs_sw[lane];\n    }\n#pragma unroll\n    for (int j = 0; j < NS; j++) {\n      const float r = __shfl_sync(0xffffffffu, rl, j);\n      const __nv_bfloat16* y8 = reinterpret_cast<const __nv_bfloat16*>(&yv[j]);\n#pragma unroll\n      for (int i = 0; i < 8; i++) acc[i] += (__bfloat162float(y8[i]) * __bfloat162float(n8[i])) * r;\n    }\n    uint4 o;\n    __nv_bfloat16* o8 = reinterpret_cast<__nv_bfloat16*>(&o);\n#pragma unroll\n    for (int i = 0; i < 8; i++) o8[i] = __float2bfloat16(acc[i]);\n    *reinterpret_cast<uint4*>(out + (size_t)tk * 4096 + c) = o;\n  }\n}\n", 'PRE': "  __shared__ int cbn_sl[8], cbn_n;   // moe-C cbns: the token's occupied slots in slot order (ids, weights, count)\n  __shared__ float cbn_sw[8];\n  unsigned splc = 0u;   // moe-C cbns: this warp's split-tile bits, compacted the same way\n  {\n    int j = 0;\n#pragma unroll\n    for (int k = 0; k < 8; k++)\n      if (sl[k] >= 0) {\n        if (tid == 0) { cbn_sl[j] = sl[k]; cbn_sw[j] = swv[k]; }\n        splc |= ((spl >> k) & 1u) << j;\n        j++;\n      }\n    if (tid == 0) cbn_n = j;\n  }\n  __syncthreads();\n", 'HELP': '// moe-C cmbp: predicated vector loads: the destination keeps its (zero) value when pred == 0; no select, so no use waits on the load\n__device__ __forceinline__ void cmbp_ldf4(float4& v, const float* p, int pred) {\n  asm volatile("{ .reg .pred q; setp.ne.b32 q, %4, 0; @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%5]; }"\n               : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w) : "r"(pred), "l"(p) : "memory");\n}\n__device__ __forceinline__ void cmbp_ldu4(uint4& v, const __nv_bfloat16* p, int pred) {\n  asm volatile("{ .reg .pred q; setp.ne.b32 q, %4, 0; @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%5]; }"\n               : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "r"(pred), "l"(p) : "memory");\n}\n', 'SW': "switch (cbn_n) {   // moe-C cbns: one warp-uniform dispatch; each body runs exactly the token's occupied slots\n    case 0: cb2_ns<RSC, 0>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 1: cb2_ns<RSC, 1>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 2: cb2_ns<RSC, 2>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 3: cb2_ns<RSC, 3>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 4: cb2_ns<RSC, 4>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 5: cb2_ns<RSC, 5>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 6: cb2_ns<RSC, 6>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    case 7: cb2_ns<RSC, 7>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n    default: cb2_ns<RSC, 8>(cbn_sl, cbn_sw, splc, nv, yb, wsp, out, tk, c, red, lane, warp); break;\n  }\n}\n"}


def _e4cbn_post(src, which):
 A, E = _E4CBN_A, _E4CBN_E
 def rep1(r, x, y):
  assert r.count(x) == 1, ("e4cbn", which, x[:60], r.count(x))
  return r.replace(x, y)
 assert src.count(A["T"]) == 1 and "cmbp_ld" not in src and "cb2_ns" not in src, ("e4cbn: combine_big2 / helpers", which)
 i = src.index(A["T"])
 j = src.index(A["E"], i) + len(A["E"])
 k = src[i:j]
 kn = rep1(k, A["T"], "template<bool RSC>\n__global__ void __launch_bounds__(512,RSC?1:2)combine_big2(")
 kn = rep1(kn, A["W"], E["PRE"] + A["W"])
 b = kn.index(A["B"])
 assert kn.count(A["B"]) == 1
 kn = kn[:b] + E["SW"]
 return (src[:i] + "// ===== E4 cbns decode port: moe-C's cmbp helpers + cb2_ns; combine_big2 runs the token's occupied slots only\n"
         + E["HELP"] + E["BODY"] + kn + src[j:])


import os as _e4cbn_os, tempfile as _e4cbn_tmp
_E4CBN_MAP = _e4cbn_os.path.join(_e4cbn_tmp.gettempdir(), "e4_cbn_sym_v1.map")
_e4cbn_part = "%s.%d" % (_E4CBN_MAP, _e4cbn_os.getpid())
with open(_e4cbn_part, "w") as _e4cbn_f:
 _e4cbn_f.write("{ global: PyInit_*; local: *; };\n")
_e4cbn_os.replace(_e4cbn_part, _E4CBN_MAP)

D1__ext = _bg_load(name="d1_bpw_v1_e3w2_e3v4_rtf4_cmb_rs_e4mut_e4bzqe_g2t_ws_kp_s5k_e3x_e4cbnf", cpp_sources=D1_CPP, cuda_sources=_e4cbn_post(_d1_src(), "d1"), functions=["d1_big"] + (["d1_big3e"] if D1_ER else []),
extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=16", "-DSTAGES=2", "-DIPW=3",
"-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
extra_ldflags=["-lcuda", "-Wl,--version-script=" + _E4CBN_MAP], verbose=False)


def _d1_w2u(w2R):
 E = w2R.shape[0]
 v = w2R.view(E, 16, 2, 64, 8, 576)
 codes = v[..., :512].permute(0, 1, 3, 4, 2, 5).reshape(E, 16, 64, 8, 1024)
 sc = v[..., 512:].reshape(E, 16, 2, 64, 8, 8, 8).permute(0, 1, 3, 4, 5, 2, 6).reshape(E, 16, 64, 8, 128)
 out = torch.cat([codes, sc], -1).contiguous()
 del codes, sc
 back_c = out[..., :1024].reshape(E, 16, 64, 8, 2, 512).permute(0, 1, 4, 2, 3, 5)
 back_s = out[..., 1024:].reshape(E, 16, 64, 8, 8, 2, 8).permute(0, 1, 5, 2, 3, 4, 6).reshape(E, 16, 2, 64, 8, 64)
 assert torch.equal(back_c, v[..., :512]) and torch.equal(back_s, v[..., 512:]), "D1 w2u repack mismatch"
 return out


def D1_prepare(state):
 st = state["moe"]
 if D1_BPW and st.get("fast") and "w2R" in st:
  st["w2U"] = _d1_w2u(st["w2R"])



class M_Weights(TypedDict):
 w13: torch.Tensor
 w13_sf: torch.Tensor
 w13_gs: torch.Tensor
 w2: torch.Tensor
 w2_sf: torch.Tensor
 w2_gs: torch.Tensor
 post_norm_w: torch.Tensor




M_BITPOS = [(6, 7, 8, 15), (3, 4, 5, 12), (0, 1, 2, 9), (13, 10, 11, 14)]


def M__lane_index(device):
 lane = torch.arange(32, device=device)
 g, t = lane // 4, lane % 4
 r = torch.arange(4, device=device)
 h = torch.arange(2, device=device)
 row = g[:, None, None] + 8 * (r[None, :, None] & 1)
 kk = 2 * t[:, None, None] + h[None, None, :] + 8 * (r[None, :, None] >> 1)
 flat = (row * 16 + kk).expand(32, 4, 2)
 pos = (3 - r)[None, :, None] + 4 * h[None, None, :]
 return flat.reshape(-1), pos.expand(32, 4, 2).reshape(32, 8)


def M__pack_tiles(packed, sf, n_tiles):
 E, R, K2 = packed.shape
 K = K2 * 2
 dev = packed.device
 flat, pos = M__lane_index(dev)
 out_w = []
 out_s = []
 for e in range(E):
  p = packed[e]
  codes = torch.stack((p & 0xF, p >> 4), dim=-1).reshape(R, K)
  c = codes.view(n_tiles, 256, 16, 64, 4, 16).permute(1, 3, 0, 4, 2, 5)
  c = c.reshape(256, 64, n_tiles, 4, 256)[..., flat].view(256, 64, n_tiles, 4, 32, 8)
  c = c.permute(0, 1, 2, 4, 3, 5).to(torch.int64)
  words = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
  for j in range(8):
   r, h = j // 2, j % 2
   code = c[..., j]
   for b, p in enumerate(M_BITPOS[r]):
    words |= ((code >> b) & 1) << (p + 16 * h)
  words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32).contiguous().view(torch.uint8).view(256, 64, n_tiles * 512)
  s = sf[e].view(torch.uint8).view(n_tiles, 256, 2, 8, 64, 4).permute(1, 4, 3, 0, 2, 5)
  s = s.reshape(256, 64, n_tiles * 64)
  out_w.append(words)
  out_s.append(s)
 return torch.cat((torch.stack(out_w), torch.stack(out_s)), dim=-1).contiguous()


def M__scales_ok(sf):
 b = sf.view(torch.uint8)
 return bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())



def M__marlin_prepare(weights):
 from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
 from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
 sl = slice(0, M_LOCAL)
 layer = types.SimpleNamespace(
quant_config=types.SimpleNamespace(group_size=16),
moe_runner_config=types.SimpleNamespace(is_gated=True),
intermediate_size_per_partition=weights["w13"].shape[1] // 2,
params_dtype=torch.bfloat16,
w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
)
 prepare_moe_nvfp4_layer_for_marlin(layer)
 device = weights["w13"].device
 expert_map = torch.full((M_N_EXPERTS,), -1, dtype=torch.int32, device=device)
 expert_map[:M_LOCAL] = torch.arange(M_LOCAL, dtype=torch.int32, device=device)
 return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
"w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
"expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
"workspace": marlin_make_workspace(device, max_blocks_per_sm=4)}


def M__marlin_forward(data, bank, norm_w):
 from sgl_kernel.scalar_type import scalar_types
 from sglang.kernels.ops.activation.activation import silu_and_mul
 from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
 from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
fused_post_expert_norm_weighted_sum)
 from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
 x = data["hidden_states"].contiguous()
 num_tokens, size_k = x.shape
 size_n = bank["size_n"]
 gemm1_n = 2 * size_n
 local_ids = bank["expert_map"][data["topk_ids"].to(torch.int32)].contiguous()
 topk_weights = data["topk_weights"].to(torch.float32).contiguous()
 for block_size_m in (8, 16, 32, 48, 64):
  if num_tokens * M_TOP_K / M_LOCAL / block_size_m < 0.9:
   break
 sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, M_N_EXPERTS)
 cache2 = torch.empty((num_tokens * M_TOP_K, size_n), device=x.device, dtype=x.dtype)
 cache13 = torch.empty((num_tokens * M_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
 cache1 = cache13[: num_tokens * M_TOP_K * gemm1_n].view(-1, gemm1_n)
 cache3 = cache13[: num_tokens * M_TOP_K * size_k].view(-1, size_k)
 common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
use_fp32_reduce=True, is_zp_float=False)
 ws = bank["workspace"]
 cache1 = moe_wna16_marlin_gemm(x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
sorted_ids, block_experts, n_padded, topk_weights, top_k=M_TOP_K,
size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
 silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
 y = moe_wna16_marlin_gemm(cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
size_m=num_tokens * M_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, M_TOP_K, size_k)
 return fused_post_expert_norm_weighted_sum(y, topk_weights, norm_weight=norm_w, eps=1e-8, weight_first=True,
slot_expert_ids=local_ids)


def _scl_bank(w, tiles):
 sh = w.shape[:-1]
 codes = w[..., : tiles * 512]
 sc = w[..., tiles * 512:].reshape(*sh, 8, tiles, 2, 4).to(torch.int64)
 word = sc[..., 0] | (sc[..., 1] << 8) | (sc[..., 2] << 16) | (sc[..., 3] << 24)
 def cv(x):
  return ((x & 0x00FF00FF) * 16 + 0x6C006C00) & 0xFFFFFFFF
 sg, s8 = word[..., 0], word[..., 1]
 pairs = torch.stack([cv(sg), cv(sg >> 8), cv(s8), cv(s8 >> 8)], -1)
 b = torch.empty((*sh, 8, tiles, 4, 4), dtype=torch.uint8, device=w.device)
 p = pairs.to(torch.int64)
 for k in range(4):
  b[..., k] = ((p >> (8 * k)) & 0xFF).to(torch.uint8)
 if tiles == 1:
  return torch.cat([codes, b.reshape(*sh, 128)[..., :128]], -1).contiguous()
 return torch.cat([codes, b.reshape(*sh, 256)], -1).contiguous()





DQ4_M = 0x81C081C0
DQ4_P = (6, 7, 8, 15, 22, 23, 24, 31)
_F = 0xFFFFFFFF
def _rotl(w, t): return ((w << t) | (w >> (32 - t))) & _F
def dq4b_regs(w):
 m = DQ4_M
 return (w & m, (w << 3) & _F & m, (w << 6) & _F & m,
(((w << 1) & _F) & 0x80008000) | ((w >> 3) & 0x01800180) | ((w >> 7) & 0x00400040))
def dq4x_regs(w):
 m = DQ4_M
 return (w & m, _rotl(w, 6) & m, _rotl(w, 10) & m, (((w << 4) & _F) ^ (w >> 4)) & m)
def _inverse_table():
 rows = []
 for k in range(4):
  for p in DQ4_P:
   rows.append(sum(1 << i for i in range(32) if (dq4x_regs(1 << i)[k] >> p) & 1))
 a = [[rows[i], 1 << i] for i in range(32)]
 for col in range(32):
  piv = next(r for r in range(col, 32) if (a[r][0] >> col) & 1)
  a[col], a[piv] = a[piv], a[col]
  for r in range(32):
   if r != col and (a[r][0] >> col) & 1:
    a[r][0] ^= a[col][0]; a[r][1] ^= a[col][1]
 return tuple(a[i][1] for i in range(32))
DQ4X_INV = _inverse_table()
def _parity(x):
 for s in (16, 8, 4, 2, 1):
  x = x ^ (x >> s)
 return x & 1
def dq4x_recode(w):
 c = dq4b_regs(w)
 r = 0 * w
 for k in range(4):
  for j, p in enumerate(DQ4_P):
   r = r | (((c[k] >> p) & 1) << (8 * k + j))
 out = 0 * w
 for i in range(32):
  out = out | (_parity(r & DQ4X_INV[i]) << i)
 return out


def _dq4x_bank(bank, tiles):
 nb = tiles * 512
 for e in range(bank.shape[0]):
  cb = bank[e][..., :nb].contiguous()
  w = cb.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
  n = dq4x_recode(w)
  for x, y in zip(dq4b_regs(w), dq4x_regs(n)):
   assert torch.equal(x, y), "dq4x recode mismatch"
  nw = torch.where(n >= 2**31, n - 2**32, n).to(torch.int32).contiguous().view(torch.uint8).view(cb.shape)
  bank[e][..., :nb] = nw
  del w, n, nw, cb
 return bank


def _mdb_pair_w2(w2p):
 E = w2p.shape[0]
 v = w2p.view(E, 128, 2, 64, 576)
 codes = v[..., :512].permute(0, 1, 3, 2, 4).reshape(E, 128, 64, 1024)
 sc = v[..., 512:].reshape(E, 128, 2, 64, 8, 8).permute(0, 1, 3, 4, 2, 5).reshape(E, 128, 64, 128)
 return torch.cat([codes, sc], -1).contiguous()


def _mdb_m1_w2t(w2x):
 E = w2x.shape[0]
 codes = w2x[..., :512].reshape(E, 256, 64, 32, 4, 4)
 sc = w2x[..., 512:576].reshape(E, 256, 64, 8, 2, 4)
 ct = codes.permute(0, 2, 4, 1, 3, 5).reshape(E, 64, 4, 256, 128)
 st = sc.permute(0, 2, 5, 1, 3, 4).reshape(E, 64, 4, 256, 16)
 out = torch.cat([ct, st], -1).reshape(E, 256, 256, 144).contiguous()
 back_c = out[..., :128].reshape(E, 64, 4, 256, 32, 4).permute(0, 3, 1, 4, 2, 5).reshape(E, 256, 64, 512)
 back_s = out[..., 128:].reshape(E, 64, 4, 256, 8, 2).permute(0, 3, 1, 4, 5, 2).reshape(E, 256, 64, 64)
 assert torch.equal(back_c, w2x[..., :512]) and torch.equal(back_s, w2x[..., 512:576]), "m1 w2t repack mismatch"
 return out


def _mdb_m1_w2v(w2t):
 E = w2t.shape[0]
 t = w2t.view(E, 256, 64, 4, 144)
 codes = t[..., :128].reshape(E, 256, 64, 4, 32, 4).permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 64, 512)
 sc = t[..., 128:].reshape(E, 256, 64, 4, 8, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 64, 64)
 out = torch.cat([codes, sc], -1).contiguous()
 bc = out[..., :512].reshape(E, 256, 64, 32, 4, 4).permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 64, 4, 128)
 bs = out[..., 512:].reshape(E, 256, 64, 8, 4, 2).permute(0, 1, 2, 4, 3, 5).reshape(E, 256, 64, 4, 16)
 assert torch.equal(bc, t[..., :128]) and torch.equal(bs, t[..., 128:]), "w2v repack mismatch"
 return out.view(E, 256, 256, 144)


def M_prepare(weights):
 dev = weights["w13"].device
 sl = slice(0, M_LOCAL)
 state = {"norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16).contiguous()}
 state["fast"] = M__scales_ok(weights["w13_sf"][sl]) and M__scales_ok(weights["w2_sf"][sl])
 if state["fast"]:
  state["w1p"] = M__pack_tiles(weights["w13"][sl], weights["w13_sf"][sl], 2)
  state["w2p"] = M__pack_tiles(weights["w2"][sl], weights["w2_sf"][sl], 1)
  state["gs1"] = (weights["w13_gs"][sl].float() * 2.0 ** 30).contiguous()
  state["gs2"] = (weights["w2_gs"][sl].float() * 2.0 ** 30).contiguous()
 state["hbuf"] = torch.zeros((2112, 2 * M_I), dtype=torch.float32, device=dev)
 state["ybuf"] = torch.zeros((2112, M_H), dtype=torch.float32, device=dev)
 state["bar"] = torch.zeros(1, dtype=torch.int32, device=dev)
 state["tok_slot"] = torch.zeros(M_BIG_MAX * M_TOP_K, dtype=torch.int32, device=dev)
 state["segcnt"] = torch.zeros(4096, dtype=torch.int32, device=dev)
 if state["fast"]:
  state["w1L"] = _dq4x_bank(_scl_bank(state["w1p"].view(M_LOCAL, 32, 8, 64, 1152).permute(0, 1, 3, 2, 4), 2), 2)
  state["w2L"] = _dq4x_bank(_scl_bank(state["w2p"].view(M_LOCAL, 32, 8, 64, 576).permute(0, 1, 3, 2, 4), 1), 1)

  state["w1R"] = _dq4x_bank(state["w1p"].view(M_LOCAL, 32, 8, 64, 1152).permute(0, 1, 3, 2, 4).contiguous(), 2)
  state["w2R"] = _dq4x_bank(state["w2p"].view(M_LOCAL, 32, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous(), 1)
  state["w1p"] = _dq4x_bank(state["w1p"], 2)
  state["w2pp"] = _dq4x_bank(_mdb_pair_w2(state["w2p"]), 2)
  state["w2p"] = _dq4x_bank(state["w2p"], 1)
  state["w1u"] = state["w1p"]
  state["w2t"] = _mdb_m1_w2v(_mdb_m1_w2t(state["w2p"]))
  state["ybuf_m1"] = torch.zeros((16, M_H), dtype=torch.float32, device=dev)
  state["bar_m1"] = torch.zeros(1, dtype=torch.int32, device=dev)
  state["ybuf_mf"] = torch.zeros((128, M_H), dtype=torch.float32, device=dev)
  state["bar_mf"] = torch.zeros(1, dtype=torch.int32, device=dev)

  state["w1p"] = state["w1p"].view(M_LOCAL, 16, 16, 64, 1152).permute(0, 1, 3, 2, 4).contiguous()
  state["w2pp"] = state["w2pp"].view(M_LOCAL, 8, 16, 4, 16, 1152).permute(0, 3, 1, 4, 2, 5).contiguous()
  state["w2p"] = state["w2p"].view(M_LOCAL, 16, 16, 64, 576).permute(0, 1, 3, 2, 4).contiguous()
  nb = M_BIG_MAX * M_TOP_K
  state["b_slot_tok"] = torch.zeros(nb, dtype=torch.int32, device=dev)
  state["b_slot_w"] = torch.zeros(nb, dtype=torch.float32, device=dev)
  state["b_tok_slot"] = torch.zeros(nb, dtype=torch.int32, device=dev)
  state["b_meta"] = torch.zeros(1200, dtype=torch.int32, device=dev)
  state["b_inter"] = torch.zeros((nb, M_I), dtype=torch.bfloat16, device=dev)
  state["b_y"] = torch.zeros((nb, M_H), dtype=torch.bfloat16, device=dev)
  state["b_xg"] = torch.zeros((nb, M_H), dtype=torch.bfloat16, device=dev)
  state["b_ws"] = torch.zeros((nb, 2 * M_I), dtype=torch.float32, device=dev)
  state["b_cnt"] = torch.zeros(16384, dtype=torch.int32, device=dev)
 state["marlin"] = M__marlin_prepare(weights)
 torch.cuda.synchronize()
 return state


def M_kernel_fn(data, state):
 x = data["hidden_states"]
 M = x.shape[0]
 cfg = data["config"]
 if not state["fast"] or M > M_BIG_MAX or cfg["local_start"] != 0 or cfg["local_count"] != M_LOCAL:
  return M__marlin_forward(data, state["marlin"], state["norm_w"])
 out = torch.empty((M, M_H), dtype=torch.bfloat16, device=x.device)
 ids = data["topk_ids"].to(torch.int32).contiguous()
 wts = data["topk_weights"].to(torch.float32).contiguous()
 if M == 1 and data.get("prenorm") is not None:
  pew, eps = data["prenorm"]
  if data.get("unpool") is not None:
   wu, uout = data["unpool"]
   if E3RW:
    bzq = data.get("bzq")
    if bzq is not None:
     M__ext.moe_m1_bzq(*bzq)
    try:
     M__ext.moe_m1nuw(x.contiguous(), ids, wts, 0, state["w1u"], state["w2t"], state["gs1"], state["gs2"], state["norm_w"],
state["ybuf_m1"], state["bar_m1"], out, pew, eps, wu, uout, MU1_EARLY, state["e3_rword"], E3RW)
    finally:
     if bzq is not None:
      M__ext.moe_m1_bzq_off()
    if bzq is not None:
     data["bzq_done"] = True
   else:
    M__ext.moe_m1nu(x.contiguous(), ids, wts, 0, state["w1u"], state["w2t"], state["gs1"], state["gs2"], state["norm_w"],
state["ybuf_m1"], state["bar_m1"], out, pew, eps, wu, uout, MU1_EARLY)
   data["unpool_done"] = True
  else:
   M__ext.moe_m1n(x.contiguous(), ids, wts, 0, state["w1u"], state["w2t"], state["gs1"], state["gs2"], state["norm_w"],
state["ybuf_m1"], state["bar_m1"], out, pew, eps)
 elif M == 1:
  M__ext.moe_m1(x.contiguous(), ids, wts, 0, state["w1u"], state["w2t"], state["gs1"], state["gs2"], state["norm_w"],
state["ybuf_m1"], state["bar_m1"], out)
 elif M <= 8:
  M__ext.moe_mf(x.contiguous(), ids, wts, 0, state["w1u"], state["w2t"], state["gs1"], state["gs2"], state["norm_w"],
state["ybuf_mf"], state["bar_mf"], out)
 elif M <= M_SMALL_MAX and M not in (32,):
  M__ext.moe_small(x.contiguous(), ids, wts, 0, state["w1p"], state["w2pp"] if M > 4 else state["w2p"], state["gs1"], state["gs2"],
state["norm_w"], state["hbuf"], state["ybuf"], state["bar"], state["tok_slot"], state["segcnt"], out)
 else:
  M__ext.moe_big2(x.contiguous(), ids, wts, 0, state["w1L"], state["w2L"], state["gs1"], state["gs2"],
state["norm_w"], state["b_slot_tok"], state["b_slot_w"], state["b_tok_slot"], state["b_meta"],
state["b_xg"], state["b_inter"], state["b_y"], out, 0, 0, state["b_ws"], state["b_cnt"])
 return out







D1K_ON = True
D1K_ABS = True
D1K_RTX = 4
D1K_C = (r"""
__device__ __forceinline__ uint32_t sc_pk(uint32_t s,uint32_t sel){return __byte_perm(s,0u,sel)*g_mdbk[0]+0x6C006C00u;}
__device__ __forceinline__ uint32_t kp_ld4(uint32_t a){uint32_t v;asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v): "r"(a): "memory");return v;}
__device__ __forceinline__ uint32_t kp_ld2(uint32_t a){uint16_t v;asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v): "r"(a): "memory");return(uint32_t)v;}
__device__ __forceinline__ void dq4k(uint32_t w,uint32_t p,uint32_t&a0,uint32_t&a1,uint32_t&a2,uint32_t&a3){
const uint32_t M0=0x81C081C0u;
const __nv_bfloat162 s2= *reinterpret_cast<__nv_bfloat162*>(&p);
const __nv_bfloat162 bg=__low2bfloat162(s2),b8=__high2bfloat162(s2);
"""+_d131+r"""#define D1K_SPLIT



__device__ __forceinline__ void rtk2_zero(int dirty,float*__restrict__ wsz,int zb,int nz,int t,int nt){
"""+_d170+r"""__global__ void __launch_bounds__(1024)route_gather_k2(const int*__restrict__ ids,const float*__restrict__ wts,int n,
const int*__restrict__ lsp,int*__restrict__ slot_tok,float*__restrict__ slot_w,
int*__restrict__ tok_slot,BigMeta*__restrict__ meta,const void*__restrict__ xsrc,
int64_t sstride,const float*__restrict__ nw,float eps,__nv_bfloat16*__restrict__ xg,
int p1,int p2,float*__restrict__ wsz,BigMeta*__restrict__ meta1){
static_assert(NE==32,"rtk2: warp = expert, lane = expert");
constexpr int NQ=72;
const int T=n>>3,rows_n=(T+1)/2,nq=(n+31)>>5,G=(int)gridDim.x,b=(int)blockIdx.x;
const int nidle=G-1-rows_n;
const bool zidle=nidle>=16;
const int zb=zidle?b-1-rows_n:b,nz=zidle?nidle:G;
__shared__ uint4 s_o[2][512];
__shared__ unsigned short wcnt[NQ][NE+1];
__shared__ signed char s_e[NQ*32];
__shared__ int cnt[NE],s_cbw[NE];
__shared__ unsigned s_bw[NE];
__shared__ int s_par[4];
__shared__ float nred[2][16];
__shared__ int s_slot[16];
const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int local_start= *lsp;
if(b>=1&&b<=rows_n){
const int rb=b-1;
if(warp<16){
const int c=tid*8,kp_b=(c& ~63)+2*((c&63)>>3);
float wwp[8];
#pragma unroll
for(int u=0;u<4;u++){const float2 q= *reinterpret_cast<const float2*>(nw+kp_b+16*u);wwp[2*u]=q.x;wwp[2*u+1]=q.y;}
float f[2][8],fp[2][8];
#pragma unroll
for(int j=0;j<2;j++){
const int tk=min(2*rb+j,T-1);
const float*rw=reinterpret_cast<const float*>(xsrc)+(size_t)tk*sstride+c;
const float4 x0= *reinterpret_cast<const float4*>(rw),x1= *reinterpret_cast<const float4*>(rw+4);
const float g[8]={x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w};
#pragma unroll
for(int i=0;i<8;i++)f[j][i]=__bfloat162float(__float2bfloat16(g[i]));
const float*rp=reinterpret_cast<const float*>(xsrc)+(size_t)tk*sstride+kp_b;
#pragma unroll
for(int u=0;u<4;u++){
const float2 q= *reinterpret_cast<const float2*>(rp+16*u);
fp[j][2*u]=__bfloat162float(__float2bfloat16(q.x));fp[j][2*u+1]=__bfloat162float(__float2bfloat16(q.y));
}
}
#pragma unroll
for(int j=0;j<2;j++){
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++)sq=rn_fma(f[j][i],f[j][i],sq);
#pragma unroll
for(int m=16;m;m>>=1)sq=rn_add(sq,__shfl_xor_sync(0xffffffffu,sq,m));
if(lane==0)nred[j][warp]=sq;
}
asm volatile("bar.sync 1, 512;" ::: "memory");
#pragma unroll
for(int j=0;j<2;j++){
float tot=0.f;
#pragma unroll
for(int i=0;i<16;i++)tot=rn_add(tot,nred[j][i]);
const float inv=rn_rsqrt(rn_fma(tot,1.f/4096.f,eps));
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++)o8[i]=__float2bfloat16(rn_mul(rn_mul(fp[j][i],inv),wwp[i]));
s_o[j][tid]=o;
}
}else{
const int rw=warp-16;
for(int i=tid-512;i<nq*(NE+1);i+=512)(&wcnt[0][0])[i]=0;
asm volatile("bar.sync 2, 512;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
const int oi=16*rb+rw;
const bool mine=oi<n;
int idv[(NQ+15)/16];
#pragma unroll
for(int k=0;k<(NQ+15)/16;k++){
const int q=rw+16*k,i=32*q+lane;
idv[k]=(q<nq&&i<n)?__ldcg(ids+i): -1;
}
const float owr=(mine&&lane==0)?__ldcg(wts+oi):0.f;
const int rsc2_d=rsc2_dirty_load(meta);
#pragma unroll
for(int k=0;k<(NQ+15)/16;k++){
const int q=rw+16*k;
"""+_d171+r"""if(e>=0&&(mask&((1u<<lane)-1u))==0)wcnt[q][e]=(unsigned short)__popc(mask);
s_e[i]=(signed char)e;
}
if(!zidle)rtk2_zero(rsc2_d,wsz,zb,nz,tid-512,512);
asm volatile("bar.sync 2, 512;" ::: "memory");
#pragma unroll
for(int h=0;h<2;h++){
const int e=rw+16*h;
int sum=0;
for(int q=lane;q<nq;q+=32)sum+=wcnt[q][e];
sum=__reduce_add_sync(0xffffffffu,sum);
if(lane==0)cnt[e]=sum;
}
int oe= -1,opre=0;
if(mine){
const int q=oi>>5,L=oi&31;
oe=s_e[oi];
if(oe>=0){
int sum=0;
for(int qq=lane;qq<q;qq+=32)sum+=wcnt[qq][oe];
opre=__reduce_add_sync(0xffffffffu,sum)+__popc(__ballot_sync(0xffffffffu,s_e[32*q+lane]==oe)&((1u<<L)-1u));
}
}
asm volatile("bar.sync 2, 512;" ::: "memory");
if(mine){
int s= -1;
if(oe>=0)s=opre+__reduce_add_sync(0xffffffffu,lane<oe?cnt[lane]:0);
if(lane==0){
s_slot[rw]=s;
tok_slot[oi]=s;
if(s>=0){slot_tok[s]=oi>>3;slot_w[s]=owr;}
}
}
}
__syncthreads();
{
const int c=(tid&511)*8,h=tid>>9;
if(2*rb+h<T){
const uint4 o=s_o[h][tid&511];
#pragma unroll
for(int k=0;k<8;k++){
const int sl=s_slot[8*h+k];
if(sl>=0)*reinterpret_cast<uint4*>(xg+(size_t)sl*4096+c)=o;
}
}
}
return;
}
if(b!=0){
asm volatile("griddepcontrol.wait;" ::: "memory");
rtk2_zero(rsc2_dirty_load(meta),wsz,zb,nz,tid,1024);
return;
}

if(tid<NE)cnt[tid]=0;
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
{
int idv[(NQ+31)/32];
#pragma unroll
for(int k=0;k<(NQ+31)/32;k++){
const int q=warp+32*k,i=32*q+lane;
idv[k]=(q<nq&&i<n)?__ldcg(ids+i): -1;
}
if(!zidle)rtk2_zero(rsc2_dirty_load(meta),wsz,zb,nz,tid,1024);
#pragma unroll
for(int k=0;k<(NQ+31)/32;k++){
const int q=warp+32*k;
"""+_d171+r"""if(e>=0&&(mask&((1u<<lane)-1u))==0)atomicAdd(&cnt[e],__popc(mask));
}
}
__syncthreads();

const int cl=cnt[lane],nl=(cl+BG_TOK-1)/BG_TOK;
const int ce=__shfl_sync(0xffffffffu,cl,warp),nce=(ce+BG_TOK-1)/BG_TOK;
const bool bef=(cl>ce)||(cl==ce&&lane<warp);
const int cbw=__reduce_add_sync(0xffffffffu,bef?nl:0);
const unsigned bw=__ballot_sync(0xffffffffu,bef);
const int totc=__reduce_add_sync(0xffffffffu,nl);
const bool anyh=__any_sync(0xffffffffu,nl>1);
if(lane==0){s_cbw[warp]=cbw;s_bw[warp]=bw;}
__syncthreads();
if(warp==0&&anyh){
int lim=totc;
{const int TT=totc*32,q=TT/p1,r=TT-q*p1;if(r!=0&&2*r<=p1)lim=min(lim,q*p1/32);}
{const int TT=totc*16,q=TT/p2,r=TT-q*p2;if(r!=0&&2*r<=p2)lim=min(lim,q*p2/16);}
unsigned am=0u;
int totc1=totc,L1=lim;
if(meta1!=nullptr){
const int cbl=s_cbw[lane];
const unsigned bwl=s_bw[lane];
const bool cand=(nl&1)&&nl>=3&&cl-(nl-3)*BG_TOK<=D1K_WT;
am=__ballot_sync(0xffffffffu,cand&&cbl+nl-1<=lim);
totc1=totc-__popc(am);
if(am){
L1=totc1;
{const int TT=totc1*32,q=TT/p1,r=TT-q*p1;if(r!=0&&2*r<=p1)L1=min(L1,q*p1/32);}
if(__any_sync(0xffffffffu,((am>>lane)&1u)&&cbl-__popc(am&bwl)+nl-1>L1)){am=0u;totc1=totc;L1=lim;}
}
}
if(lane==0){s_par[0]=lim;s_par[1]=(int)am;s_par[2]=totc1;s_par[3]=L1;}
}
__syncthreads();
if(anyh){
const int lim=s_par[0];
"""+_d126+r"""if(meta1!=nullptr){
const unsigned am=(unsigned)s_par[1];
const int L1=s_par[3],abw=(int)((am>>warp)&1u),nce1=nce-abw,cbw1=cbw-__popc(am&bw);
for(int k=lane;k<nce1;k+=32){
const int kp=k& ~1;
const bool hp=kp+1<nce1&&cbw1+kp+2<=L1;
meta1->chunk_e[cbw1+k]=warp;
meta1->chunk_tok0[cbw1+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)|((abw&&kp==nce1-2)?(1<<18):0)):k*BG_TOK;
}
if(warp==0&&lane==0)meta1->nchunks=s_par[2];
}
}else if(lane<nce){
meta->chunk_e[cbw]=warp;meta->chunk_tok0[cbw]=0;
if(meta1!=nullptr){meta1->chunk_e[cbw]=warp;meta1->chunk_tok0[cbw]=0;}
}
{


int c1=cbw,n1=nce,ab=0,L1=0;
if(anyh){
L1=s_par[0];
if(meta1!=nullptr){const unsigned am=(unsigned)s_par[1];ab=(int)((am>>warp)&1u);c1=cbw-__popc(am&bw);n1=nce-ab;L1=s_par[3];}
}
for(int k=lane;k<nce;k+=32){
int f,l;
if(ab&&k>=n1-1){f=c1+n1-2;l=c1+n1-1;}
else{
const int kp=k& ~1;
const bool hp=anyh&&kp+1<n1&&c1+kp+2<=L1;
f=hp?c1+kp:c1+k;l=hp?c1+kp+1:c1+k;
}
meta->chunk_tok0[256+cbw+k]=f|(l<<16);
}
if(tid==0)meta->chunk_tok0[511]=(anyh&&meta1!=nullptr)?s_par[2]:totc;
if(tid<512)g_g1done[tid]=0;
}
const int offw=__reduce_add_sync(0xffffffffu,lane<warp?cl:0);
if(lane==0){
meta->off[warp]=offw;meta->cnt[warp]=ce;
if(meta1!=nullptr){meta1->off[warp]=offw;meta1->cnt[warp]=ce;}
}
if(warp==0){
const int tot=__reduce_add_sync(0xffffffffu,cl);
if(lane==0){
meta->off[NE]=tot;meta->nchunks=totc;
if(meta1!=nullptr){meta1->off[NE]=tot;if(!anyh)meta1->nchunks=totc;}
}
}
}
void d1k_big_impl(torch::Tensor xsrc,int64_t sstride,int64_t f32,torch::Tensor nrm,double eps,torch::Tensor ids,torch::Tensor wts,
torch::Tensor lsp,int64_t M,torch::Tensor w1K,torch::Tensor w2K,torch::Tensor gs1,torch::Tensor gs2,
torch::Tensor nw,torch::Tensor slot_tok,torch::Tensor slot_w,torch::Tensor tok_slot,torch::Tensor meta,
torch::Tensor xg,torch::Tensor inter,torch::Tensor ybf,torch::Tensor out,torch::Tensor ws,torch::Tensor cnt,
torch::Tensor meta1){
TORCH_CHECK(M>32,"d1k_big: M > 32 only");
auto stream=at::cuda::getCurrentCUDAStream();
static int sms=0;
const int st1=NST1*KPS*D1K_STG+1024,st2=NST2*KPS*(10240+BG_TOK*BG_XROW)+1024;
if(!sms){
cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
cudaFuncSetAttribute(gemm_t2v<1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,2*st1);
cudaFuncSetAttribute(gemm_t2vg<1,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(gemm_t2vg<1,1,0,1>,cudaFuncAttributeMaxDynamicSharedMemorySize,3*(st2-1024)+1024);
cudaFuncSetAttribute(combine_big2<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,120*1024);
}
const int n=ids.numel(),nslots=xg.size(0);
XMaps m1,m2x;
make_xmaps(m1,xg.data_ptr(),nslots);
make_xmaps3(m2x,inter.data_ptr(),nslots);
BigMeta*bm=reinterpret_cast<BigMeta*>(meta.data_ptr<int>());
BigMeta*bm1=meta1.numel()?reinterpret_cast<BigMeta*>(meta1.data_ptr<int>()):nullptr;
auto rg=f32==1?route_gather_n<true> :route_gather_n<false>;
const bool g2g=f32==1&&(n>>3)<=2*(sms-1);
"""+_d128+r"""const bool rtk=f32==1&&(n>>3)<=2*(sms-1);
auto kfn=rtk?route_gather_k2:rg;
if(rtk&&true){
static int pad=0;
if(!pad){
cudaDeviceGetAttribute(&pad,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);
cudaFuncAttributes fa;
cudaFuncGetAttributes(&fa,(const void*)route_gather_k2);
pad-=(int)fa.sharedSizeBytes;
cudaFuncSetAttribute(route_gather_k2,cudaFuncAttributeMaxDynamicSharedMemorySize,pad);
}
cfg.dynamicSmemBytes=pad;
}
cudaError_t e=cudaLaunchKernelEx(&cfg,kfn,(const int*)ids.data_ptr<int>(),(const float*)wts.data_ptr<float>(),n,
(const int*)lsp.data_ptr<int>(),slot_tok.data_ptr<int>(),slot_w.data_ptr<float>(),tok_slot.data_ptr<int>(),bm,
(const void*)xsrc.data_ptr(),(int64_t)sstride,(const float*)nrm.data_ptr<float>(),(float)eps,
reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),(int)(2*sms),(int)(RGN_G2*sms),ws.data_ptr<float>(),bm1);
TORCH_CHECK(e==cudaSuccess,"d1k route_gather_n / k2: ",cudaGetErrorString(e));
}
bfa_pdlk(gemm_t2v<1,1>,sms,896,2*st1,stream,w1K.data_ptr<uint8_t>(),m1,bm1?bm1:bm,gs1.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),ws.data_ptr<float>()+(g2g?(9<<20):0),cnt.data_ptr<int>());

bfa_pdlk(g2g?gemm_t2vg<1,1,0,1> :gemm_t2vg<1,1>,sms,896,3*(st2-1024)+1024,stream,w2K.data_ptr<uint8_t>(),m2x,bm,
gs2.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(ybf.data_ptr()),ws.data_ptr<float>(),cnt.data_ptr<int>()+RGN_COFF);
bfa_pdlk(combine_big2<false>,(int)M,512,M<=132?120*1024:0,stream,reinterpret_cast<const __nv_bfloat16*>(ybf.data_ptr()),
tok_slot.data_ptr<int>(),slot_w.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),ws.data_ptr<float>(),(const BigMeta*)bm,(int)(RGN_G2*sms));
}

__device__ __forceinline__ float rx_add(float a,float b){float r;asm("add.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rx_sub(float a,float b){float r;asm("sub.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rx_mul(float a,float b){float r;asm("mul.rn.f32 %0,%1,%2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rx_ex2(float x){float r;asm("ex2.approx.f32 %0, %1;" : "=f"(r): "f"(x));return r;}
__device__ __forceinline__ float rx_div(float a,float b){float r;asm("div.full.f32 %0, %1, %2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float rx_sigmoid(float x){return rx_div(1.0f,rx_add(rx_ex2(rx_mul(rx_sub(0.0f,x),1.4426950408889634f)),1.0f));}
template<int WPC>
__global__ void __launch_bounds__(32*WPC)d1k_routing(const float*__restrict__ g,int64_t sg,int hi_off,int lo_off,
const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,int T,float mult,float scale,float deps){
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int lane=threadIdx.x&31;
const int token=blockIdx.x*WPC+(int)(threadIdx.x>>5);
if(token>=T)return;
const float*hrow=g+(int64_t)token*sg+hi_off;
const float*lrow=g+(int64_t)token*sg+lo_off;
float score[8];
unsigned uk[8];
int sl[8];
#pragma unroll
for(int v=0;v<2;++v){
const float4 h= *reinterpret_cast<const float4*>(hrow+lane*8+v*4),l= *reinterpret_cast<const float4*>(lrow+lane*8+v*4);
score[v*4+0]=rx_add(h.x,l.x);score[v*4+1]=rx_add(h.y,l.y);
score[v*4+2]=rx_add(h.z,l.z);score[v*4+3]=rx_add(h.w,l.w);
}
#pragma unroll
for(int s=0;s<8;++s)score[s]=rx_sigmoid(rx_mul(score[s],mult));
#pragma unroll
for(int v=0;v<2;++v){
const float4 b= *reinterpret_cast<const float4*>(bias+lane*8+v*4);
const float bb[4]={b.x,b.y,b.z,b.w};
#pragma unroll
for(int j=0;j<4;++j){
const float key=rx_add(bb[j],score[v*4+j]);
const unsigned u=__float_as_uint(key==0.f?0.f:key);
uk[v*4+j]=(u&0x80000000u)? ~u:(u|0x80000000u);
sl[v*4+j]=v*4+j;
}
}
#define RX2_CS(i, j) { const bool sw = uk[j] > uk[i] || (uk[j] == uk[i] && sl[j] < sl[i]); \
    const unsigned ua = sw ? uk[j] : uk[i], ub = sw ? uk[i] : uk[j]; const int sa = sw ? sl[j] : sl[i], sb = sw ? sl[i] : sl[j]; \
    uk[i] = ua; uk[j] = ub; sl[i] = sa; sl[j] = sb; }
RX2_CS(0,1)RX2_CS(2,3)RX2_CS(4,5)RX2_CS(6,7)
RX2_CS(0,2)RX2_CS(1,3)RX2_CS(4,6)RX2_CS(5,7)
RX2_CS(1,2)RX2_CS(5,6)
RX2_CS(0,4)RX2_CS(1,5)RX2_CS(2,6)RX2_CS(3,7)
RX2_CS(2,4)RX2_CS(3,5)
RX2_CS(1,2)RX2_CS(3,4)RX2_CS(5,6)
#undef RX2_CS
float score_sum=0.0f,out_score=0.0f;
int out_id=0;
#pragma unroll
for(int k=0;k<8;++k){
const int hsl=sl[0];
float hs=score[0];
#pragma unroll
for(int q=1;q<8;++q)hs=hsl==q?score[q]:hs;
const unsigned round_max=__reduce_max_sync(0xffffffffu,uk[0]);
const int owner=__ffs(__ballot_sync(0xffffffffu,uk[0]==round_max))-1;
const int winner=owner*8+__shfl_sync(0xffffffffu,hsl,owner);
const float selected=__shfl_sync(0xffffffffu,hs,owner);
const bool pop=lane==owner;
#pragma unroll
for(int s=0;s+1<8;++s)
if(s+k<=6){uk[s]=pop?uk[s+1]:uk[s];sl[s]=pop?sl[s+1]:sl[s];}
score_sum=rx_add(score_sum,selected);
if(lane==k){out_id=winner;out_score=selected;}
}
score_sum=rx_add(score_sum,deps);
const float inv=rx_div(scale,score_sum);
if(lane<8){ti[token*8+lane]=out_id;tw[token*8+lane]=rx_mul(out_score,inv);}
}
std::vector<torch::Tensor>d1k_routing_impl(torch::Tensor g,int64_t hi_off,int64_t lo_off,torch::Tensor bias,double mult,double scale,
double deps,int64_t wpc){
const int T=g.size(0);
auto tw=torch::empty({T,8},g.options());
auto ti=torch::empty({T,8},g.options().dtype(torch::kInt32));
auto st=at::cuda::getCurrentCUDAStream();
if(wpc==8)
d1k_routing<8><<<(T+7)/8,256,0,st>>>(g.data_ptr<float>(),g.stride(0),(int)hi_off,(int)lo_off,bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps);
else
d1k_routing<4><<<(T+3)/4,128,0,st>>>(g.data_ptr<float>(),g.stride(0),(int)hi_off,(int)lo_off,bias.data_ptr<float>(),
tw.data_ptr<float>(),ti.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps);
return{tw,ti};
}
""")
D1K_A = ("torch::Tensor xsrc, int64_t sstride, int64_t f32, torch::Tensor nrm, double eps, torch::Tensor ids, torch::Tensor wts, torch::Tensor "
"lsp, int64_t M, torch::Tensor w1K, torch::Tensor w2K, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor nw, torch::Tensor slot_tok, "
"torch::Tensor slot_w, torch::Tensor tok_slot, torch::Tensor meta, torch::Tensor xg, torch::Tensor inter, torch::Tensor ybf, "
"torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, torch::Tensor meta1")
D1K_N = "xsrc,sstride,f32,nrm,eps,ids,wts,lsp,M,w1K,w2K,gs1,gs2,nw,slot_tok,slot_w,tok_slot,meta,xg,inter,ybf,out,ws,cnt,meta1"
D1K_E = [
("void t2_consume(", "void g2v_producer(",
"const uint32_t t3_so=g2m_wb+(uint32_t)(DUAL?512+g*(RAW?8:16):SC_OFF+g*(TILES*(RAW?8:16)));",
"const uint32_t t3_so=g2m_wb+(uint32_t)(DUAL?512+g*(RAW?8:16):SC_OFF+g*(TILES*(RAW?8:16)));\n"
"const uint32_t t3_sok=g2m_wb+(uint32_t)(DUAL?512+g*8+t*2:SC_OFF+g*16+t*4);", 2),
("void t2_consume(", "void g2v_producer(",
"const uint2 rs=t3_ld8(sb+t3_so+(uint32_t)(A*UNIT));ugA=sc_lo(rs.x);vgA=sc_hi(rs.x);u8A=sc_lo(rs.y);v8A=sc_hi(rs.y);",
"ugA=sc_pk(kp_ld2(sb+t3_sok+(uint32_t)(A*UNIT)),0x4140u);vgA=u8A=v8A=ugA;", 2),
("void t2_consume(", "void t2_hot(",
"uint32_t ug[TILES],vg[TILES],u8[TILES],v8[TILES];\n#pragma unroll\nfor(int A=0;A<TILES;A++){w[A]=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));"
"if constexpr(RAW){const uint2 rs=t3_ld8(sb+t3_so+(uint32_t)(DUAL?A*UNIT:A*8));ug[A]=sc_lo(rs.x);vg[A]=sc_hi(rs.x);u8[A]=sc_lo(rs.y);v8[A]=sc_hi(rs.y);",
"uint32_t ug[TILES],vg[TILES],u8[TILES],v8[TILES];\nuint32_t kpw=0;\nif constexpr(RAW&&!DUAL)kpw=kp_ld4(sb+t3_sok);\n#pragma unroll\n"
"for(int A=0;A<TILES;A++){w[A]=t3_ld16(sb+t3_wo+(uint32_t)(A*CODE_STRIDE));if constexpr(RAW){if constexpr(DUAL)ug[A]=sc_pk(kp_ld2(sb+t3_sok+"
"(uint32_t)(A*UNIT)),0x4140u);else ug[A]=A?sc_hi(kpw):sc_lo(kpw);vg[A]=u8[A]=v8[A]=ug[A];", 1),
("void t2_hot(", "void g2v_producer(",
"const uint32_t t3_wo=(uint32_t)(slot*ITEM+coff),t3_so=(uint32_t)(slot*ITEM+soff);",
"const uint32_t t3_wo=(uint32_t)(slot*ITEM+coff),t3_so=(uint32_t)(slot*ITEM+soff);\n"
"const uint32_t t3_sok=(uint32_t)(slot*ITEM+(DUAL?A*UNIT+512+g*8+t*2:1024+g*16+t*4));\nconst uint32_t kp_sel=DUAL?0x4140u:(A?0x4341u:0x4240u);", 2),
("void t2_hot(", "void g2v_producer(",
"const uint2 rs=t3_ld8(sb+t3_so);sc.x=sc_lo(rs.x);sc.y=sc_hi(rs.x);sc.z=sc_lo(rs.y);sc.w=sc_hi(rs.y);",
"sc.x=sc_pk(DUAL?kp_ld2(sb+t3_sok):kp_ld4(sb+t3_sok),kp_sel);sc.y=sc.z=sc.w=sc.x;", 2),
]
D1K_DQ = (r"dq4xs\s*\(\s*(\w+)\s*,\s*\(\s*ks\s*&\s*1\s*\)\s*\?\s*[^:;]*?:\s*([\w.\[\]]+)\s*,\s*\(\s*ks\s*&\s*1\s*\)\s*\?\s*[^:;]*?:\s*[\w.\[\]]+\s*,"
r"\s*ks\s*>>\s*1\s*,([^;]*?)\)\s*;")
D1K_R = [
("const float ww[8]={w0v.x,w0v.y,w0v.z,w0v.w,w1v.x,w1v.y,w1v.z,w1v.w};",
"const float ww[8]={w0v.x,w0v.y,w0v.z,w0v.w,w1v.x,w1v.y,w1v.z,w1v.w};\nconst int kp_b=(c&~63)+2*((c&63)>>3);float wwp[8];\n"
"for(int u=0;u<4;u++){const float2 q=*reinterpret_cast<const float2*>(nw+kp_b+16*u);wwp[2*u]=q.x;wwp[2*u+1]=q.y;}"),
("float sq=0.f;",
"float fp[8];\nif constexpr(F32){const float*rp=reinterpret_cast<const float*>(xsrc)+(size_t)tk*sstride+kp_b;\n"
"for(int u=0;u<4;u++){const float2 q=*reinterpret_cast<const float2*>(rp+16*u);fp[2*u]=__bfloat162float(__float2bfloat16(q.x));"
"fp[2*u+1]=__bfloat162float(__float2bfloat16(q.y));}}\nelse{const uint32_t*rp=reinterpret_cast<const uint32_t*>(reinterpret_cast<"
"const __nv_bfloat16*>(xsrc)+(size_t)tk*sstride+kp_b);\nfor(int u=0;u<4;u++){const uint32_t q=rp[8*u];const __nv_bfloat162 h=*"
"reinterpret_cast<const __nv_bfloat162*>(&q);fp[2*u]=__low2float(h);fp[2*u+1]=__high2float(h);}}\nfloat sq=0.f;"),
("for(int i=0;i<8;i++)o8[i]=__float2bfloat16(rn_mul(rn_mul(f[i],inv),ww[i]));",
"for(int i=0;i<8;i++)o8[i]=__float2bfloat16(rn_mul(rn_mul(fp[i],inv),wwp[i]));"),
]

D1K_WN = 11
D1K_SPLIT = True
D1K_W = [
("void t2_hot(", "bool t2_item(", "float d[4*NJ];", "float d[4*NJ];constexpr int XS=2*NJ<16?16:2*NJ;", 1),
("void t2_hot(", "bool t2_item(", "xch[((warp&3)*16+2*j+rr)*32+lane]", "xch[((warp&3)*XS+2*j+rr)*32+lane]", 1),
("void t2_hot(", "bool t2_item(", "xch[(warp*16+2*j+rr)*32+lane]", "xch[(warp*XS+2*j+rr)*32+lane]", 1),
("void gemm_t2_body(", "gemm_t2(const uint8_t*", "constexpr int STAGE=XOFF+BG_TOK*BG_XROW;",
"constexpr int STAGE=(TILES==2&&!DUAL)?D1K_STG:XOFF+BG_TOK*BG_XROW;", 1),
("void gemm_t2_body(", "gemm_t2(const uint8_t*", "static_assert(XOFF_H+2*BG_TOK*BG_XROW<=STAGE,\"hot stage\");",
"static_assert(XOFF_H+2*BG_TOK*BG_XROW<=STAGE,\"hot stage\");static_assert(DUAL||TILES!=2||XOFF_H+D1K_WT*BG_XROW<=STAGE,\"d1k wide stage\");", 1),
("void gemm_t2_body(", "gemm_t2(const uint8_t*", "const int h=(tok0>>16)-1,t0=tok0&0xFFFF;const int hj=(min(2*BG_TOK,(q0?q_cnt:meta->cnt[e])-t0)+7)>>3;",
"const int h=((tok0>>16)&3)-1,t0=tok0&0xFFFF;const int hj=(min(((tok0>>18)&1)?D1K_WT:2*BG_TOK,(q0?q_cnt:meta->cnt[e])-t0)+7)>>3;", 1),
("void gemm_t2_body(", "gemm_t2(const uint8_t*", 't2_hot<DUAL,8,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,(tok0>>16)-1,meta->off[e]+t0,min(2*BG_TOK,meta->cnt[e]-t0),out,xch,rhb);', 'if constexpr(!DUAL&&RAW==1&&!NAT){if((tok0>>18)&1){const int wn=min(D1K_WT,meta->cnt[e]-t0);if(wn<=80)t2_hot<DUAL,10,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,((tok0>>16)&3)-1,meta->off[e]+t0,wn,out,xch,rhb);else t2_hot<DUAL,11,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,((tok0>>16)&3)-1,meta->off[e]+t0,wn,out,xch,rhb);}else t2_hot<DUAL,8,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,((tok0>>16)&3)-1,meta->off[e]+t0,min(2*BG_TOK,meta->cnt[e]-t0),out,xch,rhb);}else t2_hot<DUAL,8,NST,RAW,TB,HB>(smem,STAGE,XOFF_H,full,empty,cst,cph,gscale[e],ug,(tok0>>16)-1,meta->off[e]+t0,min(2*BG_TOK,meta->cnt[e]-t0),out,xch,rhb);', 1),
("gemm_t2v(const uint8_t*", "void t2_consume_v(", "constexpr int STAGE=(BG_UNITS*ITEM+1023)/1024*1024+BG_TOK*BG_XROW;", "constexpr int STAGE=D1K_STG;", 2),
("gemm_t2v(const uint8_t*", "void t2_consume_v(", "__shared__ __align__(16) uint32_t vxch[2][HOT?4*16*32:4];",
"__shared__ __align__(16) uint32_t vxch[2][HOT?4*(2*D1K_WN)*32:4];", 1),
("route_gather_n(const int*", "static inline void bfa_pdlk", "int p1,int p2,float*__restrict__ wsz){",
"int p1,int p2,float*__restrict__ wsz,BigMeta*__restrict__ meta1){", 1),
("route_gather_n(const int*", "static inline void bfa_pdlk",
"for(int k=lane;k<nce;k+=32){const int kp=k&~1;const bool hp=kp+1<nce&&cbw+kp+2<=lim;meta->chunk_e[cbw+k]=warp;meta->chunk_tok0[cbw+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)):k*BG_TOK;}",
"for(int k=lane;k<nce;k+=32){const int kp=k&~1;const bool hp=kp+1<nce&&cbw+kp+2<=lim;meta->chunk_e[cbw+k]=warp;meta->chunk_tok0[cbw+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)):k*BG_TOK;}"
+ 'if(meta1!=nullptr){const bool cand=(nl&1)&&nl>=3&&cl-(nl-3)*BG_TOK<=D1K_WT;const unsigned cm=__ballot_sync(0xffffffffu,cand);unsigned am=0u;for(unsigned m=cm;m;m&=m-1){const int j=__ffs(m)-1;const int cj=__shfl_sync(0xffffffffu,cl,j),nj=__shfl_sync(0xffffffffu,nl,j);const int bj=__reduce_add_sync(0xffffffffu,(cl>cj||(cl==cj&&lane<j))?nl:0);if(bj+nj-1<=lim)am|=1u<<j;}int totc1=totc-__popc(am),L1=lim;if(am){L1=totc1;{const int T=totc1*32,q=T/p1,r=T-q*p1;if(r!=0&&2*r<=p1)L1=min(L1,q*p1/32);}bool ok=true;for(unsigned m=am;m;m&=m-1){const int j=__ffs(m)-1;const int cj=__shfl_sync(0xffffffffu,cl,j),nj=__shfl_sync(0xffffffffu,nl,j);const unsigned bm=__ballot_sync(0xffffffffu,cl>cj||(cl==cj&&lane<j));const int bj1=__reduce_add_sync(0xffffffffu,((bm>>lane)&1)?nl:0)-__popc(am&bm);ok=ok&&bj1+nj-1<=L1;}if(!ok){am=0u;totc1=totc;L1=lim;}}const unsigned bw=__ballot_sync(0xffffffffu,cl>ce||(cl==ce&&lane<warp));const int abw=(am>>warp)&1,nce1=nce-abw,cbw1=cbw-__popc(am&bw);for(int k=lane;k<nce1;k+=32){const int kp=k&~1;const bool hp=kp+1<nce1&&cbw1+kp+2<=L1;meta1->chunk_e[cbw1+k]=warp;meta1->chunk_tok0[cbw1+k]=hp?((kp*BG_TOK)|((1+(k&1))<<16)|((abw&&kp==nce1-2)?(1<<18):0)):k*BG_TOK;}if(warp==0&&lane==0)meta1->nchunks=totc1;}', 1),
("route_gather_n(const int*", "static inline void bfa_pdlk", "}else if(lane<nce){meta->chunk_e[cbw]=warp;meta->chunk_tok0[cbw]=0;}",
"}else if(lane<nce){meta->chunk_e[cbw]=warp;meta->chunk_tok0[cbw]=0;if(meta1!=nullptr){meta1->chunk_e[cbw]=warp;meta1->chunk_tok0[cbw]=0;}}", 1),
("route_gather_n(const int*", "static inline void bfa_pdlk", "if(lane==0){meta->off[warp]=offw;meta->cnt[warp]=ce;}",
"if(lane==0){meta->off[warp]=offw;meta->cnt[warp]=ce;if(meta1!=nullptr){meta1->off[warp]=offw;meta1->cnt[warp]=ce;}}", 1),
("route_gather_n(const int*", "static inline void bfa_pdlk",
"if(warp==0){const int tot=__reduce_add_sync(0xffffffffu,cl),totc0=__reduce_add_sync(0xffffffffu,nl);if(lane==0){meta->off[NE]=tot;meta->nchunks=totc0;}}",
"if(warp==0){const int tot=__reduce_add_sync(0xffffffffu,cl),totc0=__reduce_add_sync(0xffffffffu,nl);const bool anyh=__any_sync(0xffffffffu,nl>1);"
"if(lane==0){meta->off[NE]=tot;meta->nchunks=totc0;if(meta1!=nullptr){meta1->off[NE]=tot;if(!anyh)meta1->nchunks=totc0;}}}", 1),
("bool t2_item_v(", "g2p_ldcg(const int*", "int ti,p,n;if(b<x*(s+1)){ti=b/(s+1);p=b-ti*(s+1);n=s+1;}",
"int ti,p,n;if(s==1&&x>0){const int wsn=r-x;if(b<wsn){ti=b;p=0;n=1;}else{const int bb=b-wsn;ti=wsn+bb/2;p=bb-(ti-wsn)*2;n=2;if(ti>=r)return false;}}else if(b<x*(s+1)){ti=b/(s+1);p=b-ti*(s+1);n=s+1;}", 1),
]
def _d1k_wg():
 u = "_" * 2
 return (u + "device" + u + " " + u + "forceinline" + u + " void wgrs_n80(float*d,const uint32_t*a,uint64_t db){asm volatile(\"{ .reg .pred p; "
"setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {" + ",".join("%" + str(i) for i in range(40))
+ "}, {%40,%41,%42,%43}, %44, p, 1, 1, 0; }\":" + ",".join('"+f"(d[' + str(i) + '])' for i in range(40))
+ ':"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db));}\n')


D1K_WG_CALL = "wgrs_n80(d,a,db);else if constexpr(NJ==11){wgrs_n64(d,a,db);wgrs_n24(d+32,a,db+512);}"

D1K_W1 = [
("struct XMaps{CUtensorMap m[8];};", "struct XMaps{CUtensorMap m[D1K_WN];};", 1),
("for(int j=0;j<8;j++){cuuint64_t dims[2]={4096,(cuuint64_t)rows};", "for(int j=0;j<D1K_WN;j++){cuuint64_t dims[2]={4096,(cuuint64_t)rows};", 1),
("template<int NJ>__device__ __forceinline__ void wg_mma(float*d,const uint32_t*a,uint64_t db){",
_d1k_wg() + "template<int NJ>__device__ __forceinline__ void wg_mma(float*d,const uint32_t*a,uint64_t db){", 1),
("else if constexpr(NJ==7)wgrs_n56(d,a,db);", "else if constexpr(NJ==7)wgrs_n56(d,a,db);else if constexpr(NJ==10)" + D1K_WG_CALL, 1),
("reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),(int)(2*sms),(int)(RGN_G2*sms),ws.data_ptr<float>());",
"reinterpret_cast<__nv_bfloat16*>(xg.data_ptr()),(int)(2*sms),(int)(RGN_G2*sms),ws.data_ptr<float>(),(BigMeta*)nullptr);", 1),
]


def _d1k_x(s):
 import re as _re
 t = _re.findall(r"[\w.]+|\S", _re.sub(r"//[^\n]*", "", s))
 return "".join(((r"(?:\s|//[^\n]*)+" if _re.match(r"\w", t[i - 1][-1]) and _re.match(r"\w", w[0]) else r"(?:\s|//[^\n]*)*") if i else "")
+ _re.escape(w) for i, w in enumerate(t))


def _d1k_patch(b):
 import re as _re
 def seg(b, a, z):
  i = _re.search(_d1k_x(a), b).start()
  return i, _re.search(_d1k_x(z), b[i + 1:]).start() + i + 1
 hdr = D1K_C.split("#define D1K_SPLIT")[0]
 b, k = _re.subn(_d1k_x("uint32_t sc_hi(uint32_t s){return __byte_perm(s,0u,0x4341)*g_mdbk[0]+0x6C006C00u;}"), lambda m: m.group(0) + "\n" + hdr, b, count=1)
 assert k == 1, "d1k: sc_hi"
 for a, z, old, new, n in D1K_E:
  i, j = seg(b, a, z)
  s, k = _re.subn(_d1k_x(old), lambda m: new, b[i:j])
  assert k == n, ("d1k edit", old[:50], k, n)
  b = b[:i] + s + b[j:]
 i, j = seg(b, "void t2_consume(", "void g2v_producer(")
 s, k = _re.subn(D1K_DQ, lambda m: "if constexpr(RAW)dq4k(" + m.group(1) + "," + m.group(2) + "," + m.group(3) + ");else " + m.group(0), b[i:j])
 assert k == 8, ("d1k dq4k", k)
 b = b[:i] + s + b[j:]
 i, j = seg(b, "route_gather_n(const int*", "static inline void bfa_pdlk")
 s = b[i:j]
 for old, new in D1K_R:
  s, k = _re.subn(_d1k_x(old), lambda m: new, s)
  assert k == 1, ("d1k route", old[:40], k)
 b = b[:i] + s + b[j:]
 for a, z, old, new, n in D1K_W:
  i, j = seg(b, a, z)
  s, k = _re.subn(_d1k_x(old), lambda m: new, b[i:j])
  assert k == n, ("d1k kpa edit", old[:50], k, n)
  b = b[:i] + s + b[j:]
 for old, new, n in D1K_W1:
  b, k = _re.subn(_d1k_x(old), lambda m: new, b)
  assert k == n, ("d1k kpa src", old[:50], k, n)
 return b


def _d1k_src():
 import re as _re
 body = M_CUDA_SRC + "#define RGN_G2 3\n#define RGN_COFF 8192\n#define T2_HOT 1\n" + RGN_SRC
 incs = []
 for m in _re.finditer(r"^[ \t]*#[ \t]*include[^\n]*$", body, _re.M):
  if m.group(0).strip() not in incs:
   incs.append(m.group(0).strip())
 body = _re.sub(r"^[ \t]*#[ \t]*include[^\n]*$", "", body, flags=_re.M)
 return ("\n".join(incs) + "\n#define D1K_STG 16384\n#define D1K_WT 88\n#define D1K_WN 11\n#define D1K_G2G 1\nnamespace d1kp {\n" + _d1k_patch(body) + D1K_C.split("#define D1K_SPLIT")[1] + "\n}\n"
+ "void d1k_big(" + D1K_A + "){d1kp::d1k_big_impl(" + D1K_N + ");}\n"
+ "std::vector<torch::Tensor> d1k_routing_run(torch::Tensor g, int64_t hi_off, int64_t lo_off, torch::Tensor bias, double mult, double scale, double deps, int64_t wpc){return d1kp::d1k_routing_impl(g,hi_off,lo_off,bias,mult,scale,deps,wpc);}\n")


D1K__ext = _bg_load(name="d1_kpa3_lx_v1_e3v4_rtx_rtk2_e4mut_e4bzqe_g2g_ws_e3x_e4cbnf", cpp_sources="void d1k_big(" + D1K_A + ");\nstd::vector<torch::Tensor> d1k_routing_run(torch::Tensor g, int64_t hi_off, int64_t lo_off, torch::Tensor bias, double mult, double scale, double deps, int64_t wpc);\n", cuda_sources=_e4cbn_post(_d1k_src(), "d1k"), functions=["d1k_big", "d1k_routing_run"],
extra_cuda_cflags=["-O3", "-DNTOK=8", "-DCW=16", "-DSTAGES=2", "-DIPW=3", "-gencode=arch=compute_90a,code=sm_90a",
"--use_fast_math"], extra_ldflags=["-lcuda", "-Wl,--version-script=" + _E4CBN_MAP], verbose=False)


def _d1k_perm(dev):
 p = torch.arange(64, device=dev)
 c = p & 15
 return 16 * ((c >> 1) & 3) + 4 * (p >> 4) + ((c & 1) | ((c >> 3) << 1))


def _d1k_codes(pk, rp=None):
 R, K2 = pk.shape
 nib = torch.stack((pk & 0xF, pk >> 4), -1).reshape(R, 2 * K2)
 if rp is not None:
  nib = nib.index_select(0, rp)
 k = torch.arange(2 * K2, device=pk.device)
 nib = nib.index_select(1, (k // 64) * 64 + _d1k_perm(pk.device)[k % 64]).reshape(R, K2, 2)
 return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def D1K_prepare(state, weights):
 st = state["moe"]
 if not (D1K_ON and st.get("fast") and "w1R" in st and "w2R" in st):
  return
 pm = _d1k_perm(st["w1R"].device)
 r = torch.arange(4096, device=pm.device)
 b = (r // 64) * 64 + pm[r % 64]
 rp = torch.cat([b, b + 4096])
 w1, w2 = torch.empty_like(st["w1R"]), torch.empty_like(st["w2R"])
 for e in range(M_LOCAL):
  f13 = weights["w13_sf"][e:e + 1].view(torch.uint8).index_select(1, rp).contiguous()
  pk = M__pack_tiles(_d1k_codes(weights["w13"][e], rp)[None], f13, 2)
  pk[..., 1024:] = f13.view(1, 2, 256, 2, 8, 64, 4).permute(0, 2, 5, 4, 6, 3, 1).reshape(1, 256, 64, 128)
  w1[e:e + 1] = _dq4x_bank(pk.view(1, 32, 8, 64, 1152).permute(0, 1, 3, 2, 4).contiguous(), 2)
  s2 = weights["w2_sf"][e:e + 1].view(torch.uint8)
  pk = M__pack_tiles(_d1k_codes(weights["w2"][e])[None], s2, 1)
  pk[..., 512:] = s2.view(1, 256, 2, 8, 64, 4).permute(0, 1, 4, 3, 5, 2).reshape(1, 256, 64, 64)
  w2[e:e + 1] = _dq4x_bank(pk.view(1, 32, 8, 64, 576).permute(0, 1, 3, 2, 4).contiguous(), 1)
  del pk, f13, s2
 st["w1K"], st["w2K"] = w1, w2
 st["b_meta1"] = torch.zeros(1200, dtype=torch.int32, device=w1.device)
 if D1_BPW and D1_KP and "w2U" in st:
  st["w2UK"] = _d1_w2uk(w2)
 torch.cuda.synchronize()



M_RAW_MIN = 16


def MN_big_norm(state, xsrc, f32, nrm, ids, wts, lsp, M):
 ext = M__ext
 out = torch.empty((M, 4096), dtype=torch.bfloat16, device=xsrc.device)
 if D1_BPW and 16 <= M <= 32 and "w2U" in state:
  kp = D1_KP and M >= 17 and "w2UK" in state
  D1__ext.d1_big(xsrc, xsrc.stride(0), (2 if f32 == 2 else (1 if f32 else 0)) | (4 if kp else 0), nrm, RMS_EPS, ids, wts, lsp, M,
((state["w1S"] if (kp and S5K_MODE and "w1S" in state) else state["w1K"]) if kp else state["w1R"]), state["w2UK"] if kp else state["w2U"], state["gs1"], state["gs2"], state["norm_w"], state["b_slot_tok"], state["b_slot_w"],
state["b_tok_slot"], state["b_meta"], state["b_xg"], state["b_inter"], state["b_y"], out,
state["b_ws"], state["b_cnt"], state["s5m"] if (kp and S5K_MODE and "w1S" in state) else state["s5m0"])
  return out
 if D1K_ON and M > 32 and "b_meta1" in state:
  D1K__ext.d1k_big(xsrc, xsrc.stride(0), 2 if f32 == 2 else (1 if f32 else 0), nrm, RMS_EPS, ids, wts, lsp, M, state["w1K"],
state["w2K"], state["gs1"], state["gs2"], state["norm_w"], state["b_slot_tok"], state["b_slot_w"],
state["b_tok_slot"], state["b_meta"], state["b_xg"], state["b_inter"], state["b_y"], out,
state["b_ws"], state["b_cnt"], state["b_meta1"] if D1K_ABS else state["b_meta1"][:0])
  return out
 ext.moe_big3(xsrc, xsrc.stride(0), 2 if f32 == 2 else (1 if f32 else 0), nrm,
RMS_EPS, ids, wts, lsp, M, state["w1R" if M >= M_RAW_MIN else "w1L"], state["w2R" if M >= M_RAW_MIN else "w2L"],
state["gs1"], state["gs2"], state["norm_w"], state["b_slot_tok"], state["b_slot_w"],
state["b_tok_slot"], state["b_meta"], state["b_xg"], state["b_inter"], state["b_y"], out,
state["b_ws"], state["b_cnt"], 1 if M >= M_RAW_MIN else 0)
 return out



PL_LT_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <torch/extension.h>
#include <vector>
static cublasLtHandle_t pl_lt=nullptr;
struct PlPlan{cublasLtMatmulDesc_t op;cublasLtMatrixLayout_t a,b,c;cublasLtMatmulAlgo_t algo;};
static std::vector<PlPlan*>pl_plans;

int64_t pl_plan(int64_t m,int64_t n,int64_t k,int64_t aid,int64_t tile,int64_t splitk,int64_t red,int64_t stages,int64_t swz){
if(!pl_lt)cublasLtCreate(&pl_lt);
PlPlan*p=new PlPlan();
cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;
cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta));
cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb));
cublasLtMatrixLayoutCreate(&p->a,CUDA_R_16BF,k,n,k);
cublasLtMatrixLayoutCreate(&p->b,CUDA_R_16BF,k,m,k);
cublasLtMatrixLayoutCreate(&p->c,CUDA_R_32F,n,m,n);
cublasLtMatmulPreference_t pref;cublasLtMatmulPreferenceCreate(&pref);
size_t ws=0;cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws));
std::vector<cublasLtMatmulHeuristicResult_t>al(64);int na=0;
if(cublasLtMatmulAlgoGetHeuristic(pl_lt,p->op,p->a,p->b,p->c,p->c,pref,64,al.data(),&na)!=CUBLAS_STATUS_SUCCESS)na=0;
cublasLtMatmulPreferenceDestroy(pref);
static const cublasLtMatmulAlgoConfigAttributes_t A[]={CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,
CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING};
const int64_t want[6]={aid,tile,splitk,red,stages,swz};
for(int i=0;i<na;i++){
if(al[i].workspaceSize!=0)continue;
bool ok=true;
for(int a=0;a<6&&ok;a++){uint32_t v=0;size_t w=0;cublasLtMatmulAlgoConfigGetAttribute(&al[i].algo,A[a],&v,sizeof(v),&w);ok=(int64_t)v==want[a];}
if(ok){p->algo=al[i].algo;pl_plans.push_back(p);return(int64_t)pl_plans.size()-1;}
}
return-1;
}
void pl_run(int64_t pid,at::Tensor x,at::Tensor W,at::Tensor out){
PlPlan*p=pl_plans[pid];float alpha=1.f,beta=0.f;
cublasStatus_t s=cublasLtMatmul(pl_lt,p->op,&alpha,W.data_ptr(),p->a,x.data_ptr(),p->b,&beta,out.data_ptr(),p->c,out.data_ptr(),p->c,
&p->algo,nullptr,0,at::cuda::getCurrentCUDAStream());
TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,"pl_run ",(int)s);
}
"""
PL__ext = _bg_load(name="okc_dl_prlt_qpl", cpp_sources=PL_LT_SRC, functions=["pl_plan", "pl_run"], with_cuda=True,
extra_ldflags=["-lcublasLt"], verbose=False)
PL_PIN = {128: (66, 134, 1, 0, 35, 0)}


def PL_prepare(pr_cat, state):
 pins = {}
 for T, a in PL_PIN.items():
  pid = PL__ext.pl_plan(T, pr_cat.shape[0], pr_cat.shape[1], *a)
  if pid >= 0:
   pins[T] = pid
 state["pl_pins"] = pins


def PL_mm(x, state):
 lo = LT_run(x, ("pr_cat", x.shape[0]), state["pr_cat"].shape[0], state.get("lt_pins", {}))
 if lo is not None:
  return lo
 pid = state.get("pl_pins", {}).get(x.shape[0])
 if pid is None or not x.is_contiguous():
  return torch.mm(x, state["pr_cat"].t(), out_dtype=torch.float32)
 out = torch.empty((x.shape[0], state["pr_cat"].shape[0]), dtype=torch.float32, device=x.device)
 PL__ext.pl_run(pid, x, state["pr_cat"], out)
 return out




from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline as _li

_L_SRC = (r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

__global__ void __launch_bounds__(512)rms4096_q7or(const __nv_bfloat16*__restrict__ x,const float*__restrict__ w,
__nv_bfloat16*__restrict__ y,float eps,const int*__restrict__ ids,
const int*__restrict__ lstart,int*__restrict__ lids,int n){
__shared__ float red[16];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int r=blockIdx.x,c=threadIdx.x*8;
const float4 w0= *reinterpret_cast<const float4*>(w+c),w1= *reinterpret_cast<const float4*>(w+c+4);
asm volatile("griddepcontrol.wait;" ::: "memory");
if(ids&&r==0){
const int ls= *lstart;
for(int i=threadIdx.x;i<n;i+=blockDim.x)lids[i]=(ids[i]-ls)&255;
}
uint4 v= *reinterpret_cast<const uint4*>(x+(size_t)r*4096+c);
"""+_d30+r"""__syncthreads();
"""+_d31+r"""

template<int T>
__global__ void __launch_bounds__(256)router32(const float*__restrict__ x,const float*__restrict__ W,float*__restrict__ out){
__shared__ float red[T][8];
"""+_d172+r"""float acc[T];
#pragma unroll
for(int t=0;t<T;t++){
const float4*xr=reinterpret_cast<const float4*>(x+(size_t)t*8192)+tid;
float a=0.f;
#pragma unroll
for(int j=0;j<8;j++){float4 v=__ldg(xr+256*j);a=fmaf(w[j].x,v.x,a);a=fmaf(w[j].y,v.y,a);a=fmaf(w[j].z,v.z,a);a=fmaf(w[j].w,v.w,a);}
#pragma unroll
for(int m=16;m;m>>=1)a+=__shfl_xor_sync(0xffffffffu,a,m);
acc[t]=a;
}
if(lane==0){
#pragma unroll
for(int t=0;t<T;t++)red[t][warp]=acc[t];
}
__syncthreads();
if(tid<T){
float s=0.f;
#pragma unroll
for(int i=0;i<8;i++)s+=red[tid][i];
out[(size_t)tid*256+e]=s;
}
}
torch::Tensor router_fp32(torch::Tensor x,torch::Tensor W){
const int T=x.size(0);
auto out=torch::empty({T,256},x.options());
auto st=at::cuda::getCurrentCUDAStream();
#define RT32(TT) router32<TT><<<256, 256, 0, st>>>(x.data_ptr<float>(), W.data_ptr<float>(), out.data_ptr<float>())
switch(T){case 1:RT32(1);break;case 2:RT32(2);break;case 3:RT32(3);break;case 4:RT32(4);break;
case 5:RT32(5);break;case 6:RT32(6);break;case 7:RT32(7);break;default:RT32(8);break;}
return out;
}
torch::Tensor rmsnorm4096(torch::Tensor x,torch::Tensor w,double eps){
auto y=torch::empty_like(x);
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(x.size(0));cfg.blockDim=dim3(512);cfg.dynamicSmemBytes=0;cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[1];
at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;at[0].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=1;
cudaError_t e=cudaLaunchKernelEx(&cfg,rms4096_q7or,reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),(const float*)w.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),(float)eps,(const int*)nullptr,(const int*)nullptr,(int*)nullptr,0);
TORCH_CHECK(e==cudaSuccess,"rmsnorm4096: ",cudaGetErrorString(e));
return y;
}
std::vector<torch::Tensor>rms_ids(torch::Tensor x,torch::Tensor w,double eps,torch::Tensor ids,torch::Tensor ls){
auto y=torch::empty_like(x);
auto lids=torch::empty_like(ids);
rms4096_q7or<<<x.size(0),512,0,at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),w.data_ptr<float>(),
reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),(float)eps,ids.data_ptr<int>(),ls.data_ptr<int>(),
lids.data_ptr<int>(),(int)ids.numel());
return{y,lids};
}

__global__ void l2pf(const char*p0,long long b0,const char*p1,long long b1){
const long long CH=32768;
long long n0=(b0+CH-1)/CH,n1=(b1+CH-1)/CH;
for(long long i=blockIdx.x*blockDim.x+threadIdx.x;i<n0+n1;i+=(long long)gridDim.x*blockDim.x){
const char*p=i<n0?p0+i*CH:p1+(i-n0)*CH;
long long rem=i<n0?b0-i*CH:b1-(i-n0)*CH;
unsigned sz=(unsigned)(rem<CH?rem:CH);
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p),"r"(sz): "memory");
}
}
void prefetch2(torch::Tensor a,int64_t ba,torch::Tensor b,int64_t bb){
l2pf<<<32,64,0,at::cuda::getCurrentCUDAStream()>>>((const char*)a.data_ptr(),ba,(const char*)b.data_ptr(),bb);
}





__global__ void __launch_bounds__(1024)boundary8192(const float*__restrict__ stream,const __nv_bfloat16*__restrict__ br,
int nb,const float*__restrict__ in_scale,const float*__restrict__ alpha,const float*__restrict__ beta,
const float*__restrict__ next_w,float*__restrict__ s_out,__nv_bfloat16*__restrict__ y_out,
float*__restrict__ y32,float eps_post,float eps){
__shared__ float red[32];
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const int r=blockIdx.x,c=threadIdx.x*8,lane=threadIdx.x&31,warp=threadIdx.x>>5;
"""+_d173+r"""#pragma unroll
for(int i=0;i<8;i++)b[i]=__bfloat162float(v8[i]);
if(in_scale){
float4 a0= *reinterpret_cast<const float4*>(in_scale+c),a1= *reinterpret_cast<const float4*>(in_scale+c+4);
b[0]*=a0.x;b[1]*=a0.y;b[2]*=a0.z;b[3]*=a0.w;b[4]*=a1.x;b[5]*=a1.y;b[6]*=a1.z;b[7]*=a1.w;
}
}else{
#pragma unroll
for(int i=0;i<8;i++)b[i]=0.f;
}
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++)sq+=b[i]*b[i];
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if(lane==0)red[warp]=sq;
__syncthreads();
float t=lane<32?red[lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)t+=__shfl_xor_sync(0xffffffffu,t,m);
const float invb=rsqrtf(t*(1.f/8192.f)+eps_post);
float st[8],ss=0.f;
const float*sr=stream+(size_t)r*8192+c;
float4 s0= *reinterpret_cast<const float4*>(sr),s1= *reinterpret_cast<const float4*>(sr+4);
float sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
float4 al0= *reinterpret_cast<const float4*>(alpha+c),al1= *reinterpret_cast<const float4*>(alpha+c+4);
float4 be0= *reinterpret_cast<const float4*>(beta+c),be1= *reinterpret_cast<const float4*>(beta+c+4);
float al[8]={al0.x,al0.y,al0.z,al0.w,al1.x,al1.y,al1.z,al1.w};
float be[8]={be0.x,be0.y,be0.z,be0.w,be1.x,be1.y,be1.z,be1.w};
"""+_d174+r"""__syncthreads();
if(lane==0)red[warp]=ss;
__syncthreads();
t=red[lane];
#pragma unroll
for(int m=16;m;m>>=1)t+=__shfl_xor_sync(0xffffffffu,t,m);
const float invs=rsqrtf(t*(1.f/8192.f)+eps);
float4 n0= *reinterpret_cast<const float4*>(next_w+c),n1= *reinterpret_cast<const float4*>(next_w+c+4);
float nw[8]={n0.x,n0.y,n0.z,n0.w,n1.x,n1.y,n1.z,n1.w};
float y[8];
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++){y[i]=st[i]*invs*nw[i];o8[i]=__float2bfloat16(y[i]);}
*reinterpret_cast<uint4*>(y_out+(size_t)r*8192+c)=o;
if(y32){
float*yo=y32+(size_t)r*8192+c;
*reinterpret_cast<float4*>(yo)=make_float4(y[0],y[1],y[2],y[3]);
*reinterpret_cast<float4*>(yo+4)=make_float4(y[4],y[5],y[6],y[7]);
}
}
std::vector<torch::Tensor>boundary(torch::Tensor stream,torch::Tensor br,c10::optional<torch::Tensor>in_scale,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor next_w,bool want32,double eps_post,double eps){
"""+_d175+r"""boundary8192<<<T,1024,0,at::cuda::getCurrentCUDAStream()>>>(stream.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(br.data_ptr()),(int)br.size(1),
in_scale.has_value()?in_scale->data_ptr<float>():nullptr,alpha.data_ptr<float>(),beta.data_ptr<float>(),
next_w.data_ptr<float>(),s_out.data_ptr<float>(),reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
want32?y32.data_ptr<float>():nullptr,(float)eps_post,(float)eps);
if(want32)return{y,s_out,y32};
return{y,s_out};
}
""")
_L = _bg_load(name="okc_dl_glue_k2np_b16_q7or_gbr", cpp_sources="torch::Tensor rmsnorm4096(torch::Tensor x, torch::Tensor w, double eps);\ntorch::Tensor router_fp32(torch::Tensor x, torch::Tensor W);\n"
"std::vector<torch::Tensor> rms_ids(torch::Tensor x, torch::Tensor w, double eps, torch::Tensor ids, torch::Tensor ls);\n"
"void prefetch2(torch::Tensor a, int64_t ba, torch::Tensor b, int64_t bb);\n"
"std::vector<torch::Tensor> boundary(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps);",
cuda_sources=_L_SRC, functions=["rmsnorm4096", "boundary", "rms_ids", "prefetch2", "router_fp32"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)


import types

import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
fused_post_expert_norm_weighted_sum,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
MuseSpark1xNormPreservingResidualConnection,
MuseSpark1xRMSNorm,
MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 attn_residual_gate: torch.Tensor
 pre_ffn_norm: torch.Tensor
 router: torch.Tensor
 router_bias: torch.Tensor
 pooler: torch.Tensor
 pre_expert_norm: torch.Tensor
 w13: torch.Tensor
 w13_sf: torch.Tensor
 w13_gs: torch.Tensor
 w2: torch.Tensor
 w2_sf: torch.Tensor
 w2_gs: torch.Tensor
 post_expert_norm: torch.Tensor
 unpooler: torch.Tensor
 post_ffn_norm: torch.Tensor
 ffn_residual_gate: torch.Tensor
 next_pre_attn_norm: torch.Tensor


class Config(TypedDict):
 batch: int
 q_len: int
 tokens: int
 hidden: int
 num_q_heads: int
 num_kv_heads: int
 head_dim: int
 page_size: int
 window: int
 rope_theta: float
 qk_scale_factor: float
 sm_scale: float
 kv_scale: float
 n_experts: int
 top_k: int
 local_experts: int


class Inputs(TypedDict):
 stream: torch.Tensor
 attn_input: torch.Tensor
 k_cache: torch.Tensor
 v_cache: torch.Tensor
 positions: torch.Tensor
 cache_loc: torch.Tensor
 cache_seqlens: torch.Tensor
 cu_seqlens_q: torch.Tensor
 scheduler_metadata: torch.Tensor | None
 k_scale: torch.Tensor
 v_scale: torch.Tensor
 page_table: torch.Tensor
 seq_lens: torch.Tensor
 local_start: torch.Tensor
 config: Config



PF = False
PF_POOLER_BYTES = 28 << 20

RPF = True
RPF_FULL = False
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096

ROUTER_FP32_MAX_TOKENS = 8

SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8

BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0



B_CUDA_SRC = (r"""#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
namespace cg=cooperative_groups;




__device__ __forceinline__ uint32_t bp_su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ uint32_t bp_mapa(uint32_t a,int rank){
uint32_t r;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));return r;}
__device__ __forceinline__ void bp_wait(uint64_t*b){
asm volatile("{ .reg .pred p; BPW_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0; @!p bra BPW_%=; }"
:: "r"(bp_su32(b)): "memory");}
template<int C,int PRE>
__global__ void __launch_bounds__(1024/C)boundary_p_b3dbq_ln(const float*__restrict__ stream,const __nv_bfloat16*__restrict__ br,
int nb,const float*__restrict__ in_scale,const float*__restrict__ alpha,const float*__restrict__ beta,
const float*__restrict__ next_w,float*__restrict__ s_out,__nv_bfloat16*__restrict__ y_out,
float*__restrict__ y32,float eps_post,float eps){
constexpr int NT=1024/C,NW=NT/32;
__shared__ float red[2][32];
__shared__ __align__(16)float inbox[2][C];
__shared__ __align__(8)uint64_t bar[2];
const int r=blockIdx.y,c=(blockIdx.x*NT+threadIdx.x)*8,lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int rank=blockIdx.x;
if(threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bp_su32(&bar[0])));
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bp_su32(&bar[1])));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bp_su32(&bar[0])),"r"(4*C): "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bp_su32(&bar[1])),"r"(4*C): "memory");
"""+_d176+r"""float4 is0=make_float4(1.f,1.f,1.f,1.f),is1=is0;
if(in_scale&&c<nb){is0= *reinterpret_cast<const float4*>(in_scale+c);is1= *reinterpret_cast<const float4*>(in_scale+c+4);}
const float*sr=stream+(size_t)r*8192+c;
float4 s0,s1;
if(PRE){s0= *reinterpret_cast<const float4*>(sr);s1= *reinterpret_cast<const float4*>(sr+4);}
asm volatile("griddepcontrol.wait;" ::: "memory");
"""+_d173+_d177+r"""if(!PRE){s0= *reinterpret_cast<const float4*>(sr);s1= *reinterpret_cast<const float4*>(sr+4);}
float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++)sq+=b[i]*b[i];
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if(lane==0)red[0][warp]=sq;
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(warp==0){
float t=lane<NW?red[0][lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)t+=__shfl_xor_sync(0xffffffffu,t,m);
if(lane<C)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
:: "r"(bp_mapa(bp_su32(&inbox[0][rank]),lane)),"r"(__float_as_uint(t)),"r"(bp_mapa(bp_su32(&bar[0]),lane)): "memory");
}
bp_wait(&bar[0]);
float tb=0.f;
#pragma unroll
for(int q=0;q<C;q++)tb+=inbox[0][q];
const float invb=rsqrtf(tb*(1.f/8192.f)+eps_post);
const float sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
const float al[8]={al0.x,al0.y,al0.z,al0.w,al1.x,al1.y,al1.z,al1.w};
const float be[8]={be0.x,be0.y,be0.z,be0.w,be1.x,be1.y,be1.z,be1.w};
float st[8],ss=0.f;
"""+_d174+r"""if(lane==0)red[1][warp]=ss;
__syncthreads();
"""+_d178+r""":: "r"(bp_mapa(bp_su32(&inbox[1][rank]),lane)),"r"(__float_as_uint(t)),"r"(bp_mapa(bp_su32(&bar[1]),lane)): "memory");
}
bp_wait(&bar[1]);
float ts=0.f;
#pragma unroll
for(int q=0;q<C;q++)ts+=inbox[1][q];
"""+_d179+r"""std::vector<torch::Tensor>boundary2p(torch::Tensor stream,torch::Tensor br,c10::optional<torch::Tensor>in_scale,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor next_w,bool want32,double eps_post,double eps,int64_t C,int64_t PRE){
"""+_d175+r"""cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(C,T);cfg.blockDim=dim3(1024/C);cfg.dynamicSmemBytes=0;
cfg.stream=at::cuda::getCurrentCUDAStream();
cudaLaunchAttribute at[2];
at[0].id=cudaLaunchAttributeClusterDimension;
at[0].val.clusterDim.x=C;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
at[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
at[1].val.programmaticStreamSerializationAllowed=1;
cfg.attrs=at;cfg.numAttrs=2;
const float*isp=in_scale.has_value()?in_scale->data_ptr<float>():nullptr;
float*y32p=want32?y32.data_ptr<float>():nullptr;
cudaError_t e=cudaErrorInvalidValue;
#define BPL(cc, pp) if (C == cc && PRE == pp) e = cudaLaunchKernelEx(&cfg, boundary_p_b3dbq_ln<cc, pp>, (const float*)stream.data_ptr<float>(), \
      (const __nv_bfloat16*)br.data_ptr(), (int)br.size(1), isp, (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(), \
      (const float*)next_w.data_ptr<float>(), s_out.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), y32p, (float)eps_post, (float)eps);
BPL(2,0)BPL(4,0)BPL(8,0)BPL(2,1)BPL(4,1)BPL(8,1)
TORCH_CHECK(e==cudaSuccess,"boundary2p: ",cudaGetErrorString(e));
if(want32)return{y,s_out,y32};
return{y,s_out};
}





__device__ __forceinline__ uint4 bz_ldu4(const void*p){
uint4 r;asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w): "l"(p): "memory");return r;}
__global__ void __launch_bounds__(128)boundary_z8_ln(const float*__restrict__ stream,const __nv_bfloat16*__restrict__ br,
int nb,const float*__restrict__ in_scale,const float*__restrict__ alpha,const float*__restrict__ beta,
const float*__restrict__ next_w,float*__restrict__ s_out,__nv_bfloat16*__restrict__ y_out,
float*__restrict__ y32,float eps_post,float eps){
constexpr int C=8,NT=128,NW=NT/32;
__shared__ float red[2][32];
__shared__ __align__(16)float inbox[C];
__shared__ __align__(8)uint64_t bar;
const int r=blockIdx.y,c=(blockIdx.x*NT+threadIdx.x)*8,c0=threadIdx.x*8,lane=threadIdx.x&31,warp=threadIdx.x>>5;
const int rank=blockIdx.x;
if(threadIdx.x==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bp_su32(&bar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bp_su32(&bar)),"r"(4*(C-1)): "memory");
"""+_d176+r"""const float*sr=stream+(size_t)r*8192+c;
const float4 s0= *reinterpret_cast<const float4*>(sr),s1= *reinterpret_cast<const float4*>(sr+4);

const float4 ra0= *reinterpret_cast<const float4*>(alpha+c0),ra1= *reinterpret_cast<const float4*>(alpha+c0+4);
const float4 rb0= *reinterpret_cast<const float4*>(beta+c0),rb1= *reinterpret_cast<const float4*>(beta+c0+4);
const float*sr0=stream+(size_t)r*8192+c0;
const float4 rs0= *reinterpret_cast<const float4*>(sr0),rs1= *reinterpret_cast<const float4*>(sr0+4);
float4 is0=make_float4(1.f,1.f,1.f,1.f),is1=is0;
if(in_scale&&c0<nb){is0= *reinterpret_cast<const float4*>(in_scale+c0);is1= *reinterpret_cast<const float4*>(in_scale+c0+4);}
const float sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
const float al[8]={al0.x,al0.y,al0.z,al0.w,al1.x,al1.y,al1.z,al1.w};
const float be[8]={be0.x,be0.y,be0.z,be0.w,be1.x,be1.y,be1.z,be1.w};
if(rank>0){
float bz[8],stp[8],ss=0.f;
#pragma unroll
for(int i=0;i<8;i++)bz[i]=0.f;
const float invp=eps_post;
#pragma unroll
for(int i=0;i<8;i++){stp[i]=al[i]*sv[i]+be[i]*(bz[i]*invp);ss+=stp[i]*stp[i];}
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
if(lane==0)red[1][warp]=ss;
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
"""+_d178+r""":: "r"(bp_mapa(bp_su32(&inbox[rank]),lane)),"r"(__float_as_uint(t)),"r"(bp_mapa(bp_su32(&bar),lane)): "memory");
}
}else{
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}
asm volatile("griddepcontrol.wait;" ::: "memory");

float b[8];
if(c0<nb){
const uint4 v=bz_ldu4(br+(size_t)r*nb+c0);
const __nv_bfloat16*v8=reinterpret_cast<const __nv_bfloat16*>(&v);
"""+_d177+r"""float sq=0.f;
#pragma unroll
for(int i=0;i<8;i++)sq+=b[i]*b[i];
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if(lane==0)red[0][warp]=sq;
__syncthreads();
float t0=lane<NW?red[0][lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)t0+=__shfl_xor_sync(0xffffffffu,t0,m);
float tb=0.f;
tb+=t0;
const float invb=rsqrtf(tb*(1.f/8192.f)+eps_post);

const float ra[8]={ra0.x,ra0.y,ra0.z,ra0.w,ra1.x,ra1.y,ra1.z,ra1.w};
const float rb[8]={rb0.x,rb0.y,rb0.z,rb0.w,rb1.x,rb1.y,rb1.z,rb1.w};
const float rsv[8]={rs0.x,rs0.y,rs0.z,rs0.w,rs1.x,rs1.y,rs1.z,rs1.w};
float st0[8],ss0=0.f;
#pragma unroll
for(int i=0;i<8;i++){st0[i]=ra[i]*rsv[i]+rb[i]*(b[i]*invb);ss0+=st0[i]*st0[i];}
#pragma unroll
for(int m=16;m;m>>=1)ss0+=__shfl_xor_sync(0xffffffffu,ss0,m);
if(lane==0)red[1][warp]=ss0;
__syncthreads();
float p0=lane<NW?red[1][lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)p0+=__shfl_xor_sync(0xffffffffu,p0,m);
float st[8];
if(rank==0){
#pragma unroll
for(int i=0;i<8;i++)st[i]=st0[i];
}else{
float bz[8];
#pragma unroll
for(int i=0;i<8;i++)bz[i]=0.f;
#pragma unroll
for(int i=0;i<8;i++)st[i]=al[i]*sv[i]+be[i]*(bz[i]*invb);
"""+_d180+r"""bp_wait(&bar);
float ts=0.f;
ts+=p0;
#pragma unroll
for(int q=1;q<C;q++)ts+=inbox[q];
"""+_d179+r"""std::vector<torch::Tensor>boundary2z(torch::Tensor stream,torch::Tensor br,c10::optional<torch::Tensor>in_scale,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor next_w,bool want32,double eps_post,double eps){
const int T=stream.size(0);
TORCH_CHECK(stream.size(1)==8192&&br.size(0)==T&&br.size(1)<=1024&&br.size(1)%8==0&&br.is_contiguous(),"boundary2z shape");
auto s_out=torch::empty_like(stream);
auto y=torch::empty({T,8192},br.options());
torch::Tensor y32;
if(want32)y32=torch::empty({T,8192},stream.options());
"""+_d181+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,boundary_z8_ln,(const float*)stream.data_ptr<float>(),(const __nv_bfloat16*)br.data_ptr(),
(int)br.size(1),isp,(const float*)alpha.data_ptr<float>(),(const float*)beta.data_ptr<float>(),
(const float*)next_w.data_ptr<float>(),s_out.data_ptr<float>(),(__nv_bfloat16*)y.data_ptr(),y32p,(float)eps_post,(float)eps);
TORCH_CHECK(e==cudaSuccess,"boundary2z: ",cudaGetErrorString(e));
if(want32)return{y,s_out,y32};
return{y,s_out};
}





__device__ __forceinline__ float bzq_ldbf(const __nv_bfloat16*p){
unsigned short v;asm volatile("ld.global.u16 %0, [%1];" : "=h"(v): "l"(p): "memory");
return __uint_as_float(((uint32_t)v)<<16);}
__device__ __forceinline__ double bzq_ld(const double*p){
double v;asm volatile("ld.relaxed.gpu.global.f64 %0, [%1];" : "=d"(v): "l"(p): "memory");return v;}
__global__ void __launch_bounds__(128,16)boundary_z8_ln_t1q(const float*__restrict__ stream,const __nv_bfloat16*__restrict__ br,
int nb,const float*__restrict__ in_scale,const float*__restrict__ alpha,const float*__restrict__ beta,
const float*__restrict__ next_w,float*__restrict__ s_out,__nv_bfloat16*__restrict__ y_out,
float*__restrict__ y32,float eps_post,float eps,const double*__restrict__ acc){
constexpr int C=8,NT=128,NW=NT/32;
__shared__ float red[NW];
__shared__ double saw[NW];
__shared__ __align__(16)float inbox[C];
__shared__ __align__(16)float nws[2*NT*4];
__shared__ __align__(8)uint64_t bar;
const int r=blockIdx.y,t=threadIdx.x,lane=t&31,warp=t>>5;
const int rank=blockIdx.x;
const int c=(rank*NT+t)*8,cb=rank*NT+t,c0=t*8;
if(t==0){
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bp_su32(&bar)));
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bp_su32(&bar)),"r"(4*(C-1)): "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

const float*srow=stream+(size_t)r*8192;
{
const float4 a0= *reinterpret_cast<const float4*>(alpha+c0),a1= *reinterpret_cast<const float4*>(alpha+c0+4);
const float4 s0= *reinterpret_cast<const float4*>(srow+c0),s1= *reinterpret_cast<const float4*>(srow+c0+4);
const float al[8]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w},sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
double sa=0.0;
#pragma unroll
for(int i=0;i<8;i++)
if(c0+i<nb){const double A=(double)al[i]*(double)sv[i];sa+=A*A;}
#pragma unroll
for(int m=16;m;m>>=1)sa+=__shfl_xor_sync(0xffffffffu,sa,m);
if(lane==0)saw[warp]=sa;
}
const bool hb=cb<nb;
float st[8];
if(rank>0){
const float*sr=srow+c;
const float4 al0= *reinterpret_cast<const float4*>(alpha+c),al1= *reinterpret_cast<const float4*>(alpha+c+4);
const float4 be0= *reinterpret_cast<const float4*>(beta+c),be1= *reinterpret_cast<const float4*>(beta+c+4);
const float4 s0= *reinterpret_cast<const float4*>(sr),s1= *reinterpret_cast<const float4*>(sr+4);
const float sv[8]={s0.x,s0.y,s0.z,s0.w,s1.x,s1.y,s1.z,s1.w};
const float al[8]={al0.x,al0.y,al0.z,al0.w,al1.x,al1.y,al1.z,al1.w};
const float be[8]={be0.x,be0.y,be0.z,be0.w,be1.x,be1.y,be1.z,be1.w};
float bz[8],ss=0.f;
#pragma unroll
for(int i=0;i<8;i++)bz[i]=0.f;
const float invp=eps_post;
#pragma unroll
for(int i=0;i<8;i++){st[i]=al[i]*sv[i]+be[i]*(bz[i]*invp);ss+=st[i]*st[i];}
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
if(lane==0)red[warp]=ss;
#pragma unroll
for(int h=0;h<2;h++)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
:: "r"((uint32_t)__cvta_generic_to_shared(nws+(h*NT+t)*4)),"l"(next_w+c+4*h): "memory");
asm volatile("cp.async.commit_group;" ::: "memory");
}
__syncthreads();
const double saa=((saw[0]+saw[1])+saw[2])+saw[3];
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if(rank>0){
if(warp==0){
float tt=lane<NW?red[lane]:0.f;
#pragma unroll
for(int m=16;m;m>>=1)tt+=__shfl_xor_sync(0xffffffffu,tt,m);
if(lane<C)
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
:: "r"(bp_mapa(bp_su32(&inbox[rank]),lane)),"r"(__float_as_uint(tt)),"r"(bp_mapa(bp_su32(&bar),lane)): "memory");
}
asm volatile("cp.async.wait_group 0;" ::: "memory");
}
asm volatile("griddepcontrol.wait;" ::: "memory");

const double q0=bzq_ld(acc),q1=bzq_ld(acc+16),q2=bzq_ld(acc+32);
const float bis=(in_scale&&hb)?in_scale[cb]:1.f;
const float bra=alpha[cb],brb=beta[cb],brs=srow[cb],bnw=next_w[cb];
const float b=hb?bzq_ldbf(br+(size_t)r*nb+cb)*bis:0.f;
const float tb=(float)q0;
const float invb=rsqrtf(tb*(1.f/8192.f)+eps_post);
const double ib=(double)invb;
const float p0=(float)(saa+2.0*ib*q1+ib*ib*q2);
bp_wait(&bar);
float ts=0.f;
ts+=p0;
#pragma unroll
for(int q=1;q<C;q++)ts+=inbox[q];
const float invs=rsqrtf(ts*(1.f/8192.f)+eps);
{
const float st0=bra*brs+brb*(b*invb);
s_out[(size_t)r*8192+cb]=st0;
const float yb=st0*invs*bnw;
y_out[(size_t)r*8192+cb]=__float2bfloat16(yb);
if(y32)y32[(size_t)r*8192+cb]=yb;
}
if(rank>0){
if(!(invb==invb)){
#pragma unroll
for(int i=0;i<8;i++)st[i]=__int_as_float(0x7fffffff);
"""+_d180+r"""const float4 n0= *reinterpret_cast<const float4*>(nws+t*4),n1= *reinterpret_cast<const float4*>(nws+(NT+t)*4);
const float nw[8]={n0.x,n0.y,n0.z,n0.w,n1.x,n1.y,n1.z,n1.w};
float y[8];
uint4 o;
__nv_bfloat16*o8=reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
for(int i=0;i<8;i++){y[i]=st[i]*invs*nw[i];o8[i]=__float2bfloat16(y[i]);}
*reinterpret_cast<uint4*>(y_out+(size_t)r*8192+c)=o;
if(y32){
float*yo=y32+(size_t)r*8192+c;
*reinterpret_cast<float4*>(yo)=make_float4(y[0],y[1],y[2],y[3]);
*reinterpret_cast<float4*>(yo+4)=make_float4(y[4],y[5],y[6],y[7]);
}
}
}

std::vector<torch::Tensor>boundary2zq(torch::Tensor stream,torch::Tensor br,c10::optional<torch::Tensor>in_scale,
torch::Tensor alpha,torch::Tensor beta,torch::Tensor next_w,bool want32,double eps_post,double eps,torch::Tensor acc){
const int T=stream.size(0);
TORCH_CHECK(T==1&&stream.size(1)==8192&&br.size(0)==1&&br.size(1)==1024&&br.is_contiguous(),"boundary2zq shape");
TORCH_CHECK(acc.is_cuda()&&acc.is_contiguous()&&acc.scalar_type()==at::kDouble&&acc.numel()>=48,"boundary2zq acc");
auto s_out=torch::empty_like(stream);
auto y=torch::empty({T,8192},br.options());
torch::Tensor y32;
if(want32)y32=torch::empty({T,8192},stream.options());
"""+_d181+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,boundary_z8_ln_t1q,(const float*)stream.data_ptr<float>(),(const __nv_bfloat16*)br.data_ptr(),
(int)br.size(1),isp,(const float*)alpha.data_ptr<float>(),(const float*)beta.data_ptr<float>(),
(const float*)next_w.data_ptr<float>(),s_out.data_ptr<float>(),(__nv_bfloat16*)y.data_ptr(),y32p,(float)eps_post,(float)eps,
(const double*)acc.data_ptr<double>());
TORCH_CHECK(e==cudaSuccess,"boundary2zq: ",cudaGetErrorString(e));
if(want32)return{y,s_out,y32};
return{y,s_out};
}
""")
B__ext = _bg_load(name="okc_dl_bnd_p_b3dbq_ln_bnz_e4bzq2", cpp_sources="std::vector<torch::Tensor> boundary2zq(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps, torch::Tensor acc);std::vector<torch::Tensor> boundary2p(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps, int64_t C, int64_t PRE);std::vector<torch::Tensor> boundary2z(torch::Tensor stream, torch::Tensor br, c10::optional<torch::Tensor> in_scale, torch::Tensor alpha, torch::Tensor beta, torch::Tensor next_w, bool want32, double eps_post, double eps);",
cuda_sources=B_CUDA_SRC, functions=["boundary2p", "boundary2z", "boundary2zq"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
B_MAX_TOKENS = 32
BNZ = 1
BP_C = 8
BP_PRE_MAX = 1


def _boundary(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps):
 if stream.shape[0] <= B_MAX_TOKENS:
  if BNZ and BP_C == 8 and stream.shape[0] <= 8 and br.shape[1] <= 1024:
   return B__ext.boundary2z(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps)
  return B__ext.boundary2p(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps, BP_C,
1 if stream.shape[0] <= BP_PRE_MAX else 0)
 return _L.boundary(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps)


def _proj(x, layer, st):
 m, k = x.shape
 n = st[layer].shape[0]
 if layer == "unpooler" and m <= SLICED_UNPOOL_MAX_TOKENS:
  n = UNPOOL_SLICE
 return P_kernel_fn({"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}, st)


def _coef(gate):
 w = gate.float() / 0.3
 beta = torch.sigmoid(w)
 alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
 return alpha.contiguous(), beta.contiguous()


def _gemm(x, w):
 return _bf16_gemm_dispatch_impl(x, w, None)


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
 expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
 expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
 return {
"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
"w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
"expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
"workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
}


def prepare(weights):
 device = weights["qkv_gate"].device
 router = weights["router"]
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)

 inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
 freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
 pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
 next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
 post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
post_norm_gain_center_type="one", residual_id=1)
 post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
 post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
 state = {
"dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
"router": router.contiguous(),
"bank": _marlin_bank(weights),
"proj": P_prepare({n: weights[n] for n in ("qkv_gate", "o", "pooler", "unpooler", "router")}),
"router_hi_t": hi.t().contiguous(),
"router_lo_t": lo.t().contiguous(),
"routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
router_output_multiplier=0.1767766952966369,
router_score_division_eps=1e-15),
"cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
"qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS),
"o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
"attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
"ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
"res1": _coef(weights["attn_residual_gate"]),
"res2": _coef(weights["ffn_residual_gate"]),
"pre_ffn_w": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
"post_ffn_w": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
"next_attn_w": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
"pre_expert_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
"pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),

"post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
"moe": M_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
"w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
"post_norm_w": weights["post_expert_norm"]}),
"side_stream": torch.cuda.Stream(device),
"pf_stream": torch.cuda.Stream(device),
"gs_stream": torch.cuda.Stream(device),
"_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
}


 state["pr_cat"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
 PL_prepare(state["pr_cat"], state)
 p2 = dict(state["proj"])
 p2["ws"] = torch.zeros_like(p2["ws"]); p2["cnt"] = torch.zeros_like(p2["cnt"])
 state["proj_side"] = p2
 LT_prepare({"qkv_gate": state["proj"]["qkv_gate"], "o": state["proj"]["o"], "unpooler": state["proj"]["unpooler"],
"pr_cat": state["pr_cat"]}, state)
 state["proj"]["lt_pins"] = state["lt_pins"]
 TWM_prepare(state)
 del freqs
 ER_prepare(weights, state["proj"])
 D1_prepare(state)
 D1K_prepare(state, weights)
 S5K_prepare(state)
 QZS_late(state)
 if E3RW:
  assert M1RMS and MU1, 'e3 rw2 needs the m1rms + mu1 T = 1 path'
  state["moe"]["e3_rword"] = torch.zeros(1, dtype=torch.int64, device=device)
 if state["moe"].get("fast"):
  E3V4_w2t(weights, state["moe"])
 QKB_late(state)
 torch.cuda.synchronize()
 return state


def E3V4_w2t(weights, st):
 w2t = st["w2t"]
 p = torch.arange(M_H, device=w2t.device)
 perm = 256 * (p // 256) + 64 * ((p // 64) % 4) + 32 * ((p % 16) // 8) + 4 * (p % 8) + (p // 16) % 4
 assert torch.equal(torch.sort(perm).values, p)
 for e in range(M_LOCAL):
  bk = _dq4x_bank(M__pack_tiles(weights["w2"][e:e + 1].index_select(1, perm).contiguous(),
weights["w2_sf"][e:e + 1].view(torch.uint8).index_select(1, perm).contiguous(), 1), 1)
  t = _mdb_m1_w2v(_mdb_m1_w2t(bk))
  assert t.shape[1:] == w2t.shape[1:] and t.dtype == w2t.dtype
  w2t[e:e + 1].copy_(t)
  del bk, t


def _experts(x, topk_weights, topk_ids, state):
 bank = state["bank"]
 num_tokens, size_k = x.shape
 size_n = bank["size_n"]
 gemm1_n = 2 * size_n
 local_ids = bank["expert_map"][topk_ids].contiguous()
 topk_weights = topk_weights.to(torch.float32).contiguous()
 for block_size_m in BLOCK_SIZE_M_CANDIDATES:
  if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
   break
 sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS)
 cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
 cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
 cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
 cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
 common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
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
 return fused_post_expert_norm_weighted_sum(
y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
slot_expert_ids=local_ids)


ROUTER_FIRST_MIN = 32
PRT_T = tuple(range(9, 33))
PRT_T16 = 'fused'
BIG16_T = (16,) + tuple(range(33, 64))
PRT_T32 = 'rlp'
PRT_RGNPDL = True
FUSED_PR_MIN = 64


R_SRC = (r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>


#define kNegInf (-__builtin_huge_valf())
__device__ __forceinline__ float ex2_approx(float x){float r;asm("ex2.approx.f32 %0, %1;" : "=f"(r): "f"(x));return r;}
__device__ __forceinline__ float div_full(float a,float b){float r;asm("div.full.f32 %0, %1, %2;" : "=f"(r): "f"(a),"f"(b));return r;}
__device__ __forceinline__ float triton_sigmoid(float x){return div_full(1.0f,ex2_approx((0.0f-x)*1.4426950408889634f)+1.0f);}
__device__ __forceinline__ float wmax(float v){
#pragma unroll
for(int m=16;m;m>>=1)v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,m));
return v;
}
__global__ void __launch_bounds__(128)routing_hl(const float*__restrict__ g,int64_t sg,int hi_off,int lo_off,
const float*__restrict__ bias,float*__restrict__ tw,int*__restrict__ ti,int T,float mult,float scale,float deps){
constexpr int kEPL=8,kTopK=8,kVecs=2,kGroup=128,E=256;
"""+_d22+r"""const float*hrow=g+(int64_t)token*sg+hi_off;
const float*lrow=g+(int64_t)token*sg+lo_off;
float score[kEPL];int expert[kEPL];
#pragma unroll
for(int v=0;v<kVecs;++v){
const int base=v*kGroup+lane*4;
const float4 h= *reinterpret_cast<const float4*>(hrow+base),l= *reinterpret_cast<const float4*>(lrow+base);
"""+_d23+r"""for(int s=0;s<kEPL;++s)score[s]=__fmul_rn(score[s],mult);
#pragma unroll
for(int s=0;s<kEPL;++s)score[s]=triton_sigmoid(score[s]);
float biased[kEPL];
#pragma unroll
for(int v=0;v<kVecs;++v){
const float4 b= *reinterpret_cast<const float4*>(bias+v*kGroup+lane*4);
"""+_d24+r"""const float round_max=wmax(key[0]);
"""+_d25+r"""if(kEPL-1+k<=kTopK-2)key[kEPL-1]=pop?kNegInf:key[kEPL-1];
score_sum=__fadd_rn(score_sum,selected);
if(lane==k){out_id=winner;out_score=selected;}
}
score_sum=__fadd_rn(score_sum,deps);
const float inv=div_full(scale,score_sum);
if(lane<kTopK){ti[token*8+lane]=out_id;tw[token*8+lane]=__fmul_rn(out_score,inv);}
(void)E;
}
std::vector<torch::Tensor>routing_hl_run(torch::Tensor g,int64_t hi_off,int64_t lo_off,torch::Tensor bias,
double mult,double scale,double deps){
const int T=g.size(0);
auto tw=torch::empty({T,8},g.options());
auto ti=torch::empty({T,8},g.options().dtype(torch::kInt32));
routing_hl<<<(T+3)/4,128,0,at::cuda::getCurrentCUDAStream()>>>(g.data_ptr<float>(),g.stride(0),(int)hi_off,
(int)lo_off,bias.data_ptr<float>(),tw.data_ptr<float>(),ti.data_ptr<int>(),T,(float)mult,(float)scale,(float)deps);
return{tw,ti};
}
""")
R__ext = _bg_load(name="okc_dl_routing_hl3", cpp_sources="std::vector<torch::Tensor> routing_hl_run(torch::Tensor g, int64_t hi_off, int64_t lo_off, torch::Tensor bias, double mult, double scale, double deps);",
cuda_sources=R_SRC, functions=["routing_hl_run"], extra_cuda_cflags=["-O3", "-arch=sm_90a"], verbose=False)
MU1 = True
MU1_EARLY = 1
E4BZQ = 1
_E4BQ = {}
RGN_FUSE = True


M1RMS = True
E3RW = 1



GS_ON = True
GS_NG = 1024


def _gs_dsch_ok(cfg, pt):

 B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 if _atc_pub_route(cfg) or A9_use_wide(cfg) or not (A9_DS2_ON and B <= A9_DS2_MAXB and hkv % 2 == 0 and hq == 8 * hkv):
  return False
 nsplit = -(-min(pt.shape[1] * page, window) // 128)
 dsx8c = A9_DSX8C_ON and A9_DSX8C_MINB <= B <= A9_DSX8C_MAXB
 return (not dsx8c and B < A9_DS2X_MINB and A9_DSC_ON and nsplit == 16 and B <= A9_DSC_MAXB and A9_DSCH_ON
and B * hkv <= A9_DSCH_MAXBH)


def _gs_qkv(data, state, cfg):
 x = data["attn_input"]
 st = state["proj"]
 cg = st.get("qcg", {}).get("qkv_gate")
 z = st.get("z_o")
 if (not GS_ON or cfg["tokens"] != 1 or cfg["batch"] != 1 or cfg["q_len"] != 1 or not cfg["window"] or cg is None
or "q_zr7" not in st or cg["n"] != st["qkv_gate"].shape[0] or cg["n"] <= GS_NG or tuple(x.shape) != (1, 8192)
or VJ_M.get("qkv_gate") is not None or st.get("lw0_pins", {}).get(("qkv_gate", 1)) is not None
or z is None or z["K"] != 1024 or Z_CFG.get(("o", 1)) != 1 or Q_ZR7_CFG.get(("o", 1)) is not None
or VJ_M.get("o") is not None or cfg["num_q_heads"] * cfg["head_dim"] != GS_NG
or not _gs_dsch_ok(cfg, data["page_table"])):
  return None
 if not x.is_contiguous() or x.data_ptr() % 16:
  return None
 n = cg["n"]
 nq = n - GS_NG
 buf = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
 QCG__ext.qcg_run(cg["L"][:nq], cg["C"][:nq], x, cg["tab"][:nq // 2], cg["pmax"], buf[:, :nq], cg["rbase_ptr"])
 s2 = state["gs_stream"]
 s2.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(s2):
  QCG__ext.qcg_run(cg["L"][nq:], cg["C"][nq:], x, cg["tab"][nq // 2:], cg["pmax"], buf[:, nq:], cg["rbase_ptr"] + nq)
 return buf, s2


def _gs_attn(data):

 cfg = data["config"]
 B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 pt = data["page_table"]
 nsplit = -(-min(pt.shape[1] * page, window) // 128)
 dev = data["qkv"].device
 part_o = torch.empty((B, hkv, nsplit, 8, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((B, hkv, nsplit, 8, 2), dtype=torch.float32, device=dev)
 out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
 outf = torch.empty((B, 1, hq * 64), dtype=torch.float32, device=dev)
 A9_ext.attention_dsch_ng(data["qkv"], data["positions"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"],
data["v_cache"], data["k_scale"], data["v_scale"], part_o, part_ml, out, outf, B, hq, hkv, page,
window, nsplit, float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
 return outf


def _gs_o(o, qkv, gs, state):
 torch.cuda.current_stream().wait_stream(gs[1])
 nq = qkv.shape[1] - GS_NG
 out = Z_gated_o(o, qkv[:, nq:], state["proj"])
 if out is None:
  g = qkv[:, nq:].float()
  out = _proj((o.reshape(1, -1) * (1.0 / (1.0 + torch.exp(-g)))).to(torch.bfloat16), "o", state["proj"])
 return out



TWM_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <stdint.h>
namespace twm_bfc{
__device__ __forceinline__ uint32_t su32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}

__global__ void __launch_bounds__(32)twm_kernel(const long long*__restrict__ tab,int n,int D){
extern __shared__ __align__(128)unsigned char sm[];
__shared__ __align__(8)unsigned long long mb[4];
if(threadIdx.x!=0)return;
for(int s=0;s<D;s++)asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(&mb[s])): "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
const int NB=gridDim.x;
int next=blockIdx.x,issued=0,landed=0;
unsigned ph=0;
auto issue=[&](int s){
const long long a=tab[2*next];
const unsigned b=(unsigned)tab[2*next+1];
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(&mb[s])),"r"(b): "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(su32(sm+(size_t)s*16384)),"l"(a),"r"(b),"r"(su32(&mb[s])): "memory");
next+=NB;
issued++;
};
for(int s=0;s<D&&next<n;s++)issue(s);
int s=0;
while(landed<issued){
asm volatile("{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}"
:: "r"(su32(&mb[s])),"r"((ph>>s)&1u): "memory");
ph^=1u<<s;
landed++;
if(next<n)issue(s);
s=(s+1==D)?0:s+1;
}
}
}
void twm_run(at::Tensor tab,int64_t n,int64_t nb,int64_t D){
if(n<=0||nb<=0||D<1||D>4)return;
static bool attr=false;
if(!attr){cudaFuncSetAttribute(twm_bfc::twm_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,4*16384);attr=true;}
twm_bfc::twm_kernel<<<(int)nb,32,(int)(D*16384),at::cuda::getCurrentCUDAStream()>>>((const long long*)tab.data_ptr(),(int)n,(int)D);
TORCH_CHECK(cudaGetLastError()==cudaSuccess,"twm launch");
}
"""
TWM__ext = _bg_load(name="bfc_dl_twm_f2", cpp_sources="void twm_run(at::Tensor tab, int64_t n, int64_t nb, int64_t D);",
cuda_sources=TWM_SRC, functions=["twm_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
verbose=False)
TWM_NB, TWM_D = 64, 2


def TWM_prepare(state):
 rw = state["router"]
 if not (rw.is_cuda and rw.is_contiguous() and rw.data_ptr() % 16 == 0):
  return
 base, nb = rw.data_ptr(), rw.numel() * rw.element_size()
 units = [(base + off, min(16384, nb - off)) for off in range(0, nb, 16384)]
 if any(b % 16 for _, b in units):
  return
 state["twm_tab"] = torch.tensor(units, dtype=torch.int64, device=rw.device)
 state["twm_n"] = len(units)



GSF_ON = True
_gs_qkv_d1s, _gs_attn_d1s, _gs_o_d1s = _gs_qkv, _gs_attn, _gs_o


def _gsf_fb1_ok(cfg, pt):

 return (not _atc_pub_route(cfg) and not A9_use_wide(cfg) and not cfg["window"] and cfg["q_len"] == 1 and cfg["batch"] == 1
and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and A9_PFB1_VARIANT == 3
and pt.shape[1] * cfg["page_size"] >= 4 * 32 * A9_SMS)


def _gs_qkv(data, state, cfg):
 r = _gs_qkv_d1s(data, state, cfg)
 if r is not None or not (GSF_ON and GS_ON) or cfg["window"]:
  return r
 x = data["attn_input"]
 st = state["proj"]
 cg = st.get("qcg", {}).get("qkv_gate")
 z = st.get("z_o")
 if (cfg["tokens"] != 1 or cg is None
or "q_zr7" not in st or cg["n"] != st["qkv_gate"].shape[0] or cg["n"] <= GS_NG or tuple(x.shape) != (1, 8192)
or VJ_M.get("qkv_gate") is not None or st.get("lw0_pins", {}).get(("qkv_gate", 1)) is not None
or z is None or z["K"] != 1024 or Z_CFG.get(("o", 1)) != 1 or Q_ZR7_CFG.get(("o", 1)) is not None
or VJ_M.get("o") is not None or cfg["num_q_heads"] * cfg["head_dim"] != GS_NG
or not _gsf_fb1_ok(cfg, data["page_table"])):
  return None
 if not x.is_contiguous() or x.data_ptr() % 16:
  return None
 n = cg["n"]
 nq = n - GS_NG
 buf = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
 QCG__ext.qcg_run(cg["L"][:nq], cg["C"][:nq], x, cg["tab"][:nq // 2], cg["pmax"], buf[:, :nq], cg["rbase_ptr"])
 s2 = state["gs_stream"]
 s2.wait_stream(torch.cuda.current_stream())
 with torch.cuda.stream(s2):
  QCG__ext.qcg_run(cg["L"][nq:], cg["C"][nq:], x, cg["tab"][nq // 2:], cg["pmax"], buf[:, nq:], cg["rbase_ptr"] + nq)
 return buf, s2, "div"


def _gs_o(o, qkv, gs, state):
 if len(gs) < 3 or "Z_gated_o_div" not in globals():
  return _gs_o_d1s(o, qkv, gs, state)
 torch.cuda.current_stream().wait_stream(gs[1])
 nq = qkv.shape[1] - GS_NG
 out = Z_gated_o_div(o, qkv[:, nq:], state["proj"])
 if out is None:
  g = qkv[:, nq:].float()
  out = _proj((o.reshape(1, -1) / (1.0 + torch.exp(-g))).to(torch.bfloat16), "o", state["proj"])
 return out


def _gs_attn(data):
 cfg = data["config"]
 if cfg["window"]:
  return _gs_attn_d1s(data)

 hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
 pt = data["page_table"]
 keys_max = pt.shape[1] * page
 nsub = 4
 sub = -(-keys_max // (A9_SMS * nsub))
 sub = -(-sub // 32) * 32
 nsplit = -(-keys_max // (sub * nsub))
 dev = data["qkv"].device
 part_o = torch.empty((hkv, nsplit, 8, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((hkv, nsplit, 8, 2), dtype=torch.float32, device=dev)
 out = torch.empty((1, 1, hq * 64), dtype=torch.bfloat16, device=dev)
 outf = torch.empty((1, 1, hq * 64), dtype=torch.float32, device=dev)
 A9_PFB1.fb1_ng(data["qkv"], data["cache_loc"], pt, data["seq_lens"], data["k_cache"], data["v_cache"], data["k_scale"],
data["v_scale"], part_o, part_ml, A9_PFB1_ACC, A9_PFB1_SYNC, out, outf, hq, hkv, page, sub, nsplit,
float(cfg["qk_factor"] if "qk_factor" in cfg else cfg["qk_scale_factor"]), float(cfg["sm_scale"]), A9_PFB1_VARIANT,
A9_PFB1_STAMPS)
 return outf


ER_ON = True
ER_T = (16,)
ER_RT64 = True


def _er_moe(state, ss, tokens):
 st = state["moe"]
 out = torch.empty((tokens, 4096), dtype=torch.bfloat16, device=ss.device)
 if D1_BPW and "w2U" in st:
  D1__ext.d1_big3e(ss, RMS_EPS, tokens, st["w1R"], st["w2U"], st["gs1"], st["gs2"], st["norm_w"], st["b_slot_tok"],
st["b_slot_w"], st["b_tok_slot"], st["b_meta"], st["b_xg"], st["b_inter"], st["b_y"], out, st["b_ws"],
st["b_cnt"])
  return out
 M__ext.moe_big3e(ss, RMS_EPS, tokens, st["w1R"], st["w2R"], st["gs1"], st["gs2"], st["norm_w"], st["b_slot_tok"], st["b_slot_w"],
st["b_tok_slot"], st["b_meta"], st["b_xg"], st["b_inter"], st["b_y"], out, st["b_ws"], st["b_cnt"])
 return out


def kernel_fn(data, state):
 cfg = data["config"]
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]

 rgn = RGN_FUSE and state["moe"]["fast"] and tokens <= M_BIG_MAX
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 dense = state["dense"]

 gs = _gs_qkv(data, state, cfg)
 QKB_FULL[0] = not cfg["window"]
 qkv = gs[0] if gs is not None else _proj(data["attn_input"], "qkv_gate", state["proj"])
 if PF:

  pfs = state["pf_stream"]
  pfs.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(pfs):
   po, pp = state["proj"]["o"], state["proj"]["pooler"]
   _L.prefetch2(po, po.numel() * 2, pp, min(pp.numel() * 2, PF_POOLER_BYTES))
 if RPF and tokens <= ROUTER_FP32_MAX_TOKENS and (RPF_FULL or bool(cfg["window"])) and cfg["q_len"] > 1:


  rpfs = state["pf_stream"]
  rpfs.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(rpfs):
   rw = state["router"]
   if "twm_tab" in state:
    TWM__ext.twm_run(state["twm_tab"], state["twm_n"], TWM_NB, TWM_D)
   else:
    _L.prefetch2(rw, rw.numel() * rw.element_size(), rw, 0)
 attn = (A_kernel_fn if gs is None else _gs_attn)({"qkv": qkv.view(batch, length, -1), "positions": data["positions"],
"cache_loc": data["cache_loc"], "cache_seqlens": data["cache_seqlens"],
"cu_seqlens_q": data["cu_seqlens_q"], "scheduler_metadata": data["scheduler_metadata"],
"k_cache": data["k_cache"], "v_cache": data["v_cache"], "k_scale": data["k_scale"],
"v_scale": data["v_scale"], "page_table": data["page_table"], "seq_lens": data["seq_lens"],
"config": {k2: cfg[k2] for k2 in ("batch", "q_len", "num_q_heads", "num_kv_heads", "head_dim",
"page_size", "window", "rope_theta", "qk_scale_factor",
"sm_scale", "kv_scale")}})
 o = attn.reshape(tokens, hq * d)
 attn_output = _gs_o(o, qkv, gs, state) if gs is not None else _proj(o.contiguous(), "o", state["proj"])


 split_router = tokens > ROUTER_FP32_MAX_TOKENS
 r = _boundary(data["stream"], attn_output, None, state["res1"][0], state["res1"][1], state["pre_ffn_w"],
not split_router, POST_NORM_EPS, RMS_EPS)
 ffn_input, stream = r[0], r[1]
 router_input = None if split_router else r[2]

 moe_pre = None
 prt_rgn = False
 er_res = None
 if rgn and split_router and tokens >= FUSED_PR_MIN:
  o32 = PL_mm(ffn_input, state)
  rt = state["routing"]
  if D1K_RTX:
   topk_weights, topk_ids = D1K__ext.d1k_routing_run(o32, D_EXPERT, D_EXPERT + N_EXPERTS, rt.expert_bias,
rt.router_output_multiplier, rt.route_scale,
rt.router_score_division_eps, D1K_RTX)
  else:
   topk_weights, topk_ids = R__ext.routing_hl_run(o32, D_EXPERT, D_EXPERT + N_EXPERTS, rt.expert_bias,
rt.router_output_multiplier, rt.route_scale,
rt.router_score_division_eps)
  expert_output = MN_big_norm(state["moe"], o32, True,
state["pre_expert_w"], topk_ids, topk_weights, data["local_start"], tokens)
 elif split_router and tokens >= FUSED_PR_MIN:


  n_p = D_EXPERT
  o32 = PL_mm(ffn_input, state)
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):
   logits = torch.add(o32[:, n_p:n_p + N_EXPERTS], o32[:, n_p + N_EXPERTS:])
   topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  expert_input = o32[:, :n_p].to(torch.bfloat16)
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for tensor in (topk_weights, topk_ids, o32):
    tensor.record_stream(main_stream)
    tensor.record_stream(side_stream)
 elif split_router and ER_ON and rgn and tokens in ER_T and (er_res := Q_pooler_router_er(
ffn_input, tokens, state["proj"], state["moe"], state["routing"], data["local_start"], state["pre_expert_w"],
erf=0, write_y=False, rt64=ER_RT64)) is not None:


  topk_weights, topk_ids = er_res[2], er_res[3]
 elif split_router and tokens in PRT_T and "q_prt_w" in state["proj"]:

  expert_input, logits = Q_pooler_router(ffn_input, tokens, state["proj"])
  rt = state["routing"]
  if tokens < ROUTER_FIRST_MIN and tokens not in BIG16_T:
   if PRT_T16 == "fused":
    hs_pre, topk_weights, topk_ids, lids_pre = X__ext.rms_routing_run(expert_input, state["pre_expert_w"], RMS_EPS, logits,
rt.expert_bias, rt.router_output_multiplier,
rt.route_scale, rt.router_score_division_eps,
data["local_start"])
   else:
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    side_stream.wait_stream(main_stream)
    hs_pre = _L.rmsnorm4096(expert_input, state["pre_expert_w"], RMS_EPS)
    with torch.cuda.stream(side_stream):
     topk_weights, topk_ids, lids_pre = X__ext.routing_lid_run(logits, rt.expert_bias, rt.router_output_multiplier,
rt.route_scale, rt.router_score_division_eps,
data["local_start"])
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
     for tensor in (topk_weights, topk_ids, lids_pre, logits):
      tensor.record_stream(main_stream)
      tensor.record_stream(side_stream)
   moe_pre = (hs_pre, lids_pre)
  elif PRT_T32 == "rlp":
   topk_weights, topk_ids, _lids = X__ext.routing_lid_pdl_run(logits, rt.expert_bias, rt.router_output_multiplier,
rt.route_scale, rt.router_score_division_eps, data["local_start"])
   prt_rgn = PRT_RGNPDL
  else:
   topk_weights, topk_ids = rt(None, logits, TOP_K, True)
 elif split_router and tokens >= ROUTER_FIRST_MIN:


  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  with torch.cuda.stream(side_stream):
   logits = _proj(ffn_input, "router", state["proj_side"])
   topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  expert_input = _proj(ffn_input, "pooler", state["proj"])
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for tensor in (topk_weights, topk_ids):
    tensor.record_stream(main_stream)
 elif split_router and tokens >= 32:

  logits = _proj(ffn_input, "router", state["proj"])
  topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  expert_input = _proj(ffn_input, "pooler", state["proj"])
 else:
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  if RPF and tokens <= ROUTER_FP32_MAX_TOKENS and (RPF_FULL or bool(cfg["window"])) and cfg["q_len"] > 1:
   side_stream.wait_stream(state["pf_stream"])
  expert_input = _proj(ffn_input, "pooler", state["proj"])
  rmsx = tokens >= RMSX_MIN
  m1rms = tokens == 1 and M1RMS
  if rmsx:
   hs_pre = _L.rmsnorm4096(expert_input.contiguous(), state["pre_expert_w"], RMS_EPS)
  with torch.cuda.stream(side_stream):
   if split_router:
    logits = _proj(ffn_input, "router", state["proj_side"])
   else:
    logits = (R32__ext.r32e_router(router_input.contiguous(), state["router"]) if tokens >= 5
else _L.router_fp32(router_input.contiguous(), state["router"]))
   if m1rms:
    rt = state["routing"]
    if E3RW:
     topk_weights, topk_ids, lids_pre = X__ext.routing_lid_pw2_run(logits.contiguous(), rt.expert_bias,
rt.router_output_multiplier, rt.route_scale,
rt.router_score_division_eps, data["local_start"],
state["moe"]["e3_rword"], state["moe"]["bar_m1"])
    else:
     topk_weights, topk_ids, lids_pre = X__ext.routing_lid_pdl_run(logits.contiguous(), rt.expert_bias,
rt.router_output_multiplier, rt.route_scale,
rt.router_score_division_eps, data["local_start"])
    moe_pre = ("m1rms", expert_input, lids_pre)
   elif rmsx:
    rt = state["routing"]
    rl_run = X__ext.routing_lid_pdl_run if (not split_router and tokens >= 5) else X__ext.routing_lid_run
    topk_weights, topk_ids, lids_pre = rl_run(logits.contiguous(), rt.expert_bias,
rt.router_output_multiplier, rt.route_scale,
rt.router_score_division_eps, data["local_start"])
    moe_pre = (hs_pre, lids_pre)
   else:
    topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
   for tensor in (topk_weights, topk_ids) + ((moe_pre[-1],) if (rmsx or m1rms) else ()):
    tensor.record_stream(main_stream)

 if rgn and split_router and tokens >= FUSED_PR_MIN:
  pass
 elif er_res is not None:
  expert_output = _er_moe(state, er_res[1], tokens)
 elif rgn and (tokens in (32,) or tokens in BIG16_T or (length == 1 and 20 <= tokens <= 31)):
  if PF:
   torch.cuda.current_stream().wait_stream(state["pf_stream"])
  ids32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
  tw32 = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
  expert_output = MN_big_norm(state["moe"], expert_input.contiguous(), 2 if prt_rgn else False, state["pre_expert_w"],
ids32.contiguous(), tw32.contiguous(), data["local_start"], tokens)
 else:
  _E4BQ["stream"] = stream if (E4BZQ and tokens == 1) else None
  _E4BQ["acc"] = None
  try:
   expert_output, unp_pre = _moe_block(data, state, expert_input, topk_ids, topk_weights, tokens, moe_pre)
  finally:
   _E4BQ["stream"] = None
  return _ffn_tail(state, stream, expert_output, tokens, topk_ids, unp_pre)
 return _ffn_tail(state, stream, expert_output, tokens, topk_ids)


def _moe_block(data, state, expert_input, topk_ids, topk_weights, tokens, moe_pre=None):

 prenorm = None
 if moe_pre is not None and moe_pre[0] == "m1rms":
  hs, local_ids, prenorm = moe_pre[1].contiguous(), moe_pre[2], (state["pre_expert_w"], RMS_EPS)
 elif moe_pre is not None:
  hs, local_ids = moe_pre
 else:
  ids32 = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
  hs, local_ids = _L.rms_ids(expert_input.contiguous(), state["pre_expert_w"], RMS_EPS, ids32.contiguous(),
data["local_start"])
 if PF:
  torch.cuda.current_stream().wait_stream(state["pf_stream"])

 moe_in = {"hidden_states": hs, "topk_ids": local_ids,
"topk_weights": topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32),
"config": {"bs": tokens, "d_hidden": D_EXPERT, "d_expert": D_EXPERT, "n_experts": N_EXPERTS,
"local_start": 0, "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": "ep8"}}
 unp = None
 if prenorm is not None:
  moe_in["prenorm"] = prenorm
  if MU1:
   unp = torch.empty((1, UNPOOL_SLICE), dtype=torch.bfloat16, device=hs.device)
   moe_in["unpool"] = (state["proj"]["unpooler"], unp)
   bqst, bqa = _E4BQ.get("stream"), state.get("e4_bzq")
   if (bqst is not None and bqa is not None and bqst.dtype == torch.float32 and bqst.numel() == 8192
and UNPOOL_SLICE == 1024):
    moe_in["bzq"] = (bqst.contiguous().view(-1), state["res2"][0].contiguous(), state["res2"][1].contiguous(),
state["post_ffn_w"].contiguous(), bqa)
 if True:

  expert_output = M_kernel_fn(moe_in, state["moe"])
 else:
  expert_output = _experts(moe_in["hidden_states"], topk_weights, local_ids, state)
 if unp is not None and not moe_in.get("unpool_done"):
  unp = None
 if unp is not None and moe_in.get("bzq_done"):
  _E4BQ["acc"] = moe_in["bzq"][4]
 return expert_output, unp


def _ffn_tail(state, stream, expert_output, tokens, topk_ids, ffn_pre=None):
 if ffn_pre is not None:
  ffn_output = ffn_pre
 elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
  ffn_output = _proj(expert_output, "unpooler", state["proj"])
 else:
  if tokens == 128:
   _QCZ_PF[0] = (stream, state["post_ffn_w"], state["res2"][0], state["res2"][1], state["next_attn_w"])
  ffn_output = _proj(expert_output, "unpooler", state["proj"])
  _QCZ_PF[0] = None


 bqa, _E4BQ["acc"] = _E4BQ.get("acc"), None
 if bqa is not None and ffn_pre is not None and tokens == 1:
  r = B__ext.boundary2zq(stream.contiguous(), ffn_output.contiguous(), state["post_ffn_w"], state["res2"][0], state["res2"][1],
state["next_attn_w"], False, POST_NORM_EPS, RMS_EPS, bqa)
 else:
  r = _boundary(stream, ffn_output.contiguous(), state["post_ffn_w"], state["res2"][0], state["res2"][1],
state["next_attn_w"], False, POST_NORM_EPS, RMS_EPS)
 next_attn_input, stream = r[0], r[1]
 return next_attn_input, stream, topk_ids



_LICENSE_VJEUX = r"""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""


# ======================= BEGIN vjeux okc-2026 f35a41e muse_attention_decode.py (Apache-2.0; changes listed in the license block at the top of this file) =======================


from typing import TypedDict

import torch



_vj_HEAD_DIM = 64
_vj_Q_HEADS_PER_PAIR = 16
_vj_SUPPORTED_Q_LENS = (1, 8)
_vj_MAX_BATCH = 512
_vj_MAX_REQUEST_PAIRS = 4096


_vj_TILE_KEYS = 64
_vj_INDEX_LIMIT = 1 << 31


_vj_WORKSPACE_MIN_ROWS = 1 << 15

_vj_LOG2E = 1.4426950408889634



_vj_COOP_BIT = 1
_vj_PDL_BIT = 16



_vj_PLAN_HEADROOM_NUM = 21
_vj_PLAN_HEADROOM_DEN = 22


class _vj_Config(TypedDict):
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


class _vj_Inputs(TypedDict):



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
 config: _vj_Config


_vj_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace{

__device__ __noinline__ void spin_fail(){__trap();}
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)
template<int L,bool F>
struct Cfg{
static constexpr int NT=(L==1)?128:256;


static constexpr bool WS=F;
static constexpr int NP=WS?128:0;
static constexpr int NTX=NT+NP;
static constexpr int MINB=2;

static constexpr int BASEREGS=(65536/(2*NTX))/8*8>255?248:(65536/(2*NTX))/8*8;
static constexpr int PREGS=(L==1)?56:32;
static constexpr int CREGS=((BASEREGS*NTX-PREGS*NP)/(NT>0?NT:1))/8*8>248
?248:((BASEREGS*NTX-PREGS*NP)/(NT>0?NT:1))/8*8;


static constexpr int STAGES=F?((L==1)?3:4):3;


static_assert(!WS||(NP%8==0&&NP>=8&&64%(NP>=8?NP/8:1)==0),
"producer threads must cover a tile in whole passes");
};
constexpr int TILE=64;
constexpr int STAGES=4;
constexpr int ROWB=128;
constexpr int STAGE_BYTES=TILE*ROWB;
constexpr int IDX_SLOTS=2*STAGES;
constexpr int MAXB=512;
constexpr int MAXSEG=64;

struct Params{
const __nv_bfloat16*qkv;
const int*seq_lens;
const int64_t*cache_loc;
uint8_t*k_cache;
uint8_t*v_cache;
const int*page_table;
const float*k_scale;
const float*v_scale;
const float*inv_freq;
__nv_bfloat16*out;
float*ws_acc;
float*ws_l;
int*ws_cnt;
int B,Hq,Hkv,P,max_pages,window,rope,n_splits,flat,nc;
long long*dbg;
int cs,ncl;
int ld_qkv,row_bytes;
float scale_log2;
int coop;
int lp;
int lrb;
int off32;
unsigned ns_magic;
};

__device__ __forceinline__ uint32_t smem_u32(const void*p){
return(uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst,const void*src,int src_bytes){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst),"l"(src),"r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst,const void*src,int src_bytes,bool pred){

asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
::"r"(dst),"l"(src),"r"(src_bytes),"r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst),"l"(src));
}
__device__ __forceinline__ void cp_commit(){asm volatile("cp.async.commit_group;\n" ::);}
template<int N>
__device__ __forceinline__ void cp_wait(){asm volatile("cp.async.wait_group %0;\n" ::"n"(N));}


__device__ __forceinline__ void mbar_fence_init(){
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t*bar,int bytes){
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(bytes): "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t*bar,int count){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(count): "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t*bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)): "memory");
}

__device__ __forceinline__ void mbar_wait_full(uint64_t*bar,int parity){
asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
::"r"(smem_u32(bar)),"r"(parity): "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t*bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)): "memory");
}

__device__ __forceinline__ void bulk_load(void*dst,const void*src,int bytes,uint64_t*bar){
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
::"r"(smem_u32(dst)),"l"(src),"r"(bytes),"r"(smem_u32(bar)): "memory");
}

__device__ __forceinline__ void cp_async16_zero(uint32_t dst,const void*any_src){
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst),"l"(any_src));
}


__device__ __forceinline__ void bar_sync_n(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id),"r"(n): "memory");}
__device__ __forceinline__ void bar_arrive_n(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id),"r"(n): "memory");}
__device__ __forceinline__ void wgsync(int wg){
asm volatile("bar.sync %0, 128;\n" ::"r"(3+wg): "memory");
}
template<bool WS,int NT>
__device__ __forceinline__ void csync(){
if constexpr(WS)asm volatile("bar.sync 1, %0;\n" ::"n"(NT): "memory");
else __syncthreads();
}

__device__ __forceinline__ float ex2(float x){
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));
return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d): "r"(a),"r"(b),"r"(sel));
return d;
}

__device__ __forceinline__ uint32_t cvt2h(uint32_t x){
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d): "r"(x));
return d;
}

__device__ __forceinline__ uint32_t cvt2(uint32_t x){
uint32_t d;
asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d): "r"(x));
return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo,float hi){
__half2 h=__floats2half2_rn(lo,hi);
return*reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t ex2h2(float lo,float hi){
return pack_h2(ex2(lo),ex2(hi));
}


__device__ __forceinline__ float pr8(float x){
return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x){
return(uint8_t)__nv_cvt_float_to_fp8(x,__NV_SATFINITE,__NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float*c,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint32_t b0,uint32_t b1){
asm volatile(
"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
"{%0,%1,%2,%3};\n"
: "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t*p){return*reinterpret_cast<const uint4*>(p);}
__device__ __forceinline__ uint2 lds64(const uint8_t*p){return*reinterpret_cast<const uint2*>(p);}


__device__ __forceinline__ void load_v_frags(const uint8_t*V,int kb,int hk,int g,int tig,uint32_t*b0,
uint32_t*b1){
const int ch=hk*4+(g>>1),off=(g&1)*8;
const int k0=kb+2*tig;
const uint2 v0=lds64(V+k0*ROWB+((ch^(k0&7))<<4)+off);
const uint2 v1=lds64(V+(k0+1)*ROWB+((ch^((k0+1)&7))<<4)+off);
const uint2 v2=lds64(V+(k0+8)*ROWB+((ch^((k0+8)&7))<<4)+off);
const uint2 v3=lds64(V+(k0+9)*ROWB+((ch^((k0+9)&7))<<4)+off);
uint32_t x;
x=prmt(v0.x,v1.x,0x5140);b0[0]=cvt2(x);b0[1]=cvt2h(x);
x=prmt(v0.x,v1.x,0x7362);b0[2]=cvt2(x);b0[3]=cvt2h(x);
x=prmt(v0.y,v1.y,0x5140);b0[4]=cvt2(x);b0[5]=cvt2h(x);
x=prmt(v0.y,v1.y,0x7362);b0[6]=cvt2(x);b0[7]=cvt2h(x);
x=prmt(v2.x,v3.x,0x5140);b1[0]=cvt2(x);b1[1]=cvt2h(x);
x=prmt(v2.x,v3.x,0x7362);b1[2]=cvt2(x);b1[3]=cvt2h(x);
x=prmt(v2.y,v3.y,0x5140);b1[4]=cvt2(x);b1[5]=cvt2h(x);
x=prmt(v2.y,v3.y,0x7362);b1[6]=cvt2(x);b1[7]=cvt2h(x);
}



__device__ __forceinline__ void gpu_fence(){
__threadfence();
}
__device__ __forceinline__ void red_f32(float*a,float x){
asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a),"f"(x): "memory");
}
__device__ __forceinline__ void red_v4(float*a,float x,float y,float z,float w){
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a),"f"(x),"f"(y),"f"(z),"f"(w): "memory");
}


__device__ __forceinline__ void ldsm_x4_t(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3): "r"(addr));
}


__device__ __forceinline__ void stsm_x4(uint32_t addr,uint32_t r0,uint32_t r1,uint32_t r2,uint32_t r3){
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr),"r"(r0),"r"(r1),"r"(r2),"r"(r3)
: "memory");
}



#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP


__device__ __forceinline__ void fence_proxy_async(){
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence(){
asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit(){
asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template<int N>
__device__ __forceinline__ void wgmma_wait(){
asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");
}
__device__ __forceinline__ void reg_fence(float&r){asm volatile("" : "+f"(r)::"memory");}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr){
return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
uint64_t desc,int scale_d){
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc),"r"(scale_d));
}

__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float*d,uint64_t da,uint64_t db,int scale_d){
asm volatile(
"{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"%32, %33, p, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "l"(da),"l"(db),"r"(scale_d));
}




__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr){
return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);
}


__device__ __forceinline__ void vjd_wgmma_m64n64k32_e4m3(float*d,const uint32_t*a,uint64_t desc){
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
"{%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}

__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float*d,float*e,const uint32_t*a,uint64_t desc){
asm volatile(
"{\n"
"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
"{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
"%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
"{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
"+f"(e[0]),"+f"(e[1]),"+f"(e[2]),"+f"(e[3])
: "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}


__device__ __forceinline__ int fdiv_i(int x,int d){

const float rd=__fdividef(1.f,__int2float_rn(d));
int q=__float2int_rz(__int2float_rn(x)*rd);
const int r=x-q*d;
q+=(r>=d)-(r<0);
return q;
}


__device__ __forceinline__ float sigm(float x){
return __fdividef(1.f,1.f+__expf(-x));
}


__device__ __forceinline__ void pdl_wait(){
asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents(){


asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}


typedef int ix_t;
__device__ __forceinline__ const uint8_t*cache_row(const uint8_t*base,const Params&p,int64_t row,int col_bytes){
if(p.off32)return base+(((uint32_t)row<<p.lrb)+(uint32_t)col_bytes);
return base+row*p.row_bytes+col_bytes;
}


template<int N,int NTH,class F>
__device__ __forceinline__ void tfor(int tid,F&&f){
#pragma unroll
for(int e0=0;e0<N;e0+=NTH){
const int e=e0+tid;
if((N%NTH)==0||e<N)f(e);
}
}

__device__ __forceinline__ uint32_t e4m3x4f(float x0,float x1,float x2,float x3){
uint16_t lo,hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo): "f"(x0),"f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi): "f"(x2),"f"(x3));
return(uint32_t)lo|((uint32_t)hi<<16);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01,uint32_t h23){
__half2_raw a,b;
a.x=(unsigned short)(h01&0xffffu);a.y=(unsigned short)(h01>>16);
b.x=(unsigned short)(h23&0xffffu);b.y=(unsigned short)(h23>>16);
const uint32_t lo=__nv_cvt_halfraw2_to_fp8x2(a,__NV_SATFINITE,__NV_E4M3);
const uint32_t hi=__nv_cvt_halfraw2_to_fp8x2(b,__NV_SATFINITE,__NV_E4M3);
return(lo&0xffffu)|(hi<<16);
}


__device__ __forceinline__ float quad_max(float v){
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
return v;
}
__device__ __forceinline__ float quad_sum(float v){
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
return v;
}
__device__ __forceinline__ float oct_sum(float v){
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
v+=__shfl_xor_sync(0xffffffffu,v,4);
return v;
}


__device__ __forceinline__ int cl_rank(const Params&p){
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return(int)r;
}
__device__ __forceinline__ int cl_gid(const Params&p){
return(blockIdx.z*gridDim.y+blockIdx.y)*(gridDim.x/p.cs)+blockIdx.x/p.cs;
}
__device__ __forceinline__ void cl_sync(const Params&p,int phase){
asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

__device__ __forceinline__ float4 cl_ld4(const Params&p,const float*local,int rank,int off_floats,int region_floats){
uint32_t a=smem_u32(local+off_floats),r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));
float4 v;
asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w): "r"(r));
return v;
}
__device__ __forceinline__ float cl_ld1(const Params&p,const float*local,int rank,int off_floats,int region_floats){
uint32_t a=smem_u32(local+off_floats),r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r): "r"(a),"r"(rank));
float v;
asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v): "r"(r));
return v;
}

template<int L,bool F>
struct Smem{
uint8_t k[Cfg<L,F>::STAGES*STAGE_BYTES];
uint8_t v[Cfg<L,F>::STAGES*STAGE_BYTES];
uint64_t mbar[8];
uint64_t pbar[4];
int pgc;
int dbgn;
int vidx;
alignas(128)int pidx[4][80];
uint64_t full[8];
uint64_t empty[8];
uint64_t vtf[2];
uint64_t vte[2];
uint64_t qdone;
int claim[2];
int nxt[4][2];
int idx[2*Cfg<L,F>::STAGES*TILE];




alignas(1024)uint8_t kvq[(L==1)?L*16*64*2:18432];

alignas(1024)uint8_t q8s[(L==8)?8192:16];
__device__ __forceinline__ __nv_bfloat16*qst(){return reinterpret_cast<__nv_bfloat16*>(kvq);}
__nv_bfloat16 kvst[L*4*64];
__nv_bfloat16 gst[L*4*64];
uint8_t kn[L*ROWB];
uint8_t vn[L*ROWB];
float cs[L*32];
float sn[L*32];
float ifreq[32];
float scl[4];
long long cloc[L];
int flag;
int sense;
int cum[F?MAXB+1:1];
int seg[F?MAXSEG:1][3];
int nseg;
int fcs,fce;


int pseg[F?MAXSEG:1][3];
int pnseg,pchunk;
int dq[F?16:1][4];
uint64_t dqf[F?16:1];
uint64_t dqe[F?16:1];
};




template<int L,typename SM>
__device__ __noinline__ bool cluster_multi(const Params&p,SM&S,const int CS,const int rank,const int RPC,
const int row0,const int bp,float*RB,float*RL){
constexpr int NT=Cfg<L,false>::NT;
const int tid=threadIdx.x;
bool fin=true;
const int clu=fdiv_i(blockIdx.x,CS);
const int copy=clu-fdiv_i(clu,p.nc)*p.nc;
for(int e=tid;e<RPC*16;e+=NT){
const int row=row0+(e>>4);
float*acc=p.ws_acc+((ix_t)(bp*p.nc+copy)*L*16+row)*64+(e&15)*4;
const float4 a= *reinterpret_cast<const float4*>(&RB[e*4]);
red_v4(acc,a.x,a.y,a.z,a.w);
}
for(int e=tid;e<RPC;e+=NT)red_f32(p.ws_l+(bp*p.nc+copy)*L*16+row0+e,RL[e]);
__threadfence();
__syncthreads();
if(tid==0){

const int old=atomicAdd(p.ws_cnt+bp*CS+rank,1);
S.flag=(old==p.ncl-1);
}
__syncthreads();
fin=S.flag;
if(fin){
__threadfence();
for(int e=tid;e<RPC*16;e+=NT){
const int row=row0+(e>>4);
constexpr int NCM=4;
float4 v[NCM];
#pragma unroll
for(int c=0;c<NCM;++c)
if(c<p.nc)v[c]=__ldcg(reinterpret_cast<const float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4));
float4 a=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
for(int c=0;c<NCM;++c){
if(c<p.nc){
a.x+=v[c].x;a.y+=v[c].y;a.z+=v[c].z;a.w+=v[c].w;
*reinterpret_cast<float4*>(p.ws_acc+((ix_t)(bp*p.nc+c)*L*16+row)*64+(e&15)*4)=make_float4(0.f,0.f,0.f,0.f);
}
}
*reinterpret_cast<float4*>(&RB[e*4])=a;
}
for(int e=tid;e<RPC;e+=NT){
float a=0.f;
for(int c=0;c<p.nc;++c){
float*lw=p.ws_l+(bp*p.nc+c)*L*16+row0+e;
a+=__ldcg(lw);
*lw=0.f;
}
RL[e]=a;
}
if(tid==0)p.ws_cnt[bp*CS+rank]=0;
__syncthreads();
}
return fin;
}





template<int L,typename SM>
__device__ __forceinline__ void cluster_finish(const Params&p,SM&S,const int b,const int pair,
const int n_keys,const int chunk){
constexpr int NT=Cfg<L,false>::NT;
constexpr int STAGES=Cfg<L,false>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
const int tid=threadIdx.x;
const int CS=p.cs,rank=cl_rank(p);
const int RPC=fdiv_i(L*16,CS);
const int pairs=p.Hkv>>1;
const int bp=b*pairs+pair;

float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;
float*RB=PL+1024;
float*RL=RB+RPC*64;
constexpr int REGION=L*16*64+1024;
cl_sync(p,1);

const int row0=rank*RPC;
if constexpr(L==1){


const int TOT0=RPC*17*CS;
const int lcs=31-__clz(CS);
#pragma unroll 1
int TOT=TOT0;


for(int k0=0;k0<TOT;k0+=2*NT){
float4 v[2];
#pragma unroll
for(int u=0;u<2;++u){
const int k=k0+u*NT+tid;
const int item=k>>lcs,q=k&(CS-1);
const int rl=item/17,slot=item-rl*17;
v[u]=make_float4(0.f,0.f,0.f,0.f);
if(k<TOT){
if(slot<16)v[u]=cl_ld4(p,PB,q,(row0+rl)*64+slot*4,REGION);
else v[u].x=cl_ld1(p,PL,q,row0+rl,REGION);
}
}
#pragma unroll
for(int u=0;u<2;++u){
for(int off=1;off<CS;off<<=1){
v[u].x+=__shfl_xor_sync(0xffffffffu,v[u].x,off);
v[u].y+=__shfl_xor_sync(0xffffffffu,v[u].y,off);
v[u].z+=__shfl_xor_sync(0xffffffffu,v[u].z,off);
v[u].w+=__shfl_xor_sync(0xffffffffu,v[u].w,off);
}
const int k=k0+u*NT+tid;
const int item=k>>lcs,q=k&(CS-1);
const int rl=item/17,slot=item-rl*17;
if(k<TOT&&q==0){
if(slot<16)*reinterpret_cast<float4*>(&RB[(rl*16+slot)*4])=v[u];
else RL[rl]=v[u].x;
}
}
}
}else
{

for(int e=tid;e<RPC*16;e+=NT){
const int off=(row0+(e>>4))*64+(e&15)*4;
const bool lrow=(e&15)==0;
float4 a=make_float4(0.f,0.f,0.f,0.f);
float la=0.f;
#pragma unroll 1
for(int q0=0;q0<CS;q0+=4){
float4 v[4];
float lv[4];
#pragma unroll
for(int u=0;u<4;++u){
v[u]=cl_ld4(p,PB,q0+u,off,REGION);
lv[u]=lrow?cl_ld1(p,PL,q0+u,row0+(e>>4),REGION):0.f;
}
#pragma unroll
for(int u=0;u<4;++u){a.x+=v[u].x;a.y+=v[u].y;a.z+=v[u].z;a.w+=v[u].w;la+=lv[u];}
}
*reinterpret_cast<float4*>(&RB[e*4])=a;
if(lrow)RL[e>>4]=la;
}

}

cl_sync(p,2);

bool fin=true;
if(p.ncl>1){
fin=cluster_multi<L>(p,S,CS,rank,RPC,row0,bp,RB,RL);
}
if(fin){


const float vscale=S.scl[1];
for(int eb=tid-(tid&31);eb<RPC*16;eb+=NT){
const int e=eb+(tid&31);
const bool act=e<RPC*16;
const int rl=act?(e>>4):0,c4=e&15;
const int row=row0+rl;
const int j=row>>4,hh=row&15;
const float lsum=act?RL[rl]:0.f;
const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;
const float4 a=act? *reinterpret_cast<const float4*>(&RB[e*4]):make_float4(0.f,0.f,0.f,0.f);
float y[4]={pr8(a.x*inv),pr8(a.y*inv),pr8(a.z*inv),pr8(a.w*inv)};
float ss=y[0]*y[0]+y[1]*y[1]+y[2]*y[2]+y[3]*y[3];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
ss+=__shfl_xor_sync(0xffffffffu,ss,8);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const uint2 graw= *reinterpret_cast<const uint2*>(&S.gst[rl*64+c4*4]);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
uint2 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int k=0;k<2;++k){
const float2 gt=__bfloat1622float2(g2[k]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*k]*rn*s0,y[2*k+1]*rn*s1);
ow[k]= *reinterpret_cast<uint32_t*>(&r2);
}
if(act)*reinterpret_cast<uint2*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+c4*4)=ov;
}

}
}


template<int L,typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params&p,SM&S,const int b,const int pair){
constexpr int NT=Cfg<L,false>::NT;
constexpr int STAGES=Cfg<L,false>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
const int RPC=fdiv_i(L*16,p.cs),row0=cl_rank(p)*RPC;
for(int e=threadIdx.x;e<RPC*8;e+=NT){
const int rl=e>>3,ch=e&7;
const int row=row0+rl,j=row>>4,hh=row&15;
cp_async16(smem_u32(&S.gst[rl*64+ch*8]),
p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+ch*8,16);
}
}





template<int L>
__device__ __forceinline__ void sum_copies(const Params&p,const int bp,const int j,const int hh,const int part,
const bool act,float(&y)[8],float&lsum){
if(p.nc==1){
if(act){
float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
const float4 xa=__ldcg(reinterpret_cast<const float4*>(acc));
const float4 xb=__ldcg(reinterpret_cast<const float4*>(acc)+1);
const float lc=__ldcg(p.ws_l+(bp*L+j)*16+hh);
y[0]+=xa.x;y[1]+=xa.y;y[2]+=xa.z;y[3]+=xa.w;
y[4]+=xb.x;y[5]+=xb.y;y[6]+=xb.z;y[7]+=xb.w;
lsum+=lc;
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
if(part==0)p.ws_l[(bp*L+j)*16+hh]=0.f;
}
return;
}
if(p.nc==8){
if(act){
float4 xa[8],xb[8];
float lc[8];
#pragma unroll
for(int c=0;c<8;++c){
const float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;
xa[c]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[c]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
lc[c]=__ldcg(p.ws_l+((bp*8+c)*L+j)*16+hh);
}
#pragma unroll
for(int c=0;c<8;++c){
y[0]+=xa[c].x;y[1]+=xa[c].y;y[2]+=xa[c].z;y[3]+=xa[c].w;
y[4]+=xb[c].x;y[5]+=xb[c].y;y[6]+=xb[c].z;y[7]+=xb[c].w;
lsum+=lc[c];
float*acc=p.ws_acc+((ix_t)((bp*8+c)*L+j)*16+hh)*64+part*8;
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
if(part==0)p.ws_l[((bp*8+c)*L+j)*16+hh]=0.f;
}
}
return;
}
#pragma unroll 1
for(int c0=0;c0<p.nc;c0+=4){
float4 xa[4],xb[4];
float lc[4];
#pragma unroll
for(int u=0;u<4;++u){
const int c=c0+u;
xa[u]=make_float4(0.f,0.f,0.f,0.f);
xb[u]=make_float4(0.f,0.f,0.f,0.f);
lc[u]=0.f;
if(act&&c<p.nc){
const float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;
xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
lc[u]=__ldcg(p.ws_l+((bp*p.nc+c)*L+j)*16+hh);
}
}
#pragma unroll
for(int u=0;u<4;++u){
const int c=c0+u;
if(act&&c<p.nc){
y[0]+=xa[u].x;y[1]+=xa[u].y;y[2]+=xa[u].z;y[3]+=xa[u].w;
y[4]+=xb[u].x;y[5]+=xb[u].y;y[6]+=xb[u].z;y[7]+=xb[u].w;
lsum+=lc[u];
float*acc=p.ws_acc+((ix_t)((bp*p.nc+c)*L+j)*16+hh)*64+part*8;
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
if(part==0)p.ws_l[((bp*p.nc+c)*L+j)*16+hh]=0.f;
}
}
}
}







#define VJG_WIN 80.f
__device__ __forceinline__ float vjg_f8(const uint32_t v){
const __half_raw h=__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(v&0xffu),__NV_E4M3);
return __half2float(__half(h));
}




template<int L>
__device__ __forceinline__ void vjg_exact(const Params&p,const int b,const int pair,const int j,const int hh,
const int part,const float vscale,float(&y)[8]){
const unsigned gm=0xFFu<<(threadIdx.x&24u);
const uint4 qw= *reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(16*pair+hh)*64+part*8);
const __nv_bfloat162*q2=reinterpret_cast<const __nv_bfloat162*>(&qw);
float q[8],ss=0.f;
#pragma unroll
for(int e=0;e<4;++e){
const float2 f=__bfloat1622float2(q2[e]);
q[2*e]=f.x;
q[2*e+1]=f.y;
ss+=f.x*f.x+f.y*f.y;
}
ss+=__shfl_xor_sync(gm,ss,1);
ss+=__shfl_xor_sync(gm,ss,2);
ss+=__shfl_xor_sync(gm,ss,4);
const float rq=rsqrtf(ss*(1.f/64.f)+1e-5f);
const int pos=__ldg(p.seq_lens+b)+j;
#pragma unroll
for(int e=0;e<4;++e){
float a0=q[2*e]*rq,a1=q[2*e+1]*rq;
if(p.rope){
const float ang=(float)pos*__ldg(p.inv_freq+part*4+e);
const float kq=rintf(ang*0.15915493667125702f);
float rr=fmaf(-kq,6.25f,ang);
rr=fmaf(-kq,0.03318530693650246f,rr);
rr=fmaf(-kq,2.430837753308879e-10f,rr);
float sv,cv;
__sincosf(rr,&sv,&cv);
const float t0=a0*cv-a1*sv;
a1=a0*sv+a1*cv;
a0=t0;
}
q[2*e]=a0;
q[2*e+1]=a1;
}
const float sl2=p.scale_log2*__ldg(p.k_scale);
const int lo=p.window?max(0,pos+1-p.window):0;
const int col=(2*pair+(hh>>3))*64+part*8;
const int*pt=p.page_table+(ix_t)b*p.max_pages;
const int pm=(1<<p.lp)-1;
float m= -INFINITY,l=0.f,o[8];
#pragma unroll
for(int e=0;e<8;++e)o[e]=0.f;
for(int t=lo;t<=pos;++t){
const int64_t row=((int64_t)__ldg(pt+(t>>p.lp))<<p.lp)+(t&pm);
const uint2 kw=__ldcg(reinterpret_cast<const uint2*>(cache_row(p.k_cache,p,row,col)));
float s=0.f;
#pragma unroll
for(int e=0;e<4;++e)s+=q[e]*vjg_f8(kw.x>>(8*e))+q[4+e]*vjg_f8(kw.y>>(8*e));
s+=__shfl_xor_sync(gm,s,1);
s+=__shfl_xor_sync(gm,s,2);
s+=__shfl_xor_sync(gm,s,4);
s*=sl2;
const uint2 vw=__ldcg(reinterpret_cast<const uint2*>(cache_row(p.v_cache,p,row,col)));
if(s>m){
const float a=ex2(m-s);
l*=a;
#pragma unroll
for(int e=0;e<8;++e)o[e]*=a;
m=s;
}
const float w=ex2(s-m);
l+=w;
#pragma unroll
for(int e=0;e<4;++e){
o[e]+=w*vjg_f8(vw.x>>(8*e));
o[4+e]+=w*vjg_f8(vw.y>>(8*e));
}
}
const float inv=l>0.f?__fdividef(vscale,l):0.f;
#pragma unroll
for(int e=0;e<8;++e)y[e]=o[e]*inv;
}



template<int L,int NT>
__device__ __forceinline__ void fin_nc1(const Params&p,const int b,const int pair,const int bp,const float vscale,
const int dry){
const int tid=threadIdx.x;


constexpr int PASSES=L*16/(NT/8);
constexpr int GP=PASSES>=2?2:1;
const int part=tid&7;
#pragma unroll 1
for(int p0=0;p0<PASSES;p0+=GP){
float4 xa[GP],xb[GP];
float lc[GP];
uint4 graw[GP];
#pragma unroll
for(int u=0;u<GP;++u){
const int rr=(p0+u)*(NT/8)+(tid>>3);
const int j=rr>>4,hh=rr&15;
const float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
xa[u]=__ldcg(reinterpret_cast<const float4*>(acc));
xb[u]=__ldcg(reinterpret_cast<const float4*>(acc)+1);
lc[u]=__ldcg(p.ws_l+(bp*L+j)*16+hh);
graw[u]= *reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);
}
#pragma unroll
for(int u=0;u<GP;++u){
const int rr=(p0+u)*(NT/8)+(tid>>3);
const int j=rr>>4,hh=rr&15;
float*acc=p.ws_acc+((ix_t)(bp*L+j)*16+hh)*64+part*8;
if(!dry){
*reinterpret_cast<float4*>(acc)=make_float4(0.f,0.f,0.f,0.f);
*(reinterpret_cast<float4*>(acc)+1)=make_float4(0.f,0.f,0.f,0.f);
if(part==0)p.ws_l[(bp*L+j)*16+hh]=0.f;
}
const float inv=lc[u]>0.f?__fdividef(vscale,lc[u]):0.f;
float y[8]={pr8(xa[u].x*inv),pr8(xa[u].y*inv),pr8(xa[u].z*inv),pr8(xa[u].w*inv),
pr8(xb[u].x*inv),pr8(xb[u].y*inv),pr8(xb[u].z*inv),pr8(xb[u].w*inv)};
if(!(lc[u]<=3.0e38f))vjg_exact<L>(p,b,pair,j,hh,part,vscale,y);
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=y[e]*y[e];
ss=oct_sum(ss);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
uint4 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){
const float2 gt=__bfloat1622float2(g2[e]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);
ow[e]= *reinterpret_cast<uint32_t*>(&r2);
}
if(!dry)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}
}
}



template<int L,int NT,bool PTR,class SM>
__device__ __noinline__ bool ws_patch_ni(SM*Sp,int i,int st,int start,int seq,int end,int tid){
SM&S= *Sp;
const int t0=start+i*TILE;
const int lo=max(t0,seq),hi=min(t0+TILE,end);
if(lo<hi){
for(int e=tid;e<(hi-lo)*8;e+=NT){
const int pos=lo+(e>>3),c=e&7,r=pos-t0;
const int sw=((c^(r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);
*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);
}
if(L==8)fence_proxy_async();
}
return lo<hi;
}

template<int L,bool FLAT,int ROLE,int MODE=0>
__device__ __forceinline__ bool segment(const Params&p,Smem<L,FLAT>&S,const int b_,const int pair_,const bool first,
const int start_,const int end_,const int seq_,const int n_keys_,
const int copy_,const int chunk_,const int tb_=0,const int seq_real_=0,
const bool skip_init_=false){




#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
const int b=UNI(b_),pair=UNI(pair_),start=UNI(start_),end=UNI(end_),seq=UNI(seq_);
const int n_keys=UNI(n_keys_),copy=UNI(copy_),chunk=UNI(chunk_),tb=UNI(tb_);
#undef UNI







constexpr bool ONE= !FLAT&&(MODE&4)!=0;
const bool M_CL= !FLAT&&((MODE&3)==0?p.cs>1:(MODE&3)==2);
const bool M_COOP=(MODE&3)==0?p.coop!=0:(MODE&3)==3;
constexpr int NT=Cfg<L,FLAT>::NT;
constexpr int STAGES=Cfg<L,FLAT>::STAGES;

constexpr int IDX_SLOTS=2*STAGES;
constexpr bool WS=Cfg<L,FLAT>::WS;


const int tid=threadIdx.x,lane=tid&31,warp=__shfl_sync(0xffffffffu,tid>>5,0);
const int g=lane>>2,tig=lane&3;
const int split=first?0:1;
const int pairs=p.Hkv>>1;
const int bp=b*pairs+pair;
const int ntiles=ONE?1:(end-start+TILE-1)/TILE;

if constexpr(WS){
constexpr int NP=Cfg<L,FLAT>::NP;
constexpr int PR=NP/8;
constexpr int PK=TILE/PR;
if(!skip_init_){
if(ROLE==2&&tid==0){
for(int st=0;st<STAGES;++st){
mbar_init_n(&S.full[st],NP);
mbar_init_n(&S.empty[st],NT);
}

mbar_fence_init();
}
__syncthreads();
}
if constexpr(ROLE==1){


const int q=tid-NT;
const int ch=q&7,r0=q>>3;
const int*ptr=p.page_table+(ix_t)b*p.max_pages;
const int cache_end=min(end,seq);
int pg[PK];
static_assert(PR%8==0,"PFAST: the swizzle chunk is the same for all of a thread's rows");
const bool pfast=p.off32&&p.lp==0;
const uint32_t pcol=(uint32_t)(pair*128+ch*16);
const uint32_t pso=r0*ROWB+((ch^(r0&7))<<4);

constexpr bool TMAPG_ON=(L==1);

constexpr int PS=4,PD=3;
int pgb=0;
if constexpr(TMAPG_ON){

if(q==0){
for(int st=0;st<PS;++st)mbar_init_n(&S.pbar[st],1);
mbar_fence_init();
}
asm volatile("bar.sync 2, %0;\n" ::"n"(NP): "memory");

}


const long long pt_total=(long long)p.B*p.max_pages;
const long long pt_lim=(pt_total+3)& -4;
auto fetch_pages=[&](int x){
if(q==0&&x<ntiles){
const int slot=(pgb+x)%PS;
const long long e0=(long long)b*p.max_pages+((start+x*TILE)>>p.lp);
const long long w0=e0& -4;
const long long w1=min(pt_lim,(e0+64+3)& -4);
const int bytes=(int)(w1-w0)*4;
mbar_expect_tx(&S.pbar[slot],bytes);
bulk_load(&S.pidx[slot][0],p.page_table+w0,bytes,&S.pbar[slot]);
}
};
if constexpr(TMAPG_ON){
for(int x=0;x<PD;++x)fetch_pages(x);
}
auto load_pages_t=[&](int x,int*dst){
const int slot=(pgb+x)%PS;
mbar_wait_full(&S.pbar[slot],((pgb+x)/PS)&1);
const int fp=(start+x*TILE)>>p.lp;
const int dl=(int)(((long long)b*p.max_pages+fp)&3);
#pragma unroll
for(int k=0;k<PK;++k){
const int pos=start+x*TILE+r0+PR*k;
dst[k]=(pos<cache_end)?S.pidx[slot][(pos>>p.lp)-fp+dl]:0;
}
};
auto load_pages=[&](int x,int*dst){
#pragma unroll
for(int k=0;k<PK;++k){
const int pos=start+x*TILE+r0+PR*k;
dst[k]=(x<ntiles&&pos<cache_end)?__ldg(ptr+(pos>>p.lp)):0;
}
};
if constexpr(!TMAPG_ON)load_pages(0,pg);



for(int x=0;x<ntiles;++x){
const int st=(tb+x)%STAGES;
int pgn[PK];
if constexpr(TMAPG_ON){
fetch_pages(x+PD);
load_pages_t(x,pg);
}else{
load_pages(x+1,pgn);
}
if(tb+x>=STAGES)mbar_wait_full(&S.empty[st],(((tb+x)/STAGES)-1)&1);
const uint32_t kb=smem_u32(S.k+st*STAGE_BYTES),vb=smem_u32(S.v+st*STAGE_BYTES);


if(pfast&&start+x*TILE+TILE<=cache_end){
#pragma unroll
for(int k=0;k<PK;++k){
const uint32_t off=((uint32_t)pg[k]<<p.lrb)+pcol;
cp_async16(kb+pso+k*(PR*ROWB),p.k_cache+off,16);
cp_async16(vb+pso+k*(PR*ROWB),p.v_cache+off,16);
}
}else
#pragma unroll
for(int k=0;k<PK;++k){
const int r=r0+PR*k;
const int pos=start+x*TILE+r;
const uint32_t so=r*ROWB+((ch^(r&7))<<4);
if(pos<cache_end){
if(p.off32){
const uint32_t off=((((uint32_t)pg[k]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+ch*16);
cp_async16(kb+so,p.k_cache+off,16);
cp_async16(vb+so,p.v_cache+off,16);
}else
{
const int64_t off=(((int64_t)pg[k]<<p.lp)+(pos&(p.P-1)))*p.row_bytes+pair*128+ch*16;
cp_async16(kb+so,p.k_cache+off,16);
cp_async16(vb+so,p.v_cache+off,16);
}
}else if(pos>=end){
cp_async16_zero(kb+so,p.k_cache);
cp_async16_zero(vb+so,p.v_cache);
}
}
cp_async_mbar_arrive(&S.full[st]);

PROF_TILE;
if constexpr(TMAPG_ON){
asm volatile("bar.sync 2, %0;\n" ::"n"(NP): "memory");
}else{
#pragma unroll
for(int k=0;k<PK;++k)pg[k]=pgn[k];
}
}


PROF_DUMP;

cp_wait<0>();
__syncthreads();

return true;
}
}
if constexpr(ROLE!=1){

const int prow=tid>>1,phalf=tid&1;
const int*pt_row=p.page_table+(ix_t)b*p.max_pages;
const int part=tid&7;




const int cchunk=tid&7,crow0=tid>>3;
constexpr int RPP=NT/8;
auto issue_kv=[&](int x,bool with_new){
const int st=x%STAGES;
const int*idxs= &S.idx[(x%IDX_SLOTS)*TILE];
bool generic=false;


if(with_new&&p.off32&&p.lp==0&&start+x*TILE+TILE<=min(end,seq)){

const uint32_t kst=smem_u32(S.k+st*STAGE_BYTES),vst=smem_u32(S.v+st*STAGE_BYTES);
const uint32_t col=(uint32_t)(pair*128+cchunk*16);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){
const int r=crow0+RPP*k;
const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);
const uint32_t off=((uint32_t)idxs[r]<<p.lrb)+col;
cp_async16(kst+so,p.k_cache+off,16);
cp_async16(vst+so,p.v_cache+off,16);
}
return;
}
#pragma unroll
for(int k=0;k<TILE/RPP;++k){
const int r=crow0+RPP*k;
const int pos=start+x*TILE+r;
const int sw=((cchunk^(r&7))<<4);
uint8_t*dk=S.k+st*STAGE_BYTES+r*ROWB+sw;
uint8_t*dv=S.v+st*STAGE_BYTES+r*ROWB+sw;
if(pos<end&&pos<seq){
if(p.off32){
const uint32_t off=((((uint32_t)idxs[r]<<p.lp)+(uint32_t)(pos&(p.P-1)))<<p.lrb)+(uint32_t)(pair*128+cchunk*16);
cp_async16(smem_u32(dk),p.k_cache+off,16);
cp_async16(smem_u32(dv),p.v_cache+off,16);
}else
{
const int64_t row=((int64_t)idxs[r]<<p.lp)+(pos&(p.P-1));
const int64_t off=row*p.row_bytes+pair*128+cchunk*16;
cp_async16(smem_u32(dk),p.k_cache+off,16);
cp_async16(smem_u32(dv),p.v_cache+off,16);
}
}else if(pos<end){
if(with_new){
*reinterpret_cast<uint4*>(dk)= *reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);
*reinterpret_cast<uint4*>(dv)= *reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);
generic=true;
}
}else{
*reinterpret_cast<uint4*>(dk)=make_uint4(0,0,0,0);
*reinterpret_cast<uint4*>(dv)=make_uint4(0,0,0,0);
}
}
if(L==8&&generic)fence_proxy_async();
};
auto issue_idx=[&](int y){
if(phalf==0&&prow<TILE&&y<ntiles){
const int pos=start+y*TILE+prow;
if(pos<end&&pos<seq)cp_async4(smem_u32(&S.idx[(y%IDX_SLOTS)*TILE+prow]),pt_row+(pos>>p.lp));
}
};

auto ws_patch=[&](int i,int st){
const int t0=start+i*TILE;
const int lo=max(t0,seq),hi=min(t0+TILE,end);
if(lo<hi){
for(int e=tid;e<(hi-lo)*8;e+=NT){
const int pos=lo+(e>>3),c=e&7,r=pos-t0;
const int sw=((c^(r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);
*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);
}
if(L==8)fence_proxy_async();
}
return lo<hi;
};
auto ws_acquire=[&](int i,int st){
mbar_wait_full(&S.full[st],((tb+i)/STAGES)&1);
const int t0=start+i*TILE;
const int lo=max(t0,seq),hi=min(t0+TILE,end);
if(lo<hi){
for(int e=tid;e<(hi-lo)*8;e+=NT){
const int pos=lo+(e>>3),c=e&7,r=pos-t0;
const int sw=((c^(r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+c*16);
*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+c*16);
}
if(L==8)fence_proxy_async();
}
return lo<hi;
};


int tidL=tid,partL=part;
constexpr int QPASS=L*16/RPP;
const bool has_new=end>seq;
constexpr int KPASS=(L*4+RPP-1)/RPP;
constexpr bool QDIR=L==8&& !WS;
constexpr bool IDXF= !WS;
{
if constexpr(!WS){
#pragma unroll
for(int y=0;y<STAGES-1;++y)issue_idx(y);
}
cp_commit();
if(!WS&&(MODE&8)){

asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
partL=tidL&7;
}

pdl_wait();

tfor<L*16*8,NT>(tidL,[&](int e){
const int rr=e>>3,ch=e&7;
const int j=rr>>4,hh=rr&15;
cp_async16(smem_u32(&S.qst()[rr*64+ch*8]),p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(16*pair+hh)*64+ch*8,16);
});
if(has_new){
tfor<L*4*8,NT>(tidL,[&](int e){
const int rr=e>>3,ch=e&7;
const int kind=rr/(2*L),jj=(rr%(2*L))>>1,hh=rr&1;
const int col=(kind==0?p.Hq:p.Hq+p.Hkv)*64+(2*pair+hh)*64+ch*8;
cp_async16(smem_u32(&S.kvst[rr*64+ch*8]),p.qkv+(ix_t)(b*L+jj)*p.ld_qkv+col,16);
});
}
if(M_CL)cluster_stage_gate<L>(p,S,b,pair);

if(tidL<8)cp_async16(smem_u32(&S.ifreq[tidL*4]),p.inv_freq+tidL*4,16);
else if(tidL==8)cp_async4(smem_u32(&S.scl[0]),p.k_scale);
else if(tidL==9)cp_async4(smem_u32(&S.scl[1]),p.v_scale);
else if(!FLAT&&M_COOP&&tidL==10)
cp_async4(smem_u32(&S.sense),p.ws_cnt+24576+bp);
else if(tidL>=16&&tidL<16+L){
const int jj=tidL-16;
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])),"l"(p.cache_loc+b*L+jj));
}
cp_commit();
if(split==0&&(FLAT|| !M_CL)){
tfor<L*16,NT>(tidL,[&](int e){
const __nv_bfloat16*gp=p.qkv+(ix_t)(b*L+(e>>4))*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+(e&15))*64;
asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
});
}




cp_wait<IDXF?1:0>();
csync<WS,NT>();
if constexpr(!FLAT&&(MODE&8)!=0){



if(seq_real_!=seq){
cp_wait<0>();
__syncthreads();
return false;
}
}
if constexpr(!WS){
constexpr int PRE=STAGES-1;
bool one=false;



if(ONE&&p.off32&&p.lp==0){
one=true;
const uint32_t kst=smem_u32(S.k),vst=smem_u32(S.v);
const uint32_t col=(uint32_t)(pair*128+cchunk*16);
const int cend=min(end,seq);
#pragma unroll
for(int k=0;k<TILE/RPP;++k){
const int r=crow0+RPP*k;
const uint32_t so=r*ROWB+((cchunk^(r&7))<<4);




const int pr=start+r;
const bool cached=pr<cend;
const bool doit=cached||pr>=end;
const uint32_t off=((uint32_t)S.idx[r]<<p.lrb)+col;
cp_async16_pred(kst+so,p.k_cache+off,cached?16:0,doit);
cp_async16_pred(vst+so,p.v_cache+off,cached?16:0,doit);

}
#pragma unroll
for(int k=0;k<STAGES-1;++k)cp_commit();
}
if(!one){
#pragma unroll
for(int k=0;k<STAGES-1;++k){
if(k<PRE&&k<ntiles)issue_kv(k,false);
issue_idx(k+STAGES-1);
if(k<PRE-1||k==STAGES-2)cp_commit();
}
}
}
}

if constexpr(IDXF){
cp_wait<STAGES-1>();
csync<WS,NT>();
}

if(p.rope){
tfor<L*32,NT>(tidL,[&](int e){
const int j=e>>5,i=e&31;
const float ang=(float)(seq+j)*S.ifreq[i];
float sv,cv;



const float kq=rintf(ang*0.15915493667125702f);
float rr=fmaf(-kq,6.25f,ang);
rr=fmaf(-kq,0.03318530693650246f,rr);
rr=fmaf(-kq,2.430837753308879e-10f,rr);
__sincosf(rr,&sv,&cv);
S.cs[e]=cv;
S.sn[e]=sv;
});
}
csync<WS,NT>();

const float kscale=S.scl[0],vscale=S.scl[1];
const float sl2=p.scale_log2*kscale;

if constexpr(QDIR){


constexpr int RP4=NT/4;
constexpr int QP4=L*16/RP4;
const int q4=tidL&3;
#pragma unroll
for(int ps=0;ps<QP4;++ps){
const int rr=ps*RP4+(tidL>>2);
const int j=rr>>4,hh=rr&15;
const uint4 qa= *reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16]);
const uint4 qb= *reinterpret_cast<const uint4*>(&S.qst()[rr*64+q4*16+8]);
const __nv_bfloat162*ha=reinterpret_cast<const __nv_bfloat162*>(&qa);
const __nv_bfloat162*hb=reinterpret_cast<const __nv_bfloat162*>(&qb);
float x[16];
#pragma unroll
for(int e=0;e<4;++e){
const float2 fa=__bfloat1622float2(ha[e]);
const float2 fb=__bfloat1622float2(hb[e]);
x[2*e]=fa.x;x[2*e+1]=fa.y;
x[8+2*e]=fb.x;x[8+2*e+1]=fb.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<16;++e)ss+=x[e]*x[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<16;++e)x[e]*=r;
if(p.rope){
#pragma unroll
for(int e=0;e<8;++e){
const int i=q4*8+e;
const float c=S.cs[j*32+i],sn=S.sn[j*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}
const int hk4=hh>>3,gg4=hh&7;
const int r4=j*8+gg4,kb=q4*16;
*reinterpret_cast<uint4*>(S.q8s+hk4*4096+r4*64+(((kb>>4)^((r4>>1)&3))<<4))=
make_uint4(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]),
e4m3x4f(x[8],x[9],x[10],x[11]),e4m3x4f(x[12],x[13],x[14],x[15]));
}
}else
#pragma unroll
for(int ps=0;ps<QPASS;++ps){
const int rr=ps*RPP+(tidL>>3);
const int j=rr>>4,hh=rr&15;
const uint4 qv= *reinterpret_cast<const uint4*>(&S.qst()[rr*64+partL*8]);
const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&qv);
float x[8];
#pragma unroll
for(int e=0;e<4;++e){
const float2 f=__bfloat1622float2(h2[e]);
x[2*e]=f.x;
x[2*e+1]=f.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=x[e]*x[e];
ss=oct_sum(ss);
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]*=r;
if(p.rope){
#pragma unroll
for(int e=0;e<4;++e){
const int i=partL*4+e;
const float c=S.cs[j*32+i],sn=S.sn[j*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}

uint4 qw;
uint32_t*qwp=reinterpret_cast<uint32_t*>(&qw);


const float qsc=(L==8)?1.f:sl2;
const int hk=hh>>3,gg=hh&7;
if constexpr(QDIR){


const int r=j*8+gg,kb=partL*8;
*reinterpret_cast<uint2*>(S.q8s+hk*4096+r*64+(((kb>>4)^((r>>1)&3))<<4)+(kb&15))=
make_uint2(e4m3x4f(x[0],x[1],x[2],x[3]),e4m3x4f(x[4],x[5],x[6],x[7]));
continue;
}
#pragma unroll
for(int e=0;e<4;++e)qwp[e]=pack_h2(x[2*e]*qsc,x[2*e+1]*qsc);
if constexpr(L==1){const uint32_t t1=qwp[1];qwp[1]=qwp[2];qwp[2]=t1;}
if constexpr(WS){
*reinterpret_cast<uint4*>(S.kvq+rr*128+partL*16)=qw;
}else{
uint8_t*qs=(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;
*reinterpret_cast<uint4*>(qs+(j*8+gg)*128+partL*16)=qw;
}
}
if constexpr(QDIR)fence_proxy_async();

if(has_new){
#pragma unroll
for(int ps=0;ps<KPASS;++ps){
const int rr=ps*RPP+(tidL>>3);
const bool live=rr<L*4;
const int kind=rr/(2*L);
const int jj=(rr%(2*L))>>1,hh=rr&1;
float x[8];
const uint4 kvv=live? *reinterpret_cast<const uint4*>(&S.kvst[rr*64+partL*8]):make_uint4(0,0,0,0);
const __nv_bfloat162*h2=reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
for(int e=0;e<4;++e){
const float2 f=__bfloat1622float2(h2[e]);
x[2*e]=f.x;
x[2*e+1]=f.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss+=x[e]*x[e];
ss=oct_sum(ss);
float sc;
if(kind==0){
const float r=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]*=r;
if(p.rope&&live){
#pragma unroll
for(int e=0;e<4;++e){
const int i=partL*4+e;
const float c=S.cs[jj*32+i],sn=S.sn[jj*32+i];
const float a0=x[2*e],a1=x[2*e+1];
x[2*e]=a0*c-a1*sn;
x[2*e+1]=a0*sn+a1*c;
}
}
sc=__fdividef(1.f,kscale);
}else{
sc=__fdividef(1.f,vscale);
}
if(live){
uint32_t w0=0,w1=0;
#pragma unroll
for(int e=0;e<4;++e){
w0|=(uint32_t)to_e4m3(x[e]*sc)<<(8*e);
w1|=(uint32_t)to_e4m3(x[4+e]*sc)<<(8*e);
}
uint8_t*dst=(kind==0?S.kn:S.vn)+jj*ROWB+hh*64+partL*8;
*reinterpret_cast<uint2*>(dst)=make_uint2(w0,w1);
const int pos=seq+jj;
if(pos>=start&&pos<end){
const int64_t row=S.cloc[jj];
uint8_t*g8=const_cast<uint8_t*>(cache_row(kind==0?p.k_cache:p.v_cache,p,row,(2*pair+hh)*64+partL*8));
*reinterpret_cast<uint2*>(g8)=make_uint2(w0,w1);
}
}
}
}
csync<WS,NT>();
if(!WS&&has_new){

for(int x=0;x<(STAGES-1)&&x<ntiles;++x){
const int st=x%STAGES;
#pragma unroll
for(int k=0;k<TILE/RPP;++k){
const int r=crow0+RPP*k;
const int pos=start+x*TILE+r;
if(pos>=seq&&pos<end){
const int sw=((cchunk^(r&7))<<4);
*reinterpret_cast<uint4*>(S.k+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.kn+(pos-seq)*ROWB+cchunk*16);
*reinterpret_cast<uint4*>(S.v+st*STAGE_BYTES+r*ROWB+sw)= *reinterpret_cast<const uint4*>(S.vn+(pos-seq)*ROWB+cchunk*16);
}
}
}
if(L==8)fence_proxy_async();
}



constexpr int MT=1;
constexpr int NROW=(L==1)?1:2;

const int hk=__shfl_sync(0xffffffffu,(L==1)?(warp&1):((warp&7)>>2),0);
const int wsub=__shfl_sync(0xffffffffu,(L==1)?(warp>>1):(warp&3),0);
const int wgi=hk;
float o[MT][8][4];
#pragma unroll
for(int mt=0;mt<MT;++mt)
#pragma unroll
for(int t=0;t<8;++t)
#pragma unroll
for(int e=0;e<4;++e)o[mt][t][e]=0.f;
float m_r[NROW],l_r[NROW];
#pragma unroll
for(int r=0;r<NROW;++r){m_r[r]= -INFINITY;l_r[r]=0.f;}

const int lo_all=(L==1|| !p.window)?start:max(start,seq+(L-1)-p.window+1);
const int hi_all=__shfl_sync(0xffffffffu,min(end-1,seq),0);

if constexpr(L==1){


uint32_t qa[4][2];
{
const uint8_t*qs=WS?S.kvq+hk*8*128:(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;
const uint4 l0= *reinterpret_cast<const uint4*>(qs+g*128+32*tig);
const uint4 l1= *reinterpret_cast<const uint4*>(qs+g*128+32*tig+16);

qa[0][0]=l0.x;qa[0][1]=l0.y;qa[1][0]=l0.z;qa[1][1]=l0.w;
qa[2][0]=l1.x;qa[2][1]=l1.y;qa[3][0]=l1.z;qa[3][1]=l1.w;
}

for(int i=0;i<ntiles;++i){
if constexpr(WS){
if(ws_acquire(i,(tb+i)%STAGES))csync<WS,NT>();
}else{
cp_wait<STAGES-2>();
__syncthreads();
if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);
issue_idx(i+2*STAGES-2);
cp_commit();
}

const uint8_t*K=S.k+((tb+i)%STAGES)*STAGE_BYTES;
const uint8_t*V=S.v+((tb+i)%STAGES)*STAGE_BYTES;
const int t0=start+i*TILE;
const bool interior=(t0>=lo_all)&&(t0+TILE-1<=hi_all);

float s[4][4];
uint32_t kw[4][4];
#pragma unroll
for(int nt=0;nt<4;++nt){
const int key=32*wsub+8*nt+g;
const uint4 kb=lds128(K+key*ROWB+(((hk*4+tig)^(key&7))<<4));
kw[nt][0]=kb.x;kw[nt][1]=kb.y;kw[nt][2]=kb.z;kw[nt][3]=kb.w;
}
#pragma unroll
for(int nt=0;nt<4;++nt){
float se[4]={0.f,0.f,0.f,0.f},so[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int h=0;h<2;++h){
mma_f16(se,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h]),cvt2h(kw[nt][2*h]));
mma_f16(so,qa[2*h][0],qa[2*h][1],qa[2*h+1][0],qa[2*h+1][1],cvt2(kw[nt][2*h+1]),cvt2h(kw[nt][2*h+1]));
}
s[nt][0]=se[0]+so[2];s[nt][1]=se[1]+so[3];s[nt][2]=0.f;s[nt][3]=0.f;
}
if(!interior){
#pragma unroll
for(int nt=0;nt<4;++nt)
#pragma unroll
for(int e=0;e<2;++e){
const int pos=t0+32*wsub+8*nt+2*tig+e;
if(pos>=end)s[nt][e]= -INFINITY;
}
}
float mx= -INFINITY;
#pragma unroll
for(int nt=0;nt<4;++nt)mx=fmaxf(mx,fmaxf(s[nt][0],s[nt][1]));
mx=quad_max(mx);
const float m_new=fmaxf(m_r[0],mx);
if(m_new!= -INFINITY){
const float alpha=ex2(m_r[0]-m_new);
m_r[0]=m_new;
float ls=0.f;
#pragma unroll
for(int nt=0;nt<4;++nt)
#pragma unroll
for(int e=0;e<2;++e){
const float pv=ex2(s[nt][e]-m_new);
s[nt][e]=pv;
ls+=pv;
}
if constexpr(ONE){
l_r[0]=ls;
}else{
l_r[0]=l_r[0]*alpha+ls;
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alpha;o[0][t][1]*=alpha;}
}
#pragma unroll
for(int ks=0;ks<2;++ks){
uint32_t b0[8],b1[8];
load_v_frags(V,32*wsub+16*ks,hk,g,tig,b0,b1);
const uint32_t a0=pack_h2(s[2*ks][0],s[2*ks][1]);
const uint32_t a2=pack_h2(s[2*ks+1][0],s[2*ks+1][1]);
#pragma unroll
for(int t=0;t<8;++t)mma_f16(o[0][t],a0,0u,a2,0u,b0[t],b1[t]);
}
}
if constexpr(WS){
__syncwarp();
mbar_arrive(&S.empty[(tb+i)%STAGES]);
}
PROF_TILE;
}
PROF_DUMP;
pdl_launch_dependents();
}else{



uint8_t*V16=S.kvq;
uint32_t qa8[2][4];
if constexpr(!QDIR){
const uint8_t*qs=(hk?S.v:S.k)+(STAGES-1)*STAGE_BYTES;
const int r0=16*wsub+g,r1=r0+8;

const uint8_t*q0=WS?S.kvq+((r0>>3)*16+hk*8+(r0&7))*128:qs+r0*128;
const uint8_t*q1=WS?S.kvq+((r1>>3)*16+hk*8+(r1&7))*128:qs+r1*128;
#pragma unroll
for(int ks=0;ks<2;++ks){
#pragma unroll
for(int hf=0;hf<2;++hf){
const int dofs=(32*ks+16*hf+4*tig)*2;
const uint2 lo= *reinterpret_cast<const uint2*>(q0+dofs);
const uint2 hi= *reinterpret_cast<const uint2*>(q1+dofs);
qa8[ks][2*hf]=pack_e4m3x4(lo.x,lo.y);
qa8[ks][2*hf+1]=pack_e4m3x4(hi.x,hi.y);
}
}

#pragma unroll
for(int ks=0;ks<2;++ks)
#pragma unroll
for(int hf=0;hf<2;++hf){
const int kb=32*ks+16*hf+4*tig;
*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r0*64+(((kb>>4)^((r0>>1)&3))<<4)+(kb&15))=
qa8[ks][2*hf];
*reinterpret_cast<uint32_t*>(S.q8s+hk*4096+r1*64+(((kb>>4)^((r1>>1)&3))<<4)+(kb&15))=
qa8[ks][2*hf+1];
}
fence_proxy_async();


}
float cr[2]={0.f,0.f};
const float ssc=sl2;

float thr[2]={0.f,0.f};
float lacc[4]={0.f,0.f,0.f,0.f};
bool first=true;

float*oz= &o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(oz[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);

const int ckey=tid>>2,cq=tid&3;


const int vwq=warp&3,vq=lane&3,vw=lane>>2;
const uint32_t vsel0=(vw>=4)?0x7531u:0x6420u,vsel1=(vw>=4)?0x6420u:0x7531u;
const int vr0=(vw>=4)?1:0;



const uint32_t vt_off0=128*vw+((vwq^(vw&3))<<4)+4*vq+64*vr0;
const uint32_t vt_off1=128*vw+((vwq^(vw&3))<<4)+4*vq+64*(1-vr0);
const int vkey_t=16*vwq+8*((lane>>3)&1)+(lane&7);
const uint32_t vld_off0=vkey_t*ROWB+(((4*hk+0+((lane>>3)>>1))^(lane&7))<<4);



const int stj=lane&7,stm=lane>>3;
const uint32_t vst_off=1024*(stm>>1)+128*stj+64*((stm&1)^(stj>>2))+((vwq^(stj&3))<<4);

constexpr bool STSM_ON= !FLAT;


uint32_t pa[2][4]={{0u,0u,0u,0u},{0u,0u,0u,0u}};




constexpr bool LSYNCN= !WS&& !FLAT;
constexpr bool LSYNC=WS;
int st_c=tb%STAGES;
uint32_t ph_c=(uint32_t)(tb/STAGES)&1u;


const uint32_t qlo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.q8s)+hk*4096)>>4)|0x10000u,0);
const uint32_t klo0=__shfl_sync(0xffffffffu,(uint32_t)((smem_u32(S.k)+hk*64)>>4)|0x10000u,0);
const uint64_t qdesc0=((uint64_t)((512>>4)|(2u<<30))<<32)|qlo0;
const uint32_t vsrc0=smem_u32(S.v);
uint8_t*vtb_c=S.kvq+hk*4608;
const uintptr_t vtb_x=uintptr_t(S.kvq+hk*4608)^uintptr_t(S.kvq+(2+hk)*4608);
uint64_t vdesc_c=desc_sw64(smem_u32(S.kvq+hk*4608));
const uint64_t vdesc_x=vdesc_c^desc_sw64(smem_u32(S.kvq+(2+hk)*4608));
const int i_new=seq>start?(seq-start)/TILE:0;

uint32_t i_lo=0,i_span=0;





uint32_t r_lo=0x7fffffffu,r_span=0u;
if constexpr(WS){
const int hi2=min(end-1,seq-1);
const int a=(lo_all-start+TILE-1)/TILE;
const int z=hi2-(TILE-1)-start;
const int bz=z>=0?z/TILE: -1;
r_lo=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)a:0x7fffffffu,0);
r_span=__shfl_sync(0xffffffffu,bz>=a?(uint32_t)(bz-a):0u,0);
}




int i_cur=0,cnt2=0;

const int nit=ntiles;
constexpr int UNR8=WS?2:1;

#pragma unroll (UNR8)
for(int jj=0;jj<nit;++jj){
const int i=jj;

if constexpr(WS){


bool patched;

mbar_wait_full(&S.full[st_c],ph_c);
patched=((uint32_t)i-r_lo>r_span)&&(i>=i_new)&&ws_patch_ni<L,NT,false>(&S,i,st_c,start,seq,end,tid);


if(patched||i==0)csync<WS,NT>();


}else{
cp_wait<STAGES-2>();
__syncthreads();
}



const int st=st_c;

float s[32];
wgmma_fence();

const uint32_t kl=klo0+(uint32_t)(st*(STAGE_BYTES>>4));
const uint64_t kd=((uint64_t)((1024>>4)|(1u<<30))<<32)|kl;
const uint64_t kd2=((uint64_t)((1024>>4)|(1u<<30))<<32)|(kl+2u);
const uint64_t qd2=((uint64_t)((512>>4)|(2u<<30))<<32)|(qlo0+2u);

wgmma_m64n64k32_e4m3_ss(s,qdesc0,kd,0);
wgmma_m64n64k32_e4m3_ss(s,qd2,kd2,1);

wgmma_commit();
if constexpr(!WS){
if(i+STAGES-1<ntiles)issue_kv(i+STAGES-1,true);
issue_idx(i+2*STAGES-2);
cp_commit();
}
if constexpr(FLAT){


wgmma_wait<1>();
#pragma unroll
for(int e=0;e<8;++e)asm volatile("" : "+r"(pa[e>>2][e&3]));
float*od0= &o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od0[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
}
uint8_t*V16t=V16+0;

uint8_t*vtb=vtb_c;





const uint32_t vsrc=vsrc0+st*STAGE_BYTES;
#pragma unroll
for(int u=0;u<2;++u){
uint32_t r0,r1,r2,r3;
ldsm_x4_t(vsrc+(u?(vld_off0^32u):vld_off0),r0,r1,r2,r3);

if constexpr(STSM_ON){
stsm_x4(smem_u32(vtb)+vst_off+2048*u,prmt(r0,r1,vsel0),prmt(r0,r1,vsel1),prmt(r2,r3,vsel0),
prmt(r2,r3,vsel1));
}else{
#pragma unroll
for(int g2=0;g2<2;++g2){
const uint32_t R0=g2?r2:r0,R1=g2?r3:r1;
const uint32_t w0=prmt(R0,R1,vsel0),w1=prmt(R0,R1,vsel1);
*reinterpret_cast<uint32_t*>(vtb+vt_off0+1024*(2*u+g2))=w0;
*reinterpret_cast<uint32_t*>(vtb+vt_off1+1024*(2*u+g2))=w1;
}
}
}
if(!LSYNC&& !LSYNCN)fence_proxy_async();

if(LSYNC||LSYNCN){
}else wgsync(wgi);

wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(s[e]);

#pragma unroll
for(int e=0;e<8;++e)asm volatile("" : "+r"(pa[e>>2][e&3]));

if constexpr(WS){
mbar_arrive(&S.empty[st]);
}


const bool common_t=WS&&((uint32_t)i-r_lo<=r_span);
const int t0=start+i*TILE;
const bool interior=common_t||((t0>=lo_all)&&(t0+TILE-1<=hi_all));
if(!interior){
#pragma unroll
for(int hf=0;hf<2;++hf){
const int pj=seq+2*wsub+hf;
const int vlo=p.window?max(start,pj-p.window+1):start;
const int vhi=min(end-1,pj);
#pragma unroll
for(int nt=0;nt<8;++nt)
#pragma unroll
for(int e=0;e<2;++e){
const int pos=t0+8*nt+2*tig+e;
if(pos<vlo||pos>vhi)s[4*nt+2*hf+e]= -INFINITY;
}
}
}



constexpr bool PCHK=WS;
const bool chk=PCHK&& !first;
float mlo= -INFINITY,mhi= -INFINITY;
if(!chk){
#pragma unroll
for(int nt=0;nt<8;++nt){
mlo=fmaxf(mlo,fmaxf(s[4*nt],s[4*nt+1]));
mhi=fmaxf(mhi,fmaxf(s[4*nt+2],s[4*nt+3]));
}
}


if(!chk){
mlo*=ssc;
mhi*=ssc;
}
float dlo,dhi;
if(first){
mlo=quad_max(mlo);mhi=quad_max(mhi);

dlo=(mlo== -INFINITY)?0.f:mlo;
dhi=(mhi== -INFINITY)?0.f:mhi;
cr[0]=dlo;cr[1]=dhi;

first=false;
}else{
dlo=cr[0];dhi=cr[1];
if(!PCHK&&__any_sync(0xffffffffu,(mlo>cr[0]+8.f||mhi>cr[1]+8.f))){

mlo=quad_max(mlo);mhi=quad_max(mhi);

const float nlo=fmaxf(mlo,cr[0]),nhi=fmaxf(mhi,cr[1]);
const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);

#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}
lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;
cr[0]=nlo;cr[1]=nhi;
dlo=nlo;dhi=nhi;

}
}




constexpr bool PK2=PCHK;
if constexpr(PK2){


float tlo=0.f,thi=0.f;
auto pack2=[&](){
tlo=0.f;thi=0.f;
#pragma unroll
for(int kk=0;kk<2;++kk){
const float*sv=s+16*kk;
{const float a0=ex2(fmaf(sv[0],ssc,-dlo)),a1=ex2(fmaf(sv[1],ssc,-dlo)),a2=ex2(fmaf(sv[4],ssc,-dlo)),a3=ex2(fmaf(sv[5],ssc,-dlo));
pa[kk][0]=e4m3x4f(a0,a1,a2,a3);tlo+=(a0+a1)+(a2+a3);}
{const float a0=ex2(fmaf(sv[2],ssc,-dhi)),a1=ex2(fmaf(sv[3],ssc,-dhi)),a2=ex2(fmaf(sv[6],ssc,-dhi)),a3=ex2(fmaf(sv[7],ssc,-dhi));
pa[kk][1]=e4m3x4f(a0,a1,a2,a3);thi+=(a0+a1)+(a2+a3);}
{const float a0=ex2(fmaf(sv[8],ssc,-dlo)),a1=ex2(fmaf(sv[9],ssc,-dlo)),a2=ex2(fmaf(sv[12],ssc,-dlo)),a3=ex2(fmaf(sv[13],ssc,-dlo));
pa[kk][2]=e4m3x4f(a0,a1,a2,a3);tlo+=(a0+a1)+(a2+a3);}
{const float a0=ex2(fmaf(sv[10],ssc,-dhi)),a1=ex2(fmaf(sv[11],ssc,-dhi)),a2=ex2(fmaf(sv[14],ssc,-dhi)),a3=ex2(fmaf(sv[15],ssc,-dhi));
pa[kk][3]=e4m3x4f(a0,a1,a2,a3);thi+=(a0+a1)+(a2+a3);}
}
};
pack2();
if(chk){

constexpr uint32_t PB=0x07070707u;
const uint32_t ov=((pa[0][0]+PB)|(pa[0][1]+PB)|(pa[0][2]+PB)|(pa[0][3]+PB)|
(pa[1][0]+PB)|(pa[1][1]+PB)|(pa[1][2]+PB)|(pa[1][3]+PB))&0x80808080u;
if(__any_sync(0xffffffffu,ov!=0u)){


float hlo= -INFINITY,hhi= -INFINITY;
#pragma unroll
for(int nt=0;nt<8;++nt){
hlo=fmaxf(hlo,fmaxf(s[4*nt],s[4*nt+1]));
hhi=fmaxf(hhi,fmaxf(s[4*nt+2],s[4*nt+3]));
}
hlo=quad_max(hlo)*ssc;
hhi=quad_max(hhi)*ssc;
const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);
const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}
lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;
cr[0]=nlo;cr[1]=nhi;
dlo=nlo;dhi=nhi;
pack2();
}
}
lacc[0]+=tlo;lacc[2]+=thi;
float*odk= &o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(odk[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("" : "+r"(pa[e>>2][e&3]));
if constexpr(LSYNC){
fence_proxy_async();
wgsync(wgi);
}
wgmma_fence();

vjd_wgmma_m64n64k32_e4m3(odk,pa[0],vdesc_c);
vjd_wgmma_m64n64k32_e4m3(odk,pa[1],vdesc_c+2);

wgmma_commit();
}
#pragma unroll
for(int kk=0;kk<(PK2?0:2);++kk){
const float*sv=s+16*kk;
#define EXQ(x, q) ex2(x)
bool rchk=chk;

float hlo_s=0.f,hhi_s=0.f;
#pragma unroll 1
for(;;){
hlo_s=0.f;hhi_s=0.f;
{const float a0=EXQ(fmaf(sv[0],ssc,-dlo),0),a1=EXQ(fmaf(sv[1],ssc,-dlo),1),a2=EXQ(fmaf(sv[4],ssc,-dlo),2),a3=EXQ(fmaf(sv[5],ssc,-dlo),3);
pa[kk][0]=e4m3x4f(a0,a1,a2,a3);hlo_s+=(a0+a1)+(a2+a3);}
{const float a0=EXQ(fmaf(sv[2],ssc,-dhi),0),a1=EXQ(fmaf(sv[3],ssc,-dhi),1),a2=EXQ(fmaf(sv[6],ssc,-dhi),2),a3=EXQ(fmaf(sv[7],ssc,-dhi),3);
pa[kk][1]=e4m3x4f(a0,a1,a2,a3);hhi_s+=(a0+a1)+(a2+a3);}
{const float a0=EXQ(fmaf(sv[8],ssc,-dlo),0),a1=EXQ(fmaf(sv[9],ssc,-dlo),1),a2=EXQ(fmaf(sv[12],ssc,-dlo),2),a3=EXQ(fmaf(sv[13],ssc,-dlo),3);
pa[kk][2]=e4m3x4f(a0,a1,a2,a3);hlo_s+=(a0+a1)+(a2+a3);}
{const float a0=EXQ(fmaf(sv[10],ssc,-dhi),0),a1=EXQ(fmaf(sv[11],ssc,-dhi),1),a2=EXQ(fmaf(sv[14],ssc,-dhi),2),a3=EXQ(fmaf(sv[15],ssc,-dhi),3);
pa[kk][3]=e4m3x4f(a0,a1,a2,a3);hhi_s+=(a0+a1)+(a2+a3);}
if constexpr(!PCHK)break;
else{
if(!rchk)break;
{

constexpr uint32_t PB=0x07070707u;
const uint32_t ov=((pa[kk][0]+PB)|(pa[kk][1]+PB)|(pa[kk][2]+PB)|(pa[kk][3]+PB))&0x80808080u;
if(!__any_sync(0xffffffffu,ov!=0u))break;
{


float hlo=fmaxf(fmaxf(fmaxf(sv[0],sv[1]),fmaxf(sv[4],sv[5])),fmaxf(fmaxf(sv[8],sv[9]),fmaxf(sv[12],sv[13])));
float hhi=fmaxf(fmaxf(fmaxf(sv[2],sv[3]),fmaxf(sv[6],sv[7])),fmaxf(fmaxf(sv[10],sv[11]),fmaxf(sv[14],sv[15])));
hlo=quad_max(hlo)*ssc;
hhi=quad_max(hhi)*ssc;
const float nlo=fmaxf(hlo,cr[0]),nhi=fmaxf(hhi,cr[1]);
const float alo=ex2(cr[0]-nlo),ahi=ex2(cr[1]-nhi);
if((kk==1)){
wgmma_wait<0>();
float*odw= &o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(odw[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
}
#pragma unroll
for(int t=0;t<8;++t){o[0][t][0]*=alo;o[0][t][1]*=alo;o[0][t][2]*=ahi;o[0][t][3]*=ahi;}
lacc[0]*=alo;lacc[1]*=alo;lacc[2]*=ahi;lacc[3]*=ahi;
cr[0]=nlo;cr[1]=nhi;
dlo=nlo;dhi=nhi;
rchk=false;
}
}
}
}
#undef EXQ
lacc[0]+=hlo_s;lacc[2]+=hhi_s;

float*od= &o[0][0][0];
if constexpr(LSYNCN){
if(kk==0){
fence_proxy_async();
wgsync(wgi);
}
}
if(kk==0){
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
}
#pragma unroll
for(int e=0;e<4;++e)asm volatile("" : "+r"(pa[kk][e]));
wgmma_fence();
vjd_wgmma_m64n64k32_e4m3(od,pa[kk],vdesc_c+2*kk);

wgmma_commit();

}


float*od= &o[0][0][0];


wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
#pragma unroll
for(int e=0;e<8;++e)asm volatile("" : "+r"(pa[e>>2][e&3]));



PROF_TILE;


if(++st_c==STAGES){st_c=0;ph_c^=1u;}
vtb_c=reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c)^vtb_x);
vdesc_c^=vdesc_x;

}
PROF_DUMP;
pdl_launch_dependents();

wgmma_wait<0>();

#pragma unroll
for(int e=0;e<8;++e)asm volatile("" : "+r"(pa[e>>2][e&3]));

{
float*od= &o[0][0][0];
#pragma unroll
for(int e=0;e<32;++e)reg_fence(od[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(lacc[e]);
}

m_r[0]=first? -INFINITY:cr[0];
m_r[1]=first? -INFINITY:cr[1];
l_r[0]=lacc[0];
l_r[1]=lacc[2];

}


bool do_red=true;

if(L==1){


cp_wait<0>();
csync<WS,NT>();
float*xs=reinterpret_cast<float*>(S.k)+((warp&1)*32+lane)*18;
if(wsub==1){
xs[0]=m_r[0];
xs[1]=l_r[0];
#pragma unroll
for(int t=0;t<8;++t){xs[2+2*t]=o[0][t][0];xs[3+2*t]=o[0][t][1];}
}
csync<WS,NT>();
if(wsub==0){
const float m1=xs[0],l1=xs[1];
const float mm=fmaxf(m_r[0],m1);
const float f0=(m_r[0]== -INFINITY)?0.f:ex2(m_r[0]-mm);
const float f1=(m1== -INFINITY)?0.f:ex2(m1-mm);
m_r[0]=mm;
l_r[0]=l_r[0]*f0+l1*f1;
#pragma unroll
for(int t=0;t<8;++t){
o[0][t][0]=o[0][t][0]*f0+xs[2+2*t]*f1;
o[0][t][1]=o[0][t][1]*f0+xs[3+2*t]*f1;
}
}else{
do_red=false;
}
}
if(M_CL){
cp_wait<0>();
csync<WS,NT>();
float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;

#pragma unroll 1
for(int ph=0;ph<1;++ph){
if(ph==1)csync<WS,NT>();
const bool mine=true;
#pragma unroll
for(int r=0;r<NROW;++r){
const int mt=r>>1,hf=r&1;
const int j=(L==1)?0:2*(wsub+mt)+hf;
const int row=j*16+hk*8+g;
const float lsum=quad_sum(l_r[r]);
if(do_red&&mine){
const float f=(m_r[r]== -INFINITY)?0.f:ex2(fminf(m_r[r],126.f));
if constexpr(L==1){
#pragma unroll
for(int c=0;c<2;++c)
#pragma unroll
for(int t4=0;t4<8;t4+=4)
*reinterpret_cast<float4*>(&PB[row*64+16*tig+8*c+t4])=
make_float4(o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,
o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
}else{
#pragma unroll
for(int t=0;t<8;++t){
float2*d2=reinterpret_cast<float2*>(&PB[row*64+8*t+2*tig]);
const float2 pv=ph? *d2:make_float2(0.f,0.f);
*d2=make_float2(pv.x+o[mt][t][2*hf]*f,pv.y+o[mt][t][2*hf+1]*f);
}
}
if(tig==0)PL[row]=(ph?PL[row]:0.f)+lsum*f;
}
}
}
csync<WS,NT>();
cluster_finish<L>(p,S,b,pair,n_keys,chunk);
return true;
}
if(do_red){
#pragma unroll
for(int r=0;r<NROW;++r){
const int mt=r>>1,hf=r&1;
const int j=(L==1)?0:2*(wsub+mt)+hf;
const int hh=hk*8+g;
const float lsum=quad_sum(l_r[r]);
const float f=(m_r[r]== -INFINITY)?0.f:ex2(fminf(m_r[r],126.f));
float*acc=p.ws_acc+((ix_t)((bp*p.nc+copy)*L+j)*16+hh)*64;
if constexpr(L==1){
#pragma unroll
for(int c=0;c<2;++c)
#pragma unroll
for(int t4=0;t4<8;t4+=4)
red_v4(acc+16*tig+8*c+t4,o[mt][t4][2*hf+c]*f,o[mt][t4+1][2*hf+c]*f,
o[mt][t4+2][2*hf+c]*f,o[mt][t4+3][2*hf+c]*f);
}else{


const bool odd=tig&1;
#pragma unroll
for(int t=0;t<8;t+=2){

const float a0=o[mt][t][2*hf]*f,a1=o[mt][t][2*hf+1]*f;
const float b0=o[mt][t+1][2*hf]*f,b1=o[mt][t+1][2*hf+1]*f;

const float s0=odd?a0:b0,s1=odd?a1:b1;
const float r0=__shfl_xor_sync(0xffffffffu,s0,1),r1=__shfl_xor_sync(0xffffffffu,s1,1);


red_v4(acc+8*(t+(odd?1:0))+4*(tig>>1),odd?r0:a0,odd?r1:a1,odd?b0:r0,odd?b1:r1);
}
}
if(tig==0)red_f32(p.ws_l+((bp*p.nc+copy)*L+j)*16+hh,
(m_r[r]!= -INFINITY&&fabsf(m_r[r])>VJG_WIN)?INFINITY:lsum*f);
}
}



const bool mode1= !((FLAT&&(L==8))&&M_COOP)&& !(!FLAT&&M_COOP);

if(!(mode1|| !mode1))gpu_fence();
csync<WS,NT>();
if((FLAT&&(L==8))&&M_COOP){

}else if(!FLAT&&M_COOP){



const int split_idx=(int)blockIdx.x;
int nact=fdiv_i(n_keys+chunk-1,chunk);
int R=fdiv_i(L*16+nact-1,nact);


asm volatile("" : "+r"(nact),"+r"(R));
if(tid==0){



const int ep=S.sense;
int*c=p.ws_cnt+((ep&1)?12288:8192)+bp;
const int mine=end-start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old): "l"(c),"r"(mine): "memory");

if(old+mine==n_keys){
p.ws_cnt[((ep&1)?8192:12288)+bp]=0;
p.ws_cnt[24576+bp]=ep+1;
}else{
int v;
SPIN_T0;
for(;;){
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v): "l"(c): "memory");
if(v>=n_keys)break;
SPIN_CHECK;
__nanosleep(64);
}
}
}else if(tid==0){
atomicAdd(p.ws_cnt+bp,end-start);
int v;
SPIN_T0;
for(int spin=0;;++spin){
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v): "l"(p.ws_cnt+bp): "memory");
if(v>=n_keys)break;
SPIN_CHECK;

__nanosleep(64);
}
}
csync<WS,NT>();
const int r_lo=split_idx*R,r_hi=min(L*16,r_lo+R);
const int part=tid&7;
for(int rbase=r_lo;rbase<r_hi;rbase+=NT/8){
const int rr=rbase+(tid>>3);
const bool act=rr<r_hi;
const int j=act?rr>>4:0,hh=act?rr&15:0;
const uint4 graw=act? *reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8)
:make_uint4(0,0,0,0);
float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float lsum=0.f;
sum_copies<L>(p,bp,j,hh,part,act,y,lsum);
const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)y[e]=pr8(y[e]*inv);
if(act&& !(lsum<=3.0e38f))vjg_exact<L>(p,b,pair,j,hh,part,vscale,y);
for(int e=0;e<8;++e)ss+=y[e]*y[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){
const float2 gt=__bfloat1622float2(g2[e]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);
ow[e]= *reinterpret_cast<uint32_t*>(&r2);
}
if(act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}

}else{
if(tid==0){
const int mine=end-start;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old): "l"(p.ws_cnt+bp),"r"(mine): "memory");

S.flag=(old+mine==n_keys);
}
csync<WS,NT>();
if(S.flag){



if(p.nc==1){
fin_nc1<L,NT>(p,b,pair,bp,vscale,0);
}else
{
const int part=tid&7;
for(int rr=tid>>3;rr<L*16;rr+=NT/8){
const int j=rr>>4,hh=rr&15;
float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float lsum=0.f;

const uint4 graw= *reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8);
sum_copies<L>(p,bp,j,hh,part,true,y,lsum);
const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)y[e]=pr8(y[e]*inv);
if(!(lsum<=3.0e38f))vjg_exact<L>(p,b,pair,j,hh,part,vscale,y);
for(int e=0;e<8;++e)ss+=y[e]*y[e];
ss=oct_sum(ss);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){
const float2 gt=__bfloat1622float2(g2[e]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);
ow[e]= *reinterpret_cast<uint32_t*>(&r2);
}
*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}
}
if(tid==0)p.ws_cnt[bp]=0;
if(p.dbg&&tid==0)p.dbg[(blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z))*16+6]=1;
}
}

__syncthreads();
}
return true;
}




template<int L,bool WS,int NT>
__device__ __forceinline__ void flat_finalize(const Params&p,const int*sense_s){
const int tid=threadIdx.x;
pdl_wait();
const int G=gridDim.x*gridDim.y*gridDim.z;
const int c=blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z);
int*cnt=p.ws_cnt+30000;

csync<WS,NT>();
if(tid==0){


cp_wait<0>();
const int ep= *reinterpret_cast<const volatile int*>(sense_s);
int*ac=p.ws_cnt+30020+(ep&1);
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old): "l"(ac): "memory");

if(old+1==G){
p.ws_cnt[30020+((ep&1)^1)]=0;
p.ws_cnt[30022]=ep+1;

}else{
int v;
SPIN_T0;
for(;;){
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v): "l"(ac): "memory");
if(v>=G)break;
SPIN_CHECK;
__nanosleep(64);
}
}
}else if(tid==0){
atomicAdd(cnt,1);
int v;
SPIN_T0;
for(;;){
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v): "l"(cnt): "memory");
if(v>=G)break;
SPIN_CHECK;
__nanosleep(64);
}
}
csync<WS,NT>();
const int pairs=p.Hkv>>1;
const int rows=p.B*pairs*L*16;
const int R=fdiv_i(rows+G-1,G);
const int r_lo=c*R,r_hi=min(rows,r_lo+R);
const float vscale=__ldg(p.v_scale);
const int part=tid&7;
for(int rbase=r_lo;rbase<r_hi;rbase+=NT/8){
const int r=rbase+(tid>>3);
const bool act=r<r_hi;
const int bp=act?r/(L*16):0,rr=act?r%(L*16):0;
const int j=rr>>4,hh=rr&15;
const int b=(pairs==1)?bp:fdiv_i(bp,pairs),pair=bp-b*pairs;
const uint4 graw=act? *reinterpret_cast<const uint4*>(p.qkv+(ix_t)(b*L+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(16*pair+hh)*64+part*8)
:make_uint4(0,0,0,0);
float y[8]={0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
float lsum=0.f;
sum_copies<L>(p,bp,j,hh,part,act,y,lsum);
const float inv=lsum>0.f?__fdividef(vscale,lsum):0.f;
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)y[e]=pr8(y[e]*inv);
if(act&& !(lsum<=3.0e38f))vjg_exact<L>(p,b,pair,j,hh,part,vscale,y);
for(int e=0;e<8;++e)ss+=y[e]*y[e];
ss+=__shfl_xor_sync(0xffffffffu,ss,1);
ss+=__shfl_xor_sync(0xffffffffu,ss,2);
ss+=__shfl_xor_sync(0xffffffffu,ss,4);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
const __nv_bfloat162*g2=reinterpret_cast<const __nv_bfloat162*>(&graw);
uint4 ov;
uint32_t*ow=reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
for(int e=0;e<4;++e){
const float2 gt=__bfloat1622float2(g2[e]);
const float s0=sigm(gt.x),s1=sigm(gt.y);
__nv_bfloat162 r2=__floats2bfloat162_rn(y[2*e]*rn*s0,y[2*e+1]*rn*s1);
ow[e]= *reinterpret_cast<uint32_t*>(&r2);
}
if(act)*reinterpret_cast<uint4*>(p.out+(ix_t)(b*L+j)*(p.Hq*64)+(16*pair+hh)*64+part*8)=ov;
}

}

template<int L,bool FLAT,int MODE=0>
__global__ void __launch_bounds__(Cfg<L,FLAT>::NTX,Cfg<L,FLAT>::MINB)attn_kernel(const __grid_constant__ Params p){
constexpr int NT=Cfg<L,FLAT>::NT;
constexpr int STAGES=Cfg<L,FLAT>::STAGES;
constexpr int IDX_SLOTS=2*STAGES;
extern __shared__ __align__(1024)uint8_t smem_raw[];

Smem<L,FLAT>&S= *reinterpret_cast<Smem<L,FLAT>*>(smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u));
const int pair=blockIdx.z;
if(!FLAT){

const int split=blockIdx.x,b=blockIdx.y;






const int seq_ld=__ldg(p.seq_lens+b);
constexpr bool SPEC=(MODE&8)!=0;
int seq=SPEC?p.max_pages-L:seq_ld;
for(;;){
const int lo=p.window?max(0,seq+1-p.window):0;
const int n_keys=seq+L-lo;
int chunk=fdiv_i(n_keys+p.n_splits-1,p.n_splits);
chunk=(chunk+15)& -16;



if((MODE&3)==0?p.cs<=1:(MODE&3)!=2){
const int ntl=((n_keys+63)>>6)+p.n_splits-1;


chunk=(p.ns_magic?(int)__umulhi((unsigned)ntl,p.ns_magic):ntl)<<6;

}
int start=lo+split*chunk;
int end=min(seq+L,start+chunk);




if(start>=end){
if(SPEC&&seq!=seq_ld){seq=seq_ld;continue;}
if((MODE&3)==0?p.cs>1:(MODE&3)==2){
pdl_wait();
cluster_stage_gate<L>(p,S,b,pair);
if(threadIdx.x==0)cp_async4(smem_u32(&S.scl[1]),p.v_scale);
cp_commit();
float*PB=reinterpret_cast<float*>(S.k);
float*PL=PB+L*16*64;
for(int e=threadIdx.x;e<L*16*64;e+=NT)PB[e]=0.f;
for(int e=threadIdx.x;e<L*16;e+=NT)PL[e]=0.f;
cp_wait<0>();
__syncthreads();
cluster_finish<L>(p,S,b,pair,n_keys,chunk);
}
return;
}
if(segment<L,FLAT,0,MODE>(p,S,b,pair,split==0,start,end,seq,n_keys,split-fdiv_i(split,p.nc)*p.nc,
chunk,0,SPEC?seq_ld:seq))
return;
seq=seq_ld;
}
}
if constexpr(FLAT&&(L==8)){
if(p.coop&&threadIdx.x==0){
cp_async4(smem_u32(&S.sense),p.ws_cnt+30022);
cp_commit();
}
}




int w0g_rank=2,w0g_par=0,w0g_gen=0;
unsigned w0_smid=0;
int w0_rank=0;




constexpr bool fpart=L==1;
if constexpr(L==1&&Cfg<L,FLAT>::WS){
if(threadIdx.x==32){
for(int st=0;st<Cfg<L,FLAT>::STAGES;++st){
mbar_init_n(&S.full[st],Cfg<L,FLAT>::NP);
mbar_init_n(&S.empty[st],Cfg<L,FLAT>::NT);
}
mbar_fence_init();
}
}
if(threadIdx.x<32){
int run=0;
int incl_l=0,n_l=0,seq_l=0;
for(int b0=0;b0<p.B;b0+=32){
const int b=b0+(int)threadIdx.x;
int n=0;
if(b<p.B){
const int seq=__ldg(p.seq_lens+b);
const int lo=p.window?max(0,seq+1-p.window):0;
n=seq+L-lo;
seq_l=seq;
}
int incl=n;
#pragma unroll
for(int o=1;o<32;o<<=1){
const int t=__shfl_up_sync(0xffffffffu,incl,o);
if((int)threadIdx.x>=o)incl+=t;
}
if(b<p.B)S.cum[b+1]=run+incl;
run+=__shfl_sync(0xffffffffu,incl,31);
incl_l=incl;
n_l=n;
}
if(threadIdx.x==0)S.cum[0]=0;
if(fpart&&p.B>32){
__syncwarp();
if(threadIdx.x==0){
constexpr int SEGKF=(L==8)?600:400;
const int64_t Tg=(int64_t)S.cum[p.B]+(SEGKF>0?(int64_t)(p.B-1)*SEGKF:0);
int csg=(int)((int64_t)blockIdx.x*Tg/gridDim.x),ceg=(int)((int64_t)(blockIdx.x+1)*Tg/gridDim.x);
if(SEGKF>0){
auto vmapg=[&](int v)->int{
int lo_b=0,hi_b=p.B-1;
while(lo_b<hi_b){
const int mid=(lo_b+hi_b+1)>>1;
if(S.cum[mid]+mid*SEGKF<=v)lo_b=mid;else hi_b=mid-1;
}
return min(v-lo_b*SEGKF,S.cum[lo_b+1]);
};
csg=vmapg(csg);
ceg=vmapg(ceg);
}
int b=0,n=0;
while(S.cum[b+1]<=csg)++b;
for(;b<p.B&&S.cum[b]<ceg&&n<MAXSEG;++b){
S.seg[n][0]=b;
S.seg[n][1]=max(csg,S.cum[b])-S.cum[b];
S.seg[n][2]=min(ceg,S.cum[b+1])-S.cum[b];
++n;
}
S.nseg=n;
S.fcs=csg;
S.fce=ceg;
}
}else if(fpart){
const unsigned FULL=0xffffffffu;
const int lane_f=(int)threadIdx.x;
constexpr int SEGKF=(L==8)?600:400;
const int excl=incl_l-n_l;
const int64_t Tf=(int64_t)__shfl_sync(FULL,incl_l,31)+(SEGKF>0?(int64_t)(p.B-1)*SEGKF:0);
const int cf=blockIdx.x,Gf=gridDim.x;
int csf=(int)((int64_t)cf*Tf/Gf),cef=(int)((int64_t)(cf+1)*Tf/Gf);
if(SEGKF>0){
const int vstart=excl+lane_f*SEGKF;
const unsigned ms=__ballot_sync(FULL,lane_f<p.B&&vstart<=csf);
const unsigned me=__ballot_sync(FULL,lane_f<p.B&&vstart<=cef);
const int bs=31-__clz(ms),be=31-__clz(me);
const int is=__shfl_sync(FULL,incl_l,bs),ie=__shfl_sync(FULL,incl_l,be);
csf=min(csf-bs*SEGKF,is);
cef=min(cef-be*SEGKF,ie);
}

const bool in=lane_f<p.B&&incl_l>csf&&excl<cef;
const unsigned mi=__ballot_sync(FULL,in);
const int rank=__popc(mi&((1u<<lane_f)-1u));
if(in&&rank<MAXSEG){
S.seg[rank][0]=lane_f;
S.seg[rank][1]=max(csf,excl)-excl;
S.seg[rank][2]=min(cef,incl_l)-excl;
}
if(lane_f==0){
S.nseg=min(__popc(mi),MAXSEG);
S.fcs=csf;
S.fce=cef;
}
if(mi!=0u&&csf<cef){
const int b0=__ffs(mi)-1;
const int seqb=__shfl_sync(FULL,seq_l,b0),exb=__shfl_sync(FULL,excl,b0),inb=__shfl_sync(FULL,incl_l,b0);
const int lob=p.window?max(0,seqb+1-p.window):0;
const int s0=max(csf,exb)-exb+lob,s1=min(cef,inb)-exb+lob;
const int cend=min(min(s1,seqb),s0+Cfg<L,FLAT>::STAGES*TILE);
if(cend>s0){
const long long e0=(long long)b0*p.max_pages+(s0>>p.lp);
const long long e1=(long long)b0*p.max_pages+((cend-1)>>p.lp);
const long long l0=e0>>5,l1=e1>>5;
if(l0+lane_f<=l1)asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table+((l0+lane_f)<<5)));
}
}
}
}
__syncthreads();
const int64_t T0=S.cum[p.B];



constexpr int SEGK=(L==8)?600:400;
const int64_t T=T0+(int64_t)(p.B-1)*SEGK;
const int c=blockIdx.x,G=gridDim.x;

const int cpart=c;
int cs,ce;
if constexpr(fpart){
cs=S.fcs;
ce=S.fce;
}else{
cs=(int)((int64_t)cpart*T/G);
ce=(int)((int64_t)(cpart+1)*T/G);
}


int vc=c;


if(!fpart){
auto vmap=[&](int v)->int{
int lo_b=0,hi_b=p.B-1;
while(lo_b<hi_b){
const int mid=(lo_b+hi_b+1)>>1;
if(S.cum[mid]+mid*SEGK<=v)lo_b=mid;else hi_b=mid-1;
}
return min(v-lo_b*SEGK,S.cum[lo_b+1]);
};
cs=vmap(cs);
ce=vmap(ce);
}
if(cs>=ce){
if constexpr(L==8){
if(p.coop){
if constexpr(Cfg<L,FLAT>::WS){
if(threadIdx.x<Cfg<L,FLAT>::NT)flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);
}else{
flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);
}
}
}
return;
}



if(threadIdx.x==0&& !fpart){
int b=0,n=0;
while(S.cum[b+1]<=cs)++b;
for(;b<p.B&&S.cum[b]<ce&&n<MAXSEG;++b){
S.seg[n][0]=b;
S.seg[n][1]=max(cs,S.cum[b])-S.cum[b];
S.seg[n][2]=min(ce,S.cum[b+1])-S.cum[b];
++n;
}
S.nseg=n;
}
if(!fpart)__syncthreads();
const int nseg=S.nseg;
auto run_segments=[&](auto role){
constexpr int R=decltype(role)::value;
int tb=0;
#pragma unroll 1
for(int k=0;k<nseg;++k){
const int b=S.seg[k][0];
const int seq=__ldg(p.seq_lens+b);
const int lo=p.window?max(0,seq+1-p.window):0;
const int n_keys=seq+L-lo;
const int s0=S.seg[k][1]+lo,s1=S.seg[k][2]+lo;

if(s0<s1){
segment<L,FLAT,R>(p,S,b,pair,s0==lo,s0,s1,seq,n_keys,vc-fdiv_i(vc,p.nc)*p.nc,0,
0,0,
L==1&&Cfg<L,FLAT>::WS&&k==0);
tb+=(s1-s0+TILE-1)/TILE;
}

}

};
if constexpr(Cfg<L,FLAT>::WS){

if(threadIdx.x>=Cfg<L,FLAT>::NT){
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::PREGS));
run_segments(std::integral_constant<int,1>());
}else{
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L,FLAT>::CREGS));
run_segments(std::integral_constant<int,2>());
if constexpr(L==8){
if(p.coop)flat_finalize<L,true,Cfg<L,FLAT>::NT>(p,&S.sense);
}
}
}else{
run_segments(std::integral_constant<int,0>());
if constexpr(FLAT&&(L==8)){
if(p.coop)flat_finalize<L,false,Cfg<L,FLAT>::NTX>(p,&S.sense);
}
}
}

}

template<int L>
void launch(const Params&p0,dim3 grid,cudaStream_t stream,int cs,bool pdl){
Params p=p0;
static bool init=false;
const int sm_f=(int)sizeof(Smem<L,true>)+1024,sm_n=(int)sizeof(Smem<L,false>)+1024;
const int sm=p.flat?sm_f:sm_n;
static int occ_c=0,occ_f=0,nsm=0;
static int occ_c1=0,occ_sp=0,occ_sp1=0;
typedef void(*KernFn)(const Params);

static const KernFn kn[4]={attn_kernel<L,false,2>,attn_kernel<L,false,1>,
attn_kernel<L,false,2>,attn_kernel<L,false,3>};
static const KernFn kn1[4]={0,attn_kernel<L,false,5>,0,attn_kernel<L,false,7>};
static const KernFn ksp[4]={0,attn_kernel<L,false,9>,0,attn_kernel<L,false,11>};
static const KernFn ksp1[4]={0,attn_kernel<L,false,13>,0,attn_kernel<L,false,15>};
if(!init){
for(int m=1;m<4;++m)
cudaFuncSetAttribute(kn[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(kn1[1],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(kn1[3],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
for(int m=1;m<4;m+=2){
cudaFuncSetAttribute(ksp[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
cudaFuncSetAttribute(ksp1[m],cudaFuncAttributeMaxDynamicSharedMemorySize,sm_n);
}
cudaFuncSetAttribute(attn_kernel<L,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,sm_f);
cudaFuncSetAttribute(kn[2],cudaFuncAttributeNonPortableClusterSizeAllowed,1);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c,kn[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1,kn1[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp,ksp[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1,ksp1[3],Cfg<L,false>::NTX,sm_n);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f,attn_kernel<L,true>,Cfg<L,true>::NTX,sm_f);
int dev;
cudaGetDevice(&dev);
cudaDeviceGetAttribute(&nsm,cudaDevAttrMultiProcessorCount,dev);
init=true;
}

Params q=p;
if(q.coop&&(long long)grid.x*grid.y*grid.z>(long long)(p.flat?occ_f:occ_c)*nsm)q.coop=0;
const bool cl=cs>1;
KernFn kern=p.flat?(KernFn)attn_kernel<L,true> :kn[cl?2:(q.coop?3:1)];
if(!p.flat&& !cl){


const long long kmax=p.window?std::min<long long>((long long)p.window+L-1,(long long)p.max_pages*p.P)
:(long long)p.max_pages*p.P;
if((long long)p.n_splits*64>=kmax)kern=kn1[q.coop?3:1];
}

if(false&& !p.flat&& !cl&&p.B==1&&p.P==1&&p.max_pages>=L&&(int)grid.y==1){
const bool one=kern!=kn[q.coop?3:1];
kern=one?ksp1[q.coop?3:1]:ksp[q.coop?3:1];
}
if(q.coop&& !p.flat&& !cl){

int occ_k=occ_c;
KernFn plain=kn[1];
if(kern==kn1[3]){occ_k=occ_c1;plain=kn1[1];}
if(kern==ksp[3]){occ_k=occ_sp;plain=ksp[1];}
if(kern==ksp1[3]){occ_k=occ_sp1;plain=ksp1[1];}
if((long long)grid.x*grid.y*grid.z>(long long)occ_k*nsm){
q.coop=0;
kern=plain;
}
}
if(cl||pdl){


cudaLaunchConfig_t cfg={};
cfg.gridDim=grid;
cfg.blockDim=dim3(p.flat?Cfg<L,true>::NTX:Cfg<L,false>::NTX,1,1);
cfg.dynamicSmemBytes=sm;
cfg.stream=stream;
cudaLaunchAttribute attr[2];
int na=0;
if(cl){
attr[na].id=cudaLaunchAttributeClusterDimension;
attr[na].val.clusterDim.x=cs;
attr[na].val.clusterDim.y=1;
attr[na].val.clusterDim.z=1;
++na;
}
if(pdl){
attr[na].id=cudaLaunchAttributeProgrammaticStreamSerialization;
attr[na].val.programmaticStreamSerializationAllowed=1;
++na;
}
cfg.attrs=attr;
cfg.numAttrs=na;
cudaLaunchKernelEx(&cfg,kern,q);
}else{
kern<<<grid,p.flat?Cfg<L,true>::NTX:Cfg<L,false>::NTX,sm,stream>>>(q);
}
}

typedef CUresult(*EncodeTiledFn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,
const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,
CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);


void run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
torch::Tensor v_cache,torch::Tensor page_table,torch::Tensor k_scale,torch::Tensor v_scale,
torch::Tensor inv_freq,torch::Tensor out,torch::Tensor ws_acc,torch::Tensor ws_l,
torch::Tensor ws_cnt,int64_t B,int64_t L,int64_t Hq,int64_t Hkv,int64_t P,int64_t window,
int64_t rope,int64_t n_splits,int64_t flat,int64_t nc,double scale_log2,
std::optional<torch::Tensor>dbg,int64_t cs,int64_t ncl,
int64_t tma){
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens=seq_lens.data_ptr<int>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.k_cache=reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache=reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.page_table=page_table.data_ptr<int>();
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.inv_freq=inv_freq.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_acc=ws_acc.data_ptr<float>();
p.ws_l=ws_l.data_ptr<float>();
p.ws_cnt=ws_cnt.data_ptr<int>();
p.B=(int)B;p.Hq=(int)Hq;p.Hkv=(int)Hkv;p.P=(int)P;
TORCH_CHECK(P>0&&(P&(P-1))==0,"page size must be a power of two");
TORCH_CHECK(k_cache.numel()/(Hkv*64)<(1LL<<31),"cache rows must fit in 31 bits");
p.lp=0;
while((1<<p.lp)<P)++p.lp;
p.max_pages=(int)page_table.size(1);
p.window=(int)window;p.rope=(int)rope;p.n_splits=(int)n_splits;p.flat=(int)flat;p.nc=(int)nc;
p.ns_magic=(n_splits>=2&&n_splits<=1024)?(unsigned)(((1ull<<32)+(uint64_t)n_splits-1)/(uint64_t)n_splits):0u;
TORCH_CHECK(n_splits<=1024,"n_splits <= 1024");
p.dbg=dbg.has_value()?reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()):nullptr;
p.cs=(int)cs;p.ncl=(int)ncl;
p.ld_qkv=(int)qkv.size(-1);
p.row_bytes=(int)(Hkv*64);
TORCH_CHECK((p.row_bytes&(p.row_bytes-1))==0,"Hkv * 64 must be a power of two");
p.lrb=0;
while((1<<p.lrb)<p.row_bytes)++p.lrb;
p.off32=(k_cache.numel()<(1LL<<32)&&v_cache.numel()<(1LL<<32))?1:0;
TORCH_CHECK(ws_acc.numel()<(1LL<<31),"workspace too large");
TORCH_CHECK(B*(Hkv/2)<=4096,"at most 4096 (request, kv pair) slots in the counter workspace");
TORCH_CHECK(qkv.numel()<(1LL<<31),"qkv too large");
TORCH_CHECK((out.numel()<(1LL<<31)&&page_table.numel()<(1LL<<31)),"out / page table too large");
p.scale_log2=(float)scale_log2;
dim3 grid((unsigned)n_splits,flat?1u:(unsigned)B,(unsigned)(Hkv/2));
cudaStream_t stream=at::cuda::getCurrentCUDAStream();
p.coop=(int)((tma>>1)&1);
const bool pdl=((tma>>16)&1);
if(L==1)launch<1>(p,grid,stream,(int)cs,pdl);
else launch<8>(p,grid,stream,(int)cs,pdl);
}
"""


_vj_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
         int64_t tma);
"""


_vj_MOD = None
_vj_INV_FREQ = {}
_vj_WS = {}
_vj_NUM_SMS = {}


def _vj_cached(cache, key, make):
 value = cache.get(key)
 if value is None:
  value = make()
  cache[key] = value
 return value




_vj_TUNED = {
(32, 8, True, 1): dict(n_splits=4, nc=1, coop=1),
(1, 1, False, 1): dict(nc=8, coop=1, n_splits=252),
}



def _vj_build(tag="", flags=()):

 from torch.utils.cpp_extension import load_inline

 return load_inline(
name=f"okc_attn_v298{tag}_fd9_pub6ns_90a",
cpp_sources=_vj_CPP_SRC,
cuda_sources=_vj_CUDA_SRC,
functions=["run"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
"--expt-relaxed-constexpr", *flags],
verbose=False,
)


def _vj_module():
 global _vj_MOD
 if _vj_MOD is None:
  _vj_MOD = _vj_build()
 return _vj_MOD


def _vj_inv_freq(theta, device, n_pairs=_vj_HEAD_DIM // 2):

 def make():
  if theta:
   t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
  else:
   t = torch.zeros(n_pairs, device=device)
  return t.float().contiguous()

 return _vj_cached(_vj_INV_FREQ, (float(theta), str(device), n_pairs), make)


def _vj_workspace(n_rows, device):
 key = str(device)
 ws = _vj_WS.get(key)
 if ws is None or ws[0].numel() < n_rows * _vj_HEAD_DIM:
  n = max(n_rows, _vj_WORKSPACE_MIN_ROWS)
  ws = (torch.zeros(n * _vj_HEAD_DIM, dtype=torch.float32, device=device),
torch.zeros(n, dtype=torch.float32, device=device),
torch.zeros(n, dtype=torch.int32, device=device))
  _vj_WS[key] = ws
 return ws


def _vj_num_sms(device):
 return _vj_cached(_vj_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)


def _vj_splits(tiles, quota):
 return max(1, min(tiles, quota))


def _vj_copies(n, cap):
 return max(1, min(n, cap))


def _vj_headroom(target):
 return (target * _vj_PLAN_HEADROOM_NUM) // _vj_PLAN_HEADROOM_DEN


def _vj_plan(B, pairs, L, window, max_pages, P, device):
 sms = _vj_num_sms(device)
 target = 2 * sms
 if not window and 1 < B <= _vj_MAX_BATCH:

  return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
 keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
 tiles = max(1, (keys_max + _vj_TILE_KEYS - 1) // _vj_TILE_KEYS)
 reqs = B * pairs
 if not window:

  if L == 8:
   n = _vj_splits(tiles, _vj_headroom(target) // reqs)
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 8))
  n = _vj_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 4), coop=0)
 if L == 1 and reqs < 24:

  n = _vj_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 if L == 8 and reqs < 16:


  n = _vj_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if L == 8 and reqs >= 16:

  n = _vj_splits(tiles, (target if reqs >= 24 else sms) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if reqs >= 24:

  n = _vj_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)


 cs = 16
 limit = 2 * sms if L == 1 else sms
 if L == 8 and target == sms:
  limit = (sms * 15) // 16
 while cs > 4 and reqs * cs > limit:
  cs //= 2
 ncl = 1
 while cs * ncl > tiles and cs > 4:
  cs //= 2
 if cs * ncl > tiles or cs < 4:
  n = _vj_splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_vj_copies(n, 4))
 return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=_vj_copies(ncl, 4))


def _vj_launch(data, dbg=None, _mod=None, pdl=None, **override):
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 qkv = data["qkv"]
 device = qkv.device
 pairs = hkv // 2
 window = cfg["window"]
 page_table = data["page_table"]
 out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
 plan = _vj_plan(B, pairs, L, window, page_table.shape[1], P, device)
 tuned = _vj_TUNED.get((B, L, bool(window), pairs))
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
    plan["nc"] = _vj_copies(plan["ncl"], 4)
  elif "n_splits" in override and "nc" not in override:
   plan["nc"] = 1 if plan["flat"] else _vj_copies(plan["n_splits"], 4)
 n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]


 if flat:
  coop = int(plan.get("coop", int(L == 8 and
n_splits * pairs <= 2 * _vj_num_sms(device))))
 else:
  coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
int(n_splits * B * pairs <= 2 * _vj_num_sms(device))))
 use_pdl = bool(pdl)

 tma = int(plan.get("tma", 0)) | (coop << _vj_COOP_BIT) | (int(use_pdl) << _vj_PDL_BIT)
 if flat or cs <= 1:
  cs, ncl = 0, 1
 ws_acc, ws_l, ws_cnt = _vj_workspace(B * pairs * nc * L * _vj_Q_HEADS_PER_PAIR, device)
 scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _vj_LOG2E
 (_mod or _vj_module()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
data["k_scale"], data["v_scale"], _vj_inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
dbg, cs, ncl, tma)
 return out


def _vj_supported(cfg):
 P = cfg["page_size"]
 return (cfg["head_dim"] == _vj_HEAD_DIM and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
and cfg["q_len"] in _vj_SUPPORTED_Q_LENS and cfg["batch"] <= _vj_MAX_BATCH and P > 0 and (P & (P - 1)) == 0
and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= _vj_MAX_REQUEST_PAIRS)


def _vj_rms(x, eps=1e-5):
 x = x.float()
 return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _vj_rope(x, pos, theta):
 d = x.shape[-1]
 inv_freq = _vj_inv_freq(theta, x.device, d // 2)
 ang = pos.float()[..., None] * inv_freq
 cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
 even, odd = x[..., 0::2], x[..., 1::2]
 return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def _vj_fallback(data):
 cfg = data["config"]
 batch, length = cfg["batch"], cfg["q_len"]
 hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 q_in, k_in, v_in, gate = data["qkv"].split([hq * d, hkv * d, hkv * d, hq * d], -1)
 pos = data["positions"].view(batch, length)
 q = _vj_rms(q_in.reshape(batch, length, hq, d)) * cfg["qk_scale_factor"]
 k = _vj_rms(k_in.reshape(batch, length, hkv, d))
 if cfg["rope_theta"]:
  q, k = _vj_rope(q, pos, cfg["rope_theta"]), _vj_rope(k, pos, cfg["rope_theta"])
 q = q.to(torch.bfloat16)
 table = data["page_table"].long()
 slots = data["cache_loc"].view(batch, length)
 k_cache = data["k_cache"].view(-1, hkv, d)
 v_cache = data["v_cache"].view(-1, hkv, d)
 k_scale, v_scale = data["k_scale"], data["v_scale"]

 k_cache[slots] = (k / k_scale).to(torch.float8_e4m3fn)
 v_cache[slots] = (v_in.reshape(batch, length, hkv, d).float() / v_scale).to(torch.float8_e4m3fn)
 t = torch.arange(table.shape[1] * page, device=q.device)
 out = torch.empty((batch, length, hq, d), dtype=torch.bfloat16, device=q.device)
 for b in range(batch):
  rows = table[b].clamp(min=0)[t // page] * page + t % page
  keys = k_cache[rows].float() * k_scale
  vals = v_cache[rows].float() * v_scale
  visible = t[None, :] <= pos[b][:, None]
  if cfg["window"]:
   visible &= t[None, :] > pos[b][:, None] - cfg["window"]
  att = torch.einsum("lkgd,skd->lkgs", q[b].view(length, hkv, hq // hkv, d).float(), keys) * cfg["sm_scale"]
  att = att.masked_fill(~visible[:, None, None, :], float("-inf")).softmax(-1)
  out[b] = torch.einsum("lkgs,skd->lkgd", att, vals).reshape(length, hq, d)
 out = _vj_rms(out) * torch.sigmoid(gate.float()).view(batch, length, hq, d)
 return out.reshape(batch, length, hq * d).to(torch.bfloat16)


def _vj_fits(data):
 cfg = data["config"]
 out_elems = cfg["batch"] * cfg["q_len"] * cfg["num_q_heads"] * cfg["head_dim"]
 return (data["qkv"].numel() < _vj_INDEX_LIMIT and data["page_table"].numel() < _vj_INDEX_LIMIT
and out_elems < _vj_INDEX_LIMIT)


def _vj_kernel_fn(data: _vj_Inputs) -> torch.Tensor:
 if not _vj_supported(data["config"]) or not _vj_fits(data):
  return _vj_fallback(data)
 return _vj_launch(data)
# ======================= END vjeux okc-2026 f35a41e muse_attention_decode.py =======================



_vj_module()
ATC_PUB_ON = True
ATC_PUB_FULL8_MINB = 1
ATC_PUB_FULL1_MINB = 2
ATC_PUB_SV8_MINB = 3
ATC_PUB_SD1_MINB = 17
_atc_pub_held_A_kernel_fn = A_kernel_fn


def _atc_pub_route(cfg):
 if not ATC_PUB_ON or not _vj_supported(cfg):
  return False
 b, L = cfg["batch"], cfg["q_len"]
 if not cfg["window"]:
  return b >= (ATC_PUB_FULL8_MINB if L == 8 else ATC_PUB_FULL1_MINB)
 if L == 8:
  return b >= ATC_PUB_SV8_MINB
 if L == 1:
  return b >= ATC_PUB_SD1_MINB
 return False


def A_kernel_fn(data):
 if _atc_pub_route(data["config"]) and _vj_fits(data):
  return _vj_launch(data, pdl=True)
 return _atc_pub_held_A_kernel_fn(data)



import os as _atc_vff_os, tempfile as _atc_vff_tmp
_ATC_VFF_MAP = _atc_vff_os.path.join(_atc_vff_tmp.gettempdir(), "atc_sym_v1.map")
_atc_vff_part = "%s.%d" % (_ATC_VFF_MAP, _atc_vff_os.getpid())
with open(_atc_vff_part, "w") as _atc_vff_f:
 _atc_vff_f.write("{ global: PyInit_*; local: *; };\n")
_atc_vff_os.replace(_atc_vff_part, _ATC_VFF_MAP)
ATDFF_CUDA = (r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
namespace{
constexpr int TK=64;
constexpr int NSTG=8;
constexpr int NCON=512;
constexpr int MAXB=40;
#ifndef ATD_NISS
#define ATD_NISS 2
#endif
#ifndef ATD_SUSPEND
#define ATD_SUSPEND 0
#endif
#ifndef ATD_SUSP_NS
#define ATD_SUSP_NS 20000
#endif
constexpr int NPRO=128;
constexpr int NHLP=128;
constexpr int NTHR=NCON+ATD_NISS*NPRO+NHLP;
constexpr int STAGEB=TK*128;
struct Params{
const __nv_bfloat16*qkv;
const int*seq_lens;
const int64_t*cache_loc;
uint8_t*k_cache;
uint8_t*v_cache;
const int*page_table;
const float*k_scale;
const float*v_scale;
__nv_bfloat16*out;
float*ws_o;
float*ws_ml;
int*flags;
int B,Hq,Hkv,max_pages,ld_qkv;
float scale_log2;
long long*dbg;
};
struct Smem{
uint8_t k[NSTG][STAGEB];
uint8_t v[NSTG][STAGEB];
uint8_t vt[NSTG][2][4096];
uint8_t vtn[2][4096];
uint8_t qs[2][2][4096];
uint8_t kn[2][512];
uint8_t vn[2][512];
alignas(16)int pt[16][64];
int tmeta[16];
int req_seq[MAXB];
int req_nte[MAXB];
int req_cf[MAXB];
int req_cl[MAXB];
int req_np[MAXB];
int req_sb[MAXB];
int seg_r[MAXB],seg_lt0[MAXB],seg_n[MAXB],seg_g0[MAXB];
int seg_end[MAXB+1];
int seg_pos0[MAXB+1];
int seg_pto[MAXB+1];
int seg_slot[MAXB];
int nseg,ntiles,pc0,pc1;
int fr0,fr1,ftpr;
uint64_t fullk[NSTG];
uint64_t fullv[NSTG];
uint64_t vtready[NSTG];
uint64_t newready;
uint64_t kfree[NSTG];
uint64_t vfree[NSTG];
uint64_t vtfree[NSTG];
uint64_t ptready[16];
};
__device__ __forceinline__ uint32_t smem_u32(const void*p){return(uint32_t)__cvta_generic_to_shared(p);}
__device__ __noinline__ void atd_spin_fail(){__trap();}
__device__ __forceinline__ void mbar_init(uint64_t*bar,int count){
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)),"r"(count): "memory");
}
#ifndef ATD_POLL
#define ATD_POLL 0
#endif
__device__ __forceinline__ uint32_t mbar_try(uint64_t*bar,int parity){
uint32_t done;
#if ATD_SUSPEND
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(done): "r"(smem_u32(bar)),"r"(parity),"r"(ATD_SUSP_NS): "memory");
#else
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(done): "r"(smem_u32(bar)),"r"(parity): "memory");
#endif
return done;
}

__device__ __forceinline__ void mbar_wait(uint64_t*bar,int parity){
#if ATD_POLL == 0
while(!mbar_try(bar,parity)){
}
#elif ATD_POLL > 1
unsigned n=0;
for(;;){
#pragma unroll
for(int k=0;k<ATD_POLL;++k)
if(mbar_try(bar,parity))return;
if(++n>(1u<<22)/ATD_POLL)atd_spin_fail();
}
#else
uint32_t done;
unsigned n=0;
do{
done=mbar_try(bar,parity);
if(++n>(1u<<22))atd_spin_fail();
}while(!done);
#endif
}

__device__ __forceinline__ void mbar_arrive(uint64_t*bar){
asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)): "memory");
}
__device__ __forceinline__ void cp_mbar_arrive(uint64_t*bar){
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)): "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst,const void*src,int src_bytes){
asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst),"l"(src),"r"(src_bytes): "memory");
}
__device__ __forceinline__ void cp4ca(uint32_t dst,const void*src,int src_bytes){
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst),"l"(src),"r"(src_bytes): "memory");
}
__device__ __forceinline__ void cp8ca(uint32_t dst,const void*src){
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst),"l"(src): "memory");
}
__device__ __forceinline__ void bar_sync(int id,int n){asm volatile("bar.sync %0, %1;\n" ::"r"(id),"r"(n): "memory");}
__device__ __forceinline__ void bar_arrive(int id,int n){asm volatile("bar.arrive %0, %1;\n" ::"r"(id),"r"(n): "memory");}
__device__ __forceinline__ void fence_proxy_async(){asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");}
__device__ __forceinline__ void wgmma_fence(){asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");}
__device__ __forceinline__ void wgmma_commit(){asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");}
template<int N>
__device__ __forceinline__ void wgmma_wait(){asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N): "memory");}
__device__ __forceinline__ void reg_fence(float&r){asm volatile("" : "+f"(r)::"memory");}
__device__ __forceinline__ void reg_fence_u(uint32_t&r){asm volatile("" : "+r"(r)::"memory");}

__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr){
return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(512>>4)<<32)|((uint64_t)2<<62);
}

__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr){
return(uint64_t)((addr&0x3FFFF)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
}
__device__ __forceinline__ float ex2(float x){
float y;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y): "f"(x));
return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a,uint32_t b,uint32_t sel){
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d): "r"(a),"r"(b),"r"(sel));
return d;
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0,float x1,float x2,float x3){
uint16_t lo,hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo): "f"(x0),"f"(x1));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi): "f"(x2),"f"(x3));
return(uint32_t)lo|((uint32_t)hi<<16);
}
__device__ __forceinline__ float quad_max(float v){
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
return v;
}
__device__ __forceinline__ float quad_sum(float v){
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
return v;
}
__device__ __forceinline__ float oct_sum(float v){
v+=__shfl_xor_sync(0xffffffffu,v,1);
v+=__shfl_xor_sync(0xffffffffu,v,2);
v+=__shfl_xor_sync(0xffffffffu,v,4);
return v;
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr,uint32_t&r0,uint32_t&r1,uint32_t&r2,uint32_t&r3){
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
: "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3): "r"(addr));
}
__device__ __forceinline__ void sts32(uint32_t addr,uint32_t v){
asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(addr),"r"(v): "memory");
}
__device__ __forceinline__ void sts128(uint32_t addr,uint32_t a,uint32_t b,uint32_t c,uint32_t d){
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr),"r"(a),"r"(b),"r"(c),"r"(d): "memory");
}
__device__ __forceinline__ float4 ldcg4(const float*p){
float4 v;
asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w): "l"(p));
return v;
}
__device__ __forceinline__ float2 ldcg2(const float*p){
float2 v;
asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x),"=f"(v.y): "l"(p));
return v;
}
__device__ __forceinline__ int ld_acquire(const int*p){
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(p): "memory");
return v;
}

__device__ __forceinline__ float2 bf2f(uint32_t x){
__nv_bfloat162 h= *reinterpret_cast<__nv_bfloat162*>(&x);
return __bfloat1622float2(h);
}
#ifdef ATD_DBG
__device__ __forceinline__ long long gtime(){
long long t;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
return t;
}
#define STAMP(k) do { if (p.dbg) p.dbg[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 128 + (k)] = gtime(); } while (0)
__device__ __forceinline__ long long ctime64(){
long long t;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)::"memory");
return t;
}
#define STAMPC(k) do { if (p.dbg) p.dbg[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 128 + (k)] = ctime64(); } while (0)
#else
#define STAMP(k) do { } while (0)
#define STAMPC(k) do { } while (0)
#endif


__device__ __forceinline__ void wg_qks0(float*d,uint64_t da,uint64_t db){
"""+_d182+r""""%32, %33, 0, 1, 1;\n}\n"
: "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
"=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
"=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
"=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
: "l"(da),"l"(db));
}
__device__ __forceinline__ void wg_qks1(float*d,uint64_t da,uint64_t db){
"""+_d182+r""""%32, %33, 1, 1, 1;\n}\n"
"""+_d183+r""": "l"(da),"l"(db));
}

__device__ __forceinline__ void wg_qk8s0(float*d,uint64_t da,uint64_t db){
asm volatile("{\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, 0, 1, 1;\n}\n"
: "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
: "l"(da),"l"(db));
}
__device__ __forceinline__ void wg_qk8s1(float*d,uint64_t da,uint64_t db){
asm volatile("{\nwgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, %4, %5, 1, 1, 1;\n}\n"
: "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
: "l"(da),"l"(db));
}

__device__ __forceinline__ void wg_pv(float*d,const uint32_t*a,uint64_t desc){
"""+_d182+r""""{%32, %33, %34, %35}, %36, 1, 1, 1;\n}\n"
"""+_d183+r""": "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc));
}


__device__ __forceinline__ void vtrans128(uint32_t vsrc,uint32_t vdst,int h,int wq,int lane){
const int m=lane>>3;
const int key=16*wq+8*(m&1)+(lane&7);
const int q=lane&3,cp=lane>>2;
#pragma unroll
for(int u=0;u<2;++u){
const int c=4*h+2*u+(m>>1);
uint32_t r0,r1,r2,r3;
ldsm_x4_t(vsrc+key*128+((c^(key&7))<<4),r0,r1,r2,r3);
#pragma unroll
for(int x=0;x<2;++x){
const uint32_t A=x?r2:r0,Bv=x?r3:r1;
const int d=16*(2*u+x)+2*cp;
sts32(vdst+d*64+((wq^((d>>1)&3))<<4)+4*q,prmt(A,Bv,0x6420u));
sts32(vdst+(d+1)*64+((wq^(((d+1)>>1)&3))<<4)+4*q,prmt(A,Bv,0x7531u));
}
}
}
__device__ __forceinline__ int ld_relaxed(const int*p){
int v;
asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v): "l"(p): "memory");
return v;
}
__device__ __forceinline__ void st_release(int*p,int v){
asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p),"r"(v): "memory");
}
__device__ __forceinline__ int warp_iscan(int v){
#pragma unroll
for(int o=1;o<32;o<<=1){
const int t=__shfl_up_sync(0xffffffffu,v,o);
if((threadIdx.x&31)>=o)v+=t;
}
return v;
}
#ifndef ATD_HLEAN
#define ATD_HLEAN 0
#endif
#ifndef ATD_CREG
#define ATD_CREG 104
#endif
#ifndef ATD_IREG
#define ATD_IREG 32
#endif
#ifndef ATD_HREG
#define ATD_HREG 24
#endif
#ifndef ATD_PFC
#define ATD_PFC 1
#endif
#ifndef ATD_DSC
#define ATD_DSC 2
#endif
#ifndef ATD_FNPC32
#define ATD_FNPC32 16
#endif
constexpr int LREG=(65536/NTHR)/8*8;
static_assert(4*128*ATD_CREG+ATD_NISS*128*ATD_IREG+128*ATD_HREG<=NTHR*LREG,"register pool");
static_assert(ATD_NISS==2,"two issuer warpgroups");
static_assert(sizeof(Smem)+1024<=232448,"shared memory");
#define ATD_STR2(x) #x
#define ATD_STR(x) ATD_STR2(x)
template<int TPR,int NPC>
__device__ __forceinline__ void fin_rows(const Params&p,const Smem&S,const int tid,const float vscale,const uint8_t*gsm){
constexpr int DPT=64/TPR,RPP=NCON/TPR;
constexpr unsigned FULL=0xffffffffu;
const int fr0=S.fr0,fr1=S.fr1,part=tid%TPR;
#pragma unroll 1
for(int base=fr0;base<fr1;base+=RPP){
const int gr=base+tid/TPR;
const bool act=gr<fr1;
const int r=act?(gr>>7):0,rr=gr&127;
const int hh=rr>>6,R=rr&63,j=R>>3,qh=R&7;
const int np=act?S.req_np[r]:0,sb=S.req_sb[r];
uint32_t gw[DPT/2];
if(base==fr0){
#pragma unroll
for(int e=0;e<DPT/2;++e)gw[e]= *reinterpret_cast<const uint32_t*>(gsm+tid*8+4*e);
}else{
const __nv_bfloat16*gp=p.qkv+(size_t)(r*8+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(hh*8+qh)*64+part*DPT;
#pragma unroll
for(int e=0;e<DPT/2;++e)gw[e]=act?__ldg(reinterpret_cast<const unsigned int*>(gp)+e):0u;
}
float M= -INFINITY,L=0.f,acc[DPT];
#pragma unroll
for(int e=0;e<DPT;++e)acc[e]=0.f;
const float*mlb=p.ws_ml+((size_t)sb*128+rr)*2;
const float*xb=p.ws_o+((size_t)sb*128+rr)*64+part*DPT;
#pragma unroll 1
for(int s0=0;s0<np;s0+=NPC,mlb+=NPC*256,xb+=NPC*8192){
float2 ml[NPC];
float x[NPC][DPT];
#pragma unroll
for(int k=0;k<NPC;++k){
if(s0+k<np){
ml[k]=ldcg2(mlb+k*256);
const float*xp=xb+k*8192;
if constexpr(DPT==4){
const float4 f=ldcg4(xp);
x[k][0]=f.x;x[k][1]=f.y;x[k][2]=f.z;x[k][3]=f.w;
}else{
const float2 f=ldcg2(xp);
x[k][0]=f.x;x[k][1]=f.y;
}
}else{
ml[k]=make_float2(-INFINITY,0.f);
#pragma unroll
for(int e=0;e<DPT;++e)x[k][e]=0.f;
}
}
float Mn=M;
#pragma unroll
for(int k=0;k<NPC;++k)Mn=fmaxf(Mn,ml[k].x);
const float sc=(M== -INFINITY)?0.f:ex2(M-Mn);
L*=sc;
#pragma unroll
for(int e=0;e<DPT;++e)acc[e]*=sc;
#pragma unroll
for(int k=0;k<NPC;++k){
const float wt=(ml[k].x== -INFINITY)?0.f:ex2(ml[k].x-Mn);
L=fmaf(ml[k].y,wt,L);
#pragma unroll
for(int e=0;e<DPT;++e)acc[e]=fmaf(x[k][e],wt,acc[e]);
}
M=Mn;
}
if(tid==0)STAMP(23);
const float inv=__fdividef(vscale,L);
float ss=0.f;
#pragma unroll
for(int e=0;e<DPT;++e){
acc[e]*=inv;
ss=fmaf(acc[e],acc[e],ss);
}
#pragma unroll
for(int of=1;of<TPR;of<<=1)ss+=__shfl_xor_sync(FULL,ss,of);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
if(act){
uint32_t ov[DPT/2];
#pragma unroll
for(int e=0;e<DPT/2;++e){
const float2 gt=bf2f(gw[e]);
const float s0=__fdividef(1.f,1.f+__expf(-gt.x)),s1=__fdividef(1.f,1.f+__expf(-gt.y));
__nv_bfloat162 v2=__floats2bfloat162_rn(acc[2*e]*rn*s0,acc[2*e+1]*rn*s1);
ov[e]= *reinterpret_cast<uint32_t*>(&v2);
}
__nv_bfloat16*orow=p.out+((size_t)(r*8+j)*p.Hq+hh*8+qh)*64+part*DPT;
if constexpr(DPT==4){
*reinterpret_cast<uint2*>(orow)=make_uint2(ov[0],ov[1]);
}else{
*reinterpret_cast<uint32_t*>(orow)=ov[0];
}
}
}
}
__global__ void __launch_bounds__(NTHR,1)svff_kernel(const __grid_constant__ Params p){
extern __shared__ __align__(1024)uint8_t smem_raw[];
Smem&S= *reinterpret_cast<Smem*>(smem_raw+((1024u-(smem_u32(smem_raw)&1023u))&1023u));
asm volatile("griddepcontrol.wait;" ::: "memory");
constexpr unsigned FULL=0xffffffffu;
const int tid=threadIdx.x,lane=tid&31;
const int warp=__shfl_sync(FULL,tid>>5,0);
const int wg=warp>>2;
const int c=blockIdx.x,G=gridDim.x;
const int h=wg&1,par=(wg>>1)&1,w=warp&3,g=lane>>2,tig=lane&3;
if(tid==0)STAMP(0);
if(tid==0)STAMPC(121);
int fprev=0;
if(warp==1&&lane==0){
#pragma unroll
for(int i=0;i<NSTG;++i){
mbar_init(&S.fullk[i],NPRO);
mbar_init(&S.fullv[i],NPRO);
mbar_init(&S.vtready[i],NHLP);
mbar_init(&S.kfree[i],8);
mbar_init(&S.vfree[i],4);
mbar_init(&S.vtfree[i],8);
}
#pragma unroll
for(int i=0;i<16;++i)mbar_init(&S.ptready[i],65);
mbar_init(&S.newready,256);
asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
if(warp==0){
if(lane==0)fprev=ld_relaxed(p.flags+c);
const int B=p.B;
const unsigned uG=(unsigned)G,uc=(unsigned)c;
int sq[2],ntk[2],ne[2],inc[2];
#pragma unroll
for(int k=0;k<2;++k){
const int r=lane+32*k;
sq[k]=r<B?__ldg(p.seq_lens+r):0;
}
#pragma unroll
for(int k=0;k<2;++k){
const int r=lane+32*k;
ntk[k]=(sq[k]+TK-1)/TK;
ne[k]=r<B?max(ntk[k],1):0;
}
inc[0]=warp_iscan(ne[0]);
inc[1]=warp_iscan(ne[1])+__shfl_sync(FULL,inc[0],31);
const unsigned T=(unsigned)__shfl_sync(FULL,inc[1],31);
const bool big=T>=uG;
const unsigned glo=uc*T/uG,gend=(uc+1)*T/uG;
int np[2],cf[2],cl[2];
bool ov[2];
#pragma unroll
for(int k=0;k<2;++k){
const int r=lane+32*k;
const unsigned p0=(unsigned)(inc[k]-ne[k]),p1=(unsigned)inc[k];
np[k]=0;
cf[k]=0;
cl[k]= -1;
ov[k]=false;
if(r<B){
const unsigned ucf=((p0+1)*uG-1)/T;
const unsigned ucl=(p1*uG-1)/T;
cf[k]=(int)ucf;
cl[k]=(int)ucl;
np[k]=(int)(big?ucl-ucf+1:(unsigned)ne[k])+(p1<(ucl+1)*T/uG?1:0);
ov[k]=max(glo,p0)<min(gend,p1);
}
}
int sb[2];
sb[0]=warp_iscan(np[0]);
sb[1]=warp_iscan(np[1])+__shfl_sync(FULL,sb[0],31);
const unsigned m0=__ballot_sync(FULL,ov[0]),m1=__ballot_sync(FULL,ov[1]);
const int nseg=__popc(m0)+__popc(m1);
const int ra=m0?__ffs(m0)-1:(m1?31+__ffs(m1):0);
#pragma unroll
for(int k=0;k<2;++k){
const int r=lane+32*k;
const int p0=inc[k]-ne[k],p1=inc[k];
if(r<B){
S.req_seq[r]=sq[k];
S.req_nte[r]=ne[k];
S.req_cf[r]=cf[k];
S.req_cl[r]=cl[k];
S.req_np[r]=np[k];
S.req_sb[r]=sb[k]-np[k];
}
if(ov[k]){
const int s=r-ra,lo=max((int)glo,p0),hi=min((int)gend,p1);
S.seg_r[s]=r;
S.seg_lt0[s]=lo-p0;
S.seg_n[s]=hi-lo;
S.seg_g0[s]=lo-(int)glo;
S.seg_end[s]=hi-(int)glo;
S.seg_pos0[s]=ntk[k]==0? -(1<<30):sq[k]-TK*ntk[k]+TK*((int)glo-p0);
S.seg_pto[s]=r*p.max_pages;
S.seg_slot[s]=sb[k]-np[k]+(big?c-cf[k]:lo-p0);
}
}
if(lane==0){
S.seg_end[nseg]=0x7fffffff;
S.seg_pos0[nseg]= -(1<<30);
S.seg_pto[nseg]=0;
S.nseg=nseg;
S.ntiles=(int)(gend-glo);
}
__syncwarp();
if(lane==0){
const unsigned uB=(unsigned)B;
const int fr0=(int)(uc*128u*uB/uG),fr1=(int)((uc+1)*128u*uB/uG);
S.fr0=fr0;
S.fr1=fr1;
int npm=0;
if(fr1>fr0){
const int ra0=fr0>>7,rb=(fr1-1)>>7;
S.pc0=S.req_cf[ra0];
S.pc1=S.req_cl[rb];
for(int r=ra0;r<=rb;++r)npm=max(npm,S.req_np[r]);
}else{
S.pc0=0;
S.pc1= -1;
}
S.ftpr=npm<=8?16:32;
}
}
__syncthreads();
const int nseg=S.nseg,ntiles=S.ntiles;
if(tid==0)STAMP(1);
if(wg>=4&&wg<4+ATD_NISS){
asm volatile("setmaxnreg.dec.sync.aligned.u32 " ATD_STR(ATD_IREG)";\n" ::: "memory");
const int ip=wg-4;
const int q=(tid-NCON)&127,cch=q&7,r0=q>>3;
const uint32_t so0=(uint32_t)(r0*128+((cch^(r0&7))<<4));
constexpr int PLA=6;
#if ATD_PFC
int fend=S.seg_end[0],fpos=S.seg_pos0[0];
const int*fpt=p.page_table+S.seg_pto[0];
#endif
auto pfetch=[&](const int j){
if(q<64){
#if ATD_PFC
if(j>=fend){
int s=1;
while(j>=S.seg_end[s])++s;
fend=S.seg_end[s];
fpos=S.seg_pos0[s];
fpt=p.page_table+S.seg_pto[s];
}
#else
int s=0;
while(j>=S.seg_end[s])++s;
const int fpos=S.seg_pos0[s];
const int*const fpt=p.page_table+S.seg_pto[s];
#endif
const int pos=fpos+TK*j;
const bool ok=pos+q>=0;
cp4ca(smem_u32(&S.pt[j&15][q]),ok?(const void*)(fpt+pos+q):(const void*)p.page_table,ok?4:0);
cp_mbar_arrive(&S.ptready[j&15]);
if(q==0){
S.tmeta[j&15]=pos>=0?(int)0x80000000:pos;
mbar_arrive(&S.ptready[j&15]);
}
}
};
auto issue=[&](const unsigned i){
const unsigned s=i%NSTG,u=i/NSTG;
mbar_wait(&S.ptready[i&15],(i>>4)&1);
const uint32_t kd=smem_u32(&S.k[s][0])+so0,vd=smem_u32(&S.v[s][0])+so0;
const int tm=S.tmeta[i&15];
uint32_t pe[4];
#pragma unroll
for(int k=0;k<4;++k)pe[k]=(uint32_t)S.pt[i&15][r0+16*k];
if(tm==(int)0x80000000){
if(u>0)mbar_wait(&S.kfree[s],(u-1)&1);
#pragma unroll
for(int k=0;k<4;++k)cp16(kd+k*2048,p.k_cache+cch*16+(uint64_t)pe[k]*128u,16);
cp_mbar_arrive(&S.fullk[s]);
if(u>0)mbar_wait(&S.vfree[s],(u-1)&1);
#pragma unroll
for(int k=0;k<4;++k)cp16(vd+k*2048,p.v_cache+cch*16+(uint64_t)pe[k]*128u,16);
cp_mbar_arrive(&S.fullv[s]);
return;
}
int nb[4];
#pragma unroll
for(int k=0;k<4;++k)nb[k]=(tm+r0+16*k>=0)?16:0;
if(u>0)mbar_wait(&S.kfree[s],(u-1)&1);
#pragma unroll
for(int k=0;k<4;++k)cp16(kd+k*2048,p.k_cache+cch*16+(uint64_t)pe[k]*128u,nb[k]);
cp_mbar_arrive(&S.fullk[s]);
if(u>0)mbar_wait(&S.vfree[s],(u-1)&1);
#pragma unroll
for(int k=0;k<4;++k)cp16(vd+k*2048,p.v_cache+cch*16+(uint64_t)pe[k]*128u,nb[k]);
cp_mbar_arrive(&S.fullv[s]);
};
if(ntiles>0){
#pragma unroll 1
for(int j=ip;j<PLA;j+=ATD_NISS)pfetch(j);
#pragma unroll 1
for(unsigned i=ip;i<(unsigned)ntiles;i+=ATD_NISS){
pfetch((int)i+PLA);
issue(i);
}
}
if(q==0)STAMP(3);
asm volatile("cp.async.wait_all;\n" ::: "memory");
return;
}
if(wg==4+ATD_NISS){
asm volatile("setmaxnreg.dec.sync.aligned.u32 " ATD_STR(ATD_HREG)";\n" ::: "memory");
const int q=tid-NCON-ATD_NISS*NPRO;
#if ATD_HLEAN
const int hm=lane>>3,hl7=lane&7,hcp=lane>>2;
uint32_t ldo[4];
#pragma unroll
for(int j=0;j<4;++j)
ldo[j]=(uint32_t)((16*w+8*(hm&1)+hl7)*128+16*((2*j+(hm>>1))^hl7));
const uint32_t sto=(uint32_t)(128*hcp+((w^(hcp&3))<<4)+4*(lane&3));
const uint32_t v0=smem_u32(&S.v[0][0]),vt0=smem_u32(&S.vt[0][0][0])+sto;
#endif
#pragma unroll 1
for(int i=0;i<ntiles;++i){
const int s=i%NSTG,u=i/NSTG;
mbar_wait(&S.fullv[s],u&1);
if(u>0)mbar_wait(&S.vtfree[s],(u-1)&1);
#if ATD_HLEAN
const uint32_t vs=v0+(uint32_t)s*STAGEB,vd=vt0+(uint32_t)s*8192u;
#pragma unroll
for(int j=0;j<4;++j){
uint32_t r0,r1,r2,r3;
ldsm_x4_t(vs+ldo[j],r0,r1,r2,r3);
const uint32_t o0=(uint32_t)((j>>1)*4096+1024*2*(j&1));
sts32(vd+o0,prmt(r0,r1,0x6420u));
sts32(vd+o0+64,prmt(r0,r1,0x7531u));
sts32(vd+o0+1024,prmt(r2,r3,0x6420u));
sts32(vd+o0+1088,prmt(r2,r3,0x7531u));
}
#else
const uint32_t vsrc=smem_u32(&S.v[s][0]);
#pragma unroll
for(int hh=0;hh<2;++hh)vtrans128(vsrc,smem_u32(&S.vt[s][hh][0]),hh,w,lane);
#endif
__syncwarp();
if(lane==0)mbar_arrive(&S.vfree[s]);
fence_proxy_async();
mbar_arrive(&S.vtready[s]);
}
if(q==0)STAMP(2);
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 " ATD_STR(ATD_CREG)";\n" ::: "memory");
const float kscale=__ldg(p.k_scale),vscale=__ldg(p.v_scale);
const float sl2=p.scale_log2*kscale;
if(wg==3&&ntiles>0)bar_arrive(10,256);
auto q_load=[&](const int r,uint2(&qr)[2][4]){
#pragma unroll
for(int hf=0;hf<2;++hf){
const __nv_bfloat16*qrow=p.qkv+(size_t)(r*8+2*w+hf)*p.ld_qkv+(h*8+g)*64;
#pragma unroll
for(int k4=0;k4<4;++k4)qr[hf][k4]= *reinterpret_cast<const uint2*>(qrow+16*k4+4*tig);
}
};
auto q_store=[&](const uint2(&qr)[2][4],const int sl){
#pragma unroll
for(int hf=0;hf<2;++hf){
float x[16];
#pragma unroll
for(int k4=0;k4<4;++k4){
const float2 a=bf2f(qr[hf][k4].x),c2=bf2f(qr[hf][k4].y);
x[4*k4]=a.x;x[4*k4+1]=a.y;x[4*k4+2]=c2.x;x[4*k4+3]=c2.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<16;++e)ss=fmaf(x[e],x[e],ss);
ss=quad_sum(ss);
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<16;++e)x[e]*=rn;
const int R=16*w+8*hf+g;
#pragma unroll
for(int k4=0;k4<4;++k4)
sts32(smem_u32(&S.qs[sl][h][R*64+((k4^((R>>1)&3))<<4)+4*tig]),
e4m3x4f(x[4*k4],x[4*k4+1],x[4*k4+2],x[4*k4+3]));
}
};
auto new_prep=[&](const int r){
const int q=tid&127,part=q&7,tok=(q>>3)&7,kind=(q>>6)&1;
const int col=(kind?p.Hq+p.Hkv:p.Hq)*64+h*64+part*8;
const uint4 nraw= *reinterpret_cast<const uint4*>(p.qkv+(size_t)(r*8+tok)*p.ld_qkv+col);
const long long nloc=__ldg(p.cache_loc+r*8+tok);
const float isk=__fdividef(1.f,kscale),isv=__fdividef(1.f,vscale);
float x[8];
{
const float2 a0=bf2f(nraw.x),a1=bf2f(nraw.y),a2=bf2f(nraw.z),a3=bf2f(nraw.w);
x[0]=a0.x;x[1]=a0.y;x[2]=a1.x;x[3]=a1.y;x[4]=a2.x;x[5]=a2.y;x[6]=a3.x;x[7]=a3.y;
}
float ss=0.f;
#pragma unroll
for(int e=0;e<8;++e)ss=fmaf(x[e],x[e],ss);
ss=oct_sum(ss);
float sc=isv;
if(kind==0){
const float rn=rsqrtf(ss*(1.f/64.f)+1e-5f);
#pragma unroll
for(int e=0;e<8;++e)x[e]*=rn;
sc=isk;
}
const uint32_t w0=e4m3x4f(x[0]*sc,x[1]*sc,x[2]*sc,x[3]*sc);
const uint32_t w1=e4m3x4f(x[4]*sc,x[5]*sc,x[6]*sc,x[7]*sc);
if(kind==0){
*reinterpret_cast<uint2*>(&S.kn[h][tok*64+(((part>>1)^((tok>>1)&3))<<4)+(part&1)*8])=make_uint2(w0,w1);
}else{
*reinterpret_cast<uint2*>(&S.vn[h][tok*64+part*8])=make_uint2(w0,w1);
}
uint8_t*dst=(kind?p.v_cache:p.k_cache)+(size_t)nloc*128+h*64+part*8;
*reinterpret_cast<uint2*>(dst)=make_uint2(w0,w1);
bar_sync(8+h,128);
if(q<64){
const int d=q;
uint32_t vv[8];
#pragma unroll
for(int kk=0;kk<8;++kk)vv[kk]=S.vn[h][kk*64+d];
const uint32_t c0=vv[0]|(vv[1]<<8),c1=vv[2]|(vv[3]<<8),c2=vv[4]|(vv[5]<<8),c3=vv[6]|(vv[7]<<8);
const uint32_t base=smem_u32(&S.vtn[h][0])+d*64;
const int sw=(d>>1)&3;
sts128(base+((0^sw)<<4),c0,c1,c2,c3);
sts128(base+((1^sw)<<4),0u,0u,0u,0u);
}
fence_proxy_async();
mbar_arrive(&S.newready);
};
float o[32];
#pragma unroll
for(int e=0;e<32;++e)o[e]=0.f;
float cr[2]={-INFINITY,-INFINITY};
float ls[2]={0.f,0.f};
const uint32_t kh0=smem_u32(&S.k[0][0])+h*64;
#if ATD_DSC
uint64_t kd_0=desc_sw128(kh0),vt_0=desc_sw64(smem_u32(&S.vt[0][h][0])),qd_0=desc_sw64(smem_u32(&S.qs[0][h][0]));
#if ATD_DSC == 2
asm volatile("" : "+l"(kd_0),"+l"(vt_0),"+l"(qd_0));
#endif
auto kdesc=[&](const unsigned sg){return kd_0+((uint64_t)sg<<9);};
auto vtdesc=[&](const unsigned sg){return vt_0+((uint64_t)sg<<9);};
#else
auto kdesc=[&](const unsigned sg){return desc_sw128(kh0+sg*STAGEB);};
auto vtdesc=[&](const unsigned sg){return desc_sw64(smem_u32(&S.vt[sg][h][0]));};
#endif
auto rowmax=[&](const float(&s)[32],float&m0,float&m1){
m0= -INFINITY;
m1= -INFINITY;
#pragma unroll
for(int n8=0;n8<8;++n8){
m0=fmaxf(m0,fmaxf(s[4*n8],s[4*n8+1]));
m1=fmaxf(m1,fmaxf(s[4*n8+2],s[4*n8+3]));
}
};
auto pack=[&](const float(&s)[32],uint32_t(&pq)[2][4],float&t0s,float&t1s){
const float d0=(cr[0]== -INFINITY)?0.f:cr[0],d1=(cr[1]== -INFINITY)?0.f:cr[1];
t0s=0.f;
t1s=0.f;
#pragma unroll
for(int kk=0;kk<2;++kk){
const float*sv=s+16*kk;
{
const float a0=ex2(fmaf(sv[0],sl2,-d0)),a1=ex2(fmaf(sv[1],sl2,-d0));
const float a2=ex2(fmaf(sv[4],sl2,-d0)),a3=ex2(fmaf(sv[5],sl2,-d0));
pq[kk][0]=e4m3x4f(a0,a1,a2,a3);
t0s+=(a0+a1)+(a2+a3);
}
{
const float a0=ex2(fmaf(sv[2],sl2,-d1)),a1=ex2(fmaf(sv[3],sl2,-d1));
const float a2=ex2(fmaf(sv[6],sl2,-d1)),a3=ex2(fmaf(sv[7],sl2,-d1));
pq[kk][1]=e4m3x4f(a0,a1,a2,a3);
t1s+=(a0+a1)+(a2+a3);
}
{
const float a0=ex2(fmaf(sv[8],sl2,-d0)),a1=ex2(fmaf(sv[9],sl2,-d0));
const float a2=ex2(fmaf(sv[12],sl2,-d0)),a3=ex2(fmaf(sv[13],sl2,-d0));
pq[kk][2]=e4m3x4f(a0,a1,a2,a3);
t0s+=(a0+a1)+(a2+a3);
}
{
const float a0=ex2(fmaf(sv[10],sl2,-d1)),a1=ex2(fmaf(sv[11],sl2,-d1));
const float a2=ex2(fmaf(sv[14],sl2,-d1)),a3=ex2(fmaf(sv[15],sl2,-d1));
pq[kk][3]=e4m3x4f(a0,a1,a2,a3);
t1s+=(a0+a1)+(a2+a3);
}
}
};
auto store_state=[&](const int slot){
const float l0=quad_sum(ls[0]),l1=quad_sum(ls[1]);
const int R0=h*64+16*w+g,R1=R0+8;
float*wo=p.ws_o+(size_t)slot*8192;
#pragma unroll
for(int n8=0;n8<8;++n8){
*reinterpret_cast<float2*>(wo+R0*64+8*n8+2*tig)=make_float2(o[4*n8],o[4*n8+1]);
*reinterpret_cast<float2*>(wo+R1*64+8*n8+2*tig)=make_float2(o[4*n8+2],o[4*n8+3]);
}
if(tig==0){
float*wml=p.ws_ml+(size_t)slot*256;
*reinterpret_cast<float2*>(wml+R0*2)=make_float2(cr[0],l0);
*reinterpret_cast<float2*>(wml+R1*2)=make_float2(cr[1],l1);
}
};
int nuse=0;
if(nseg>0){
if(par==0){
uint2 qa[2][4],qb[2][4];
q_load(S.seg_r[0],qa);
if(nseg>1)q_load(S.seg_r[1],qb);
q_store(qa,0);
if(nseg>1)q_store(qb,1);
fence_proxy_async();
}else{
const int r=S.seg_r[0];
if(S.seg_lt0[0]+S.seg_n[0]==S.req_nte[r])new_prep(r);
}
bar_sync(1+h,256);
}
if(tid==0)STAMP(5);
float s[32];
uint32_t pc[2][4];
int st=0;
#pragma unroll 1
for(int sgi=0;sgi<nseg;++sgi){
const int r=S.seg_r[sgi],n=S.seg_n[sgi],g0=S.seg_g0[sgi],lt0=S.seg_lt0[sgi];
const int seq=S.req_seq[r];
const bool hasnew=lt0+n==S.req_nte[r];
const bool lastseg=sgi+1==nseg;
if(sgi>0&&(sgi>1||hasnew)){
bar_sync(6,NCON);
fence_proxy_async();
if(par==0){
if(sgi>1){
uint2 qa[2][4];
q_load(r,qa);
q_store(qa,sgi&1);
fence_proxy_async();
}
}else if(hasnew){
new_prep(r);
}
if(sgi>1)bar_sync(1+h,256);
}
#if ATD_DSC
const uint64_t qd=qd_0+((uint64_t)(sgi&1)<<9);
#else
const uint64_t qd=desc_sw64(smem_u32(&S.qs[sgi&1][h][0]));
#endif
const uint64_t qd2=qd+2;
const unsigned ug0=(unsigned)g0,uend=ug0+(unsigned)n;
auto turn_wait=[&](){bar_sync(10+wg,256);};
const int nbar=10+((wg+1)&3);
auto turn_pass=[&](const unsigned i){
const bool nxt=(h==0)|(i+1<uend);
if(nxt| !lastseg)bar_arrive(nxt?nbar:10,256);
};
if(par<n){
const unsigned i=ug0+par,sp=i%NSTG,up=(i/NSTG)&1;
float s4[4]={0.f,0.f,0.f,0.f};
#pragma unroll
for(int e=0;e<4;++e)reg_fence(s4[e]);
const bool nk=hasnew&&par==0;
mbar_wait(&S.fullk[sp],up);
if(tid==0&&sgi==0)STAMP(6);
fence_proxy_async();
wgmma_fence();
wg_qks0(s,qd,kdesc(sp));
wg_qks1(s,qd2,kdesc(sp)+2);
wgmma_commit();
if(nk){
mbar_wait(&S.newready,nuse&1);
wgmma_fence();
wg_qk8s0(s4,qd,desc_sw64(smem_u32(&S.kn[h][0])));
wg_qk8s1(s4,qd2,desc_sw64(smem_u32(&S.kn[h][0]))+2);
wgmma_commit();
}
wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(s[e]);
#pragma unroll
for(int e=0;e<4;++e)reg_fence(s4[e]);
__syncwarp();
if(lane==0)mbar_arrive(&S.kfree[sp]);
if(par==0&&lt0==0){
const int base0=seq-TK*((seq+TK-1)/TK);
const int lim=seq==0?0x7fffffff:0;
#pragma unroll
for(int n8=0;n8<8;++n8)
#pragma unroll
for(int e=0;e<2;++e){
if(base0+8*n8+2*tig+e<lim){
s[4*n8+e]= -INFINITY;
s[4*n8+2+e]= -INFINITY;
}
}
}
{
float m0,m1;
rowmax(s,m0,m1);
if(nk){
#pragma unroll
for(int e=0;e<4;++e){
const int hf=e>>1,key=2*tig+(e&1);
if(key>2*w+hf)s4[e]= -INFINITY;
}
m0=fmaxf(m0,fmaxf(s4[0],s4[1]));
m1=fmaxf(m1,fmaxf(s4[2],s4[3]));
}
cr[0]=quad_max(m0)*sl2;
cr[1]=quad_max(m1)*sl2;
}
turn_wait();
uint32_t pm[4]={0u,0u,0u,0u};
if(nk){
const float d0=(cr[0]== -INFINITY)?0.f:cr[0],d1=(cr[1]== -INFINITY)?0.f:cr[1];
const float p0=ex2(fmaf(s4[0],sl2,-d0)),p1=ex2(fmaf(s4[1],sl2,-d0));
const float p2=ex2(fmaf(s4[2],sl2,-d1)),p3=ex2(fmaf(s4[3],sl2,-d1));
ls[0]+=p0+p1;
ls[1]+=p2+p3;
pm[0]=e4m3x4f(p0,p1,0.f,0.f);
pm[1]=e4m3x4f(p2,p3,0.f,0.f);
}
{
float t0s,t1s;
pack(s,pc,t0s,t1s);
ls[0]+=t0s;
ls[1]+=t1s;
}
turn_pass(i);
mbar_wait(&S.vtready[sp],up);
#pragma unroll
for(int e=0;e<4;++e)reg_fence_u(pm[e]);
#pragma unroll
for(int kk=0;kk<2;++kk)
#pragma unroll
for(int e=0;e<4;++e)reg_fence_u(pc[kk][e]);
#pragma unroll
for(int e=0;e<32;++e)reg_fence(o[e]);
wgmma_fence();
if(nk)wg_pv(o,pm,desc_sw64(smem_u32(&S.vtn[h][0])));
{
const uint64_t vd=vtdesc(sp);
wg_pv(o,pc[0],vd);
wg_pv(o,pc[1],vd+2);
}
wgmma_commit();
}
#pragma unroll 1
for(unsigned i=ug0+par+2;i<uend;i+=2,++st){
const unsigned sg=i%NSTG,u=(i/NSTG)&1;
const bool cs=(tid==0)&&(st<4);
if(cs)STAMPC(32+8*st+0);
mbar_wait(&S.fullk[sg],u);
fence_proxy_async();
if(cs)STAMPC(32+8*st+1);
wgmma_fence();
wg_qks0(s,qd,kdesc(sg));
wg_qks1(s,qd2,kdesc(sg)+2);
wgmma_commit();
if(cs)STAMPC(32+8*st+2);
wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(s[e]);
__syncwarp();
if(lane==0){
mbar_arrive(&S.kfree[sg]);
mbar_arrive(&S.vtfree[(i-2)%NSTG]);
}
if(cs)STAMPC(32+8*st+3);
{
float m0,m1;
rowmax(s,m0,m1);
if(__any_sync(FULL,(fmaf(m0,sl2,-cr[0])>8.f)||(fmaf(m1,sl2,-cr[1])>8.f))){
#pragma unroll
for(int e=0;e<32;++e)reg_fence(o[e]);
m0=quad_max(m0)*sl2;
m1=quad_max(m1)*sl2;
const float n0=fmaxf(m0,cr[0]),n1=fmaxf(m1,cr[1]);
const float al0=(cr[0]== -INFINITY)?0.f:ex2(cr[0]-n0),al1=(cr[1]== -INFINITY)?0.f:ex2(cr[1]-n1);
#pragma unroll
for(int n8=0;n8<8;++n8){
o[4*n8]*=al0;o[4*n8+1]*=al0;
o[4*n8+2]*=al1;o[4*n8+3]*=al1;
}
ls[0]*=al0;
ls[1]*=al1;
cr[0]=n0;
cr[1]=n1;
}
}
float t0s,t1s;
turn_wait();
pack(s,pc,t0s,t1s);
turn_pass(i);
ls[0]+=t0s;
ls[1]+=t1s;
if(cs)STAMPC(32+8*st+4);
mbar_wait(&S.vtready[sg],u);
if(cs)STAMPC(32+8*st+5);
#pragma unroll
for(int kk=0;kk<2;++kk)
#pragma unroll
for(int e=0;e<4;++e)reg_fence_u(pc[kk][e]);
wgmma_fence();
{
const uint64_t vd=vtdesc(sg);
wg_pv(o,pc[0],vd);
wg_pv(o,pc[1],vd+2);
}
wgmma_commit();
if(cs)STAMPC(32+8*st+6);
if(tid==0&&st<8)STAMP(7+st);
}
wgmma_wait<0>();
#pragma unroll
for(int e=0;e<32;++e)reg_fence(o[e]);
if(par<n){
__syncwarp();
if(lane==0)mbar_arrive(&S.vtfree[(ug0+par+2u*((unsigned)(n-1-par)>>1))%NSTG]);
}
if(hasnew)++nuse;
if(!lastseg){
store_state(S.seg_slot[sgi]+par);
#pragma unroll
for(int e=0;e<32;++e)o[e]=0.f;
cr[0]=cr[1]= -INFINITY;
ls[0]=ls[1]=0.f;
}
}
if((tid&127)==0)STAMP((par?24:16)+h);
if(tid==0)STAMPC(95);
#ifdef ATD_DBG
if(tid==0&&p.dbg)p.dbg[(size_t)blockIdx.x*128+125]=st;
#endif
const uint8_t*const gsm=reinterpret_cast<const uint8_t*>(&S.v[0][0]);
auto gate_prefetch=[&](){
const int fr0=S.fr0,fr1=S.fr1,ftpr=S.ftpr;
const int gr=fr0+tid/ftpr,part=tid%ftpr;
if(gr<fr1){
const int r=gr>>7,rr=gr&127,hh=rr>>6,R=rr&63,j=R>>3,qh=R&7;
const __nv_bfloat16*gp=p.qkv+(size_t)(r*8+j)*p.ld_qkv+(p.Hq+2*p.Hkv)*64+(hh*8+qh)*64;
if(ftpr==16)cp8ca(smem_u32(gsm+tid*8),gp+part*4);
else cp4ca(smem_u32(gsm+tid*8),gp+part*2,4);
}
asm volatile("cp.async.commit_group;\n" ::: "memory");
};
if(nseg==0)gate_prefetch();
if(nseg>0){
bar_sync(4,NCON);
gate_prefetch();
if(tid==0)STAMPC(96);
fence_proxy_async();
float*mb=reinterpret_cast<float*>(&S.k[0][0])+h*(36*128);
const int ct=tid&127;
if(par){
#pragma unroll
for(int e=0;e<32;++e)mb[e*128+ct]=o[e];
mb[32*128+ct]=cr[0];
mb[33*128+ct]=cr[1];
mb[34*128+ct]=ls[0];
mb[35*128+ct]=ls[1];
}
bar_sync(5,NCON);
if(tid==0)STAMPC(97);
if(!par){
const float c0=mb[32*128+ct],c1=mb[33*128+ct];
const float n0=fmaxf(cr[0],c0),n1=fmaxf(cr[1],c1);
const float a0=(cr[0]== -INFINITY)?0.f:ex2(cr[0]-n0),b0=(c0== -INFINITY)?0.f:ex2(c0-n0);
const float a1=(cr[1]== -INFINITY)?0.f:ex2(cr[1]-n1),b1=(c1== -INFINITY)?0.f:ex2(c1-n1);
#pragma unroll
for(int n8=0;n8<8;++n8){
o[4*n8]=fmaf(mb[(4*n8)*128+ct],b0,o[4*n8]*a0);
o[4*n8+1]=fmaf(mb[(4*n8+1)*128+ct],b0,o[4*n8+1]*a0);
o[4*n8+2]=fmaf(mb[(4*n8+2)*128+ct],b1,o[4*n8+2]*a1);
o[4*n8+3]=fmaf(mb[(4*n8+3)*128+ct],b1,o[4*n8+3]*a1);
}
ls[0]=fmaf(mb[34*128+ct],b0,ls[0]*a0);
ls[1]=fmaf(mb[35*128+ct],b1,ls[1]*a1);
cr[0]=n0;
cr[1]=n1;
if(tid==0)STAMPC(98);
store_state(S.seg_slot[nseg-1]);
}
}
if(tid==0)STAMPC(99);
bar_sync(3,NCON);
if(tid==0)STAMPC(100);
if(tid==0){
STAMP(19);
st_release(p.flags+c,fprev+1);
STAMP(22);
}
if(warp==0){
const int target=__shfl_sync(FULL,fprev,0)+1;
const int pc0=S.pc0,pc1=S.pc1;
#pragma unroll 1
for(int cc=pc0;cc<=pc1;cc+=32){
unsigned n=0;
for(;;){
const int v=(cc+lane<=pc1)?ld_acquire(p.flags+cc+lane):target;
if(__all_sync(FULL,v>=target))break;
if(++n>(1u<<24))atd_spin_fail();
}
}
if(lane==0)STAMP(20);
}
bar_sync(3,NCON);
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("cp.async.wait_all;\n" ::: "memory");
if(S.ftpr==16)fin_rows<16,8>(p,S,tid,vscale,gsm);
else fin_rows<32,ATD_FNPC32>(p,S,tid,vscale,gsm);
if(tid==0)STAMP(21);
}
}
int64_t atd_svff_occupancy(){
int occ=0;
const int sm=(int)sizeof(Smem)+1024;
cudaFuncSetAttribute(svff_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sm);
cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,svff_kernel,NTHR,sm);
return occ;
}
void atd_svff_run(torch::Tensor qkv,torch::Tensor seq_lens,torch::Tensor cache_loc,torch::Tensor k_cache,
torch::Tensor v_cache,torch::Tensor page_table,torch::Tensor k_scale,torch::Tensor v_scale,
torch::Tensor out,torch::Tensor ws_o,torch::Tensor ws_ml,torch::Tensor flags,int64_t B,int64_t Hq,
int64_t Hkv,int64_t P,double scale_log2,int64_t G,int64_t dbg){
Params p;
p.qkv=reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
p.seq_lens=seq_lens.data_ptr<int>();
p.cache_loc=cache_loc.data_ptr<int64_t>();
p.k_cache=reinterpret_cast<uint8_t*>(k_cache.data_ptr());
p.v_cache=reinterpret_cast<uint8_t*>(v_cache.data_ptr());
p.page_table=page_table.data_ptr<int>();
p.k_scale=k_scale.data_ptr<float>();
p.v_scale=v_scale.data_ptr<float>();
p.out=reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
p.ws_o=ws_o.data_ptr<float>();
p.ws_ml=ws_ml.data_ptr<float>();
p.flags=flags.data_ptr<int>();
p.B=(int)B;p.Hq=(int)Hq;p.Hkv=(int)Hkv;
TORCH_CHECK(P==1,"atd_svff: page size 1");
TORCH_CHECK(Hkv==2&&Hq==16,"atd_svff: 2 KV heads x 8 query heads");
TORCH_CHECK(B>=1&&B<=MAXB,"atd_svff: 1-40 requests");
TORCH_CHECK(G>=1&&G<=1024,"atd_svff: grid");
TORCH_CHECK(ws_o.numel()>=(G+2*B)*8192&&ws_ml.numel()>=(G+2*B)*256&&flags.numel()>=G,
"atd_svff: workspace too small");
TORCH_CHECK(k_cache.numel()/(Hkv*64)<(1LL<<32),"atd_svff: cache rows must fit in 32 bits");
TORCH_CHECK(page_table.size(0)>=B&&(long long)B*page_table.size(1)<(1LL<<31),"atd_svff: page table");
TORCH_CHECK((long long)B*((page_table.size(1)+TK-1)/TK+1)*G<(1LL<<32)&&128LL*B*G<(1LL<<32),
"atd_svff: partition range");
p.max_pages=(int)page_table.size(1);
p.ld_qkv=(int)qkv.size(-1);
p.scale_log2=(float)scale_log2;
p.dbg=reinterpret_cast<long long*>(dbg);
cudaStream_t stream=at::cuda::getCurrentCUDAStream();
static bool init=false;
const int sm=(int)sizeof(Smem)+1024;
if(!init){
const cudaError_t e=cudaFuncSetAttribute(svff_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,sm);
TORCH_CHECK(e==cudaSuccess,"atd_svff: cudaFuncSetAttribute: ",cudaGetErrorString(e));
init=true;
}
{cudaLaunchConfig_t lc={};lc.gridDim=dim3((unsigned)G,1,1);lc.blockDim=dim3(NTHR);lc.dynamicSmemBytes=sm;
lc.stream=stream;cudaLaunchAttribute la[1];la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
la[0].val.programmaticStreamSerializationAllowed=1;lc.attrs=la;lc.numAttrs=1;
cudaLaunchKernelEx(&lc,svff_kernel,p);}
const cudaError_t e=cudaGetLastError();
TORCH_CHECK(e==cudaSuccess,"atd_svff: launch: ",cudaGetErrorString(e));
}
""")
ATDFF_CPP = r"""
int64_t atd_svff_occupancy();
void atd_svff_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
                  torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
                  torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor flags, int64_t B, int64_t Hq,
                  int64_t Hkv, int64_t P, double scale_log2, int64_t G, int64_t dbg);
"""


_ATDFF_WS = {}

_ATDFF_G = {}

ATDFF_FLAGS = ['-DATD_HLEAN=1']

ATDFF_MAX_CTAS = 132

ATDFF_MAXB = 40
_ATDFF_MOD = _bg_load(name="atd_svff_dl1", cpp_sources=ATDFF_CPP, cuda_sources=ATDFF_CUDA, functions=["atd_svff_run", "atd_svff_occupancy"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", *ATDFF_FLAGS],
extra_ldflags=["-Wl,--version-script=" + _ATC_VFF_MAP], verbose=False)


def atdff_module():
 return _ATDFF_MOD


def atdff_grid(mod, device):
 key = (str(device), id(mod))
 G = _ATDFF_G.get(key)
 if G is None:
  occ = int(mod.atd_svff_occupancy()) * torch.cuda.get_device_properties(device).multi_processor_count
  G = min(occ, ATDFF_MAX_CTAS)
  _ATDFF_G[key] = G
 return G


def atdff_ws(device):
 key = str(device)
 ws = _ATDFF_WS.get(key)
 if ws is None:
  n = ATDFF_MAX_CTAS + 2 * ATDFF_MAXB
  ws = (torch.empty(n * 8192, dtype=torch.float32, device=device),
torch.empty(n * 256, dtype=torch.float32, device=device),
torch.zeros(ATDFF_MAX_CTAS, dtype=torch.int32, device=device))
  _ATDFF_WS[key] = ws
 return ws


def atdff_ok(cfg):
 return (cfg["q_len"] == 8 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
and cfg["window"] == 0 and not cfg["rope_theta"] and cfg["page_size"] == 1 and 9 <= cfg["batch"] <= 33)


def atdff_fits(mod, device):
 return atdff_grid(mod, device) >= 1


def atdff_launch(data, mod=None, dbg=None):
 cfg = data["config"]
 B = cfg["batch"]
 qkv = data["qkv"]
 m = mod or atdff_module()
 G = atdff_grid(m, qkv.device)
 out = torch.empty((B, 8, 16 * 64), dtype=torch.bfloat16, device=qkv.device)
 ws_o, ws_ml, flags = atdff_ws(qkv.device)
 scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
 m.atd_svff_run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], data["page_table"],
data["k_scale"], data["v_scale"], out, ws_o, ws_ml, flags, B, 16, 2, cfg["page_size"], scale_log2, G,
0 if dbg is None else dbg.data_ptr())
 return out


_atc_vff_held_A_kernel_fn = A_kernel_fn


def A_kernel_fn(data):

 if atdff_ok(data["config"]):
  return atdff_launch(data)
 return _atc_vff_held_A_kernel_fn(data)








E4_B1D = True
E4_CUDA_SRC = (r"""
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
namespace e4b1d{
"""+_d39+r"""__device__ __forceinline__ uint4 ldcg4(const void*p){
uint4 v;asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w): "l"(p): "memory");return v;}
__device__ __forceinline__ float bfl(uint32_t u,int hi){return __uint_as_float(hi?(u&0xffff0000u):(u<<16));}



constexpr int CW=8,NT=2,KC=4,ST=4,SBK=4,KS=CW/NT,HID=8192,NOUT=4096;
constexpr int SBB=SBK*3072+128,WS=NT*(KC/SBK)*SBB,SB=(WS+1023)/1024*1024;
constexpr int KB=HID/128,NKC=KB/KC;


constexpr int OFF_UX=ST*SB,OFF_BE=OFF_UX+HID*4,OFF_WN=OFF_BE+HID*4,OFF_RED=OFF_WN+HID*2;
constexpr int OFF_FXB=OFF_RED+CW*32*4*4,OFF_R12=OFF_FXB+NT*16*8*4,OFF_BAR=OFF_R12+16*4;
constexpr int SMEM=OFF_BAR+(2*ST+2)*8+1024;
struct BD{
const float*s;const __nv_bfloat16*a;const float*al;const float*be;const __nv_bfloat16*wn;float*s1;
float eps_post,eps;
};

__global__ void __launch_bounds__(CW*32+64,2)pooler_bd(const uint8_t*__restrict__ Wc,__nv_bfloat16*__restrict__ out,
const int*__restrict__ tptr,const int*__restrict__ tpos,const float*__restrict__ tval,const BD A){
extern __shared__ __align__(1024)uint8_t smem_raw[];
uint8_t*smem=smem_raw+((1024u-(su32(smem_raw)&1023u))&1023u);
float*ux=(float*)(smem+OFF_UX);
const float*bes=(const float*)(smem+OFF_BE);
const uint32_t*wns=(const uint32_t*)(smem+OFF_WN);
float*red=(float*)(smem+OFF_RED);
float*fxb=(float*)(smem+OFF_FXB);
float*red1=(float*)(smem+OFF_R12);
float*red2=red1+8;
uint64_t*full=(uint64_t*)(smem+OFF_BAR);
uint64_t*empty=full+ST;
uint64_t*xbar=empty+ST;
uint64_t*fxbar=xbar+1;
const int rg=blockIdx.x;
const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if(threadIdx.x==0){
for(int s=0;s<ST;s++){mbar_init(full+s,1);mbar_init(empty+s,CW);}
mbar_init(xbar,1);mbar_init(fxbar,1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if(warp==CW){
if(lane==0){
uint64_t wpol;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(wpol));
mbar_expect(xbar,HID*4+HID*2);
bulk(smem+OFF_BE,A.be,HID*4,xbar);
bulk(smem+OFF_WN,A.wn,HID*2,xbar);
mbar_expect(full,WS);
bulk_ef(smem,Wc+(size_t)rg*(KB/SBK)*NT*SBB,WS,full,wpol);
asm volatile("griddepcontrol.wait;" ::: "memory");
for(int li=1;li<NKC;li++){
const int s=li%ST;
mbar_wait(empty+s,((li/ST)-1)&1);
mbar_expect(full+s,WS);
bulk_ef(smem+s*SB,Wc+((size_t)rg*(KB/SBK)+li*(KC/SBK))*NT*SBB,WS,full+s,wpol);
}
}
return;
}
const __nv_bfloat16*xs16=(const __nv_bfloat16*)(smem+OFF_UX);
if(warp==CW+1){
asm volatile("bar.sync 2, %0;" :: "r"(CW*32+32): "memory");
for(int i=lane;i<NT*16*8;i+=32)fxb[i]=0.f;
__syncwarp();
for(int tl2=0;tl2<NT;tl2++){
const int T2=rg*NT+tl2;
const int e0=__ldg(tptr+T2),e1=__ldg(tptr+T2+1);
for(int e=e0;e<e1;e++){
const int pos=__ldg(tpos+e),r=pos>>16,kk=pos&0xFFFF;
const float wv=__ldg(tval+2*e),cv=__ldg(tval+2*e+1);
if(lane==0){
const float xv=__bfloat162float(xs16[(kk>>3)*16+(kk&7)]);
fxb[(tl2*16+r)*8]+=fmaf(xv,wv,-xv*cv);
}
}
}
__syncwarp();
if(lane==0)asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(su32(fxbar)): "memory");
return;
}

const int tid=threadIdx.x;
#pragma unroll
for(int j=0;j<4;j++){
const int k0=j*2048+tid*8;
const float4 s0=__ldg(reinterpret_cast<const float4*>(A.s+k0)),s1=__ldg(reinterpret_cast<const float4*>(A.s+k0+4));
const float4 a0=__ldg(reinterpret_cast<const float4*>(A.al+k0)),a1=__ldg(reinterpret_cast<const float4*>(A.al+k0+4));
float4*up=reinterpret_cast<float4*>(ux+k0);
up[0]=make_float4(a0.x*s0.x,a0.y*s0.y,a0.z*s0.z,a0.w*s0.w);
up[1]=make_float4(a1.x*s1.x,a1.y*s1.y,a1.z*s1.z,a1.w*s1.w);
}
asm volatile("griddepcontrol.wait;" ::: "memory");
uint4 av[4];
#pragma unroll
for(int j=0;j<4;j++)av[j]=ldcg4(A.a+j*2048+tid*8);
float sq=0.f;
#pragma unroll
for(int j=0;j<4;j++){
const uint32_t w4[4]={av[j].x,av[j].y,av[j].z,av[j].w};
#pragma unroll
for(int i=0;i<8;i++){const float b=bfl(w4[i>>1],i&1);sq+=b*b;}
}
#pragma unroll
for(int m=16;m;m>>=1)sq+=__shfl_xor_sync(0xffffffffu,sq,m);
if(lane==0)red1[warp]=sq;
asm volatile("bar.sync 1, %0;" :: "r"(CW*32): "memory");
float tb=0.f;
#pragma unroll
for(int w=0;w<CW;w++)tb+=red1[w];
const float invb=rsqrtf(tb*(1.f/8192.f)+A.eps_post);
mbar_wait(xbar,0);
float ss=0.f;
#pragma unroll
for(int j=0;j<4;j++){
const int k0=j*2048+tid*8;
const float4*up=reinterpret_cast<const float4*>(ux+k0);
const float4 u0=up[0],u1=up[1];
const float4 b0= *reinterpret_cast<const float4*>(bes+k0),b1= *reinterpret_cast<const float4*>(bes+k0+4);
const uint4 wq= *reinterpret_cast<const uint4*>(wns+(k0>>1));
const float u[8]={u0.x,u0.y,u0.z,u0.w,u1.x,u1.y,u1.z,u1.w};
const float be[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
const uint32_t a4[4]={av[j].x,av[j].y,av[j].z,av[j].w},w4[4]={wq.x,wq.y,wq.z,wq.w};
float st[8];
uint32_t xo[4];
#pragma unroll
for(int i=0;i<8;i++){
st[i]=u[i]+be[i]*(bfl(a4[i>>1],i&1)*invb);
ss+=st[i]*st[i];
}
#pragma unroll
for(int i=0;i<4;i++){
const __nv_bfloat162 h2=__floats2bfloat162_rn(st[2*i]*(1.f+bfl(w4[i],0)),st[2*i+1]*(1.f+bfl(w4[i],1)));
xo[i]= *reinterpret_cast<const uint32_t*>(&h2);
}
*reinterpret_cast<uint4*>(ux+k0)=make_uint4(xo[0],xo[1],xo[2],xo[3]);
if((k0>>6)==rg){
float4*so=reinterpret_cast<float4*>(A.s1+k0);
so[0]=make_float4(st[0],st[1],st[2],st[3]);
so[1]=make_float4(st[4],st[5],st[6],st[7]);
}
}
#pragma unroll
for(int m=16;m;m>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,m);
if(lane==0)red2[warp]=ss;
asm volatile("bar.sync 2, %0;" :: "r"(CW*32+32): "memory");
float ts=0.f;
#pragma unroll
for(int w=0;w<CW;w++)ts+=red2[w];
const float invs=rsqrtf(ts*(1.f/8192.f)+A.eps);
const int g=lane>>2,t=lane&3,gs=(g>>1)|((g&1)<<2);
const int tl=warp%NT,ksl=warp/NT;
const uint8_t*uxb=smem+OFF_UX;
float acc[4]={0.f,0.f,0.f,0.f};
for(int li=0;li<NKC;li++){
const int s=li%ST;
mbar_wait(full+s,(li/ST)&1);
const uint8_t*sbp=smem+s*SB+tl*SBB;
const uint8_t*wb=sbp+ksl*3072;
const uint8_t*tb=sbp+SBK*3072;
const int kbase=(li*KC+ksl)*128;
const uint2 tg= *(const uint2*)(tb+g*8),th= *(const uint2*)(tb+64+g*8);
#pragma unroll
for(int p=0;p<4;p++){
const uint4 lo= *(const uint4*)(wb+p*512+lane*16);
const uint4 cw= *(const uint4*)(wb+2048+(p>>1)*512+lane*16);
uint4 xb=make_uint4(0u,0u,0u,0u);
if(gs==0)xb= *(const uint4*)(uxb+((kbase+(p>>1)*64+(4*(p&1)+t)*8)>>3)*32);
#pragma unroll
for(int f=0;f<2;f++){
const uint32_t L0=f?lo.z:lo.x,L1=f?lo.w:lo.y;
const uint32_t C=(p&1)?(f?cw.w:cw.z):(f?cw.y:cw.x);
const uint32_t ch=C>>16;
const uint32_t mg=prmt(tg.x,tg.y,C&0x7777u),mh=prmt(th.x,th.y,ch&0x7777u);
const uint32_t pg=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,C),ph=prmt(0x7F7F7F7Fu,0x7F7F7F7Fu,ch);
const uint32_t hg=lopf2(mg,pg<<1,0x80808080u),hh=lopf2(mh,ph<<1,0x80808080u);
const uint32_t a0=prmt(L0,hg,0x5140),a2=prmt(L0,hg,0x7362);
const uint32_t a1=prmt(L1,hh,0x5140),a3=prmt(L1,hh,0x7362);
mma(acc,a0,a1,a2,a3,f?xb.z:xb.x,f?xb.w:xb.y);
}
}
__syncwarp();
if(lane==0)mbar_arrive(empty+s);
}
float*myr=red+(warp*32+lane)*4;
#pragma unroll
for(int c=0;c<4;c++)myr[c]=acc[c];
asm volatile("bar.sync 1, %0;" :: "r"(CW*32): "memory");
if(ksl==0){
for(int k2=1;k2<KS;k2++){
const float*o=red+((tl+k2*NT)*32+lane)*4;
#pragma unroll
for(int c=0;c<4;c++)acc[c]+=o[c];
}
asm volatile("{ .reg .pred p; W_%=: mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1; @!p bra W_%=; }"
:: "r"(su32(fxbar)),"r"(0): "memory");
if(t==0){
const int row0=(rg*NT+tl)*16+g;
const float lo=acc[0]+fxb[(tl*16+g)*8],hi=acc[2]+fxb[(tl*16+g+8)*8];
out[row0]=__float2bfloat16(lo*invs);
out[row0+8]=__float2bfloat16(hi*invs);
}
}
}




struct Blk{uint4 lo[4];uint4 cd[2];uint2 tg,th;};
"""+_d13+_d12+_d14+r"""__device__ __forceinline__ void zconsume(const Blk&b,const uint4(&xb)[4],float(&acc)[4]){
#pragma unroll
for(int p=0;p<4;p++){
"""+_d15+_d16+r"""const uint32_t a0=prmt(L0,hg,0x5140),a2=prmt(L0,hg,0x7362);
const uint32_t a1=prmt(L1,hh,0x5140),a3=prmt(L1,hh,0x7362);
mma(acc,a0,a1,a2,a3,f?xb[p].z:xb[p].x,f?xb[p].w:xb[p].y);
}
}
}
struct ZA{const float*s;const float*al;const float*be;const float*nw;float*u;float*v;double*part;};
template<int GX>
__global__ void __launch_bounds__(256,3)zr_bd(const uint8_t*__restrict__ Wc,const __nv_bfloat16*__restrict__ x,
__nv_bfloat16*__restrict__ out,const int*__restrict__ fptr,const int*__restrict__ fpos,const float*__restrict__ fval,
int N,int K,const float*__restrict__ gxn,const float*__restrict__ gsg,const ZA E){
extern __shared__ float zred[];
__nv_bfloat16*const gxs=reinterpret_cast<__nv_bfloat16*>(zred+8*16*8);
const int warp=threadIdx.x>>5,lane=threadIdx.x&31,g=lane>>2,t=lane&3;
const int KB=K/128,T0=blockIdx.x;
const int fb=__ldg(fptr+T0),fe=__ldg(fptr+T0+1);
float acc[4]={0.f,0.f,0.f,0.f};
float e_s=0.f,e_al=0.f,e_be=0.f,e_nw=0.f;
if(threadIdx.x<16){
const int k=T0*16+threadIdx.x;
e_s=__ldg(E.s+k);e_al=__ldg(E.al+k);e_be=__ldg(E.be+k);e_nw=__ldg(E.nw+k);
}
"""+_d17+r"""const uint4 a=ldx(gxn+warp*128+4*lane);
float s0,s1,s2,s3;
if constexpr(GX==1){
const uint4 sv=ldx(gsg+warp*128+4*lane);
s0=__uint_as_float(sv.x);s1=__uint_as_float(sv.y);s2=__uint_as_float(sv.z);s3=__uint_as_float(sv.w);
"""+_d18+r"""uint4 xw[4];
#pragma unroll
for(int p=0;p<4;p++)
xw[p]=g<1?(GX? *reinterpret_cast<const uint4*>(gxs+warp*128+32*p+8*t)
:ldx(x+warp*128+32*p+8*t)):make_uint4(0,0,0,0);
zconsume(bw,xw,acc);
for(int e=fb;e<fe;e++){
"""+_d19+r"""for(int c=0;c<2;c++){
const int n=2*t+c;
if(n<1){
const float xv=GX?__bfloat162float(gxs[k]):__bfloat162float(x[k]);
acc[2*h+c]=fmaf(xv,wv,fmaf(-xv,cv,acc[2*h+c]));
}
}
}
#pragma unroll
for(int h=0;h<2;h++)
#pragma unroll
for(int c=0;c<2;c++)zred[(warp*16+g+8*h)*8+2*t+c]=acc[2*h+c];
__syncthreads();
if(threadIdx.x<16){
const int rr=threadIdx.x;
float sm=0.f;
#pragma unroll
for(int w=0;w<8;w++)sm+=zred[(w*16+rr)*8];
const __nv_bfloat16 ob=__float2bfloat16(sm);
const int k=T0*16+rr;
out[k]=ob;
const float a=__bfloat162float(ob),as=e_al*e_s,ba=e_be*a;
E.u[k]=e_nw*as;
E.v[k]=e_nw*ba;
double p0=(double)a*a,p1=(double)as*as,p2=(double)as*ba,p3=(double)ba*ba;
#pragma unroll
for(int m=8;m;m>>=1){
p0+=__shfl_xor_sync(0x0000ffffu,p0,m);p1+=__shfl_xor_sync(0x0000ffffu,p1,m);
p2+=__shfl_xor_sync(0x0000ffffu,p2,m);p3+=__shfl_xor_sync(0x0000ffffu,p3,m);
}
if(rr==0){double*po=E.part+(size_t)T0*4;po[0]=p0;po[1]=p1;po[2]=p2;po[3]=p3;}
}
}




__global__ void __launch_bounds__(256,6)router32uv(const float*__restrict__ u,const float*__restrict__ v,
const double*__restrict__ part,int nparts,const float*__restrict__ W,float*__restrict__ out,float eps_post,float eps){
__shared__ float rf[2][8];
__shared__ double rd[4][8];
"""+_d172+r"""const float4*ur=reinterpret_cast<const float4*>(u)+tid;
const float4*vr=reinterpret_cast<const float4*>(v)+tid;
float a=0.f,b=0.f;
#pragma unroll
for(int j=0;j<8;j++){
const float4 x=__ldg(ur+256*j);
a=fmaf(w[j].x,x.x,a);a=fmaf(w[j].y,x.y,a);a=fmaf(w[j].z,x.z,a);a=fmaf(w[j].w,x.w,a);
const float4 y=__ldg(vr+256*j);
b=fmaf(w[j].x,y.x,b);b=fmaf(w[j].y,y.y,b);b=fmaf(w[j].z,y.z,b);b=fmaf(w[j].w,y.w,b);
}
#pragma unroll
for(int m=16;m;m>>=1){a+=__shfl_xor_sync(0xffffffffu,a,m);b+=__shfl_xor_sync(0xffffffffu,b,m);}
if(lane==0){rf[0][warp]=a;rf[1][warp]=b;}
double q0=0.0,q1=0.0,q2=0.0,q3=0.0;
for(int i=tid;i<nparts;i+=256){
const double2 x0=__ldg(reinterpret_cast<const double2*>(part+(size_t)i*4));
const double2 x1=__ldg(reinterpret_cast<const double2*>(part+(size_t)i*4+2));
q0+=x0.x;q1+=x0.y;q2+=x1.x;q3+=x1.y;
}
#pragma unroll
for(int m=16;m;m>>=1){
q0+=__shfl_xor_sync(0xffffffffu,q0,m);q1+=__shfl_xor_sync(0xffffffffu,q1,m);
q2+=__shfl_xor_sync(0xffffffffu,q2,m);q3+=__shfl_xor_sync(0xffffffffu,q3,m);
}
if(lane==0){rd[0][warp]=q0;rd[1][warp]=q1;rd[2][warp]=q2;rd[3][warp]=q3;}
__syncthreads();
if(tid==0){
double pa=0.0,pA=0.0,pB=0.0,pC=0.0;
float su=0.f,sv=0.f;
#pragma unroll
for(int w8=0;w8<8;w8++){
pa+=rd[0][w8];pA+=rd[1][w8];pB+=rd[2][w8];pC+=rd[3][w8];
su+=rf[0][w8];sv+=rf[1][w8];
}
const float ra=rsqrtf((float)(pa*(1.0/8192.0))+eps_post);
const double ss=pA+2.0*(double)ra*pB+(double)ra*(double)ra*pC;
const float r1=rsqrtf((float)(ss*(1.0/8192.0))+eps);
out[e]=r1*(su+ra*sv);
}
}
}

static bool e4_al16(const torch::Tensor&t){return(reinterpret_cast<uintptr_t>(t.data_ptr())&15)==0;}
torch::Tensor pooler_bd_run(torch::Tensor Wc,torch::Tensor tptr,torch::Tensor tpos,torch::Tensor tval,torch::Tensor s,
torch::Tensor a,torch::Tensor al,torch::Tensor be,torch::Tensor wn,torch::Tensor s1,double eps_post,
double eps){
using namespace e4b1d;
TORCH_CHECK(s.is_contiguous()&&s.scalar_type()==at::kFloat&&s.numel()==HID&&e4_al16(s),"pooler_bd s");
TORCH_CHECK(a.is_contiguous()&&a.scalar_type()==at::kBFloat16&&a.numel()==HID&&e4_al16(a),"pooler_bd a");
TORCH_CHECK(al.is_contiguous()&&be.is_contiguous()&&al.numel()==HID&&be.numel()==HID&&al.scalar_type()==at::kFloat&&
be.scalar_type()==at::kFloat&&e4_al16(al)&&e4_al16(be),"pooler_bd al / be");
TORCH_CHECK(wn.is_contiguous()&&wn.scalar_type()==at::kBFloat16&&wn.numel()==HID&&e4_al16(wn),"pooler_bd wn");
TORCH_CHECK(s1.is_contiguous()&&s1.scalar_type()==at::kFloat&&s1.numel()==HID&&e4_al16(s1),"pooler_bd s1");
TORCH_CHECK(Wc.is_contiguous()&&Wc.numel()==(int64_t)(NOUT/(16*NT))*(KB/SBK)*NT*SBB&&e4_al16(Wc),"pooler_bd pack");
auto out=torch::empty({1,NOUT},a.options());
static bool attr=false;
if(!attr){cudaFuncSetAttribute(pooler_bd,cudaFuncAttributeMaxDynamicSharedMemorySize,SMEM);attr=true;}
BD A{s.data_ptr<float>(),reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()),al.data_ptr<float>(),be.data_ptr<float>(),
reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr()),s1.data_ptr<float>(),(float)eps_post,(float)eps};
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3(NOUT/(16*NT));cfg.blockDim=dim3(CW*32+64);cfg.dynamicSmemBytes=SMEM;
"""+_d184+r"""cudaError_t e=cudaLaunchKernelEx(&cfg,pooler_bd,(const uint8_t*)Wc.data_ptr<uint8_t>(),reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
(const int*)tptr.data_ptr<int>(),(const int*)tpos.data_ptr<int>(),(const float*)tval.data_ptr<float>(),A);
TORCH_CHECK(e==cudaSuccess,"pooler_bd: ",cudaGetErrorString(e));
return out;
}

void zr_bd_run(torch::Tensor Wc,torch::Tensor xn,torch::Tensor sg,torch::Tensor out,torch::Tensor fptr,torch::Tensor fpos,
torch::Tensor fval,int64_t N,int64_t K,int64_t gx,torch::Tensor s,torch::Tensor al,torch::Tensor be,torch::Tensor nw,
torch::Tensor u,torch::Tensor v,torch::Tensor part){
TORCH_CHECK(K==1024&&N==8192&&out.numel()==N&&s.numel()==N&&al.numel()==N&&be.numel()==N&&nw.numel()==N&&
u.numel()==N&&v.numel()==N&&part.numel()==(N/16)*4&&part.scalar_type()==at::kDouble&&
s.scalar_type()==at::kFloat&&al.scalar_type()==at::kFloat&&be.scalar_type()==at::kFloat&&nw.scalar_type()==at::kFloat&&
u.scalar_type()==at::kFloat&&v.scalar_type()==at::kFloat&&xn.numel()==K&&xn.scalar_type()==at::kFloat&&
e4_al16(xn)&&e4_al16(u)&&e4_al16(v)&&e4_al16(part),"zr_bd shapes");
const e4b1d::ZA E{s.data_ptr<float>(),al.data_ptr<float>(),be.data_ptr<float>(),nw.data_ptr<float>(),u.data_ptr<float>(),
v.data_ptr<float>(),part.data_ptr<double>()};
cudaLaunchConfig_t cfg={};
cfg.gridDim=dim3((unsigned)(N/16));cfg.blockDim=dim3(256);cfg.dynamicSmemBytes=8*16*8*4+2048;
"""+_d184+r"""const float*sgp=reinterpret_cast<const float*>(sg.data_ptr());
cudaError_t e=cudaErrorInvalidValue;
#define E4ZR(G) if (gx == G) e = cudaLaunchKernelEx(&cfg, e4b1d::zr_bd<G>, (const uint8_t*)Wc.data_ptr<uint8_t>(), (const __nv_bfloat16*)nullptr, \
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (const int*)fptr.data_ptr<int>(), (const int*)fpos.data_ptr<int>(), \
      (const float*)fval.data_ptr<float>(), (int)N, (int)K, (const float*)xn.data_ptr<float>(), sgp, E);
E4ZR(1)E4ZR(2)E4ZR(3)
#undef E4ZR
TORCH_CHECK(e==cudaSuccess,"zr_bd: ",cudaGetErrorString(e));
}
torch::Tensor router32uv_run(torch::Tensor u,torch::Tensor v,torch::Tensor part,torch::Tensor W,double eps_post,double eps){
TORCH_CHECK(u.numel()==8192&&v.numel()==8192&&W.numel()==256*8192&&W.is_contiguous()&&e4_al16(W)&&e4_al16(u)&&
e4_al16(v)&&part.scalar_type()==at::kDouble&&part.numel()%4==0&&e4_al16(part),"router32uv shapes");
auto out=torch::empty({1,256},u.options());
e4b1d::router32uv<<<256,256,0,at::cuda::getCurrentCUDAStream()>>>(u.data_ptr<float>(),v.data_ptr<float>(),part.data_ptr<double>(),
(int)(part.numel()/4),W.data_ptr<float>(),out.data_ptr<float>(),(float)eps_post,(float)eps);
TORCH_CHECK(cudaGetLastError()==cudaSuccess,"router32uv launch");
return out;
}
std::vector<int64_t>e4_regs(){
cudaFuncAttributes a,b,c;
cudaFuncGetAttributes(&a,e4b1d::pooler_bd);cudaFuncGetAttributes(&b,e4b1d::router32uv);cudaFuncGetAttributes(&c,e4b1d::zr_bd<2>);
return{a.numRegs,(int64_t)a.localSizeBytes,b.numRegs,(int64_t)b.localSizeBytes,c.numRegs,(int64_t)c.localSizeBytes};
}
""")
E4__ext = _bg_load(name="e4_b1d_v7b",
cpp_sources="torch::Tensor pooler_bd_run(torch::Tensor Wc, torch::Tensor tptr, torch::Tensor tpos, torch::Tensor tval, "
"torch::Tensor s, torch::Tensor a, torch::Tensor al, torch::Tensor be, torch::Tensor wn, torch::Tensor s1, "
"double eps_post, double eps);"
"void zr_bd_run(torch::Tensor Wc, torch::Tensor xn, torch::Tensor sg, torch::Tensor out, torch::Tensor fptr, "
"torch::Tensor fpos, torch::Tensor fval, int64_t N, int64_t K, int64_t gx, torch::Tensor s, torch::Tensor al, "
"torch::Tensor be, torch::Tensor nw, torch::Tensor u, torch::Tensor v, torch::Tensor part);"
"torch::Tensor router32uv_run(torch::Tensor u, torch::Tensor v, torch::Tensor part, torch::Tensor W, double eps_post, "
"double eps);"
"std::vector<int64_t> e4_regs();",
cuda_sources=E4_CUDA_SRC, functions=["pooler_bd_run", "zr_bd_run", "router32uv_run", "e4_regs"],
extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


class _E4BD:
 __slots__ = ("s", "a", "al", "be", "nw", "s1", "ep", "e", "info", "shape", "uvp")

 def __init__(self, s, a, al, be, nw, s1, ep, e, info):
  self.s, self.a, self.al, self.be, self.nw, self.s1, self.ep, self.e, self.info = s, a, al, be, nw, s1, ep, e, info
  self.shape = (1, 8192)
  self.uvp = None

 def contiguous(self):
  return self

 def pooler(self):
  i = self.info
  return E4__ext.pooler_bd_run(i["wc"], i["tptr"], i["tpos"], i["tval"], self.s, self.a, self.al, self.be, i["wn"], self.s1,
self.ep, self.e)

 def router(self, W):
  return E4__ext.router32uv_run(self.uvp[0], self.uvp[1], self.uvp[2], W, self.ep, self.e)


_e4_boundary_base = _boundary


def _boundary(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps):
 st = _E4_CTX.get("state")
 info = st.get("e4_b1d") if (E4_B1D and isinstance(st, dict) and next_w is st.get("pre_ffn_w")) else None
 if (info is not None and want32 and in_scale is None and stream.shape[0] == 1 and tuple(br.shape) == (1, 8192)
and stream.dtype == torch.float32 and br.dtype == torch.bfloat16):
  uvp = _E4_CTX.get("uvp")
  if uvp is not None and uvp[3] is br:
   s = stream if stream.is_contiguous() else stream.contiguous()
   a = br if br.is_contiguous() else br.contiguous()
   bd = _E4BD(s, a, alpha, beta, next_w, torch.empty_like(s), float(eps_post), float(eps), info)
   bd.uvp = uvp
   return [bd, bd.s1, bd]
 return _e4_boundary_base(stream, br, in_scale, alpha, beta, next_w, want32, eps_post, eps)


_E4_CTX = {}
_e4_kernel_fn_base = kernel_fn


def kernel_fn(data, state):
 _E4_CTX.clear()
 _E4_CTX["data"], _E4_CTX["state"] = data, state
 try:
  return _e4_kernel_fn_base(data, state)
 finally:
  _E4_CTX.clear()


def _e4_zr(xn, sg, gx):
 data, state = _E4_CTX.get("data"), _E4_CTX.get("state")
 if not E4_B1D or data is None or state is None or state.get("e4_b1d") is None:
  return None
 z = state["proj"].get("z_o")
 s = data["stream"]
 if (z is None or z["K"] != 1024 or z["N"] != 8192 or xn.numel() != 1024 or sg.numel() != 1024 or s.shape[0] != 1
or s.dtype != torch.float32):
  return None
 dev = xn.device
 out = torch.empty((1, 8192), dtype=torch.bfloat16, device=dev)
 u = torch.empty(8192, dtype=torch.float32, device=dev)
 v = torch.empty(8192, dtype=torch.float32, device=dev)
 part = torch.empty(512 * 4, dtype=torch.float64, device=dev)
 E4__ext.zr_bd_run(z["wc"], xn.contiguous().view(-1), sg.contiguous().view(-1), out, z["fptr"], z["fpos"], z["fval"], 8192, 1024, gx,
s.contiguous().view(-1), state["res1"][0], state["res1"][1], state["pre_ffn_w"], u, v, part)
 _E4_CTX["uvp"] = (u, v, part, out)
 return out


_e4_zgo_base, _e4_zgod_base = Z_gated_o, Z_gated_o_div


def Z_gated_o(xn, sg, state):
 if Z_CFG.get(("o", 1)) == 1:
  r = _e4_zr(xn, sg, 2 if sg.dtype == torch.bfloat16 else 1)
  if r is not None:
   return r
 return _e4_zgo_base(xn, sg, state)


def Z_gated_o_div(xn, g, state):
 if Z_CFG.get(("o", 1)) == 1 and g.dtype == torch.bfloat16:
  r = _e4_zr(xn, g, 3)
  if r is not None:
   return r
 return _e4_zgod_base(xn, g, state)


_e4_proj_base = _proj


def _proj(x, layer, st):
 if isinstance(x, _E4BD):
  assert layer == "pooler"
  return x.pooler()
 return _e4_proj_base(x, layer, st)


class _E4L:

 def __init__(self, base):
  self._b = base

 def __getattr__(self, name):
  return getattr(self._b, name)

 def router_fp32(self, x, W):
  if isinstance(x, _E4BD):
   return x.router(W)
  return self._b.router_fp32(x, W)


_L = _E4L(_L)
_e4_prepare_base = prepare


def E4_prepare(weights, state):
 P = state.get("proj", {})
 sb = P.get("q_zr7sb", {}).get(("pooler", 4))
 pk = P.get("q_zr7pk", {}).get(("pooler", 2, 4))
 wn = weights.get("pre_ffn_norm")
 if (sb is None or pk is None or wn is None or wn.dtype != torch.bfloat16 or tuple(wn.shape) != (8192,) or not wn.is_contiguous()
or Q_ZR7_CFG.get(("pooler", 1)) != (2, 4, 4, 1, 1, 1, 1, 1, 4, 0, 0, 1) or sb.get("N") != 4096 or sb.get("K") != 8192
or "pre_ffn_w" not in state or "res1" not in state or "router" not in state):
  return
 state["e4_b1d"] = {"wc": pk, "tptr": sb["tptr"], "tpos": sb["tpos"], "tval": sb["tval"], "wn": wn}


def prepare(weights):
 state = _e4_prepare_base(weights)
 E4_prepare(weights, state)
 if E4BZQ and "moe" in state and "res2" in state:
  state["e4_bzq"] = torch.zeros(48, dtype=torch.float64, device=state["post_ffn_w"].device)
 return state


_atc_vff_held_prepare = prepare


def prepare(weights):
 state = _atc_vff_held_prepare(weights)


 _atdff_ready = _ATDFF_MOD.atd_svff_run
 return state


# ===== component GV8_ (bf16-C DIAG gv8, T-1209, Oct 31; ops/clean-max/bf16-C/gvq/gen_dl_gv8.py): qkv_gate at T 2..8 on bfC_gvqr's gv
# kernel. Filing form: the route changes bf16-A's Q_ dispatch (D2-held scope); file only with Root's OK.
# PUBLIC CODE: https://github.com/chenwainuo/okc, commit 3d418e1625f6 (2026-10-29), file muse_bf16_proj/submission.py (sha256
# bb50079be2ed...), Licensed under the Apache License, Version 2.0, http://www.apache.org/licenses/LICENSE-2.0 (its text:
# _LICENSE_CHENWAINUO below). Used: its gv kernel (12-bit format 1, W words straight to registers, the 9-op add decode dec1, mma.sync
# m16n8k16, x at use, in-CTA FP32 sum over the k-warps, emit), its fragment pack _pack, its 12-bit pack _c12 (dv 1) with the
# independent decoder _unc12, and its per-warp escape lists _gvesc.
# Changes made by bf16-C (Concept, T-1209), Oct 30-31 2026: as in the BF16 row file's GVQ component (bf16-C gvqr: FMT 1 / dec1 / S 1
# path only, per-row exponent windows, one accumulator chain, one instance; Python pack with the per-row option and decoder check),
# plus for the decode layer: namespace bfcgv8; griddepcontrol.launch_dependents at entry and griddepcontrol.wait before the first x
# read; launched by cudaLaunchKernelEx with programmatic stream serialization.
GV8_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace bfcgv8 {
struct G { const uint4* W; const __nv_bfloat16* x; __nv_bfloat16* out; const uint32_t* esc; const uint32_t* tb; int m, N, K, KC; uint32_t T0; };

__device__ __forceinline__ uint4 gnc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint4 gx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void hmma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// C byte i: bits 0-2 offset of value i, bit 7 its sign, bits 4-6 offset of value 4 + i, bit 3 the sign of value 4 + (i + 3) % 4,
// so (C & 0x87878787) + base and the same on C rotated by 4 are the high bytes of values 0-3 and 4-7 (window base <= 120).
// bf16-C: Tb is the lane's base word (bytes: base of row g, row g, row g + 8, row g + 8) under PR 1, else the matrix base x 0x01010101.
__device__ __forceinline__ void dec1(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = prmt(L0, hl, 0x5140); a[1] = prmt(L0, hl, 0x7362); a[2] = prmt(L1, hh, 0x5140); a[3] = prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void emit(const G& p, int idx, int row0, float4 v, int MT) {
  const int l = idx & 31, r = idx >> 5, n = r % MT, row = row0 + (r / MT) * 16 + (l >> 2), tok = n * 8 + 2 * (l & 3);
  __nv_bfloat16* o = p.out + (size_t)tok * p.N + row;
  o[0] = __float2bfloat16(v.x); o[8] = __float2bfloat16(v.z);
  if (tok + 1 < p.m) { o[p.N] = __float2bfloat16(v.y); o[p.N + 8] = __float2bfloat16(v.w); }
}
__device__ __forceinline__ void add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
__device__ __forceinline__ bool live(int idx, int MT, int m) { return ((idx >> 5) % MT) * 8 + 2 * (idx & 3) < m; }

template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
__global__ void __launch_bounds__(WR * WK * 32, MB) gvq(G p) {
  constexpr int NL = 3, NW = WR * WK, NT = NW * 32, NI = WR * MT * 32, NC = (MT >= 2 || NCF) ? 1 : 2, XB = XS ? 1 : ST;
  extern __shared__ __align__(16) uint8_t smem[];
  float4* red = (float4*)smem;
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, wr = w % WR, wk = w / WR, g = lane >> 2, t = lane & 3;
  const int bz = blockIdx.x, bx = blockIdx.y;
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // bf16-C gv8: as the zrow kernels
  p.x += (size_t)bz * MT * 8 * p.K; p.out += (size_t)bz * MT * 8 * p.N; p.m = min(MT * 8, p.m - bz * MT * 8);
  const int c0 = wk * KU, row0 = bx * WR * 16;
  const size_t wo = ((size_t)(bx * WR + wr) * p.KC + c0) * (NL * 32) + lane;
  const __nv_bfloat16* xp[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) xp[n] = p.x + (size_t)min(n * 8 + g, p.m - 1) * p.K + c0 * 64 + t * 16;
  uint4 wb[ST][NL], xb[XB][MT][2];
  auto ld = [&](int s, int u) {
#pragma unroll
    for (int i = 0; i < NL; i++) wb[s][i] = gnc(p.W + wo + (u * NL + i) * 32);
    if (!XS) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xb[s % XB][n][0] = gx(xp[n] + u * 64); xb[s % XB][n][1] = gx(xp[n] + u * 64 + 8); }
    }
  };
#pragma unroll
  for (int s = 0; s < ST; s++) if (s < KU) ld(s, s);
  // bf16-C: TBM 0 = the matrix base word from the parameter bank (theirs); 1 = the lane's per-row base word in a register;
  // 2 = per-row, parked in shared memory after the reduction area and reloaded at each unit (no register held across the loop)
  const uint32_t Tb = TBM ? __ldg(p.tb + (size_t)(bx * WR + wr) * 8 + g) : p.T0;
  uint32_t tbs = 0;
  if constexpr (TBM == 2) {
    tbs = (uint32_t)__cvta_generic_to_shared(smem + (WK > 1 ? WK * NI * 16 : 0)) + threadIdx.x * 4;
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(tbs), "r"(Tb) : "memory");
  }
  uint32_t e = p.esc[((size_t)bx * NW + w) * 32 + lane], nx = __shfl_sync(~0u, e, 0);
  int ep = 0;
  float acc[MT][NC][4];
#pragma unroll
  for (int n = 0; n < MT; n++)
#pragma unroll
    for (int c = 0; c < NC; c++) acc[n][c][0] = acc[n][c][1] = acc[n][c][2] = acc[n][c][3] = 0.f;
  auto step = [&](const int u, const int s) {
    uint32_t A[16], B[MT][8];
    uint4 xd[XS == 2 ? MT : 1][2];
    if (XS == 2) {
#pragma unroll
      for (int n = 0; n < MT; n++) { xd[n][0] = gx(xp[n] + u * 64); xd[n][1] = gx(xp[n] + u * 64 + 8); }
    }
    const uint4* q = wb[s];
    uint32_t tb_ = Tb;
    if constexpr (TBM == 2) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(tb_) : "r"(tbs));
    dec1(q[0].x, q[0].y, q[2].x, tb_, A); dec1(q[0].z, q[0].w, q[2].y, tb_, A + 4);
    dec1(q[1].x, q[1].y, q[2].z, tb_, A + 8); dec1(q[1].z, q[1].w, q[2].w, tb_, A + 12);
#pragma unroll
    for (int n = 0; n < MT; n++) {
      uint4 b0, b1;
      if (XS == 2) { b0 = xd[n % (XS == 2 ? MT : 1)][0]; b1 = xd[n % (XS == 2 ? MT : 1)][1]; }
      else { b0 = xb[s % XB][n][0]; b1 = xb[s % XB][n][1]; }
      B[n][0] = b0.x; B[n][1] = b0.y; B[n][2] = b0.z; B[n][3] = b0.w; B[n][4] = b1.x; B[n][5] = b1.y; B[n][6] = b1.z; B[n][7] = b1.w;
    }
    if (u + ST < KU) ld(s, u + ST);
    while ((nx >> 20) == (uint32_t)u) {
      if (lane == (int)((nx >> 15) & 31)) {
        const uint32_t r = (nx >> 11) & 15, xr = (nx & 0x7fu) << (8 + ((nx >> 10) & 1) * 16);
#pragma unroll
        for (int i = 0; i < 16; i++) if (i == (int)r) A[i] ^= xr;
      }
      nx = ++ep < 32 ? __shfl_sync(~0u, e, ep) : ~0u;
    }
#pragma unroll
    for (int qq = 0; qq < 4; qq++)
#pragma unroll
      for (int n = 0; n < MT; n++) hmma(acc[n][qq % NC], A + 4 * qq, B[n][2 * qq], B[n][2 * qq + 1]);
  };
  asm volatile("griddepcontrol.wait;" ::: "memory");   // bf16-C gv8: x is the predecessor's output; W above is static
#pragma unroll
  for (int u = 0; u < KU; u++) step(u, u % ST);
  float4 f[MT];
#pragma unroll
  for (int n = 0; n < MT; n++) {
    f[n] = make_float4(acc[n][0][0], acc[n][0][1], acc[n][0][2], acc[n][0][3]);
#pragma unroll
    for (int c = 1; c < NC; c++) add4(f[n], make_float4(acc[n][c][0], acc[n][c][1], acc[n][c][2], acc[n][c][3]));
  }
  if (WK == 1) {
#pragma unroll
    for (int n = 0; n < MT; n++) if (n * 8 + 2 * t < p.m) emit(p, (wr * MT + n) * 32 + lane, row0, f[n], MT);
    return;
  }
#pragma unroll
  for (int n = 0; n < MT; n++) red[wk * NI + (wr * MT + n) * 32 + lane] = f[n];
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += NT) {
    if (!live(idx, MT, p.m)) continue;
    float4 v = red[idx];
#pragma unroll
    for (int qq = 1; qq < WK; qq++) add4(v, red[qq * NI + idx]);
    emit(p, idx, row0, v, MT);
  }
}

template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
static int64_t gvql(const G& p, cudaStream_t st) {
  constexpr int NI = WR * MT * 32;
  if (p.N % (16 * WR) || p.K != WK * KU * 64 || p.m < 1 || p.m > 8 * MT) return -1;
  const int sm = (WK > 1 ? WK * NI * 16 : 0) + (TBM == 2 ? WR * WK * 32 * 4 : 0);
  dim3 grid(1, p.N / (16 * WR), 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = dim3(WR * WK * 32); cfg.dynamicSmemBytes = sm; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int64_t)cudaLaunchKernelEx(&cfg, gvq<MT, ST, WR, WK, KU, XS, TBM, NCF, MB>, p);
}
template <int MT, int ST, int WR, int WK, int KU, int XS, int TBM, int NCF, int MB>
static int64_t gvqa() {   // bf16-C DIAG: registers x 1e6 + local (spill) bytes
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, gvq<MT, ST, WR, WK, KU, XS, TBM, NCF, MB>) != cudaSuccess) { cudaGetLastError(); return -1; }
  return (int64_t)fa.numRegs * 1000000 + (int64_t)fa.localSizeBytes;
}
}  // namespace bfcgv8

int64_t gv8_attr(int64_t inst) {
  using namespace bfcgv8;
  switch (inst) {
    case 0: return gvqa<1, 1, 2, 16, 8, 2, 1, 1, 1>();
  }
  return -2;
}

int64_t gv8_run(int64_t inst, at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc, at::Tensor tb, int64_t T0) {
  using namespace bfcgv8;
  G p;
  p.W = (const uint4*)W.data_ptr(); p.x = (const __nv_bfloat16*)x.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr(); p.tb = (const uint32_t*)tb.data_ptr();
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = p.K / 64; p.T0 = (uint32_t)T0;
  auto st = at::cuda::getCurrentCUDAStream();
  switch (inst) {
    case 0: return gvql<1, 1, 2, 16, 8, 2, 1, 1, 1>(p, st);
  }
  return -2;
}
"""
import os as _bfcgv8_os, tempfile as _bfcgv8_tmp
_BFC_GV8_MAP = _bfcgv8_os.path.join(_bfcgv8_tmp.gettempdir(), "bfc_gv8_sym_v1.map")
_bfcgv8_part = "%s.%d" % (_BFC_GV8_MAP, _bfcgv8_os.getpid())
with open(_bfcgv8_part, "w") as _bfcgv8_f:
 _bfcgv8_f.write("{ global: PyInit_*; local: *; };\n")
_bfcgv8_os.replace(_bfcgv8_part, _BFC_GV8_MAP)
GV8__ext = _bg_load(name="bfc_DIAG_dl_gv8_v1", cpp_sources="int64_t gv8_run(int64_t inst, at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc, at::Tensor tb, int64_t T0); int64_t gv8_attr(int64_t inst);",
cuda_sources=GV8_SRC, functions=["gv8_run", "gv8_attr"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
extra_ldflags=["-Wl,--version-script=" + _BFC_GV8_MAP], verbose=False)
_GV8_OS = (0, 8, 16, 24, 4, 12, 20, 28)   # code bit offset of value v's 3-bit window offset (their _OS[1])
_GV8_SS = (7, 15, 23, 31, 11, 19, 27, 3)   # code bit of value v's sign (their _SS[1])
def _gv8_frag(w):
    """bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8] (K permuted so each lane's 16 k are contiguous)."""
    N, K = w.shape
    W = w.view(N // 16, 16, K // 64, 4, 4, 4)  # mt, i, ch, t, j, e
    lo, hi = W[:, :8], W[:, 8:]
    fr = torch.stack((lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1], lo[..., 2], lo[..., 3], hi[..., 2], hi[..., 3]), -1)
    return fr.permute(0, 2, 4, 1, 3, 5).contiguous().view(N // 16, K // 64, 4, 32, 8)


def _gv8_rows(dev):
    """[32, 8]: the tile row (0..15) of value v in lane l's 8 values (rows g = l // 4 for v in 0, 1, 4, 5 and g + 8 otherwise)."""
    return (torch.arange(32, device=dev) // 4)[:, None] + torch.tensor([0, 0, 8, 8, 0, 0, 8, 8], device=dev)[None, :]


def _gv8_unc12(data, B, esc):
    """independent decoder (mirrors the kernel's byte permutes; B = per-row window bases [T, 16])"""
    T, KC = data.shape[:2]
    dev = data.device
    w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
    L = torch.stack([w[:, :, 0, :, i] for i in range(4)] + [w[:, :, 1, :, i] for i in range(4)], 2).view(T, KC, 4, 2, 32)
    C = w[:, :, 2].permute(0, 1, 3, 2)
    off = (C[..., None] >> torch.tensor(_GV8_OS, device=dev)) & 7
    sgn = (C[..., None] >> torch.tensor(_GV8_SS, device=dev)) & 1
    Bv = B.long().gather(1, _gv8_rows(dev).view(1, 256).expand(T, 256)).view(T, 1, 1, 32, 8)
    hi = (Bv + off) | (sgn << 7)
    lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
    val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
    if len(esc):
        t, c, j, l, v, x = esc.t()
        val[t, c, j, l, v] ^= x << 8
    return val.int()


def _gv8_c12(fr, per_row):
    """fragments [T, KC, 4, 32, 8] -> (data uint8 [T, KC, 3, 32, 16], tb int32 [T, 8], T0, escapes [E, 6] (tile, ch, j, lane, v, xor))
    or None; the window base per weight row if per_row, else one per matrix (their _c12, dv 1)."""
    T, KC = fr.shape[:2]
    dev = fr.device
    b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
    h7, sg = (b >> 8) & 127, b >> 15
    rows = _gv8_rows(dev)
    if per_row:
        key = (torch.arange(T, device=dev).view(T, 1, 1, 1, 1) * 16 + rows.view(1, 1, 1, 32, 8)) * 128 + h7
        cnt = torch.bincount(key.flatten(), minlength=T * 16 * 128).view(T, 16, 128)
        B = cnt.unfold(2, 8, 1).sum(-1).argmax(-1)   # [T, 16]: window start 0..120
        del key, cnt
    else:
        B = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1).argmax().view(1, 1).expand(T, 16).contiguous()
    Bv = B.gather(1, rows.view(1, 256).expand(T, 256)).view(T, 1, 1, 32, 8).int()
    d = h7 - Bv
    inw = (d >= 0) & (d < 8)
    d = torch.where(inw, d, torch.zeros_like(d)).long()
    C = ((d << torch.tensor(_GV8_OS, device=dev)) | (sg.long() << torch.tensor(_GV8_SS, device=dev))).sum(-1)
    C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
    lo = (b & 255).to(torch.uint8)
    p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
    p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
    data = torch.stack((p0, p1, p2), 2).contiguous()
    ei = (~inw).nonzero()
    ix = tuple(ei.t())
    esc = torch.cat((ei, (h7[ix] ^ Bv.expand_as(h7)[ix])[:, None].long()), 1)
    if not torch.equal(_gv8_unc12(data, B, esc), b):
        return None
    tb = (B[:, :8] | (B[:, :8] << 8) | (B[:, 8:] << 16) | (B[:, 8:] << 24)).int().contiguous()
    T0 = 0 if per_row else int(B[0, 0]) * 0x01010101
    return data, tb, T0, esc


def _gv8_esc(esc, T, wr, wk, ku):
    """per-warp escape lists for one launch geometry (32 entries per warp, sorted by unit); None if a list overflows (their _gvesc, S 1)."""
    gx_, nw = T // wr, wr * wk
    out = torch.full((gx_ * nw * 32,), -1, dtype=torch.int64, device=esc.device)
    if len(esc):
        t, c, j, l, v, x = esc.t()
        gw = (t // wr) * nw + ((c // ku) % wk) * wr + t % wr
        seq = c % ku
        o = torch.argsort(gw * 4096 + seq)
        gw, ent = gw[o], ((seq << 20) | (l << 15) | ((j * 4 + v // 2) << 11) | ((v % 2) << 10) | x)[o]
        rank = torch.arange(len(gw), device=gw.device) - torch.searchsorted(gw, gw)
        if int(rank.max()) >= 32:
            return None
        out[gw * 32 + rank] = ent
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).int()


GV8_MAXFILL = 8
GV8_ON = [1]   # switch: 0 = today (q_zrow4), 1 = qkv_gate at T 2..8 on GV8_


class GV8C:
 @staticmethod
 def set(m):
  GV8_ON[0] = int(m)


def GV8_prepare(state):
 P = state.get("proj") if isinstance(state, dict) else None
 w = P.get("qkv_gate") if isinstance(P, dict) else None
 if w is None or w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[0] % 32 or w.shape[1] != 8192:
  return
 w = w.contiguous()
 r = _gv8_c12(_gv8_frag(w), True)
 if r is None:
  return
 data, tb, _t0, esc = r
 L = _gv8_esc(esc, w.shape[0] // 16, 2, 16, 8)
 if L is None or int((L.view(-1, 32) != -1).sum(1).max()) > GV8_MAXFILL:
  return
 P["gv8"] = {"W": data, "tb": tb, "esc": L, "N": w.shape[0], "K": w.shape[1]}


def GV8_run(x, state):
 G = state["gv8"]
 out = torch.empty((x.shape[0], G["N"]), dtype=torch.bfloat16, device=x.device)
 return out if GV8__ext.gv8_run(0, G["W"], x, out, G["esc"], G["tb"], 0) == 0 else None


_gv8_prepare_base = prepare


def prepare(weights):
 state = _gv8_prepare_base(weights)
 GV8_prepare(state)
 # join GV8_'s background build before any case is timed (no TASK test reaches T 2..8 qkv first): attribute access only, no CUDA
 # call, as attention-C's vffdl does
 _gv8_ready = GV8__ext.gv8_run
 return state

# License of the public code used in this file, as shipped by https://github.com/chenwainuo/okc (Apache-2.0); license file sha256 1495e1e757ef4d09...
_LICENSE_CHENWAINUO = r"""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2023-2024 SGLang Team

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""
