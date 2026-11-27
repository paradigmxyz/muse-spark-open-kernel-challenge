"""The routed NVFP4 experts for many tokens per expert, on warpgroup MMAs: the serving form.

  route     per-expert token lists in token order, each pair's token, the work units and their claim counters: one
            block for every 1,024 tokens, a token a thread (with more than one block a count kernel first)
  gather    each pair's activations, one row per (token, expert) pair, expert by expert, with the columns
            reordered into MMA-step order; with pre_norm, RMS-normalized first as stock's F.rms_norm does.
            From BIG_FROM tokens it writes the GEMMs' ring stages instead, a whole 128-byte line at a time
  gemm (1)  tokens x fused gate/up weight on wgmma, SwiGLU in the registers that hold both halves
  gemm (2)  the down projection on wgmma, with each pair's sum of squares of y x bf16(1 + w)
  combine   per token: sum of weight x RMS-normalized expert outputs, in blocks that stay and take token after token

A unit of work is 64 x W weight rows of one expert against up to NB of that expert's tokens. A block (W
warpgroups) claims units from an atomic counter until none are left. For a unit it streams the rows' NVFP4
codes, decodes each MMA step's weights in registers (moe_pack.py's DEC4 words only: mask and shift), and feeds
them to wgmma as the register operand A; operand B is the unit's tokens, staged from global memory into a ring
of shared-memory stages, 64 columns (4 MMA steps) a stage. Two plans (plan()): below BIG_FROM tokens blocks of
64 tokens x 256 rows, staged by one more warp with cp.async; from there blocks of 256 tokens x 128 rows, the
gather writing each block's rows stage by stage, [8 tokens][step][k half][token], so that thread 0 brings the
token places a block holds with one cp.async.bulk a stage. There the stages go in pairs through a ring of 4
(131,200 B of shared memory a block): a pair's two copies complete one barrier, which every warp waits for
itself at the pair's first stage; the stage loop has no barrier of the block. Each warpgroup passes a barrier
of its own there, the second warpgroup's first thread then says so (an arrival on the barrier of the odd slot
of the pair before, which no copy uses), and thread 0 waits for that word before it sends the next pair into
the two slots of the pair before. From DEFER_FROM tokens a unit's epilogue runs under the stages of the unit
after it, a group of 8 tokens a stage, from the unit's sums rounded to BF16 and left behind the ring (NB bytes
a thread: 196,736 B a block): a second set of that plan's GEMMs, the same bits.

Arithmetic is SGLang's Marlin path's, rounded where it rounds: FP32 tensor-core sums rounded to BF16, times
the BF16-rounded global scale, rounded again, for gate, up and y; SwiGLU on those BF16 values with stock's
fast-math instruction sequence; y x bf16(1 + w), mean square, + eps, rsqrt, weighted sum over the slots, one
rounding. What differs from stock is the order of the FP32 sums. Ids outside this GPU's 32 experts (stock's
-1 included) are no pair; NaN and inf weights of such slots never enter arithmetic.

Needs sm_90a: wgmma, and from BIG_FROM tokens cp.async.bulk with mbarrier. Nothing is kept between calls but the
kernels: every call takes its work buffers with torch.empty, sized for its own token count (scratch()). The same
input gives the same lists and the same result bits at every call.
"""

import torch

from sglang.kernels.kda_kernels.muse_spark_sm90 import ptx_runtime as rt

LOCAL = 32
WIDTH = 4096
GROUPS = WIDTH // 64
PRE_NORM_EPS = 1e-5
MAX_PASS = 16384
BIG_FROM = 2048
DEFER_FROM = 4096
ROUTE_INTS = 160
R_COUNT, R_FIRST, R_PAIRS, R_TBFIRST, R_TBTOTAL, R_CLAIM1, R_CLAIM2 = (
    0,
    128,
    256,
    392,
    520,
    524,
    528,
)
RING_OFF = 128
ROUTE_TOKENS = 1024
ROUTE = r"""










#def routes()


	mov.u32 %w_tid, %tid.x;
	mov.u32 %w_blk, %ctaid.x;
	mul.lo.u32 %w_tok, %w_blk, ${TPB};
	add.u32 %w_tok, %w_tok, %w_tid;
	setp.lt.u32 %p_act, %w_tok, %w_m;
	sub.u32 %w_last, %w_m, 1;
	min.u32 %w_tc, %w_tok, %w_last;
	mul.wide.u32 %q_i, %w_tc, 32;
	add.u64 %q_i, %q_i, %q_ids;
	ld.global.v4.u32 {%w_e0, %w_e1, %w_e2, %w_e3}, [%q_i];
	ld.global.v4.u32 {%w_e4, %w_e5, %w_e6, %w_e7}, [%q_i + 16];
#for s in range(8)
	sub.u32 %w_e${s}, %w_e${s}, %w_start;
	setp.lt.u32 %p_loc, %w_e${s}, ${LOCAL};
	and.pred %p_loc, %p_loc, %p_act;
	selp.u32 %w_e${s}, %w_e${s}, ${LOCAL}, %p_loc;
#end
#end
.shared .align 4 .b8 rc_cnt[128];
.visible .entry moe_wg_rcount(.param .u64 p_ids, .param .u64 p_route, .param .u32 p_m, .param .u64 p_start)
{
	ld.param.u64 %q_ids, [p_ids];
	ld.param.u64 %q_route, [p_route];
	ld.param.u32 %w_m, [p_m];
	ld.param.u64 %q_start, [p_start];
	ld.global.u32 %w_start, [%q_start];
#call routes()
	mov.u64 %q_cnt, rc_cnt;
	setp.lt.u32 %p_small, %w_tid, ${LOCAL};
	mul.wide.u32 %q_t4, %w_tid, 4;
	add.u64 %q_c, %q_cnt, %q_t4;
	@%p_small st.shared.u32 [%q_c], 0;
	bar.sync 0;


	mov.u32 %w_t, 0;
	mov.u32 %w_one, 1;
#for s in range(8)
	shl.b32 %w_bit, %w_one, %w_e${s};
	and.b32 %w_old, %w_t, %w_bit;
	setp.eq.u32 %p_new, %w_old, 0;
	setp.lt.u32 %p_loc, %w_e${s}, ${LOCAL};
	and.pred %p_loc, %p_loc, %p_new;
	@%p_loc or.b32 %w_t, %w_t, %w_bit;
	mul.wide.u32 %q_e4, %w_e${s}, 4;
	add.u64 %q_a, %q_cnt, %q_e4;
	@%p_loc atom.shared.add.u32 %w_old, [%q_a], 1;
#end
	bar.sync 0;

	@!%p_small bra L_END;
	ld.shared.u32 %w_c, [%q_c];
	mul.wide.u32 %q_a, %w_blk, ${4 * LOCAL};
	add.u64 %q_a, %q_a, %q_route;
	add.u64 %q_a, %q_a, %q_t4;
	st.global.u32 [%q_a + ${R_TABLE}], %w_c;
L_END:
	ret;
}

.shared .align 4 .b8 rf_cw[4096];
.shared .align 4 .b8 rf_wb[4096];
.shared .align 4 .b8 rf_ex[256];
.visible .entry moe_wg_rfill(.param .u64 p_ids, .param .u64 p_route, .param .u64 p_list, .param .u64 p_inv, .param .u64 p_plist, .param .u32 p_m, .param .u64 p_start, .param .u64 p_pslot)
{
	ld.param.u64 %q_ids, [p_ids];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_list, [p_list];
	ld.param.u64 %q_inv, [p_inv];
	ld.param.u64 %q_plist, [p_plist];
	ld.param.u32 %w_m, [p_m];
	ld.param.u64 %q_start, [p_start];
	ld.param.u64 %q_pslot, [p_pslot];
	ld.global.u32 %w_start, [%q_start];
#call routes()
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	mov.u32 %w_nblk, %nctaid.x;
	mul.wide.u32 %q_l4, %w_lane, 4;
	mul.wide.u32 %q_l128, %w_lane, 128;
	mul.wide.u32 %q_w4, %w_warp, 4;
	mul.wide.u32 %q_w128, %w_warp, 128;

	mov.u32 %w_t, 0;
	mov.u32 %w_one, 1;
#for s in range(8)
	shl.b32 %w_bit, %w_one, %w_e${s};
	setp.lt.u32 %p_loc, %w_e${s}, ${LOCAL};
	@%p_loc or.b32 %w_t, %w_t, %w_bit;
#end


#for j, low in ((16, 0x0000ffff), (8, 0x00ff00ff), (4, 0x0f0f0f0f), (2, 0x33333333), (1, 0x55555555))
	and.b32 %w_hi, %w_lane, ${j};
	setp.ne.u32 %p_hi, %w_hi, 0;
	selp.u32 %w_keep, ${"0x%08x" % (~low & 0xffffffff)}, ${"0x%08x" % low}, %p_hi;
	shfl.sync.bfly.b32 %w_oth, %w_t, ${j}, 31, 0xffffffff;
	and.b32 %w_oth, %w_oth, %w_keep;
	shl.b32 %w_up, %w_oth, ${j};
	shr.u32 %w_dn, %w_oth, ${j};
	selp.u32 %w_oth, %w_dn, %w_up, %p_hi;
	and.b32 %w_t, %w_t, %w_keep;
	or.b32 %w_t, %w_t, %w_oth;
#end

	popc.b32 %w_c, %w_t;
	mov.u64 %q_cw, rf_cw;
	add.u64 %q_a, %q_cw, %q_w128;
	add.u64 %q_a, %q_a, %q_l4;
	st.shared.u32 [%q_a], %w_c;
	bar.sync 0;


	add.u64 %q_a, %q_cw, %q_l128;
	add.u64 %q_a, %q_a, %q_w4;
	ld.shared.u32 %w_c, [%q_a];
	mov.u32 %w_ps, %w_c;
#for d in (1, 2, 4, 8, 16)
	shfl.sync.up.b32 %w_sh|%p_in, %w_ps, ${d}, 0, 0xffffffff;
	@%p_in add.u32 %w_ps, %w_ps, %w_sh;
#end
	sub.u32 %w_x, %w_ps, %w_c;
	mov.u64 %q_wb, rf_wb;
	add.u64 %q_a, %q_wb, %q_l128;
	add.u64 %q_a, %q_a, %q_w4;
	st.shared.u32 [%q_a], %w_x;
	shfl.sync.idx.b32 %w_all, %w_ps, 31, 31, 0xffffffff;
	mov.u32 %w_bb, 0;
	setp.eq.u32 %p_solo, %w_nblk, 1;
	@%p_solo bra L_ONE;


	mov.u32 %w_all, 0;
	mov.u32 %w_tb, %w_lane;
	add.u64 %q_a, %q_route, %q_l128;
	add.u64 %q_a, %q_a, %q_w4;
L_TABLE:
	setp.lt.u32 %p_in, %w_tb, %w_nblk;
	mov.u32 %w_v, 0;
	@%p_in ld.global.u32 %w_v, [%q_a + ${R_TABLE}];
	add.u32 %w_all, %w_all, %w_v;
	setp.lt.u32 %p_bf, %w_tb, %w_blk;
	@%p_bf add.u32 %w_bb, %w_bb, %w_v;
	add.u32 %w_tb, %w_tb, 32;
	add.u64 %q_a, %q_a, ${32 * 4 * LOCAL};
	sub.u32 %w_x, %w_tb, %w_lane;
	setp.lt.u32 %p_more, %w_x, %w_nblk;
	@%p_more bra L_TABLE;
#for mask in (1, 2, 4, 8, 16)
	shfl.sync.bfly.b32 %w_sh, %w_all, ${mask}, 31, 0xffffffff;
	add.u32 %w_all, %w_all, %w_sh;
	shfl.sync.bfly.b32 %w_sh, %w_bb, ${mask}, 31, 0xffffffff;
	add.u32 %w_bb, %w_bb, %w_sh;
#end
L_ONE:

	mov.u64 %q_ex, rf_ex;
	add.u64 %q_a, %q_ex, %q_w4;
	setp.eq.u32 %p_l0, %w_lane, 0;
	@%p_l0 st.shared.u32 [%q_a], %w_all;
	@%p_l0 st.shared.u32 [%q_a + 128], %w_bb;
	bar.sync 0;


	add.u64 %q_a, %q_ex, %q_l4;
	ld.shared.u32 %w_tot, [%q_a];
	ld.shared.u32 %w_pb, [%q_a + 128];
	add.u64 %q_a, %q_wb, %q_w128;
	add.u64 %q_a, %q_a, %q_l4;
	ld.shared.u32 %w_v, [%q_a];
	add.u32 %w_pb, %w_pb, %w_v;
	add.u32 %w_nb, %w_tot, ${NB - 1};
	shr.u32 %w_nb, %w_nb, ${NB_SHIFT};
	mov.u32 %w_fs, %w_tot;
	mov.u32 %w_ts, %w_nb;
#for d in (1, 2, 4, 8, 16)
	shfl.sync.up.b32 %w_sh|%p_in, %w_fs, ${d}, 0, 0xffffffff;
	@%p_in add.u32 %w_fs, %w_fs, %w_sh;
	shfl.sync.up.b32 %w_sh|%p_in, %w_ts, ${d}, 0, 0xffffffff;
	@%p_in add.u32 %w_ts, %w_ts, %w_sh;
#end
	sub.u32 %w_first, %w_fs, %w_tot;
	sub.u32 %w_tbf, %w_ts, %w_nb;

	or.b32 %w_x, %w_blk, %w_warp;
	setp.eq.u32 %p_tab, %w_x, 0;
	add.u64 %q_a, %q_route, %q_l4;
	@%p_tab st.global.u32 [%q_a], %w_tot;
	@%p_tab st.global.u32 [%q_a + ${R_FIRST}], %w_first;
	@%p_tab st.global.u32 [%q_a + ${R_TBFIRST}], %w_tbf;
	xor.b32 %w_x, %w_tid, 31;
	or.b32 %w_x, %w_x, %w_blk;
	setp.eq.u32 %p_end, %w_x, 0;
	mov.u32 %w_zero, 0;
	@%p_end st.global.u32 [%q_route + ${R_PAIRS}], %w_fs;
	@%p_end st.global.u32 [%q_route + ${R_TBTOTAL}], %w_ts;
	@%p_end st.global.u32 [%q_route + ${R_CLAIM1}], %w_zero;
	@%p_end st.global.u32 [%q_route + ${R_CLAIM2}], %w_zero;




	shl.b32 %w_below, %w_one, %w_lane;
	sub.u32 %w_below, %w_below, 1;
	shl.b32 %w_i, %w_tok, 3;
	mul.wide.u32 %q_o, %w_tok, 32;
	add.u64 %q_o, %q_o, %q_inv;
#for s in range(8)
	and.b32 %w_el, %w_e${s}, 31;
	setp.lt.u32 %p_loc, %w_e${s}, ${LOCAL};
	shfl.sync.idx.b32 %w_x, %w_t, %w_el, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_pos, %w_pb, %w_el, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_pair, %w_first, %w_el, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_tbe, %w_tbf, %w_el, 31, 0xffffffff;
	and.b32 %w_x, %w_x, %w_below;
	popc.b32 %w_x, %w_x;
	add.u32 %w_pos, %w_pos, %w_x;
	add.u32 %w_pair, %w_pair, %w_pos;
	selp.u32 %w_v${s}, %w_pair, 0xffffffff, %p_loc;
	mad.lo.u32 %w_x, %w_el, %w_m, %w_pos;
	mul.wide.u32 %q_a, %w_x, 4;
	add.u64 %q_a, %q_a, %q_list;
	add.u32 %w_x, %w_i, ${s};
	@%p_loc st.global.u32 [%q_a], %w_x;
	mul.wide.u32 %q_p4, %w_pair, 4;
	add.u64 %q_a, %q_plist, %q_p4;
	@%p_loc st.global.u32 [%q_a], %w_tok;
	shl.b32 %w_tbe, %w_tbe, ${NB_SHIFT};
	add.u32 %w_tbe, %w_tbe, %w_pos;
	add.u64 %q_a, %q_pslot, %q_p4;
	@%p_loc st.global.u32 [%q_a], %w_tbe;
#end
	@%p_act st.global.v4.u32 [%q_o], {%w_v0, %w_v1, %w_v2, %w_v3};
	@%p_act st.global.v4.u32 [%q_o + 16], {%w_v4, %w_v5, %w_v6, %w_v7};
	ret;
}
"""
GATHER = (
    r"""





.shared .align 4 .b8 g_part${NORM}[72];
.visible .entry moe_wg_gather${"_norm" if NORM else ""}(.param .u64 p_x, .param .u64 p_xg, .param .u64 p_route, .param .u64 p_plist, .param .u64 p_norm, .param .u64 p_pslot)
{
	ld.param.u64 %q_x, [p_x];
	ld.param.u64 %q_xg, [p_xg];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_plist, [p_plist];
	mov.u32 %w_pair, %ctaid.x;
	mov.u32 %w_step, %nctaid.x;
	mov.u32 %w_tid, %tid.x;
	ld.global.u32 %w_pairs, [%q_route + ${R_PAIRS}];
	mul.wide.u32 %q_t16, %w_tid, 16;


	shr.u32 %w_grp, %w_tid, 3;
	and.b32 %w_hh, %w_tid, 1;
	shr.u32 %w_tt, %w_tid, 1;
	and.b32 %w_tt, %w_tt, 3;
	shl.b32 %w_po, %w_grp, 7;
	shl.b32 %w_hh, %w_hh, 6;
	add.u32 %w_po, %w_po, %w_hh;
	shl.b32 %w_tt, %w_tt, 2;
	add.u32 %w_po, %w_po, %w_tt;
	cvt.u64.u32 %q_po, %w_po;
#if NORM
	ld.param.u64 %q_norm, [p_norm];
	mul.wide.u32 %q_t32, %w_tid, 32;
	add.u64 %q_norm, %q_norm, %q_t32;
	ld.global.v4.f32 {%f_n0, %f_n1, %f_n2, %f_n3}, [%q_norm];
	ld.global.v4.f32 {%f_n4, %f_n5, %f_n6, %f_n7}, [%q_norm + 16];

#for i in range(8)
	cvt.rn.bf16.f32 %h_nb, %f_n${i};
	cvt.f32.bf16 %f_n${i}, %h_nb;
#end
	mov.u64 %q_part, g_part${NORM};
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	setp.eq.u32 %p_l0, %w_lane, 0;
	setp.ne.u32 %p_w0, %w_warp, 0;
	setp.lt.u32 %p_has, %w_lane, 16;
	mul.wide.u32 %q_w4, %w_warp, 4;
	add.u64 %q_pa, %q_part, %q_w4;
	mul.wide.u32 %q_l4, %w_lane, 4;
	add.u64 %q_pl, %q_part, %q_l4;
#end
L_PAIR:
	setp.ge.u32 %p_done, %w_pair, %w_pairs;
	@%p_done bra L_END;
	mul.wide.u32 %q_tmp, %w_pair, 4;
	add.u64 %q_tmp, %q_tmp, %q_plist;
	ld.global.u32 %w_tok, [%q_tmp];
	mul.wide.u32 %q_src, %w_tok, ${WIDTH * 2};
	add.u64 %q_src, %q_src, %q_x;
	add.u64 %q_src, %q_src, %q_t16;
	mul.wide.u32 %q_dst, %w_pair, ${WIDTH * 2};
	add.u64 %q_dst, %q_dst, %q_xg;
	add.u64 %q_dst, %q_dst, %q_po;
	ld.global.v4.u32 {%w_a, %w_b, %w_c, %w_d}, [%q_src];
#if NORM
"""
    + rt.ROW_SUM_SQUARES
    + rt.WARP_SUM_SQUARES
    + r"""
	@%p_l0 st.shared.f32 [%q_pa], %f_ss;
	bar.sync 0;
	@%p_w0 bra L_SUMMED;
	mov.f32 %f_ss, 0f00000000;
	@%p_has ld.shared.f32 %f_ss, [%q_pl];
"""
    + rt.WARP_SUM_SQUARES
    + r"""	@%p_l0 st.shared.f32 [%q_part + 64], %f_ss;
L_SUMMED:
	bar.sync 0;
	ld.shared.f32 %f_ss, [%q_part + 64];
	mul.f32 %f_ss, %f_ss, ${F_INV_WIDTH};
	add.f32 %f_ss, %f_ss, ${F_NORM_EPS};
	rsqrt.approx.f32 %f_r, %f_ss;
#for i in range(8)
	mul.f32 %f_v${i}, %f_v${i}, %f_r;
	mul.f32 %f_v${i}, %f_v${i}, %f_n${i};
#end
	cvt.rn.bf16x2.f32 %w_a, %f_v1, %f_v0;
	cvt.rn.bf16x2.f32 %w_b, %f_v3, %f_v2;
	cvt.rn.bf16x2.f32 %w_c, %f_v5, %f_v4;
	cvt.rn.bf16x2.f32 %w_d, %f_v7, %f_v6;
#end
	st.global.u32 [%q_dst], %w_a;
	st.global.u32 [%q_dst + 16], %w_b;
	st.global.u32 [%q_dst + 32], %w_c;
	st.global.u32 [%q_dst + 48], %w_d;
L_SKIP:
	add.u32 %w_pair, %w_pair, %w_step;
	bra L_PAIR;
L_END:
	ret;
}
"""
)
LGATHER = r"""







#if NORM




.shared .align 4 .b8 lg_part[1024];
#end
.visible .entry moe_wg_lgather${"_norm" if NORM else ""}(.param .u64 p_x, .param .u64 p_xg, .param .u64 p_route, .param .u64 p_plist, .param .u64 p_norm, .param .u64 p_pslot)
{
	ld.param.u64 %q_x, [p_x];
	ld.param.u64 %q_xg, [p_xg];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_plist, [p_plist];
	mov.u32 %w_gq, %ctaid.x;
	mov.u32 %w_step, %nctaid.x;
	mov.u32 %w_tid, %tid.x;
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	shr.u32 %w_r, %w_lane, 2;
	and.b32 %w_t, %w_lane, 3;

	mul.wide.u32 %q_l4, %w_lane, 4;
	add.u64 %q_ra, %q_route, %q_l4;
	ld.global.u32 %w_cnt, [%q_ra];
	ld.global.u32 %w_off, [%q_ra + ${R_FIRST}];
	ld.global.u32 %w_tbf, [%q_ra + ${R_TBFIRST}];
	add.u32 %w_tbe, %w_cnt, ${NB - 1};
	shr.u32 %w_tbe, %w_tbe, ${NB_SHIFT};
	add.u32 %w_tbe, %w_tbe, %w_tbf;
	ld.global.u32 %w_total, [%q_route + ${R_TBTOTAL}];
	shl.b32 %w_total, %w_total, ${NB_SHIFT - 3};


	mul.wide.u32 %q_so, %w_warp, 512;
	mul.wide.u32 %q_t32, %w_t, 32;
	add.u64 %q_so, %q_so, %q_t32;
	add.u64 %q_so, %q_so, %q_x;
	mul.wide.u32 %q_do, %w_warp, ${NB * 512};
	add.u64 %q_do, %q_do, %q_l4;
	add.u64 %q_do, %q_do, %q_xg;
#if NORM
	ld.param.u64 %q_nw, [p_norm];
	mul.wide.u32 %q_w1024, %w_warp, 1024;
	add.u64 %q_nw, %q_nw, %q_w1024;
	mul.wide.u32 %q_t64, %w_t, 64;
	add.u64 %q_nw, %q_nw, %q_t64;
	mov.u64 %q_pr, lg_part;
#if QUAD
	mul.wide.u32 %q_r4, %w_r, 16;
	and.b32 %w_quad, %w_warp, 3;
	mul.wide.u32 %q_w32, %w_quad, 128;
	shr.u32 %w_quad, %w_warp, 2;
	mad.wide.u32 %q_w32, %w_quad, 4, %q_w32;
	add.u64 %q_pr, %q_pr, %q_r4;
	add.u64 %q_pw, %q_pr, %q_w32;
#else
	mul.wide.u32 %q_r4, %w_r, 4;
	add.u64 %q_pr, %q_pr, %q_r4;
	mul.wide.u32 %q_w32, %w_warp, 32;
	add.u64 %q_pw, %q_pr, %q_w32;
#end
	setp.eq.u32 %p_t0, %w_t, 0;
	mov.u32 %w_par, 0;
#end
L_GROUP:
	setp.ge.u32 %p_done, %w_gq, %w_total;
	@%p_done bra L_END;
	shr.u32 %w_tb, %w_gq, ${NB_SHIFT - 3};
	and.b32 %w_q, %w_gq, ${NB // 8 - 1};

	setp.le.u32 %p_a, %w_tbf, %w_tb;
	setp.lt.u32 %p_b, %w_tb, %w_tbe;
	and.pred %p_in, %p_a, %p_b;
	vote.sync.ballot.b32 %w_mask, %p_in, 0xffffffff;
	bfind.u32 %w_e, %w_mask;
	shfl.sync.idx.b32 %w_ce, %w_cnt, %w_e, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_oe, %w_off, %w_e, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_te, %w_tbf, %w_e, 31, 0xffffffff;


	sub.u32 %w_pos, %w_tb, %w_te;
	shl.b32 %w_pos, %w_pos, ${NB_SHIFT};
	shl.b32 %w_q8, %w_q, 3;
	add.u32 %w_pos, %w_pos, %w_q8;
	setp.ge.u32 %p_none, %w_pos, %w_ce;
	@%p_none bra L_NEXT;
	add.u32 %w_pos, %w_pos, %w_r;
	setp.lt.u32 %p_v, %w_pos, %w_ce;
	add.u32 %w_pair, %w_oe, %w_pos;
	mul.wide.u32 %q_tmp, %w_pair, 4;
	add.u64 %q_tmp, %q_tmp, %q_plist;
	mov.u32 %w_tok, 0;
	@%p_v ld.global.u32 %w_tok, [%q_tmp];
	mul.wide.u32 %q_src, %w_tok, ${WIDTH * 2};
	add.u64 %q_src, %q_src, %q_so;
	mul.wide.u32 %q_dst, %w_tb, ${NB * WIDTH * 2};
	mul.wide.u32 %q_q256, %w_q, 1024;
	add.u64 %q_dst, %q_dst, %q_q256;
	add.u64 %q_dst, %q_dst, %q_do;


#for g in range(4)
	ld.global.v4.u32 {%w_d${g}_0, %w_d${g}_1, %w_d${g}_2, %w_d${g}_3}, [%q_src + ${g * 128}];
	ld.global.v4.u32 {%w_d${g}_4, %w_d${g}_5, %w_d${g}_6, %w_d${g}_7}, [%q_src + ${g * 128 + 16}];
#if NORM
#for half, acc in ((0, "%f_la"), (1, "%f_lb"))
	mov.f32 ${acc}, 0f00000000;
#for w in range(4 * half, 4 * half + 4)
	cvt.u16.u32 %h_lo, %w_d${g}_${w};
	shr.u32 %w_hi, %w_d${g}_${w}, 16;
	cvt.u16.u32 %h_hi, %w_hi;
	cvt.f32.bf16 %f_x, %h_lo;
	fma.rn.f32 ${acc}, %f_x, %f_x, ${acc};
	cvt.f32.bf16 %f_x, %h_hi;
	fma.rn.f32 ${acc}, %f_x, %f_x, ${acc};
#end
#end
	add.f32 %f_s${g}, %f_la, %f_lb;
#for mask in (1, 2)
	mov.b32 %w_shi, %f_s${g};
	shfl.sync.bfly.b32 %w_sho, %w_shi, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sho;
	add.f32 %f_s${g}, %f_s${g}, %f_sh;
#end
#else
#for w in range(8)
	@%p_v st.global.u32 [%q_dst + ${g * NB * 128 + (w >> 1) * 256 + (w & 1) * 128}], %w_d${g}_${w};
#end
#end
#end
#if NORM
	add.f32 %f_s0, %f_s0, %f_s1;
	add.f32 %f_s2, %f_s2, %f_s3;
	add.f32 %f_s0, %f_s0, %f_s2;
	mul.wide.u32 %q_par, %w_par, 512;
	add.u64 %q_pa, %q_pw, %q_par;
	@%p_t0 st.shared.f32 [%q_pa], %f_s0;
	bar.sync 0;
	add.u64 %q_pa, %q_pr, %q_par;
#if QUAD

	mad.wide.u32 %q_pa, %w_t, 4, %q_pa;
#end
#for w in range(4 if QUAD else 16)
	ld.shared.f32 %f_p${w}, [%q_pa + ${w * (128 if QUAD else 32)}];
#end
#for span in (1, 2) if QUAD else (1, 2, 4, 8)
#for w in range(0, 4 if QUAD else 16, 2 * span)
	add.f32 %f_p${w}, %f_p${w}, %f_p${w + span};
#end
#end
#if QUAD
#for mask in (1, 2)
	mov.b32 %w_shi, %f_p0;
	shfl.sync.bfly.b32 %w_sho, %w_shi, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sho;
	add.f32 %f_p0, %f_p0, %f_sh;
#end
	and.b32 %w_anchor, %w_lane, 28;
	mov.b32 %w_shi, %f_p0;
	shfl.sync.idx.b32 %w_sho, %w_shi, %w_anchor, 31, 0xffffffff;
	mov.b32 %f_p0, %w_sho;
#end
	mul.f32 %f_ss, %f_p0, ${F_INV_WIDTH};
	add.f32 %f_ss, %f_ss, ${F_NORM_EPS};
	rsqrt.approx.f32 %f_rr, %f_ss;
	xor.b32 %w_par, %w_par, 1;
#for g in range(4)
#for v in range(4)
	ld.global.v4.f32 {%f_n${4 * v}, %f_n${4 * v + 1}, %f_n${4 * v + 2}, %f_n${4 * v + 3}}, [%q_nw + ${g * 256 + v * 16}];
#end

#for i in range(16)
	cvt.rn.bf16.f32 %h_nb, %f_n${i};
	cvt.f32.bf16 %f_n${i}, %h_nb;
#end
#for w in range(8)
	cvt.u16.u32 %h_lo, %w_d${g}_${w};
	shr.u32 %w_hi, %w_d${g}_${w}, 16;
	cvt.u16.u32 %h_hi, %w_hi;
	cvt.f32.bf16 %f_x, %h_lo;
	cvt.f32.bf16 %f_y, %h_hi;
	mul.f32 %f_x, %f_x, %f_rr;
	mul.f32 %f_x, %f_x, %f_n${2 * w};
	mul.f32 %f_y, %f_y, %f_rr;
	mul.f32 %f_y, %f_y, %f_n${2 * w + 1};
	cvt.rn.bf16x2.f32 %w_o, %f_y, %f_x;
	@%p_v st.global.u32 [%q_dst + ${g * NB * 128 + (w >> 1) * 256 + (w & 1) * 128}], %w_o;
#end
#end
#end
L_NEXT:
	add.u32 %w_gq, %w_gq, %w_step;
	bra L_GROUP;
L_END:
	ret;
}
"""
GEMM = r"""










.extern .shared .align 128 .b8 smem[];

#def decode(slot, j, aset)
	and.b32 %w_a${aset}_${j}_0, %w_q${slot}_${j}, 0x81C081C0;
	shl.b32 %w_m0, %w_q${slot}_${j}, 3;
	and.b32 %w_a${aset}_${j}_1, %w_m0, 0x81C081C0;
	shl.b32 %w_m1, %w_q${slot}_${j}, 6;
	and.b32 %w_a${aset}_${j}_2, %w_m1, 0x81C081C0;
	shf.l.wrap.b32 %w_c2, %w_q${slot}_${j}, %w_q${slot}_${j}, 6;
	and.b32 %w_c2, %w_c2, 0x001B001B;
	mul.lo.u32 %w_c2, %w_c2, 0x1084;
	and.b32 %w_a${aset}_${j}_3, %w_c2, 0x81C081C0;
	mul.bf16x2 %w_a${aset}_${j}_0, %w_a${aset}_${j}_0, %w_s0;
	mul.bf16x2 %w_a${aset}_${j}_1, %w_a${aset}_${j}_1, %w_s1;
	mul.bf16x2 %w_a${aset}_${j}_2, %w_a${aset}_${j}_2, %w_s0;
	mul.bf16x2 %w_a${aset}_${j}_3, %w_a${aset}_${j}_3, %w_s1;
#end
#def decode_group(slot, aset)

	bfe.u32 %w_sc0, %w_sw${slot}, 0, 8;
	bfe.u32 %w_sc1, %w_sw${slot}, 8, 8;
	mad.lo.u32 %w_s0, %w_sc0, 0x00100010, 0x75007500;
	mad.lo.u32 %w_s1, %w_sc1, 0x00100010, 0x75007500;
#for j in range(4)
#call decode(slot, j, aset)
#end
#end
#def descriptors()

	mul.wide.u32 %q_dsl, %w_rs, ${STAGE_BYTES >> 4};
	add.u64 %q_db0, %q_desc0, %q_dsl;
#for j in range(1, 4)
	add.u64 %q_db${j}, %q_db0, ${j * ((256 if BULK else NB * 32) >> 4)};
#end
#if BULK
	mul.wide.u32 %q_mbr, %w_rs, 8;
	add.u64 %q_mbr, %q_mbr, %q_sm;
	add.u64 %q_mbr, %q_mbr, 32;
#end
#end
#def issue_mma_group(N)
	wgmma.fence.sync.aligned;
#for j in range(4)
	wgmma.mma_async.sync.aligned.m64n${N}k16.f32.bf16.bf16 {${", ".join("%f_d" + str(v) for v in range(N // 2))}}, {%w_a0_${j}_0, %w_a0_${j}_1, %w_a0_${j}_2, %w_a0_${j}_3}, %q_db${j}, 1, 1, 1, 0;
#end
	wgmma.commit_group.sync.aligned;
#end
#def refill_weight_slots(i)
	setp.gt.u32 %p_ld, %w_left, ${LA};
	@%p_ld ld.global.v4.u32 {%w_q${i % LA}_0, %w_q${i % LA}_1, %w_q${i % LA}_2, %w_q${i % LA}_3}, [%q_cpl];
	@%p_ld ld.global.u16 %w_sw${i % LA}, [%q_spl];
	add.u64 %q_cpl, %q_cpl, 512;
	add.u64 %q_spl, %q_spl, 64;
#end
#def advance_stage()
	sub.u32 %w_left, %w_left, 1;
	add.u32 %w_rs, %w_rs, 1;
	setp.eq.u32 %p_wrap, %w_rs, ${R};
	@%p_wrap mov.u32 %w_rs, 0;
#if BULK
	@%p_wrap xor.b32 %w_par, %w_par, 1;
#end
#call descriptors()
#end
#def kstage(i, N)

#if not PW
	cp.async.wait_group ${R - 2};
#end
	bar.sync 0;
	fence.proxy.async.shared::cta;
#call issue_mma_group(N)
	wgmma.wait_group.sync.aligned 0;

#call refill_weight_slots(i)
#call decode_group((i + 1) % LA, 0)
#call advance_stage()
#end
#def vclaim()


	shfl.sync.idx.b32 %w_nub, %w_nu, 0, 31, 0xffffffff;
	shr.u32 %w_ntb, %w_nub, ${RG_SHIFT};
	and.b32 %w_nrho, %w_nub, ${RG - 1};
	setp.le.u32 %p_in, %w_vtb, %w_ntb;
	vote.sync.ballot.b32 %w_bal, %p_in, 0xffffffff;
	clz.b32 %w_ne, %w_bal;
	xor.b32 %w_ne, %w_ne, 31;
	sub.u32 %w_bt0, %w_ntb, %w_vtb;
	shl.b32 %w_bt0, %w_bt0, ${NB_SHIFT};
	sub.u32 %w_vcn, %w_vn, %w_bt0;
	min.u32 %w_vcn, %w_vcn, ${NB};
	add.u32 %w_vfi, %w_vf, %w_bt0;
	shfl.sync.idx.b32 %w_ncn, %w_vcn, %w_ne, 31, 0xffffffff;
	shfl.sync.idx.b32 %w_nfirst, %w_vfi, %w_ne, 31, 0xffffffff;

	setp.ge.u32 %p_nnone, %w_nub, %w_tot;
	@%p_nnone mov.u32 %w_ne, 0xffffffff;
	@%p_nnone mov.u32 %w_ncn, 0;
	@%p_nnone mov.u32 %w_nfirst, 0;
	@%p_t0 st.shared.u32 [%q_sm], %w_ne;
	@%p_t0 st.shared.u32 [%q_sm + 4], %w_ncn;
	@%p_t0 st.shared.u32 [%q_sm + 8], %w_nfirst;
	@%p_t0 st.shared.u32 [%q_sm + 12], %w_nrho;
	@%p_t0 st.shared.u32 [%q_sm + 16], %w_ntb;

	mul.wide.u32 %q_bsrc, %w_ntb, ${NB * WIDTH * 2};
	add.u64 %q_bsrc, %q_bsrc, %q_x;
#if BULK
	add.u32 %w_fball, %w_ncn, 7;
	shr.u32 %w_fball, %w_fball, 3;
	shl.b32 %w_fball, %w_fball, 10;
#else
	mov.u32 %w_fball, ${NB * 128};
#end
#end
#def nextcodes(N, i)



	setp.ne.u32 %p_cz, %w_left, 1;
	@%p_cz bra L_NA${N}_${i}_0;
	ld.shared.u32 %w_ne2, [%q_sm];
	setp.eq.u32 %p_nn, %w_ne2, 0xffffffff;
	@%p_nn bra L_NA${N}_${i}_0;
	ld.shared.u32 %w_nr2, [%q_sm + 12];
	mad.lo.u32 %w_nt2, %w_nr2, ${4 * W}, %w_warp;
	mad.lo.u32 %w_nt2, %w_ne2, ${TILES}, %w_nt2;
	mul.wide.u32 %q_ncp, %w_nt2, ${GROUPS * 512};
	add.u64 %q_ncp, %q_ncp, %q_codes;
	add.u64 %q_ncp, %q_ncp, %q_lane16;
	mul.wide.u32 %q_nsp, %w_nt2, ${GROUPS * 64};
	add.u64 %q_nsp, %q_nsp, %q_scales;
	add.u64 %q_nsp, %q_nsp, %q_lane2;
#for s in range(LA)
	ld.global.v4.u32 {%w_q${s}_0, %w_q${s}_1, %w_q${s}_2, %w_q${s}_3}, [%q_ncp + ${s * 512}];
	ld.global.u16 %w_sw${s}, [%q_nsp + ${s * 64}];
#end
L_NA${N}_${i}_0:
#end
#def epilogue_value(index, deferred)
#if deferred
#set word = "%w_dw1" if index >> 1 else "%w_dw0"
#if index & 1
	shr.u32 %w_dx, ${word}, 16;
	cvt.u16.u32 %h_o, %w_dx;
#else
	cvt.u16.u32 %h_o, ${word};
#end
#else
	cvt.rn.bf16.f32 %h_o, %f_d${index};
#end
#end
#def token_group_epilogue(nb, deferred)
#set scale = "%f_dgs" if deferred else "%f_gs"
#set output = "%q_dop" if deferred else "%q_op"
#set sum_out = "%q_dss" if deferred else "%q_ss"
#set route_weight = ("%f_dwa", "%f_dwb") if deferred else ("%f_wa", "%f_wb")
#if MODE == 1
#if not deferred

#end
#for e in range(2)
#if not deferred

#end
#if not deferred

#end
#if not deferred

#end
#call epilogue_value(4 * nb + e, deferred)
#if not (deferred and PACK_SCALE)
	cvt.f32.bf16 %f_gt, %h_o;
	mul.f32 %f_gt, %f_gt, ${scale};
	cvt.rn.bf16.f32 %h_o, %f_gt;
#end
	cvt.f32.bf16 %f_gt, %h_o;
#call epilogue_value(4 * nb + e + 2, deferred)
#if not (deferred and PACK_SCALE)
	cvt.f32.bf16 %f_up, %h_o;
	mul.f32 %f_up, %f_up, ${scale};
	cvt.rn.bf16.f32 %h_o, %f_up;
#end
	cvt.f32.bf16 %f_up, %h_o;
	mul.ftz.f32 %f_sg, %f_gt, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %f_sg, %f_sg;
	add.ftz.f32 %f_sg, %f_sg, 0f3F800000;
	div.approx.ftz.f32 %f_sg, %f_gt, %f_sg;
	mul.ftz.f32 %f_gt, %f_up, %f_sg;
	cvt.rn.bf16.f32 %h_o, %f_gt;
	${"@%p_o " if e else "@%p_e "}st.global.u16 [${output} + ${e * (16 if BULK else WIDTH * 2)}], %h_o;
#end
#else
#if not deferred

#end
	mov.f32 %f_ss0, 0f00000000;
	mov.f32 %f_ss1, 0f00000000;
#for e in range(4)
#if not deferred

#end
#if not deferred

#end
#call epilogue_value(4 * nb + e, deferred)
#if not (deferred and PACK_SCALE)
	cvt.f32.bf16 %f_z, %h_o;
	mul.f32 %f_z, %f_z, ${scale};
	cvt.rn.bf16.f32 %h_o, %f_z;
#end
	${"@%p_o " if e & 1 else "@%p_e "}st.global.u16 [${output} + ${(e & 1) * WIDTH * 2 + (e >> 1) * 16}], %h_o;
	cvt.f32.bf16 %f_z, %h_o;
	mul.f32 %f_z, %f_z, ${route_weight[e >> 1]};
	fma.rn.f32 %f_ss${e & 1}, %f_z, %f_z, %f_ss${e & 1};
#end
#for e in range(2)
#for mask in (4, 8, 16)
	mov.b32 %w_shi, %f_ss${e};
	shfl.sync.bfly.b32 %w_sho, %w_shi, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sho;
	add.f32 %f_ss${e}, %f_ss${e}, %f_sh;
#end
#end
#if not deferred

#end
	and.pred %p_se, %p_e, %p_g0;
	and.pred %p_so, %p_o, %p_g0;
	@%p_se st.global.f32 [${sum_out}], %f_ss0;
	@%p_so st.global.f32 [${sum_out} + ${TILES * 4}], %f_ss1;
#end
#end
#def dgroup(tag)


	setp.ge.u32 %p_dz, %w_dtk8, %w_dcn;
	@%p_dz bra L_DZ${tag};
	mul.wide.u32 %q_drp, %w_dtk8, 32;
	add.u64 %q_drp, %q_drp, %q_dsp;
	ld.shared.v2.u32 {%w_dw0, %w_dw1}, [%q_drp];
#if PACK_SCALE

	mul.rn.bf16x2 %w_z0, %w_dw0, %w_dhe;
	mul.rn.bf16x2 %w_z1, %w_dw1, %w_dhe;
	setp.nan.bf16x2 %p_zn|%p_zo, %w_z0, %w_z1;
	or.pred %p_zn, %p_zn, %p_zo;
	vote.sync.any.pred %p_zn, %p_zn, 0xffffffff;
	@!%p_zn bra L_SCALE${tag};

#for i in (0, 1)
	mov.b32 {%h_xl, %h_xh}, %w_dw${i};
#for h in ("%h_xl", "%h_xh")
	cvt.f32.bf16 %f_xs, ${h};
	mul.f32 %f_xs, %f_xs, %f_dgs;
	cvt.rn.bf16.f32 ${h}, %f_xs;
#end
	mov.b32 %w_z${i}, {%h_xl, %h_xh};
#end
L_SCALE${tag}:
	mov.b32 %w_dw0, %w_z0;
	mov.b32 %w_dw1, %w_z1;
#end
	add.u32 %w_tk, %w_t2, %w_dtk8;
	setp.lt.u32 %p_e, %w_tk, %w_dcn;
	add.u32 %w_tk, %w_tk, 1;
	setp.lt.u32 %p_o, %w_tk, %w_dcn;
	add.u32 %w_dtk8, %w_dtk8, 8;
#call token_group_epilogue(0, True)
#if MODE == 1
	add.u64 %q_dop, %q_dop, 1024;
#else
	add.u64 %q_dop, %q_dop, ${8 * WIDTH * 2};
	add.u64 %q_dss, %q_dss, ${8 * TILES * 4};
#end
L_DZ${tag}:
#end
#def urefill(N, i)



#if i == (GROUPS - R) % LA
	setp.eq.u32 %p_ca, %w_left, ${R};
	and.pred %p_ca, %p_ca, %p_t0;
	@%p_ca atom.global.add.u32 %w_nu, [%q_route + ${CLAIM}], 1;
#end
	@!%p_w0 bra L_UR${N}_${i}_0;
	setp.gt.u32 %p_due, %w_left, 2;
	setp.ne.u32 %p_nxa, %w_nx, 0;
	or.pred %p_due, %p_due, %p_nxa;
	and.pred %p_cpy, %p_due, %p_t0;
	@!%p_due bra L_UN${N}_${i}_0;
L_UE${N}_${i}_0:
	mbarrier.try_wait.parity.shared::cta.b64 %p_ok, [%q_fm + 40], %w_par;
	@!%p_ok bra L_UE${N}_${i}_0;
	mul.wide.u32 %q_fd, %w_ws, ${STAGE_BYTES};
	add.u64 %q_fd, %q_fd, %q_sm;
	shl.b32 %w_fb2, %w_fball, 1;
	@%p_cpy mbarrier.arrive.expect_tx.shared::cta.b64 %q_fst, [%q_fm + 32], %w_fb2;
	@%p_cpy cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%q_fd + ${RING_OFF}], [%q_bsrc], %w_fball, [%q_fm + 32];
	@%p_cpy cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%q_fd + ${RING_OFF + STAGE_BYTES}], [%q_bsrc + ${NB * 128}], %w_fball, [%q_fm + 32];
L_UN${N}_${i}_0:
	add.u64 %q_bsrc, %q_bsrc, ${2 * NB * 128};
L_UR${N}_${i}_0:
#end
#def kstage_x(i, N)

#if i % 2 == 0






L_W${N}_${i}_0:
	mbarrier.try_wait.parity.shared::cta.b64 %p_ok, [%q_mbr], %w_par;
	@!%p_ok bra L_W${N}_${i}_0;
	xor.b32 %w_ws, %w_rs, 2;
	mul.wide.u32 %q_fm, %w_ws, 8;
	add.u64 %q_fm, %q_fm, %q_sm;
	@%p_wg1 bra L_UG${N}_${i}_0;
	bar.sync 1, 128;
	bra L_UH${N}_${i}_0;
L_UG${N}_${i}_0:
	bar.sync 2, 128;
L_UH${N}_${i}_0:
	@%p_t128 mbarrier.arrive.shared::cta.b64 %q_est, [%q_fm + 40];
#else

#if i == (GROUPS - R + 1) % LA



	@!%p_w0 bra L_NC${N}_${i}_0;
	setp.ne.u32 %p_cb, %w_left, ${R - 1};
	@%p_cb bra L_NC${N}_${i}_0;
#call vclaim()
	mov.u32 %w_nx, 1;
	@%p_nnone mov.u32 %w_nx, 0;
L_NC${N}_${i}_0:
#end
#end
#call issue_mma_group(N)
#if i % 2 == 0
#call urefill(N, i)
#end
#if DEFER
#call dgroup("%d_%d_0" % (N, i))
#end
#if i == (GROUPS - 1) % LA
#call nextcodes(N, i)
#end
	wgmma.wait_group.sync.aligned 0;

#call refill_weight_slots(i)
#call decode_group((i + 1) % LA, 0)
#call advance_stage()
#end
.visible .entry moe_wg_gemm${MODE}(.param .u64 p_codes, .param .u64 p_scales, .param .u64 p_gs, .param .u64 p_x, .param .u64 p_route, .param .u64 p_out, .param .u64 p_ssq, .param .u64 p_norm)
{
	ld.param.u64 %q_codes, [p_codes];
	ld.param.u64 %q_scales, [p_scales];
	ld.param.u64 %q_gs, [p_gs];
	ld.param.u64 %q_x, [p_x];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_out, [p_out];
#if MODE == 2
	ld.param.u64 %q_ssq, [p_ssq];
	ld.param.u64 %q_norm, [p_norm];
#end
	mov.u32 %w_tid, %tid.x;
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	shr.u32 %w_g, %w_lane, 2;
	and.b32 %w_t, %w_lane, 3;
	shl.b32 %w_t2, %w_t, 1;
	setp.eq.u32 %p_g0, %w_g, 0;
	mul.wide.u32 %q_lane16, %w_lane, 16;
	mul.wide.u32 %q_lane2, %w_lane, 2;
	mov.u64 %q_sm, smem;
#if BULK


	setp.eq.u32 %p_t0, %w_tid, 0;
#for d in range(R)
	@%p_t0 mbarrier.init.shared::cta.b64 [%q_sm + ${32 + 8 * d}], 1;
#end
	@%p_t0 fence.mbarrier_init.release.cluster;
	mov.u32 %w_zero, 0;
#for g in range(W)
	@%p_t0 st.shared.u32 [%q_sm + ${96 + 4 * g}], %w_zero;
#end
	and.b32 %w_ld, %w_tid, 127;
	setp.eq.u32 %p_lead, %w_ld, 0;
	shr.u32 %w_wg, %w_warp, 2;
	mul.wide.u32 %q_prog, %w_wg, 4;
	add.u64 %q_prog, %q_prog, %q_sm;
	add.u64 %q_prog, %q_prog, 96;
	mov.u32 %w_rs, 0;
	mov.u32 %w_par, 0;
	mov.u32 %w_done, 0;
	add.u32 %w_wgb, %w_wg, 1;
#if BULK
	setp.eq.u32 %p_w0, %w_warp, 0;
#end
#if BULK


	setp.eq.u32 %p_t128, %w_tid, 128;
	setp.ne.u32 %p_wg1, %w_wg, 0;
#end
#if DEFER


	mul.wide.u32 %q_dsp, %w_warp, ${32 * NB};
	add.u64 %q_dsp, %q_dsp, %q_sm;
	mul.wide.u32 %q_dl8, %w_lane, 8;
	add.u64 %q_dsp, %q_dsp, %q_dl8;
	add.u64 %q_dsp, %q_dsp, ${SPILL_OFF};
	mov.u32 %w_dcn, 0;
	mov.u32 %w_dtk8, 0;
#end
#if BULK



	mul.wide.u32 %q_vk, %w_lane, 4;
	add.u64 %q_vk, %q_vk, %q_route;
	@%p_w0 ld.global.u32 %w_vn, [%q_vk];
	@%p_w0 ld.global.u32 %w_vf, [%q_vk + ${R_FIRST}];
	@%p_w0 ld.global.u32 %w_vtb, [%q_vk + ${R_TBFIRST}];
	ld.global.u32 %w_tot, [%q_route + ${R_TBTOTAL}];
	shl.b32 %w_tot, %w_tot, ${RG_SHIFT};
	mov.u32 %w_nx, 0;
	mov.u32 %w_left, 0xffffffff;
#end
#end
#if PW


	setp.ge.u32 %p_prod, %w_warp, ${4 * W};
	@%p_prod bra L_PROD;
#end


	shr.u32 %w_l3, %w_lane, 3;
	and.b32 %w_pc, %w_lane, 7;
	shl.b32 %w_tok0, %w_warp, 2;
	add.u32 %w_tok0, %w_tok0, %w_l3;
	shr.u32 %w_do, %w_pc, 1;
	mul.lo.u32 %w_do, %w_do, ${NB * 32};
	shr.u32 %w_tq, %w_tok0, 3;
	shl.b32 %w_tq, %w_tq, 8;
	add.u32 %w_do, %w_do, %w_tq;
	and.b32 %w_ph, %w_pc, 1;
	shl.b32 %w_ph, %w_ph, 7;
	add.u32 %w_do, %w_do, %w_ph;
	and.b32 %w_tr, %w_tok0, 7;
	shl.b32 %w_tr, %w_tr, 4;
	add.u32 %w_do, %w_do, %w_tr;
	cvt.u64.u32 %q_dthr, %w_do;
	add.u64 %q_dthr, %q_dthr, %q_sm;
	add.u64 %q_dthr, %q_dthr, ${RING_OFF};
	mul.wide.u32 %q_pc16, %w_pc, 16;

	add.u64 %q_desc0, %q_sm, ${RING_OFF};
	shr.u64 %q_desc0, %q_desc0, 4;
	and.b64 %q_desc0, %q_desc0, 0x3fff;
	add.u64 %q_desc0, %q_desc0, ${(128 >> 4) << 16 | ((1024 if BULK else 256) >> 4) << 32};

#if BULK


	@!%p_w0 bra L_CLAIM;
	@%p_t0 atom.global.add.u32 %w_nu, [%q_route + ${CLAIM}], 1;
#call vclaim()
	not.pred %p_cpy, %p_nnone;
	and.pred %p_cpy, %p_cpy, %p_t0;

	shl.b32 %w_fb2, %w_fball, 1;
	@%p_cpy mbarrier.arrive.expect_tx.shared::cta.b64 %q_fst, [%q_sm + 32], %w_fb2;
#for st in range(2)
	@%p_cpy cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%q_sm + ${RING_OFF + st * STAGE_BYTES}], [%q_bsrc + ${st * NB * 128}], %w_fball, [%q_sm + 32];
#end
#end
L_CLAIM:
#if BULK

#else

	setp.ne.u32 %p_n0, %w_tid, 0;
	@%p_n0 bra L_CLAIMED;
	ld.global.u32 %w_tbs, [%q_route + ${R_TBTOTAL}];
L_NEXT:


	atom.global.add.u32 %w_u, [%q_route + ${CLAIM}], 1;
	shr.u32 %w_tb, %w_u, ${RG_SHIFT + TG_SHIFT};
	shl.b32 %w_tb, %w_tb, ${TG_SHIFT};
	and.b32 %w_rho, %w_u, ${TG - 1};
	add.u32 %w_tb, %w_tb, %w_rho;
	shr.u32 %w_rho, %w_u, ${TG_SHIFT};
	and.b32 %w_rho, %w_rho, ${RG - 1};
	mov.u32 %w_e, 0xffffffff;
	mov.u32 %w_cn, 0;
	mov.u32 %w_first, 0;

	add.u32 %w_tot, %w_tbs, ${TG - 1};
	shr.u32 %w_tot, %w_tot, ${TG_SHIFT};
	shl.b32 %w_tot, %w_tot, ${RG_SHIFT + TG_SHIFT};
	setp.ge.u32 %p_none, %w_u, %w_tot;
	@%p_none bra L_PUBLISH;
	setp.ge.u32 %p_skip, %w_tb, %w_tbs;
	@%p_skip bra L_NEXT;

	mov.u32 %w_e, 0;
	mov.u32 %w_k, 1;
L_FIND:
	mul.wide.u32 %q_k4, %w_k, 4;
	add.u64 %q_fa, %q_route, %q_k4;
	ld.global.u32 %w_o, [%q_fa + ${R_TBFIRST}];
	setp.le.u32 %p_in, %w_o, %w_tb;
	@%p_in mov.u32 %w_e, %w_k;
	add.u32 %w_k, %w_k, 1;
	setp.lt.u32 %p_fm, %w_k, ${LOCAL};
	@%p_fm bra L_FIND;
	mul.wide.u32 %q_k4, %w_e, 4;
	add.u64 %q_fa, %q_route, %q_k4;
	ld.global.u32 %w_o, [%q_fa + ${R_TBFIRST}];
	sub.u32 %w_bt0, %w_tb, %w_o;
	shl.b32 %w_bt0, %w_bt0, ${NB_SHIFT};
	ld.global.u32 %w_cn, [%q_fa];
	sub.u32 %w_cn, %w_cn, %w_bt0;
	min.u32 %w_cn, %w_cn, ${NB};
	ld.global.u32 %w_first, [%q_fa + ${R_FIRST}];
	add.u32 %w_first, %w_first, %w_bt0;
L_PUBLISH:
	st.shared.u32 [%q_sm], %w_e;
	st.shared.u32 [%q_sm + 4], %w_cn;
	st.shared.u32 [%q_sm + 8], %w_first;
	st.shared.u32 [%q_sm + 12], %w_rho;
	st.shared.u32 [%q_sm + 16], %w_tb;
#end
L_CLAIMED:
	bar.sync 0;
	ld.shared.u32 %w_e, [%q_sm];
	setp.eq.u32 %p_none, %w_e, 0xffffffff;
	@%p_none bra L_END;
	ld.shared.u32 %w_cn, [%q_sm + 4];
	ld.shared.u32 %w_first, [%q_sm + 8];
	ld.shared.u32 %w_rho, [%q_sm + 12];
#if BULK


	ld.shared.u32 %w_tbu, [%q_sm + 16];
	mul.wide.u32 %q_bsrc, %w_tbu, ${NB * WIDTH * 2};
	add.u64 %q_bsrc, %q_bsrc, %q_x;
	add.u32 %w_fb, %w_cn, 7;
	shr.u32 %w_fb, %w_fb, 3;
	shl.b32 %w_fb, %w_fb, 8;
	shl.b32 %w_fb4, %w_fb, 2;
#if BULK

	mov.u32 %w_fball, %w_fb4;
#else
	mov.u32 %w_fball, ${NB * 128};
#end
#if BULK

	add.u64 %q_bsrc, %q_bsrc, ${2 * NB * 128};
#end
#end


	mul.wide.u32 %q_tmp, %w_e, 4;
	add.u64 %q_tmp, %q_tmp, %q_gs;
	ld.global.f32 %f_gs, [%q_tmp];

	cvt.rn.bf16.f32 %h_gb, %f_gs;
	cvt.f32.bf16 %f_gs, %h_gb;
	mad.lo.u32 %w_tile, %w_rho, ${4 * W}, %w_warp;
	mad.lo.u32 %w_rec, %w_e, ${TILES}, %w_tile;
	mul.wide.u32 %q_cp, %w_rec, ${GROUPS * 512};
	add.u64 %q_cp, %q_cp, %q_codes;
	add.u64 %q_cp, %q_cp, %q_lane16;
	mul.wide.u32 %q_sp, %w_rec, ${GROUPS * 64};
	add.u64 %q_sp, %q_sp, %q_scales;
	add.u64 %q_sp, %q_sp, %q_lane2;
#if MODE == 1
	shl.b32 %w_col, %w_tile, 3;
#else
	shl.b32 %w_col, %w_tile, 4;
#end
	add.u32 %w_col, %w_col, %w_g;
#if MODE == 1


	and.b32 %w_c6, %w_col, 63;
	shr.u32 %w_place, %w_c6, 1;
	and.b32 %w_place, %w_place, 7;
	shl.b32 %w_place, %w_place, 3;
	shr.u32 %w_pt, %w_c6, 4;
	shl.b32 %w_pt, %w_pt, 1;
	add.u32 %w_place, %w_place, %w_pt;
	and.b32 %w_pt, %w_c6, 1;
	add.u32 %w_place, %w_place, %w_pt;
	and.b32 %w_col, %w_col, 0xffffffc0;
	add.u32 %w_col, %w_col, %w_place;
#end

	add.u32 %w_pair, %w_first, %w_t2;
#if BULK and MODE == 1


	shr.u32 %w_bg, %w_col, 6;
	mul.lo.u32 %w_bg, %w_bg, ${NB * 128};
	shr.u32 %w_bj, %w_col, 4;
	and.b32 %w_bj, %w_bj, 3;
	mad.lo.u32 %w_bg, %w_bj, ${256 if BULK else NB * 32}, %w_bg;
	shr.u32 %w_bj, %w_col, 3;
	and.b32 %w_bj, %w_bj, 1;
	shl.b32 %w_bj, %w_bj, 7;
	add.u32 %w_bg, %w_bg, %w_bj;
	and.b32 %w_bj, %w_col, 7;
	shl.b32 %w_bj, %w_bj, 1;
	add.u32 %w_bg, %w_bg, %w_bj;
	shl.b32 %w_bj, %w_t2, 4;
	add.u32 %w_bg, %w_bg, %w_bj;
	mul.wide.u32 %q_op, %w_tbu, ${NB * WIDTH * 2};
	add.u64 %q_op, %q_op, %q_out;
	cvt.u64.u32 %q_tmp, %w_bg;
	add.u64 %q_op, %q_op, %q_tmp;
#else
	mul.wide.u32 %q_op, %w_pair, ${WIDTH * 2};
	add.u64 %q_op, %q_op, %q_out;
	mul.wide.u32 %q_tmp, %w_col, 2;
	add.u64 %q_op, %q_op, %q_tmp;
#end
#if MODE == 2
	mul.wide.u32 %q_tmp, %w_col, 4;
	add.u64 %q_tmp, %q_tmp, %q_norm;
	ld.global.f32 %f_wa, [%q_tmp];
	ld.global.f32 %f_wb, [%q_tmp + 32];

	cvt.rn.bf16.f32 %h_gb, %f_wa;
	cvt.f32.bf16 %f_wa, %h_gb;
	cvt.rn.bf16.f32 %h_gb, %f_wb;
	cvt.f32.bf16 %f_wb, %h_gb;
	mad.lo.u32 %w_si, %w_pair, ${TILES}, %w_tile;
	mul.wide.u32 %q_ss, %w_si, 4;
	add.u64 %q_ss, %q_ss, %q_ssq;
#end


	add.u32 %w_row, %w_first, %w_tok0;
	mul.wide.u32 %q_src, %w_row, ${WIDTH * 2};
	add.u64 %q_src, %q_src, %q_x;
	add.u64 %q_src, %q_src, %q_pc16;


#if BULK


	setp.ne.u32 %p_warm, %w_left, 0xffffffff;



	setp.eq.u32 %p_wsame, %w_ne2, %w_e;
	and.pred %p_warm, %p_warm, %p_wsame;
	setp.eq.u32 %p_wsame, %w_nr2, %w_rho;
	and.pred %p_warm, %p_warm, %p_wsame;
	@%p_warm bra L_WARM1;
#end
#for i in range(LA)
	ld.global.v4.u32 {%w_q${i}_0, %w_q${i}_1, %w_q${i}_2, %w_q${i}_3}, [%q_cp + ${i * 512}];
	ld.global.u16 %w_sw${i}, [%q_sp + ${i * 64}];
#end
#if BULK
L_WARM1:
#end
	add.u64 %q_cpl, %q_cp, ${LA * 512};
	add.u64 %q_spl, %q_sp, ${LA * 64};
#for v in range(NB // 2)
	mov.f32 %f_d${v}, 0f00000000;
#end
#if BULK
	@%p_warm bra L_WARM2;
#call decode_group(0, 0)
L_WARM2:
#else
#call decode_group(0, 0)
#end
	mov.u32 %w_left, ${GROUPS};
#if BULK

#else
	mov.u32 %w_rs, 0;
#end
#call descriptors()
#for N in VARIANTS[:-1]
	setp.le.u32 %p_v, %w_cn, ${N};
	@%p_v bra L_V${N};
#end
	bra L_V${VARIANTS[-1]};
#for N in VARIANTS
L_V${N}:
#if BULK
L_K${N}_0:
#for i in range(LA)
#call kstage_x(i, N)
#end
	setp.ne.u32 %p_more, %w_left, 0;
	@%p_more bra L_K${N}_0;
	bra L_EPI;
#else
L_K${N}:
#for i in range(LA)
#call kstage(i, N)
#end
	setp.ne.u32 %p_more, %w_left, 0;
	@%p_more bra L_K${N};
	bra L_EPI;
#end
#end

L_EPI:
	wgmma.wait_group.sync.aligned 0;
#if DEFER




#for nb in range(NB // 8)
#if nb and nb % 4 == 0
	setp.le.u32 %p_fin, %w_cn, ${8 * nb};
	@%p_fin bra L_DSP;
#end
	cvt.rn.bf16x2.f32 %w_dw0, %f_d${4 * nb + 1}, %f_d${4 * nb};
	cvt.rn.bf16x2.f32 %w_dw1, %f_d${4 * nb + 3}, %f_d${4 * nb + 2};
	st.shared.v2.u32 [%q_dsp + ${256 * nb}], {%w_dw0, %w_dw1};
#end
L_DSP:

	mov.u64 %q_dop, %q_op;
	mov.u32 %w_dcn, %w_cn;
	mov.f32 %f_dgs, %f_gs;
#if PACK_SCALE
	cvt.rn.bf16.f32 %h_ds, %f_dgs;
	mov.b32 %w_dhe, {%h_ds, %h_ds};
#end
#if MODE == 2
	mov.f32 %f_dwa, %f_wa;
	mov.f32 %f_dwb, %f_wb;
	mov.u64 %q_dss, %q_ss;
#end
	mov.u32 %w_dtk8, 0;
	bra L_CLAIM;
#end
#if DEFER != 1
#for nb in range(NB // 8)

#if nb
	setp.le.u32 %p_fin, %w_cn, ${8 * nb};
	@%p_fin bra L_EPI_DONE;
	add.u64 %q_op, %q_op, ${(1024 if BULK else 256) if BULK and MODE == 1 else 8 * WIDTH * 2};
#if MODE == 2
	add.u64 %q_ss, %q_ss, ${8 * TILES * 4};
#end
#end
	add.u32 %w_tk, %w_t2, ${8 * nb};
	setp.lt.u32 %p_e, %w_tk, %w_cn;
	add.u32 %w_tk, %w_tk, 1;
	setp.lt.u32 %p_o, %w_tk, %w_cn;
#call token_group_epilogue(nb, False)
#end
#end
L_EPI_DONE:
	bra L_CLAIM;
L_END:
#if DEFER

L_DFL:
	setp.ge.u32 %p_dz, %w_dtk8, %w_dcn;
	@%p_dz bra L_DFE;
#call dgroup("F")
	bra L_DFL;
L_DFE:
#end
#if BULK

#for d in range(R)
	@%p_t0 mbarrier.inval.shared::cta.b64 [%q_sm + ${32 + 8 * d}];
#end
#end
	ret;
#if PW
L_PROD:



	sub.u32 %w_pw, %w_warp, ${4 * W};
	shr.u32 %w_pv, %w_lane, 3;
	and.b32 %w_ppc, %w_lane, 7;
	shl.b32 %w_ptok0, %w_pw, 2;
	add.u32 %w_ptok0, %w_ptok0, %w_pv;
	shr.u32 %w_pdo, %w_ppc, 1;
	mul.lo.u32 %w_pdo, %w_pdo, ${NB * 32};
	shr.u32 %w_ptq, %w_ptok0, 3;
	shl.b32 %w_ptq, %w_ptq, 8;
	add.u32 %w_pdo, %w_pdo, %w_ptq;
	and.b32 %w_pph, %w_ppc, 1;
	shl.b32 %w_pph, %w_pph, 7;
	add.u32 %w_pdo, %w_pdo, %w_pph;
	and.b32 %w_ptr, %w_ptok0, 7;
	shl.b32 %w_ptr, %w_ptr, 4;
	add.u32 %w_pdo, %w_pdo, %w_ptr;
	cvt.u64.u32 %q_pdthr, %w_pdo;
	add.u64 %q_pdthr, %q_pdthr, %q_sm;
	add.u64 %q_pdthr, %q_pdthr, ${RING_OFF};
	mul.wide.u32 %q_ppc16, %w_ppc, 16;
L_PCLAIM:
	bar.sync 0;
	ld.shared.u32 %w_pe, [%q_sm];
	setp.eq.u32 %p_pnone, %w_pe, 0xffffffff;
	@%p_pnone bra L_PEND;
	ld.shared.u32 %w_pcn, [%q_sm + 4];
	ld.shared.u32 %w_pfirst, [%q_sm + 8];
	add.u32 %w_prow, %w_pfirst, %w_ptok0;
	mul.wide.u32 %q_psrc, %w_prow, ${WIDTH * 2};
	add.u64 %q_psrc, %q_psrc, %q_x;
	add.u64 %q_psrc, %q_psrc, %q_ppc16;
	mov.u32 %w_pleft, ${GROUPS};
	mov.u32 %w_prs, 0;
#for N in VARIANTS[:-1]
	setp.le.u32 %p_pvar, %w_pcn, ${N};
	@%p_pvar bra L_PV${N};
#end
	bra L_PV${VARIANTS[-1]};
#for N in VARIANTS
L_PV${N}:
#for st in range(R - 1)
#for k in range(-(-N // (4 * PW)))
	cp.async.cg.shared.global [%q_pdthr + ${st * STAGE_BYTES + ((4 * PW * k) >> 3) * 256 + ((4 * PW * k) & 7) * 16}], [%q_psrc + ${4 * PW * k * WIDTH * 2}], 16;
#end
	cp.async.commit_group;
	add.u64 %q_psrc, %q_psrc, 128;
#end
L_PK${N}:
	cp.async.wait_group ${R - 2};
	bar.sync 0;

	setp.gt.u32 %p_pcpy, %w_pleft, ${R - 1};
	setp.eq.u32 %p_pwrap, %w_prs, 0;
	sub.u32 %w_pws, %w_prs, 1;
	@%p_pwrap mov.u32 %w_pws, ${R - 1};
	mul.wide.u32 %q_pdst, %w_pws, ${STAGE_BYTES};
	add.u64 %q_pdst, %q_pdst, %q_pdthr;
#for k in range(-(-N // (4 * PW)))
	@%p_pcpy cp.async.cg.shared.global [%q_pdst + ${((4 * PW * k) >> 3) * 256 + ((4 * PW * k) & 7) * 16}], [%q_psrc + ${4 * PW * k * WIDTH * 2}], 16;
#end
	cp.async.commit_group;
	add.u64 %q_psrc, %q_psrc, 128;
	sub.u32 %w_pleft, %w_pleft, 1;
	add.u32 %w_prs, %w_prs, 1;
	setp.eq.u32 %p_pwrap, %w_prs, ${R};
	@%p_pwrap mov.u32 %w_prs, 0;
	setp.ne.u32 %p_pmore, %w_pleft, 0;
	@%p_pmore bra L_PK${N};
	bra L_PCLAIM;
#end
L_PEND:
	ret;
#end
}
"""
COMBINE = r"""




#def norm_factor()
	and.b32 %w_lane, %w_tid, 31;
	mad.lo.u32 %w_a, %w_pair, ${TILES // 8}, %w_lane;
	mul.wide.u32 %q_sa, %w_a, 32;
	ld.param.u64 %q_ssq, [p_ssq];
	add.u64 %q_sa, %q_sa, %q_ssq;
	mov.f32 %f_ss, 0f00000000;
#for part in range(TILES // 256)
#for half in range(2)
	ld.global.v4.f32 {%f_p0, %f_p1, %f_p2, %f_p3}, [%q_sa + ${part * 1024 + half * 16}];
#for i in range(4)
	add.f32 %f_ss, %f_ss, %f_p${i};
#end
#end
#end
#for mask in (1, 2, 4, 8, 16)
	shfl.sync.bfly.b32 %w_sh, %f_ss, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sh;
	add.f32 %f_ss, %f_ss, %f_sh;
#end
	mul.f32 %f_ss, %f_ss, ${INV_WIDTH};
	add.f32 %f_ss, %f_eps, %f_ss;
	rsqrt.approx.ftz.f32 %f_ss, %f_ss;
#end
#if SHARE
.shared .align 16 .b8 factors[1024];
#end
.visible .entry moe_wg_scombine(.param .u64 p_y, .param .u64 p_ssq, .param .u64 p_inv, .param .u64 p_wts, .param .u64 p_out, .param .u32 p_m, .param .u64 p_norm, .param .f32 p_eps)
{
	mov.u32 %w_tok, %ctaid.x;
	mov.u32 %w_tid, %tid.x;





	ld.param.u64 %q_nw, [p_norm];
	ld.param.f32 %f_eps, [p_eps];
	mul.wide.u32 %q_t32, %w_tid, 32;
	add.u64 %q_nw, %q_nw, %q_t32;
	ld.global.v4.f32 {%f_n0, %f_n1, %f_n2, %f_n3}, [%q_nw];
	ld.global.v4.f32 {%f_n4, %f_n5, %f_n6, %f_n7}, [%q_nw + 16];
#for i in range(8)
	cvt.rn.bf16.f32 %h_nb, %f_n${i};
	cvt.f32.bf16 %f_n${i}, %h_nb;
#end


	ld.param.u64 %q_inv, [p_inv];
	mul.wide.u32 %q_r, %w_tok, 32;
	add.u64 %q_ir, %q_inv, %q_r;
	ld.global.u32 %w_first, [%q_ir];
L_TOKEN:
	ld.param.u64 %q_inv, [p_inv];
	mul.wide.u32 %q_r, %w_tok, 32;
	add.u64 %q_ir, %q_inv, %q_r;
	mov.u32 %w_step, %nctaid.x;
	add.u32 %w_ntok, %w_tok, %w_step;
	ld.param.u32 %w_m, [p_m];
	setp.lt.u32 %p_more, %w_ntok, %w_m;
	mul.wide.u32 %q_nr, %w_ntok, 32;
	add.u64 %q_nr, %q_nr, %q_inv;
	@%p_more ld.global.u32 %w_nfirst, [%q_nr];
#if SHARE

	shr.u32 %w_slot, %w_tid, 5;
	setp.ge.u32 %p_skip, %w_slot, 8;
	@%p_skip bra L_FACTORS;
	mad.wide.u32 %q_slot, %w_slot, 4, %q_ir;
	ld.global.u32 %w_pair, [%q_slot];
	setp.eq.u32 %p_skip, %w_pair, 0xffffffff;
	@%p_skip bra L_FACTORS;
#call norm_factor()
	mov.u64 %q_factor, factors;
	mad.lo.u32 %w_slot, %w_slot, 32, %w_lane;
	mad.wide.u32 %q_pos, %w_slot, 4, %q_factor;
	st.shared.f32 [%q_pos], %f_ss;
L_FACTORS:
	bar.sync 0;
	and.b32 %w_lane, %w_tid, 31;
	mov.u64 %q_factor, factors;
	mad.wide.u32 %q_factor, %w_lane, 4, %q_factor;
#end
#for i in range(8)
	mov.f32 %f_o${i}, 0f00000000;
#end
#for s in range(8)
#if s
	ld.global.u32 %w_pair, [%q_ir + ${s * 4}];
#else
	mov.u32 %w_pair, %w_first;
#end
	setp.eq.u32 %p_far, %w_pair, 0xffffffff;
	@%p_far bra L_SLOT${s};

	mad.lo.u32 %w_a, %w_pair, ${WIDTH // 8}, %w_tid;
	mul.wide.u32 %q_ya, %w_a, 16;
	ld.param.u64 %q_y, [p_y];
	add.u64 %q_ya, %q_ya, %q_y;
	ld.global.v4.u32 {%w_y0, %w_y1, %w_y2, %w_y3}, [%q_ya];
	ld.param.u64 %q_wts, [p_wts];
	mul.wide.u32 %q_r, %w_tok, 32;
	add.u64 %q_wr, %q_wts, %q_r;
	ld.global.f32 %f_w, [%q_wr + ${s * 4}];
#if SHARE
	ld.shared.f32 %f_ss, [%q_factor + ${s * 128}];
#else
#call norm_factor()
#end
#for i in range(4)
	cvt.u16.u32 %h_lo, %w_y${i};
	shr.u32 %w_hi, %w_y${i}, 16;
	cvt.u16.u32 %h_hi, %w_hi;
	cvt.f32.bf16 %f_v, %h_lo;
	mul.f32 %f_v, %f_v, %f_n${2 * i};
	mul.f32 %f_v, %f_v, %f_ss;
	fma.rn.f32 %f_o${2 * i}, %f_v, %f_w, %f_o${2 * i};
	cvt.f32.bf16 %f_v, %h_hi;
	mul.f32 %f_v, %f_v, %f_n${2 * i + 1};
	mul.f32 %f_v, %f_v, %f_ss;
	fma.rn.f32 %f_o${2 * i + 1}, %f_v, %f_w, %f_o${2 * i + 1};
#end
L_SLOT${s}:
#end
#for i in range(4)
	cvt.rn.bf16x2.f32 %w_o${i}, %f_o${2 * i + 1}, %f_o${2 * i};
#end
	mad.lo.u32 %w_a, %w_tok, ${WIDTH // 8}, %w_tid;
	mul.wide.u32 %q_oa, %w_a, 16;
	ld.param.u64 %q_out, [p_out];
	add.u64 %q_oa, %q_oa, %q_out;
	st.global.v4.u32 [%q_oa], {%w_o0, %w_o1, %w_o2, %w_o3};
	mov.u32 %w_first, %w_nfirst;
	mov.u32 %w_step, %nctaid.x;
	add.u32 %w_tok, %w_tok, %w_step;
#if SHARE
	@%p_more bar.sync 0;
#end
	@%p_more bra L_TOKEN;
	ret;
}
"""


def _float_bits(value: float) -> str:
    return "0f%08X" % (
        int(torch.tensor(value, dtype=torch.float32).view(torch.int32)) & 0xFFFFFFFF
    )


def variants(nb: int) -> list:
    return [n for n in list(range(8, 65, 8)) + list(range(96, 257, 32)) if n <= nb]


def plan(m: int) -> dict:
    if m < BIG_FROM:
        return {
            "nb": 64,
            "w": 4,
            "pw": 1,
            "la": 4,
            "r": 4,
            "tg": 16,
            "bulk": 0,
            "defer": 0,
        }
    return {
        "nb": 256,
        "w": 2,
        "pw": 0,
        "la": 8,
        "r": 4,
        "tg": 1,
        "bulk": 2,
        "defer": int(m >= DEFER_FROM),
    }


def big_from() -> int:
    return BIG_FROM


def defer_from() -> int:
    return max(DEFER_FROM, BIG_FROM)


def serves(tokens: int, local_count: int = LOCAL, width: int = WIDTH) -> bool:
    return local_count == LOCAL and width == WIDTH and tokens >= 1


_KERNELS: dict = {}


def _kernels(m: int, device):
    cfg = plan(m)
    share_norm = m == MAX_PASS
    key = (cfg["nb"], cfg["defer"], share_norm)
    if key in _KERNELS:
        return _KERNELS[key]
    nb, w, pw, r = cfg["nb"], cfg["w"], cfg["pw"], cfg["r"]
    shift = nb.bit_length() - 1
    names = dict(
        LOCAL=LOCAL,
        NB=nb,
        NB_SHIFT=shift,
        R_FIRST=R_FIRST,
        R_PAIRS=R_PAIRS,
        R_TBFIRST=R_TBFIRST,
        R_TBTOTAL=R_TBTOTAL,
        R_CLAIM1=R_CLAIM1,
        R_CLAIM2=R_CLAIM2,
    )
    route = rt.build(
        ROUTE, "moe_wg_wroute", TPB=ROUTE_TOKENS, R_TABLE=4 * ROUTE_INTS, **names
    )
    route = (route["moe_wg_rcount"], route["moe_wg_rfill"])
    norms = {
        "F_INV_WIDTH": _float_bits(1.0 / WIDTH),
        "F_NORM_EPS": _float_bits(PRE_NORM_EPS),
    }
    if cfg["bulk"]:
        gather = {
            norm: rt.build(
                LGATHER,
                "moe_wg_lgather",
                NORM=norm,
                QUAD=share_norm,
                WIDTH=WIDTH,
                NB=nb,
                NB_SHIFT=shift,
                R_FIRST=R_FIRST,
                R_TBFIRST=R_TBFIRST,
                R_TBTOTAL=R_TBTOTAL,
                **norms,
            )["moe_wg_lgather_norm" if norm else "moe_wg_lgather"]
            for norm in (0, 1)
        }
    else:
        gather = {
            norm: rt.build(
                GATHER,
                "moe_wg_gather",
                NORM=norm,
                WIDTH=WIDTH,
                R_PAIRS=R_PAIRS,
                NB=nb,
                NB_SHIFT=shift,
                **norms,
            )["moe_wg_gather_norm" if norm else "moe_wg_gather"]
            for norm in (0, 1)
        }
    idle = torch.zeros(ROUTE_INTS, dtype=torch.int32, device=device)
    ring = RING_OFF + r * 4 * nb * 32
    smem = ring + cfg["defer"] * 128 * w * nb
    threads = 128 * w + 32 * pw
    gemm = {}
    for mode in (1, 2):
        tiles = 512 if mode == 1 else 256
        groups = tiles // (4 * w)
        kernel = rt.build(
            GEMM,
            f"moe_wg_gemm{mode}",
            MODE=mode,
            TILES=tiles,
            GROUPS=GROUPS,
            WIDTH=WIDTH,
            LOCAL=LOCAL,
            NB=nb,
            NB_SHIFT=shift,
            W=w,
            R=r,
            LA=cfg["la"],
            STAGE_BYTES=4 * nb * 32,
            RING_OFF=RING_OFF,
            RG=groups,
            RG_SHIFT=groups.bit_length() - 1,
            VARIANTS=variants(nb),
            TG=cfg["tg"],
            TG_SHIFT=cfg["tg"].bit_length() - 1,
            PW=pw,
            BULK=cfg["bulk"],
            CLAIM=(R_CLAIM1, R_CLAIM2)[mode - 1],
            R_TBFIRST=R_TBFIRST,
            R_TBTOTAL=R_TBTOTAL,
            R_FIRST=R_FIRST,
            DEFER=cfg["defer"],
            PACK_SCALE=share_norm,
            SPILL_OFF=ring,
        )[f"moe_wg_gemm{mode}"]
        try:
            kernel.launch(
                (rt.sm_count(),),
                (threads,),
                idle,
                idle,
                idle,
                idle,
                idle,
                idle,
                idle,
                idle,
                smem=smem,
            )
        except RuntimeError as error:
            if "(rc=2)" in str(error):
                raise torch.cuda.OutOfMemoryError(
                    f"moe_wg: no GPU memory for a trial launch ({error})"
                ) from error
            raise
        gemm[mode] = (kernel, threads, smem)
    combine = rt.build(
        COMBINE,
        "moe_wg_scombine",
        TILES=256,
        WIDTH=WIDTH,
        INV_WIDTH=_float_bits(1.0 / WIDTH),
        SHARE=share_norm,
    )["moe_wg_scombine"]
    per_sm = (
        3
        if share_norm
        else max(1, min(4, 4 * (512 // max(combine.registers, 1)) // 16))
    )
    _KERNELS[key] = (route, gather, gemm, (combine, per_sm), cfg)
    return _KERNELS[key]


def prepare(
    weights=None, start: int = 0, count: int = LOCAL, share: dict | None = None
):
    if share is None:
        raise ValueError(
            "experts_wide reads the sliced kernels' packed state: prepare(None, share=experts.prepare(...))"
        )
    device = share["codes13"].device
    for tokens in (BIG_FROM - 1, BIG_FROM, defer_from(), MAX_PASS):
        _kernels(tokens, device)
    return {"share": share, "sms": rt.sm_count()}


def scratch(m: int, device) -> dict:
    pairs = 8 * m
    rows = pairs + (LOCAL + 1) * 256
    buf = {
        "route": torch.empty(
            ROUTE_INTS + LOCAL * -(-m // ROUTE_TOKENS), dtype=torch.int32, device=device
        ),
        "list": torch.empty(LOCAL * m, dtype=torch.int32, device=device),
        "inv": torch.empty(pairs, dtype=torch.int32, device=device),
        "plist": torch.empty(pairs, dtype=torch.int32, device=device),
        "pslot": torch.empty(pairs, dtype=torch.int32, device=device),
        "xg": torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device),
        "act": torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device),
        "ssq": torch.empty((pairs, 256), dtype=torch.float32, device=device),
        "tokens": m,
    }
    buf["y"] = buf["xg"]
    return buf


def experts(
    state,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    local_start: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pre_norm: torch.Tensor | None = None,
    workspace: dict | None = None,
    *,
    before_second_pass=None,
) -> torch.Tensor:
    m = x.shape[0]
    share = state["share"]
    eps, weight_first = share["post_norm"]
    if not weight_first:
        raise ValueError(
            "the post-expert norm is built weight first (stock's order for this model)"
        )
    if out is None:
        out = torch.empty((m, WIDTH), dtype=torch.bfloat16, device=x.device)
    if workspace is not None and workspace["tokens"] < m:
        raise ValueError(
            f"the workspace holds a call of {workspace['tokens']} tokens, not {m}"
        )
    count = getattr(before_second_pass, "parts", 2)
    even = before_second_pass is not None and 1 < m <= count * MAX_PASS
    even = even and m % count == 0
    if workspace is None and (m > MAX_PASS or even):
        size = m // count if even else -(-m // -(-m // MAX_PASS))
        parts = scratch(size, x.device)
        for at in range(0, m, size):
            if before_second_pass is not None and (at == size or at and even):
                before_second_pass(out[at - size : at])
            experts(
                state,
                x[at : at + size],
                topk_ids[at : at + size],
                topk_weights[at : at + size],
                local_start,
                out[at : at + size],
                pre_norm,
                parts,
            )
        return out
    if local_start is None:
        local_start = share["start_tensor"]
    buf = scratch(m, x.device) if workspace is None else workspace
    gemms(state, x, topk_ids, pre_norm, buf, local_start)
    combine(state, buf, topk_weights, out, m)
    return out


def gemms(state, x, topk_ids, pre_norm, buf, local_start) -> None:
    m = x.shape[0]
    share = state["share"]
    (rcount, rfill), gather, gemm, _, cfg = _kernels(m, x.device)
    (k1, threads, smem), k2 = gemm[1], gemm[2][0]
    sms, norm = state["sms"], int(pre_norm is not None)
    blocks = -(-m // ROUTE_TOKENS)
    if blocks > 1:
        rcount.launch(
            (blocks,), (ROUTE_TOKENS,), topk_ids, buf["route"], m, local_start
        )
    rfill.launch(
        (blocks,),
        (ROUTE_TOKENS,),
        topk_ids,
        buf["route"],
        buf["list"],
        buf["inv"],
        buf["plist"],
        m,
        local_start,
        buf["pslot"],
    )
    gather[norm].launch(
        (min(8 * m, sms if cfg["bulk"] else 4 * sms),),
        (512,),
        x,
        buf["xg"],
        buf["route"],
        buf["plist"],
        pre_norm if norm else x,
        buf["pslot"],
    )
    k1.launch(
        (sms,),
        (threads,),
        share["codes13"],
        share["scales13"],
        share["gs13"],
        buf["xg"],
        buf["route"],
        buf["act"],
        buf["ssq"],
        share["norm1p"],
        smem=smem,
    )
    k2.launch(
        (sms,),
        (threads,),
        share["codes2"],
        share["scales2"],
        share["gs2"],
        buf["act"],
        buf["route"],
        buf["y"],
        buf["ssq"],
        share["norm1p"],
        smem=smem,
    )


def combine(state, buf, topk_weights, out, m) -> None:
    eps = state["share"]["post_norm"][0]
    _, _, _, (kernel, per_sm), _ = _kernels(m, out.device)
    kernel.launch(
        (min(m, per_sm * state["sms"]),),
        (512,),
        buf["y"],
        buf["ssq"],
        buf["inv"],
        topk_weights,
        out,
        m,
        state["share"]["norm1p"],
        float(eps),
    )
