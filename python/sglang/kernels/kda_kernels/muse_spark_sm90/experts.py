"""The routed NVFP4 experts of Muse Spark for calls of up to 287 tokens, as hand-written PTX kernels.

  route     which of each token's 8 experts are local, as per-expert token lists; the list of entries the GEMM
            kernels work from, with a running cost; and the routing weights copied to where the last kernel
            finds them in L2
  gather    only with pre_norm: one row per (token, expert) pair, RMS-normalized and scaled. Otherwise the GEMM
            takes rows straight from x.
  gemm (1)  pairs x fused gate/up weight, SwiGLU in the registers that hold both halves
  gemm (2)  the down projection, with each pair's sum of squares
  combine   per token: sum of weight x RMS-normalized expert outputs

An entry is an expert, or 24 tokens' worth of an expert that has more (24: what fits whole in a block's shared
memory on an H200). A block is dealt tiles (16 tensor-core rows) of entries by cost, copies an entry's rows into
shared memory once, and its warps then stream the tiles' packed weights straight into registers, a round ahead,
decode them there and run one MMA per 8 tokens.

The weights are read in one lossless repack (nvfp4_pack.py, built by moe_pack.py): still 4 bits a weight and 8 bits
a block scale. experts_wide.py and experts_grouped.py read the same tensors.

Arithmetic is stock SGLang's (its Marlin GEMMs, silu_and_mul and post-expert finalize), rounded where stock
rounds: each GEMM's FP32 sum to BF16, times the BF16 global scale, to BF16 again; gate and up into SwiGLU as BF16
through the instructions stock's fast-math build has; y stored as BF16; then y x bf16(1 + w) in FP32, the sum of
squares of those products, rsqrt, and acc = fma(that, weight, acc) over slots 0..7 with one rounding. What differs
from stock is the order of the FP32 sums. A slot whose id is not one of this rank's 32 experts (-1 included) is
skipped by id: its weight is never used.
"""

import torch

from sglang.kernels.kda_kernels.muse_spark_sm90 import moe_pack
from sglang.kernels.kda_kernels.muse_spark_sm90 import nvfp4_pack as pack
from sglang.kernels.kda_kernels.muse_spark_sm90 import ptx_runtime as rt

LOCAL = 32
WIDTH = 4096
POST_NORM_EPS = 1e-8
PRE_NORM_EPS = 1e-5
MAX_TOKENS = 287  # Sliced workspace extent.
ROUTE_INTS = 260
B_GROUPS = (1, 2, 3, 4, 6, 8)
ALIGN_MAX_TOKENS = 32
B_SWEEP_COST = {1: 100, 2: 119, 3: 130, 4: 179, 6: 224, 8: 284}
PDL_ROUTE_TOKENS = 32
LINK_MAX_TOKENS = 32
ROUTE = (
    r"""
#def accumulate_sweep_cost()
	mov.u32 %w_lc, ${COLD[0][1]};
#for g, cost in COLD[1:]
	setp.ge.u32 %p_fits, %w_ng, ${g};
	@%p_fits mov.u32 %w_lc, ${cost};
#end
	add.u32 %w_cost, %w_cost, %w_lc;
#end
#def warp_sum_squares()
"""
    + rt.WARP_SUM_SQUARES
    + r"""#end




.shared .align 4 .b8 r_cnt[128];
.shared .align 4 .b8 r_off[128];
.visible .entry moe_route(.param .u64 p_ids, .param .u64 p_route, .param .u64 p_list, .param .u64 p_inv, .param .u32 p_m, .param .u64 p_start, .param .u64 p_wts, .param .u64 p_warm)
{
#if TRIGGER


	griddepcontrol.launch_dependents;
#end
	ld.param.u64 %q_ids, [p_ids];
	ld.param.u64 %q_wts, [p_wts];
	ld.param.u64 %q_warm, [p_warm];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_list, [p_list];
	ld.param.u64 %q_inv, [p_inv];
	ld.param.u32 %w_m, [p_m];
	ld.param.u64 %q_start, [p_start];
	ld.global.u32 %w_start, [%q_start];
	mov.u32 %w_tid, %tid.x;
	mov.u32 %w_nth, %ntid.x;
	shl.b32 %w_n, %w_m, 3;
	mov.u64 %q_cnt, r_cnt;
	mov.u64 %q_off, r_off;
	setp.lt.u32 %p_small, %w_tid, 32;
	mul.wide.u32 %q_t4, %w_tid, 4;
	add.u64 %q_a, %q_cnt, %q_t4;
	@%p_small st.shared.u32 [%q_a], 0;
	bar.sync 0;


	mov.u32 %w_i, %w_tid;
L_COUNT:
	setp.ge.u32 %p_done, %w_i, %w_n;
	@%p_done bra L_COUNTED;
	mul.wide.u32 %q_i4, %w_i, 4;
	add.u64 %q_a, %q_ids, %q_i4;
	ld.global.u32 %w_id, [%q_a];


	add.u64 %q_a, %q_wts, %q_i4;
	ld.global.u32 %w_wt, [%q_a];
	add.u64 %q_a, %q_warm, %q_i4;
	st.global.u32 [%q_a], %w_wt;
	sub.u32 %w_e, %w_id, %w_start;
	setp.lt.u32 %p_local, %w_e, ${LOCAL};
	add.u64 %q_ia, %q_inv, %q_i4;
	mov.u32 %w_v, 0xffffffff;
	@!%p_local bra L_MARK;
	mul.wide.u32 %q_e4, %w_e, 4;
	add.u64 %q_a, %q_cnt, %q_e4;
	atom.shared.add.u32 %w_pos, [%q_a], 1;
	mad.lo.u32 %w_slot, %w_e, %w_m, %w_pos;
	mul.wide.u32 %q_s4, %w_slot, 4;
	add.u64 %q_a, %q_list, %q_s4;
	st.global.u32 [%q_a], %w_i;
	shl.b32 %w_v, %w_e, 16;
	or.b32 %w_v, %w_v, %w_pos;
L_MARK:
	st.global.u32 [%q_ia], %w_v;
	add.u32 %w_i, %w_i, %w_nth;
	bra L_COUNTED_CHECK;
L_COUNTED_CHECK:
	bra L_COUNT;
L_COUNTED:
	bar.sync 0;

#if SLICES


	and.b32 %w_ln, %w_tid, 31;
	mul.wide.u32 %q_e4, %w_ln, 4;
	add.u64 %q_a, %q_cnt, %q_e4;
	ld.shared.u32 %w_c, [%q_a];
	setp.ne.u32 %p_lv, %w_c, 0;
	vote.sync.ballot.b32 %w_lb, %p_lv, 0xffffffff;
	popc.b32 %w_spare, %w_lb;
	sub.u32 %w_spare, ${LOCAL}, %w_spare;
#end

	setp.ne.u32 %p_rest, %w_tid, 0;
	@%p_rest bra L_PREFIXED;
	mov.u32 %w_acc, 0;
	mov.u32 %w_nt, 0;
	mov.u32 %w_cost, 0;
	mov.u32 %w_cost1, 0;
	mov.u32 %w_e, 0;
L_PREFIX:
	mul.wide.u32 %q_e4, %w_e, 4;
	add.u64 %q_a, %q_cnt, %q_e4;
	ld.shared.u32 %w_c, [%q_a];
	add.u64 %q_a, %q_off, %q_e4;
	st.shared.u32 [%q_a], %w_acc;
	add.u64 %q_a, %q_route, %q_e4;
	st.global.u32 [%q_a], %w_c;
	st.global.u32 [%q_a + 128], %w_acc;
	setp.eq.u32 %p_empty, %w_c, 0;
	@%p_empty bra L_PREFIX_NEXT;
#if SLICES



	setp.le.u32 %p_one, %w_c, ${NT_FULL};
	@%p_one bra L_ENTRY;
	add.u32 %w_x, %w_c, ${NT_FULL - 1};
	div.u32 %w_x, %w_x, ${NT_FULL};
	sub.u32 %w_x, %w_x, 1;
	setp.gt.u32 %p_one, %w_x, %w_spare;
	@%p_one bra L_ENTRY;
	sub.u32 %w_spare, %w_spare, %w_x;
	mov.u32 %w_left, %w_c;
	mov.u32 %w_sb, %w_acc;
	mul.lo.u32 %w_sl, %w_e, %w_m;
L_SLICE:
	min.u32 %w_sn, %w_left, ${NT_FULL};
	mul.wide.u32 %q_n4, %w_nt, 4;
	add.u64 %q_a, %q_route, %q_n4;
	st.global.u32 [%q_a + 264], %w_e;
	st.global.u32 [%q_a + 656], %w_sn;
	st.global.u32 [%q_a + 784], %w_sb;
	st.global.u32 [%q_a + 912], %w_sl;
	add.u32 %w_ng, %w_sn, 7;
	shr.u32 %w_ng, %w_ng, 3;
#call accumulate_sweep_cost()
	st.global.u32 [%q_a + 392], %w_cost;
	st.global.u32 [%q_a + 520], %w_cost1;
	add.u32 %w_nt, %w_nt, 1;
	sub.u32 %w_left, %w_left, %w_sn;
	add.u32 %w_sb, %w_sb, %w_sn;
	add.u32 %w_sl, %w_sl, %w_sn;
	setp.ne.u32 %p_more, %w_left, 0;
	@%p_more bra L_SLICE;
	bra L_PREFIX_NEXT;
L_ENTRY:
#end
	mul.wide.u32 %q_n4, %w_nt, 4;
	add.u64 %q_a, %q_route, %q_n4;
	st.global.u32 [%q_a + 264], %w_e;
#if ENTRIES

	st.global.u32 [%q_a + 656], %w_c;
	st.global.u32 [%q_a + 784], %w_acc;
	mul.lo.u32 %w_sl, %w_e, %w_m;
	st.global.u32 [%q_a + 912], %w_sl;
#end



	add.u32 %w_ng, %w_c, 7;
	shr.u32 %w_ng, %w_ng, 3;
	setp.gt.u32 %p_hot, %w_c, ${NT_FULL};
	@%p_hot bra L_HOT;
#call accumulate_sweep_cost()
	bra L_COSTED;
L_HOT:
#if OVERFLOW

	div.u32 %w_full, %w_c, ${NT_FULL};
	mad.lo.u32 %w_cost, %w_full, ${COLD[-1][1]}, %w_cost;
	mul.lo.u32 %w_rem, %w_full, ${NT_FULL};
	sub.u32 %w_rem, %w_c, %w_rem;
	setp.eq.u32 %p_norem, %w_rem, 0;
	@%p_norem bra L_COSTED;
	add.u32 %w_ng, %w_rem, 7;
	shr.u32 %w_ng, %w_ng, 3;
#call accumulate_sweep_cost()
#end
L_COSTED:
	st.global.u32 [%q_a + 392], %w_cost;
	st.global.u32 [%q_a + 520], %w_cost1;
	add.u32 %w_nt, %w_nt, 1;
L_PREFIX_NEXT:
	add.u32 %w_acc, %w_acc, %w_c;
	add.u32 %w_e, %w_e, 1;
	setp.lt.u32 %p_more, %w_e, ${LOCAL};
	@%p_more bra L_PREFIX;
	st.global.u32 [%q_route + 256], %w_acc;
	st.global.u32 [%q_route + 260], %w_nt;
L_PREFIXED:
	bar.sync 0;


	mov.u32 %w_i, %w_tid;
L_INV:
	setp.ge.u32 %p_done, %w_i, %w_n;
	@%p_done bra L_END;
	mul.wide.u32 %q_i4, %w_i, 4;
	add.u64 %q_ia, %q_inv, %q_i4;
	ld.global.u32 %w_v, [%q_ia];
	setp.eq.u32 %p_far, %w_v, 0xffffffff;
	@%p_far bra L_INV_NEXT;
	shr.u32 %w_e, %w_v, 16;
	and.b32 %w_pos, %w_v, 0xffff;
	mul.wide.u32 %q_e4, %w_e, 4;
	add.u64 %q_a, %q_off, %q_e4;
	ld.shared.u32 %w_o, [%q_a];
	add.u32 %w_o, %w_o, %w_pos;
	st.global.u32 [%q_ia], %w_o;
L_INV_NEXT:
	add.u32 %w_i, %w_i, %w_nth;
	bra L_INV;
L_END:
	ret;
}



.shared .align 4 .b8 g_part[72];
.visible .entry moe_gather(.param .u64 p_x, .param .u64 p_route, .param .u64 p_list, .param .u64 p_xg, .param .u32 p_m, .param .u64 p_norm)
{
#if RELEASE

	griddepcontrol.launch_dependents;
#end
	ld.param.u64 %q_x, [p_x];
	ld.param.u64 %q_route, [p_route];
	ld.param.u64 %q_list, [p_list];
	ld.param.u64 %q_xg, [p_xg];
	ld.param.u32 %w_m, [p_m];
	mov.u32 %w_pair, %ctaid.x;
	mov.u32 %w_tid, %tid.x;
	ld.global.u32 %w_pairs, [%q_route + 256];
	setp.ge.u32 %p_none, %w_pair, %w_pairs;
	@%p_none bra L_END;

	mov.u32 %w_e, 0;
	mov.u32 %w_k, 1;
L_FIND:
	mul.wide.u32 %q_k4, %w_k, 4;
	add.u64 %q_a, %q_route, %q_k4;
	ld.global.u32 %w_o, [%q_a + 128];
	setp.le.u32 %p_in, %w_o, %w_pair;
	@%p_in mov.u32 %w_e, %w_k;
	add.u32 %w_k, %w_k, 1;
	setp.lt.u32 %p_more, %w_k, ${LOCAL};
	@%p_more bra L_FIND;
	mul.wide.u32 %q_e4, %w_e, 4;
	add.u64 %q_a, %q_route, %q_e4;
	ld.global.u32 %w_o, [%q_a + 128];
	sub.u32 %w_pos, %w_pair, %w_o;
	mad.lo.u32 %w_slot, %w_e, %w_m, %w_pos;
	mul.wide.u32 %q_s4, %w_slot, 4;
	add.u64 %q_a, %q_list, %q_s4;
	ld.global.u32 %w_r, [%q_a];
	shr.u32 %w_tok, %w_r, 3;
	mul.wide.u32 %q_src, %w_tok, ${WIDTH * 2};
	add.u64 %q_src, %q_src, %q_x;
	mul.wide.u32 %q_dst, %w_pair, ${WIDTH * 2};
	add.u64 %q_dst, %q_dst, %q_xg;
	mul.wide.u32 %q_t16, %w_tid, 16;
	add.u64 %q_src, %q_src, %q_t16;
	add.u64 %q_dst, %q_dst, %q_t16;
	ld.global.v4.u32 {%w_a, %w_b, %w_c, %w_d}, [%q_src];
#if NORM

	ld.param.u64 %q_norm, [p_norm];
	mul.wide.u32 %q_t32, %w_tid, 32;
	add.u64 %q_norm, %q_norm, %q_t32;
	ld.global.v4.f32 {%f_n0, %f_n1, %f_n2, %f_n3}, [%q_norm];
	ld.global.v4.f32 {%f_n4, %f_n5, %f_n6, %f_n7}, [%q_norm + 16];

#for i in range(8)
	cvt.rn.bf16.f32 %h_n, %f_n${i};
	cvt.f32.bf16 %f_n${i}, %h_n;
#end
"""
    + rt.ROW_SUM_SQUARES
    + r"""#call warp_sum_squares()

	mov.u64 %q_part, g_part;
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	setp.eq.u32 %p_l0, %w_lane, 0;
	mul.wide.u32 %q_w4, %w_warp, 4;
	add.u64 %q_pa, %q_part, %q_w4;
	@%p_l0 st.shared.f32 [%q_pa], %f_ss;
	bar.sync 0;
	setp.ne.u32 %p_w0, %w_warp, 0;
	@%p_w0 bra L_SUMMED;
	mov.f32 %f_ss, 0f00000000;
	setp.lt.u32 %p_has, %w_lane, 16;
	mul.wide.u32 %q_w4, %w_lane, 4;
	add.u64 %q_pa, %q_part, %q_w4;
	@%p_has ld.shared.f32 %f_ss, [%q_pa];
#call warp_sum_squares()
	@%p_l0 st.shared.f32 [%q_part + 64], %f_ss;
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
	st.global.v4.u32 [%q_dst], {%w_a, %w_b, %w_c, %w_d};
L_END:
	ret;
}
"""
)
GEMM = r"""





















.extern .shared .align 16 .b8 smem[];



#if MODE == 1 and NGK == 1 and not DIRECT


#end
#def decode(q)
#if MODE == 1 and NGK == 1 and not DIRECT
	shf.l.wrap.b32 %w_c2, ${q}, ${q}, 6;
	and.b32 %w_c2, %w_c2, 0x001B001B;
	mul.lo.u32 %w_c2, %w_c2, 0x1084;
	and.b32 %w_a3, %w_c2, 0x81C081C0;
	shl.b32 %w_m1, ${q}, 6;
	and.b32 %w_a2, %w_m1, 0x81C081C0;
	shl.b32 %w_m0, ${q}, 3;
	and.b32 %w_a1, %w_m0, 0x81C081C0;
	and.b32 %w_a0, ${q}, 0x81C081C0;
#else
	and.b32 %w_a0, ${q}, 0x81C081C0;
	shl.b32 %w_m0, ${q}, 3;
	and.b32 %w_a1, %w_m0, 0x81C081C0;
	shl.b32 %w_m1, ${q}, 6;
	and.b32 %w_a2, %w_m1, 0x81C081C0;
	shf.l.wrap.b32 %w_c2, ${q}, ${q}, 6;
	and.b32 %w_c2, %w_c2, 0x001B001B;
	mul.lo.u32 %w_c2, %w_c2, 0x1084;
	and.b32 %w_a3, %w_c2, 0x81C081C0;
#end
	mul.bf16x2 %w_a0, %w_a0, %w_s0;
	mul.bf16x2 %w_a1, %w_a1, %w_s1;
	mul.bf16x2 %w_a2, %w_a2, %w_s0;
	mul.bf16x2 %w_a3, %w_a3, %w_s1;
#end
#def load_block(S, codes, scales, at, pred)
#for d in range(LD)
	${pred}ld.global.v4.u32 {%w_q${S}${d}_0, %w_q${S}${d}_1, %w_q${S}${d}_2, %w_q${S}${d}_3}, [${codes} + ${(at + d) * 512}];
	${pred}ld.global.u16 %w_sw${S}${d}, [${scales} + ${(at + d) * 64}];
#end
#end
#def run_block(S, NG, at)
#set stride = 2 * KCS[NG] + 16
#for d in range(LD)

	bfe.u32 %w_sc0, %w_sw${S}${d}, 0, 8;
	bfe.u32 %w_sc1, %w_sw${S}${d}, 8, 8;
	mad.lo.u32 %w_s0, %w_sc0, 0x00100010, 0x75007500;
	mad.lo.u32 %w_s1, %w_sc1, 0x00100010, 0x75007500;
#for half in range(2)

#for G in range(NG)
	ld.shared.v4.u32 {%w_x0_${G}_0, %w_x0_${G}_1, %w_x1_${G}_0, %w_x1_${G}_1}, [%q_xp + ${G * 8 * stride + (at + d) * 128 + half * 16}];
#end
#for jj in range(2)
#set word = "%w_q" + S + str(d) + "_" + str(2 * half + jj)
#set afrag = "{%w_a0, %w_a1, %w_a2, %w_a3}"
#call decode(word)
#for G in range(NG)
	mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f_c${G}_0, %f_c${G}_1, %f_c${G}_2, %f_c${G}_3}, ${afrag}, {%w_x${jj}_${G}_0, %w_x${jj}_${G}_1}, {%f_c${G}_0, %f_c${G}_1, %f_c${G}_2, %f_c${G}_3};
#end
#end
#end
#end
#end
#def sweep(NG)
#set kc = KCS[NG]
#set stride = 2 * kc + 16
#set pieces = kc // 8

#for G in range(NG)
#for e in range(4)
	mov.f32 %f_c${G}_${e}, 0f00000000;
#end
#end
	mov.u64 %q_cp, %q_cp0;
	mov.u64 %q_sp, %q_sp0;
#call load_block("A", "%q_cp", "%q_sp", 0, "@%p_ldA ")


	setp.ne.u32 %p_wd, %w_waited, 0;
	@%p_wd bra L_WAITED${NG};
	griddepcontrol.wait;
	mov.u32 %w_waited, 1;
L_WAITED${NG}:
	mul.wide.u32 %q_xb, %w_g, ${stride};
	add.u64 %q_xb, %q_xb, %q_sm;
	add.u64 %q_xb, %q_xb, %q_t32;
	add.u64 %q_xb, %q_xb, %q_g0x;
	mov.u32 %w_left, %w_rounds;
#if DIRECT


	mov.u64 %q_xsrc, %q_x;
	add.u32 %w_li, %w_em, %w_done;
	mul.wide.u32 %q_lrow, %w_li, 4;
	add.u64 %q_lrow, %q_lrow, %q_list;
#else
	mul.wide.u32 %q_xsrc, %w_first, ${WIDTH * 2};
	add.u64 %q_xsrc, %q_xsrc, %q_x;
#end
	mul.lo.u32 %w_total, %w_cn, ${pieces};

	setp.eq.u32 %p_same, %w_first, %w_sfirst;
	setp.eq.u32 %p_same2, %w_cn, %w_scn;
	and.pred %p_same, %p_same, %p_same2;
	@%p_same bra L_STB${NG};
	bar.sync 0;

	mov.u32 %w_f, %w_tid;
L_ST${NG}:
	setp.ge.u32 %p_std, %w_f, %w_total;
	@%p_std bra L_STD${NG};
	shr.u32 %w_row, %w_f, ${pieces.bit_length() - 1};
	and.b32 %w_pc, %w_f, ${pieces - 1};
#if DIRECT
	mul.wide.u32 %q_s, %w_row, 4;
	add.u64 %q_s, %q_s, %q_lrow;
	ld.global.u32 %w_ri, [%q_s];
	shr.u32 %w_ri, %w_ri, 3;
	mul.wide.u32 %q_s, %w_ri, ${WIDTH * 2};
#else
	mul.wide.u32 %q_s, %w_row, ${WIDTH * 2};
#end
	mul.wide.u32 %q_pc, %w_pc, 16;
	add.u64 %q_s, %q_s, %q_pc;
	add.u64 %q_s, %q_s, %q_xsrc;
	mul.wide.u32 %q_d, %w_row, ${stride};
	add.u64 %q_d, %q_d, %q_pc;
	add.u64 %q_d, %q_d, %q_sm;
	cp.async.cg.shared.global [%q_d], [%q_s], 16;
	add.u32 %w_f, %w_f, %w_nth;
	bra L_ST${NG};
L_STD${NG}:
	cp.async.commit_group;
	cp.async.wait_group 0;
	mov.u32 %w_sfirst, %w_first;
	mov.u32 %w_scn, %w_cn;
	bar.sync 0;
L_STB${NG}:
	@!%p_act bra L_CHD${NG};
	mov.u64 %q_xp, %q_xb;
	mov.u32 %w_blk, %w_rounds;
L_BLK${NG}:
#call load_block("B", "%q_cp", "%q_sp", LD, "")
#call run_block("A", NG, 0)
	sub.u32 %w_left, %w_left, 1;
	setp.ne.u32 %p_ahead, %w_left, 0;


	add.u64 %q_la, %q_cp, ${2 * LD * 512};
	add.u64 %q_ls, %q_sp, ${2 * LD * 64};
	selp.u64 %q_la, %q_la, %q_ncp, %p_ahead;
	selp.u64 %q_ls, %q_ls, %q_nsp, %p_ahead;
	or.pred %p_ld, %p_ahead, %p_pre;
#call load_block("A", "%q_la", "%q_ls", 0, "@%p_ld ")
#call run_block("B", NG, LD)
	add.u64 %q_cp, %q_cp, ${2 * LD * 512};
	add.u64 %q_sp, %q_sp, ${2 * LD * 64};
	add.u64 %q_xp, %q_xp, ${2 * LD * 128};
	sub.u32 %w_blk, %w_blk, 1;
	setp.ne.u32 %p_more, %w_blk, 0;
	@%p_more bra L_BLK${NG};

	@%p_whole bra L_CHD${NG};
#for G in range(NG)
	st.shared.v4.f32 [%q_red + ${G * 512}], {%f_c${G}_0, %f_c${G}_1, %f_c${G}_2, %f_c${G}_3};
#end
L_CHD${NG}:
	@%p_whole bra L_NOBAR${NG};
	bar.sync 0;
L_NOBAR${NG}:
	@!%p_lead bra L_SWEPT;
	@%p_whole bra L_SUMMED${NG};
	mov.u32 %w_kp, 1;
L_SUM${NG}:
	mul.wide.u32 %q_kp, %w_kp, ${NGK * 512};
	add.u64 %q_kp, %q_kp, %q_red;
#for G in range(NG)
	ld.shared.v4.f32 {%f_p0, %f_p1, %f_p2, %f_p3}, [%q_kp + ${G * 512}];
#for e in range(4)
	add.f32 %f_c${G}_${e}, %f_c${G}_${e}, %f_p${e};
#end
#end
	add.u32 %w_kp, %w_kp, 1;
	setp.lt.u32 %p_kpm, %w_kp, %w_wk;
	@%p_kpm bra L_SUM${NG};
L_SUMMED${NG}:
#for G in range(NG)

	add.u32 %w_tk, %w_t2, ${8 * G};
	setp.lt.u32 %p_e, %w_tk, %w_cn;
	add.u32 %w_tk1, %w_tk, 1;
	setp.lt.u32 %p_o, %w_tk1, %w_cn;
	add.u32 %w_pair, %w_first, %w_tk;
	mul.wide.u32 %q_op, %w_pair, ${WIDTH * 2};
	add.u64 %q_op, %q_op, %q_orow;
#if MODE == 1


#for e in range(2)
#for src, dst in ((e, "%f_g"), (e + 2, "%f_up"))
	cvt.rn.bf16.f32 %h_o, %f_c${G}_${src};
	cvt.f32.bf16 ${dst}, %h_o;
	mul.rn.f32 ${dst}, ${dst}, %f_gs;
	cvt.rn.bf16.f32 %h_o, ${dst};
	cvt.f32.bf16 ${dst}, %h_o;
#end
	mul.ftz.f32 %f_x, %f_g, 0fBFB8AA3B;
	ex2.approx.ftz.f32 %f_x, %f_x;
	add.ftz.f32 %f_x, %f_x, 0f3F800000;
	div.approx.ftz.f32 %f_g, %f_g, %f_x;
	mul.ftz.f32 %f_g, %f_g, %f_up;
	cvt.rn.bf16.f32 %h_o, %f_g;
	${"@%p_o " if e else "@%p_e "}st.global.u16 [%q_op + ${e * WIDTH * 2}], %h_o;
#end
#else


	mov.f32 %f_ss0, 0f00000000;
	mov.f32 %f_ss1, 0f00000000;
#for e in range(4)
	cvt.rn.bf16.f32 %h_o, %f_c${G}_${e};
	cvt.f32.bf16 %f_z, %h_o;
	mul.rn.f32 %f_z, %f_z, %f_gs;
	cvt.rn.bf16.f32 %h_o, %f_z;
	${"@%p_o " if e & 1 else "@%p_e "}st.global.u16 [%q_op + ${(e & 1) * WIDTH * 2 + (e >> 1) * 16}], %h_o;
	cvt.f32.bf16 %f_z, %h_o;
#if WFIRST
	mul.rn.f32 %f_z, %f_z, ${"%f_wb" if e >> 1 else "%f_wa"};
#end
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

	mad.lo.u32 %w_si, %w_pair, ${TILES}, %w_mytile;
	mul.wide.u32 %q_ss, %w_si, 4;
	add.u64 %q_ss, %q_ss, %q_ssq;
	and.pred %p_se, %p_e, %p_g0;
	and.pred %p_so, %p_o, %p_g0;
	@%p_se st.global.f32 [%q_ss], %f_ss0;
	@%p_so st.global.f32 [%q_ss + ${TILES * 4}], %f_ss1;
#end
#end
	bra L_SWEPT;
#end
.visible .entry moe_gemm${MODE}(.param .u64 p_codes, .param .u64 p_scales, .param .u64 p_gs, .param .u64 p_x, .param .u64 p_route, .param .u64 p_out, .param .u64 p_ssq, .param .u64 p_norm, .param .u64 p_list, .param .u32 p_m)
{
#if DIRECT
	ld.param.u64 %q_list, [p_list];
	ld.param.u32 %w_m, [p_m];
#end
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
#if WAITFIRST


	griddepcontrol.wait;
	griddepcontrol.launch_dependents;
	mov.u32 %w_waited, 1;
#else


	griddepcontrol.launch_dependents;
	mov.u32 %w_waited, 0;
#end
	mov.u32 %w_tid, %tid.x;
	mov.u32 %w_nth, %ntid.x;
	and.b32 %w_lane, %w_tid, 31;
	shr.u32 %w_warp, %w_tid, 5;
	shr.u32 %w_g, %w_lane, 2;
	and.b32 %w_t, %w_lane, 3;
	shl.b32 %w_t2, %w_t, 1;
	setp.eq.u32 %p_g0, %w_g, 0;
	shr.u32 %w_wpb, %w_nth, 5;
	mul.wide.u32 %q_lane16, %w_lane, 16;
	mul.wide.u32 %q_lane2, %w_lane, 2;
	mul.wide.u32 %q_t32, %w_t, 32;
	mov.u64 %q_sm, smem;

	mul.wide.u32 %q_red, %w_warp, ${NGK * 512};
	add.u64 %q_red, %q_red, %q_lane16;
	add.u64 %q_red, %q_red, %q_sm;
	add.u64 %q_red, %q_red, ${XBYTES};
	mov.u32 %w_pre, 0;
	mov.u32 %w_sfirst, 0xffffffff;
	mov.u32 %w_scn, 0xffffffff;
	mov.u32 %w_only, 0;




	ld.global.u32 %w_live, [%q_route + 260];
	mul.wide.u32 %q_tmp, %w_lane, 4;
	add.u64 %q_tmp, %q_tmp, %q_route;
	ld.global.u32 %w_cum, [%q_tmp + ${COST_OFF}];
	setp.lt.u32 %p_has, %w_lane, %w_live;
	@!%p_has mov.u32 %w_cum, 0x7fffffff;
	setp.eq.u32 %p_idle, %w_live, 0;
	@%p_idle bra L_END;
	sub.u32 %w_lastx, %w_live, 1;
	shfl.sync.idx.b32 %w_ctot, %w_cum, %w_lastx, 31, 0xffffffff;

	setp.eq.u32 %p_idle, %w_ctot, 0;
	@%p_idle bra L_END;
	mul.wide.u32 %q_span, %w_ctot, ${TILES + GAPT};
	mov.u32 %w_cta, %ctaid.x;
	mov.u32 %w_ncta, %nctaid.x;
	cvt.u64.u32 %q_cta, %w_cta;
	cvt.u64.u32 %q_ncta, %w_ncta;
#if ALIGN
	setp.gt.u32 %p_spread, %w_live, ${ALIGN};
	@%p_spread bra L_SHARE;



	mul.wide.u32 %q_bnd, %w_cum, %w_ncta;
	shr.u32 %w_half, %w_ctot, 1;
	cvt.u64.u32 %q_half, %w_half;
	add.u64 %q_bnd, %q_bnd, %q_half;
	cvt.u64.u32 %q_ctot, %w_ctot;
	div.u64 %q_bnd, %q_bnd, %q_ctot;
	cvt.u32.u64 %w_bnd, %q_bnd;



	shfl.sync.up.b32 %w_bprev, %w_bnd, 1, 0, 0xffffffff;
	shfl.sync.up.b32 %w_cprv, %w_cum, 1, 0, 0xffffffff;
	setp.eq.u32 %p_l0, %w_lane, 0;
	@%p_l0 mov.u32 %w_bprev, 0;
	@%p_l0 mov.u32 %w_cprv, 0;
	setp.gt.u32 %p_pos, %w_cum, %w_cprv;
	setp.eq.u32 %p_zero, %w_bnd, %w_bprev;
	and.pred %p_bad, %p_pos, %p_zero;
	and.pred %p_bad, %p_bad, %p_has;
	vote.sync.any.pred %p_anybad, %p_bad, 0xffffffff;
	@%p_anybad bra L_SHARE;
	setp.le.u32 %p_before, %w_bnd, %w_cta;
	and.pred %p_before, %p_before, %p_has;
	vote.sync.ballot.b32 %w_bal, %p_before, 0xffffffff;
	popc.b32 %w_er, %w_bal;
	setp.ge.u32 %p_idle, %w_er, %w_live;
	@%p_idle bra L_END;
	setp.eq.u32 %p_first, %w_er, 0;
	sub.u32 %w_prev, %w_er, 1;
	@%p_first mov.u32 %w_prev, 0;
	shfl.sync.idx.b32 %w_b0, %w_bnd, %w_prev, 31, 0xffffffff;
	@%p_first mov.u32 %w_b0, 0;
	shfl.sync.idx.b32 %w_b1, %w_bnd, %w_er, 31, 0xffffffff;
	sub.u32 %w_nb, %w_b1, %w_b0;
	sub.u32 %w_j, %w_cta, %w_b0;
	mul.lo.u32 %w_tile, %w_j, ${TILES};
	div.u32 %w_tile, %w_tile, %w_nb;
	add.u32 %w_j, %w_j, 1;
	mul.lo.u32 %w_tend, %w_j, ${TILES};
	div.u32 %w_tend, %w_tend, %w_nb;
	mov.u32 %w_only, 1;
	bra L_DATA;
L_SHARE:
#end
	mul.lo.u64 %q_lo, %q_span, %q_cta;
	div.u64 %q_lo, %q_lo, %q_ncta;
	add.u64 %q_hi, %q_cta, 1;
	mul.lo.u64 %q_hi, %q_hi, %q_span;
	div.u64 %q_hi, %q_hi, %q_ncta;

	mul.wide.u32 %q_end, %w_cum, ${TILES + GAPT};
	setp.le.u64 %p_before, %q_end, %q_lo;
	and.pred %p_before, %p_before, %p_has;
	vote.sync.ballot.b32 %w_bal, %p_before, 0xffffffff;
	popc.b32 %w_er, %w_bal;
	setp.ge.u32 %p_idle, %w_er, %w_live;
	@%p_idle bra L_END;
	mov.u32 %w_fresh, 1;
L_EXPERT:

	setp.eq.u32 %p_first, %w_er, 0;
	sub.u32 %w_prev, %w_er, 1;
	@%p_first mov.u32 %w_prev, 0;
	shfl.sync.idx.b32 %w_cprev, %w_cum, %w_prev, 31, 0xffffffff;
	@%p_first mov.u32 %w_cprev, 0;
	shfl.sync.idx.b32 %w_cthis, %w_cum, %w_er, 31, 0xffffffff;
	sub.u32 %w_cost, %w_cthis, %w_cprev;

	setp.eq.u32 %p_skip, %w_cost, 0;
	@%p_skip bra L_SKIP;
	mul.wide.u32 %q_estart, %w_cprev, ${TILES + GAPT};
	cvt.u64.u32 %q_cost, %w_cost;


	mov.u32 %w_tile, 0;
	setp.eq.u32 %p_fresh, %w_fresh, 0;
	@%p_fresh bra L_PLACED;
	sub.u64 %q_tmp, %q_lo, %q_estart;
	add.u64 %q_tmp, %q_tmp, %q_cost;
	sub.u64 %q_tmp, %q_tmp, 1;
	div.u64 %q_tmp, %q_tmp, %q_cost;
	cvt.u32.u64 %w_tile, %q_tmp;
L_PLACED:
	mov.u32 %w_fresh, 0;
	sub.u64 %q_tmp, %q_hi, %q_estart;
	add.u64 %q_tmp, %q_tmp, %q_cost;
	sub.u64 %q_tmp, %q_tmp, 1;
	div.u64 %q_tmp, %q_tmp, %q_cost;
	min.u64 %q_tmp, %q_tmp, ${TILES};
	cvt.u32.u64 %w_tend, %q_tmp;
L_DATA:
	mul.wide.u32 %q_tmp, %w_er, 4;
	add.u64 %q_tmp, %q_tmp, %q_route;
	ld.global.u32 %w_e, [%q_tmp + 264];
#if ENTRIES

	ld.global.u32 %w_n, [%q_tmp + 656];
	ld.global.u32 %w_base, [%q_tmp + 784];
#if DIRECT
	ld.global.u32 %w_em, [%q_tmp + 912];
#end
	mul.wide.u32 %q_tmp, %w_e, 4;
	add.u64 %q_tmp, %q_tmp, %q_gs;
	ld.global.f32 %f_gs, [%q_tmp];
#else
	mul.wide.u32 %q_tmp, %w_e, 4;
	add.u64 %q_ea, %q_tmp, %q_route;
	ld.global.u32 %w_n, [%q_ea];
	ld.global.u32 %w_base, [%q_ea + 128];
	add.u64 %q_tmp, %q_tmp, %q_gs;
	ld.global.f32 %f_gs, [%q_tmp];
#if DIRECT
	mul.lo.u32 %w_em, %w_e, %w_m;
#end
#end
L_PASS:


	setp.ge.u32 %p_done, %w_tile, %w_tend;
	@%p_done bra L_NEXT_EXPERT;
	sub.u32 %w_rem, %w_tend, %w_tile;
	mov.u32 %w_lwk, 0;
	setp.gt.u32 %p_wide, %w_n, ${NT_FULL};
	@%p_wide bra L_SPLIT;
	div.u32 %w_q, %w_wpb, %w_rem;
#for lw in [l for l in (1, 2, 3) if (GROUPS >> l) >= 2 * LD]
	setp.ge.u32 %p_q, %w_q, ${1 << lw};
	@%p_q mov.u32 %w_lwk, ${lw};
#end
L_SPLIT:
	setp.eq.u32 %p_whole, %w_lwk, 0;
	mov.u32 %w_wk, 1;
	shl.b32 %w_wk, %w_wk, %w_lwk;
	shr.u32 %w_slot, %w_warp, %w_lwk;
	sub.u32 %w_kmask, %w_wk, 1;
	and.b32 %w_kpart, %w_warp, %w_kmask;
	shr.u32 %w_ptiles, %w_wpb, %w_lwk;
	min.u32 %w_ptiles, %w_ptiles, %w_rem;
	setp.lt.u32 %p_act, %w_slot, %w_ptiles;
	setp.eq.u32 %p_k0, %w_kpart, 0;
	and.pred %p_lead, %p_act, %p_k0;
	add.u32 %w_mytile, %w_tile, %w_slot;

	mov.u32 %w_gw, ${GROUPS};
	shr.u32 %w_gw, %w_gw, %w_lwk;
	mul.lo.u32 %w_g0, %w_kpart, %w_gw;
	shr.u32 %w_rounds, %w_gw, ${(2 * LD).bit_length() - 1};
	mul.wide.u32 %q_g0x, %w_g0, 128;
	mad.lo.u32 %w_rec, %w_e, ${TILES}, %w_mytile;
	mul.wide.u32 %q_cp0, %w_rec, ${GROUPS * 512};
	add.u64 %q_cp0, %q_cp0, %q_codes;
	add.u64 %q_cp0, %q_cp0, %q_lane16;
	mul.wide.u32 %q_tmp, %w_g0, 512;
	add.u64 %q_cp0, %q_cp0, %q_tmp;
	mul.wide.u32 %q_sp0, %w_rec, ${GROUPS * 64};
	add.u64 %q_sp0, %q_sp0, %q_scales;
	add.u64 %q_sp0, %q_sp0, %q_lane2;
	mul.wide.u32 %q_tmp, %w_g0, 64;
	add.u64 %q_sp0, %q_sp0, %q_tmp;

#if MODE == 1
	shl.b32 %w_col, %w_mytile, 3;
#else
	shl.b32 %w_col, %w_mytile, 4;
#end
	add.u32 %w_col, %w_col, %w_g;
	mul.wide.u32 %q_orow, %w_col, 2;
	add.u64 %q_orow, %q_orow, %q_out;
#if MODE == 2
	mul.wide.u32 %q_tmp, %w_col, 4;
	add.u64 %q_tmp, %q_tmp, %q_norm;
	mov.f32 %f_wa, 0f00000000;
	mov.f32 %f_wb, 0f00000000;
	@%p_lead ld.global.f32 %f_wa, [%q_tmp];
	@%p_lead ld.global.f32 %f_wb, [%q_tmp + 32];
#end

	shl.b32 %w_two, %w_wpb, 1;
	setp.ge.u32 %p_np, %w_rem, %w_two;
	mul.wide.u32 %q_pcp, %w_wpb, ${GROUPS * 512};
	mul.wide.u32 %q_psp, %w_wpb, ${GROUPS * 64};
	add.u64 %q_pcp, %q_pcp, %q_cp0;
	add.u64 %q_psp, %q_psp, %q_sp0;

	mov.u32 %w_done, 0;
L_SWEEP:
	sub.u32 %w_cn, %w_n, %w_done;
	min.u32 %w_cn, %w_cn, ${8 * NGS[-1]};
	add.u32 %w_first, %w_base, %w_done;

	setp.eq.u32 %p_ldA, %w_pre, 0;
	and.pred %p_ldA, %p_ldA, %p_act;


	add.u32 %w_dn, %w_done, ${8 * NGS[-1]};
	setp.lt.u32 %p_resweep, %w_dn, %w_n;
	or.pred %p_pre, %p_resweep, %p_np;
	and.pred %p_pre, %p_pre, %p_act;
	selp.u64 %q_ncp, %q_cp0, %q_pcp, %p_resweep;
	selp.u64 %q_nsp, %q_sp0, %q_psp, %p_resweep;
	selp.u32 %w_pre, 1, 0, %p_pre;
#for NG in NGS[:-1]
	setp.le.u32 %p_v, %w_cn, ${8 * NG};
	@%p_v bra L_V${NG};
#end
	bra L_V${NGS[-1]};
#for NG in NGS
L_V${NG}:
#call sweep(NG)
#end
L_SWEPT:
	add.u32 %w_done, %w_done, ${8 * NGS[-1]};
	setp.lt.u32 %p_chunks, %w_done, %w_n;
	@%p_chunks bra L_SWEEP;
	add.u32 %w_tile, %w_tile, %w_ptiles;
	bra L_PASS;
L_NEXT_EXPERT:

	setp.ne.u32 %p_cut, %w_only, 0;
	@%p_cut bra L_END;
	setp.lt.u32 %p_cut, %w_tend, ${TILES};
	@%p_cut bra L_END;
L_SKIP:
	add.u32 %w_er, %w_er, 1;
	setp.ge.u32 %p_none, %w_er, %w_live;
	@%p_none bra L_END;
	mul.wide.u32 %q_tmp, %w_cthis, ${TILES + GAPT};
	setp.ge.u64 %p_none, %q_tmp, %q_hi;
	@%p_none bra L_END;
	bra L_EXPERT;
L_END:


	setp.ne.u32 %p_wd, %w_waited, 0;
	@%p_wd bra L_RET;
	griddepcontrol.wait;
L_RET:
	ret;
}
"""
COMBINE = r"""






.visible .entry moe_combine(.param .u64 p_y, .param .u64 p_ssq, .param .u64 p_inv, .param .u64 p_wts, .param .u64 p_out, .param .u64 p_norm)
{
	griddepcontrol.wait;
	ld.param.u64 %q_y, [p_y];
	ld.param.u64 %q_ssq, [p_ssq];
	ld.param.u64 %q_inv, [p_inv];
	ld.param.u64 %q_wts, [p_wts];
	ld.param.u64 %q_out, [p_out];
	mov.u32 %w_tok, %ctaid.x;
	mov.u32 %w_tid, %tid.x;
	and.b32 %w_lane, %w_tid, 31;
	mul.wide.u32 %q_t16, %w_tid, 16;
	mul.wide.u32 %q_l32, %w_lane, 32;
	mul.wide.u32 %q_r, %w_tok, 32;
	add.u64 %q_inv, %q_inv, %q_r;
	add.u64 %q_wts, %q_wts, %q_r;
	ld.global.v4.u32 {%w_p0, %w_p1, %w_p2, %w_p3}, [%q_inv];
	ld.global.v4.u32 {%w_p4, %w_p5, %w_p6, %w_p7}, [%q_inv + 16];
	ld.global.v4.f32 {%f_w0, %f_w1, %f_w2, %f_w3}, [%q_wts];
	ld.global.v4.f32 {%f_w4, %f_w5, %f_w6, %f_w7}, [%q_wts + 16];


	ld.param.u64 %q_norm, [p_norm];
	mul.wide.u32 %q_t32, %w_tid, 32;
	add.u64 %q_norm, %q_norm, %q_t32;
	ld.global.v4.f32 {%f_n0, %f_n1, %f_n2, %f_n3}, [%q_norm];
	ld.global.v4.f32 {%f_n4, %f_n5, %f_n6, %f_n7}, [%q_norm + 16];
#for i in range(8)
	mov.f32 %f_o${i}, 0f00000000;
#end
#for batch in range(0, 8, BATCH)
#for s in range(batch, batch + BATCH)

	setp.ne.u32 %p_l${s}, %w_p${s}, 0xffffffff;
	mul.wide.u32 %q_sa, %w_p${s}, ${TILES * 4};
	add.u64 %q_sa, %q_sa, %q_ssq;
	add.u64 %q_sa, %q_sa, %q_l32;
	@%p_l${s} ld.global.v4.f32 {%f_a${s}_0, %f_a${s}_1, %f_a${s}_2, %f_a${s}_3}, [%q_sa];
	@%p_l${s} ld.global.v4.f32 {%f_a${s}_4, %f_a${s}_5, %f_a${s}_6, %f_a${s}_7}, [%q_sa + 16];
	mul.wide.u32 %q_ya, %w_p${s}, ${WIDTH * 2};
	add.u64 %q_ya, %q_ya, %q_y;
	add.u64 %q_ya, %q_ya, %q_t16;
	@%p_l${s} ld.global.v4.u32 {%w_y${s}_0, %w_y${s}_1, %w_y${s}_2, %w_y${s}_3}, [%q_ya];
#end
#for s in range(batch, batch + BATCH)
	@!%p_l${s} bra L_SLOT${s};
	add.f32 %f_ss, %f_a${s}_0, %f_a${s}_1;
#for i in range(2, 8)
	add.f32 %f_ss, %f_ss, %f_a${s}_${i};
#end
#for mask in (1, 2, 4, 8, 16)
	shfl.sync.bfly.b32 %w_sh, %f_ss, ${mask}, 31, 0xffffffff;
	mov.b32 %f_sh, %w_sh;
	add.f32 %f_ss, %f_ss, %f_sh;
#end
	mul.f32 %f_ss, %f_ss, ${INV_WIDTH};
	add.f32 %f_ss, %f_ss, ${EPS};
	rsqrt.approx.ftz.f32 %f_ss, %f_ss;
#for i in range(4)
	cvt.u16.u32 %h_lo, %w_y${s}_${i};
	shr.u32 %w_hi, %w_y${s}_${i}, 16;
	cvt.u16.u32 %h_hi, %w_hi;
#for j, half in ((2 * i, "%h_lo"), (2 * i + 1, "%h_hi"))
	cvt.f32.bf16 %f_v, ${half};
#if WFIRST
	mul.rn.f32 %f_v, %f_v, %f_n${j};
	mul.rn.f32 %f_v, %f_v, %f_ss;
#else
	mul.rn.f32 %f_v, %f_v, %f_ss;
	mul.rn.f32 %f_v, %f_v, %f_n${j};
#end
	fma.rn.f32 %f_o${j}, %f_v, %f_w${s}, %f_o${j};
#end
#end
L_SLOT${s}:
#end
#end
#for i in range(4)
	cvt.rn.bf16x2.f32 %w_o${i}, %f_o${2 * i + 1}, %f_o${2 * i};
#end
	mul.wide.u32 %q_oa, %w_tok, ${WIDTH * 2};
	add.u64 %q_oa, %q_oa, %q_out;
	add.u64 %q_oa, %q_oa, %q_t16;
	st.global.v4.u32 [%q_oa], {%w_o0, %w_o1, %w_o2, %w_o3};
	ret;
}
"""


def _float_bits(value: float) -> str:
    return "0f%08X" % (
        int(torch.tensor(value, dtype=torch.float32).view(torch.int32)) & 0xFFFFFFFF
    )


def plan_b(smem_limit: int, groups=B_GROUPS, warps: int = 16) -> dict:
    for ngk in sorted(groups, reverse=True):
        room = smem_limit - warps * ngk * 512
        if 8 * ngk * (2 * WIDTH + 16) <= room:
            break
    else:
        raise RuntimeError("shared memory too small for one token group")
    kcs = {}
    for ng in groups:
        kc = WIDTH
        while 8 * ng * (2 * kc + 16) > room:
            kc //= 2
        kcs[ng] = kc
    ngk = max(ng for ng in groups if kcs[ng] == WIDTH)
    return {"KCS": kcs, "NGK": ngk, "NT_FULL": 8 * ngk}


SERVING_NAMES = {
    "gate_up_proj": "w13",
    "gate_up_proj_weight_scale": "w13_sf",
    "gate_up_proj_weight_scale_2": "w13_gs",
    "down_proj": "w2",
    "down_proj_weight_scale": "w2_sf",
    "down_proj_weight_scale_2": "w2_gs",
}


def packed(weights) -> bool:
    codes = weights.get("codes13", weights.get("w13"))
    return (
        codes is not None
        and codes.dtype == torch.int32
        and codes.dim() == 5
        and tuple(codes.shape[-2:]) == (32, 4)
    )


def prepare(weights, start: int = 0, count: int = LOCAL):
    weights = {SERVING_NAMES.get(name, name): value for name, value in weights.items()}
    device = weights["codes13" if "codes13" in weights else "w13"].device
    state = {
        "sms": rt.sm_count(),
        "start": start,
        "start_tensor": torch.tensor([start], dtype=torch.int32, device=device),
    }
    if packed(weights):
        for name, kit in (
            ("codes13", "w13"),
            ("scales13", "w13_sf"),
            ("codes2", "w2"),
            ("scales2", "w2_sf"),
        ):
            state[name] = weights[name if name in weights else kit]
    else:
        rows13, rows2 = pack.gate_up_rows(WIDTH, device), pack.plain_rows(WIDTH, device)
        state["codes13"], state["scales13"] = moe_pack.pack_layer(
            weights["w13"], weights["w13_sf"], rows13, start, count
        )
        state["codes2"], state["scales2"] = moe_pack.pack_layer(
            weights["w2"], weights["w2_sf"], rows2, start, count
        )
    factor = float(2**pack.SCALE_SHIFT)
    gs13 = (
        weights["w13_gs"] if weights["w13_gs"].dim() == 1 else weights["w13_gs"][:, 0]
    )
    state["gs13"] = (gs13[start : start + count].float() * factor).contiguous()
    state["gs2"] = (
        weights["w2_gs"][start : start + count].float() * factor
    ).contiguous()
    state["gs13_s"] = state["gs13"].to(torch.bfloat16).float()
    state["gs2_s"] = state["gs2"].to(torch.bfloat16).float()
    torch.cuda.synchronize()
    return state


def set_post_norm(
    state,
    one_plus_w: torch.Tensor,
    eps: float = POST_NORM_EPS,
    weight_first: bool = True,
):
    value = one_plus_w.float().contiguous()
    for name, new in (("norm1p", value), ("norm16", value.to(torch.bfloat16).float())):
        if name in state:
            state[name].copy_(new)
        else:
            state[name] = new.clone()
    state["post_norm"] = (float(eps), bool(weight_first))


def workspace(device, tokens: int, gathered: bool = False) -> dict:
    pairs = 8 * tokens
    made = {
        "route": torch.empty(ROUTE_INTS, dtype=torch.int32, device=device),
        "list": torch.empty(LOCAL * tokens, dtype=torch.int32, device=device),
        "inv": torch.empty(8 * tokens, dtype=torch.int32, device=device),
        "act": torch.empty((pairs + 256, WIDTH), dtype=torch.bfloat16, device=device),
        "y": torch.empty((pairs, WIDTH), dtype=torch.bfloat16, device=device),
        "ssq": torch.empty((pairs, 256), dtype=torch.float32, device=device),
        "wts": torch.empty((tokens, 8), dtype=torch.float32, device=device),
    }
    if gathered:
        made["xg"] = torch.empty((pairs, WIDTH), dtype=torch.bfloat16, device=device)
    return made


def serves(tokens: int, local_count: int = LOCAL, width: int = WIDTH) -> bool:
    return local_count == LOCAL and width == WIDTH and 1 <= tokens <= MAX_TOKENS


_BUILT: dict = {}


def _kernels(state, m: int, norm: bool) -> dict:
    eps, weight_first = state["post_norm"]
    sms = state["sms"]
    top = next((g for g in (1, 2, 4, 8) if 8 * g >= m), 8)
    groups = tuple(g for g in B_GROUPS if g <= top)
    limit = rt.device_info()["smem_per_block"]
    plan = plan_b(limit, groups, 16)
    ngs = [g for g in groups if g <= plan["NGK"]]
    overflow = m > plan["NT_FULL"]
    pdl_route = int(m >= PDL_ROUTE_TOKENS) if not norm else 0
    shares = m > ALIGN_MAX_TOKENS
    linked = norm and m <= LINK_MAX_TOKENS
    key = (
        norm,
        tuple(ngs),
        overflow,
        pdl_route,
        shares,
        eps,
        weight_first,
        limit,
        sms,
        linked,
    )
    if key in _BUILT:
        return _BUILT[key]
    ta, tb = pack.table_registers(pack.TABLE_A), pack.table_registers(pack.TABLE_B)
    route = rt.build(
        ROUTE,
        "moe_route",
        LOCAL=LOCAL,
        WIDTH=WIDTH,
        NORM=norm,
        F_INV_WIDTH=_float_bits(1.0 / WIDTH),
        F_NORM_EPS=_float_bits(PRE_NORM_EPS),
        NT_FULL=plan["NT_FULL"],
        COLD=[(g, B_SWEEP_COST[g]) for g in ngs],
        OVERFLOW=overflow,
        ENTRIES=overflow,
        SLICES=overflow,
        TRIGGER=bool(pdl_route),
        RELEASE=linked,
    )
    xbytes = max(8 * g * (2 * plan["KCS"][g] + 16) for g in ngs)
    ngk = max(ngs)
    gemm = {}
    for mode, tiles in ((1, 512), (2, 256)):
        module = rt.build(
            GEMM,
            f"moe_gemm{mode}_c0",
            MODE=mode,
            TILES=tiles,
            GROUPS=64,
            WIDTH=WIDTH,
            LD=4,
            NGS=ngs,
            KCS={g: plan["KCS"][g] for g in ngs},
            NGK=ngk,
            DIRECT=mode == 1 and not norm,
            WAITFIRST=bool(pdl_route) and mode == 1,
            ENTRIES=overflow,
            NT_FULL=plan["NT_FULL"],
            XBYTES=xbytes,
            COST_OFF=392,
            ALIGN=0 if shares else LOCAL,
            GAPT=4 if shares else 0,
            WFIRST=weight_first,
            TA_LO=ta[0],
            TA_HI=ta[1],
            TB_LO=tb[0],
            TB_HI=tb[1],
        )
        kernel = module[f"moe_gemm{mode}"]
        most = min(16, (limit - xbytes) // (ngk * 512))
        wpb = max(
            1,
            min(
                most,
                4 * (512 // kernel.registers),
                rt.device_info()["threads_per_sm"] // 32,
            ),
        )
        gemm[mode] = (kernel, sms, wpb * 32, xbytes + wpb * ngk * 512)
    most = max(entry[3] for entry in gemm.values())
    gemm = {
        mode: (k, grid, threads, most) for mode, (k, grid, threads, _) in gemm.items()
    }
    combine = rt.build(
        COMBINE,
        "moe_combine",
        TILES=256,
        WIDTH=WIDTH,
        BATCH=8,
        INV_WIDTH=_float_bits(1.0 / WIDTH),
        EPS=_float_bits(eps),
        WFIRST=weight_first,
    )
    _BUILT[key] = {
        "route": route["moe_route"],
        "gather": route["moe_gather"],
        "gemm": gemm,
        "combine": combine["moe_combine"],
        "pdl_route": pdl_route,
        "linked": linked,
    }
    return _BUILT[key]


def build(state, token_counts, norm: bool = False):
    for m in token_counts:
        _kernels(state, int(m), norm)


def route(
    state,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    workspace: dict,
    norm: bool,
    local_start: torch.Tensor | None = None,
) -> None:
    m = topk_ids.shape[0]
    if workspace["y"].shape[0] < 8 * m:
        raise ValueError(
            f"the workspace holds {workspace['y'].shape[0] // 8} tokens, the call has {m}"
        )
    _kernels(state, m, norm)["route"].launch(
        (1,),
        (1024,),
        topk_ids,
        workspace["route"],
        workspace["list"],
        workspace["inv"],
        m,
        state["start_tensor"] if local_start is None else local_start,
        topk_weights,
        workspace["wts"],
    )


def experts(
    state,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    workspace: dict,
    local_start: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    pre_norm: torch.Tensor | None = None,
    routed: bool = False,
) -> torch.Tensor:
    m = x.shape[0]
    norm = pre_norm is not None
    if norm and pre_norm.dtype != torch.float32:
        raise TypeError(
            "pre_norm must be float32 [WIDTH] (the kernel reads 4-byte values): pass one_plus_w.float()"
        )
    built = _kernels(state, m, norm)
    buf, gemm, pdl_route = workspace, built["gemm"], built["pdl_route"]
    if buf["y"].shape[0] < 8 * m:
        raise ValueError(
            f"the workspace holds {buf['y'].shape[0] // 8} tokens, the call has {m}"
        )
    if local_start is None:
        local_start = state["start_tensor"]
    if out is None:
        out = torch.empty((m, WIDTH), dtype=torch.bfloat16, device=x.device)
    gs13, gs2, norm16 = state["gs13_s"], state["gs2_s"], state["norm16"]
    under_gather = built["linked"]

    def gemm_launch(mode, source, target, codes, scales, gs):
        kernel, grid, threads, smem = gemm[mode]
        kernel.launch(
            (grid,),
            (threads,),
            codes,
            scales,
            gs,
            source,
            buf["route"],
            target,
            buf["ssq"],
            norm16,
            buf["list"],
            m,
            smem=smem,
            pdl=mode == 2 or bool(pdl_route) or under_gather,
        )

    if not routed:
        built["route"].launch(
            (1,),
            (1024,),
            topk_ids,
            buf["route"],
            buf["list"],
            buf["inv"],
            m,
            local_start,
            topk_weights,
            buf["wts"],
        )
    if norm:
        built["gather"].launch(
            (8 * m,),
            (512,),
            x,
            buf["route"],
            buf["list"],
            buf["xg"],
            m,
            pre_norm,
            smem=gemm[1][3] if under_gather else 0,
        )
    gemm_launch(
        1,
        buf["xg"] if norm else x,
        buf["act"],
        state["codes13"],
        state["scales13"],
        gs13,
    )
    gemm_launch(2, buf["act"], buf["y"], state["codes2"], state["scales2"], gs2)
    built["combine"].launch(
        (m,),
        (512,),
        buf["y"],
        buf["ssq"],
        buf["inv"],
        buf["wts"],
        out,
        norm16,
        pdl=True,
    )
    return out
