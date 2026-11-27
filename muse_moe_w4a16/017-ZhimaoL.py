# okc: problem=muse_moe_w4a16
# [lane3 moe-a] l3code_mk.py on v18_ag_top3_s6.py b7ff82fb: arms h0t2 (their hooks default off in CUDA_SRC; the arms' defines in the file's own define tuples)
# [lane3 H0] OKC_WSH0 (WS helper on physical warp 0: TIDX = (threadIdx.x + NT) % NTL) adapted from
#   alygg77/okc-muse-spark-kernels (Apache License 2.0, commit 6cae49a6, kernels/muse_moe_w4a16.py:3543-3544).
#   Modified by lane3: applied to this file's TINY2 builds (M 5-8) only. http://www.apache.org/licenses/LICENSE-2.0
# MoE path for T 1-8 and T >= 17: adapted from vjeux/okc-2026 (Apache-2.0).
# KPERM3 adapted from alygg77/okc-muse-spark-kernels (Apache-2.0, commit 6cae49a6): the K-permuted WGS stage layout (_kperm_src / _kperm_codes / _kperm_rows), the x-gather index and the one-load stage scales.
# [ag-top3-s6] v18_ag_top3_s6_mk.py on lane2/v18_l2_kagp2.py (e5706bba): xm1=0, gbrel=2, wsbopt=0, earlya=both, fastda=0, earlyfin=5, t2(tbrel=1,l2h0=0,wsblk=2), wgs_min_m=17, main32=0@0(ft32=0,wf=0), main_mmax=384, earlyw=0, gathb=3, cost=0, finfast=1, pair=0, stkeep=wgs_only, pst2=1.
# [pst2] PST2 stream-K split-unit partials use deterministic ascending-CTA FP32 partial summation on 3+-share split units.
# [lane2 l2-moe-small] l2_kperm_mk.py on v18_ag_top3_wgs.py (966639e2): KPERM3 on
# [ag-top3-wgs] v18_ag_top3_wgs_mk.py (oracle_p0_384): TINY2 M<=8, WS SKT=16 MID, WGS EARLYW + cost + MAIN32/256 + fast wgs_fin_k
# [lane2] l2_kagpst2_mk.py (v18_l2_kagp2) on lane2/v18_l2_kperm_agwgs.py (41d33190): triple stack: PST2 on the mode's WGS builds for M >= 57 (default mode: MAIN + MAIN512)
# [ag-w9-cln] Clean Fixed Bank: w4b d1/v1/d16/d32 + pdl16_sr112 v16/v32 (640t SETREG=112, GS4_LO=1, WGSYHI=1, int seq, unpacked WgsPend)
# [ag-w4b] moe_ag_top3_w4b_mk.py --preset w4b_hykm_pdlfin on v18_bd_hykm.py (c01d1a49): Isolated MAIN PDL wgs_fin_k (M>=57: v16, v32, M<=512) + TINY TBREL (M<=4: d1) on hykm (S4 at M=9..56)
# [moe-bound] moe_bd_hyfb_mk.py on v18_dp_hyk.py (d85b3400): vjeux WS_JOIN as the non-aligned barrier.sync in the MAIN builds (MAIN synccheck-clean; TINY keeps bar.sync).
# [moe-p6] S4 stack (moe_p6_s4_mk.py on v18_p3_s3.py 3b3dcbd8): wm14 + et2 + lx
# [moe-p3] stack chain (moe_p3_mkstack.py on v18_mx_dlc.py md5 8364ec8e): S2 (8f396b53) -> moe-p6 fb2 (moe_p6_fence_mk.py --plain --ldacq) -> moe-x WM (moe_x_mkwm.py, its edits on the current text) -> moe-p3 rk0 wp (moe_p3_mkrk0.py)
# [moe-p3] rk0 items wp (moe_p3_mkrk0.py on md5 97e733e4): rk0_kernel only (M >= 192 / rd_forward paths); see the generator's
# [moe-p3]   docstring for what each item changes and which writes the release orders.
# [moe-x] WM (moe_x_mkwm.py on v18_mx_dlc.py md5 8364ec8e): v16 warm experts (16 < routes <= 64) on RS-wgmma inside
# [moe-x]   the rw3 cold kernels: ceil(routes / 32) warm passes, dealt as whole-K warpgroup quads outside the pool;
# [moe-x]   rgx variants 7 / 8 (tier 3 at R > 256 only). _WM = 0 restores the bank's path exactly.
# [moe-p6] fence audit (moe_p6_fence_mk.py --plain on v18_p3_s2.py 8f396b53): rk0 / rgc / hw6 release-only and relaxed-poll + one-acquire forms (#1, #3, #4, #6, #7, #8), exact
# [moe-p3] stack S1 (moe_p3_mkstack.py on v18_mx_dlc.py md5 8364ec8e); M >= 192 hot chain only:
# [moe-p3]   ET: hw6<1>'s working CTAs release rgc<1> right after the surplus check (rgc<1> reads rk0's tables via hflag);
# [moe-p3]   rgc<1> / rgc<2> launch with PreferredSharedMemoryCarveout 42 (100 KB split, instead of inheriting hw6's split);
# [proj-b]   hw6 warpgroup skew off (SKEW 0, both kinds; MoE LOG [proj-b] 11:19). No math change.
# [moe-p3]   XG: the hot x gather hwx6 runs on 66 CTAs x 1024 threads (bank 264 x 256), so it holds fewer SMs and hw6<1>
# [moe-p3]   lands on the free ones as soon as rk0 completes (moe_p3_mkxg.py).
# [moe-x] L-C (moe_x_mkdlc.py on v18_mc_pdrr12efel.py md5 224423e0): at M >= 192 the cold W2 kernel rgc<2> launches 264 CTAs;
# [moe-x]   CTAs beyond its effective grid 2 (132 - G) join its existing 15 % dynamic pool of whole items instead of exiting
# [moe-x]   (they land on the SMs hw6<2> frees). Each item is still computed once; no other path changes.
# [moe-chain] moe_chain_drain_pd.py --mode ring12 --ef --el: the layer's hw6 drain fix ported to this pd1-form file (10 hunks); base v18_mc_pd1.py (md5 1984aad7)
# [moe-chain] L2 cache hints (no data is reused across calls): evict_first on hw6's weight TMA loads only (each weight byte is read
# [moe-chain]   once per call); evict_last on the contributor partial stores only (per-call scratch, written and consumed inside the
# [moe-chain]   same call; never weights, x or any input).
# [moe-chain] write-flush receipt (evict_last): moe_chain_court_rf_wf.py --wflush both zeroes the contender's 512 MB hw_part and
# [moe-chain]   calls cudaCtxResetPersistingL2Cache before each timed replay's judge-style read flush (+ 300 us gate). Measured on
# [moe-chain]   v18_mc_mxrr12efel.py (the same drain code on v18_mx_hwt) vs v18_mx_hwt, 2 x (fwd + swap): verify 32 1.0226 debiased,
# [moe-chain]   vs 1.0168-1.0196 under the read flush alone: the gain does not depend on anything carried across calls.
# moe-chain L1 per-draw (moe_chain_mkpd.py --a 24 --c0 10 --uu 5.5 --kh 1.1 --th 13,17,25 --gs 32,36,40,44,48,52,56,60,66,72,80): hot / cold lanes on disjoint SMs, hot set and hot grid chosen per draw by rk0 (verify 32)
# moe-chain RACE (moe_chain_mkrace.py): no-local-route calls — rgx<2> waits for rgx<1> before its early exit
# moe-chain RK2 (moe_chain_mkrk.py): rk3x without its post-wait barrier (bit-identical)
# moe-chain EP2 (moe_chain_mkep2.py --pool-only): epilogue gs / pw from shared memory loaded at rgx entry
# moe-chain FP3 (moe_chain_mkfp3.py): L2 prefetch of first-touch inputs in every rgx (x, zero row, gs13; pw, gs2)
# moe-chain FPT (moe_chain_mkfpt.py on v18_rw4_o.py md5 66c96178): fast gate/up prologue, tiers 1-3 incl. 4 routes/thread
# moe-hot (moe_hot6_mk.py): v18_rd9c_single.py md5 29b48685 + hot path v6 ({'NPMAX': 96, 'SKEW': 1, 'EXP': 2048}, hwx6), M >= 192, hot_min 17, nfloor 64
# v18_rd9c (integrity audit M4 + L1/L4; mk_rd9c.py from v18_rd9_single.py md5 003b061b): rd9 with every fp16 activation chain
# and every unreachable path removed. Dispatch: rdm register-direct path for bs 1..256 (ep8, unchanged),
# the bf16 NVFP4 grouped GEMM (nv4) for bs 257..1024 (ep8), SGLang's Marlin W4A16 (bf16) for anything else.
# Activations stay bf16 on every path; weights are only repacked (permutations / exact re-encodings).
# v18_rd: v17_single.py + rdm register-direct path for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256] (mk_v18_rd.py)
"""Routed experts, NVFP4 weights, bf16 activations on every path:
  * bs 1..256, ep8 (every scored shape): rdm register-direct path -- W streamed by ld.global.nc into
    mma.sync A fragments, e2m1 + E5M3 block scale decoded in registers to exact bf16, activations read
    as natural bf16 rows, stream-K balanced warps, self-cleaning fp32 partials (rdm section below).
  * bs 257..1024, ep8: the SM90 grouped mixed-input GEMM port (nv4), bf16 x / intermediate / output.
  * anything else (bs > 1024, sharding "full", other dims): SGLang's Marlin W4A16 MoE (bf16).
"""
import types

import torch

from sgl_kernel.scalar_type import scalar_types
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)













































# ------------------------------------------------------------- marlin (plan B)
def _marlin_layer(weights, start, count):
    sl = slice(start, start + count)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(),
        w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(),
        w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(),
        w2_weight_scale_2=weights["w2_gs"][sl].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return layer


def _marlin_prepare(weights):
    """SGLang's own NVFP4 -> Marlin repack of EVERY expert (one bank; the call's (local_start, local_count)
    becomes an expert map at dispatch)."""
    device = weights["w13"].device
    E = weights["w13"].shape[0]
    layer = _marlin_layer(weights, 0, E)
    bank = {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data,
        "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data,
        "w2_gs": layer.w2_weight_scale_2.data,
        "count": E, "size_n": layer.intermediate_size_per_partition, "n_experts": E,
    }
    return {"mar_bank": bank,
            "mar_ws": marlin_make_workspace(device, max_blocks_per_sm=4),
            "mar_norm": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16),
            "mar_maps": {}}


def _marlin_fn(data, state):
    """SGLang's Marlin W4A16 MoE (bf16 activations) for everything rdm / nv4 do not serve."""
    cfg = data["config"]
    bank = state["mar_bank"]
    x = data["hidden_states"].contiguous()
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    top_k = cfg["top_k"]
    ls, lc, E = cfg["local_start"], cfg["local_count"], bank["n_experts"]
    expert_map = None
    if (ls, lc) != (0, E):
        key = (ls, lc, str(x.device))
        expert_map = state["mar_maps"].get(key)
        if expert_map is None:   # first (eager) call of this configuration: an id map, no weight work
            expert_map = torch.full((E,), -1, dtype=torch.int32, device=x.device)
            expert_map[ls:ls + lc] = torch.arange(ls, ls + lc, dtype=torch.int32, device=x.device)
            state["mar_maps"][key] = expert_map

    local_ids = data["topk_ids"].to(torch.int32)
    if expert_map is not None:
        local_ids = expert_map[local_ids]
    local_ids = local_ids.contiguous()
    topk_weights = data["topk_weights"].to(torch.float32).contiguous()

    for block_size_m in BLOCK_SIZE_M_CANDIDATES:
        if num_tokens * top_k / lc / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, E)

    cache2 = torch.empty((num_tokens * top_k, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * top_k * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * top_k * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * top_k * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=expert_map is not None,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = state["mar_ws"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=top_k,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * top_k, size_n=size_k, size_k=size_n, **common).view(num_tokens, top_k, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["mar_norm"], eps=1e-8, weight_first=True,
        slot_expert_ids=local_ids)



# ===================== rdm: register-direct NVFP4 MoE path (rdm_kernel.py) =====================
# W streamed by ld.global.nc straight into mma.sync m16n8k16 A-fragment registers (no smem
# staging), e2m1 decoded in registers by a prepare-time bit shuffle (bf16 path: 5 LOP3 +
# 2 SHF + 1 IMAD per 8 values, bf16 = value*2^-126 exact; the block scale as an exact
# E5M3 code, one per lane per k64 chunk thanks to a k-permuted packing that also lets the
# MMA read activations as natural bf16 rows; activations stay bf16 end to end),
# stream-K balanced warps with self-cleaning
# fp32 partial buffers. See LOG.md '## rdm register-direct family'.
NKC = 64

RDM_COMMON = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DINL __device__ __forceinline__
constexpr int NKC = 64;

DINL uint4 ldw(const uint4* p) {          // streaming weight load: no L1 allocation
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DINL uint4 ldb(const uint4* p) {          // activation fragments: L1-cached
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DINL void red4(float* p, const float v[4]) {     // vector fp32 reduction (sm_90)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
DINL void l2pf(const void* p, unsigned bytes) {   // bulk L2 prefetch (sm_90), no destination
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DINL uint2 ldb64(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
template <int BSRC>
DINL uint4 ldbx(const uint4* p) {        // B fragments: smem image (BSRC 1) or L1-cached global
    if (BSRC == 1) return *p;
    return ldb(p);
}
DINL unsigned u4c(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

struct Mul { unsigned m1, m4, m5, m8, m9, m12, mc, md; };


// one u32 of packed codes -> the 4 m16n8k16 A registers (fp16x2 = value * 2^-14, unscaled):
// reg0 (R0,k0..k0+1)  reg1 (R1,k0..)  reg2 (R0,k0+8..)  reg3 (R1,k0+8..)
// DQ: 0 v15 nibble order + constant shifts | 1 v15 order + opaque IMAD multipliers |
//     2 bit-shuffled layout, 6 LOP3 + 3 IMAD
template <int DQ>
DINL void dqA(unsigned t, unsigned r[4], const Mul& m) {
    if (DQ == 3) {
    // bf16 (em -> bits 6..8 / 22..24, sign -> 15 / 31 => bf16 = value * 2^-126, exact): reg0 in place,
    // reg1 / reg2 = rotations by 10 / 13, reg3 = three disjoint shifted copies (2, 7, 12) of the
    // masked bits placed by one IMAD (m.mc = 0x1084): 5 LOP3 + 2 SHF + 1 IMAD
    r[0] = t & 0x81C081C0u;
    r[1] = __funnelshift_l(t, t, 10) & 0x81C081C0u;
    r[2] = __funnelshift_l(t, t, 13) & 0x81C081C0u;
    r[3] = ((t & 0x001B001Bu) * m.mc) & 0x81C081C0u;
    } else if (DQ == 2) {
    // bit-shuffled layout: reg0 bits in place, reg1 = <<3, reg2/reg3 = two disjoint shifted
    // copies placed by one IMAD each (no carry reaches a kept bit)
    r[0] = t & 0x8E008E00u;
    r[1] = (t * m.m8) & 0x8E008E00u;
    r[2] = ((t & 0x20072007u) * m.mc) & 0x8E008E00u;
    r[3] = ((t & 0x40384038u) * m.md) & 0x8E008E00u;
    } else {
        unsigned d0, d1, d2;
        if (DQ == 0) {
            d0 = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
            d1 = ((t << 5) & 0x0E000E00u) | ((t << 8)  & 0x80008000u);
            d2 = ((t << 1) & 0x0E000E00u) | ((t << 4)  & 0x80008000u);
        } else {
            d0 = ((t * m.m9) & 0x0E000E00u) | ((t * m.m12) & 0x80008000u);
            d1 = ((t * m.m5) & 0x0E000E00u) | ((t * m.m8)  & 0x80008000u);
            d2 = ((t * m.m1) & 0x0E000E00u) | ((t * m.m4)  & 0x80008000u);
        }
        r[0] = d0; r[1] = d2; r[2] = d1;
        r[3] = ((t >> 3) & 0x0E000E00u) | (t & 0x80008000u);
    }
}

DINL unsigned sfcvt(unsigned short v) {   // 2 x e4m3 -> fp16x2 (exact)
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}
DINL unsigned hmul2u(unsigned a, unsigned b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned hlo2(unsigned s) {          // (lo, lo): folds into the HMUL2 operand swizzle
    __half2 h = __low2half2(*reinterpret_cast<__half2*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned hhi2(unsigned s) {
    __half2 h = __high2half2(*reinterpret_cast<__half2*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}

DINL void mma16816(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                   unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL void mma16816bf(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                     unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL unsigned bmul2u(unsigned a, unsigned b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned blo2(unsigned s) {
    __nv_bfloat162 h = __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned bhi2(unsigned s) {
    __nv_bfloat162 h = __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
// E5M3 scale codes -> bf16x2 (s * 2^119): the even pair sits at bits 4..11 / 20..27, the odd pair
// rotated right by 8
DINL unsigned sfbf(unsigned w, int odd) {
    const unsigned v = odd ? __funnelshift_l(w, w, 8) : w;
    return (v & 0x0FF00FF0u) | 0x70007000u;
}
DINL int ld_rlx32(const int* p) {   // [moe-p6] relaxed poll (LDG.STRONG.GPU without the CCTL.IVALL of an acquire)
    int v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DINL void red_rel_add(int* p, int v) {   // [moe-p6] release reduction: MEMBAR.ALL.GPU + RED, no CCTL.IVALL
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DINL int ld_acq(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DINL unsigned ldw32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

"""

_EM2 = ((9, 25), (6, 22), (0, 16), (3, 19))

_SG2 = ((15, 31), (12, 28), (13, 29), (14, 30))

def rd_pack_codes(w_u8, MT, dq=2):
    """w_u8 [E, R, 2048] uint8 (lo nibble = even k) -> [E, R/(16 MT), 64, MT, 32, 16] uint8."""
    E, R, KB = w_u8.shape
    assert KB == 2048 and R % (16 * MT) == 0
    TGS = R // (16 * MT)
    out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
    for e in range(E):
        w = w_u8[e]
        nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
        # rows: [TGS, MT, h, g]; k: [kc, b, q, c, l]
        v = nib.view(TGS, MT, 2, 8, NKC, 4, 2, 4, 2)
        if dq == 2:
            # -> [TGS, kc, MT, g, c, b, q, h, l]: reg r = q*2 + h, half l
            v = v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
            u = torch.zeros((TGS, NKC, MT, 32, 4), dtype=torch.int32, device=w_u8.device)
            for r in range(4):
                for l in range(2):
                    n = v[..., r, l]
                    u |= (n & 7) << _EM2[r][l]
                    u |= ((n >> 3) & 1) << _SG2[r][l]
            out[e] = u.view(torch.uint8).view(TGS, NKC, MT, 32, 16)
        else:
            # -> [TGS, kc, MT, g, c, b, l, h, q]  (nibble j = l*4 + h*2 + q)
            v = v.permute(0, 4, 1, 3, 7, 5, 8, 2, 6).reshape(TGS, NKC, MT, 32, 4, 4, 2)
            out[e] = (v[..., 0] | (v[..., 1] << 4)).reshape(TGS, NKC, MT, 32, 16)
    return out

def rd_pack_sf(sf_u8, MT):
    """sf_u8 [E, R, 256] uint8 -> [E, TGS, 32, MT, 8, 16] uint8 ([chunk c][step b][R0/R1])."""
    E, R, KG = sf_u8.shape
    assert KG == 256
    TGS = R // (16 * MT)
    v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)          # e, tg, mt, h, g, kc2, c, b
    return v.permute(0, 1, 5, 2, 4, 6, 7, 3).contiguous()

_B3 = (((6, 7, 8, 15), (22, 23, 24, 31)),
       ((28, 29, 30, 5), (12, 13, 14, 21)),
       ((25, 26, 27, 2), (9, 10, 11, 18)),
       ((4, 0, 1, 3), (20, 16, 17, 19)))

def _bitpack(v, dq):
    """v [..., 4 r, 2 l] int32 nibbles -> [...] int32 fragment words (DQ=2 or DQ=3 bit layout)."""
    u = torch.zeros(v.shape[:-2], dtype=torch.int32, device=v.device)
    for r in range(4):
        for l in range(2):
            n = v[..., r, l]
            if dq == 3:
                for i, pos in enumerate(_B3[r][l]):
                    u |= ((n >> i) & 1) << pos
            else:
                u |= (n & 7) << _EM2[r][l]
                u |= ((n >> 3) & 1) << _SG2[r][l]
    return u

def rd_pack_codes_k(w_u8, MT, dq=3):
    """k-permuted packing: chunk kc, lane (g, c), step b, reg r = q*2 + h, half l holds
    W[tile*16 + h*8 + g][kc*64 + 16c + 4b + 2q + l] -> [E, R/(16 MT), 64, MT, 32, 16] uint8."""
    E, R, KB = w_u8.shape
    assert KB == 2048 and R % (16 * MT) == 0
    TGS = R // (16 * MT)
    out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
    for e in range(E):
        w = w_u8[e]
        nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
        v = nib.view(TGS, MT, 2, 8, NKC, 4, 4, 2, 2)              # tg, mt, h, g, kc, c, b, q, l
        v = v.permute(0, 4, 1, 3, 5, 6, 7, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
        out[e] = _bitpack(v, dq).view(torch.uint8).view(TGS, NKC, MT, 32, 16)
    return out

def _e5m3(sf_u8):
    """positive e4m3 bytes -> E5M3 codes ((e + 22) << 3) | f for s = 2^e * (1 + f/8) (bf16 = s * 2^119)."""
    s = sf_u8.view(torch.float8_e4m3fn).float()
    m, ex = torch.frexp(s)
    f = ((m * 2 - 1) * 8).round().to(torch.int32)
    return ((ex.to(torch.int32) + 21) << 3) | f

def rd_pack_sf_k(sf_u8, MT, dq=3):
    """k-permuted scales -> [E, TGS, 32 kc2, MT, 32 lanes] x 4 B: lane (g, c) holds the (R0, R1)
    scales of block c for chunks 2j and 2j+1. dq 2: e4m3 bytes [R0 e, R1 e, R0 o, R1 o] (uint8);
    dq 3: E5M3 codes, even pair at bits 4..11 / 20..27, odd pair rotated right by 8 (int32)."""
    E, R, KG = sf_u8.shape
    assert KG == 256
    TGS = R // (16 * MT)
    v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)                  # e, tg, mt, h, g, kc2, par, c
    v = v.permute(0, 1, 5, 2, 4, 7, 6, 3).contiguous()         # e, tg, kc2, mt, g, c, par, h
    if dq != 3:
        return v.view(E, TGS, 32, MT, 32, 4)
    cd = _e5m3(v)
    a = (cd[..., 0, 0] << 4) | (cd[..., 0, 1] << 20)
    b = (cd[..., 1, 0] << 4) | (cd[..., 1, 1] << 20)
    b = ((b >> 8) & 0x00FFFFFF) | (b << 24)
    return (a | b).view(E, TGS, 32, MT, 32)

RDM_PIPE_SRC = RDM_COMMON + r"""
#include <cuda_bf16.h>
#include <type_traits>

constexpr int HD = 4096;
constexpr int ELMAX = 32;        // local experts per GPU
constexpr int ACTMAX = 192;      // act entries: an expert's routes are split in passes of <= TPP tokens
// meta: n_act | act_e | act_cnt | act_off | act_cw (stream-K unit cost) | act_cpw (cost prefix, n_act+1)
constexpr int META_N = 2 + 5 * ACTMAX;
// hot class (rk0 hot_min > 0): experts with >= hot_min routes get no act entries but one hot row:
// meta[META_N] = n_hot | hot_e[HMAX] | hot_cnt[HMAX] | hot_off[HMAX] (first slot)
constexpr int HMAX = ELMAX;
constexpr int META_H = META_N + 1 + 3 * HMAX;
// fused kernel readiness counters: meta[META_H + a] = finished gate/up items of act entry a
constexpr int META_T = META_H + ACTMAX;
constexpr int META_PD = META_T;   // [moe-chain] L1 per-draw: [0] hot grid G (0 = unset), [1] hot threshold
constexpr int MC_NT = 3, MC_NG = 11;
DINL int p3_mc_th(int i) { return i == 0 ? 13 : (i == 1 ? 17 : 25); }   // [moe-p3] wp: = c_mc_th, as immediates
DINL int p3_mc_g(int j) {                                                 // [moe-p3] wp: = c_mc_g, as immediates
    return j < 6 ? (j < 3 ? (j == 0 ? 32 : (j == 1 ? 36 : 40)) : (j == 3 ? 44 : (j == 4 ? 48 : 52)))
                 : (j < 9 ? (j == 6 ? 56 : (j == 7 ? 60 : 66)) : (j == 9 ? 72 : 80));
}
__constant__ int c_mc_th[MC_NT] = {13, 17, 25};
__constant__ int c_mc_g[MC_NG] = {32, 36, 40, 44, 48, 52, 56, 60, 66, 72, 80};
constexpr float MC_A = 24.0000f, MC_C0 = 10.0000f, MC_UU = 5.5000f, MC_KH = 1.1000f;


// Routing tables of one call, computed by one CTA of NTHR threads into shared memory: sm[0..META_H) (act
// entries + stream-K cost prefix + hot rows, layout as in global meta) and stos[slot] = token. Slots are
// assigned deterministically (route order within each expert: warp match + per-warp counts), so every
// CTA of every kernel that recomputes the tables gets identical ones. sor (optional, global) receives
// slot_of_route. Ends with a __syncthreads.
template <int NTHR>
DINL void route_cta(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
                    int hot_min, int* sm, int* stos, int* sor) {
    constexpr int NWR = NTHR / 32;
    __shared__ int rcnt[ELMAX], roff[ELMAX], rbase[ELMAX];
    __shared__ int wcnt[NWR][ELMAX];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < ELMAX) rcnt[tid] = 0;
    __syncthreads();
    for (int r = tid; r < n_routes; r += NTHR) {
        const int e = ids[r] - ls;
        if (e >= 0 && e < lc) atomicAdd(&rcnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {                        // warp 0, lane = local expert: scans, no serial loop
        const int e = tid;
        const int ce = (e < lc) ? rcnt[e] : 0;
        const bool hot = hot_min > 0 && ce >= hot_min;
        const int np = hot ? 0 : (ce + tpp - 1) / tpp;
        int wsum = 0;
        for (int p = 0; p < np; p++) {
            const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
            wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
        }
        int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
            const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
            const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
            const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
            if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
        }
        roff[e] = cs - ce;
        rbase[e] = cs - ce;
        if (hot) {
            sm[META_N + 1 + (hs - 1)] = ls + e;
            sm[META_N + 1 + HMAX + (hs - 1)] = ce;
            sm[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
        }
        const int nh = __shfl_sync(0xffffffffu, hs, 31);
        if (tid == 0) sm[META_N] = nh;
        int a = ns - np, wrun = ws - wsum;
        for (int p = 0; p < np && a < ACTMAX; p++, a++) {
            const int cp_ = min(tpp, ce - p * tpp);
            const int ntp = (cp_ + 7) >> 3;
            const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
            sm[1 + a] = ls + e;
            sm[1 + ACTMAX + a] = cp_;
            sm[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
            sm[1 + 3 * ACTMAX + a] = w;
            sm[1 + 4 * ACTMAX + a] = wrun;
            wrun += w;
        }
        const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
        const int wt = __shfl_sync(0xffffffffu, ws, 31);
        if (tid == 0) { sm[0] = na; sm[1 + 4 * ACTMAX + na] = wt; }
    }
    __syncthreads();
    for (int r0 = 0; r0 < n_routes; r0 += NTHR) {
        const int r = r0 + tid;
        int e = -1;
        if (r < n_routes) {
            const int v = ids[r] - ls;
            if (v >= 0 && v < lc) e = v;
        }
        const unsigned m = __match_any_sync(0xffffffffu, e);
        const int lr = __popc(m & ((1u << lane) - 1u));
        for (int i = tid; i < NWR * ELMAX; i += NTHR) (&wcnt[0][0])[i] = 0;
        __syncthreads();
        if (e >= 0 && lr == 0) wcnt[wid][e] = __popc(m);
        __syncthreads();
        int slot = -1;
        if (e >= 0) {
            int pre = rbase[e] + lr;
            for (int w = 0; w < wid; w++) pre += wcnt[w][e];
            slot = pre;
            stos[slot] = r / TK;
        }
        if (sor != nullptr && r < n_routes) sor[r] = slot;
        __syncthreads();
        if (tid < ELMAX) {
            int t = 0;
            for (int w = 0; w < NWR; w++) t += wcnt[w][tid];
            rbase[tid] += t;
        }
        __syncthreads();
    }
}

// [moe-chain] L1 per-draw policy helpers (rk0 policy mode)
DINL float mc_pc(int c) {                 // hot pair cost of an expert with c routes (us*SM at 1750 clk/us)
    float s = 0.f;
    for (int t = 0; t < c; t += 96) { const int n = min(96, c - t); s += (n <= 16) ? 1475.f : fmaxf(1010.f + 7.2f * n, 1240.f); }
    return s * (1536.f / 1750.f);
}
DINL float mc_units(int c) { return (c <= 0) ? 0.f : (c <= 8) ? 1.f : 1.44f * (float)((c + 15) / 16); }
__global__ void __launch_bounds__(256) rk0_kernel(
    const int* __restrict__ ids, const __nv_bfloat16* __restrict__ x, __half* __restrict__ xbt,
    int* __restrict__ meta, int* __restrict__ tok_of_slot, int* __restrict__ slot_of_route,
    float* __restrict__ ssq, int n_routes, int TK, int ls, int lc, int M, int tpp, int cwp, int hot_min,
    int* __restrict__ hflag) {
    const int tid = threadIdx.x;
    asm volatile("griddepcontrol.launch_dependents;");   // rg<1> may launch now; it waits for us
    if (blockIdx.x == 0) {
        if (tid < 4) hflag[tid] = 0;            // rw3o / rw4p: tables ready, finished cold gate/up CTAs, hot W13 done
                                                // [moe-p6] LX: hflag[3] = rgc<2>'s W2 pool drained
        __shared__ int cnt[ELMAX], off[ELMAX], fill[ELMAX];
        for (int i = tid; i < ACTMAX; i += 256) meta[META_H + i] = 0;
        if (tid < ELMAX) { cnt[tid] = 0; fill[tid] = 0; }
        __syncthreads();
        for (int r = tid; r < n_routes; r += 256) {
            const int e = ids[r] - ls;
            if (e >= 0 && e < lc) atomicAdd(&cnt[e], 1);
        }
        __syncthreads();
        if (tid < 32) {                    // warp 0, lane = local expert: scans, no serial loop
            const int e = tid;
            const int ce = (e < lc) ? cnt[e] : 0;
            int thr = hot_min;
            if (hot_min < 0) {                       // [moe-chain] L1: per-draw hot threshold and hot grid
                const float pcs = mc_pc(ce), un = mc_units(ce);
                float H[MC_NT], Uc[MC_NT];
#pragma unroll
                for (int i = 0; i < MC_NT; i++) {
                    float h = (ce >= p3_mc_th(i)) ? pcs : 0.f, u = (ce < p3_mc_th(i)) ? un : 0.f;   // [moe-p3] wp
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        h += __shfl_xor_sync(0xffffffffu, h, o);
                        u += __shfl_xor_sync(0xffffffffu, u, o);
                    }
                    H[i] = h; Uc[i] = u;
                }
                float bo = 3.4e38f;
                int bp = 1 << 20;
                for (int p = tid; p < MC_NT * MC_NG; p += 32) {
                    const int i = p / MC_NG, j = p - (p / MC_NG) * MC_NG;
                    float hi = 0.f, ui = 0.f;
#pragma unroll
                    for (int q = 0; q < MC_NT; q++) if (q == i) { hi = H[q]; ui = Uc[q]; }
                    const float G = (float)p3_mc_g(j);   // [moe-p3] wp
                    const float ob = fmaxf(MC_A + MC_KH * hi / G, MC_C0 + MC_UU * ui * 132.f / (132.f - G));
                    if (ob < bo || (ob == bo && p < bp)) { bo = ob; bp = p; }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, bo, o);
                    const int pb = __shfl_xor_sync(0xffffffffu, bp, o);
                    if (ob < bo || (ob == bo && pb < bp)) { bo = ob; bp = pb; }
                }
                thr = p3_mc_th(bp / MC_NG);   // [moe-p3] wp
                if (tid == 0) { meta[META_PD] = p3_mc_g(bp - (bp / MC_NG) * MC_NG); meta[META_PD + 1] = thr; }
            } else if (tid == 0) { meta[META_PD] = 0; meta[META_PD + 1] = hot_min; }
            const bool hot = thr > 0 && ce >= thr;
            const int np = hot ? 0 : (ce + tpp - 1) / tpp;
            int wsum = 0;                  // this expert's stream-K cost (sum over its passes)
            for (int p = 0; p < np; p++) {
                const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
                wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
            }
            int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
                const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
                const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
                const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
                if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
            }
            if (e < ELMAX) off[e] = cs - ce;
            if (hot) {
                meta[META_N + 1 + (hs - 1)] = ls + e;
                meta[META_N + 1 + HMAX + (hs - 1)] = ce;
                meta[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
            }
            const int nh = __shfl_sync(0xffffffffu, hs, 31);
            if (tid == 0) meta[META_N] = nh;
            int a = ns - np, wrun = ws - wsum;
            for (int p = 0; p < np && a < ACTMAX; p++, a++) {
                const int cp_ = min(tpp, ce - p * tpp);
                const int ntp = (cp_ + 7) >> 3;
                const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
                meta[1 + a] = ls + e;
                meta[1 + ACTMAX + a] = cp_;
                meta[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
                meta[1 + 3 * ACTMAX + a] = w;
                meta[1 + 4 * ACTMAX + a] = wrun;
                wrun += w;
            }
            const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
            const int wt = __shfl_sync(0xffffffffu, ws, 31);
            if (tid == 0) { meta[0] = na; meta[1 + 4 * ACTMAX + na] = wt; }
        }
        __syncthreads();
        for (int r = tid; r < n_routes; r += 256) {
            const int e = ids[r] - ls;
            int slot = -1;
            if (e >= 0 && e < lc) {
                slot = off[e] + atomicAdd(&fill[e], 1);
                tok_of_slot[slot] = r / TK;
            }
            slot_of_route[r] = slot;
        }
        for (int s = tid; s < n_routes; s += 256) ssq[s] = 0.f;
        __syncthreads();
        if (tid == 0) {                         // rw3o: release rk0's tables to the hot chain's cold GEMMs
                                                // [moe-p6] #1: no __threadfence (barrier above + st.release below)
            asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(hflag), "r"(1) : "memory");
        }
    } else {
        // x row -> B-fragment row: [kc 64][c 4][b 4][r 2][l 2] fp16, k = kc*64+b*16+r*8+c*2+l
        const int i = (blockIdx.x - 1) * 256 + tid;     // (token, kc, c, bh)
        if (i < M * 512) {
            const int token = i >> 9, kc = (i >> 3) & 63, c = (i >> 1) & 3, bh = i & 1;
            const __nv_bfloat16* xr = x + (size_t)token * HD + kc * 64 + c * 2;
            __align__(16) __half2 o[4];
#pragma unroll
            for (int bb = 0; bb < 2; bb++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const __nv_bfloat162 v =
                        *reinterpret_cast<const __nv_bfloat162*>(xr + (2 * bh + bb) * 16 + r * 8);
                    o[bb * 2 + r] = __float22half2_rn(__bfloat1622float2(v));
                }
            *reinterpret_cast<uint4*>(xbt + (size_t)token * HD + kc * 64 + c * 16 + bh * 8) =
                *reinterpret_cast<uint4*>(o);
        }
    }
}

// KIND 1: gate/up GEMM (W13 tiles = 8 gate + 8 up rows), B = xbt rows by token, epilogue
//         silu(g)*u -> dst (GEMM2 B rows by slot). KIND 2: down GEMM, B = dst1 rows by slot,
//         epilogue z = y*gs*(1+w) -> dst (z rows by slot, fp16) + per-slot sum of squares.
// rg_body: one GEMM phase after the meta table is in shared memory (sm). FUSE: 0 standalone kernel |
// 1 gate/up phase of the fused kernel (publishes its CTA item range in sci) | 2 down phase of the fused
// kernel (before an act entry's first B row: waits until done[a] counts all of its gate/up items).
// ===================== [moe-x] WM: v16 warm experts (TPP < routes <= WM_RMAX) on RS-wgmma inside rgx =====================
constexpr int WM_MAXP = 64;             // warm passes per call (<= 2 per local expert)
constexpr int WM_RMAX = 64;             // routes of a warm expert: 1 or 2 passes of <= 32 tokens
constexpr int WM_NP = 32;               // tokens per warm pass (wgmma N)
constexpr int WM_XS = 4;                // x stages per warpgroup (32 rows x 128 B each): 16 KB = its half of skp
constexpr int WM_CW = 14;               // [moe-x] stream-K cost of a warm PD-group (a cold 16-token PD-group costs 12)
constexpr int META_W = META_PD + 4;     // meta: [n_warm, (expert, count, slot offset) x WM_MAXP]
DINL unsigned wm_smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void wm_cpa4(unsigned dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
DINL void wm_cpa16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
DINL void wm_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DINL void wm_cwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DINL void wm_fence_proxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void wm_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
DINL void wm_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wm_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int W> DINL void wm_wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(W) : "memory"); }
DINL uint64_t wm_desc(unsigned sa) {   // K-major B, 128B swizzle, rows of 128 B, 8-row atoms 1024 B apart (= hw_desc)
    return (uint64_t)((sa & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DINL void wm_rs32(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// warm-quad deal: quad j of n_wq goes to working CTA j mod G; CTA b's cold stream-K share = max(0, (CS + n_wq wqc) / G -
// wqc * (its quads)). Cold cut position before CTA b on [0, CS], monotone, exactly CS at b = G.
DINL long long wm_cut(long long CS, int n_wq, long long wqc, int b, int G) {
    const long long qd = n_wq / G, qr = n_wq % G;
    const long long A = (CS + (long long)n_wq * wqc) / G;
    const long long s1 = max(0LL, A - wqc * (qd + 1)), s2 = max(0LL, A - wqc * qd);
    const long long tot = qr * s1 + ((long long)G - qr) * s2;
    if (tot <= 0) return CS * b / G;
    const long long P = min((long long)b, qr) * s1 + max((long long)b - qr, 0LL) * s2;
    return (long long)((unsigned long long)CS * (unsigned long long)P / (unsigned long long)tot);
}
// boundary before warp w (0..8) of a CTA's cold range [x0, x1) holding cq warm quads (warpgroup 0 takes (cq + 1) / 2,
// warpgroup 1 cq / 2): each warp's cold budget = its share of the CTA total minus its warpgroup's warm load / 4
DINL long long wm_wsplit(long long x0, long long x1, int cq, long long wqc, int w) {
    const long long L = (x1 - x0) + (long long)cq * wqc;
    const long long bw0 = max(0LL, 4 * L - 8 * wqc * ((cq + 1) / 2)), bw1 = max(0LL, 4 * L - 8 * wqc * (cq / 2));
    const long long S = 4 * bw0 + 4 * bw1;
    const long long Sw = (long long)min(w, 4) * bw0 + (long long)max(w - 4, 0) * bw1;
    return (S <= 0) ? x0 : x0 + (x1 - x0) * Sw / S;
}
// ===================== moe-cold rw3c: published stream-K ranges for the down kernel =====================
constexpr int RW3_DW = 12;                                  // words per CTA: range | 8 warp ranges | 2 act entries | n_act + pool
constexpr unsigned long long RW3_TAG = 0x5Aull << 56;       // top byte marks a valid word (consumer clears to 0)
DINL void st_rlx64(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DINL unsigned long long ld_rlx64(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
// CTA-aligned cost-weighted stream-K ranges of CTA b (rg_body's SKC prologue with WD = 0 and no pool), for a GEMM
// with TG tile groups per act entry: item range [i0, i1) and warp wid's unit range [u0, u1).
template <int TG, int PD, int NW, int POOL = 0>
DINL void skc_ranges(const int* sm, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o,
                     int* ppo = nullptr) {
    constexpr int GPE = TG * (NKC / PD);
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;
    const int* cpw = sm + 1 + 4 * ACTMAX;
    const long long C = (long long)cpw[n_act] * GPE;
    auto grp_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * GPE;
        int lo = 0, hi = n_act - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
        }
        return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
    };
    auto item_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * TG;
        int lo = 0, hi = n_act - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
        }
        const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
        const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
        return lo * TG + (int)min(w, (unsigned)TG);
    };
    auto cost_of_item = [&](int it) -> long long {
        if (it >= n_act * TG) return C;
        const int a = it / TG;
        return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
    };
    const int pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
    const long long CS = POOL ? cost_of_item(pool_p) : C;
    auto cut = [&](int bb) -> long long {
        return (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)bb, (double)grid));
    };
    const int i0 = item_of_cost(cut(b));
    const int i1 = item_of_cost(cut(b + 1));
    const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
    int u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
    int u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
    u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
    i0o = i0; i1o = i1; u0o = u0; u1o = u1;
    if (ppo != nullptr) *ppo = pool_p;
}
// rw3l: every act entry has the same stream-K unit cost c0 (always on tier 1) -> exact closed-form ranges
DINL bool rw3_uniform(const int* sm, int& c0) {
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;
    c0 = cw[0];
    bool ok = true;
    for (int a = (int)(threadIdx.x & 31); a < n_act; a += 32) ok &= (cw[a] == c0);
    return __all_sync(0xffffffffu, ok);
}
template <int TG, int PD, int NW, int POOL>
DINL void rw3_closed(int n_act, int c0, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o, int& ppo) {
    constexpr int GPE = TG * (NKC / PD);
    const unsigned ic = (unsigned)c0 * (NKC / PD);
    const long long C = (long long)n_act * c0 * GPE;
    const int NI = n_act * TG;
    auto item_of = [&](long long x) -> int { return (x >= C) ? NI : min((int)(((unsigned)x + ic / 2) / ic), NI); };
    auto grp_of = [&](long long x) -> int {
        return (x >= C) ? n_act * GPE : (int)(((unsigned)x + (unsigned)c0 - 1u) / (unsigned)c0);
    };
    const int pool_p = POOL ? item_of(C * (1000 - POOL) / 1000) : NI;
    const long long CS = (long long)pool_p * ic;
    const long long xa = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)grid));
    const long long xb = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)(b + 1), (double)grid));
    const int i0 = item_of(xa), i1 = item_of(xb);
    const long long x0 = (long long)i0 * ic, x1 = (long long)i1 * ic;
    int u0 = (wid == 0) ? i0 * 64 : grp_of(x0 + (x1 - x0) * wid / NW) * PD;
    int u1 = (wid == NW - 1) ? i1 * 64 : grp_of(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
    u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
    i0o = i0; i1o = i1; u0o = u0; u1o = u1; ppo = pool_p;
}
constexpr int rw3_lg(int v) { return v <= 1 ? 0 : 1 + rw3_lg(v >> 1); }
// Warp-parallel skc_ranges (all 32 lanes, converged; results uniform): identical ranges for n_act <= 64.
template <int TG, int PD, int NW, int POOL = 0>
DINL void skc_ranges_wp(const int* sm, int b, int grid, int wid, int& i0o, int& i1o, int& u0o, int& u1o,
                        int* ppo = nullptr) {
    constexpr int GPE = TG * (NKC / PD);
    static_assert((GPE & (GPE - 1)) == 0, "GPE must be a power of 2");
    constexpr int LG = rw3_lg(GPE);
    const int n_act = sm[0];
    if (n_act > 64) { skc_ranges<TG, PD, NW, POOL>(sm, b, grid, wid, i0o, i1o, u0o, u1o, ppo); return; }
    {                                               // rw3l: uniform costs -> closed form
        int c0_, pp_;
        if (rw3_uniform(sm, c0_)) {
            rw3_closed<TG, PD, NW, POOL>(n_act, c0_, b, grid, wid, i0o, i1o, u0o, u1o, pp_);
            if (ppo != nullptr) *ppo = pp_;
            return;
        }
    }
    const int lane = threadIdx.x & 31;
    const int* cw = sm + 1 + 3 * ACTMAX;
    const int* cpw = sm + 1 + 4 * ACTMAX;
    const long long C = (long long)cpw[n_act] * GPE;
    const int pA = (lane < n_act) ? cpw[lane] : 0x7fffffff;
    const int pB = (lane + 32 < n_act) ? cpw[lane + 32] : 0x7fffffff;
    auto ent = [&](long long x) -> int {            // max a < n_act with cpw[a] * GPE <= x, for 0 <= x < C
        const int xq = (int)(x >> LG);
        return __popc(__ballot_sync(0xffffffffu, pA <= xq)) + __popc(__ballot_sync(0xffffffffu, pB <= xq)) - 1;
    };
    auto item_of = [&](long long x) -> int {        // nearest item boundary (rg_body's item_of_cost)
        const int lo = ent(min(x, C - 1));
        const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
        const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
        const int r = lo * TG + (int)min(w, (unsigned)TG);
        return (x >= C) ? n_act * TG : r;
    };
    auto cost_of = [&](int it) -> long long {       // rg_body's cost_of_item
        const int a = min(it / TG, n_act - 1);
        const long long r = (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
        return (it >= n_act * TG) ? C : r;
    };
    auto grp_of = [&](long long x) -> int {         // rg_body's grp_of_cost
        const int lo = ent(min(x, C - 1));
        const int r = lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
        return (x >= C) ? n_act * GPE : r;
    };
    const int pool_p = POOL ? item_of(C * (1000 - POOL) / 1000) : n_act * TG;
    const long long CS = POOL ? cost_of(pool_p) : C;
    const long long xa = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)grid));
    const long long xb = (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)(b + 1), (double)grid));
    const int i0 = item_of(xa), i1 = item_of(xb);
    const long long x0 = cost_of(i0), x1 = cost_of(i1);
    const int g0 = grp_of(x0 + (x1 - x0) * wid / NW), g1 = grp_of(x0 + (x1 - x0) * (wid + 1) / NW);
    int u0 = (wid == 0) ? i0 * 64 : g0 * PD;
    int u1 = (wid == NW - 1) ? i1 * 64 : g1 * PD;
    u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
    i0o = i0; i1o = i1; u0o = u0; u1o = u1;
    if (ppo != nullptr) *ppo = pool_p;
}
// rw3j: CTA 0 of the gate/up kernel publishes every down-kernel CTA's ranges (one CTA b per thread, scalar formulas =
// skc_ranges for each warp: identical values); the other CTAs never spend time on it.
template <int MT, int PD, int NW, int POOL = 0>
DINL void rw3_publish_all(const int* sm, unsigned long long* desc, int grid, int n_warm = 0) {
    constexpr int TG = 256 / MT;
    constexpr int GPE = TG * (NKC / PD);
    static_assert(NW == RW3_DW - 4, "rw3c: one descriptor word per warp");
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;
    const int* cpw = sm + 1 + 4 * ACTMAX;
    const long long C = (long long)cpw[n_act] * GPE;
    auto search = [&](long long x) -> int {
        int lo = 0, hi = n_act - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
        }
        return lo;
    };
    auto grp_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * GPE;
        const int lo = search(x);
        return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
    };
    auto item_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * TG;
        const int lo = search(x);
        const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
        const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
        return lo * TG + (int)min(w, (unsigned)TG);
    };
    auto cost_of_item = [&](int it) -> long long {
        if (it >= n_act * TG) return C;
        const int a = it / TG;
        return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
    };
    const int pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
    const long long CS = POOL ? cost_of_item(pool_p) : C;
    const int n_wq = n_warm * (TG / 4);                // [moe-x] WM: warm quads of the down kernel
    constexpr long long WQC = 4LL * (NKC / PD) * WM_CW;
    auto cut = [&](int bb) -> long long {
        if (n_wq) return wm_cut(CS, n_wq, WQC, bb, grid);
        return (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)bb, (double)grid));
    };
    auto ent = [&](int a) -> unsigned long long {
        return RW3_TAG | (unsigned long long)((unsigned)(a & 0xFF) | ((unsigned)(sm[1 + a] & 0xFF) << 8) |
                                              ((unsigned)(sm[1 + ACTMAX + a] & 0xFF) << 16) |
                                              ((unsigned)(sm[1 + 2 * ACTMAX + a] & 0xFF) << 24)) |
               ((unsigned long long)(unsigned)((sm[1 + 2 * ACTMAX + a] >> 8) & 0xFF) << 32);
    };
    for (int b = (int)threadIdx.x; b < grid; b += (int)blockDim.x) {
        const int i0 = item_of_cost(cut(b)), i1 = item_of_cost(cut(b + 1));
        const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
        unsigned long long* d = desc + (size_t)b * RW3_DW;
        int prev = i0 * 64;                          // warp w's u0 before clamping = boundary w
        const int cq = n_wq ? n_wq / grid + (b < n_wq % grid ? 1 : 0) : 0;
#pragma unroll 1
        for (int w = 0; w < NW; w++) {
            const int g1 = (w == NW - 1) ? i1 * 64
                         : (cq ? grp_of_cost(wm_wsplit(x0, x1, cq, WQC, w + 1)) * PD
                               : grp_of_cost(x0 + (x1 - x0) * (w + 1) / NW) * PD);
            int u0 = max(prev, i0 * 64);
            const int u1 = min(max(g1, u0), i1 * 64);
            prev = g1;
            st_rlx64(d + 1 + w, RW3_TAG | ((unsigned long long)(unsigned)u1 << 24) | (unsigned long long)(unsigned)u0);
        }
        const int a0 = i0 / TG, a1 = (i1 > i0) ? min((i1 - 1) / TG, a0 + 1) : a0;
        st_rlx64(d + 9, ent(a0));
        st_rlx64(d + 10, ent(a1));
        st_rlx64(d + 11, RW3_TAG | ((unsigned long long)(unsigned)(n_warm & 0xFF) << 32) |
                         ((unsigned long long)(unsigned)pool_p << 8) | (unsigned long long)(unsigned)(n_act & 0xFF));
        st_rlx64(d, RW3_TAG | ((unsigned long long)(unsigned)i1 << 24) | (unsigned long long)(unsigned)i0);
    }
}
// rgx<1> CTA b: publish the down kernel's ranges for its CTA b (same grid, NW, MT, PD; TG = 256 / MT)
template <int MT, int PD, int NW, int POOL = 0>
DINL void rw3_publish(const int* sm, unsigned long long* desc) {
    constexpr int TG2 = 256 / MT;
    static_assert(NW == RW3_DW - 4, "rw3c: one descriptor word per warp");
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int i0, i1, u0, u1;
    int pp;
    skc_ranges_wp<TG2, PD, NW, POOL>(sm, (int)blockIdx.x, (int)gridDim.x, wid, i0, i1, u0, u1, &pp);
    if (lane != 0) return;
    unsigned long long* d = desc + (size_t)blockIdx.x * RW3_DW;
    st_rlx64(d + 1 + wid, RW3_TAG | ((unsigned long long)(unsigned)u1 << 24) | (unsigned long long)(unsigned)u0);
    if (wid == 0) {
        const int a0 = i0 / TG2, a1 = (i1 > i0) ? min((i1 - 1) / TG2, a0 + 1) : a0;
        auto ent = [&](int a) -> unsigned long long {
            return RW3_TAG | (unsigned long long)((unsigned)(a & 0xFF) | ((unsigned)(sm[1 + a] & 0xFF) << 8) |
                                                  ((unsigned)(sm[1 + ACTMAX + a] & 0xFF) << 16) |
                                                  ((unsigned)(sm[1 + 2 * ACTMAX + a] & 0xFF) << 24)) |
               ((unsigned long long)(unsigned)((sm[1 + 2 * ACTMAX + a] >> 8) & 0xFF) << 32);
        };
        st_rlx64(d + 9, ent(a0));
        st_rlx64(d + 10, ent(a1));
        st_rlx64(d + 11, RW3_TAG | ((unsigned long long)(unsigned)pp << 8) | (unsigned long long)(unsigned)(sm[0] & 0xFF));
        st_rlx64(d, RW3_TAG | ((unsigned long long)(unsigned)i1 << 24) | (unsigned long long)(unsigned)i0);
    }
}

struct FpNone { DINL void operator()() const {} };
// moe-chain FP: tier-1 gate/up integer closed-form ranges (CTA 0 = publisher, grid - 1 working CTAs)
template <int TG, int PD, int NW>
DINL void fp_ranges(int n_act, int b, int grid, int wid, int& u0, int& u1) {
    const unsigned NI = (unsigned)n_act * TG;                   // n_act <= ACTMAX: NI * grid < 2^32
    const unsigned i0 = NI * (unsigned)b / (unsigned)grid, i1 = NI * (unsigned)(b + 1) / (unsigned)grid;
    const unsigned G = (i1 - i0) * (NKC / PD);                  // PD-groups of the CTA range
    const unsigned g0 = G * (unsigned)wid / NW, g1 = G * (unsigned)(wid + 1) / NW;
    u0 = (int)(i0 * 64 + g0 * PD); u1 = (int)(i0 * 64 + g1 * PD);
}
// moe-chain FPT: rg_body's cost-weighted SKC cut (+ pool start) on the lane table (lane = local expert: first entry ab,
// passes np, cost base wb, last-pass cost wl; every pass but the last costs wfull). All 32 lanes, converged.
template <int TG, int PD, int NW, int POOL>
DINL void fpt_ranges(int n_act, int wtot, int wfull, int ab, int np, int wb, int wl, int b, int grid, int wid,
                     int& u0o, int& u1o, int& ppo, int n_wq = 0, long long wqc = 0) {
    constexpr unsigned GPE = TG * (NKC / PD), IPU = NKC / PD;
    // unit costs are the compile-time RD_CW classes (8 / 12 / 14; launch_rgx checks cwp): constant divisors only
    auto divc = [&](unsigned x, unsigned c) -> unsigned { return c == 8u ? x / 8u : c == 12u ? x / 12u : x / 14u; };
    const unsigned C = (unsigned)wtot * GPE;                    // <= ACTMAX * 14 * 4096 < 2^24
    auto lane_of_entry = [&](int a) -> int { return 31 - __clz(__ballot_sync(0xffffffffu, np > 0 && ab <= a)); };
    auto ent = [&](unsigned x, int& a, unsigned& cpa, unsigned& cwa) {   // entry holding cost point x < C
        const unsigned xq = x / GPE;
        const int ee = 31 - __clz(__ballot_sync(0xffffffffu, np > 0 && (unsigned)wb <= xq));
        const int abe = __shfl_sync(0xffffffffu, ab, ee), npe = __shfl_sync(0xffffffffu, np, ee);
        const int wbe = __shfl_sync(0xffffffffu, wb, ee), wle = __shfl_sync(0xffffffffu, wl, ee);
        const int p = min((int)divc(xq - (unsigned)wbe, (unsigned)wfull), npe - 1);
        a = abe + p; cpa = (unsigned)(wbe + p * wfull); cwa = (p == npe - 1) ? (unsigned)wle : (unsigned)wfull;
    };
    auto item_of = [&](unsigned x) -> int {                     // nearest item boundary (rg_body's item_of_cost)
        int a; unsigned cpa, cwa;
        ent(min(x, C - 1), a, cpa, cwa);
        const unsigned ic = cwa * IPU;
        const unsigned w = divc((x - cpa * GPE + ic / 2) / IPU, cwa);   // floor(floor(y / IPU) / c) = floor(y / (c IPU))
        return (x >= C) ? n_act * TG : a * TG + (int)min(w, (unsigned)TG);
    };
    auto cost_of = [&](int it) -> unsigned {                    // rg_body's cost_of_item
        const int a = min(it / TG, n_act - 1);
        const int ee = lane_of_entry(a);
        const int abe = __shfl_sync(0xffffffffu, ab, ee), npe = __shfl_sync(0xffffffffu, np, ee);
        const int wbe = __shfl_sync(0xffffffffu, wb, ee), wle = __shfl_sync(0xffffffffu, wl, ee);
        const int p = a - abe;
        const unsigned cpa = (unsigned)(wbe + p * wfull), cwa = (p == npe - 1) ? (unsigned)wle : (unsigned)wfull;
        return (it >= n_act * TG) ? C : cpa * GPE + (unsigned)(it % TG) * cwa * IPU;
    };
    auto grp_of = [&](unsigned x) -> int {                      // rg_body's grp_of_cost
        int a; unsigned cpa, cwa;
        ent(min(x, C - 1), a, cpa, cwa);
        return (x >= C) ? n_act * (int)GPE : a * (int)GPE + (int)divc(x - cpa * GPE + cwa - 1u, cwa);
    };
    const int pool_p = POOL ? item_of((unsigned)((unsigned long long)C * (1000 - POOL) / 1000)) : n_act * TG;
    const unsigned CS = POOL ? cost_of(pool_p) : C;
    const unsigned xa = n_wq ? (unsigned)wm_cut(CS, n_wq, wqc, b, grid) : CS * (unsigned)b / (unsigned)grid;
    const unsigned xb = n_wq ? (unsigned)wm_cut(CS, n_wq, wqc, b + 1, grid) : CS * (unsigned)(b + 1) / (unsigned)grid;
    const int i0 = item_of(xa), i1 = item_of(xb);
    const unsigned x0 = cost_of(i0), x1 = cost_of(i1);
    const int cq = n_wq ? n_wq / grid + (b < n_wq % grid ? 1 : 0) : 0;     // [moe-x] WM: this CTA's warm quads
    const int g0 = cq ? grp_of((unsigned)wm_wsplit(x0, x1, cq, wqc, wid)) : grp_of(x0 + (x1 - x0) * (unsigned)wid / NW);
    const int g1 = cq ? grp_of((unsigned)wm_wsplit(x0, x1, cq, wqc, wid + 1))
                      : grp_of(x0 + (x1 - x0) * (unsigned)(wid + 1) / NW);
    int u0 = (wid == 0) ? i0 * 64 : g0 * PD;
    int u1 = (wid == NW - 1) ? i1 * 64 : g1 * PD;
    u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
    u0o = u0; u1o = u1; ppo = pool_p;
}
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int FUSE,
          int BPF, int WD = 0, typename LATE = FpNone, int WARM = 0>
DINL void rg_body(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
    int* __restrict__ tcnt, float* __restrict__ ssq, const Mul& mul, int cwp,
    const __half* __restrict__ zrow, const int* sm, float* skp, int* su0, int* su1, int* sci,
    const int* done, unsigned long long* __restrict__ desc = nullptr, const int* __restrict__ meta_g = nullptr,
    const int* __restrict__ hcnt = nullptr, int hneed = 0, LATE late = LATE{}, int fp_nact = 0, int fp_ab = 0,
    int fp_np = 0, int fp_ls = 0, int fp_wb = 0, int fp_wl = 0, int fp_wtot = 0, int fp_wfull = 0, const float* sgsa = nullptr, const float* spwp = nullptr,
    int wm_n = 0, const int* wm_t = nullptr) {
    // cwp: stream-K unit cost by n8-tile count, packed (1 tile) | (2 tiles) << 10 | (3-4 tiles) << 20
    constexpr int TG = (KIND == 1 ? 512 : 256) / MT;   // tile groups per expert (power of 2)
    constexpr int CSTR = MT * 32, SSTR = MT * 8;
    constexpr int ISTR_C = NKC * CSTR, ISTR_S = (NKC / 2) * SSTR;
    // BF: bf16 path (k-permuted DQ=3 codes, one E5M3 scale word per lane per chunk pair,
    // natural bf16 B rows, mma.bf16, products = w * 2^-7)
    constexpr int SSTR32 = MT * 32, ISTR_S32 = (NKC / 2) * SSTR32;
    constexpr float GSF = BF ? 128.f : 16384.f;
    const unsigned* sfs32 = reinterpret_cast<const unsigned*>(sfs);
    constexpr int GPE = TG * (NKC / PD);               // PD-groups per expert
    static_assert(PD % 2 == 0 && NKC % PD == 0, "PD");
    const int n_act = (FUSE == 8) ? fp_nact : sm[0];
    // [moe-x] WM: warm quads (4 items x 64 chunks of a warm pass) dealt round-robin over the working CTAs
    constexpr int WQPE = TG / 4;
    static_assert(!WARM || (MT == 2 && NW == 8 && BF && SKC && NTMAX == 2 && (FUSE == 8 || FUSE == 4)), "WM: tier-3 rw3 only");
    const int wm_G = (FUSE == 8) ? (int)gridDim.x - 1 : (int)gridDim.x;
    const int wm_b = (FUSE == 8) ? (int)blockIdx.x - 1 : (int)blockIdx.x;
    const int wm_nq = WARM ? wm_n * WQPE : 0;
    const int wm_cq = (WARM && wm_b >= 0 && wm_nq > 0) ? wm_nq / wm_G + (wm_b < wm_nq % wm_G ? 1 : 0) : 0;
    const bool wm_wg = WARM && (int)(threadIdx.x >> 7) < wm_cq;    // this warpgroup holds warm quads
    const int* cw = sm + 1 + 3 * ACTMAX;      // stream-K unit cost per act entry (from rk0)
    const int* cpw = sm + 1 + 4 * ACTMAX;     // its prefix (n_act + 1 entries)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const int GRID_ = (FUSE == 5 && meta_g != nullptr && __ldcg(meta_g + META_PD) > 0)   // [moe-chain] L1: rgc's cold grid
                      ? min((int)gridDim.x, 2 * (132 - __ldcg(meta_g + META_PD))) : (int)gridDim.x;
    const long long nwt = (long long)GRID_ * NW;
    const long long gw = (long long)blockIdx.x * NW + wid;
    // cost-weighted stream-K over PD-groups: warp w owns cost [C*w/nwt, C*(w+1)/nwt);
    // a cost point x maps to group a*GPE + ceil((x - cpw[a]*GPE) / cw[a]) (a = entry holding x)
    const long long C = (long long)cpw[n_act] * GPE;
    auto grp_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * GPE;
        int lo = 0, hi = n_act - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
        }
        return lo * GPE + (int)(((unsigned)(x - (long long)cpw[lo] * GPE) + (unsigned)cw[lo] - 1u) / (unsigned)cw[lo]);
    };
    int u0, u1;
    // POOL (WD >= 100, permille): the last POOL/1000 of the cost is a dynamic pool of whole items that CTAs
    // grab after their static range (all warps split one item, partials summed in shared memory), so CTAs
    // that stream faster absorb the slower ones' tail.
    constexpr int POOL = (WD >= 100) ? WD : 0;
    int pool_p = 0;
    // SKC: CTA ranges end on item boundaries (cost-weighted, rounded to the nearest item), warps split
    // their CTA's range by cost; items split between warps are summed in shared memory after one
    // __syncthreads (no global partials, fences or arrival atomics).
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    if (SKC) {
        auto item_of_cost = [&](long long x) -> int {       // nearest item boundary
            if (x >= C) return n_act * TG;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
            }
            const unsigned ic = (unsigned)cw[lo] * (NKC / PD);
            const unsigned w = ((unsigned)(x - (long long)cpw[lo] * GPE) + ic / 2) / ic;
            return lo * TG + (int)min(w, (unsigned)TG);
        };
        auto cost_of_item = [&](int it) -> long long {
            if (it >= n_act * TG) return C;
            const int a = it / TG;
            return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
        };
        pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
        const long long CS = POOL ? cost_of_item(pool_p) : C;
        // WD (permille): the first gridDim/2 CTAs (first resident on each SM, scheduled ahead of their SM partner)
        // take (1000 + WD) shares of the cost, the second half (1000 - WD)
        auto cut = [&](int b) -> long long {
            if (WD <= 1 || POOL) return (long long)__double2ll_rd(__ddiv_rn((double)CS * (double)b, (double)GRID_));
            const int h = GRID_ / 2;
            const long long ws = (b <= h) ? (long long)b * (1000 + WD)
                                          : (long long)h * (1000 + WD) + (long long)(b - h) * (1000 - WD);
            const long long wt = (long long)h * (1000 + WD) + (long long)(GRID_ - h) * (1000 - WD);
            return C * ws / wt;
        };
        // WD == 1: CTA b streams range (b * 97) mod grid (97 is coprime to the grids used), so CTAs that share an
        // SM / GPC stream far-apart address ranges
        if constexpr (FUSE == 4 && KIND == 2) {           // rw3c: published by the gate/up kernel
            u0 = su0[wid]; u1 = su1[wid];
            pool_p = sci[1];                                // rw3e: from the descriptor (n_act * TG without pool)
        } else if constexpr (FUSE == 8 && KIND == 1) {    // moe-chain FP / FPT (CTA 0 = publisher)
            if (WARM && n_act == 0) {                     // [moe-x] WM: warm passes only, no cold stream
                u0 = 0; u1 = 0; pool_p = 0;
            } else
            if constexpr (NTMAX == 1 && POOL == 0)
                fp_ranges<TG, PD, NW>(n_act, max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, u0, u1);
            else
                fpt_ranges<TG, PD, NW, POOL>(n_act, fp_wtot, fp_wfull, fp_ab, fp_np, fp_wb, fp_wl,
                                             max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, u0, u1, pool_p,
                                             wm_nq, 4LL * (NKC / PD) * WM_CW);
            if (blockIdx.x == 0) { u0 = 0; u1 = 0; }
            if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
        } else if constexpr (FUSE == 4 && KIND == 1) {    // rw3d: warp-parallel prologue
            int i0_, i1_;
            skc_ranges_wp<TG, PD, NW, POOL>(sm, max((int)blockIdx.x - 1, 0), (int)gridDim.x - 1, wid, i0_, i1_, u0, u1,
                                            &pool_p);                    // rw3j: CTA 0 = publisher
            if (blockIdx.x == 0) { u0 = 0; u1 = 0; }
            if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
        } else {
        const int bp = (WD == 1) ? (int)(((long long)blockIdx.x * 97) % GRID_) : (int)blockIdx.x;
        const bool lcs_ = (FUSE == 5) && (int)blockIdx.x >= GRID_;   // [moe-x] L-C: surplus rgc CTA -> pool only
        const int i0 = lcs_ ? pool_p : item_of_cost(cut(bp));
        const int i1 = lcs_ ? pool_p : item_of_cost(cut(bp + 1));
        if (FUSE == 1 && threadIdx.x == 0) { sci[0] = i0; sci[1] = i1; }
        const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
        u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
        u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
        u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
        if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
        }
    } else {
        u0 = grp_of_cost(C * gw / nwt) * PD; u1 = grp_of_cost(C * (gw + 1) / nwt) * PD;
        if (u0 >= u1) return;
    }
    auto cbase = [&](int item) {
        return codes + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_C + lane;
    };
    auto sbase = [&](int item) {
        return sfs + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S + g;
    };
    auto sbase32 = [&](int item) {
        return sfs32 + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S32 + lane;
    };
    uint4 wq[PD][MT];
    uint4 sq[PD / 2][MT];
    unsigned sq32[PD / 2][MT];
    auto ring_fill = [&](int ua) {
        const uint4* cb = cbase(ua >> 6) + (ua & 63) * CSTR;
#pragma unroll
        for (int p = 0; p < PD; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
        if (BF) {
            const unsigned* sb = sbase32(ua >> 6) + ((ua & 63) >> 1) * SSTR32;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
        } else {
            const uint4* sb = sbase(ua >> 6) + ((ua & 63) >> 1) * SSTR;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw(sb + p * SSTR + mt * 8);
        }
    };
    if constexpr (FUSE == 8 && KIND == 1) {
        if (u0 < u1 && !wm_wg) {                      // [moe-x] WM: a warm warpgroup fills its cold ring after its quads
            const int it0 = u0 >> 6;
            const int ex = fp_ls + 31 - __clz(__ballot_sync(0xffffffffu, fp_np > 0 && fp_ab <= it0 / TG));
            const uint4* cb = codes + ((size_t)ex * TG + (it0 % TG)) * ISTR_C + lane + (u0 & 63) * CSTR;
#pragma unroll
            for (int p = 0; p < PD; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
            const unsigned* sb = sfs32 + ((size_t)ex * TG + (it0 % TG)) * ISTR_S32 + lane + ((u0 & 63) >> 1) * SSTR32;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
        }
    } else
    if (u0 < u1 && !wm_wg) {
        const uint4* cb = cbase(u0 >> 6) + (u0 & 63) * CSTR;
#pragma unroll
        for (int p = 0; p < PD; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
        if (BF) {
            const unsigned* sb = sbase32(u0 >> 6) + ((u0 & 63) >> 1) * SSTR32;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32(sb + p * SSTR32 + mt * 32);
        } else {
            const uint4* sb = sbase(u0 >> 6) + ((u0 & 63) >> 1) * SSTR;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw(sb + p * SSTR + mt * 8);
        }
    }
    if constexpr (FUSE == 8 && KIND == 1) {           // moe-chain FP: tables while the first ring is in flight
        late();
        if (blockIdx.x == 0) rw3_publish_all<MT, PD, NW, POOL>(sm, desc, (int)gridDim.x, WARM ? wm_n : 0);
    }
    if constexpr (FUSE == 4 && KIND == 1) {           // rw3j: CTA 0 publishes for every down-kernel CTA
        if (blockIdx.x == 0) rw3_publish_all<MT, PD, NW, POOL>(sm, desc, (int)gridDim.x);
    }
    // PDL (programmatic dependent launch): everything above reads only rk0's routing
    // and the weights; the B rows (previous kernel's output) are read only after this wait.
    if (PDL && KIND == 2 && (FUSE == 0 || FUSE == 4)) asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (FUSE == 5 && KIND == 2) {   // rw3o; [moe-p6] #3: relaxed poll, then one acquire
        while (ld_rlx32(hcnt) < hneed) __nanosleep(32);
        (void)ld_acq(hcnt);   // the one acquire (ld.acquire keeps ptxas's REDG ssq reductions; fence.acquire does not)
    }
    if constexpr (FUSE == 4 && KIND == 2) asm volatile("griddepcontrol.launch_dependents;");
    if constexpr (WARM) {
        // [moe-x] WM warm phase: this CTA's warm quads j = wm_b + k * wm_G (k-th to warpgroup k & 1), each = 4 items x all
        // 64 chunks of a <= 32-token warm pass; RS-wgmma m64n32k16 per k16 step on the bank's ring + dq3 decode
        if (wm_wg) {
            const int wg = wid >> 2, wiw = wid & 3, wtid = (int)threadIdx.x & 127;
            const unsigned xs0 = wm_smem_u32(skp) + (unsigned)(wg * (WM_XS * WM_NP * 128));
            const int xn = wtid >> 2, c4 = wtid & 3;            // this thread's gather slice: row xn, 32 B quarter c4
            __nv_bfloat16* dstb = reinterpret_cast<__nv_bfloat16*>(dst);
#pragma unroll 1
            for (int k = wg; k < wm_cq; k += 2) {
                const int j = wm_b + k * wm_G, wp = j / WQPE, qq = j % WQPE;
                const int we = (KIND == 1) ? wm_t[1 + 3 * wp] : __ldcg(wm_t + 1 + 3 * wp);
                const int wc = (KIND == 1) ? wm_t[2 + 3 * wp] : __ldcg(wm_t + 2 + 3 * wp);
                const int wo = (KIND == 1) ? wm_t[3 + 3 * wp] : __ldcg(wm_t + 3 + 3 * wp);
                const int item = 4 * qq + wiw;                   // this warp's item of the expert
                const uint4* wcp = codes + ((size_t)we * TG + item) * ISTR_C + lane;
                const unsigned* wsp = sfs32 + ((size_t)we * TG + item) * ISTR_S32 + lane;
                const __nv_bfloat16* xrow = (xn < wc)
                    ? reinterpret_cast<const __nv_bfloat16*>(bsrc) + (size_t)(KIND == 1 ? tok_of_slot[wo + xn] : wo + xn) * HD
                    : nullptr;
                auto x_issue = [&](int kc) {
                    if (kc < NKC && xrow != nullptr) {
                        const unsigned sb = xs0 + (unsigned)((kc % WM_XS) * (WM_NP * 128) + xn * 128);
                        if (KIND == 1) {   // natural x row -> dq3 k order: new 4-byte pair 8b + 4q + c <- old 8c + 2b + q
#pragma unroll
                            for (int bq = 0; bq < 8; bq++) {
                                const int b_ = bq >> 1, q_ = bq & 1, jg = 2 * b_ + q_;
                                wm_cpa4(sb + (unsigned)(((jg ^ (xn & 7)) << 4) + 4 * c4), xrow + kc * 64 + 2 * (8 * c4 + 2 * b_ + q_));
                            }
                        } else {           // rows written in the dq3 k order by the warm gate/up epilogue: 16 B granules
#pragma unroll
                            for (int h = 0; h < 2; h++) {
                                const int jg = c4 + 4 * h;
                                wm_cpa16(sb + (unsigned)((jg ^ (xn & 7)) << 4), xrow + kc * 64 + jg * 8);
                            }
                        }
                    }
                    wm_commit();
                };
                float wacc[MT][WM_NP / 2];
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int i = 0; i < WM_NP / 2; i++) wacc[mt][i] = 0.f;
                unsigned wa[2][MT][4];
                uint4 wwq[PD][MT];
                unsigned wsq[PD / 2][MT];
#pragma unroll
                for (int p = 0; p < PD; p++)
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) wwq[p][mt] = ldw(wcp + p * CSTR + mt * 32);
#pragma unroll
                for (int p = 0; p < PD / 2; p++)
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) wsq[p][mt] = ldw32(wsp + p * SSTR32 + mt * 32);
#pragma unroll
                for (int s = 0; s < WM_XS - 2; s++) x_issue(s);
#pragma unroll 1
                for (int U = 0; U < NKC; U += PD) {
#pragma unroll
                    for (int p = 0; p < PD; p++) {
                        const int kc = U + p;
                        x_issue(kc + WM_XS - 2);     // the stage of kc - 2: its wgmmas retired at kc - 1's second wait<1>
                        wm_cwait<WM_XS - 2>();
                        wm_fence_proxy();
                        wm_bar(1 + wg);
                        const uint64_t db = wm_desc(xs0 + (unsigned)((kc % WM_XS) * (WM_NP * 128)));
                        unsigned sl[MT], sh[MT];
#pragma unroll
                        for (int mt = 0; mt < MT; mt++) {
                            const unsigned S = sfbf(wsq[p >> 1][mt], p & 1);
                            sl[mt] = blo2(S); sh[mt] = bhi2(S);
                        }
#pragma unroll
                        for (int b = 0; b < 4; b++) {
                            wm_wg_wait<1>();
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) {
                                unsigned d[4];
                                dqA<3>(u4c(wwq[p][mt], b), d, mul);
                                wa[b & 1][mt][0] = bmul2u(d[0], sl[mt]); wa[b & 1][mt][1] = bmul2u(d[1], sh[mt]);
                                wa[b & 1][mt][2] = bmul2u(d[2], sl[mt]); wa[b & 1][mt][3] = bmul2u(d[3], sh[mt]);
                            }
                            wm_wg_fence();
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) wm_rs32(wacc[mt], wa[b & 1][mt], db + (uint64_t)(2 * b));
                            wm_wg_commit();
                        }
                        const int u2 = kc + PD;
                        if (u2 < NKC) {
#pragma unroll
                            for (int mt = 0; mt < MT; mt++) wwq[p][mt] = ldw(wcp + u2 * CSTR + mt * 32);
                            if (p & 1) {
#pragma unroll
                                for (int mt = 0; mt < MT; mt++) wsq[p >> 1][mt] = ldw32(wsp + (u2 >> 1) * SSTR32 + mt * 32);
                            }
                        }
                    }
                }
                wm_wg_wait<0>();
                wm_cwait<0>();
                // epilogue on the m64n32 fragment: row g (gate / R0) at i with bit 1 clear, row g + 8 (up / R1) at i + 2,
                // token column 8 (i >> 2) + 2 c + (i & 1)
                const float gse = (sgsa != nullptr) ? sgsa[we] : gs[we] * GSF;
                if (KIND == 1) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        const int ch = (item * MT + mt) * 8 + g, kk = ch & 63;
                        const int pc = (ch & ~63) + 16 * ((kk >> 2) & 3) + 2 * (kk >> 4) + 8 * ((kk >> 1) & 1) + (kk & 1);
#pragma unroll
                        for (int i = 0; i < WM_NP / 2; i++) {
                            if ((i >> 1) & 1) continue;
                            const int pos = 8 * (i >> 2) + 2 * c + (i & 1);
                            if (pos < wc) {
                                const float hg = wacc[mt][i] * gse, hu = wacc[mt][i + 2] * gse;
                                dstb[(size_t)(wo + pos) * HD + pc] = __float2bfloat16_rn(hg / (1.f + __expf(-hg)) * hu);
                            }
                        }
                    }
                } else {
                    float ssl[WM_NP / 4];
#pragma unroll
                    for (int t = 0; t < WM_NP / 4; t++) ssl[t] = 0.f;
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        const int R0 = (item * MT + mt) * 16 + g, R1 = R0 + 8;
                        const float p0 = ((spwp != nullptr) ? spwp[R0] : pw[R0]) * gse;
                        const float p1 = ((spwp != nullptr) ? spwp[R1] : pw[R1]) * gse;
#pragma unroll
                        for (int i = 0; i < WM_NP / 2; i++) {
                            if ((i >> 1) & 1) continue;
                            const int pos = 8 * (i >> 2) + 2 * c + (i & 1), t = 2 * (i >> 2) + (i & 1);
                            const float z0 = wacc[mt][i] * p0, z1 = wacc[mt][i + 2] * p1;
                            if (pos < wc) {
                                dstb[(size_t)(wo + pos) * HD + R0] = __float2bfloat16_rn(z0);
                                dstb[(size_t)(wo + pos) * HD + R1] = __float2bfloat16_rn(z1);
                            }
                            ssl[t] += z0 * z0 + z1 * z1;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < WM_NP / 4; t++) {
                        float v = ssl[t];
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        v += __shfl_xor_sync(0xffffffffu, v, 16);
                        const int pos = 8 * (t >> 1) + 2 * c + (t & 1);
                        if (g == 0 && pos < wc) atomicAdd(ssq + wo + pos, v);
                    }
                }
            }
            if (u0 < u1) {
                ring_fill(u0);
            } else {
#pragma unroll
                for (int p = 0; p < PD; p++)
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) wq[p][mt] = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int p = 0; p < PD / 2; p++)
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) sq32[p][mt] = 0u;
            }
        }
    }
    int pf_item = -1;
    int ready_a = -1;                         // FUSE 2: last act entry whose gate/up output is known complete
    const uint4* pf_c = codes;
    const uint4* pf_s = sfs;
    const unsigned* pf_s32 = sfs32;
    float acc[MT][NTMAX][4];
    const uint4* brow[NTMAX];                 // per-lane B row (token/slot row, or the zero row)
    int cur_item = -1, cnt = 0, off = 0, NT = 1;
    float gsc = 0.f;
    const uint4* bs4 = reinterpret_cast<const uint4*>(bsrc);
    const uint4* zr4 = reinterpret_cast<const uint4*>(zrow) + c * 2;

    auto body = [&](auto ntc, int u) {
        constexpr int NTc = decltype(ntc)::value;
        constexpr bool STEPB = (NTc > 2) || (PD >= 8 && NTc > 1);  // [ag-top3-s6] 0-spill across all _s4_ rgx_kernel templates (leaves d16 Tier-1 NTM=1 bit-identical)
        const int kc0 = u & 63;
        const uint4* bb[NTc];                      // chunk-group bases: per-chunk offsets are immediates
#pragma unroll
        for (int nt = 0; nt < NTc; nt++) bb[nt] = brow[nt] + kc0 * 8;
        const bool rf = (u + PD < u1);             // next group exists (u1 is a multiple of PD)
        // moe-stream lean refill: the warp's last group re-reads the L2-resident tensor head instead of predicating
        // every refill (ptxas re-materialised the refill addresses under the per-unit predicate)
        // (unpooled kernels only: in a pooled kernel every pool item's last group would issue dummy loads that the next
        // item's ring_fill() must wait for: d32 / v16 +1..2 us, rw5s_a courts)
        constexpr bool LEANR = (POOL == 0 || FUSE == 5);
        const uint4* wbase = (LEANR && !rf) ? codes + lane : pf_c + ((u + PD) & 63) * CSTR;
        const uint4* sbase_ = (LEANR && !rf) ? sfs + g : pf_s + (((u + PD) & 63) >> 1) * SSTR;
        const unsigned* sbase32_ = (LEANR && !rf) ? sfs32 + lane : pf_s32 + (((u + PD) & 63) >> 1) * SSTR32;
        constexpr int NCH = STEPB ? 1 : NTc;
        uint4 bnx[NCH][2];                         // BPF: B fragments of the next unit (one ahead)
#pragma unroll
        for (int p = 0; p < PD; p++) {
            uint4 bq[NCH][2];
            if (!STEPB) {
                if (BPF) {
                    if (p == 0) {
#pragma unroll
                        for (int nt = 0; nt < NCH; nt++) {
                            bnx[nt][0] = ldb(bb[nt]);
                            bnx[nt][1] = ldb(bb[nt] + 1);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < NCH; nt++) { bq[nt][0] = bnx[nt][0]; bq[nt][1] = bnx[nt][1]; }
                    if (p + 1 < PD) {
#pragma unroll
                        for (int nt = 0; nt < NCH; nt++) {
                            bnx[nt][0] = ldb(bb[nt] + (p + 1) * 8);
                            bnx[nt][1] = ldb(bb[nt] + (p + 1) * 8 + 1);
                        }
                    }
                } else {
#pragma unroll
                for (int nt = 0; nt < NCH; nt++) {
                    bq[nt][0] = ldb(bb[nt] + p * 8);
                    bq[nt][1] = ldb(bb[nt] + p * 8 + 1);
                }
                }
            }
            unsigned bsl[BF ? MT : 1], bsh[BF ? MT : 1];
            if (BF) {
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned S = sfbf(sq32[p >> 1][mt], p & 1);
                    bsl[mt] = blo2(S); bsh[mt] = bhi2(S);
                }
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                uint2 bs[STEPB ? NTc : 1];
                if (STEPB) {
#pragma unroll
                    for (int nt = 0; nt < NTc; nt++)
                        bs[nt] = ldb64(reinterpret_cast<const uint2*>(bb[nt] + p * 8) + b);
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned t = u4c(wq[p][mt], b);
                    unsigned a0, a1, a2, a3;
                    if (BF) {
                        unsigned d[4];
                        dqA<3>(t, d, mul);
                        a0 = bmul2u(d[0], bsl[BF ? mt : 0]); a1 = bmul2u(d[1], bsh[BF ? mt : 0]);
                        a2 = bmul2u(d[2], bsl[BF ? mt : 0]); a3 = bmul2u(d[3], bsh[BF ? mt : 0]);
                    } else {
                    const unsigned s16 = u4c(sq[p >> 1][mt], (p & 1) * 2 + (b >> 1));
                    unsigned d[4];
                    dqA<2>(t, d, mul);
                    const unsigned s2 = sfcvt((unsigned short)(s16 >> ((b & 1) * 16)));
                    const unsigned sl = hlo2(s2), sh = hhi2(s2);
                    a0 = hmul2u(d[0], sl); a1 = hmul2u(d[1], sh);
                    a2 = hmul2u(d[2], sl); a3 = hmul2u(d[3], sh);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTc; nt++) {
                        unsigned b0, b1;
                        if (STEPB) {
                            b0 = bs[STEPB ? nt : 0].x;
                            b1 = bs[STEPB ? nt : 0].y;
                        } else {
                            const uint4& bv = bq[STEPB ? 0 : nt][b >> 1];
                            b0 = (b & 1) ? bv.z : bv.x;
                            b1 = (b & 1) ? bv.w : bv.y;
                        }
                        if (BF) mma16816bf(acc[mt][nt], a0, a1, a2, a3, b0, b1);
                        else mma16816(acc[mt][nt], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if (LEANR || rf) {                     // refill slot p with unit u + PD + p (lean: unconditional)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(wbase + p * CSTR + mt * 32);
                if (p & 1) {
                    if (BF) {
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
                            sq32[p >> 1][mt] = ldw32(sbase32_ + (p >> 1) * SSTR32 + mt * 32);
                    } else {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
                        sq[p >> 1][mt] = ldw(sbase_ + (p >> 1) * SSTR + mt * 8);
                    }
                }
            }
        }
    };

    int pend0 = -1, pend1 = -1, pov0 = 0, pov1 = 0;
    // epilogue for a completed item (acc holds its full K sums)
    auto epi = [&](int item) {
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = (sgsa != nullptr) ? sgsa[sm[1 + a]] : gs[sm[1 + a]] * GSF;
        if (KIND == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int T = tg * MT + mt;
                const int nb = (T >> 3) * 64 + (g >> 1) * 16 + ((T >> 1) & 3) * 4 + (T & 1) * 2 + (g & 1);
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < nte) {
#pragma unroll
                        for (int l = 0; l < 2; l++) {
                            const int pos = nt * 8 + 2 * c + l;
                            if (pos < cnt_e) {
                                const float hg = acc[mt][nt][l] * gs_e, hu = acc[mt][nt][2 + l] * gs_e;
                                const float v = hg / (1.f + __expf(-hg)) * hu;
                                if (BF)
                                    reinterpret_cast<__nv_bfloat16*>(dst)[(size_t)(off_e + pos) * HD + T * 8 + g] =
                                        __float2bfloat16_rn(v);
                                else
                                dst[(size_t)(off_e + pos) * HD + nb] = __float2half_rn(v);
                            }
                        }
                    }
            }
        } else {
            float ssl[NTMAX][2];
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++) { ssl[nt][0] = 0.f; ssl[nt][1] = 0.f; }
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int R0 = (tg * MT + mt) * 16 + g, R1 = R0 + 8;
                const float p0 = ((spwp != nullptr) ? spwp[R0] : pw[R0]) * gs_e, p1 = ((spwp != nullptr) ? spwp[R1] : pw[R1]) * gs_e;
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < nte) {
#pragma unroll
                        for (int l = 0; l < 2; l++) {
                            const int pos = nt * 8 + 2 * c + l;
                            const float z0 = acc[mt][nt][l] * p0, z1 = acc[mt][nt][2 + l] * p1;
                            if (pos < cnt_e) {
                                if (BF) {
                                    __nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(dst);
                                    db[(size_t)(off_e + pos) * HD + R0] = __float2bfloat16_rn(z0);
                                    db[(size_t)(off_e + pos) * HD + R1] = __float2bfloat16_rn(z1);
                                } else {
                                dst[(size_t)(off_e + pos) * HD + R0] = __float2half_rn(z0);
                                dst[(size_t)(off_e + pos) * HD + R1] = __float2half_rn(z1);
                                }
                            }
                            ssl[nt][l] += z0 * z0 + z1 * z1;
                        }
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        float v = ssl[nt][l];
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        v += __shfl_xor_sync(0xffffffffu, v, 16);
                        const int pos = nt * 8 + 2 * c + l;
                        if (g == 0 && pos < cnt_e) atomicAdd(ssq + off_e + pos, v);
                    }
                }
        }
    };

    // ZF (down GEMM only): z += acc * gs * (1+w) by fp32 vector reductions into a zeroed z buffer (dst as
    // float rows by slot); z is linear in the K partial sums, so split items need no fixup and the per-slot
    // sum of squares moves to rk3z. A 4x4 lane transpose (lanes 4 apart) turns each lane's (R0, R1) x
    // (2 tokens) values into 4 consecutive rows of one token -> one red.add.v4 per (mt, nt).
    auto epiZ = [&](int item) {
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = (sgsa != nullptr) ? sgsa[sm[1 + a]] : gs[sm[1 + a]] * GSF;
        const int k = g & 3;
        float* zf = reinterpret_cast<float*>(dst);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int R0 = (tg * MT + mt) * 16 + g;
            const float p0 = pw[R0] * gs_e, p1 = pw[R0 + 8] * gs_e;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
                    float a0 = acc[mt][nt][0] * p0, a1 = acc[mt][nt][1] * p0;
                    float a2 = acc[mt][nt][2] * p1, a3 = acc[mt][nt][3] * p1;
                    {
                        const float s0 = (k & 2) ? a0 : a2, s1 = (k & 2) ? a1 : a3;
                        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 8);
                        const float r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
                        if (k & 2) { a0 = r0; a1 = r1; } else { a2 = r0; a3 = r1; }
                    }
                    {
                        const float s0 = (k & 1) ? a0 : a1, s1 = (k & 1) ? a2 : a3;
                        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4);
                        const float r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
                        if (k & 1) { a0 = r0; a2 = r1; } else { a1 = r0; a3 = r1; }
                    }
                    const int pos = nt * 8 + 2 * c + (k & 1);
                    if (pos < cnt_e) {
                        const float v[4] = {a0, a1, a2, a3};
                        red4(zf + (size_t)(off_e + pos) * HD + (tg * MT + mt) * 16 + (k >> 1) * 8 + (g & 4), v);
                    }
                }
        }
    };

#pragma unroll 1
    for (int u = u0; u < u1; u += PD) {
        const int item = u >> 6;
        if (item != cur_item) {
            cur_item = item;
            const int a = item / TG;
            if (FUSE == 2 && a != ready_a) {               // gate/up rows of this entry complete?
                while (ld_acq(done + a) < 512 / MT) __nanosleep(32);
                ready_a = a;
            }
            cnt = sm[1 + ACTMAX + a];
            off = sm[1 + 2 * ACTMAX + a];
            NT = (cnt + 7) >> 3;
            gsc = gs[sm[1 + a]] * GSF;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++) {
                const int pos = nt * 8 + g;
                brow[nt] = (pos < cnt)
                    ? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
                    : zr4;
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
        }
        if (L2P > 0 && lane == 0 && u + L2P < u1) {     // DRAM run-ahead into L2
            const int up = u + L2P, ip = up >> 6;
            l2pf(cbase(ip) - lane + (up & 63) * CSTR, PD * CSTR * 16);
            l2pf(sbase(ip) - g + ((up & 63) >> 1) * SSTR, (PD / 2) * SSTR * 16);
        }
        const int un = u + PD;
        if (un < u1 && (un >> 6) != pf_item) {
            pf_item = un >> 6;
            pf_c = cbase(pf_item);
            if (BF) pf_s32 = sbase32(pf_item);
            else pf_s = sbase(pf_item);
        }
        if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
        else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
        else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);

        if (((u + PD) & 63) != 0 && u + PD < u1) continue;
        // ---- item done (or range end)
        if (ZF && KIND == 2) {
            epiZ(item);
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            continue;
        }
        const int istart = item << 6;
        if (istart >= u0 && istart + 64 <= u1) {           // whole item in this warp: direct
            epi(item);
            continue;
        }
        if (SKC) {                                         // shared item: park the partial in smem
            float* q = skp + ((SKC ? wid : 0) * 2 + (istart < u0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < NT)
                        *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                            make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
            continue;
        }
        // split item: fire-and-forget fp32 partials now; the fence + arrival count are
        // deferred to after the stream loop so they never drain the in-flight weight ring
        float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < NT) red4(pp + (mt * NTMAX + nt) * 128, acc[mt][nt]);
        const int ov = min(u1, istart + 64) - max(u0, istart);
        if (istart < u0) { pend0 = item; pov0 = ov; } else { pend1 = item; pov1 = ov; }
    }
    if (SKC) {
        // the owner of a shared item = the warp holding its last unit; it is that warp's FIRST item
        __syncthreads();
        if (u0 < u1 && (u0 & 63) != 0 && ((u0 >> 6) << 6) + 64 <= u1) {
            const int item = u0 >> 6, istart = item << 6;
            const int ntk = (sm[1 + ACTMAX + item / TG] + 7) >> 3;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            for (int w = wid; w >= 0; w--) {
                const int a0 = su0[w], a1 = su1[w];
                if (a0 >= a1) continue;
                if (a1 <= istart) break;
                const float* q = skp + ((SKC ? w : 0) * 2 + (istart < a0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
                        if (nt < ntk) {
                            const float4 v = *reinterpret_cast<const float4*>(q + (mt * NTMAX + nt) * 128);
                            acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y; acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
                        }
            }
            epi(item);
        }
        if (POOL) {
            constexpr int UPW = NKC / NW;                  // units per warp of a pool item
            static_assert(!POOL || UPW % PD == 0, "pool split");
            int* qc = const_cast<int*>(done);
            const int NI = n_act * TG;
            if constexpr (FUSE == 4 && KIND == 2) {        // rw3e: act entries of the pool items (after the PDL wait)
                int* smw = const_cast<int*>(sm);
                for (int a = pool_p / TG + (int)threadIdx.x; a < n_act; a += NW * 32) {
                    smw[1 + a] = __ldcg(meta_g + 1 + a);
                    smw[1 + ACTMAX + a] = __ldcg(meta_g + 1 + ACTMAX + a);
                    smw[1 + 2 * ACTMAX + a] = __ldcg(meta_g + 1 + 2 * ACTMAX + a);
                }
            }
            for (;;) {
                __syncthreads();                           // parked partials of the previous item consumed
                if (threadIdx.x == 0) sci[0] = pool_p + atomicAdd(qc, 1);
                __syncthreads();
                const int it = sci[0];
                if (it >= NI) {
                    if constexpr (FUSE == 5 && KIND == 2) {   // [moe-p6] LX: pool drained -> hflag[3] (relaxed: a hint;
                        if (threadIdx.x == 0 && it == NI)   // correctness never depends on it, residents drain the pool)
                            asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(const_cast<int*>(hcnt) + 2), "r"(1) : "memory");
                    }
                    break;
                }
                u0 = it * 64 + wid * UPW;
                u1 = u0 + UPW;
                ring_fill(u0);
                {
                    const int a = it / TG;
                    cnt = sm[1 + ACTMAX + a];
                    off = sm[1 + 2 * ACTMAX + a];
                    NT = (cnt + 7) >> 3;
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++) {
                        const int pos = nt * 8 + g;
                        brow[nt] = (pos < cnt)
                            ? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
                            : zr4;
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                            for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
                    pf_c = cbase(it);
                    if (BF) pf_s32 = sbase32(it); else pf_s = sbase(it);
                }
#pragma unroll 1
                for (int u = u0; u < u1; u += PD) {
                    if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
                    else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
                    else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);
                }
                float* q = skp + (wid * 2) * SKP + lane * 4;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
                        if (nt < NT)
                            *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                                make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                __syncthreads();
                if (wid == 0) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
                            if (nt < NT) {
                                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                                for (int w = 0; w < NW; w++) {
                                    const float4 x4 = *reinterpret_cast<const float4*>(
                                        skp + (w * 2) * SKP + lane * 4 + (mt * NTMAX + nt) * 128);
                                    v.x += x4.x; v.y += x4.y; v.z += x4.z; v.w += x4.w;
                                }
                                acc[mt][nt][0] = v.x; acc[mt][nt][1] = v.y; acc[mt][nt][2] = v.z; acc[mt][nt][3] = v.w;
                            }
                    epi(it);
                }
            }
        }
        return;
    }
    // ---- stream-K fixup: each contributor adds its unit overlap; whoever completes 64 is last.
    // One fence, then both arrival atomics back to back so their round trips overlap.
    if (pend0 < 0 && pend1 < 0) return;
    __threadfence();
    __syncwarp();
    int old0 = 0, old1 = 0;
    if (lane == 0) {
        if (pend0 >= 0) old0 = atomicAdd(tcnt + pend0, pov0);
        if (pend1 >= 0) old1 = atomicAdd(tcnt + pend1, pov1);
    }
    old0 = __shfl_sync(0xffffffffu, old0, 0);
    old1 = __shfl_sync(0xffffffffu, old1, 0);
    const bool last0 = pend0 >= 0 && old0 + pov0 == 64, last1 = pend1 >= 0 && old1 + pov1 == 64;
    if (!last0 && !last1) return;
    __threadfence();
#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (!(k ? last1 : last0)) continue;
        const int item = k ? pend1 : pend0;
        const int a = item / TG;
        const int ntk = (sm[1 + ACTMAX + a] + 7) >> 3;
        float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < ntk) {
                    float* q = pp + (mt * NTMAX + nt) * 128;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[mt][nt][j] = __ldcg(q + j);
                        __stcg(q + j, 0.f);
                    }
                }
        if (lane == 0) tcnt[item] = 0;
        epi(item);
    }
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
__global__ void __launch_bounds__(NW * 32, OCC) rg_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
    int* __restrict__ tcnt, float* __restrict__ ssq, Mul mul, int cwp,
    const __half* __restrict__ zrow) {
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    __shared__ int sm[META_N];
    __shared__ __align__(16) float skp[SKC ? NW : 1][2][SKP];
    __shared__ int su0[SKC ? NW : 1], su1[SKC ? NW : 1];
    __shared__ int sgrab[2];
    // PDL: rg<1> depends on rk0 for everything (routing, x rows) -> wait first; only then let
    // our own dependent (rg<2>, which reads rk0's meta in its prologue) launch.
    if (PDL && KIND == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = meta[i];
    __syncthreads();
    if (sm[0] == 0) return;
    rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 0, BPF, WD>(
        codes, sfs, gs, pw, tok_of_slot, bsrc, dst, part, tcnt, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, sgrab, meta + META_H + KIND - 1);
}

// fused gate/up + down (SKC, bf16): each CTA runs its gate/up range, publishes its finished item
// range per act entry (done[a] += items; all writers fenced before the CTA barrier), then runs its
// down range; a warp starts an entry's down items only once done[a] counts all its gate/up items.
// All CTAs must be co-resident (launch_rgf checks occupancy) since down-phase warps spin.
template <int NW, int OCC, int MT, int PD, int L2P, int NTMAX>
__global__ void __launch_bounds__(NW * 32, OCC) rgf_kernel(
    const uint4* __restrict__ c13, const uint4* __restrict__ s13, const uint4* __restrict__ c2,
    const uint4* __restrict__ s2, const float* __restrict__ gs13, const float* __restrict__ gs2,
    const float* __restrict__ pw, const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ x, __half* __restrict__ interb, __half* __restrict__ zb,
    float* __restrict__ ssq, int* __restrict__ done, Mul mul, int cwp, const __half* __restrict__ zrow) {
    constexpr int SKP = MT * NTMAX * 128;
    __shared__ int sm[META_N];
    __shared__ __align__(16) float skp[NW][2][SKP];
    __shared__ int su0[NW], su1[NW];
    __shared__ int sci[2];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = meta[i];
    __syncthreads();
    const int n_act = sm[0];
    if (n_act == 0) return;
    rg_body<1, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 1, 1>(
        c13, s13, gs13, pw, tok_of_slot, x, interb, nullptr, nullptr, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, sci, nullptr);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr int TG1 = 512 / MT;
        int it = sci[0];
        const int i1 = sci[1];
        while (it < i1) {
            const int a = it / TG1, e = min(i1, (a + 1) * TG1);
            atomicAdd(done + a, e - it);
            it = e;
        }
    }
    rg_body<2, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 2, 1>(
        c2, s2, gs2, pw, tok_of_slot, interb, zb, nullptr, nullptr, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, nullptr, done);
}

// RTE: GEMM kernel that recomputes the routing tables itself (no rk0 launch). KIND 1: CTA 0 also writes
// slot_of_route (for rk3), zeroes the per-slot sum of squares (for KIND 2) and publishes meta (hot rows
// for the hot mainloop). KIND 2 needs nothing from KIND 1 until its B rows: its prologue (routing, weight
// ring) overlaps KIND 1's tail under PDL.
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int NTMAX, int BPF>
__global__ void __launch_bounds__(NW * 32, OCC) rgr_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ ids, int* __restrict__ meta_out,
    int* __restrict__ sor_out, const __half* __restrict__ bsrc, __half* __restrict__ dst,
    float* __restrict__ ssq, Mul mul, int cwp, const __half* __restrict__ zrow,
    int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
    constexpr int SKP = MT * NTMAX * 128;
    __shared__ int sm[META_H];
    __shared__ int stos[KIND == 1 ? 2048 : 1];
    __shared__ __align__(16) float skp[NW][2][SKP];
    __shared__ int su0[NW], su1[NW];
    asm volatile("griddepcontrol.launch_dependents;");
    route_cta<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos,
                       (KIND == 1 && blockIdx.x == 0) ? sor_out : nullptr);
    if (KIND == 1 && blockIdx.x == 0) {
        for (int i = threadIdx.x; i < META_H; i += NW * 32) meta_out[i] = sm[i];
        for (int i = threadIdx.x; i < ACTMAX; i += NW * 32) meta_out[META_H + i] = 0;
        for (int i = threadIdx.x; i < n_routes; i += NW * 32) ssq[i] = 0.f;
    }
    if (sm[0] == 0) return;
    rg_body<KIND, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 0, BPF>(
        codes, sfs, gs, pw, KIND == 1 ? stos : nullptr, bsrc, dst, nullptr, nullptr, ssq, mul, cwp, zrow, sm,
        &skp[0][0][0], su0, su1, nullptr, nullptr);
}

// ---------------------------------------------------------------------------------------------------------
// PERSISTENT pipeline (one launch per call, bf16, CTA-aligned stream-K): every CTA builds the routing tables in
// shared memory (route_cta, deterministic), streams its gate/up range, issues its down-phase weight ring BEFORE
// its gate/up tail, meets the grid at one barrier (the intermediate rows complete), streams its down range
// (z rows bf16, no sum-of-squares atomics), meets the grid again, and CTA b finalizes token b
// (per-slot sum of squares from the z rows, rsqrt norm, routing-weighted sum -> out). All CTAs co-resident.
DINL void grid_sync(int* gbar, int nblk) {       // gbar[0] arrivals (self-resetting), gbar[1] generation
    __syncthreads();
    if (threadIdx.x == 0) {
        const int gen = ld_acq(gbar + 1);
        __threadfence();
        if (atomicAdd(gbar, 1) == nblk - 1) {
            atomicExch(gbar, 0);
            __threadfence();
            atomicAdd(gbar + 1, 1);
        } else {
            while (ld_acq(gbar + 1) == gen) __nanosleep(20);
        }
        __threadfence();
    }
    __syncthreads();
}

DINL unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template <int NW, int OCC, int MT, int PD, int NTMAX>
__global__ void __launch_bounds__(NW * 32, OCC) rgp_kernel(
    const uint4* __restrict__ c13, const unsigned* __restrict__ s13, const uint4* __restrict__ c2,
    const unsigned* __restrict__ s2, const float* __restrict__ gs13, const float* __restrict__ gs2,
    const float* __restrict__ pw, const int* __restrict__ ids, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ interb, __nv_bfloat16* __restrict__ zb,
    __nv_bfloat16* __restrict__ out, int* __restrict__ gbar, Mul mul, int cwp, const __half* __restrict__ zrow,
    int n_routes, int rcap, int TK, int ls, int lc, int tpp, int M, unsigned long long* __restrict__ tsb) {
    extern __shared__ __align__(16) unsigned char dsm[];
    // tsb (optional): per-CTA globaltimer stamps [start, routed, loop1, prologue2, tail1, sync1, loop2, tail2,
    // sync2, end] written by thread 0
    auto stamp = [&](int i) { if (tsb != nullptr && threadIdx.x == 0) tsb[blockIdx.x * 10 + i] = gtime(); };
    stamp(0);
    constexpr int SKP = MT * NTMAX * 128;
    constexpr int CSTR = MT * 32, SSTR = MT * 32;
    constexpr int ISTR_C = NKC * CSTR, ISTR_S = (NKC / 2) * SSTR;
    static_assert(PD % 2 == 0 && NKC % PD == 0, "PD");
    float* skp = reinterpret_cast<float*>(dsm);                    // [NW][2][SKP] parked split partials
    int* sm = reinterpret_cast<int*>(skp + NW * 2 * SKP);          // [META_H] routing table
    int* stos = sm + META_H;                                       // [rcap] token of slot
    int* ssor = stos + rcap;                                       // [rcap] slot of route
    int* su = ssor + rcap;                                         // [2 phases][2][NW] warp ranges
    float* red = reinterpret_cast<float*>(su + 4 * NW);           // [NW][16] finalize reduction
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    route_cta<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, 0, sm, stos, ssor);
    stamp(1);
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;
    const int* cpw = sm + 1 + 4 * ACTMAX;
    uint4 wq[PD][MT];
    unsigned sq[PD / 2][MT];
    float acc[MT][NTMAX][4];
    const uint4* zr4 = reinterpret_cast<const uint4*>(zrow) + c * 2;

    // CTA-aligned stream-K range of this warp in phase K (sets su for the owner pass)
    auto range = [&](auto kc, int& u0, int& u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        constexpr int GPE = TG * (NKC / PD);
        const long long C = (long long)cpw[n_act] * GPE;
        auto grp_of_cost = [&](long long xc) -> int {
            if (xc >= C) return n_act * GPE;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= xc) lo = mid; else hi = mid - 1;
            }
            return lo * GPE + (int)((xc - (long long)cpw[lo] * GPE + cw[lo] - 1) / cw[lo]);
        };
        auto item_of_cost = [&](long long xc) -> int {
            if (xc >= C) return n_act * TG;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= xc) lo = mid; else hi = mid - 1;
            }
            const long long ic = (long long)cw[lo] * (NKC / PD);
            const long long w = (xc - (long long)cpw[lo] * GPE + ic / 2) / ic;
            return lo * TG + (int)min(w, (long long)TG);
        };
        auto cost_of_item = [&](int it) -> long long {
            if (it >= n_act * TG) return C;
            const int a = it / TG;
            return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
        };
        const int i0 = item_of_cost(C * blockIdx.x / gridDim.x);
        const int i1 = item_of_cost(C * (blockIdx.x + 1) / gridDim.x);
        const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
        u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
        u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
        u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
        if (lane == 0) { su[(K - 1) * 2 * NW + wid] = u0; su[(K - 1) * 2 * NW + NW + wid] = u1; }
    };
    auto cbase = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        return (K == 1 ? c13 : c2) + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_C + lane;
    };
    auto sbase = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        return (K == 1 ? s13 : s2) + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S + lane;
    };
    auto prologue = [&](auto kc, int u0, int u1) {
        if (u0 >= u1) return;
        const uint4* cb = cbase(kc, u0 >> 6) + (u0 & 63) * CSTR;
        const unsigned* sb = sbase(kc, u0 >> 6) + ((u0 & 63) >> 1) * SSTR;
#pragma unroll
        for (int p = 0; p < PD; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
#pragma unroll
        for (int p = 0; p < PD / 2; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw32(sb + p * SSTR + mt * 32);
    };
    // epilogue of a completed item (acc holds its full K sums)
    auto epi = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = (K == 1 ? gs13 : gs2)[sm[1 + a]] * 128.f;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int T = tg * MT + mt;
            const int R0 = T * 16 + g;
            const float p0 = (K == 1) ? gs_e : pw[R0] * gs_e, p1 = (K == 1) ? gs_e : pw[R0 + 8] * gs_e;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int pos = nt * 8 + 2 * c + l;
                        if (pos < cnt_e) {
                            const float h0 = acc[mt][nt][l] * p0, h1 = acc[mt][nt][2 + l] * p1;
                            if (K == 1) {
                                interb[(size_t)(off_e + pos) * HD + T * 8 + g] =
                                    __float2bfloat16_rn(h0 / (1.f + __expf(-h0)) * h1);
                            } else {
                                zb[(size_t)(off_e + pos) * HD + R0] = __float2bfloat16_rn(h0);
                                zb[(size_t)(off_e + pos) * HD + R0 + 8] = __float2bfloat16_rn(h1);
                            }
                        }
                    }
                }
        }
    };
    auto loop = [&](auto kc, int u0, int u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        const uint4* bs4 = reinterpret_cast<const uint4*>(K == 1 ? x : interb);
        int cur_item = -1, NT = 1, pf_item = -1;
        const uint4* pf_c = c13;
        const unsigned* pf_s = s13;
        const uint4* brow[NTMAX];
        auto body = [&](auto ntc, int u) {
            constexpr int NTc = decltype(ntc)::value;
            const int kc0 = u & 63;
            const uint4* bb[NTc];
#pragma unroll
            for (int nt = 0; nt < NTc; nt++) bb[nt] = brow[nt] + kc0 * 8;
            const bool rf = (u + PD < u1);
            const uint4* wbase = pf_c + ((u + PD) & 63) * CSTR;
            const unsigned* sbase_ = pf_s + (((u + PD) & 63) >> 1) * SSTR;
#pragma unroll
            for (int p = 0; p < PD; p++) {
                uint4 bq[NTc][2];
#pragma unroll
                for (int nt = 0; nt < NTc; nt++) {
                    bq[nt][0] = ldb(bb[nt] + p * 8);
                    bq[nt][1] = ldb(bb[nt] + p * 8 + 1);
                }
                unsigned bsl[MT], bsh[MT];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned S = sfbf(sq[p >> 1][mt], p & 1);
                    bsl[mt] = blo2(S); bsh[mt] = bhi2(S);
                }
#pragma unroll
                for (int b = 0; b < 4; b++) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        unsigned d[4];
                        dqA<3>(u4c(wq[p][mt], b), d, mul);
                        const unsigned a0 = bmul2u(d[0], bsl[mt]), a1 = bmul2u(d[1], bsh[mt]);
                        const unsigned a2 = bmul2u(d[2], bsl[mt]), a3 = bmul2u(d[3], bsh[mt]);
#pragma unroll
                        for (int nt = 0; nt < NTc; nt++) {
                            const uint4& bv = bq[nt][b >> 1];
                            mma16816bf(acc[mt][nt], a0, a1, a2, a3, (b & 1) ? bv.z : bv.x, (b & 1) ? bv.w : bv.y);
                        }
                    }
                }
                if (rf) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(wbase + p * CSTR + mt * 32);
                    if (p & 1) {
#pragma unroll
                        for (int mt = 0; mt < MT; mt++) sq[p >> 1][mt] = ldw32(sbase_ + (p >> 1) * SSTR + mt * 32);
                    }
                }
            }
        };
#pragma unroll 1
        for (int u = u0; u < u1; u += PD) {
            const int item = u >> 6;
            if (item != cur_item) {
                cur_item = item;
                const int a = item / TG;
                const int cnt = sm[1 + ACTMAX + a], off = sm[1 + 2 * ACTMAX + a];
                NT = (cnt + 7) >> 3;
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++) {
                    const int pos = nt * 8 + g;
                    brow[nt] = (pos < cnt) ? bs4 + (size_t)(K == 1 ? stos[off + pos] : off + pos) * (HD / 8) + c * 2
                                           : zr4;
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            }
            const int un = u + PD;
            if (un < u1 && (un >> 6) != pf_item) {
                pf_item = un >> 6;
                pf_c = cbase(kc, pf_item);
                pf_s = sbase(kc, pf_item);
            }
            if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
            else body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
            if (((u + PD) & 63) != 0 && u + PD < u1) continue;
            const int istart = item << 6;
            if (istart >= u0 && istart + 64 <= u1) { epi(kc, item); continue; }
            float* q = skp + (wid * 2 + (istart < u0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < NT)
                        *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                            make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
        }
    };
    // owners: the warp holding a shared item's last unit sums the parked partials (its FIRST item)
    auto tail = [&](auto kc, int u0, int u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        __syncthreads();
        if (u0 < u1 && (u0 & 63) != 0) {
            const int item = u0 >> 6, istart = item << 6;
            if (istart + 64 <= u1) {
                const int ntk = (sm[1 + ACTMAX + item / TG] + 7) >> 3;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
                for (int w = wid; w >= 0; w--) {
                    const int a0 = su[(K - 1) * 2 * NW + w], a1 = su[(K - 1) * 2 * NW + NW + w];
                    if (a0 >= a1) continue;
                    if (a1 <= istart) break;
                    const float* q = skp + (w * 2 + (istart < a0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
                            if (nt < ntk) {
                                const float4 v = *reinterpret_cast<const float4*>(q + (mt * NTMAX + nt) * 128);
                                acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y;
                                acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
                            }
                }
                epi(kc, item);
            }
        }
    };
    if (n_act > 0) {
        using I1 = std::integral_constant<int, 1>;
        using I2 = std::integral_constant<int, 2>;
        int u0a, u1a, u0b, u1b;
        range(I1{}, u0a, u1a);
        prologue(I1{}, u0a, u1a);
        loop(I1{}, u0a, u1a);
        stamp(2);
        range(I2{}, u0b, u1b);
        prologue(I2{}, u0b, u1b);          // down-phase weights stream in under the gate/up tail + barrier
        stamp(3);
        tail(I1{}, u0a, u1a);
        stamp(4);
        grid_sync(gbar, gridDim.x);        // every intermediate row complete
        stamp(5);
        loop(I2{}, u0b, u1b);
        stamp(6);
        tail(I2{}, u0b, u1b);
        stamp(7);
        grid_sync(gbar, gridDim.x);        // every z row complete
        stamp(8);
    }
    // finalize: CTA b -> tokens b, b + grid, ...; thread -> 16 columns
    const int c0 = threadIdx.x * 16;
    for (int t = blockIdx.x; t < M; t += gridDim.x) {
        float o[16];
#pragma unroll
        for (int i = 0; i < 16; i++) o[i] = 0.f;
        for (int j = 0; j < TK; j++) {
            const int s = ssor[t * TK + j];
            float ss = 0.f;
            if (s >= 0) {
                const uint4* zp = reinterpret_cast<const uint4*>(zb + (size_t)s * HD + c0);
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const uint4 v = zp[q];
                    const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[i]));
                        ss += f.x * f.x + f.y * f.y;
                    }
                }
            }
#pragma unroll
            for (int ofs = 16; ofs > 0; ofs >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, ofs);
            if (lane == 0) red[wid * 16 + j] = ss;
        }
        __syncthreads();
        for (int j = 0; j < TK; j++) {
            const int s = ssor[t * TK + j];
            if (s < 0) continue;
            float ss = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) ss += red[w * 16 + j];
            const float cf = tw[t * TK + j] * rsqrtf(ss * (1.f / HD) + 1e-8f);
            const uint4* zp = reinterpret_cast<const uint4*>(zb + (size_t)s * HD + c0);
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const uint4 v = zp[q];
                const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[i]));
                    o[q * 8 + i * 2] += cf * f.x;
                    o[q * 8 + i * 2 + 1] += cf * f.y;
                }
            }
        }
        __align__(16) __nv_bfloat162 ob[8];
#pragma unroll
        for (int i = 0; i < 8; i++) ob[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + c0);
        op[0] = *reinterpret_cast<uint4*>(&ob[0]);
        op[1] = *reinterpret_cast<uint4*>(&ob[4]);
        __syncthreads();
    }
    stamp(9);
}

template <int BF>
__global__ void __launch_bounds__(256) rk3_kernel(
    const int* __restrict__ slot_of_route, const float* __restrict__ tw,
    const float* __restrict__ ssq, const __half* __restrict__ zb,
    __nv_bfloat16* __restrict__ out, int TK, int pdl) {
    // all of a thread's z loads and the per-route sum-of-squares loads go out together after the PDL wait
    // (one L2 round trip instead of one per route)
    const int t = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
    __shared__ float coef[16];
    __shared__ int sl[16];
    int s = -1;
    float twv = 0.f;
    if (tid < TK) { s = slot_of_route[t * TK + tid]; twv = tw[t * TK + tid]; sl[tid] = s; }
    __syncthreads();
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // ssq / zb come from rg<2>
    const int c0 = cb * 1024 + tid * 4;
    uint2 v[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = make_uint2(0u, 0u);
        if (j < TK) {
            const int sj = sl[j];
            if (sj >= 0) v[j] = *reinterpret_cast<const uint2*>(zb + (size_t)sj * HD + c0);
        }
    }
    if (tid < TK) coef[tid] = (s >= 0) ? twv * rsqrtf(ssq[s] * (1.f / HD) + 1e-8f) : 0.f;
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j < TK && sl[j] >= 0) {
            const float cf = coef[j];
            const float2 f0 = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[j].x))
                                 : __half22float2(*reinterpret_cast<const __half2*>(&v[j].x));
            const float2 f1 = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[j].y))
                                 : __half22float2(*reinterpret_cast<const __half2*>(&v[j].y));
            a0 += cf * f0.x; a1 += cf * f0.y; a2 += cf * f1.x; a3 += cf * f1.y;
        }
    }
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HD + c0);
    op[0] = __floats2bfloat162_rn(a0, a1);
    op[1] = __floats2bfloat162_rn(a2, a3);
}

// ZF finalize: one CTA per token, 256 threads x 16 columns. Pass 1: per-route sum of squares of the complete
// fp32 z rows (block reduce); pass 2: out = sum_j tw_j * rsqrt(ssq_j / HD + eps) * z_j (L1-resident re-read),
// then the z rows are re-zeroed (self-cleaning for the next call / graph replay).
__global__ void __launch_bounds__(256) rk3z_kernel(
    const int* __restrict__ slot_of_route, const float* __restrict__ tw, float* __restrict__ zf,
    __nv_bfloat16* __restrict__ out, int TK, int pdl) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ int sl[16];
    __shared__ float twv[16], coef[16];
    __shared__ float red[8][16];
    if (tid < TK) { sl[tid] = slot_of_route[t * TK + tid]; twv[tid] = tw[t * TK + tid]; }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    const int c0 = tid * 16;
    for (int j = 0; j < TK; j++) {
        const int s = sl[j];
        float ss = 0.f;
        if (s >= 0) {
            const float4* zp = reinterpret_cast<const float4*>(zf + (size_t)s * HD + c0);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 v = zp[q];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid][j] = ss;
    }
    __syncthreads();
    if (tid < TK) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) ss += red[w][tid];
        coef[tid] = (sl[tid] >= 0) ? twv[tid] * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
    }
    __syncthreads();
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i] = 0.f;
    for (int j = 0; j < TK; j++) {
        const int s = sl[j];
        if (s < 0) continue;
        const float cf = coef[j];
        float4* zp = reinterpret_cast<float4*>(zf + (size_t)s * HD + c0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float4 v = zp[q];
            o[4 * q] += cf * v.x; o[4 * q + 1] += cf * v.y; o[4 * q + 2] += cf * v.z; o[4 * q + 3] += cf * v.w;
            __stcg(zp + q, make_float4(0.f, 0.f, 0.f, 0.f));
        }
    }
    __align__(16) __nv_bfloat162 ob[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ob[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
    uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + c0);
    op[0] = *reinterpret_cast<uint4*>(&ob[0]);
    op[1] = *reinterpret_cast<uint4*>(&ob[4]);
}

static Mul mk_mul(int bf = 0) { return Mul{2u, 16u, 32u, 8u, 512u, 4096u, bf ? 0x1084u : 0x204u, 0x42u}; }

void rk0(torch::Tensor ids, torch::Tensor x, torch::Tensor xbt, torch::Tensor meta,
         torch::Tensor tok_of_slot, torch::Tensor slot_of_route, torch::Tensor ssq,
         int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t cwp, int64_t xconv, int64_t hot_min,
         torch::Tensor hflag) {
    const int M = (int)x.size(0);
    const int n_routes = M * (int)TK;
    const unsigned nb = xconv ? 1u + (unsigned)((M * 512 + 255) / 256) : 1u;
    rk0_kernel<<<nb, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__half*>(xbt.data_ptr()), meta.data_ptr<int>(),
        tok_of_slot.data_ptr<int>(), slot_of_route.data_ptr<int>(), ssq.data_ptr<float>(),
        n_routes, (int)TK, (int)ls, (int)lc, M, (int)tpp, (int)cwp, (int)hot_min, hflag.data_ptr<int>());
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
void launch_rg(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
               torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
               torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int nblk, int cwp,
               torch::Tensor zrow) {
    const __half* zr = reinterpret_cast<const __half*>(zrow.data_ptr());
    const uint4* c = reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>());
    const uint4* s = reinterpret_cast<const uint4*>(sfs.data_ptr());
    const __half* b = reinterpret_cast<const __half*>(bsrc.data_ptr());
    __half* d = reinterpret_cast<__half*>(dst.data_ptr());
    auto kern = rg_kernel<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD>;
    if (PDL) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned)nblk);
        cfg.blockDim = dim3(NW * 32);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kern, c, s, (const float*)gs.data_ptr<float>(),
                           (const float*)pw.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
                           (const int*)tok_of_slot.data_ptr<int>(), b, d, part.data_ptr<float>(),
                           tcnt.data_ptr<int>(), ssq.data_ptr<float>(), mk_mul(BF), cwp, zr);
    } else {
        kern<<<(unsigned)nblk, NW * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
            c, s, gs.data_ptr<float>(), pw.data_ptr<float>(), meta.data_ptr<int>(),
            tok_of_slot.data_ptr<int>(), b, d, part.data_ptr<float>(), tcnt.data_ptr<int>(),
            ssq.data_ptr<float>(), mk_mul(BF), cwp, zr);
    }
}

template <int NW, int OCC, int MT, int PD, int L2P, int NTMAX>
void launch_rgf(torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
                torch::Tensor gs2, torch::Tensor pw, torch::Tensor meta, torch::Tensor tok_of_slot,
                torch::Tensor x, torch::Tensor interb, torch::Tensor zb, torch::Tensor ssq, int nblk, int cwp,
                torch::Tensor zrow) {
    auto kern = rgf_kernel<NW, OCC, MT, PD, L2P, NTMAX>;
    int per_sm = 0, nsm = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, 0);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    TORCH_CHECK(nblk <= per_sm * nsm, "rgf: grid ", nblk, " not co-resident (", per_sm, " x ", nsm, ")");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int* mp = meta.data_ptr<int>();
    cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const uint4*>(c13.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(s13.data_ptr()),
        reinterpret_cast<const uint4*>(c2.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(s2.data_ptr()),
        (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(), (const float*)pw.data_ptr<float>(),
        (const int*)mp, (const int*)tok_of_slot.data_ptr<int>(),
        reinterpret_cast<const __half*>(x.data_ptr()), reinterpret_cast<__half*>(interb.data_ptr()),
        reinterpret_cast<__half*>(zb.data_ptr()), ssq.data_ptr<float>(), mp + META_H, mk_mul(1), cwp,
        reinterpret_cast<const __half*>(zrow.data_ptr()));
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int NTMAX, int BPF>
void launch_rgr(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
                torch::Tensor meta, torch::Tensor sor, torch::Tensor bsrc, torch::Tensor dst, torch::Tensor ssq,
                int nblk, int cwp, torch::Tensor zrow, int TK, int ls, int lc, int tpp, int hot_min) {
    auto kern = rgr_kernel<KIND, NW, OCC, MT, PD, L2P, NTMAX, BPF>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = (KIND == 2) ? 1 : 0;      // KIND 1 is the call's first kernel: plain stream order
    const int n_routes = (int)ids.numel();
    cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(sfs.data_ptr()),
        (const float*)gs.data_ptr<float>(), (const float*)pw.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
        meta.data_ptr<int>(), sor.data_ptr<int>(), reinterpret_cast<const __half*>(bsrc.data_ptr()),
        reinterpret_cast<__half*>(dst.data_ptr()), ssq.data_ptr<float>(), mk_mul(1), cwp,
        reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min);
}

template <int NW, int OCC, int MT, int PD, int NTMAX>
void launch_rgp(torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
                torch::Tensor gs2, torch::Tensor pw, torch::Tensor ids, torch::Tensor tw, torch::Tensor x,
                torch::Tensor interb, torch::Tensor zb, torch::Tensor out, torch::Tensor gbar, int nblk, int cwp,
                torch::Tensor zrow, int TK, int ls, int lc, int tpp, torch::Tensor tsb) {
    auto kern = rgp_kernel<NW, OCC, MT, PD, NTMAX>;
    const int n_routes = (int)ids.numel();
    const int rcap = (n_routes + 31) & ~31;
    const int M = (int)out.size(0);
    const size_t smem = (size_t)NW * 2 * MT * NTMAX * 128 * 4 + (size_t)(META_H + 2 * rcap + 4 * NW) * 4 + NW * 16 * 4;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int per_sm = 0, nsm = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, smem);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    TORCH_CHECK(nblk <= per_sm * nsm, "rgp: grid ", nblk, " not co-resident (", per_sm, " x ", nsm, ")");
    kern<<<(unsigned)nblk, NW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(c13.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(s13.data_ptr()),
        reinterpret_cast<const uint4*>(c2.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(s2.data_ptr()),
        (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(), (const float*)pw.data_ptr<float>(),
        (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(interb.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(zb.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        gbar.data_ptr<int>(), mk_mul(1), cwp, reinterpret_cast<const __half*>(zrow.data_ptr()),
        n_routes, rcap, TK, ls, lc, tpp, M,
        tsb.numel() >= (int64_t)nblk * 10 ? reinterpret_cast<unsigned long long*>(tsb.data_ptr<int64_t>()) : nullptr);
}

void rgp(int64_t vid, torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
         torch::Tensor gs2, torch::Tensor pw, torch::Tensor ids, torch::Tensor tw, torch::Tensor x, torch::Tensor interb,
         torch::Tensor zb, torch::Tensor out, torch::Tensor gbar, int64_t nblk, int64_t cwp, torch::Tensor zrow,
         int64_t TK, int64_t ls, int64_t lc, int64_t tpp, torch::Tensor tsb) {
    switch (vid) {
//@@RGPSWITCH@@
        default: TORCH_CHECK(false, "bad rgp variant");
    }
}

void rgr(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
         torch::Tensor meta, torch::Tensor sor, torch::Tensor bsrc, torch::Tensor dst, torch::Tensor ssq, int64_t nblk,
         int64_t cwp, torch::Tensor zrow, int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t hot_min) {
    switch (vid) {
//@@RGRSWITCH@@
        default: TORCH_CHECK(false, "bad rgr variant");
    }
}

void rgf(int64_t vid, torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
         torch::Tensor gs2, torch::Tensor pw, torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor x,
         torch::Tensor interb, torch::Tensor zb, torch::Tensor ssq, int64_t nblk, int64_t cwp, torch::Tensor zrow) {
    switch (vid) {
//@@RGFSWITCH@@
        default: TORCH_CHECK(false, "bad rgf variant");
    }
}

void rg(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
        torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
        torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int64_t nblk, int64_t cwp,
        torch::Tensor zrow) {
    switch (vid) {
//@@RGSWITCH@@
        default: TORCH_CHECK(false, "bad rg variant");
    }
}

void rk3z(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor zf, torch::Tensor out, int64_t TK,
          int64_t pdl) {
    const int M = (int)out.size(0);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)M);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, rk3z_kernel, (const int*)slot_of_route.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), zf.data_ptr<float>(),
                       reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)TK, (int)pdl);
}

void rk3(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor ssq, torch::Tensor zb,
         torch::Tensor out, int64_t TK, int64_t pdl, int64_t bf) {
    const int M = (int)out.size(0);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)M, 4);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    const __half* zp = reinterpret_cast<const __half*>(zb.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (bf)
        cudaLaunchKernelEx(&cfg, rk3_kernel<1>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           (int)TK, (int)pdl);
    else
        cudaLaunchKernelEx(&cfg, rk3_kernel<0>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           (int)TK, (int)pdl);
}
"""

PIPE_CPP = (
    "void rk0(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor);\n"
    "void rg(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, "
    "torch::Tensor);\n"
    "void rk3(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, "
    "int64_t);\n"
    "void rk3z(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);\n"
    "void rgf(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "int64_t, int64_t, torch::Tensor);\n"
    "void rgr(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, int64_t, "
    "int64_t, int64_t, int64_t);\n"
    "void rgp(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor);")

RG_KEYS = ("KIND", "NW", "OCC", "MT", "PD", "L2P", "PDL", "NTM", "BF", "ZF", "SKC", "BPF", "WD")

def pipe_source(rg_variants, rgf_variants=(), rgr_variants=(), rgp_variants=()):
    sw = []
    for i, d in enumerate(rg_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RG_KEYS)
        sw.append(f"        case {i}: launch_rg<{targs}>(codes, sfs, gs, pw, meta, tok_of_slot, bsrc, "
                  f"dst, part, tcnt, ssq, (int)nblk, (int)cwp, zrow); break;")
    swf = []
    for i, d in enumerate(rgf_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGF_KEYS)
        swf.append(f"        case {i}: launch_rgf<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, meta, tok_of_slot, x, "
                   f"interb, zb, ssq, (int)nblk, (int)cwp, zrow); break;")
    swr = []
    for i, d in enumerate(rgr_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGR_KEYS)
        swr.append(f"        case {i}: launch_rgr<{targs}>(codes, sfs, gs, pw, ids, meta, sor, bsrc, dst, ssq, "
                   f"(int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, (int)hot_min); break;")
    swp = []
    for i, d in enumerate(rgp_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGP_KEYS)
        swp.append(f"        case {i}: launch_rgp<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, ids, tw, x, interb, zb, out, "
                   f"gbar, (int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, tsb); break;")
    return (RDM_PIPE_SRC.replace("//@@RGSWITCH@@", "\n".join(sw)).replace("//@@RGFSWITCH@@", "\n".join(swf))
            .replace("//@@RGRSWITCH@@", "\n".join(swr)).replace("//@@RGPSWITCH@@", "\n".join(swp)))

def w13_tile_perm(t, I=4096):
    """[E, 2I, X] rows (gate 0..I-1, up I..2I-1) -> m16 tiles [gate 8T..8T+7 | up 8T..8T+7]."""
    E, R2, X = t.shape
    v = t.view(E, 2, I // 8, 8, X)            # e, (gate|up), T, g, X
    return v.permute(0, 2, 1, 3, 4).reshape(E, R2, X).contiguous()

def _fold_scales(w_u8, sf_u8):
    """bf16 path, exact: a zero-scale block gets zero codes, a negative scale moves its sign into
    the block's 16 codes (same dequantized values), so every scale is positive for E5M3.
    w_u8 [E, R, 2048], sf_u8 [E, R, 256] uint8 -> (w, sf)."""
    neg = (sf_u8 & 0x80) != 0
    zero = (sf_u8 & 0x7F) == 0
    w = w_u8.reshape(*w_u8.shape[:-1], 256, 8)
    w = torch.where(neg.unsqueeze(-1), w ^ 0x88, w)
    w = torch.where(zero.unsqueeze(-1), torch.zeros_like(w), w)
    sf = torch.where(zero, torch.full_like(sf_u8, 0x38), sf_u8 & 0x7F)
    return w.reshape(w_u8.shape).contiguous(), sf.contiguous()

def rd_prepare(weights, mts=(1,), bf=0):
    """Pack W13/W2 (all experts) once per MT in mts (keys rd_*_m<MT>); allocate the shared
    self-cleaning stream-K buffers (sized for any MT: items * MT is constant).
    bf: bf16 path (k-permuted DQ=3 codes + E5M3 scale words)."""
    w13 = weights["w13"].view(torch.uint8)
    sf13 = weights["w13_sf"].view(torch.uint8)
    w2 = weights["w2"].view(torch.uint8)
    sf2 = weights["w2_sf"].view(torch.uint8)
    dev = w13.device
    st = {}
    w13p, sf13p = w13_tile_perm(w13), w13_tile_perm(sf13)
    if bf:
        w13p, sf13p = _fold_scales(w13p, sf13p)
        w2b, sf2b = _fold_scales(w2.contiguous(), sf2.contiguous())
    for mt in sorted(set(mts)):
        if bf:
            st[f"rd_c13_m{mt}"] = rd_pack_codes_k(w13p, mt, dq=3)
            st[f"rd_s13_m{mt}"] = rd_pack_sf_k(sf13p, mt, dq=3)
            st[f"rd_c2_m{mt}"] = rd_pack_codes_k(w2b, mt, dq=3)
            st[f"rd_s2_m{mt}"] = rd_pack_sf_k(sf2b, mt, dq=3)
        else:
            st[f"rd_c13_m{mt}"] = rd_pack_codes(w13p, mt, dq=2)
            st[f"rd_s13_m{mt}"] = rd_pack_sf(sf13p, mt)
            st[f"rd_c2_m{mt}"] = rd_pack_codes(w2.contiguous(), mt, dq=2)
            st[f"rd_s2_m{mt}"] = rd_pack_sf(sf2.contiguous(), mt)
    del w13p, sf13p
    if bf:
        del w2b, sf2b
    st["rd_gs13"] = weights["w13_gs"].float().contiguous()
    st["rd_gs2"] = weights["w2_gs"].float().contiguous()
    st["rd_pw"] = (1.0 + weights["post_norm_w"].float()).contiguous()
    A, RM = RD_ACTMAX, RD_RMAX
    st["rd_part1"] = torch.zeros(A * 512 * 4 * 128, dtype=torch.float32, device=dev)
    st["rd_tcnt1"] = torch.zeros(A * 512, dtype=torch.int32, device=dev)
    st["rd_part2"] = torch.zeros(A * 256 * 4 * 128, dtype=torch.float32, device=dev)
    st["rd_tcnt2"] = torch.zeros(A * 256, dtype=torch.int32, device=dev)
    st["rd_meta"] = torch.zeros(2 + 5 * A + 1 + 3 * 32 + A + 4 + 1 + 3 * 64, dtype=torch.int32, device=dev)   # META_T + [moe-chain] META_PD + [moe-x] META_W
    st["rd_tos"] = torch.zeros(RM, dtype=torch.int32, device=dev)
    st["rd_sor"] = torch.zeros(RM, dtype=torch.int32, device=dev)
    st["rd_ssq"] = torch.zeros(RM, dtype=torch.float32, device=dev)
    st["rd_zero"] = torch.zeros(4096, dtype=torch.float16, device=dev)   # B row of absent tokens
    st["rd_gbar"] = torch.zeros(2, dtype=torch.int32, device=dev)   # persistent kernel grid barrier
    return st

RD_CW = 8 | (12 << 10) | (14 << 20)

RD_ACTMAX = 192

RD_RMAX = 2048

def rd_forward(ext, st, x, ids, tw, ls, lc, TK, v1, v2, nblk1, nblk2, cwp=RD_CW, pdl3=0, ntm=2,
               mt1=1, mt2=1, bf=0, hot_min=0, hmt=1, hblk=132, zf=0, fuse=-1, rte=-1, hvar=0, persist=-1, tsb=None,
               **_):
    """x [M,4096] bf16, ids [M,TK] int32, tw [M,TK] fp32 -> out [M,4096] bf16 (M*TK <= RD_RMAX).
    bf: bf16 activations end to end (x read in place, bf16 intermediate and z rows).
    hot_min > 0: experts with >= hot_min routes run in the hot mainloop (ext.rgh, kinds 3/4)."""
    if hot_min > 0 and not hasattr(ext, "rgh"):
        raise RuntimeError("hot_min > 0 needs the hot mainloop (rgh) in the extension")
    M = x.shape[0]
    dev = x.device
    R = M * TK
    adt = torch.bfloat16 if bf else torch.float16
    xbt = st["rd_zero"] if bf else torch.empty((M, 4096), dtype=torch.float16, device=dev)
    interb = torch.empty((R, 4096), dtype=adt, device=dev)
    if zf and "rd_zf" not in st:
        st["rd_zf"] = torch.zeros((RD_RMAX, 4096), dtype=torch.float32, device=dev)
    zb = st["rd_zf"] if zf else torch.empty((R, 4096), dtype=adt, device=dev)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    if persist >= 0:                      # one persistent launch: routing, both GEMMs, finalize (bf16, SKC)
        ext.rgp(persist, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st[f"rd_c2_m{mt1}"], st[f"rd_s2_m{mt1}"],
                st["rd_gs13"], st["rd_gs2"], st["rd_pw"], ids, tw, x, interb, zb, out, st["rd_gbar"], nblk1, cwp,
                st["rd_zero"], TK, ls, lc, 8 * ntm, tsb if tsb is not None else st["rd_tos"][:0].long())
        return out
    if rte >= 0:                          # self-routing GEMMs (bf16, SKC): rgr variants rte (gate/up), rte + 1
        ext.rgr(rte, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st["rd_gs13"], st["rd_pw"], ids, st["rd_meta"],
                st["rd_sor"], x, interb, st["rd_ssq"], nblk1, cwp, st["rd_zero"], TK, ls, lc, 8 * ntm, hot_min)
        if hot_min > 0:
            ext.rgh(3 + 16 * hvar, st[f"rd_c13_m{hmt}"], st[f"rd_s13_m{hmt}"], st["rd_gs13"], st["rd_pw"],
                    st["rd_meta"], st["rd_tos"], x, interb, st["rd_ssq"], hblk, st["rd_part1"], st["rd_tcnt1"])
        ext.rgr(rte + 1, st[f"rd_c2_m{mt2}"], st[f"rd_s2_m{mt2}"], st["rd_gs2"], st["rd_pw"], ids, st["rd_meta"],
                st["rd_sor"], interb, zb, st["rd_ssq"], nblk2, cwp, st["rd_zero"], TK, ls, lc, 8 * ntm, hot_min)
        if hot_min > 0:
            ext.rgh(4 + 16 * hvar, st[f"rd_c2_m{hmt}"], st[f"rd_s2_m{hmt}"], st["rd_gs2"], st["rd_pw"],
                    st["rd_meta"], st["rd_tos"], interb, zb, st["rd_ssq"], hblk, st["rd_part2"], st["rd_tcnt2"])
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
        return out
    ext.rk0(ids, x, xbt, st["rd_meta"], st["rd_tos"], st["rd_sor"], st["rd_ssq"], TK, ls, lc, 8 * ntm, cwp,
            0 if bf else 1, hot_min, st["rw3_hflag"])
    if fuse >= 0:                         # fused gate/up + down (bf16, SKC): rgf variant index = fuse
        ext.rgf(fuse, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st[f"rd_c2_m{mt1}"], st[f"rd_s2_m{mt1}"],
                st["rd_gs13"], st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"], x, interb, zb,
                st["rd_ssq"], nblk1, cwp, st["rd_zero"])
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
        return out
    ext.rg(v1, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st["rd_gs13"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
           x if bf else xbt, interb, st["rd_part1"], st["rd_tcnt1"], st["rd_ssq"], nblk1, cwp, st["rd_zero"])
    if hot_min > 0:
        ext.rgh(3 + 16 * hvar, st[f"rd_c13_m{hmt}"], st[f"rd_s13_m{hmt}"], st["rd_gs13"], st["rd_pw"], st["rd_meta"],
                st["rd_tos"], x, interb, st["rd_ssq"], hblk, st["rd_part1"], st["rd_tcnt1"])
    ext.rg(v2, st[f"rd_c2_m{mt2}"], st[f"rd_s2_m{mt2}"], st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
           interb, zb, st["rd_part2"], st["rd_tcnt2"], st["rd_ssq"], nblk2, cwp, st["rd_zero"])
    if hot_min > 0:
        ext.rgh(4 + 16 * hvar, st[f"rd_c2_m{hmt}"], st[f"rd_s2_m{hmt}"], st["rd_gs2"], st["rd_pw"], st["rd_meta"],
                st["rd_tos"], interb, zb, st["rd_ssq"], hblk, st["rd_part2"], st["rd_tcnt2"])
    if zf:
        ext.rk3z(st["rd_sor"], tw, zb, out, TK, pdl3)
    elif bf and TK <= 8 and "rw3_pool" in st and hasattr(ext, "rk3x"):   # rw3h lean finalize (bit-identical)
        ext.rk3x(st["rd_sor"], tw, st["rd_ssq"], zb, out, st["rw3_pool"], TK, pdl3, 1)
    else:
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
    return out

_RD_MS = frozenset([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256])
_RD_TIERS = [(16, 0), (28, 2), (256, 4)]   # (max M, index of its gate/up cfg in _RD_CFG; down cfg = index + 1)
_RD_CFG = (dict(KIND=1, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0, HOT=0),
           dict(KIND=2, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=1, BF=1, ZF=0, SKC=1, BPF=0, WD=0),
           dict(KIND=1, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=0, HOT=0),
           dict(KIND=2, NW=8, OCC=2, MT=1, PD=8, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=0),
           dict(KIND=1, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=150, HOT=0),
           dict(KIND=2, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=1, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=150))

# ===================== moe-hot: decode-once hot-expert path v6 (moe_hot6.py) =====================
# experts with >= hot_min routes (rk0's hot table) stream + decode each NVFP4 weight fragment ONCE for all of their
# tokens: a producer lane TMA-stages chunk pairs (18 KB pair block + the token tile's two B chunks), 4 consumer
# warpgroups decode in registers and run RS-wgmma m64nNk16 (one group of 8 HGMMAs per pair). Stream-K split units:
# the CTA holding a unit's head owns it; other contributors store fp32 partials into per-CTA slots + release flags
# (no atomics); the owner adds them at the end of its range. Cold experts stay on the rdm path. LOG.md '## [moe-hot]'.
_MH6_CUDA = r"""
// ===================== moe-wide (M1): decode-once wide-token hot mainloop =====================
constexpr int HW_VMAX = 64;                    // token tiles per call
constexpr int HW_NBMAX = 128;                  // tokens per tile (wgmma N <= 128)
constexpr int HW_STG = HW_NBMAX * 128;         // B stage bytes: one k64 chunk of a tile, rows of 128 B
constexpr int HW_PSTR = HW_NBMAX / 2;          // fp32 partial floats per thread per unit

DINL unsigned hw_su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DINL void hw_bar_init(unsigned b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory");
}
DINL void hw_bar_wait(unsigned b, unsigned par) {
    asm volatile("{\n.reg .pred P1;\nHW_WAIT:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
                 "@!P1 bra HW_WAIT;\n}\n" :: "r"(b), "r"(par) : "memory");
}
DINL void hw_bar_arrive(unsigned b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}
DINL void hw_bar_tx(unsigned b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
DINL void hw_bulk(unsigned dst, const void* src, unsigned bytes, unsigned b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}

// [moe-chain] drain: L2 cache-policy helpers (moe_chain_drain_mk.py --ef / --el)
DINL uint64_t hw_pol_ef() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DINL void hw_bulk_h(unsigned dst, const void* src, unsigned bytes, unsigned b, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(b), "l"(pol) : "memory");
}
DINL void hw_st_el(void* p, float4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
DINL void hw_st_el_u4(void* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
DINL void hw_wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void hw_wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int W> DINL void hw_wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(W) : "memory"); }
template <int NA> DINL void hw_fence_acc(float* d) {      // keep accumulator accesses on their side of a wait
#pragma unroll
    for (int i = 0; i < NA; i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
// K-major B, 128B swizzle: rows of 128 B, 8-row atoms 1024 B apart (SBO), LBO unused; k16 step s = +32 B
DINL uint64_t hw_desc(unsigned sa) {
    return (uint64_t)((sa & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DINL void hw_cbar(int nthr) { asm volatile("bar.sync 1, %0;" :: "r"(nthr) : "memory"); }

// token tiles of the hot experts (warp 0; lane = hot expert): an expert with cnt routes is cut into
// ceil(cnt / nbmax) tiles of <= ceil(cnt / ntiles) tokens; tile v's image base row = off_v + 16 v
struct HwTab {
    int nv;
    int e[HW_VMAX], off[HW_VMAX], n[HW_VMAX], ib[HW_VMAX];
    long long pc[HW_VMAX + 1];               // cost prefix (PD-groups x cost weight)
};
DINL void hw_tiles_warp(const int* __restrict__ meta, HwTab& T, int nbmax) {
    const int lane = threadIdx.x & 31;
    const int nh = min(meta[META_N], HMAX);
    int e = 0, cnt = 0, o = 0;
    if (lane < nh) { e = meta[META_N + 1 + lane]; cnt = meta[META_N + 1 + HMAX + lane]; o = meta[META_N + 1 + 2 * HMAX + lane]; }
    const int nt = (lane < nh && cnt > 0) ? (cnt + nbmax - 1) / nbmax : 0;
    const int ts = nt ? (cnt + nt - 1) / nt : 0;
    int incl = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += y;
    }
    for (int t = 0, v = incl - nt; t < nt && v < HW_VMAX; t++, v++) {
        T.e[v] = e; T.off[v] = o + t * ts; T.n[v] = min(ts, cnt - t * ts); T.ib[v] = o + t * ts + 16 * v;
    }
    if (lane == 31) T.nv = min(incl, HW_VMAX);
}
DINL void hw_rs16(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs32(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs48(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\nwgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs64(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs80(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\nwgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs96(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\nwgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs112(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\nwgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
DINL void hw_rs128(float* d, const unsigned* a, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}

template <int NP> DINL void hw_mma(float* acc, const unsigned* a, uint64_t db) {
    if constexpr (NP == 16) hw_rs16(acc, a, db);
    else if constexpr (NP == 32) hw_rs32(acc, a, db);
    else if constexpr (NP == 48) hw_rs48(acc, a, db);
    else if constexpr (NP == 64) hw_rs64(acc, a, db);
    else if constexpr (NP == 80) hw_rs80(acc, a, db);
    else if constexpr (NP == 96) hw_rs96(acc, a, db);
    else if constexpr (NP == 112) hw_rs112(acc, a, db);
    else hw_rs128(acc, a, db);
}
// call f(integral_constant<NP>) with NP = n rounded up to 16 (16 .. NPMAX)
template <int NPMAX, typename F> DINL void hw_np(int n, F&& f) {
    if (n <= 16 || NPMAX <= 16) f(std::integral_constant<int, 16>{});
    else if (n <= 32 || NPMAX <= 32) f(std::integral_constant<int, (NPMAX < 32 ? NPMAX : 32)>{});
    else if (n <= 48 || NPMAX <= 48) f(std::integral_constant<int, (NPMAX < 48 ? NPMAX : 48)>{});
    else if (n <= 64 || NPMAX <= 64) f(std::integral_constant<int, (NPMAX < 64 ? NPMAX : 64)>{});
    else if (n <= 80 || NPMAX <= 80) f(std::integral_constant<int, (NPMAX < 80 ? NPMAX : 80)>{});
    else if (n <= 96 || NPMAX <= 96) f(std::integral_constant<int, (NPMAX < 96 ? NPMAX : 96)>{});
    else if (n <= 112 || NPMAX <= 112) f(std::integral_constant<int, (NPMAX < 112 ? NPMAX : 112)>{});
    else f(std::integral_constant<int, NPMAX>{});
}

// [moe-chain] drain ring: the token-tile width hw_np would select for n tokens
template <int NPMAX> DINL int hw_np_val(int n) {
  return (n <= 16 || NPMAX <= 16) ? 16 : (n <= 32 || NPMAX <= 32) ? (NPMAX < 32 ? NPMAX : 32)
       : (n <= 48 || NPMAX <= 48) ? (NPMAX < 48 ? NPMAX : 48) : (n <= 64 || NPMAX <= 64) ? (NPMAX < 64 ? NPMAX : 64)
       : (n <= 80 || NPMAX <= 80) ? (NPMAX < 80 ? NPMAX : 80) : (n <= 96 || NPMAX <= 96) ? (NPMAX < 96 ? NPMAX : 96)
       : (n <= 112 || NPMAX <= 112) ? (NPMAX < 112 ? NPMAX : 112) : NPMAX;
}

// hot x rows -> W13 B image (see the module doc). Grid-stride over every tile's rows x 64 chunks x 8 granules.
__global__ void __launch_bounds__(256) hw_xgather(const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
                                                  const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ img,
                                                  int nbmax, int pdl) {
    __shared__ HwTab T;
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    if (threadIdx.x < 32) hw_tiles_warp(meta, T, nbmax);
    __syncthreads();
    const int nv = T.nv;
    const int stride = gridDim.x * blockDim.x;
    for (int v = 0; v < nv; v++) {
        const int n_v = T.n[v], off = T.off[v];
        __nv_bfloat16* base = img + (size_t)T.ib[v] * HD;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_v * 512; i += stride) {
            const int G = i & 7, kc = (i >> 3) & 63, r = i >> 9;
            const unsigned* src = reinterpret_cast<const unsigned*>(x + (size_t)__ldg(tok_of_slot + off + r) * HD + kc * 64);
            uint4 w;
            w.x = __ldg(src + G); w.y = __ldg(src + 8 + G); w.z = __ldg(src + 16 + G); w.w = __ldg(src + 24 + G);
            *reinterpret_cast<uint4*>(base + (size_t)kc * n_v * 64 + r * 64 + ((G ^ (r & 7)) << 3)) = w;
        }
    }
}

// EXP (timing-only ablations, results wrong): 1 no wgmma | 2 no decode | 4 no B waits/copies | 8 no epilogue
// Weights: per-warp smem ring of WD chunks filled by cp.async (one commit group per chunk; cp.async.wait_group WD-2
// before a chunk's LDS) -- register-direct LDGs all land on one scoreboard that ptxas drains once per unrolled group.
// B: S-stage ring (one k64 chunk of the token tile per stage, 128B swizzle) filled by cp.async.bulk; chunk j of the
// CTA range is staged by warpgroup (j % NWG)'s lead thread at the top of chunk j - LA (LA = S - 2: the stage was last
// used by chunk j - S, released by every warpgroup once it is past chunk j - S + 1's first wait). All ring indices
// are powers of two (incremental stage / phase), the loop is unrolled x2 only (A double buffer), so the body fits
// the instruction cache. 16 warps = 4 per SM sub-partition = 128 registers per thread.
// hw_role: the hot GEMM over CTA cta of ncta hot CTAs (hw_kernel: all CTAs; hwf_kernel: the first H CTAs)
template <int KIND, int NWG, int WD, int S, int NPMAX, int EXP>
DINL void hw_role(
    const uint4* __restrict__ codes, const unsigned* __restrict__ sfs32, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const __nv_bfloat16* __restrict__ bimg,
    __nv_bfloat16* __restrict__ dst, float* __restrict__ ssq, float* __restrict__ part, int* __restrict__ tcnt,
    Mul mul, int nfloor, int pdl, int cta, int ncta) {
    constexpr int R = (KIND == 1) ? 8192 : 4096;
    constexpr int TGS = R / 16;                    // m16 tiles per expert (MT=1 packing)
    constexpr int NCW = NWG * 4;                   // warps = m16 tiles per row-block
    constexpr int NRB = R / (NWG * 64);            // row-blocks per expert
    constexpr int GPU_ = NKC / 2;                  // 2-chunk groups per unit (stream-K granularity: one scale pair)
    constexpr int LA = S - 2;
    constexpr int STGSZ = NPMAX * 128;              // B stage bytes (a multiple of the 1 KB swizzle atom)
    constexpr int WRB = WD * 576;                  // per-warp weight ring bytes (WD x 512 codes + WD/2 x 128 scales)
    static_assert((S & (S - 1)) == 0 && (WD & (WD - 1)) == 0 && (NRB & (NRB - 1)) == 0 && (NWG & (NWG - 1)) == 0, "pow2");
    static_assert(S >= 4 && WD >= 4 && NPMAX <= HW_NBMAX, "hw cfg");
    constexpr int LS = (S == 4) ? 2 : (S == 8) ? 3 : 4;
    extern __shared__ __align__(1024) unsigned char hw_dyn[];
    __shared__ __align__(8) uint64_t bfull[S], bempty[S];
    __shared__ HwTab T;
    __shared__ int s_last[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
    const int g = lane >> 2, c = lane & 3;
    if (warp == 0) {
        hw_tiles_warp(meta, T, NPMAX);
        __syncwarp();
        if (lane == 0) {
            long long acc_c = 0;
            for (int v = 0; v < T.nv; v++) {
                T.pc[v] = acc_c;
                acc_c += (long long)NRB * GPU_ * max((T.n[v] + 15) & ~15, nfloor);
            }
            T.pc[T.nv] = acc_c;
            for (int i = 0; i < S; i++) {
                hw_bar_init(hw_su(&bfull[i]), 1);
                hw_bar_init(hw_su(&bempty[i]), NWG);
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }
    __syncthreads();
    const int nv = T.nv;
    const long long C = T.pc[nv];
    auto grp_of_cost = [&](long long x) -> int {   // cost point -> 2-chunk group index
        if (x >= C) return nv * NRB * GPU_;
        int lo = 0, hi = nv - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (T.pc[mid] <= x) lo = mid; else hi = mid - 1;
        }
        const long long w = max((T.n[lo] + 15) & ~15, nfloor);
        return lo * NRB * GPU_ + (int)min((x - T.pc[lo] + w - 1) / w, (long long)NRB * GPU_);
    };
    const int g0 = (C > 0) ? grp_of_cost(C * cta / ncta) : 0;
    const int g1 = (C > 0) ? grp_of_cost(C * (cta + 1) / ncta) : 0;
    if (pdl) asm volatile("griddepcontrol.launch_dependents;");   // dependents read rk0's tables only before waiting
    if (g0 >= g1) return;
    const int q0 = g0 * 2, q1 = g1 * 2;            // chunk range; chunk q: unit q >> 6, k-chunk q & 63
    const int len = q1 - q0;
    const unsigned sb = (hw_su(hw_dyn) + 1023u) & ~1023u;
    const unsigned wr = sb + S * STGSZ + warp * WRB;      // this warp's weight ring
    const unsigned srg = wr + WD * 512;
    const bool wg_lead = ((warp & 3) == 0) && lane == 0;
    const bool stage_lead = wg_lead && !(EXP & 4);
    const uint64_t desc0 = hw_desc(sb);

    const unsigned bfull0 = hw_su(&bfull[0]), bempty0 = hw_su(&bempty[0]);
    auto stage = [&](int j) {                      // B chunk j of the range -> stage j % S (stage lead of WG j % NWG)
        const unsigned st = (unsigned)j & (S - 1);
        if (j >= S) hw_bar_wait(bempty0 + st * 8, ((j >> LS) - 1) & 1);
        const int q = q0 + j, u = q >> 6, kc = q & 63, v = u / NRB;
        const int n_v = T.n[v];
        hw_bar_tx(bfull0 + st * 8, n_v * 128);
        hw_bulk(sb + st * STGSZ, bimg + (size_t)T.ib[v] * HD + (size_t)kc * n_v * 64, n_v * 128, bfull0 + st * 8);
    };
    // weight issue state: chunk gq (global index) is the next to issue; gpc / gps point at its codes / pair scales
    const unsigned wl = wr + lane * 16, sl = srg + lane * 4;
    int gq = q0;
    const uint4* gpc = codes;
    const unsigned* gps = sfs32;
    auto ws_issue = [&]() {                        // chunk gq -> ring slot (gq - q0) % WD (+ scale pair if gq even)
        if (gq < q1) {
            if (gq == q0 || (gq & 63) == 0) {      // new unit: this warp's m16 tile of it
                const int u = gq >> 6, v = u / NRB, rb = u - v * NRB;
                const size_t t = (size_t)T.e[v] * TGS + rb * NCW + warp;
                gpc = codes + t * (NKC * 32) + (gq & 63) * 32 + lane;
                gps = sfs32 + t * ((NKC / 2) * 32) + ((gq & 63) >> 1) * 32 + lane;
            }
            const unsigned jj = (unsigned)(gq - q0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(wl + (jj & (WD - 1)) * 512), "l"(gpc)
                         : "memory");
            if (!(gq & 1))
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sl + ((jj >> 1) & (WD / 2 - 1)) * 128),
                             "l"(gps) : "memory");
            gpc += 32;
            if (gq & 1) gps += 32;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        gq++;
    };
    unsigned a[2][4][4];
    auto decode = [&](int j, int buf) {            // LDS chunk j's codes + its pair's scale word, decode into a[buf]
        uint4 w;
        unsigned sw;
        asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w)
                     : "r"(wl + ((unsigned)j & (WD - 1)) * 512) : "memory");
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw) : "r"(sl + (((unsigned)j >> 1) & (WD / 2 - 1)) * 128)
                     : "memory");
        if (EXP & 2) {
#pragma unroll
            for (int b = 0; b < 4; b++) {
                a[buf][b][0] = u4c(w, b); a[buf][b][1] = sw;
                a[buf][b][2] = a[buf][b][0] ^ 0x3f803f80u; a[buf][b][3] = sw ^ 0x3f803f80u;
            }
            return;
        }
        const unsigned S2 = sfbf(sw, buf);        // chunk parity = j & 1 = buf (q0 even)
        const unsigned bl = blo2(S2), bh = bhi2(S2);
#pragma unroll
        for (int b = 0; b < 4; b++) {
            unsigned d[4];
            dqA<3>(u4c(w, b), d, mul);
            a[buf][b][0] = bmul2u(d[0], bl); a[buf][b][1] = bmul2u(d[1], bh);
            a[buf][b][2] = bmul2u(d[2], bl); a[buf][b][3] = bmul2u(d[3], bh);
        }
    };
    if (stage_lead) {                              // B images come from the previous kernel
        if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
        for (int j = wg; j < LA && j < len; j += NWG) stage(j);
    }
    __syncwarp();
#pragma unroll 1
    for (int i = 0; i < WD; i++) ws_issue();
    asm volatile("cp.async.wait_group %0;" :: "n"(WD - 1) : "memory");
    decode(0, 0);
    int npend = 0, pend_u[2] = {0, 0}, pend_c[2] = {0, 0};


    // epilogue: the unit's outputs go through a smem staging tile (after the weight rings) and leave in coalesced
    // 16-byte stores. KIND 1: [NCW/8 feature chunks][N rows][128 B] = exactly the unit's slice of the W2 B image
    // (k-permuted, swizzled). KIND 2: [N tokens][NCW*16 rows + 8 pad] bf16 z + per-warp ssq partials [NCW][NPMAX];
    // one ssq atomic per token per unit.
    unsigned char* const stg = hw_dyn + (sb - hw_su(hw_dyn)) + S * STGSZ + NCW * WRB;
    auto epilogue = [&](auto npc, const float* acc, int v, int rb) {
        constexpr int NP = decltype(npc)::value;
        const int N = T.n[v];
        const float gsc = gs[T.e[v]] * 128.f;
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(stg);
        hw_cbar(NCW * 32);                         // the previous epilogue's copy-out has read the staging tile
        if (KIND == 1) {
            // warp w: features 8 w + g of the unit (gate rows g, up rows g + 8) = chunk w / 8, feature 8 (w % 8) + g
            const int lf = (warp & 7) * 8 + g, wf = lf >> 1, Gf = wf & 7;
            __nv_bfloat16* base = sp + (warp >> 3) * N * 64 + ((wf >> 3) << 1) + (lf & 1);
#pragma unroll
            for (int j = 0; j < NP / 8; j++)
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    const int n = j * 8 + 2 * c + l;
                    if (n < N) {
                        const float hg = acc[4 * j + l] * gsc, hu = acc[4 * j + 2 + l] * gsc;
                        base[n * 64 + ((Gf ^ (n & 7)) << 3)] = __float2bfloat16_rn(hg / (1.f + __expf(-hg)) * hu);
                    }
                }
            hw_cbar(NCW * 32);
            const uint4* src = reinterpret_cast<const uint4*>(sp);
            uint4* gd = reinterpret_cast<uint4*>(dst + (size_t)T.ib[v] * HD + (size_t)rb * (NCW / 8) * N * 64);
            for (int i = tid; i < N * NCW; i += NCW * 32) gd[i] = src[i];   // (NCW / 8) x N x 128 B
        } else {
            constexpr int RS = NCW * 16 + 8;       // padded staging row (bf16)
            float* ssqs = reinterpret_cast<float*>(stg + NPMAX * RS * 2);
            const int lr0 = warp * 16 + g;
            const int R0 = rb * (NCW * 16) + lr0;
            const float p0 = pw[R0] * gsc, p1 = pw[R0 + 8] * gsc;
#pragma unroll
            for (int j = 0; j < NP / 8; j++)
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    const int n = j * 8 + 2 * c + l;
                    float s2 = 0.f;
                    if (n < N) {
                        const float z0 = acc[4 * j + l] * p0, z1 = acc[4 * j + 2 + l] * p1;
                        sp[n * RS + lr0] = __float2bfloat16_rn(z0);
                        sp[n * RS + lr0 + 8] = __float2bfloat16_rn(z1);
                        s2 = z0 * z0 + z1 * z1;
                    }
                    s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
                    s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                    if (g == 0 && n < N) ssqs[warp * NPMAX + n] = s2;
                }
            hw_cbar(NCW * 32);
            constexpr int RU = NCW * 2;            // uint4 per token row of the unit (NCW * 16 bf16)
            const int off = T.off[v];
            for (int i = tid; i < N * RU; i += NCW * 32) {
                const int n = i / RU, k = i - n * RU;
                reinterpret_cast<uint4*>(dst + (size_t)(off + n) * HD + rb * (NCW * 16))[k] =
                    reinterpret_cast<const uint4*>(sp + n * RS)[k];
            }
            if (tid < N) {
                float t = 0.f;
#pragma unroll 4
                for (int w = 0; w < NCW; w++) t += ssqs[w * NPMAX + tid];
                atomicAdd(ssq + off + tid, t);
            }
        }
    };

    auto seg = [&](auto npc, int qa, int qb) {    // chunks [qa, qb) of unit qa >> 6 (even bounds)
        constexpr int NP = decltype(npc)::value;
        constexpr int NA = NP / 2;
        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; i++) acc[i] = 0.f;
#pragma unroll 1
        for (int q = qa; q < qb; q += 2) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int j = q + h - q0;
                const int jl = j + LA;
                if (stage_lead && jl < len && (jl & (NWG - 1)) == wg) stage(jl);
                __syncwarp();                      // stage leads converged again before the .aligned wgmma ops
                const unsigned st = (unsigned)j & (S - 1);
                if (!(EXP & 4)) hw_bar_wait(bfull0 + st * 8, (j >> LS) & 1);
                const uint64_t dsc = desc0 + st * (STGSZ >> 4);   // stage st, k16 step b: + 2 b (32 B)
                hw_fence_acc<NA>(acc);
                hw_wg_fence();
                if (EXP & 1) {
#pragma unroll
                    for (int b = 0; b < 4; b++)
                        acc[b] += __uint_as_float(a[h][b][0] ^ a[h][b][1] ^ a[h][b][2] ^ a[h][b][3]);
                } else {
#pragma unroll
                    for (int b = 0; b < 4; b++) hw_mma<NP>(acc, a[h][b], dsc + 2 * b);
                }
                hw_wg_commit();
                hw_wg_wait<1>();                   // chunk j-1's HGMMAs done: a[h^1] and its B stage are free
                hw_fence_acc<NA>(acc);
                if (wg_lead && !(EXP & 4) && (q + h) > qa) hw_bar_arrive(bempty0 + ((unsigned)(j - 1) & (S - 1)) * 8);
                if (q + h + 1 < q1) {
                    asm volatile("cp.async.wait_group %0;" :: "n"(WD - 2) : "memory");
                    decode(j + 1, h ^ 1);
                }
                ws_issue();                        // slot of chunk j (decoded) takes chunk j + WD
            }
        }
        hw_wg_wait<0>();
        hw_fence_acc<NA>(acc);
        if (wg_lead && !(EXP & 4)) hw_bar_arrive(bempty0 + ((unsigned)(qb - 1 - q0) & (S - 1)) * 8);
        const int u = qa >> 6;
        const int v = u / NRB, rb = u - v * NRB;
        if (EXP & 8) {
            if (acc[0] == 123.f) dst[0] = __float2bfloat16_rn(acc[NA - 1]);
            return;
        }
        if (qa == (u << 6) && qb == (u << 6) + 64) {
            epilogue(npc, acc, v, rb);
        } else {                                   // split unit: fp32 partial now, arrival after the range
            // [unit][warp][group of 4 floats][lane][4]: each red.v4 of a warp covers 512 contiguous bytes
            float* pp = part + ((size_t)u * NCW + warp) * (HW_PSTR * 32) + lane * 4;
#pragma unroll
            for (int jj = 0; jj < NA / 4; jj++) red4(pp + jj * 128, acc + 4 * jj);
            pend_u[npend] = u;
            pend_c[npend] = qb - qa;
            npend++;
        }
    };

#pragma unroll 1
    for (int qa = q0; qa < q1;) {
        const int u = qa >> 6;
        const int qb = min(q1, (u + 1) << 6);
        hw_np<NPMAX>(T.n[u / NRB], [&](auto npc) { seg(npc, qa, qb); });
        qa = qb;
    }
    if (npend == 0 || (EXP & 8)) return;
    // ---- split units: one arrival per CTA per unit (consumer threads only); the last arriver runs the epilogue
    __threadfence();
    hw_cbar(NCW * 32);
    if (tid == 0)
        for (int k = 0; k < npend; k++) {
            const int old = atomicAdd(tcnt + pend_u[k], pend_c[k]);
            s_last[k] = (old + pend_c[k] == NKC);
        }
    hw_cbar(NCW * 32);
    for (int k = 0; k < npend; k++) {
        if (!s_last[k]) continue;
        __threadfence();
        const int u = pend_u[k];
        const int v = u / NRB, rb = u - v * NRB;
        hw_np<NPMAX>(T.n[v], [&](auto npc) {
            constexpr int NA = decltype(npc)::value / 2;
            float acc[NA];
            float4* pp = reinterpret_cast<float4*>(part + ((size_t)u * NCW + warp) * (HW_PSTR * 32) + lane * 4);
#pragma unroll
            for (int j = 0; j < NA / 4; j++) {
                const float4 t4 = __ldcg(pp + j * 32);
                acc[4 * j] = t4.x; acc[4 * j + 1] = t4.y; acc[4 * j + 2] = t4.z; acc[4 * j + 3] = t4.w;
                __stcg(pp + j * 32, make_float4(0.f, 0.f, 0.f, 0.f));
            }
            epilogue(npc, acc, v, rb);
        });
        if (tid == 0) tcnt[u] = 0;
    }
}

template <int KIND, int NWG, int WD, int S, int NPMAX, int EXP>
__global__ void __launch_bounds__(NWG * 128, 1) hw_kernel(
    const uint4* __restrict__ codes, const unsigned* __restrict__ sfs32, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const __nv_bfloat16* __restrict__ bimg,
    __nv_bfloat16* __restrict__ dst, float* __restrict__ ssq, float* __restrict__ part, int* __restrict__ tcnt,
    Mul mul, int nfloor, int pdl) {
    hw_role<KIND, NWG, WD, S, NPMAX, EXP>(codes, sfs32, gs, pw, meta, bimg, dst, ssq, part, tcnt, mul, nfloor, pdl,
                                          (int)blockIdx.x, (int)gridDim.x);
}

template <int KIND, int NWG, int WD, int S, int NPMAX, int EXP>
static void hw_launch(torch::Tensor& codes, torch::Tensor& sfs, torch::Tensor& gs, torch::Tensor& pw,
                      torch::Tensor& meta, torch::Tensor& bimg, torch::Tensor& dst, torch::Tensor& ssq,
                      torch::Tensor& part, torch::Tensor& tcnt, int nblk, int nfloor, int pdl) {
    auto k = hw_kernel<KIND, NWG, WD, S, NPMAX, EXP>;
    constexpr int NCW = NWG * 4;
    constexpr int STGB = (KIND == 1) ? (NCW / 8) * NPMAX * 128 : NPMAX * (NCW * 16 + 8) * 2 + NCW * NPMAX * 4;
    const int smem = S * NPMAX * 128 + 1024 + NCW * WD * 576 + STGB;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NWG * 128);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k,
        reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(sfs.data_ptr()),
        (const float*)gs.data_ptr<float>(), (const float*)pw.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(bimg.data_ptr()), reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        ssq.data_ptr<float>(), part.data_ptr<float>(), tcnt.data_ptr<int>(), mk_mul(1), nfloor, pdl);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "hw launch (smem ", smem, "): ", cudaGetErrorString(e));
}

void hwx(torch::Tensor meta, torch::Tensor tos, torch::Tensor x, torch::Tensor img, int64_t nbmax, int64_t nblk,
         int64_t pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, hw_xgather, (const int*)meta.data_ptr<int>(), (const int*)tos.data_ptr<int>(),
                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                       reinterpret_cast<__nv_bfloat16*>(img.data_ptr()), (int)nbmax, (int)pdl);
}

// variant v: kind 1 (W13 + SwiGLU) or 2 (W2 + ssq)
void hw(int64_t var, int64_t kind, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
        torch::Tensor meta, torch::Tensor bimg, torch::Tensor dst, torch::Tensor ssq, torch::Tensor part,
        torch::Tensor tcnt, int64_t nblk, int64_t nfloor, int64_t pdl) {
#define HW_CASE(V, NWG, WD, S, NPMAX, EXP) \
    if (var == V) { \
        if (kind == 1) hw_launch<1, NWG, WD, S, NPMAX, EXP>(codes, sfs, gs, pw, meta, bimg, dst, ssq, part, tcnt, (int)nblk, (int)nfloor, (int)pdl); \
        else hw_launch<2, NWG, WD, S, NPMAX, EXP>(codes, sfs, gs, pw, meta, bimg, dst, ssq, part, tcnt, (int)nblk, (int)nfloor, (int)pdl); \
        return; \
    }

#undef HW_CASE
    TORCH_CHECK(false, "hw: unknown variant");
}

#define HW5C_GT(v) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v) :: "memory")
#define HW5C_CLK(v) do { if constexpr ((EXP & 1024) != 0) asm volatile("mov.u32 %0, %%clock;" : "=r"(v) :: "memory"); } while (0)

DINL void hw6_st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DINL int hw6_ld_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
constexpr int HW5C_TLOFF = 67584;
constexpr int HW5C_TLP = 48;
constexpr int HW5C_STR = 32;

// ===================== moe-hot v5b: chunk pairs, producer warpgroup, 4 pair-stages =====================
DINL void hw5_setmaxnreg_inc112() { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory"); }
DINL void hw5_setmaxnreg_dec32() { asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory"); }
DINL void hw5_lds128(uint4& w, unsigned addr) {
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(addr) : "memory");
}
DINL void hw5_lds32(unsigned& v, unsigned addr) {
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
}
// one lane's 8 rows x k16 x 4 steps of a k64 chunk: codes w (16 B), scale word sw (pair; odd selects the chunk) -> bf16 A
DINL void hw5_decode(const uint4& w, unsigned sw, int odd, unsigned (&ab)[4][4], Mul mul) {
    const unsigned S2 = sfbf(sw, odd);
    const unsigned bl = blo2(S2), bh = bhi2(S2);
#pragma unroll
    for (int b = 0; b < 4; b++) {
        unsigned d[4];
        dqA<3>(u4c(w, b), d, mul);
        ab[b][0] = bmul2u(d[0], bl); ab[b][1] = bmul2u(d[1], bh);
        ab[b][2] = bmul2u(d[2], bl); ab[b][3] = bmul2u(d[3], bh);
    }
}

template <int KIND, int NPMAX>
struct Hw5bCfg {
    static constexpr int PS = (NPMAX > 96) ? 3 : 4;   // pair stages in the ring (smem: 4 x 50 KB + 38 KB does not fit at 128)
    static constexpr int NWG = 4, NCW = 16, NTHR = 512;
    static constexpr int R = (KIND == 1) ? 8192 : 4096;
    static constexpr int NRB = R / 256;
    static constexpr int GPU_ = NKC / 2;           // pairs per unit
    static constexpr int WB = NCW * 512;           // codes of one chunk (8 KB)
    static constexpr int WB2 = 2 * WB;             // codes of the pair (16 KB)
    static constexpr int SB = NCW * 128;           // scale words (2 KB)
    static constexpr int PB = WB2 + SB;            // pair block (global and in the stage) = 18432 B
    static constexpr int BOFF = PB;                // first B chunk of the stage (1 KB aligned)
    static constexpr int BSTG = NPMAX * 128;       // one B chunk
    static constexpr int STGSZ = BOFF + 2 * BSTG;
    static constexpr int NPH = NPMAX / 2;
    static constexpr int STGB = (KIND == 1) ? (NCW / 8) * NPMAX * 128 : NPH * (NCW * 16 + 8) * 2 + NCW * NPH * 4;
    static constexpr int SMEM = PS * STGSZ + 1024 + STGB;
    static_assert(BOFF % 1024 == 0 && BSTG % 1024 == 0 && NPMAX % 16 == 0 && NPMAX <= HW_NBMAX && SMEM <= 232448, "hw5b cfg");
};

template <int KIND, int NPMAX, int SKEW, int EXP>
__global__ void __launch_bounds__(640, 1) hw6_kernel(
    const unsigned char* __restrict__ pairs, const unsigned* __restrict__ sfs_unused, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const __nv_bfloat16* __restrict__ bimg,
    __nv_bfloat16* __restrict__ dst, float* __restrict__ ssq, float* __restrict__ part, int* __restrict__ tcnt,
    Mul mul, int nfloor, int pdl, int pf) {
    using C = Hw5bCfg<KIND, NPMAX>;
  constexpr bool MC_RING = true;   // [moe-chain] drain ring (moe_chain_drain_mk.py --mode ring12)
    constexpr int PS = C::PS, S = PS, NWG = C::NWG, NCW = C::NCW, NTHR = C::NTHR, NRB = C::NRB, GPU_ = C::GPU_;
    constexpr int WB = C::WB, WB2 = C::WB2, PB = C::PB, BOFF = C::BOFF, BSTG = C::BSTG, STGSZ = C::STGSZ, NPH = C::NPH;
    (void)sfs_unused; (void)pf;
    extern __shared__ __align__(1024) unsigned char hw_dyn[];
    __shared__ __align__(8) uint64_t bfull[PS], bempty[PS];
    __shared__ HwTab T;
    __shared__ int s_last[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
    const int g = lane >> 2, c = lane & 3;
    const int cta = blockIdx.x;
    // ORDER (proj-v 10-27): META_PD here and the hot table (hw_tiles_warp below) are read BEFORE this kernel's PDL
    // wait. That is safe only because our PDL predecessor releases us after rk0's writes are complete: hwx6
    // triggers after its own griddepcontrol.wait (hw6<1>), rgc<1> triggers after it has seen rk0's tables flag
    // (hw6<2>). Moving either trigger earlier makes these reads race with rk0.
    const int gd_ = __ldcg(meta + META_PD);                // [moe-chain] L1: per-draw hot grid (0 = gridDim.x)
    const int ncta = (gd_ > 0) ? min((int)gridDim.x, gd_) : (int)gridDim.x;
    if (cta >= ncta) {                                     // surplus hot CTA: no work, no flags
        if (pdl) asm volatile("griddepcontrol.launch_dependents;");
        return;
    }
    const bool et_ = pdl && (pf & 1);   // [moe-p3] ET: release rgc<1> at entry (it reads rk0's tables via hflag)
                                        // [moe-p6] ET2: also hw6<2> -> rgc<2> (it polls hflag / hflag+1 itself)
    if (et_) asm volatile("griddepcontrol.launch_dependents;");
    unsigned long long g_ent = 0, g_tl = 0, g_beg = 0, g_pw = 0, g_p1 = 0;
    unsigned c_ent = 0;
    if constexpr ((EXP & 1024) != 0) { HW5C_GT(g_ent); asm volatile("mov.u32 %0, %%clock;" : "=r"(c_ent) :: "memory"); }
    if (warp == 0) {
        hw_tiles_warp(meta, T, NPMAX);
        __syncwarp();
        if (lane == 0) {
            long long acc_c = 0;
            for (int v = 0; v < T.nv; v++) {
                T.pc[v] = acc_c;
                acc_c += (long long)NRB * GPU_ * max((T.n[v] + 15) & ~15, nfloor);
            }
            T.pc[T.nv] = acc_c;
            for (int i = 0; i < PS; i++) {
                hw_bar_init(hw_su(&bfull[i]), 1);
                hw_bar_init(hw_su(&bempty[i]), NWG);
            }
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
    }
    __syncthreads();
    if constexpr ((EXP & 1024) != 0) HW5C_GT(g_tl);
    const int nv = T.nv;
    const long long Ct = T.pc[nv];
    auto grp_of_cost = [&](long long x) -> int {   // cost point -> pair index
        if (x >= Ct) return nv * NRB * GPU_;
        int lo = 0, hi = nv - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (T.pc[mid] <= x) lo = mid; else hi = mid - 1;
        }
        const unsigned w = (unsigned)max((T.n[lo] + 15) & ~15, nfloor);
        return lo * NRB * GPU_ + (int)min((unsigned)(x - T.pc[lo] + w - 1) / w, (unsigned)(NRB * GPU_));
    };
    // cost cut of CTA c (32-bit: Ct <= 64 tiles x 1024 pairs x 128 = 8.4 M, x 132 < 2^32)
    auto cut = [&](int c) -> long long { return (long long)((unsigned)Ct * (unsigned)c / (unsigned)ncta); };
    const int g0 = (Ct > 0) ? grp_of_cost(cut(cta)) : 0;       // this CTA's pair range [g0, g1)
    const int g1 = (Ct > 0) ? grp_of_cost(cut(cta + 1)) : 0;
    if (pdl && !et_) asm volatile("griddepcontrol.launch_dependents;");
    if (g0 >= g1) return;
    const int len = g1 - g0;
    const unsigned sb = (hw_su(hw_dyn) + 1023u) & ~1023u;
    const unsigned bfull0 = hw_su(&bfull[0]), bempty0 = hw_su(&bempty[0]);

    if (wg == NWG) {                               // ================= producer warpgroup =================
        hw5_setmaxnreg_dec32();
        if (EXP & 64) return;
        if (warp != NCW || lane != 0) return;
        int u_cur = -1, nvb = 0;
    const uint64_t wpol_ = hw_pol_ef();   // [moe-chain] drain --ef: weights evict_first
        const unsigned char* pp = pairs;
        const __nv_bfloat16* pb = bimg;
        int j0 = 0;
        if constexpr ((EXP & 2048) != 0) {
            const int npre = min(len, PS);
            for (int j = 0; j < npre; j++) {             // weights first (stage j is fresh: no empty wait)
                const int q = g0 + j, u = q >> 5, k2 = q & 31;
                const int v = u / NRB, rb = u - v * NRB;
                const unsigned bar = bfull0 + j * 8;
                hw_bar_tx(bar, PB + 2u * (unsigned)(T.n[v] * 128));
        hw_bulk_h(sb + j * STGSZ, pairs + ((size_t)T.e[v] * NRB + rb) * ((size_t)GPU_ * PB) + (size_t)k2 * PB, PB, bar, wpol_);
            }
            {                                                  // [moe-chain] rw4p: pdl 2 = wait for hw6<1> via the flag
                if (KIND == 2 && pdl == 2) {
                    const int* hf = reinterpret_cast<const int*>(sfs_unused) + 2;
                    while (ld_rlx32(hf) == 0) __nanosleep(32);   // [moe-p6] #8: relaxed poll, one acquire
                    (void)ld_acq(hf);   // the one acquire
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                } else if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
            }
            if constexpr ((EXP & 1024) != 0) HW5C_GT(g_pw);
            for (int j = 0; j < npre; j++) {             // then their B chunks
                const int q = g0 + j, u = q >> 5, k2 = q & 31;
                const int v = u / NRB;
                const unsigned nb = T.n[v] * 128, bar = bfull0 + j * 8, s0 = sb + j * STGSZ;
                const __nv_bfloat16* pbj = bimg + (size_t)T.ib[v] * HD;
                hw_bulk(s0 + BOFF, pbj + (size_t)(2 * k2) * (nb >> 1), nb, bar);
                hw_bulk(s0 + BOFF + BSTG, pbj + (size_t)(2 * k2 + 1) * (nb >> 1), nb, bar);
                if constexpr ((EXP & 1024) != 0) { if (j == 0) HW5C_GT(g_p1); }
            }
            j0 = npre;
        } else {
            {                                                  // [moe-chain] rw4p: pdl 2 = wait for hw6<1> via the flag
                if (KIND == 2 && pdl == 2) {
                    const int* hf = reinterpret_cast<const int*>(sfs_unused) + 2;
                    while (ld_rlx32(hf) == 0) __nanosleep(32);   // [moe-p6] #8: relaxed poll, one acquire
                    (void)ld_acq(hf);   // the one acquire
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                } else if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
            }   // B images come from hw6<1>
            if constexpr ((EXP & 1024) != 0) HW5C_GT(g_pw);
        }
        for (int j = j0; j < len; j++) {
            const int st = j % PS, ph = (j / PS) & 1;      // PS is 3 or 4: no & (PS - 1) (a second arrive on a live phase faults)
            if (j >= PS) hw_bar_wait(bempty0 + st * 8, ph ^ 1);
            const int q = g0 + j, u = q >> 5, k2 = q & 31;
            if (u != u_cur) {
                const int v = u / NRB, rb = u - v * NRB;
                nvb = T.n[v] * 128;
                pp = pairs + ((size_t)T.e[v] * NRB + rb) * ((size_t)GPU_ * PB);
                pb = bimg + (size_t)T.ib[v] * HD;
                u_cur = u;
            }
            const unsigned s0 = sb + st * STGSZ, bar = bfull0 + st * 8;
            const unsigned txb = ((EXP & 16) ? 0u : (unsigned)PB) + ((EXP & 4) ? 0u : 2u * nvb);
            if (txb) hw_bar_tx(bar, txb); else hw_bar_arrive(bar);
      if (!(EXP & 16)) hw_bulk_h(s0, pp + (size_t)k2 * PB, PB, bar, wpol_);
            if (!(EXP & 4)) {
                hw_bulk(s0 + BOFF, pb + (size_t)(2 * k2) * (nvb >> 1), nvb, bar);
                hw_bulk(s0 + BOFF + BSTG, pb + (size_t)(2 * k2 + 1) * (nvb >> 1), nvb, bar);
            }
            if constexpr ((EXP & 1024) != 0) { if (j == 0) HW5C_GT(g_p1); }
    }
    if constexpr (MC_RING) {            // [moe-chain] drain ring: our last segment's split-unit partials, as extra stages
      const int ul = (g1 - 1) >> 5;
      if (max(g0, ul << 5) == (ul << 5) && g1 < (ul << 5) + GPU_) {
        const int rows = hw_np_val<NPMAX>(T.n[ul / NRB]) >> 3;      // 16-byte rows per consumer thread (NA / 4 fp32, NA / 8 bf16)
        const int uend = (ul << 5) + GPU_;
        int j = len;
        for (int c2 = cta + 1; c2 < ncta; c2++) {
          const int e2 = grp_of_cost(cut(c2 + 1));
          if (e2 > grp_of_cost(cut(c2))) {
            unsigned spins = 0;
            while (ld_rlx32(tcnt + c2) == 0) { if (++spins > (1u << 26)) __trap(); }   // [moe-p6] #7: relaxed spin
            (void)hw6_ld_acquire(tcnt + c2);   // the one acquire
            asm volatile("fence.proxy.async.global;" ::: "memory");
            const unsigned char* src = reinterpret_cast<const unsigned char*>(part) + (size_t)c2 * ((HW_PSTR / 4) * NCW * 32 * 16);
            for (int r0 = 0; r0 < rows; r0 += 4, j++) {
              const int st = j % PS, ph = (j / PS) & 1;
              if (j >= PS) hw_bar_wait(bempty0 + st * 8, ph ^ 1);
              const unsigned bytes = (unsigned)min(4, rows - r0) * (NCW * 32 * 16);
              const unsigned bar = bfull0 + st * 8;
              hw_bar_tx(bar, bytes);
              hw_bulk(sb + st * STGSZ, src + (size_t)r0 * (NCW * 32 * 16), bytes, bar);
            }
          }
          if (e2 >= uend) break;
        }
      }
        }
        if constexpr ((EXP & 1024) != 0) {
            unsigned long long g_pe; HW5C_GT(g_pe);
            unsigned* d = reinterpret_cast<unsigned*>(const_cast<unsigned*>(sfs_unused)) + (cta * 16 + 15) * HW5C_STR;
            d[24] = (unsigned)g_pw; d[25] = (unsigned)g_p1; d[26] = (unsigned)g_pe;
        }
        return;
    }
    // ================= consumer warpgroups =================
    hw5_setmaxnreg_inc112();
    unsigned s_wf = 0, s_dec = 0, s_iss = 0, s_wm = 0, s_tl = 0, s_np = 0, t_beg = 0;
    if constexpr ((EXP & 1024) != 0) { asm volatile("mov.u32 %0, %%clock;" : "=r"(t_beg) :: "memory"); HW5C_GT(g_beg); }
    const bool wg_lead = ((warp & 3) == 0) && lane == 0;
    const uint64_t desc0 = hw_desc(sb + BOFF);     // + st * (STGSZ >> 4) + chunk * (BSTG >> 4) + 2 b
    const unsigned my_w = sb + warp * 512 + lane * 16;
    const unsigned my_s = sb + WB2 + warp * 128 + lane * 4;
    unsigned a[2][4][4];
    int st = 0, ph = 0;                            // ring slot / phase of the next pair
    int npend = 0, pend_u[2] = {0, 0}, pend_c[2] = {0, 0};
    // SKEW: warpgroups 2-3 start half a pair behind 0-1 (named barrier 2: 0-1 arrive after their first decode), so the
    // ALU decode of one half overlaps the HGMMAs of the other instead of all four WGs decoding and issuing in lockstep
    bool first = true;
    if (SKEW && wg >= 2) asm volatile("bar.sync 2, 512;" ::: "memory");

    unsigned char* const stg = hw_dyn + (sb - hw_su(hw_dyn)) + S * STGSZ;
    auto epilogue = [&](auto npc, const float* acc, int v, int rb) {
        constexpr int NP = decltype(npc)::value;
        const int N = T.n[v];
        const float gsc = gs[T.e[v]] * 128.f;
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(stg);
        hw_cbar(NTHR);                             // the previous epilogue's copy-out has read the staging tile
        if (KIND == 1) {
            const int lf = (warp & 7) * 8 + g, wf = lf >> 1, Gf = wf & 7;
            __nv_bfloat16* base = sp + (warp >> 3) * N * 64 + ((wf >> 3) << 1) + (lf & 1);
#pragma unroll
            for (int j = 0; j < NP / 8; j++)
#pragma unroll
                for (int l = 0; l < 2; l++) {
                    const int n = j * 8 + 2 * c + l;
                    if (n < N) {
                        const float hg = acc[4 * j + l] * gsc, hu = acc[4 * j + 2 + l] * gsc;
                        base[n * 64 + ((Gf ^ (n & 7)) << 3)] = __float2bfloat16_rn(hg / (1.f + __expf(-hg)) * hu);
                    }
                }
            hw_cbar(NTHR);
            const uint4* src = reinterpret_cast<const uint4*>(sp);
            uint4* gd = reinterpret_cast<uint4*>(dst + (size_t)T.ib[v] * HD + (size_t)rb * (NCW / 8) * N * 64);
            for (int i = tid; i < N * NCW; i += NTHR) gd[i] = src[i];
        } else {
            constexpr int RS = NCW * 16 + 8;       // padded staging row (bf16)
            constexpr int JH = NP / 16;            // j values per half (NP / 2 tokens per half <= NPH)
            float* ssqs = reinterpret_cast<float*>(stg + NPH * RS * 2);
            const int lr0 = warp * 16 + g;
            const int R0 = rb * (NCW * 16) + lr0;
            const float p0 = pw[R0] * gsc, p1 = pw[R0 + 8] * gsc;
            const int off = T.off[v];
            auto half = [&](auto hfc) {            // tokens [8 JH HF, 8 JH (HF + 1)) of the unit: stage, copy out, ssq
                constexpr int HF = decltype(hfc)::value;
                constexpr int n0 = HF * 8 * JH;
#pragma unroll
                for (int j = HF * JH; j < (HF + 1) * JH; j++)
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int n = j * 8 + 2 * c + l, nl = n - n0;
                        float s2 = 0.f;
                        if (n < N) {
                            const float z0 = acc[4 * j + l] * p0, z1 = acc[4 * j + 2 + l] * p1;
                            sp[nl * RS + lr0] = __float2bfloat16_rn(z0);
                            sp[nl * RS + lr0 + 8] = __float2bfloat16_rn(z1);
                            s2 = z0 * z0 + z1 * z1;
                        }
                        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
                        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
                        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
                        if (g == 0 && n < N) ssqs[warp * NPH + nl] = s2;
                    }
                hw_cbar(NTHR);
                constexpr int RU = NCW * 2;        // uint4 per token row of the unit (NCW * 16 bf16)
                const int nh = min(N - n0, 8 * JH);
                for (int i = tid; i < nh * RU; i += NTHR) {
                    const int nl = i / RU, k = i - nl * RU;
                    reinterpret_cast<uint4*>(dst + (size_t)(off + n0 + nl) * HD + rb * (NCW * 16))[k] =
                        reinterpret_cast<const uint4*>(sp + nl * RS)[k];
                }
                if (tid < nh) {
                    float t = 0.f;
#pragma unroll 4
                    for (int w = 0; w < NCW; w++) t += ssqs[w * NPH + tid];
                    atomicAdd(ssq + off + n0 + tid, t);
                }
            };
            half(std::integral_constant<int, 0>{});
            if (N > 8 * JH) {                      // second half after the first half's copy-out has read the staging tile
                hw_cbar(NTHR);
                half(std::integral_constant<int, 1>{});
            }
        }
    };

    auto seg = [&](auto npc, int ga, int gb) {    // pairs [ga, gb) of unit ga >> 5
        constexpr int NP = decltype(npc)::value;
        constexpr int NA = NP / 2;
        float acc[NA];
#pragma unroll
        for (int i = 0; i < NA; i++) acc[i] = 0.f;
#pragma unroll 1
        for (int gp = ga; gp < gb; gp++) {
            const unsigned so = (unsigned)st * STGSZ;
            unsigned t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
            HW5C_CLK(t0);
            if (!(EXP & 64)) hw_bar_wait(bfull0 + st * 8, ph);
            HW5C_CLK(t1);
            uint4 w0, w1;
            unsigned sw;
            hw5_lds128(w0, my_w + so);
            hw5_lds128(w1, my_w + so + WB);
            hw5_lds32(sw, my_s + so);
            const uint64_t dsc = desc0 + (uint64_t)((unsigned)st * (STGSZ >> 4));
            if constexpr (NP > 96) {               // acc = 64 regs: one chunk per HGMMA group (a[0] only)
                hw5_decode(w0, sw, 0, a[0], mul);
                if (SKEW && wg < 2 && first) { asm volatile("bar.arrive 2, 512;" ::: "memory"); }
                first = false;
                hw_fence_acc<NA>(acc);
                hw_wg_fence();
#pragma unroll
                for (int b = 0; b < 4; b++) hw_mma<NP>(acc, a[0][b], dsc + 2 * b);
                hw_wg_commit();
                hw_wg_wait<0>();
                hw_fence_acc<NA>(acc);
                hw5_decode(w1, sw, 1, a[0], mul);
                hw_fence_acc<NA>(acc);
                hw_wg_fence();
#pragma unroll
                for (int b = 0; b < 4; b++) hw_mma<NP>(acc, a[0][b], dsc + (BSTG >> 4) + 2 * b);
                hw_wg_commit();
                hw_wg_wait<0>();
                hw_fence_acc<NA>(acc);
            } else {                               // both chunks decoded, one group of 8 HGMMAs
                if constexpr ((EXP & 2) != 0) {
#pragma unroll
                    for (int b = 0; b < 4; b++) {
                        a[0][b][0] = w0.x; a[0][b][1] = w0.y; a[0][b][2] = w0.z; a[0][b][3] = w0.w;
                        a[1][b][0] = w1.x; a[1][b][1] = w1.y; a[1][b][2] = w1.z; a[1][b][3] = sw;
                    }
                } else {
                    hw5_decode(w0, sw, 0, a[0], mul);
                    hw5_decode(w1, sw, 1, a[1], mul);
                }
                if (SKEW && wg < 2 && first) { asm volatile("bar.arrive 2, 512;" ::: "memory"); }
                first = false;
                if constexpr ((EXP & (1 | 1024)) != 0) {   // keep the decode alive / complete before the stamp
#pragma unroll
                    for (int h = 0; h < 2; h++)
                        asm volatile("" :: "r"(a[h][0][0]), "r"(a[h][0][1]), "r"(a[h][0][2]), "r"(a[h][0][3]),
                                     "r"(a[h][1][0]), "r"(a[h][1][1]), "r"(a[h][1][2]), "r"(a[h][1][3]),
                                     "r"(a[h][2][0]), "r"(a[h][2][1]), "r"(a[h][2][2]), "r"(a[h][2][3]),
                                     "r"(a[h][3][0]), "r"(a[h][3][1]), "r"(a[h][3][2]), "r"(a[h][3][3]) : "memory");
                }
                HW5C_CLK(t2);
                hw_fence_acc<NA>(acc);
                hw_wg_fence();
                if constexpr ((EXP & 1) == 0) {
#pragma unroll
                    for (int b = 0; b < 4; b++) hw_mma<NP>(acc, a[0][b], dsc + 2 * b);
#pragma unroll
                    for (int b = 0; b < 4; b++) hw_mma<NP>(acc, a[1][b], dsc + (BSTG >> 4) + 2 * b);
                }
                hw_wg_commit();
                HW5C_CLK(t3);
                hw_wg_wait<0>();
                hw_fence_acc<NA>(acc);
                HW5C_CLK(t4);
            }
            if (!(EXP & (64 | 128)) && wg_lead) hw_bar_arrive(bempty0 + st * 8);
            if (++st == PS) { st = 0; ph ^= 1; }
            HW5C_CLK(t5);
            if constexpr ((EXP & 1024) != 0) {
                s_wf += t1 - t0; s_dec += t2 - t1; s_iss += t3 - t2; s_wm += t4 - t3; s_tl += t5 - t4;
                if (cta == 0 && lane == 0 && s_np < HW5C_TLP) {
                    unsigned* tl = reinterpret_cast<unsigned*>(const_cast<unsigned*>(sfs_unused)) + HW5C_TLOFF + (warp * HW5C_TLP + s_np) * 5;
                    tl[0] = t0; tl[1] = t1; tl[2] = t2; tl[3] = t3; tl[4] = t4;
                }
                s_np++;
            }
        }
        const int u = ga >> 5;
        const int v = u / NRB, rb = u - v * NRB;
        if (ga == (u << 5) && gb == (u << 5) + GPU_) {
            epilogue(npc, acc, v, rb);
        } else if (ga > (u << 5)) {                // contributor (first segment, starts mid-unit): plain partial + flag
            float4* pp = reinterpret_cast<float4*>(part) + (size_t)cta * ((HW_PSTR / 4) * NCW * 32) + warp * 32 + lane;
#pragma unroll
            for (int jj = 0; jj < NA / 4; jj++)
        *reinterpret_cast<float4*>(pp + jj * (NCW * 32)) = make_float4(acc[4 * jj], acc[4 * jj + 1], acc[4 * jj + 2], acc[4 * jj + 3]);
            hw_cbar(NTHR);                       // [moe-p6] #6: barrier + tid 0's st.release release the partial
            if (tid == 0) hw6_st_release(tcnt + cta, 1);
        } else {                                   // owner: the unit's head = this CTA's last segment
            const int uend = (u << 5) + GPU_;
      if constexpr (MC_RING) {          // [moe-chain] drain ring: the producer streams each contributor's partial in
        for (int c2 = cta + 1; c2 < ncta; c2++) {
          const int e2 = grp_of_cost(cut(c2 + 1));
          if (e2 > grp_of_cost(cut(c2))) {
#pragma unroll
            for (int jj = 0; jj < NA / 4; jj++) {
              if ((jj & 3) == 0) hw_bar_wait(bfull0 + st * 8, ph);
              uint4 w4;
              hw5_lds128(w4, my_w + (unsigned)st * STGSZ + (unsigned)(jj & 3) * (NCW * 32 * 16));
              acc[4 * jj] += __uint_as_float(w4.x); acc[4 * jj + 1] += __uint_as_float(w4.y);
              acc[4 * jj + 2] += __uint_as_float(w4.z); acc[4 * jj + 3] += __uint_as_float(w4.w);
              if ((jj & 3) == 3 || jj == NA / 4 - 1) {
                hw_cbar(NTHR);                                  // every consumer is done with this slot
                if (wg_lead) hw_bar_arrive(bempty0 + st * 8);
                if (++st == PS) { st = 0; ph ^= 1; }
              }
            }
            if (tid == 0) tcnt[c2] = 0;
          }
          if (e2 >= uend) break;
        }
      } else {
            for (int c2 = cta + 1; c2 < ncta; c2++) {
                const int e2 = grp_of_cost(cut(c2 + 1));
                if (e2 > grp_of_cost(cut(c2))) {           // non-empty range: c2 contributed a partial
                    if (tid == 0) {
                        unsigned spins = 0;
                        while (hw6_ld_acquire(tcnt + c2) == 0) { if (++spins > (1u << 24)) __trap(); }
                    }
                    hw_cbar(NTHR);
                    __threadfence();
                    const float4* pp = reinterpret_cast<const float4*>(part) + (size_t)c2 * ((HW_PSTR / 4) * NCW * 32) + warp * 32 + lane;
#pragma unroll
                    for (int jj = 0; jj < NA / 4; jj++) {
                        const float4 t4 = __ldcg(pp + jj * (NCW * 32));
                        acc[4 * jj] += t4.x; acc[4 * jj + 1] += t4.y; acc[4 * jj + 2] += t4.z; acc[4 * jj + 3] += t4.w;
                    }
                    if (tid == 0) tcnt[c2] = 0;
                }
                if (e2 >= uend) break;                    // c2's range reaches the unit end
        }
            }
            epilogue(npc, acc, v, rb);
        }
    };

#pragma unroll 1
    for (int ga = g0; ga < g1;) {
        const int u = ga >> 5;
        const int gb = min(g1, (u + 1) << 5);
        hw_np<NPMAX>(T.n[u / NRB], [&](auto npc) { seg(npc, ga, gb); });
        ga = gb;
    }
    if constexpr ((EXP & 1024) != 0) {
        unsigned t_end;
        asm volatile("mov.u32 %0, %%clock;" : "=r"(t_end) :: "memory");
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        if (lane == 0) {
            unsigned long long g_end; HW5C_GT(g_end);
            unsigned* d = reinterpret_cast<unsigned*>(const_cast<unsigned*>(sfs_unused)) + (cta * 16 + warp) * HW5C_STR;
            d[0] = s_np; d[1] = s_wf; d[2] = s_dec; d[3] = s_iss; d[4] = s_wm; d[5] = s_tl;
            d[6] = t_beg; d[7] = t_end; d[8] = smid; d[9] = (unsigned)len; d[10] = (unsigned)npend;
            d[11] = (unsigned)g_ent; d[12] = (unsigned)g_tl; d[13] = (unsigned)g_beg; d[14] = (unsigned)g_end;
            d[15] = (unsigned)g_end; d[16] = c_ent; d[17] = t_end;
        }
    }
    if (npend == 0 || (EXP & 8)) return;
    // ---- split units: one arrival per CTA per unit (consumer threads only); the last arriver runs the epilogue
    __threadfence();
    hw_cbar(NTHR);
    if (tid == 0)
        for (int k = 0; k < npend; k++) {
            const int old = atomicAdd(tcnt + pend_u[k], pend_c[k]);
            s_last[k] = (old + pend_c[k] == NKC);
        }
    hw_cbar(NTHR);
    for (int k = 0; k < npend; k++) {
        if (!s_last[k]) continue;
        __threadfence();
        const int u = pend_u[k];
        const int v = u / NRB, rb = u - v * NRB;
        hw_np<NPMAX>(T.n[v], [&](auto npc) {
            constexpr int NA = decltype(npc)::value / 2;
            float acc[NA];
            float4* pp = reinterpret_cast<float4*>(part + ((size_t)u * NCW + warp) * (HW_PSTR * 32) + lane * 4);
#pragma unroll
            for (int j = 0; j < NA / 4; j++) {
                const float4 t4 = __ldcg(pp + j * 32);
                acc[4 * j] = t4.x; acc[4 * j + 1] = t4.y; acc[4 * j + 2] = t4.z; acc[4 * j + 3] = t4.w;
                __stcg(pp + j * 32, make_float4(0.f, 0.f, 0.f, 0.f));
            }
            epilogue(npc, acc, v, rb);
        });
        if (tid == 0) tcnt[u] = 0;
    }
    if constexpr ((EXP & 1024) != 0) {
        unsigned long long g_x; HW5C_GT(g_x);
        unsigned c_x; asm volatile("mov.u32 %0, %%clock;" : "=r"(c_x) :: "memory");
        if (lane == 0) {
            unsigned* d = reinterpret_cast<unsigned*>(const_cast<unsigned*>(sfs_unused)) + (cta * 16 + warp) * HW5C_STR;
            d[15] = (unsigned)g_x; d[17] = c_x;
        }
    }
}

template <int KIND, int NPMAX, int SKEW, int EXP>
static void hw6_launch(torch::Tensor& codes, torch::Tensor& sfs, torch::Tensor& gs, torch::Tensor& pw,
                        torch::Tensor& meta, torch::Tensor& bimg, torch::Tensor& dst, torch::Tensor& ssq,
                        torch::Tensor& part, torch::Tensor& tcnt, int nblk, int nfloor, int pdl, int pf) {
    auto k = hw6_kernel<KIND, NPMAX, SKEW, EXP>;
    const int smem = Hw5bCfg<KIND, NPMAX>::SMEM;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(640);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k,
        reinterpret_cast<const unsigned char*>(codes.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(sfs.data_ptr()),
        (const float*)gs.data_ptr<float>(), (const float*)pw.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(bimg.data_ptr()), reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        ssq.data_ptr<float>(), part.data_ptr<float>(), tcnt.data_ptr<int>(), mk_mul(1), nfloor, pdl, pf);
    const cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "hw6 launch (smem ", smem, "): ", cudaGetErrorString(e));
}

// variant v: kind 1 (W13 + SwiGLU -> W2 B image) or 2 (W2 + gs (1 + w) -> z rows + ssq)
void hw6(int64_t var, int64_t kind, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
          torch::Tensor meta, torch::Tensor bimg, torch::Tensor dst, torch::Tensor ssq, torch::Tensor part,
          torch::Tensor tcnt, int64_t nblk, int64_t nfloor, int64_t pdl, int64_t pf) {
#define HW5B_CASE(V, NPMAX, SKEW, EXP) \
    if (var == V) { \
        if (kind == 1) hw6_launch<1, NPMAX, SKEW, EXP>(codes, sfs, gs, pw, meta, bimg, dst, ssq, part, tcnt, (int)nblk, (int)nfloor, (int)pdl, (int)pf); \
        else hw6_launch<2, NPMAX, SKEW, EXP>(codes, sfs, gs, pw, meta, bimg, dst, ssq, part, tcnt, (int)nblk, (int)nfloor, (int)pdl, (int)pf); \
        return; \
    }
    HW5B_CASE(0, 96, 0, 2048)   // [proj-b] warpgroup skew off (SKEW 0)
#undef HW5B_CASE
    TORCH_CHECK(false, "hw6: unknown variant");
}

// hot x rows -> W13 B image, same image as hw_xgather but flattened over (tile, row, chunk, granule) with 4 granules
// per thread in flight (hw_xgather walks the tiles serially: one dependent HBM latency per tile)
__global__ void __launch_bounds__(1024) hw6_xgather(const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ img,
                                                   int nbmax, int pdl) {
    __shared__ HwTab T;
    __shared__ int pre[HW_VMAX + 1];
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    // ORDER: trigger only AFTER the wait above. hw6<1> (our PDL dependent) reads rk0's hot table and META_PD before
    // its own PDL wait (see hw6_kernel), so rk0 must be complete when we release it.
    asm volatile("griddepcontrol.launch_dependents;");
    if (threadIdx.x < 32) {
        hw_tiles_warp(meta, T, nbmax);
        __syncwarp();
        if (threadIdx.x == 0) {
            int a = 0;
            for (int v = 0; v < T.nv; v++) { pre[v] = a; a += T.n[v] * 512; }
            pre[T.nv] = a;
        }
    }
    __syncthreads();
    const int nv = T.nv, tot = pre[nv];
    const int stride = gridDim.x * blockDim.x;
    for (int i0 = blockIdx.x * blockDim.x + threadIdx.x; i0 < tot; i0 += 4 * stride) {
        uint4 w[4];
        __nv_bfloat16* dst[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int i = i0 + q * stride;
            dst[q] = nullptr;
            if (i < tot) {
                int lo = 0, hi = nv - 1;
                while (lo < hi) {
                    const int mid = (lo + hi + 1) >> 1;
                    if (pre[mid] <= i) lo = mid; else hi = mid - 1;
                }
                const int li = i - pre[lo];
                const int G = li & 7, kc = (li >> 3) & 63, r = li >> 9;
                const unsigned* src = reinterpret_cast<const unsigned*>(x + (size_t)__ldg(tok_of_slot + T.off[lo] + r) * HD + kc * 64);
                w[q].x = __ldg(src + G); w[q].y = __ldg(src + 8 + G); w[q].z = __ldg(src + 16 + G); w[q].w = __ldg(src + 24 + G);
                dst[q] = img + (size_t)T.ib[lo] * HD + (size_t)kc * T.n[lo] * 64 + r * 64 + ((G ^ (r & 7)) << 3);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; q++)
            if (dst[q]) *reinterpret_cast<uint4*>(dst[q]) = w[q];
    }
}

void hwx6(torch::Tensor meta, torch::Tensor tos, torch::Tensor x, torch::Tensor img, int64_t nbmax, int64_t nblk,
          int64_t pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(1024);   // [moe-p3] XG
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, hw6_xgather, (const int*)meta.data_ptr<int>(), (const int*)tos.data_ptr<int>(),
                       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                       reinterpret_cast<__nv_bfloat16*>(img.data_ptr()), (int)nbmax, (int)pdl);
}
"""
_MH6_CPP = r"""void hw(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
void hwx(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);
void hw6(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);
void hwx6(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);"""
_MH6_CFLAGS = ['-O3', '--use_fast_math', '-gencode=arch=compute_90a,code=sm_90a']

def hw_alloc(st, dev):
    """scratch for the hot path, kept in the rdm state dict: the two B images (x rows, W2 rows) and the
    per-unit fp32 partials + arrival counters (self-cleaning)."""
    import torch
    rows = 2048 + 16 * 64
    if "hw_ximg" not in st:
        st["hw_ximg"] = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=dev)
        st["hw_iimg"] = torch.zeros((rows, 4096), dtype=torch.bfloat16, device=dev)
        # per kind: tiles (64) x row-blocks (W13: 32 at NWG 4, 64 at NWG 2) units, NCW * 32 threads x 64 floats
        st["hw_part"] = torch.zeros(2 * 64 * 32 * 16 * 32 * 64, dtype=torch.float32, device=dev)
        st["hw_tcnt"] = torch.zeros(2 * 64 * 64, dtype=torch.int32, device=dev)
    return st

def hw5b_pack(st):
    """Pair blocks [E][NRB][32 kc2][18432 B] = [codes kc even 8 KB | codes kc odd 8 KB | scale words 2 KB], a lossless
    permutation of rdm's MT=1 tensors (same tile/lane/word layout as v4's hw4_c*/hw4_s*)."""
    import torch
    for kind, R in (("13", 8192), ("2", 4096)):
        if f"hw5b_c{kind}" in st:
            continue
        c = st[f"rd_c{kind}_m1"]                   # [E, TGS, 64, 1, 32, 16] uint8
        s = st[f"rd_s{kind}_m1"]                   # [E, TGS, 32, 1, 32] int32
        E = c.shape[0]
        NRB = R // 256
        cc = c.reshape(E, NRB, 16, 64, 512).permute(0, 1, 3, 2, 4).reshape(E, NRB, 32, 2 * 16 * 512)
        ss = s.reshape(E, NRB, 16, 32, 32).permute(0, 1, 3, 2, 4).contiguous().view(torch.uint8).reshape(E, NRB, 32, 16 * 32 * 4)
        st[f"hw5b_c{kind}"] = torch.cat([cc, ss], dim=-1).contiguous()
        st[f"hw5b_s{kind}"] = s                    # not read by the kernel (signature kept for the harness)
        torch.cuda.synchronize()
    return st

def hw5b_alloc(st, dev):
    hw_alloc(st, dev)
    return hw5b_pack(st)

_MW_MMIN = 192       # hot path only for M >= this
_MW_HOT_MIN = 17    # experts with >= this many routes are hot
_MW_NFLOOR = 64
_MW_NPMAX = 96
_MX_LCN = 264  # [moe-x] L-C: rgc<2> grid (2 per SM; CTAs beyond 2 (132 - G) work the pool)
_P3_CV1 = 42  # [moe-p3] rgc<1> smem carveout preference (percent of max smem; -1 = no attribute)
_P3_ET = 1  # [moe-p3] ET: 1 = hw6<1> triggers rgc<1> at entry
_P6_ET2 = 1  # [moe-p6] ET2: 1 = hw6<2> triggers rgc<2> at entry
_P3_CV2 = 42  # [moe-p3] rgc<2> smem carveout preference (percent of max smem; -1 = no attribute)
_MC_GMIN, _MC_GMAX = 32, 80   # [moe-chain] L1: hot grid range of the per-draw policy (rk0)


def _mw_forward(ext, st, x, ids, tw, ls, lc, TK, k, a, b):
    """rk0 (hot table) -> hot x image -> W13 (hot + cold) -> W2 (hot + cold) -> rk3; bf16 end to end."""
    M = x.shape[0]
    dev = x.device
    R = M * TK
    interb = torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
    zb = torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    half = st["hw_part"].numel() // 2
    thalf = st["hw_tcnt"].numel() // 2
    ext.rk0(ids, x, st["rd_zero"], st["rd_meta"], st["rd_tos"], st["rd_sor"], st["rd_ssq"], TK, ls, lc,
            8 * a["NTM"], RD_CW, 0, -1, st["rw3_hflag"])   # [moe-chain] L1: per-draw hot set and grid
    ext.hwx6(st["rd_meta"], st["rd_tos"], x, st["hw_ximg"], _MW_NPMAX, 66, 1)   # [moe-p3] XG: 66 CTAs x 1024 threads
    ext.hw6(0, 1, st["hw5b_c13"], st["hw5b_s13"], st["rd_gs13"], st["rd_pw"], st["rd_meta"], st["hw_ximg"],
            st["hw_iimg"], st["rd_ssq"], st["hw_part"][:half], st["hw_tcnt"][:thalf], _MC_GMAX, _MW_NFLOOR, 1, _P3_ET)   # [moe-p3] ET
    ext.rgc(k, st[f"rd_c13_m{a['MT']}"], st[f"rd_s13_m{a['MT']}"], st["rd_gs13"], st["rd_pw"], st["rd_meta"],
            st["rd_tos"], x, interb, st["rd_part1"], st["rd_tcnt1"], st["rd_ssq"], 2 * (132 - _MC_GMIN), RD_CW,
            st["rd_zero"], st["rw3_hflag"], (2 * (132 - _MC_GMIN)) | ((_P3_CV1 + 1) << 20))   # [moe-p3] carveout
    ext.hw6(0, 2, st["hw5b_c2"], st["rw3_hflag"], st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["hw_iimg"],
            zb, st["rd_ssq"], st["hw_part"][half:], st["hw_tcnt"][thalf:], _MC_GMAX, _MW_NFLOOR, 2, _P6_ET2)   # [moe-chain] rw4p, L1; [moe-p6] ET2
    ext.rgc(k + 1, st[f"rd_c2_m{b['MT']}"], st[f"rd_s2_m{b['MT']}"], st["rd_gs2"], st["rd_pw"], st["rd_meta"],
            st["rd_tos"], interb, zb, st["rd_part2"], st["rd_tcnt2"], st["rd_ssq"], _MX_LCN, RD_CW,
            st["rd_zero"], st["rw3_hflag"], (2 * (132 - _MC_GMIN)) | (1 << 30)   # [moe-x] L-C: surplus CTAs -> pool
            | ((_P3_CV2 + 1) << 20))                                            # [moe-p3] carveout
    if TK <= 8 and "rw3_pool" in st:            # rw3h lean finalize (bit-identical to rk3)
        ext.rk3x(st["rd_sor"], tw, st["rd_ssq"], zb, out, st["rw3_pool"], TK, b["PDL"], 1)
    else:
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, b["PDL"], 1)
    return out


# ===================== moe-cold rw3 (A): small-M chain without the routing kernel =====================
RW3_RMAX = 1024
RW3_CPP = ("void rgx(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
           "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
           "int64_t, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
           "void rk3x(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
           "int64_t, int64_t, int64_t);\n"
           "void rgc(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
           "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, "
           "torch::Tensor, int64_t);")
RW3_SRC = r"""
// ===================== moe-cold rw3 (A): self-routing gate/up kernel, flag-gated down kernel =====================
constexpr int RW3_RMAX = 1024;         // routes per call on this path (variant 6: tier 3 with 4 routes per thread)

DINL void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
DINL void st_rel(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

// Deterministic in-CTA routing for n_routes <= NTHR (one route per thread): rk0_kernel's tables (act table, hot
// table) in sm, tok_of_slot in shared memory (stos), slot_of_route to sor when non-null. Slot order inside an
// expert = route order (warp-match rank + per-warp prefix), so every CTA computes the same tables.
template <int NTHR>
DINL void route_lean(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
                     int hot_min, int* sm, int* stos, int* sor) {
    constexpr int NWR = NTHR / 32;
    __shared__ int wc[NWR][ELMAX];
    __shared__ int off[ELMAX];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    for (int i = tid; i < NWR * ELMAX; i += NTHR) (&wc[0][0])[i] = 0;
    int e = -1;
    if (tid < n_routes) { const int v = __ldcg(ids + tid) - ls; if (v >= 0 && v < lc) e = v; }
    const unsigned m = __match_any_sync(0xffffffffu, e);
    const int lr = __popc(m & ((1u << lane) - 1u));
    __syncthreads();
    if (e >= 0 && lr == 0) wc[wid][e] = __popc(m);
    __syncthreads();
    if (tid < 32) {                        // lane = local expert (ELMAX == 32)
        const int ee = tid;
        int ce = 0;
#pragma unroll
        for (int w = 0; w < NWR; w++) { const int t = wc[w][ee]; wc[w][ee] = ce; ce += t; }
        // ---- rk0_kernel's warp-0 scan (ce = this expert's route count)
        const bool hot = hot_min > 0 && ce >= hot_min;
        const int np = hot ? 0 : (ce + tpp - 1) / tpp;
        int wsum = 0;
        for (int p = 0; p < np; p++) {
            const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
            wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
        }
        int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
            const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
            const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
            const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
            if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
        }
        off[ee] = cs - ce;
        if (hot) {
            sm[META_N + 1 + (hs - 1)] = ls + ee;
            sm[META_N + 1 + HMAX + (hs - 1)] = ce;
            sm[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
        }
        const int nh = __shfl_sync(0xffffffffu, hs, 31);
        if (tid == 0) sm[META_N] = nh;
        int a = ns - np, wrun = ws - wsum;
        for (int p = 0; p < np && a < ACTMAX; p++, a++) {
            const int cp_ = min(tpp, ce - p * tpp);
            const int ntp = (cp_ + 7) >> 3;
            const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
            sm[1 + a] = ls + ee;
            sm[1 + ACTMAX + a] = cp_;
            sm[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
            sm[1 + 3 * ACTMAX + a] = w;
            sm[1 + 4 * ACTMAX + a] = wrun;
            wrun += w;
        }
        const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
        const int wt = __shfl_sync(0xffffffffu, ws, 31);
        if (tid == 0) { sm[0] = na; sm[1 + 4 * ACTMAX + na] = wt; }
    }
    __syncthreads();
    int slot = -1;
    if (e >= 0) { slot = off[e] + wc[wid][e] + lr; stos[slot] = tid / TK; }
    if (sor != nullptr && tid < n_routes) sor[tid] = slot;
}

// rw3m: up to QRM routes per thread (route r = q * NTHR + tid); virtual warp q * NWR + wid keeps slot order = route
// order, so every CTA builds the same tables as route_lean would for <= NTHR routes. Used only for R > NTHR.
template <int NTHR, int QRM>
DINL void route_lean_mq(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
                        int hot_min, int* sm, int* stos, int* sor) {
    constexpr int NWR = NTHR / 32;
    constexpr int NVW = NWR * QRM;
    __shared__ int wc[NVW][ELMAX];
    __shared__ int off[ELMAX];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int nq = min(QRM, (n_routes + NTHR - 1) / NTHR);
    for (int i = tid; i < NVW * ELMAX; i += NTHR) (&wc[0][0])[i] = 0;
    int e[QRM], lr[QRM];
    unsigned m[QRM];
#pragma unroll
    for (int q = 0; q < QRM; q++) {
        e[q] = -1;
        const int r = q * NTHR + tid;
        if (q < nq && r < n_routes) { const int v = __ldcg(ids + r) - ls; if (v >= 0 && v < lc) e[q] = v; }
    }
#pragma unroll
    for (int q = 0; q < QRM; q++) {
        m[q] = __match_any_sync(0xffffffffu, e[q]);
        lr[q] = __popc(m[q] & ((1u << lane) - 1u));
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < QRM; q++)
        if (e[q] >= 0 && lr[q] == 0) wc[q * NWR + wid][e[q]] = __popc(m[q]);
    __syncthreads();
    if (tid < 32) {                        // lane = local expert (ELMAX == 32)
        const int ee = tid;
        int ce = 0;
        for (int w = 0; w < nq * NWR; w++) { const int t = wc[w][ee]; wc[w][ee] = ce; ce += t; }
        const bool hot = hot_min > 0 && ce >= hot_min;
        const int np = hot ? 0 : (ce + tpp - 1) / tpp;
        int wsum = 0;
        for (int p = 0; p < np; p++) {
            const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
            wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
        }
        int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
            const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
            const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
            const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
            if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
        }
        off[ee] = cs - ce;
        if (hot) {
            sm[META_N + 1 + (hs - 1)] = ls + ee;
            sm[META_N + 1 + HMAX + (hs - 1)] = ce;
            sm[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
        }
        const int nh = __shfl_sync(0xffffffffu, hs, 31);
        if (tid == 0) sm[META_N] = nh;
        int a = ns - np, wrun = ws - wsum;
        for (int p = 0; p < np && a < ACTMAX; p++, a++) {
            const int cp_ = min(tpp, ce - p * tpp);
            const int ntp = (cp_ + 7) >> 3;
            const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
            sm[1 + a] = ls + ee;
            sm[1 + ACTMAX + a] = cp_;
            sm[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
            sm[1 + 3 * ACTMAX + a] = w;
            sm[1 + 4 * ACTMAX + a] = wrun;
            wrun += w;
        }
        const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
        const int wt = __shfl_sync(0xffffffffu, ws, 31);
        if (tid == 0) { sm[0] = na; sm[1 + 4 * ACTMAX + na] = wt; }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < QRM; q++) {
        const int r = q * NTHR + tid;
        int slot = -1;
        if (e[q] >= 0) { slot = off[e[q]] + wc[q * NWR + wid][e[q]] + lr[q]; stos[slot] = r / TK; }
        if (sor != nullptr && q < nq && r < n_routes) sor[r] = slot;
    }
}

// rw3o: the hot chain's cold GEMMs (see moe_cold_mkrw3o.py): wait for rk0 / rgc<1>, not for the hot PDL predecessor
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
__global__ void __launch_bounds__(NW * 32, OCC) rgc_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
    int* __restrict__ tcnt, float* __restrict__ ssq, Mul mul, int cwp,
    const __half* __restrict__ zrow, int* __restrict__ hflag, int nblk1) {
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    __shared__ int sm[META_N];
    __shared__ __align__(16) float skp[SKC ? NW : 1][2][SKP];
    __shared__ int su0[SKC ? NW : 1], su1[SKC ? NW : 1];
    __shared__ int sgrab[2];
    __shared__ int s_lx;                      // [moe-p6] LX
    if (threadIdx.x == 0) { while (ld_acq(hflag) == 0) __nanosleep(32); }   // rk0's tables
    __syncthreads();
    // ORDER: trigger only after rk0's tables flag was seen: hw6<2> (our PDL dependent in the hot chain) reads the hot
    // table and META_PD before its own wait.
    asm volatile("griddepcontrol.launch_dependents;");
    for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = __ldcg(meta + i);
    if (KIND == 2 && threadIdx.x == 0) s_lx = ld_rlx32(hflag + 3);   // [moe-p6] LX: overlaps the META copy
    __syncthreads();
    const int gd_ = __ldcg(meta + META_PD);                // [moe-chain] L1: per-draw cold grid 2 (132 - G)
    const int neff_ = (gd_ > 0) ? min((int)gridDim.x, 2 * (132 - gd_)) : (int)gridDim.x;
    const bool lc_ = (KIND == 2) && (nblk1 & (1 << 30));   // [moe-x] L-C: surplus W2 CTAs join the pool
    nblk1 &= ~(1 << 30);
    if (lc_ && (int)blockIdx.x >= neff_ && s_lx != 0) return;   // [moe-p6] LX: surplus CTA after the drain: nothing to
                                                                // grab (residents keep the exit wait for rk3x)
    if (sm[0] != 0 && ((int)blockIdx.x < neff_ || lc_))
        rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 5, BPF, WD>(
            codes, sfs, gs, pw, tok_of_slot, bsrc, dst, part, tcnt, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
            su0, su1, sgrab, meta + META_H + KIND - 1, nullptr, meta, hflag + 1, nblk1);
    if (KIND == 1) {                                 // count this CTA's cold gate/up rows in (after its epilogue)
        __syncthreads();
        if (threadIdx.x == 0) red_rel_add(hflag + 1, 1);   // [moe-p6] #4: release reduction (barrier above)
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");   // completion implies the hot predecessor's completion
    if (KIND == 1 && threadIdx.x == 0)                   // [moe-chain] rw4p: hw6<1> (our predecessor) is complete -> hw6<2>
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(hflag + 2), "r"(1) : "memory");
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
void launch_rgc(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
                torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
                torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int nblk, int cwp,
                torch::Tensor zrow, torch::Tensor hflag, int nblk1) {
    auto kern = rgc_kernel<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD>;
    const int cv_ = (nblk1 >> 20) & 255;   // [moe-p3] smem carveout preference + 1 (0 = none)
    nblk1 &= ~(255 << 20);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;   // [moe-p3]
    attr[1].val.sharedMemCarveout = (unsigned)(cv_ > 0 ? cv_ - 1 : 0);
    cfg.attrs = attr;
    cfg.numAttrs = cv_ ? 2 : 1;
    cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
                       reinterpret_cast<const uint4*>(sfs.data_ptr()), (const float*)gs.data_ptr<float>(),
                       (const float*)pw.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
                       (const int*)tok_of_slot.data_ptr<int>(), reinterpret_cast<const __half*>(bsrc.data_ptr()),
                       reinterpret_cast<__half*>(dst.data_ptr()), part.data_ptr<float>(), tcnt.data_ptr<int>(),
                       ssq.data_ptr<float>(), mk_mul(BF), cwp, reinterpret_cast<const __half*>(zrow.data_ptr()),
                       hflag.data_ptr<int>(), nblk1);
}

void rgc(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
         torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
         torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int64_t nblk, int64_t cwp,
         torch::Tensor zrow, torch::Tensor hflag, int64_t nblk1) {
    switch (vid) {
//@@RGCSWITCH@@
        default: TORCH_CHECK(false, "bad rgc variant");
    }
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD, int QRM = 1, int WARM = 0>
__global__ void __launch_bounds__(NW * 32, OCC) rgx_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ ids, int* __restrict__ meta, int* __restrict__ sor,
    float* __restrict__ ssq, unsigned long long* __restrict__ desc, const __half* __restrict__ bsrc,
    __half* __restrict__ dst, float* __restrict__ part, int* __restrict__ tcnt, Mul mul, int cwp,
    const __half* __restrict__ zrow, int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
    static_assert(NW * 32 * QRM <= RW3_RMAX, "rw3: routes per CTA");
    static_assert(SKC == 1 && (WD == 0 || WD >= 100), "rw3: CTA-aligned stream-K, no CTA weighting (pool allowed)");
    constexpr int POOL = (WD >= 100) ? WD : 0;
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    constexpr int TG2 = 256 / MT;
    __shared__ int sm[META_H];
    __shared__ int stos[KIND == 1 ? NW * 32 * QRM : 1];
    __shared__ __align__(WARM ? 1024 : 16) float skp[SKC ? NW : 1][2][SKP];   // [moe-x] WM: x stages
    __shared__ int swt[WARM ? 1 + 3 * WM_MAXP : 1];                          // [moe-x] WM: warm passes
    __shared__ int su0[SKC ? NW : 1], su1[SKC ? NW : 1];
    __shared__ int sgrab[2];
    __shared__ unsigned long long dw[KIND == 2 ? RW3_DW : 1];
    const int tid = threadIdx.x;
    constexpr bool EP2ON = (POOL > 0);                         // moe-chain EP2: pooled tiers only
    __shared__ float sgsa[256];                                // moe-chain EP2: gs[e] * GSF, every expert
    __shared__ __align__(16) float spw[(EP2ON && KIND == 2) ? HD : 4];    // moe-chain EP2: pw (down)
    if (EP2ON) {
        constexpr float GSF_ = BF ? 128.f : 16384.f;
        if (tid < 64) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(gs) + tid);
            sgsa[4 * tid] = v.x * GSF_; sgsa[4 * tid + 1] = v.y * GSF_; sgsa[4 * tid + 2] = v.z * GSF_; sgsa[4 * tid + 3] = v.w * GSF_;
        }
        if constexpr (KIND == 2)
            for (int i = tid; i < HD / 4; i += NW * 32)
                reinterpret_cast<float4*>(spw)[i] = __ldg(reinterpret_cast<const float4*>(pw) + i);
    }
    if constexpr (KIND == 1) {   // FP3: x rows, zero row, gs13 into L2 now (else they queue behind the first ring)
        const int nx = (n_routes / TK) * (HD * 2 / 128), nz = HD * 2 / 128, ng = 256 * 4 / 128;
        for (int l = (int)blockIdx.x * (NW * 32) + tid; l < nx + nz + ng; l += (int)gridDim.x * (NW * 32))
            pf_l2(l < nx ? (const void*)((const char*)bsrc + (size_t)l * 128)
                  : l < nx + nz ? (const void*)((const char*)zrow + (size_t)(l - nx) * 128)
                  : (const void*)((const char*)gs + (size_t)(l - nx - nz) * 128));
    } else {                     // FP3: the W2 epilogue's pw and gs2 (first touch otherwise at the end of W2)
        for (int l = (int)blockIdx.x * (NW * 32) + tid; l < HD * 4 / 128 + 256 * 4 / 128; l += (int)gridDim.x * (NW * 32))
            pf_l2(l < HD * 4 / 128 ? (const void*)((const char*)pw + (size_t)l * 128)
                  : (const void*)((const char*)gs + (size_t)(l - HD * 4 / 128) * 128));
    }
    constexpr bool FPK = (KIND == 1 && NTMAX <= 2);   // moe-chain FP / FPT (QRM routes per thread)
    if constexpr (FPK) {
        constexpr int TPP = 8 * NTMAX;
        __shared__ int scnt[ELMAX];
        __shared__ int fwc[NW * QRM][ELMAX];
        const int lane = tid & 31, wid = tid >> 5;
        for (int i = tid; i < NW * QRM * ELMAX; i += NW * 32) (&fwc[0][0])[i] = 0;
        if (tid < ELMAX) scnt[tid] = 0;
        int e[QRM];
#pragma unroll
        for (int q = 0; q < QRM; q++) {
            e[q] = -1;
            const int r = q * NW * 32 + tid;
            if (r < n_routes) { const int v = __ldcg(ids + r) - ls; if (v >= 0 && v < lc) e[q] = v; }
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < QRM; q++) if (e[q] >= 0) atomicAdd(&scnt[e[q]], 1);
        __syncthreads();
        const int cw1 = cwp & 1023, cw2 = (cwp >> 10) & 1023, cw3 = (cwp >> 20) & 1023;
        const int fcnt = scnt[lane];
        // [moe-x] WM: TPP < routes <= WM_RMAX -> ceil(routes / 32) warm passes instead of cold ones
        const bool fwm = WARM && fcnt > TPP && fcnt <= WM_RMAX;
        const int fwp = fwm ? (fcnt + WM_NP - 1) / WM_NP : 0;
        const int fnp = fwm ? 0 : (fcnt + TPP - 1) / TPP;
        const int wfull = (NTMAX == 1) ? cw1 : cw2;     // a full pass of TPP tokens has NTMAX n8 tiles
        const int ntl = (fcnt - (fnp - 1) * TPP + 7) >> 3;
        const int fwl = (fnp == 0) ? 0 : (ntl <= 1 ? cw1 : ntl == 2 ? cw2 : cw3);
        const int fW = (fnp == 0) ? 0 : (fnp - 1) * wfull + fwl;
        int sa = fnp, sc = fcnt, sw = fW;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, sa, o), c1 = __shfl_up_sync(0xffffffffu, sc, o);
            const int w1 = __shfl_up_sync(0xffffffffu, sw, o);
            if (lane >= o) { sa += a1; sc += c1; sw += w1; }
        }
        const int fab = sa - fnp, fcoff = sc - fcnt, fwb = sw - fW;
        const int n_act = min(__shfl_sync(0xffffffffu, sa, 31), ACTMAX);
        const int wtot = __shfl_sync(0xffffffffu, sw, 31);
        int fwab = 0, n_warm = 0;                    // [moe-x] WM: first warm pass of this lane's expert, total
        if constexpr (WARM) {
            int sv = fwp;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v1 = __shfl_up_sync(0xffffffffu, sv, o);
                if (lane >= o) sv += v1;
            }
            fwab = sv - fwp;
            n_warm = __shfl_sync(0xffffffffu, sv, 31);
        }
        asm volatile("griddepcontrol.launch_dependents;");
        if (n_act == 0 && n_warm == 0) {           // nothing local: empty descriptors, no slots
            if (blockIdx.x == 0) {      // moe-chain RACE: the tables first, then the descriptors that release rgx<2>
                for (int i = tid; i < n_routes; i += NW * 32) sor[i] = -1;
                if (tid == 0) { meta[0] = 0; meta[META_N] = 0; }
                __syncthreads();
                for (int i = tid; i < (int)gridDim.x * RW3_DW; i += NW * 32) st_rlx64(desc + i, RW3_TAG);
            }
            return;
        }
        auto late = [&]() {
            if (wid == 0) {
                for (int p = 0; p < fnp; p++) {
                    const int a = fab + p;
                    if (a < ACTMAX) {
                        const int cp = min(TPP, fcnt - p * TPP), nt = (cp + 7) >> 3;
                        sm[1 + a] = ls + lane;
                        sm[1 + ACTMAX + a] = cp;
                        sm[1 + 2 * ACTMAX + a] = fcoff + p * TPP;
                        sm[1 + 3 * ACTMAX + a] = nt <= 1 ? cw1 : nt == 2 ? cw2 : cw3;
                        sm[1 + 4 * ACTMAX + a] = fwb + p * wfull;
                    }
                }
                if (lane == 0) { sm[0] = n_act; sm[1 + 4 * ACTMAX + n_act] = wtot; sm[META_N] = 0; }
                if (WARM) {
                    for (int p = 0; p < fwp; p++) {
                        const int a = fwab + p;
                        swt[1 + 3 * a] = ls + lane;
                        swt[2 + 3 * a] = min(WM_NP, fcnt - p * WM_NP);
                        swt[3 + 3 * a] = fcoff + p * WM_NP;
                    }
                    if (lane == 0) swt[0] = n_warm;
                }
            }
            int lr[QRM];
#pragma unroll
            for (int q = 0; q < QRM; q++) {   // virtual warp q * NW + wid: slot order = route order
                const unsigned m = __match_any_sync(0xffffffffu, e[q]);
                lr[q] = __popc(m & ((1u << lane) - 1u));
                if (e[q] >= 0 && lr[q] == 0) fwc[q * NW + wid][e[q]] = __popc(m);
            }            __syncthreads();
            if (tid < ELMAX) {      // per-expert exclusive prefix over warps: slot order = route order
                int ce = 0;
#pragma unroll
                for (int w = 0; w < NW * QRM; w++) { const int t = fwc[w][tid]; fwc[w][tid] = ce; ce += t; }
            }
            __syncthreads();
#pragma unroll
            for (int q = 0; q < QRM; q++) {
                const int r = q * NW * 32 + tid;
                const int offe = __shfl_sync(0xffffffffu, fcoff, e[q] >= 0 ? e[q] : 0);
                int slot = -1;
                if (e[q] >= 0) { slot = offe + fwc[q * NW + wid][e[q]] + lr[q]; stos[slot] = r / TK; }
                if (blockIdx.x == 0 && r < n_routes) sor[r] = slot;
            }
            if (blockIdx.x == 0) {
                for (int i = tid; i < n_routes; i += NW * 32) ssq[i] = 0.f;
            }
            __syncthreads();
            if (blockIdx.x == 0)    // read only after PDL waits (rgx<2>'s >2-entry fallback / pool entries)
                for (int i = tid; i <= META_N; i += NW * 32) meta[i] = sm[i];
            if (WARM && blockIdx.x == 0)   // [moe-x] WM: the down kernel's warm table (read after its PDL wait)
                for (int i = tid; i <= 3 * n_warm; i += NW * 32) meta[META_W + i] = swt[i];
        };
        rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 8, BPF, WD, decltype(late), WARM>(
            codes, sfs, gs, pw, (const int*)stos, bsrc, dst, part, tcnt, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
            su0, su1, sgrab, POOL ? (const int*)(tcnt + KIND - 1) : meta + META_H + KIND - 1, desc, meta, nullptr, 0,
            late, n_act, fab, fnp, ls, fwb, fwl, wtot, wfull, EP2ON ? (const float*)sgsa : (const float*)nullptr, nullptr,
            n_warm, (const int*)swt);
        return;
    } else
    if constexpr (KIND == 1) {
        if constexpr (QRM == 1)
            route_lean<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos, blockIdx.x == 0 ? sor : nullptr);
        else
            route_lean_mq<NW * 32, QRM>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos,
                                        blockIdx.x == 0 ? sor : nullptr);
        if (blockIdx.x == 0) {      // read only after PDL waits: rk3x (sor, ssq), rgx<2> (ssq; meta in its fallback)
            for (int i = tid; i < META_H; i += NW * 32) meta[i] = sm[i];
            for (int i = tid; i < n_routes; i += NW * 32) ssq[i] = 0.f;
        }
        asm volatile("griddepcontrol.launch_dependents;");
        if (sm[0] == 0) {           // nothing local: rgx<2> CTA b still waits for its (empty) descriptor
            if (blockIdx.x == 0)    // rw3j: the publisher writes every CTA's empty descriptor
                for (int i = tid; i < (int)gridDim.x * RW3_DW; i += NW * 32) st_rlx64(desc + i, RW3_TAG);
            return;
        }
    } else {
        if (tid < RW3_DW) {
            unsigned long long* d = desc + (size_t)blockIdx.x * RW3_DW + tid;
            unsigned long long v = ld_rlx64(d);
            while ((v >> 56) != (RW3_TAG >> 56)) { __nanosleep(32); v = ld_rlx64(d); }
            dw[tid] = v;
            st_rlx64(d, 0ull);      // consumer clears; the next call's rgx<1> CTA b publishes again
        }
        __syncthreads();
        const int i0 = (int)(dw[0] & 0xFFFFFFull), i1 = (int)((dw[0] >> 24) & 0xFFFFFFull);
        const int n_act2 = (int)(dw[11] & 0xFFull), pool_p2 = (int)((dw[11] >> 8) & 0xFFFFFFull);
        const int n_warm2 = WARM ? (int)((dw[11] >> 32) & 0xFFull) : 0;   // [moe-x] WM
        if (n_act2 == 0 && n_warm2 == 0) {          // moe-chain RACE: no local route -> no CTA reaches rg_body's wait; wait here so
            if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");   // rk3x (pre-wait sor loads) launches
            return;                 // only after rgx<1> (its CTA 0 writes sor = -1) is complete
        }
        if (!POOL && i0 >= i1 && n_warm2 == 0) return;   // with a pool, an empty static range still joins it
        const int a0 = i0 / TG2, a1 = (i1 > i0) ? (i1 - 1) / TG2 : a0;
        if (i0 >= i1) {
        } else if (a1 <= a0 + 1) {
            if (tid < 2) {
                const unsigned e = (unsigned)dw[9 + tid];
                const int a = (int)(e & 0xFFu);
                sm[1 + a] = (int)((e >> 8) & 0xFFu);
                sm[1 + ACTMAX + a] = (int)((e >> 16) & 0xFFu);
                sm[1 + 2 * ACTMAX + a] = (int)(e >> 24) | ((int)((dw[9 + tid] >> 32) & 0xFFull) << 8);
            }
        } else {                    // > 2 entries in one CTA range (not reachable on tiers 1-2): rgx<1> CTA 0's tables
            asm volatile("griddepcontrol.wait;" ::: "memory");
            for (int a = a0 + tid; a <= a1; a += NW * 32) {
                sm[1 + a] = __ldcg(meta + 1 + a);
                sm[1 + ACTMAX + a] = __ldcg(meta + 1 + ACTMAX + a);
                sm[1 + 2 * ACTMAX + a] = __ldcg(meta + 1 + 2 * ACTMAX + a);
            }
        }
        if (tid < NW) {
            su0[tid] = (int)(dw[1 + tid] & 0xFFFFFFull);
            su1[tid] = (int)((dw[1 + tid] >> 24) & 0xFFFFFFull);
        }
        if (tid == 0) { sm[0] = n_act2; sgrab[1] = pool_p2; }
        __syncthreads();
    }
    int n_warm_b = 0;
    if constexpr (WARM && KIND == 2) n_warm_b = (int)((dw[11] >> 32) & 0xFFull);
    rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 4, BPF, WD, FpNone, (WARM && KIND == 2) ? 1 : 0>(
        codes, sfs, gs, pw, KIND == 1 ? (const int*)stos : (const int*)nullptr, bsrc, dst, part, tcnt, ssq, mul, cwp,
        zrow, sm, &skp[0][0][0], su0, su1, sgrab, POOL ? (const int*)(tcnt + KIND - 1) : meta + META_H + KIND - 1, desc,
        meta, nullptr, 0, FpNone{}, 0, 0, 0, 0, 0, 0, 0, 0, EP2ON ? (const float*)sgsa : (const float*)nullptr,
        (EP2ON && KIND == 2) ? (const float*)spw : (const float*)nullptr, n_warm_b, meta + META_W);
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD, int QRM = 1, int WARM = 0>
void launch_rgx(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
                torch::Tensor meta, torch::Tensor sor, torch::Tensor ssq, torch::Tensor flag, torch::Tensor bsrc,
                torch::Tensor dst, torch::Tensor part, torch::Tensor tcnt, int nblk, int cwp, torch::Tensor zrow,
                int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
    auto kern = rgx_kernel<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD, QRM, WARM>;
    TORCH_CHECK(KIND == 2 || n_routes <= NW * 32 * QRM, "rgx: routes per call above this variant's routing");
    TORCH_CHECK(cwp == (8 | (12 << 10) | (14 << 20)), "rgx: FPT assumes the RD_CW unit-cost classes");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = (KIND == 2) ? 1 : 0;   // KIND 1 = the call's first kernel: plain stream order
    cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()),
                       reinterpret_cast<const uint4*>(sfs.data_ptr()), (const float*)gs.data_ptr<float>(),
                       (const float*)pw.data_ptr<float>(), (const int*)ids.data_ptr<int>(), meta.data_ptr<int>(),
                       sor.data_ptr<int>(), ssq.data_ptr<float>(),
                       reinterpret_cast<unsigned long long*>(flag.data_ptr<int64_t>()),
                       reinterpret_cast<const __half*>(bsrc.data_ptr()), reinterpret_cast<__half*>(dst.data_ptr()),
                       part.data_ptr<float>(), tcnt.data_ptr<int>(), mk_mul(BF), cwp,
                       reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min);
}

void rgx(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
         torch::Tensor meta, torch::Tensor sor, torch::Tensor ssq, torch::Tensor flag, torch::Tensor bsrc,
         torch::Tensor dst, torch::Tensor part, torch::Tensor tcnt, int64_t nblk, int64_t cwp, torch::Tensor zrow,
         int64_t n_routes, int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t hot_min) {
    TORCH_CHECK(n_routes <= RW3_RMAX, "rgx: too many routes");
    switch (vid) {
//@@RGXSWITCH@@
        default: TORCH_CHECK(false, "bad rgx variant");
    }
}

// rw3h finalize (rk3 math, bit-identical): grid (M, HD / 2048) x 256 threads x 8 columns, TK <= 8; resets the rw3
// pool cursors after its PDL wait (every rgx kernel of the call is done by then)
template <int BF>
__global__ void __launch_bounds__(256) rk3x_kernel(
    const int* __restrict__ slot_of_route, const float* __restrict__ tw,
    const float* __restrict__ ssq, const __half* __restrict__ zb,
    __nv_bfloat16* __restrict__ out, int* __restrict__ flag, int TK, int pdl) {
    // moe-chain RK2: no barrier after the PDL wait; every thread derives coef_j itself (same expression and order)
    const int t = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
    __shared__ int sl[8];
    __shared__ float tws[8];
    if (tid < TK) { sl[tid] = __ldcg(slot_of_route + t * TK + tid); tws[tid] = tw[t * TK + tid]; }
    __syncthreads();
    int slr[8];
    float twr[8];
#pragma unroll
    for (int j = 0; j < 8; j++) { slr[j] = (j < TK) ? sl[j] : -1; twr[j] = (j < TK) ? tws[j] : 0.f; }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    if (t == 0 && cb == 0 && tid < 2) flag[tid] = 0;
    const int c0 = cb * 2048 + tid * 8;
    float ssv[8];
#pragma unroll
    for (int j = 0; j < 8; j++) ssv[j] = (slr[j] >= 0) ? ssq[slr[j]] : 0.f;
    uint4 v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        v[j] = make_uint4(0u, 0u, 0u, 0u);
        if (slr[j] >= 0) v[j] = *reinterpret_cast<const uint4*>(zb + (size_t)slr[j] * HD + c0);
    }
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (slr[j] >= 0) {
            const float cf = twr[j] * rsqrtf(ssv[j] * (1.f / HD) + 1e-8f);
            const unsigned w[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float2 f = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[q]))
                                    : __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
                acc[2 * q] += cf * f.x; acc[2 * q + 1] += cf * f.y;
            }
        }
    }
    uint4 o;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0], acc[1]), p1 = __floats2bfloat162_rn(acc[2], acc[3]);
    __nv_bfloat162 p2 = __floats2bfloat162_rn(acc[4], acc[5]), p3 = __floats2bfloat162_rn(acc[6], acc[7]);
    o.x = *reinterpret_cast<unsigned*>(&p0); o.y = *reinterpret_cast<unsigned*>(&p1);
    o.z = *reinterpret_cast<unsigned*>(&p2); o.w = *reinterpret_cast<unsigned*>(&p3);
    *reinterpret_cast<uint4*>(out + (size_t)t * HD + c0) = o;
}

void rk3x(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor ssq, torch::Tensor zb,
          torch::Tensor out, torch::Tensor flag, int64_t TK, int64_t pdl, int64_t bf) {
    const int M = (int)out.size(0);
    TORCH_CHECK(TK <= 8, "rk3x: TK <= 8");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)M, HD / 2048);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    const __half* zp = reinterpret_cast<const __half*>(zb.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (bf)
        cudaLaunchKernelEx(&cfg, rk3x_kernel<1>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           flag.data_ptr<int>(), (int)TK, (int)pdl);
    else
        cudaLaunchKernelEx(&cfg, rk3x_kernel<0>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           flag.data_ptr<int>(), (int)TK, (int)pdl);
}
"""


def rw3_source(cfgs):
    cases = []
    for i, d in enumerate(cfgs):
        targs = ", ".join(str(d.get(k, 0)) for k in RG_KEYS)
        cases.append(f"        case {i}: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
                     f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
                     f"(int)hot_min); break;")
    if len(cfgs) > 4:                    # rw3m: variant 6 = the tier-3 gate/up config with 4 routes per thread
        targs = ", ".join(str(cfgs[4].get(k, 0)) for k in RG_KEYS) + ", 4"
        cases.append(f"        case 6: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, dst, "
                     f"part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, (int)tpp, "
                     f"(int)hot_min); break;")
        for vv, ci, tail in ((7, 4, ", 4, 1"), (8, 5, ", 1, 1")):   # [moe-x] WM: warm-expert variants (v16)
            targs = ", ".join(str(cfgs[ci].get(k, 0)) for k in RG_KEYS) + tail
            cases.append(f"        case {vv}: launch_rgx<{targs}>(codes, sfs, gs, pw, ids, meta, sor, ssq, flag, bsrc, "
                         f"dst, part, tcnt, (int)nblk, (int)cwp, zrow, (int)n_routes, (int)TK, (int)ls, (int)lc, "
                         f"(int)tpp, (int)hot_min); break;")
    rgc_cases = []                       # rw3o: the hot chain's cold GEMMs (tier 3 = configs 4 / 5)
    for i in (4, 5):
        if i < len(cfgs):
            targs = ", ".join(str(cfgs[i].get(k, 0)) for k in RG_KEYS)
            rgc_cases.append(f"        case {i}: launch_rgc<{targs}>(codes, sfs, gs, pw, meta, tok_of_slot, bsrc, dst, "
                             f"part, tcnt, ssq, (int)nblk, (int)cwp, zrow, hflag, (int)nblk1); break;")
    return RW3_SRC.replace("//@@RGXSWITCH@@", "\n".join(cases)).replace("//@@RGCSWITCH@@", "\n".join(rgc_cases))


for _k in (0, 2, 4):   # rw3c/e: rgx<1> publishes rgx<2>'s ranges -> identical grid / warp / unit / pool geometry
    _a, _b = _RD_CFG[_k], _RD_CFG[_k + 1]
    assert all(_a[f] == _b[f] for f in ("NW", "OCC", "MT", "PD", "WD")) and _a["NW"] == 8 and _b["SKC"] == 1
    assert _b["WD"] == 0 or _b["WD"] >= 100


_WM = 1   # [moe-x] WM: v16 warm experts on RS-wgmma inside rgx (variants 7 / 8); 0 = the bank's path


def rw3_forward(ext, st, x, ids, tw, ls, lc, TK, k):
    """tiers 1-2: rgx<1> (self-routing gate/up) -> rgx<2> (flag-gated down) -> rk3x (finalize + flag reset)."""
    a, b = _RD_CFG[k], _RD_CFG[k + 1]
    M = x.shape[0]
    R = M * TK
    dev = x.device
    interb = torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
    zb = torch.empty((R, 4096), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    tpp = 8 * a["NTM"]
    wm = bool(_WM) and k == 4 and R > 256           # [moe-x] WM
    ext.rgx((7 if wm else 6) if R > 256 else k, st[f"rd_c13_m{a['MT']}"], st[f"rd_s13_m{a['MT']}"], st["rd_gs13"], st["rd_pw"], ids, st["rd_meta"],
            st["rd_sor"], st["rd_ssq"], st["rw3_desc"], x, interb, st["rd_part1"], st["rw3_pool"], 132 * a["OCC"],
            RD_CW, st["rd_zero"], R, TK, ls, lc, tpp, 0)
    ext.rgx(8 if wm else k + 1, st[f"rd_c2_m{b['MT']}"], st[f"rd_s2_m{b['MT']}"], st["rd_gs2"], st["rd_pw"], ids, st["rd_meta"],
            st["rd_sor"], st["rd_ssq"], st["rw3_desc"], interb, zb, st["rd_part2"], st["rw3_pool"], 132 * b["OCC"],
            RD_CW, st["rd_zero"], R, TK, ls, lc, tpp, 0)
    ext.rk3x(st["rd_sor"], tw, st["rd_ssq"], zb, out, st["rw3_pool"], TK, b["PDL"], 1)
    return out


_RD_EXT = None


def _rd_ext():
    global _RD_EXT
    if _RD_EXT is None:
        from torch.utils.cpp_extension import load_inline
        _cpp = PIPE_CPP + "\n" + _MH6_CPP + "\n" + RW3_CPP
        _cu = pipe_source(list(_RD_CFG)) + _MH6_CUDA + rw3_source(list(_RD_CFG[:6]))
        _RD_EXT = load_inline(name="rdm_ags6_" + __import__("hashlib").md5(   # [moe-p6] name = hash of the source
                                  (_cpp + _cu + repr(_MH6_CFLAGS)).encode()).hexdigest()[:20],
                              cpp_sources=_cpp,
                              cuda_sources=_cu,
                              functions=["rk0", "rg", "rk3", "hwx6", "hw6", "rgx", "rk3x", "rgc"],
                              extra_cuda_cflags=_MH6_CFLAGS,
                              verbose=False)
    return _RD_EXT


pass  # [ag-top3-s6] _rd_ext() compiled in parallel inside _hy_prebuild()


def _rd_ok(M, H, I, EL, TK):
    return (M in _RD_MS and H == 4096 and I == 4096 and EL <= 32 and 1 <= TK <= 16
            and M * TK <= RD_RMAX)


def _rd_path(x, ids, tw, ls, EL, TK, weights):
    M = x.shape[0]
    k = next((i for mx, i in _RD_TIERS if M <= mx), _RD_TIERS[-1][1])
    a, b = _RD_CFG[k], _RD_CFG[k + 1]
    if M >= _MW_MMIN and "hw5b_c13" in weights and a["MT"] == 2 and a["BF"] == 1:
        return _mw_forward(_rd_ext(), weights, x, ids, tw, ls, EL, TK, k, a, b)
    if k in (0, 2, 4) and M * TK <= RW3_RMAX and "rw3_pool" in weights and a["BF"] == 1:
        return rw3_forward(_rd_ext(), weights, x, ids, tw, ls, EL, TK, k)
    return rd_forward(_rd_ext(), weights, x, ids, tw, ls, EL, TK, k, k + 1,
                      132 * a["OCC"], 132 * b["OCC"], pdl3=b["PDL"], ntm=a["NTM"],
                      mt1=a["MT"], mt2=b["MT"], bf=a["BF"], hot_min=a.get("HOT", 0),
                      hblk=132, hvar=0)






# ============================ wave-10: NVFP4 production-family grouped GEMM ============================
# TRT-LLM SM90 mixed-input grouped GEMM (in-image flashinfer csrc + cutlass 4.5) ported at source
# level to NVFP4: e2m1 weights (re-interleaved in prepare, a pure permutation), e4m3 g16 scales
# (folded layout, a pure permutation), fp32 per-expert global scale in the epilogue alpha.
# Pre-MMA scaling: decoded bf16 = e2m1 * s * 2^-7 EXACTLY (PRMT+IMAD scale multiplier folded into
# the decode's HMUL2); see muse_moe_w4a16/LOG.md "wave-10".
_NV4_SRC = r'''// okc wave-10: NVFP4 MoE (W4A16) for SM90 built on TRT-LLM's grouped mixed-input GEMM family.
// Kernels: route (1 CTA) -> gather (x rows, expert-contiguous) -> GEMM1 (grouped, alpha=gs13*2^7)
// -> silu*mul -> GEMM2 (grouped, alpha=gs2*2^7) -> finalize (post-norm + weighted sum).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass_extensions/epilogue/collective/sm90_epilogue_array_tma_warpspecialized_mixed_input.hpp"
#include "cutlass_extensions/gemm/kernel/sm90_gemm_array_tma_warpspecialized_cooperative_precomputed.hpp"
#include "cutlass_extensions/gemm/kernel/sm90_tile_scheduler_group_precomputed.hpp"
// okc wave-10: NVFP4 (e2m1 weights, e4m3 group-16 scales) x BF16 grouped mixed-input
// mainloop for SM90, adapted at source level from TRT-LLM's
// CollectiveMmaArrayMixedInput<MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput> (folded
// weight-scale storage, TMA + bulk-copy producer, LDSM + in-register decode + RS wgmma).
//
// Changes vs the production MXFP4 mainloop:
//  * ScalingGroupSize 32 -> 16, ElementScale ue8m0 -> e4m3 (folded smem layout re-derived:
//    64x128 fold block = 512 B, 32 folded-M rows x 16 B, [m-slice(2)][group(8)] per row).
//  * PRE-MMA scaling: the e4m3 scale is folded into the multiplier of the bf16 bit-placement
//    decode (TRT-LLM's "triton" fp4->bf16 converter multiplies by a constant 2^126 bias; we
//    multiply by s*2^119 instead, built with 1 PRMT + 1 IMAD from the raw e4m3 byte), so the
//    decoded bf16 = e2m1 * s * 2^-7 EXACTLY (6 significant bits <= 8).  No intermediate
//    accumulators, no per-group wgmma waits; the global scale (and the 2^7) go to the
//    epilogue alpha.  Assumes non-negative, non-subnormal e4m3 scales (checked in prepare()).

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"
#include "cutlass/cuda_host_adapter.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/collective/mixed_input_utils.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/trace.h"

namespace cutlass::gemm::collective {
using namespace cute;

template <int Stages_, class ClusterShape_>
struct MainloopSm90Nv4PreScale {
  constexpr static int Stages = Stages_;
  using ClusterShape = ClusterShape_;
  using ArchTag = arch::Sm90;
  using Schedule = KernelPtrArrayTmaWarpSpecializedCooperative;
};

// bf16x2 multiplier (s*2^119, s*2^119) from an e4m3 byte b (b < 0x80, exponent field != 0 or b==0):
// bits = (b << 4) + (239 << 7) per 16-bit lane.  'w' holds 4 scale bytes; J selects one.
template <int J>
CUTLASS_DEVICE uint32_t nv4_scale_mult(uint32_t w) {
  uint32_t t;
  constexpr uint32_t sel = 0x4040u | (uint32_t(J) << 8) | uint32_t(J);
  asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(t) : "r"(w), "r"(0u), "n"(sel));
  return t * 16u + 0x77807780u;
}

CUTLASS_DEVICE uint32_t nv4_hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm volatile("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// TRT-LLM interleaved fp4x8 -> 4 bf16x2 (registers r0..r3 = A-fragment regs (row g, k0..1),
// (row g+8, k0..1), (row g, k8..9), (row g+8, k8..9)), scaled by mg (row g) / mg8 (row g+8).
CUTLASS_DEVICE void nv4_decode(uint32_t src, uint32_t mg, uint32_t mg8, uint32_t* out) {
#if defined(W10_NODEC) && W10_NODEC
  // diagnostics: skeleton without the decode ALU work (wrong numbers by design)
  out[0] = src;
  out[1] = src;
  out[2] = src;
  out[3] = src;
  return;
#endif
  uint32_t first = src & 0x81C081C0u;
  uint32_t second = (src << 3) & 0x81C081C0u;
  uint32_t third = (src << 6) & 0x81C081C0u;
  uint32_t fourth_s = (src << 1) & 0x80008000u;
  uint32_t fourth_e = src >> 3;
  constexpr uint32_t immLut = (0xf0 & 0xcc) | 0xaa;
  asm volatile("lop3.b32 %0, %0, %1, %2, %3;\n"
               : "+r"(fourth_e)
               : "n"(0x01800180u), "r"(fourth_s), "n"(immLut));
  uint32_t fourth_m = src >> 7;
  uint32_t fourth;
  asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
               : "=r"(fourth)
               : "r"(fourth_m), "n"(0x00400040u), "r"(fourth_e), "n"(immLut));
  out[0] = nv4_hmul2_bf16(first, mg);
  out[1] = nv4_hmul2_bf16(second, mg8);
  out[2] = nv4_hmul2_bf16(third, mg);
  out[3] = nv4_hmul2_bf16(fourth, mg8);
}

template <class DispatchPolicy_, class TileShape_, class TiledMma_, class GmemTiledCopyA_,
          class SmemLayoutAtomA_, class GmemTiledCopyB_, class SmemLayoutAtomB_>
struct Nv4Mainloop {
  using DispatchPolicy = DispatchPolicy_;
  using TileShape = TileShape_;
  using KernelSchedule = typename DispatchPolicy::Schedule;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  static constexpr int Stages = DispatchPolicy::Stages;

  // A = weights (transformed, K-major), B = activations (bf16, K-major)
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::bfloat16_t;
  using ElementScale = cutlass::float_e4m3_t;
  using StrideA = cute::Stride<int64_t, cute::Int<1>, cute::Int<0>>*;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using StrideB = cute::Stride<int64_t, cute::Int<1>, cute::Int<0>>*;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;
  using StrideScale = cute::Stride<cute::Int<1>, int64_t, int64_t>;
  using NonVoidStrideScale = StrideScale;
  using NonVoidElementScale = ElementScale;

  static constexpr int ScalingGroupSize = 16;

  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  // Same as the production mainloop with IsATransformed (no swap inside the collective)
  using SwappedStrideA = StrideA;
  using SwappedStrideB = StrideB;
  using InternalSwappedStrideA = InternalStrideA;
  using InternalSwappedStrideB = InternalStrideB;
  using SwappedSmemLayoutAtomA = SmemLayoutAtomA;
  using SwappedSmemLayoutAtomB = SmemLayoutAtomB;
  using RealSwappedElementA = ElementA;
  using RealSwappedElementB = ElementB;
  using SwappedElementA = uint_bit_t<4>;
  using SwappedElementB = uint_bit_t<16>;
  using TmaElementA = uint8_t;

  using MainloopPipeline = cutlass::PipelineTmaAsync<Stages>;
  using PipelineState = cutlass::PipelineState<Stages>;
  using PipelineParams = typename MainloopPipeline::Params;
  static constexpr int NumProducerThreadEvents = 1;

  using SmemLayoutA = decltype(detail::get_smem_layout<Stages>(
      SmemLayoutAtomA{}, select<0, 2>(TileShape{}), InternalStrideA{}));
  using SmemLayoutB = decltype(detail::get_smem_layout<Stages>(
      SmemLayoutAtomB{}, select<1, 2>(TileShape{}), InternalStrideB{}));

  // Folded weight-scale storage (one 16B line per folded-M row of a 64x128 fold block)
  static constexpr int WSLogicalM = 64;
  static constexpr int WSLogicalK = 128;
  static constexpr int WSPhysCols = 16;                               // 16 e4m3 per 16B
  static constexpr int WSGroupsPerFold = WSLogicalK / ScalingGroupSize;  // 8
  static constexpr int WSMSlices = WSPhysCols / WSGroupsPerFold;         // 2
  static constexpr int WSFoldedM = WSLogicalM / WSMSlices;               // 32
  static constexpr int WSMBlocks = size<0>(TileShape{}) / WSLogicalM;
  static constexpr int WSKBlocks = size<2>(TileShape{}) / WSLogicalK;
  static constexpr int WSFoldBytes = WSLogicalM * WSLogicalK / ScalingGroupSize;  // 512
  static constexpr int WSBytesPerStage = WSFoldBytes * WSMBlocks * WSKBlocks;
  static constexpr uint32_t WeightScaleBulkCopyBytes = WSFoldBytes * WSKBlocks;
  static_assert(size<0>(TileShape{}) % WSLogicalM == 0, "TileM multiple of 64");
  static_assert(size<2>(TileShape{}) % WSLogicalK == 0, "TileK multiple of 128");
  static_assert(WeightScaleBulkCopyBytes % 16 == 0);

  static constexpr size_t SmemAlignmentA = cutlass::detail::alignment_for_swizzle(SmemLayoutA{});
  static constexpr size_t SmemAlignmentB = cutlass::detail::alignment_for_swizzle(SmemLayoutB{});
  static_assert(SmemAlignmentA >= 128 and SmemAlignmentB >= 128, "Require at least 128B alignment");

  struct SharedStorage {
    struct TensorStorage {
      CUTE_ALIGNAS(SmemAlignmentA)
      cute::ArrayEngine<RealSwappedElementA, cute::cosize_v<SmemLayoutA>> smem_A;
      CUTE_ALIGNAS(SmemAlignmentB)
      cute::ArrayEngine<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>> smem_B;
      CUTE_ALIGNAS(16) cute::array<uint8_t, WSBytesPerStage * Stages> smem_scale;
    } tensors;
    struct TensorMapStorage {};
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    PipelineStorage pipeline;
  };
  using TensorStorage = typename SharedStorage::TensorStorage;
  using TensorMapStorage = typename SharedStorage::TensorMapStorage;
  using PipelineStorage = typename SharedStorage::PipelineStorage;

  static constexpr bool IsGroupedGemmKernel = true;
  static constexpr bool RequiresTensormapUpdateOnBatchChange = false;
  static constexpr bool RequiresPrebuiltTensormapAcquireOnBatchChange = true;

  struct Arguments {
    ElementA const** ptr_A;
    StrideA dA;
    ElementB const** ptr_B;
    StrideB dB;
    ElementScale const** ptr_S = nullptr;
    NonVoidStrideScale const* dS{};
    int chunk_size = 0;
    cute::TmaDescriptor const* ptr_A_prebuilt_tma_desc = nullptr;
    cute::TmaDescriptor const* ptr_B_prebuilt_tma_descs = nullptr;
  };

  struct Params {
    using TmaStrideA = decltype(cute::make_stride(cute::get<0>(InternalSwappedStrideA{}),
                                                  cute::get<1>(InternalSwappedStrideA{}),
                                                  cute::Int<32>{}));
    using LayoutA =
        decltype(detail::get_gmem_layout(repeat_like(TmaStrideA{}, int32_t(0)), TmaStrideA{}));
    using LayoutB = decltype(detail::get_gmem_layout(
        repeat_like(InternalSwappedStrideB{}, int32_t(0)), InternalSwappedStrideB{}));
    using TMA_A = decltype(make_tma_copy<TmaElementA>(
        GmemTiledCopyA{},
        make_tensor(detail::get_logical_ptr(static_cast<SwappedElementA const*>(nullptr)),
                    LayoutA{}),
        SmemLayoutA{}(_, _, cute::Int<0>{}), make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
        size<1>(ClusterShape{})));
    using TMA_B = decltype(make_tma_copy(
        GmemTiledCopyB{},
        make_tensor(detail::get_logical_ptr(static_cast<SwappedElementB const*>(nullptr)),
                    LayoutB{}),
        SmemLayoutB{}(_, _, cute::Int<0>{}), make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
        size<0>(ClusterShape{})));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = TmaTransactionBytes;
    cute::TmaDescriptor const* ptr_A_prebuilt_tma_desc;
    cute::TmaDescriptor const* ptr_B_prebuilt_tma_descs;
    SwappedElementA const** ptr_A;
    SwappedStrideA ptr_dA;
    SwappedElementB const** ptr_B;
    SwappedStrideB ptr_dB;
    NonVoidElementScale const** ptr_S;
    NonVoidStrideScale const* dS;
    int chunk_size;
    InternalSwappedStrideA dA;
    InternalSwappedStrideB dB;
    int num_groups;
  };

  static constexpr uint32_t TmaTransactionBytesMK = cutlass::bits_to_bytes(
      size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * static_cast<uint32_t>(4));
  static constexpr uint32_t TmaTransactionBytesNK = cutlass::bits_to_bytes(
      size<0>(SmemLayoutB{}) * size<1>(SmemLayoutB{}) * static_cast<uint32_t>(16));
  static constexpr uint32_t TmaTransactionBytes =
      TmaTransactionBytesMK + TmaTransactionBytesNK + WSBytesPerStage;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape problem_shapes,
                                                  Arguments const& args, void* workspace) {
    auto init_shape = repeat_like(typename ProblemShape::UnderlyingProblemShape{}, int32_t(1));
    auto init_M = get<0>(init_shape);
    auto init_N = get<1>(init_shape);
    auto init_K = get<2>(init_shape);
    const uint32_t mock_L = 1;
    SwappedElementA const* ptr_A_first_batch = reinterpret_cast<SwappedElementA const*>(args.ptr_A);
    SwappedElementB const* ptr_B_first_batch = reinterpret_cast<SwappedElementB const*>(args.ptr_B);
    SwappedStrideA ptr_dA = args.dA;
    SwappedStrideB ptr_dB = args.dB;
    InternalSwappedStrideA dA = InternalSwappedStrideA{};
    InternalSwappedStrideB dB = InternalSwappedStrideB{};
    typename Params::TmaStrideA tma_dA;
    Tensor tensor_a = make_tensor(
        ptr_A_first_batch, detail::get_gmem_layout(make_shape(init_M, init_K, mock_L), tma_dA));
    Tensor tensor_b = make_tensor(ptr_B_first_batch,
                                  detail::get_gmem_layout(make_shape(init_N, init_K, mock_L), dB));
    typename Params::TMA_A tma_load_a = make_tma_copy<TmaElementA>(
        GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_, _, cute::Int<0>{}),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})), size<1>(ClusterShape{}));
    typename Params::TMA_B tma_load_b =
        make_tma_copy(GmemTiledCopyB{}, tensor_b, SmemLayoutB{}(_, _, cute::Int<0>{}),
                      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
                      size<0>(ClusterShape{}));
    int num_groups_val = problem_shapes.groups();
    return {tma_load_a,
            tma_load_b,
            TmaTransactionBytes,
            args.ptr_A_prebuilt_tma_desc,
            args.ptr_B_prebuilt_tma_descs,
            reinterpret_cast<SwappedElementA const**>(args.ptr_A),
            ptr_dA,
            reinterpret_cast<SwappedElementB const**>(args.ptr_B),
            ptr_dB,
            reinterpret_cast<NonVoidElementScale const**>(args.ptr_S),
            args.dS,
            args.chunk_size,
            dA,
            dB,
            num_groups_val};
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&, int) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*,
                                              cudaStream_t, CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  template <class ProblemShape>
  CUTLASS_HOST_DEVICE static bool can_implement(ProblemShape, Arguments const& args) {
    bool ok = args.ptr_S != nullptr && args.chunk_size == ScalingGroupSize &&
              args.ptr_A_prebuilt_tma_desc != nullptr && args.ptr_B_prebuilt_tma_descs != nullptr;
    return ok;
  }

  static constexpr int K_PIPE_MAX = Stages;
  static constexpr int K_PIPE_MMAS = 1;

  int current_group_idx_ = 0;
  cute::TmaDescriptor const* current_tma_desc_b_ = nullptr;

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL,
                                Params const& mainloop_params) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    const int32_t mock_L = 1;
    auto A_L = mainloop_params.num_groups;
    auto B_L = mock_L;
    Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(
        shape(detail::get_gmem_layout(make_shape(M, K, A_L), mainloop_params.dA)));
    Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(
        shape(detail::get_gmem_layout(make_shape(N, K, B_L), mainloop_params.dB)));
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});
    int const scale_total_k128_blocks = int(K) / WSLogicalK;
    return cute::make_tuple(gA_mkl, gB_nkl, static_cast<NonVoidElementScale const*>(nullptr),
                            int64_t(0), scale_total_k128_blocks);
  }

  template <class... Ts, class... TMs, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& mainloop_params, MainloopPipeline pipeline,
                           PipelineState smem_pipe_write, cute::tuple<Ts...> const& load_inputs,
                           cute::tuple<TMs...> const& input_tensormaps, BlockCoord const& blk_coord,
                           KTileIterator k_tile_iter, int k_tile_count, int thread_idx,
                           uint32_t block_rank_in_cluster, TensorStorage& shared_tensors) {
    Tensor sA_ = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
    Tensor sB_ = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});
    Tensor sA = as_position_independent_swizzle_tensor(sA_);
    Tensor sB = as_position_independent_swizzle_tensor(sB_);
    constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
    uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x,
                                    block_rank_in_cluster / cluster_shape_x};
    Tensor gA_mkl = get<0>(load_inputs);
    Tensor gB_nkl = get<1>(load_inputs);
    auto block_tma_a = mainloop_params.tma_load_a.get_slice(cluster_local_block_id.y);
    auto block_tma_b = mainloop_params.tma_load_b.get_slice(cluster_local_block_id.x);
    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
    auto a_l_coord = current_group_idx_;
    auto b_l_coord = cute::Int<0>{};
    Tensor gA = gA_mkl(_, _, m_coord, _, a_l_coord);
    Tensor gB = gB_nkl(_, _, n_coord, _, b_l_coord);
    Tensor tAgA = block_tma_a.partition_S(gA);
    Tensor tAsA = block_tma_a.partition_D(sA);
    Tensor tBgB = block_tma_b.partition_S(gB);
    Tensor tBsB = block_tma_b.partition_D(sB);
    uint16_t mcast_mask_a = 0;
    uint16_t mcast_mask_b = 0;
    if constexpr (cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST>) {
      auto block_layout = Layout<ClusterShape>{};
      for (int n = 0; n < size<1>(block_layout); ++n) {
        mcast_mask_a |= (uint16_t(1) << block_layout(cluster_local_block_id.x, n, Int<0>{}));
      }
    }
    if constexpr (cute::is_same_v<GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST>) {
      auto block_layout = Layout<ClusterShape>{};
      for (int m = 0; m < size<0>(block_layout); ++m) {
        mcast_mask_b |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, Int<0>{}));
      }
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      pipeline.producer_acquire(smem_pipe_write);
      using BarrierType = typename MainloopPipeline::ProducerBarrierType;
      BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
      int write_stage = smem_pipe_write.index();
      if (cute::elect_one_sync()) {
#if defined(W10_L2ONLY) && W10_L2ONLY
        // diagnostics: always re-load k-tile 0 of this row tile (L2-resident) -> consumer ceiling
        copy(mainloop_params.tma_load_a.with(mainloop_params.ptr_A_prebuilt_tma_desc, *tma_barrier,
                                             mcast_mask_a),
             tAgA(_, _, _, 0), tAsA(_, _, _, write_stage));
#else
        copy(mainloop_params.tma_load_a.with(mainloop_params.ptr_A_prebuilt_tma_desc, *tma_barrier,
                                             mcast_mask_a),
             tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, write_stage));
#endif
        copy(mainloop_params.tma_load_b.with(current_tma_desc_b_, *tma_barrier, mcast_mask_b),
             tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, write_stage));
        auto scale_ptr = get<2>(load_inputs);
#if defined(W10_L2ONLY) && W10_L2ONLY
        int const scale_k_tile = 0;
#else
        int const scale_k_tile = *k_tile_iter;
#endif
        int const scale_total_k128_blocks = get<4>(load_inputs);
        int const scale_k128_offset = scale_k_tile * WSKBlocks;
        int const scale_m64_offset = int(m_coord) * int(size<0>(TileShape{})) / WSLogicalM;
        auto* scale_base = reinterpret_cast<uint8_t const*>(scale_ptr);
        CUTLASS_PRAGMA_UNROLL
        for (int lm = 0; lm < WSMBlocks; ++lm) {
          int const m64_block = scale_m64_offset + lm;
          int64_t const fold = int64_t(m64_block) * int64_t(scale_total_k128_blocks) +
                               int64_t(scale_k128_offset);
          auto* g = reinterpret_cast<void const*>(scale_base + fold * int64_t(WSFoldBytes));
          auto* s = static_cast<void*>(shared_tensors.smem_scale.data() +
                                       write_stage * WSBytesPerStage + lm * WSFoldBytes * WSKBlocks);
          cute::SM90_BULK_COPY_G2S::copy(g, reinterpret_cast<uint64_t*>(tma_barrier), s,
                                         WeightScaleBulkCopyBytes);
        }
      }
      ++k_tile_iter;
      ++smem_pipe_write;
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline.producer_tail(smem_pipe_write);
    }
  }

  // ---- consumer -------------------------------------------------------------------------
  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read,
                          FrgTensorC& accum, int k_tile_count, int thread_idx,
                          TensorStorage& shared_tensors, Params const& mainloop_params) {
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    Tensor sA_ = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
    Tensor sA = as_position_independent_swizzle_tensor(sA_);
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});

    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout =
        make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);

    TiledMma tiled_mma;
    auto mma_thread_slice = tiled_mma.get_thread_slice(thread_idx);
    auto mma_warpgroup_slice = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCrA_mma = mma_thread_slice.partition_fragment_A(sA(_, _, Int<0>{}));  // (MMA,MMA_M,MMA_K)
    Tensor tCsB = mma_warpgroup_slice.partition_B(sB);
    Tensor tCrB = mma_warpgroup_slice.make_fragment_B(tCsB);

    using SmemCopyAtomA_LDSM = Copy_Atom<SM75_U32x4_LDSM_N, ElementB>;
    auto smem_tiled_copy_A_LDSM = make_tiled_copy_A(SmemCopyAtomA_LDSM{}, tiled_mma);
    auto smem_thr_copy_A_LDSM = smem_tiled_copy_A_LDSM.get_thread_slice(thread_idx);
    Tensor sA_LDSM = recast<ElementB>(sA);
    auto tCsA_LDSM = smem_thr_copy_A_LDSM.partition_S(sA_LDSM);
    using ABBitWidthRatio = Int<16 / 4>;
    auto tCrA_load_LDSM_shape =
        replace<2>(tCrA_mma.shape(), size(get<2>(tCrA_mma.shape())) / ABBitWidthRatio{});
    Tensor tCrA_load_LDSM = make_fragment_like<ElementB>(tCrA_load_LDSM_shape);
    Tensor tCrA_copy_view_LDSM = smem_thr_copy_A_LDSM.retile_D(tCrA_load_LDSM);

    constexpr int K_BLOCK_MAX = size<2>(tCrA_mma);
    constexpr int K_LDSM_MAX = size<2>(tCsA_LDSM);
    static_assert(K_BLOCK_MAX == size<2>(TileShape{}) / 16, "one k16 per k-block");
    static_assert(K_LDSM_MAX * 4 == K_BLOCK_MAX);
    static_assert(size<1>(tCrA_mma) == 1, "64 rows per warpgroup");
    static_assert(cosize(tCrA_mma(_, _, 0).layout()) == 8 || true);

    // raw fp4 registers: LDSM k-block L holds 4 consecutive u32 = mma k-blocks 4L..4L+3
    uint32_t* raw = reinterpret_cast<uint32_t*>(raw_pointer_cast(tCrA_load_LDSM.data()));
    uint32_t* areg = reinterpret_cast<uint32_t*>(raw_pointer_cast(tCrA_mma.data()));
    // per-thread scale addresses inside one stage (rows g, g+8 of this warpgroup's 64-row block)
    int const wg_tid = thread_idx % NumThreadsPerWarpGroup;
    int const g = (wg_tid / 32) * 16 + (wg_tid % 32) / 4;
    int const g8 = g + 8;
    int const off_g = (g % 32) * 16 + (g / 32) * 8 + warp_group_idx * WSFoldBytes * WSKBlocks;
    int const off_g8 = (g8 % 32) * 16 + (g8 / 32) * 8 + warp_group_idx * WSFoldBytes * WSKBlocks;
    uint8_t const* sbase = shared_tensors.smem_scale.data();
    uint32_t sc_g[2 * WSKBlocks];
    uint32_t sc_g8[2 * WSKBlocks];

    auto load_scales = [&](int stage) {
      uint8_t const* p = sbase + stage * WSBytesPerStage;
      CUTLASS_PRAGMA_UNROLL
      for (int f = 0; f < WSKBlocks; ++f) {
        uint2 a = *reinterpret_cast<uint2 const*>(p + off_g + f * WSFoldBytes);
        uint2 b = *reinterpret_cast<uint2 const*>(p + off_g8 + f * WSFoldBytes);
        sc_g[2 * f] = a.x;
        sc_g[2 * f + 1] = a.y;
        sc_g8[2 * f] = b.x;
        sc_g8[2 * f + 1] = b.y;
      }
    };
    auto ldsm = [&](int kl, int stage) {
      if (kl < K_LDSM_MAX) {
        copy(smem_tiled_copy_A_LDSM, tCsA_LDSM(_, _, kl, stage), tCrA_copy_view_LDSM(_, _, kl));
      }
    };
    auto convert = [&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      constexpr int word = kb / 4;          // which u32 of the 8 scale bytes / 4
      constexpr int byte = kb % 4;
      uint32_t mg = nv4_scale_mult<byte>(sc_g[word]);
      uint32_t mg8 = nv4_scale_mult<byte>(sc_g8[word]);
      nv4_decode(raw[kb], mg, mg8, areg + 4 * kb);
    };

    // --- first k-tile prologue
    pipeline.consumer_wait(smem_pipe_read);
    int read_stage = smem_pipe_read.index();
    ldsm(0, read_stage);
    ldsm(1, read_stage);
    load_scales(read_stage);
    convert(Int<0>{});
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    PipelineState smem_pipe_release = smem_pipe_read;

#if defined(W10_PIPE) && W10_PIPE == 1
    // Rolling half-split: commit the k-tile as two wgmma groups (H1 = k-blocks [0,KB/2),
    // H2 = [KB/2,KB)); wait<1> instead of wait<0> so the tensor pipe never drains at the
    // k-tile boundary.  Register reuse: next tile's H1 regs are rewritten only after this
    // tile's H1 retired (wait<1> with H2 pending); H2 regs after previous H2 retired.
    constexpr int KH = K_BLOCK_MAX / 2;
    bool have_prev = false;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      cute::for_each(cute::make_seq<KH>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        if constexpr (kb + 2 < K_LDSM_MAX) {
          ldsm(kb + 2, read_stage);
        }
        if constexpr (kb + 1 < KH) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      // previous tile's H2 must retire before its stage is released / H2 regs rewritten
      warpgroup_wait<1>();
      if (have_prev) {
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      have_prev = true;
      convert(Int<KH>{});
      cute::for_each(cute::make_seq<KH>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value + KH;
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
        if constexpr (kb + 1 < K_BLOCK_MAX) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      ++smem_pipe_read;
      if (k_tile_count > 1) {
        pipeline.consumer_wait(smem_pipe_read);
        int next_stage = smem_pipe_read.index();
        ldsm(0, next_stage);
        ldsm(1, next_stage);
        load_scales(next_stage);
        warpgroup_wait<1>();  // this tile's H1 retired -> its regs (k-blocks 0..KH-1) free
        convert(Int<0>{});
      }
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
    if (have_prev) {
      // stages of tiles 0..T-2 released above except the one of tile T-2 (released at the
      // last tile's mid-point) -> nothing left here; mma_tail releases tile T-1.
    }
    return;
#endif

    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      cute::for_each(cute::make_seq<K_BLOCK_MAX>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
#if defined(W10_NOMMA) && W10_NOMMA
        // diagnostics: no tensor-core work; keep the A registers live with a cheap asm sink
        asm volatile("" ::"r"(areg[4 * kb]), "r"(areg[4 * kb + 1]), "r"(areg[4 * kb + 2]),
                     "r"(areg[4 * kb + 3]));
#else
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
#endif
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        if constexpr (kb + 2 < K_LDSM_MAX) {
          ldsm(kb + 2, read_stage);
        }
        if constexpr (kb + 1 < K_BLOCK_MAX) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      ++smem_pipe_read;
      if (k_tile_count > 1) {
        pipeline.consumer_wait(smem_pipe_read);
        int next_stage = smem_pipe_read.index();
        ldsm(0, next_stage);
        ldsm(1, next_stage);
        warpgroup_wait<0>();
        warpgroup_fence_operand(accum);
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
        load_scales(next_stage);
        convert(Int<0>{});
      }
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
  }

  CUTLASS_DEVICE void mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release,
                               int k_tile_count) {
    smem_pipe_release.advance(k_tile_count - 1);
    pipeline.consumer_release(smem_pipe_release);
  }

  CUTLASS_DEVICE auto tensormaps_init(Params const& mainloop_params, TensorMapStorage&, int32_t,
                                      int32_t) {
    return cute::make_tuple(mainloop_params.ptr_A_prebuilt_tma_desc,
                            mainloop_params.ptr_B_prebuilt_tma_descs);
  }
  template <class... TMs>
  CUTLASS_DEVICE void tensormaps_cp_fence_release(TensorMapStorage&, cute::tuple<TMs...> const&) {}
  template <class... TMs>
  CUTLASS_DEVICE void tensormaps_fence_acquire(cute::tuple<TMs...> const& input_tensormaps) {
    cute::tma_descriptor_fence_acquire(get<0>(input_tensormaps));
    cute::tma_descriptor_fence_acquire(current_tma_desc_b_);
  }
  template <class InputTensors, class ProblemShape_MNKL>
  CUTLASS_DEVICE InputTensors tensors_perform_update(InputTensors const& input_tensors,
                                                     Params const& mainloop_params,
                                                     ProblemShape_MNKL, int32_t next_batch) {
    current_group_idx_ = next_batch;
    current_tma_desc_b_ = mainloop_params.ptr_B_prebuilt_tma_descs + next_batch;
    return cute::make_tuple(get<0>(input_tensors), get<1>(input_tensors),
                            mainloop_params.ptr_S[next_batch], get<3>(input_tensors),
                            get<4>(input_tensors));
  }
  template <class... TMs, class ProblemShape_MNKL>
  CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage&, Params const&,
                                                cute::tuple<TMs...> const&, ProblemShape_MNKL,
                                                int32_t) {}
};

}  // namespace cutlass::gemm::collective


using namespace cute;

namespace w10 {

constexpr int kE = 32;  // local experts (ep8)

// ------------------------------------------------------------------ GEMM type assembly
template <int TM, int TN, int TK, int CM>
struct Nv4Gemm {
  using TileShape = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using ClusterShape = Shape<Int<CM>, _1, _1>;
  using ElementAct = cutlass::bfloat16_t;
  using ElementOut = cutlass::bfloat16_t;
  using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative;
  using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative;

  using TiledMma = decltype(cute::make_tiled_mma(
      cute::GMMA::rs_op_selector<cutlass::bfloat16_t, cutlass::bfloat16_t, float, TileShape,
                                 GMMA::Major::K, GMMA::Major::K>(),
      Layout<Shape<_2, _1, _1>>{}));
  using GmemTiledCopyA =
      decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<1>(ClusterShape{})));
  using GmemTiledCopyB =
      decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));
  using SmemLayoutAtomA = decltype(cutlass::gemm::collective::detail::rs_smem_selector<
                                   GMMA::Major::K, cutlass::float_e2m1_t, Int<TM>, Int<TK>, false>());
  using SmemLayoutAtomB = decltype(cutlass::gemm::collective::detail::rs_smem_selector<
                                   GMMA::Major::K, cutlass::bfloat16_t, Int<TN>, Int<TK>, false>());

  using FusionOperation =
      cutlass::epilogue::fusion::LinearCombination<ElementOut, float, ElementOut, float>;
  using LayoutD_T = cutlass::layout::ColumnMajor;  // D^T of the swapped (W x X^T) product
  using CollectiveEpilogue =
      typename tensorrt_llm::cutlass_extensions::epilogue::collective::MixedInputSm90TmaEpilogueBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementOut, LayoutD_T*,
          8, ElementOut, LayoutD_T*, 8, EpilogueSchedule, FusionOperation>::CollectiveOp;

  static constexpr int kStageBytes = TM * TK / 2 + TN * TK * 2 + (TM / 64) * (TK / 128) * 512;
  static constexpr int kCarve = int(sizeof(typename CollectiveEpilogue::SharedStorage)) + 2048;
  static constexpr int kStages0 = (232448 - kCarve) / (kStageBytes + 64);
  static constexpr int kStages = kStages0 > 8 ? 8 : kStages0;

  using Mainloop = cutlass::gemm::collective::Nv4Mainloop<
      cutlass::gemm::collective::MainloopSm90Nv4PreScale<kStages, ClusterShape>, TileShape, TiledMma,
      GmemTiledCopyA, SmemLayoutAtomA, GmemTiledCopyB, SmemLayoutAtomB>;
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversalPrecomputedScheduler<ProblemShape, Mainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideD = typename GemmKernel::InternalStrideD;
};

// ------------------------------------------------------------------ precomputed work map
// (copied from TRT-LLM moe_gemm_tma_ws_mixed_input_prebuild.h; TLLM checks -> TORCH_CHECK)
using PrecomputedWorkTileCodec = cutlass::gemm::kernel::detail::PrecomputedGroupWorkTile;
static constexpr int kSchedThreads = 128;
static constexpr int kMaxSwizzle = 2;

CUTLASS_HOST_DEVICE uint64_t div_up(uint64_t v, uint64_t d) { return (v + d - 1) / d; }
CUTLASS_HOST_DEVICE uint64_t round_up_mult(uint64_t v, uint64_t m) { return div_up(v, m) * m; }
inline size_t align_bytes(size_t v, size_t a) { return ((v + a - 1) / a) * a; }
inline int log_swizzle_size(uint64_t bm, uint64_t bn, int maxsw) {
  int const mn = static_cast<int>(bm < bn ? bm : bn);
  if (maxsw >= 8 && mn >= 6) return 3;
  if (maxsw >= 4 && mn >= 3) return 2;
  if (maxsw >= 2 && mn >= 2) return 1;
  return 0;
}
template <int TM, int TN, int CM, int CN>
inline uint64_t max_work_tiles(int num_experts, int64_t total_tokens, int64_t channels) {
  if (num_experts <= 0 || total_tokens <= 0 || channels <= 0) return 0;
  int const swl = log_swizzle_size(static_cast<uint64_t>(total_tokens), 1, kMaxSwizzle);
  uint64_t const sw = uint64_t(1) << swl;
  uint64_t const ch_mult = sw * uint64_t(CM);
  uint64_t const tok_group = sw * uint64_t(CN);
  uint64_t const tok_per_group = uint64_t(TN) * tok_group;
  uint64_t const ch_tiles = div_up(uint64_t(channels), uint64_t(TM));
  uint64_t const pch = round_up_mult(ch_tiles, ch_mult);
  uint64_t const tt = uint64_t(total_tokens);
  uint64_t const ne = tt < uint64_t(num_experts) ? tt : uint64_t(num_experts);
  uint64_t const extra = tt - ne;
  return pch * (tok_group * (ne + extra / tok_per_group));
}

struct WorkspaceParts {
  uint64_t* work_tiles = nullptr;
  cute::TmaDescriptor* desc_A = nullptr;
  cute::TmaDescriptor* desc_B = nullptr;
  size_t required = 0;
  dim3 grid = dim3(1, 1, 1);
};

template <int TM, int TN, int CM, int CN>
WorkspaceParts partition_ws(uint8_t* base, size_t cap, int num_experts, int64_t total_tokens,
                            int64_t channels, int sm_count) {
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupPrecomputed<
      ProblemShape, 8, false>;
  using SP = typename Scheduler::Params;
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  cutlass::gemm::GemmCoord cs(CM, CN, 1);
  dim3 const pb = SP::get_tiled_cta_shape_mnl(cs, static_cast<uint32_t>(sm_count), 1);
  dim3 const grid = SP::get_grid_shape(pb, cs, hw, kMaxSwizzle, SP::RasterOrderOptions::AlongM, true);
  uint64_t const mwt = max_work_tiles<TM, TN, CM, CN>(num_experts, total_tokens, channels);
  uint64_t const sentinels = uint64_t(grid.x) * grid.y * grid.z;
  TORCH_CHECK(grid.z == 1, "2D grid expected");
  size_t const wt_bytes = align_bytes(size_t(mwt + sentinels) * sizeof(uint64_t), 128);
  size_t const a_bytes = align_bytes(sizeof(cute::TmaDescriptor), 128);
  size_t const b_bytes = align_bytes(size_t(num_experts) * sizeof(cute::TmaDescriptor), 128);
  WorkspaceParts w;
  w.required = wt_bytes + a_bytes + b_bytes;
  TORCH_CHECK(w.required <= cap, "precomputed scheduler workspace too small: ", w.required, " > ", cap);
  w.work_tiles = reinterpret_cast<uint64_t*>(base);
  w.desc_A = reinterpret_cast<cute::TmaDescriptor*>(base + wt_bytes);
  w.desc_B = reinterpret_cast<cute::TmaDescriptor*>(base + wt_bytes + a_bytes);
  w.grid = grid;
  return w;
}

template <int CM, int CN>
__device__ __forceinline__ uint64_t make_work_tile(uint64_t global_linear_idx, uint64_t local_linear_idx,
                                                   int group_idx, uint64_t problem_blocks_m,
                                                   int swizzle_log, int gx, int gy) {
  uint64_t const total = uint64_t(gx) * uint64_t(gy);
  uint64_t const worker_id = total == 0 ? 0 : global_linear_idx % total;
  uint64_t const cminor_off = worker_id % uint64_t(gy);
  uint64_t const blk = local_linear_idx / uint64_t(CN);
  uint64_t const cluster_id = blk / uint64_t(CM);
  uint64_t const cmajor_off = blk % uint64_t(CM);
  uint64_t const sw = uint64_t(1) << swizzle_log;
  uint64_t const offset = cluster_id & (sw - 1);
  uint64_t const extra = cluster_id >> swizzle_log;
  uint64_t const gm = problem_blocks_m / uint64_t(CM);
  uint64_t const minor_div = extra / gm;
  uint64_t const cmaj = extra % gm;
  uint64_t const cmin = minor_div * sw + offset;
  uint64_t const minor = cmin * uint64_t(CN) + cminor_off;
  uint64_t const major = cmaj * uint64_t(CM) + cmajor_off;
  return PrecomputedWorkTileCodec::pack(major, minor, uint64_t(group_idx));
}

template <int TM, int TN, int CM, int CN, class Problem>
__device__ __forceinline__ void group_info(Problem const& p, int swl, uint64_t& pbm, uint64_t& tiles) {
  uint64_t const am = (uint64_t(cute::get<0>(p)) + TM - 1) / TM;
  uint64_t const an = (uint64_t(cute::get<1>(p)) + TN - 1) / TN;
  uint64_t const sw = uint64_t(1) << swl;
  pbm = round_up_mult(am, sw * CM);
  uint64_t const pbn = round_up_mult(an, sw * CN);
  tiles = pbm * pbn;
}

static constexpr int kDescScratch = 2 * sizeof(cute::TmaDescriptor);

CUTE_DEVICE void publish_desc(cute::TmaDescriptor const* gmem_desc_ptr, cute::TmaDescriptor& smem_desc,
                              int publisher_warp) {
  if ((threadIdx.x >> 5) == publisher_warp) {
    __syncwarp();
    if (cute::elect_one_sync()) {
      cute::tma_desc_commit_group();
      cute::tma_desc_wait_group();
    }
    cute::tma_descriptor_cp_fence_release(gmem_desc_ptr, smem_desc);
    __syncwarp();
  }
}

template <class MainloopParams, class Problem>
__device__ __forceinline__ void build_descs(MainloopParams const& mp, Problem const& problem, int group,
                                            cute::TmaDescriptor* smem_desc, cute::TmaDescriptor* dA,
                                            cute::TmaDescriptor* dB) {
  if (group == 0) {
    cute::TmaDescriptor& sd = smem_desc[0];
    if (threadIdx.x == 0) {
      cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
      cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
      using PtrA = std::remove_reference_t<decltype(mp.ptr_A[group])>;
      PtrA ptr_A = nullptr;
      uint32_t const M = static_cast<uint32_t>(cute::get<0>(problem));
      uint32_t const K = static_cast<uint32_t>(cute::get<2>(problem));
      auto dAg = mp.ptr_dA[group];
      auto sm = cute::get<0>(dAg);
      auto sk = cute::get<1>(dAg);
      int64_t const tm = static_cast<int64_t>(M) * static_cast<int64_t>(sm);
      int64_t const tk = static_cast<int64_t>(K) * static_cast<int64_t>(sk);
      int64_t const sl = tm > tk ? tm : tk;
      auto full = make_layout(make_shape(M, K, static_cast<uint32_t>(mp.num_groups)), cute::make_stride(sm, sk, sl));
      Tensor ta = make_tensor(ptr_A, full);
      sd = *mp.tma_load_a.get_tma_descriptor();
      cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_A[0]);
      cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_a, ta, shp, str);
      using EA = std::remove_cv_t<std::remove_pointer_t<PtrA>>;
      for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EA>::value) / 8;
      cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
    }
    publish_desc(&dA[0], sd, 0);
  }
  if (cute::get<1>(problem) == 0) return;
  {
    cute::TmaDescriptor& sd = smem_desc[1];
    if (threadIdx.x == 32) {
      cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
      cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
      using PtrB = std::remove_reference_t<decltype(mp.ptr_B[group])>;
      PtrB ptr_B = nullptr;
      uint32_t const N = static_cast<uint32_t>(cute::get<1>(problem));
      uint32_t const K = static_cast<uint32_t>(cute::get<2>(problem));
      auto dBg = mp.ptr_dB[group];
      auto full = make_layout(make_shape(N, K, uint32_t(1)), cute::make_stride(cute::get<0>(dBg), cute::get<1>(dBg), int64_t(0)));
      Tensor tb = make_tensor(ptr_B, full);
      sd = *mp.tma_load_b.get_tma_descriptor();
      cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_B[group]);
      cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_b, tb, shp, str);
      using EB = std::remove_cv_t<std::remove_pointer_t<PtrB>>;
      for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EB>::value) / 8;
      cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
    }
    publish_desc(&dB[group], sd, 1);
  }
}

template <int TM, int TN, int CM, int CN, class Problem, class MainloopParams>
__global__ void build_map_kernel(Problem const* problems, int groups, int swl, int gx, int gy,
                                 uint64_t* work_tiles, MainloopParams mp, cute::TmaDescriptor* dA,
                                 cute::TmaDescriptor* dB) {
  int const tid = threadIdx.x;
  uint64_t const total_grid = uint64_t(gx) * uint64_t(gy);
  int const group = int(blockIdx.x);
  if (group >= groups) return;
  extern __shared__ __align__(64) unsigned char smem[];
  cute::TmaDescriptor* sdesc = reinterpret_cast<cute::TmaDescriptor*>(smem);
  unsigned long long* pref = reinterpret_cast<unsigned long long*>(smem + kDescScratch);
  unsigned long long* ginfo = pref + blockDim.x;
  if (tid == 0) {
    uint64_t pbm, tiles;
    group_info<TM, TN, CM, CN>(problems[group], swl, pbm, tiles);
    ginfo[0] = pbm;
    ginfo[1] = tiles;
  }
  build_descs(mp, problems[group], group, sdesc, dA, dB);
  uint64_t prefix = 0;
  for (int pg = tid; pg < group; pg += blockDim.x) {
    uint64_t pbm, tiles;
    group_info<TM, TN, CM, CN>(problems[pg], swl, pbm, tiles);
    prefix += tiles;
  }
  pref[tid] = prefix;
  __syncthreads();
  for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
    if (tid < o) pref[tid] += pref[tid + o];
    __syncthreads();
  }
  uint64_t const gstart = pref[0];
  uint64_t const pbm = ginfo[0];
  uint64_t const gtiles = ginfo[1];
  for (uint64_t lt = uint64_t(tid); lt < gtiles; lt += uint64_t(blockDim.x)) {
    uint64_t const gt = gstart + lt;
    work_tiles[gt] = make_work_tile<CM, CN>(gt, lt, group, pbm, swl, gx, gy);
  }
  if (group == groups - 1) {
    uint64_t const s0 = gstart + gtiles;
    for (uint64_t i = uint64_t(tid); i < total_grid; i += uint64_t(blockDim.x)) {
      work_tiles[s0 + i] = PrecomputedWorkTileCodec::Invalid;
    }
  }
}

// ------------------------------------------------------------------ GEMM launcher
struct GemmIO {
  // device arrays (one entry per local expert)
  void* problem_shapes;  // Shape<int,int,int>[E]
  void* ptr_w;           // const fp4*[E]
  void* stride_w;        // Stride<int64,_1,_0>[E]
  void* ptr_x;           // const bf16*[E]
  void* stride_x;
  void* ptr_s;           // const e4m3*[E]
  void* ptr_d;           // bf16*[E]
  void* stride_d;        // Stride<_1,int64,_0>[E]
  float const* alpha;    // [E]
  uint8_t* sched_ws;
  size_t sched_ws_size;
  uint8_t* gemm_ws;
  size_t gemm_ws_size;
  int64_t total_tokens;  // host upper bound
  int64_t channels;      // gemm "M" (weight rows)
  int groups;            // experts x split-K factor
};

template <class G>
void run_gemm(GemmIO const& io, cudaStream_t stream, int sm_count) {
  using Gemm = typename G::Gemm;
  using GemmKernel = typename G::GemmKernel;
  using Mainloop = typename G::Mainloop;
  using StrideD = typename GemmKernel::InternalStrideD;
  using StrideC = typename GemmKernel::InternalStrideC;
  using ElementD = cutlass::bfloat16_t;
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  constexpr int CN = 1;

  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion_args;
  fusion_args.alpha = 0.f;
  fusion_args.beta = 0.f;
  fusion_args.alpha_ptr = io.alpha;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 1};
  fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;

  using PS = typename G::ProblemShape;
  args = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {io.groups, reinterpret_cast<typename PS::UnderlyingProblemShape*>(io.problem_shapes), nullptr},
      {reinterpret_cast<cutlass::float_e2m1_t const**>(io.ptr_w),
       reinterpret_cast<typename Mainloop::StrideA>(io.stride_w),
       reinterpret_cast<cutlass::bfloat16_t const**>(io.ptr_x),
       reinterpret_cast<typename Mainloop::StrideB>(io.stride_x),
       reinterpret_cast<cutlass::float_e4m3_t const**>(io.ptr_s), nullptr, 16},
      {fusion_args, nullptr, nullptr, reinterpret_cast<ElementD**>(io.ptr_d),
       reinterpret_cast<StrideD*>(io.stride_d)},
      hw};
  args.scheduler.max_swizzle_size = kMaxSwizzle;
  args.scheduler.raster_order =
      cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions::AlongM;

  auto ws = partition_ws<TM, TN, CM, CN>(io.sched_ws, io.sched_ws_size, io.groups, io.total_tokens,
                                         io.channels, sm_count);
  args.scheduler.precomputed_work_tiles = ws.work_tiles;
  args.mainloop.ptr_A_prebuilt_tma_desc = ws.desc_A;
  args.mainloop.ptr_B_prebuilt_tma_descs = ws.desc_B;

  Gemm gemm;
  size_t need = gemm.get_workspace_size(args);
  TORCH_CHECK(need <= io.gemm_ws_size, "gemm workspace too small ", need);
  auto st = gemm.can_implement(args);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm cannot implement: ",
              cutlass::cutlassGetStatusString(st));
  st = gemm.initialize(args, io.gemm_ws, stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm init failed: ",
              cutlass::cutlassGetStatusString(st));

  // work-tile map (device problem shapes) + prebuilt TMA descriptors
  uint64_t const mwt = max_work_tiles<TM, TN, CM, CN>(io.groups, io.total_tokens, io.channels);
  int const swl = log_swizzle_size(mwt, 1, kMaxSwizzle);
  size_t const smem = kDescScratch + size_t(kSchedThreads + 2) * sizeof(unsigned long long);
  build_map_kernel<TM, TN, CM, CN, typename PS::UnderlyingProblemShape,
                   typename Mainloop::Params>
      <<<io.groups, kSchedThreads, smem, stream>>>(
          reinterpret_cast<typename PS::UnderlyingProblemShape const*>(io.problem_shapes), io.groups, swl,
          ws.grid.x, ws.grid.y, ws.work_tiles, gemm.params().mainloop, ws.desc_A, ws.desc_B);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  st = gemm.run(stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm run failed: ",
              cutlass::cutlassGetStatusString(st));
}

template <class G>
size_t sched_ws_bytes(int64_t total_tokens, int64_t channels, int sm_count, int groups) {
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupPrecomputed<ProblemShape, 8, false>;
  using SP = typename Scheduler::Params;
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  cutlass::gemm::GemmCoord cs(CM, 1, 1);
  dim3 const pb = SP::get_tiled_cta_shape_mnl(cs, static_cast<uint32_t>(sm_count), 1);
  dim3 const grid = SP::get_grid_shape(pb, cs, hw, kMaxSwizzle, SP::RasterOrderOptions::AlongM, true);
  uint64_t const mwt = max_work_tiles<TM, TN, CM, 1>(groups, total_tokens, channels);
  uint64_t const sentinels = uint64_t(grid.x) * grid.y * grid.z;
  return align_bytes(size_t(mwt + sentinels) * 8, 128) + align_bytes(sizeof(cute::TmaDescriptor), 128) +
         align_bytes(size_t(groups) * sizeof(cute::TmaDescriptor), 128);
}

// ------------------------------------------------------------------ glue kernels
// meta layout (int32): [0..E) counts, [E..2E] offsets (E+1), [3E] total routes
// route kernel: one CTA, blockDim 1024.  pos[t*8+j] = expert-contiguous row or -1.
__global__ void route_kernel(int const* __restrict__ ids, int M, int local_start, int* __restrict__ pos,
                             int* __restrict__ rowtok, int* __restrict__ meta,
                             // per-GEMM device arrays
                             int* ps1, int* ps2, int64_t* px1, int64_t* pd1, int64_t* px2, int64_t* pd2,
                             int64_t x1_base, int64_t h1_base, int64_t a2_base, int64_t y_base, int H,
                             int I, int SK1, int SK2, int RB) {
  __shared__ int cnt[kE];
  __shared__ int off[kE + 1];
  __shared__ int cur[kE];
  int const tid = threadIdx.x;
  if (tid < kE) {
    cnt[tid] = 0;
    cur[tid] = 0;
  }
  __syncthreads();
  int const R = M * 8;
  for (int r = tid; r < R; r += blockDim.x) {
    int e = ids[r] - local_start;
    if (e >= 0 && e < kE) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int e = 0; e < kE; ++e) {
      off[e] = s;
      s += cnt[e];
    }
    off[kE] = s;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    int e = ids[r] - local_start;
    int p = -1;
    if (e >= 0 && e < kE) {
      p = off[e] + atomicAdd(&cur[e], 1);
      rowtok[p] = r >> 3;
    }
    pos[r] = p;
  }
  if (tid < kE) {
    int e = tid;
    meta[e] = cnt[e];
    meta[kE + e] = off[e];
  }
  // group g = e*SK + h : K-slice h of expert e (split-K as extra groups; partials summed later)
  for (int g = tid; g < kE * SK1; g += blockDim.x) {
    int e = g / SK1, h = g % SK1;
    int c = cnt[e], o = off[e];
    int K1 = H / SK1;
    ps1[3 * g + 0] = 2 * I;
    ps1[3 * g + 1] = c;
    ps1[3 * g + 2] = K1;
    px1[g] = x1_base + (int64_t(o) * H + int64_t(h) * K1) * 2;
    pd1[g] = h1_base + (int64_t(h) * RB * 2 * I + int64_t(o) * 2 * I) * 2;
  }
  for (int g = tid; g < kE * SK2; g += blockDim.x) {
    int e = g / SK2, h = g % SK2;
    int c = cnt[e], o = off[e];
    int K2 = I / SK2;
    ps2[3 * g + 0] = H;
    ps2[3 * g + 1] = c;
    ps2[3 * g + 2] = K2;
    px2[g] = a2_base + (int64_t(o) * I + int64_t(h) * K2) * 2;
    pd2[g] = y_base + (int64_t(h) * RB * H + int64_t(o) * H) * 2;
  }
  if (tid == 0) {
    meta[2 * kE] = off[kE];
    meta[3 * kE] = off[kE];
  }
}

// gather x rows into expert-contiguous X1 (bf16); grid = max rows, 256 threads (H=4096 -> 16 B/thr)
__global__ void gather_kernel(__nv_bfloat16 const* __restrict__ x, int const* __restrict__ rowtok,
                              int const* __restrict__ meta, __nv_bfloat16* __restrict__ X1, int H) {
  int const row = blockIdx.x;
  if (row >= meta[3 * kE]) return;
  int const t = rowtok[row];
  uint4 const* src = reinterpret_cast<uint4 const*>(x + int64_t(t) * H);
  uint4* dst = reinterpret_cast<uint4*>(X1 + int64_t(row) * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

// inter[r, i] = silu(h[r, i]) * h[r, I + i]   (h already scaled by gs13 via alpha)
__global__ void act_kernel(__nv_bfloat16 const* __restrict__ h, int const* __restrict__ meta,
                           __nv_bfloat16* __restrict__ inter, int I, int SK1, int R) {
  int const row = blockIdx.x;
  if (row >= meta[3 * kE]) return;
  __nv_bfloat162 const* g = reinterpret_cast<__nv_bfloat162 const*>(h + int64_t(row) * 2 * I);
  __nv_bfloat162 const* u = reinterpret_cast<__nv_bfloat162 const*>(h + int64_t(row) * 2 * I + I);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(inter + int64_t(row) * I);
  int64_t const hs = int64_t(R) * I;  // split stride in bf16x2 units (R*2I bf16)
  for (int i = threadIdx.x; i < I / 2; i += blockDim.x) {
    float2 gg = __bfloat1622float2(g[i]);
    float2 uu = __bfloat1622float2(u[i]);
    for (int k = 1; k < SK1; ++k) {
      float2 g2 = __bfloat1622float2(g[i + k * hs]);
      float2 u2 = __bfloat1622float2(u[i + k * hs]);
      gg.x += g2.x; gg.y += g2.y; uu.x += u2.x; uu.y += u2.y;
    }
    float a = gg.x / (1.f + __expf(-gg.x)) * uu.x;
    float b = gg.y / (1.f + __expf(-gg.y)) * uu.y;
    o[i] = __floats2bfloat162_rn(a, b);
  }
}

// out[t] = sum_j tw[t,j] * rmsnorm(y[pos] * (1 + w));  one CTA per token, 512 threads (8 el/thr)
__global__ void finalize_kernel(__nv_bfloat16 const* __restrict__ Y, int const* __restrict__ pos,
                                float const* __restrict__ tw, float const* __restrict__ w1p,
                                __nv_bfloat16* __restrict__ out, int H, float eps, int SK2, int R) {
  int const t = blockIdx.x;
  int const tid = threadIdx.x;
  __shared__ float red[32];
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  float wv[8];
  {
    float4 const* wp = reinterpret_cast<float4 const*>(w1p + tid * 8);
    float4 a = wp[0], b = wp[1];
    wv[0] = a.x; wv[1] = a.y; wv[2] = a.z; wv[3] = a.w;
    wv[4] = b.x; wv[5] = b.y; wv[6] = b.z; wv[7] = b.w;
  }
  for (int j = 0; j < 8; ++j) {
    int p = pos[t * 8 + j];
    if (p < 0) continue;  // uniform across the CTA
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
    for (int k = 0; k < SK2; ++k) {
      uint4 raw = reinterpret_cast<uint4 const*>(Y + int64_t(k) * R * H + int64_t(p) * H)[tid];
      __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(bp[i]);
        v[2 * i] += f.x;
        v[2 * i + 1] += f.y;
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= wv[i];
      ss += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    if (tid < 32) {
      tot = (tid < (int)(blockDim.x >> 5)) ? red[tid] : 0.f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
      if (tid == 0) red[0] = tot;
    }
    __syncthreads();
    float scale = rsqrtf(red[0] / float(H) + eps) * tw[t * 8 + j];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[i] * scale;
  }
  __nv_bfloat162 o4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o4[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  reinterpret_cast<uint4*>(out + int64_t(t) * H)[tid] = *reinterpret_cast<uint4*>(o4);
}


// ------------------------------------------------------------------ fused prologue (1 launch)
// Deterministic routing recomputed redundantly by every CTA (stable by route index, so all CTAs
// agree), then: CTA 0 writes pos/rowtok/meta + per-group problem shapes/pointers for both GEMMs;
// CTA g < kE builds GEMM1 group g's work tiles + prebuilt TMA descriptors; CTA kE+g the same for
// GEMM2; every CTA gathers its share of x rows.  Replaces route + gather + 2x build_map.
constexpr int kRMax = 2048;  // M <= 256
struct ProArgs {
  int const* ids;
  int M;
  int local_start;
  __nv_bfloat16 const* x;
  __nv_bfloat16* X1;
  int H, I;
  int* pos;
  int* rowtok;
  int* meta;
  int* ps1;
  int* ps2;
  int64_t* px1;
  int64_t* pd1;
  int64_t* px2;
  int64_t* pd2;
  int64_t x1_base, h1_base, a2_base, y_base;
  uint64_t* wt1;
  cute::TmaDescriptor* dA1;
  cute::TmaDescriptor* dB1;
  int swl1, gx1, gy1;
  uint64_t* wt2;
  cute::TmaDescriptor* dA2;
  cute::TmaDescriptor* dB2;
  int swl2, gx2, gy2;
};

template <class MainloopParams>
__device__ __forceinline__ void build_desc_A(MainloopParams const& mp, uint32_t M, uint32_t K,
                                             cute::TmaDescriptor& sd, cute::TmaDescriptor* dA) {
  if (threadIdx.x == 0) {
    cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
    cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
    using PtrA = std::remove_reference_t<decltype(mp.ptr_A[0])>;
    PtrA ptr_A = nullptr;
    auto dAg = mp.ptr_dA[0];
    auto sm = cute::get<0>(dAg);
    auto sk = cute::get<1>(dAg);
    int64_t const tm = static_cast<int64_t>(M) * static_cast<int64_t>(sm);
    int64_t const tk = static_cast<int64_t>(K) * static_cast<int64_t>(sk);
    int64_t const sl = tm > tk ? tm : tk;
    auto full = make_layout(make_shape(M, K, static_cast<uint32_t>(mp.num_groups)), cute::make_stride(sm, sk, sl));
    Tensor ta = make_tensor(ptr_A, full);
    sd = *mp.tma_load_a.get_tma_descriptor();
    cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_A[0]);
    cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_a, ta, shp, str);
    using EA = std::remove_cv_t<std::remove_pointer_t<PtrA>>;
    for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EA>::value) / 8;
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
  }
  publish_desc(&dA[0], sd, 0);
}

template <class MainloopParams>
__device__ __forceinline__ void build_desc_B(MainloopParams const& mp, void const* ptr, uint32_t N,
                                             uint32_t K, int64_t ld, cute::TmaDescriptor& sd,
                                             cute::TmaDescriptor* dst) {
  if (threadIdx.x == 32) {
    cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
    cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
    using PtrB = std::remove_reference_t<decltype(mp.ptr_B[0])>;
    PtrB ptr_B = nullptr;
    auto full = make_layout(make_shape(N, K, uint32_t(1)), cute::make_stride(ld, cute::Int<1>{}, int64_t(0)));
    Tensor tb = make_tensor(ptr_B, full);
    sd = *mp.tma_load_b.get_tma_descriptor();
    cute::tma_descriptor_replace_addr_in_shared_mem(sd, ptr);
    cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_b, tb, shp, str);
    using EB = std::remove_cv_t<std::remove_pointer_t<PtrB>>;
    for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EB>::value) / 8;
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
  }
  publish_desc(dst, sd, 1);
}

template <int TM, int TN, int CM>
__device__ __forceinline__ void map_group(int g, int const* cnt, int N_w, int swl, int gx, int gy,
                                          uint64_t* wt, int ngroups) {
  constexpr int CN = 1;
  auto tiles_of = [&](int gg, uint64_t& pbm) {
    uint64_t const am = (uint64_t(N_w) + TM - 1) / TM;
    uint64_t const an = (uint64_t(cnt[gg]) + TN - 1) / TN;
    uint64_t const sw = uint64_t(1) << swl;
    pbm = round_up_mult(am, sw * CM);
    uint64_t const pbn = round_up_mult(an, sw * CN);
    return pbm * pbn;
  };
  uint64_t pbm = 0;
  uint64_t start = 0;
  for (int gg = 0; gg < g; ++gg) {
    uint64_t t;
    start += tiles_of(gg, t);
  }
  uint64_t const gt = tiles_of(g, pbm);
  for (uint64_t lt = uint64_t(threadIdx.x); lt < gt; lt += uint64_t(blockDim.x)) {
    uint64_t const gtile = start + lt;
    wt[gtile] = make_work_tile<CM, CN>(gtile, lt, g, pbm, swl, gx, gy);
  }
  if (g == ngroups - 1) {
    uint64_t const total_grid = uint64_t(gx) * uint64_t(gy);
    for (uint64_t i = uint64_t(threadIdx.x); i < total_grid; i += uint64_t(blockDim.x)) {
      wt[start + gt + i] = PrecomputedWorkTileCodec::Invalid;
    }
  }
}

template <int TM1, int TN1, int CM1, int TM2, int TN2, int CM2, class MP1, class MP2>
__global__ void __launch_bounds__(512) pro_kernel(ProArgs a, MP1 mp1, MP2 mp2) {
  __shared__ int e_of[kRMax];
  __shared__ int pos_s[kRMax];
  __shared__ int inv[kRMax];
  __shared__ int chunk[kRMax / 32][kE];
  __shared__ int cnt[kE];
  __shared__ int off[kE + 1];
  __shared__ alignas(128) cute::TmaDescriptor sdesc[2];
  int const tid = threadIdx.x;
  int const lane = tid & 31, warp = tid >> 5;
  int const R = a.M * 8;
  int const nch = (R + 31) / 32;
  for (int r = tid; r < kRMax; r += blockDim.x) {
    int e = -1;
    if (r < R) {
      e = a.ids[r] - a.local_start;
      if (e < 0 || e >= kE) e = -1;
    }
    e_of[r] = e;
  }
  for (int i = tid; i < (kRMax / 32) * kE; i += blockDim.x) (&chunk[0][0])[i] = 0;
  __syncthreads();
  for (int c = warp; c < nch; c += (blockDim.x >> 5)) {
    int const r = c * 32 + lane;
    int const e = e_of[r];
    unsigned const peers = __match_any_sync(0xffffffffu, e);
    int const rk = __popc(peers & ((1u << lane) - 1u));
    if (e >= 0 && (__ffs(peers) - 1) == lane) chunk[c][e] = __popc(peers);
    pos_s[r] = rk;
  }
  __syncthreads();
  if (tid < kE) {
    int run = 0;
    for (int c = 0; c < nch; ++c) {
      int t = chunk[c][tid];
      chunk[c][tid] = run;
      run += t;
    }
    cnt[tid] = run;
  }
  __syncthreads();
  if (warp == 0) {
    int v = cnt[lane];
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    off[lane] = incl - v;
    if (lane == 31) off[kE] = incl;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    int const e = e_of[r];
    if (e >= 0) {
      int const p = off[e] + chunk[r >> 5][e] + pos_s[r];
      pos_s[r] = p;
      inv[p] = r;
    } else {
      pos_s[r] = -1;
    }
  }
  __syncthreads();
  int const total = off[kE];
  int const H = a.H, I = a.I;
  if (blockIdx.x == 0) {
    for (int r = tid; r < R; r += blockDim.x) a.pos[r] = pos_s[r];
    for (int p = tid; p < total; p += blockDim.x) a.rowtok[p] = inv[p] >> 3;
    if (tid < kE) {
      int e = tid, c = cnt[e], o = off[e];
      a.meta[e] = c;
      a.meta[kE + e] = o;
      a.ps1[3 * e + 0] = 2 * I;
      a.ps1[3 * e + 1] = c;
      a.ps1[3 * e + 2] = H;
      a.ps2[3 * e + 0] = H;
      a.ps2[3 * e + 1] = c;
      a.ps2[3 * e + 2] = I;
      a.px1[e] = a.x1_base + int64_t(o) * H * 2;
      a.pd1[e] = a.h1_base + int64_t(o) * 2 * I * 2;
      a.px2[e] = a.a2_base + int64_t(o) * I * 2;
      a.pd2[e] = a.y_base + int64_t(o) * H * 2;
    }
    if (tid == 0) {
      a.meta[2 * kE] = total;
      a.meta[3 * kE] = total;
    }
  }
  int const b = blockIdx.x;
  if (b < kE) {
    if (b == 0) build_desc_A(mp1, uint32_t(2 * I), uint32_t(H), sdesc[0], a.dA1);
    if (cnt[b] > 0)
      build_desc_B(mp1, reinterpret_cast<void const*>(a.x1_base + int64_t(off[b]) * H * 2), uint32_t(cnt[b]),
                   uint32_t(H), int64_t(H), sdesc[1], a.dB1 + b);
    map_group<TM1, TN1, CM1>(b, cnt, 2 * I, a.swl1, a.gx1, a.gy1, a.wt1, kE);
  } else if (b < 2 * kE) {
    int const g = b - kE;
    if (g == 0) build_desc_A(mp2, uint32_t(H), uint32_t(I), sdesc[0], a.dA2);
    if (cnt[g] > 0)
      build_desc_B(mp2, reinterpret_cast<void const*>(a.a2_base + int64_t(off[g]) * I * 2), uint32_t(cnt[g]),
                   uint32_t(I), int64_t(I), sdesc[1], a.dB2 + g);
    map_group<TM2, TN2, CM2>(g, cnt, H, a.swl2, a.gx2, a.gy2, a.wt2, kE);
  }
  // gather x rows (bf16, H elements) into expert-contiguous X1
  for (int p = b; p < total; p += gridDim.x) {
    int const t = inv[p] >> 3;
    uint2 const* src = reinterpret_cast<uint2 const*>(a.x + int64_t(t) * H);
    uint2* dst = reinterpret_cast<uint2*>(a.X1 + int64_t(p) * H);
    for (int i = tid; i < H / 4; i += blockDim.x) dst[i] = src[i];
  }
}

template <class G>
struct GemmSetup {
  typename G::Gemm gemm;
  WorkspaceParts ws;
  int swl;
};

template <class G>
void setup_gemm(GemmSetup<G>& S, GemmIO const& io, cudaStream_t stream, int sm_count) {
  using Gemm = typename G::Gemm;
  using GemmKernel = typename G::GemmKernel;
  using Mainloop = typename G::Mainloop;
  using StrideD = typename GemmKernel::InternalStrideD;
  using ElementD = cutlass::bfloat16_t;
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion_args;
  fusion_args.alpha = 0.f;
  fusion_args.beta = 0.f;
  fusion_args.alpha_ptr = io.alpha;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 1};
  fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  using PS = typename G::ProblemShape;
  args = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {io.groups, reinterpret_cast<typename PS::UnderlyingProblemShape*>(io.problem_shapes), nullptr},
      {reinterpret_cast<cutlass::float_e2m1_t const**>(io.ptr_w),
       reinterpret_cast<typename Mainloop::StrideA>(io.stride_w),
       reinterpret_cast<cutlass::bfloat16_t const**>(io.ptr_x),
       reinterpret_cast<typename Mainloop::StrideB>(io.stride_x),
       reinterpret_cast<cutlass::float_e4m3_t const**>(io.ptr_s), nullptr, 16},
      {fusion_args, nullptr, nullptr, reinterpret_cast<ElementD**>(io.ptr_d),
       reinterpret_cast<StrideD*>(io.stride_d)},
      hw};
  args.scheduler.max_swizzle_size = kMaxSwizzle;
  args.scheduler.raster_order =
      cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions::AlongM;
  S.ws = partition_ws<TM, TN, CM, 1>(io.sched_ws, io.sched_ws_size, io.groups, io.total_tokens,
                                      io.channels, sm_count);
  args.scheduler.precomputed_work_tiles = S.ws.work_tiles;
  args.mainloop.ptr_A_prebuilt_tma_desc = S.ws.desc_A;
  args.mainloop.ptr_B_prebuilt_tma_descs = S.ws.desc_B;
  size_t need = S.gemm.get_workspace_size(args);
  TORCH_CHECK(need <= io.gemm_ws_size, "gemm workspace too small ", need);
  auto st = S.gemm.can_implement(args);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm cannot implement");
  st = S.gemm.initialize(args, io.gemm_ws, stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm init failed");
  uint64_t const mwt = max_work_tiles<TM, TN, CM, 1>(io.groups, io.total_tokens, io.channels);
  S.swl = log_swizzle_size(mwt, 1, kMaxSwizzle);
}

// TRT-LLM interleave_fp4_weights_for_sm90_mixed_gemm_kernel (verbatim logic)
__global__ void interleave_fp4_kernel(uint8_t const* w, uint8_t* wi, int rows, int cols) {
  for (int block_id = blockIdx.x; block_id < rows / 2; block_id += gridDim.x) {
    for (int partition_id = threadIdx.y; partition_id < cols / 64; partition_id += blockDim.y) {
      int lane_id = threadIdx.x;
      int row_id = block_id / 8 * 16 + block_id % 8;
      int mma_id = lane_id / 4;
      int dst_row_id = row_id + (mma_id % 2) * 8;
      int interleaved_lane_id = lane_id / 8 * 16 + (lane_id % 4) * 4;
      int col_id = partition_id * 32 + mma_id * 8 + lane_id % 4;
      int dst_col_id = partition_id * 32 + interleaved_lane_id;
      int first = row_id * cols / 2 + col_id;
      int second = (row_id + 8) * cols / 2 + col_id;
      uint32_t raw = 0;
      uint8_t* r8 = reinterpret_cast<uint8_t*>(&raw);
      r8[0] = w[first];
      r8[1] = w[second];
      r8[2] = w[first + 4];
      r8[3] = w[second + 4];
      uint32_t o = 0;
      o |= (raw & 0x00000080u) << 24;
      o |= (raw & 0x00000070u) << 18;
      o |= (raw & 0x00000008u) << 12;
      o |= (raw & 0x00000007u) << 6;
      o |= (raw & 0x00008000u) << 13;
      o |= (raw & 0x00007000u) << 7;
      o |= (raw & 0x00000800u) << 1;
      o |= (raw & 0x00000700u) >> 5;
      o |= (raw & 0x00800000u) << 2;
      o |= (raw & 0x00700000u) >> 4;
      o |= (raw & 0x00080000u) >> 10;
      o |= (raw & 0x00070000u) >> 16;
      o |= (raw & 0x80000000u) >> 1;
      o |= (raw & 0x10000000u) << 1;
      o |= (raw & 0x60000000u) >> 3;
      o |= (raw & 0x08000000u) >> 13;
      o |= (raw & 0x01000000u) >> 11;
      o |= (raw & 0x06000000u) >> 15;
      int dst = dst_row_id * cols / 2 + dst_col_id;
      uint8_t* o8 = reinterpret_cast<uint8_t*>(&o);
      wi[dst] = o8[0];
      wi[dst + 1] = o8[1];
      wi[dst + 2] = o8[2];
      wi[dst + 3] = o8[3];
    }
  }
}

}  // namespace w10

// ------------------------------------------------------------------ bindings
// config ids: 16 -> 128x16x256, 32 -> 128x32x256, 216/232 -> same with a 2x1 cluster
// (activation multicast), 64 -> 128x64x256, 1128 -> 128x16x128, 1512 -> 128x16x512.
#ifndef W10_CFG_MASK
#define W10_CFG_MASK 3
#endif
using G16 = w10::Nv4Gemm<128, 16, 256, 1>;
using G32 = w10::Nv4Gemm<128, 32, 256, 1>;
using G16c2 = w10::Nv4Gemm<128, 16, 256, 2>;
using G32c2 = w10::Nv4Gemm<128, 32, 256, 2>;
using G64 = w10::Nv4Gemm<128, 64, 256, 1>;
using G16k128 = w10::Nv4Gemm<128, 16, 128, 1>;
using G16k512 = w10::Nv4Gemm<128, 16, 512, 1>;

template <class F>
bool with_cfg(int64_t cfg, F&& f) {
  if constexpr ((W10_CFG_MASK & 1) != 0) { if (cfg == 16) { f.template operator()<G16>(); return true; } }
  if constexpr ((W10_CFG_MASK & 2) != 0) { if (cfg == 32) { f.template operator()<G32>(); return true; } }
  if constexpr ((W10_CFG_MASK & 4) != 0) { if (cfg == 216) { f.template operator()<G16c2>(); return true; } }
  if constexpr ((W10_CFG_MASK & 8) != 0) { if (cfg == 232) { f.template operator()<G32c2>(); return true; } }
  if constexpr ((W10_CFG_MASK & 16) != 0) { if (cfg == 64) { f.template operator()<G64>(); return true; } }
  if constexpr ((W10_CFG_MASK & 32) != 0) { if (cfg == 1128) { f.template operator()<G16k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 64) != 0) { if (cfg == 1512) { f.template operator()<G16k512>(); return true; } }
  TORCH_CHECK(false, "nv4: config not compiled: ", cfg);
  return false;
}

static int g_sm_count = 0;
static int sm_count() {
  if (g_sm_count == 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_sm_count, cudaDevAttrMultiProcessorCount, dev);
  }
  return g_sm_count;
}

void interleave_fp4(torch::Tensor w, torch::Tensor wi) {
  TORCH_CHECK(w.dim() == 3 && w.dtype() == torch::kUInt8 && w.is_contiguous());
  int E = w.size(0), rows = w.size(1), cols = w.size(2) * 2;
  auto stream = at::cuda::getCurrentCUDAStream();
  for (int e = 0; e < E; ++e) {
    w10::interleave_fp4_kernel<<<1024, dim3(16, 32), 0, stream>>>(
        w.data_ptr<uint8_t>() + int64_t(e) * rows * cols / 2,
        wi.data_ptr<uint8_t>() + int64_t(e) * rows * cols / 2, rows, cols);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t sched_ws_size(int64_t cfg, int64_t total_tokens, int64_t channels, int64_t groups) {
  int64_t r = 0;
  with_cfg(cfg, [&]<class G>() { r = (int64_t)w10::sched_ws_bytes<G>(total_tokens, channels, sm_count(), (int)groups); });
  return r;
}

std::vector<int64_t> info(int64_t cfg) {
  std::vector<int64_t> r;
  with_cfg(cfg, [&]<class G>() {
    r = {G::kStages, (int64_t)sizeof(typename G::GemmKernel::SharedStorage), G::kStageBytes,
         (int64_t)sizeof(typename G::StrideD)};
  });
  return r;
}

void route(torch::Tensor ids, int64_t local_start, torch::Tensor pos, torch::Tensor rowtok,
           torch::Tensor meta, torch::Tensor ps1, torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1,
           torch::Tensor px2, torch::Tensor pd2, torch::Tensor X1, torch::Tensor H1, torch::Tensor A2,
           torch::Tensor Y, int64_t H, int64_t I, int64_t SK1, int64_t SK2, int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = ids.size(0);
  w10::route_kernel<<<1, 1024, 0, stream>>>(
      ids.data_ptr<int>(), M, (int)local_start, pos.data_ptr<int>(), rowtok.data_ptr<int>(),
      meta.data_ptr<int>(), ps1.data_ptr<int>(), ps2.data_ptr<int>(), px1.data_ptr<int64_t>(),
      pd1.data_ptr<int64_t>(), px2.data_ptr<int64_t>(), pd2.data_ptr<int64_t>(),
      (int64_t)X1.data_ptr(), (int64_t)H1.data_ptr(), (int64_t)A2.data_ptr(), (int64_t)Y.data_ptr(),
      (int)H, (int)I, (int)SK1, (int)SK2, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather(torch::Tensor x, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor X1, int64_t max_rows) {
  auto stream = at::cuda::getCurrentCUDAStream();
  w10::gather_kernel<<<(int)max_rows, 256, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()), rowtok.data_ptr<int>(), meta.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()), (int)x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void act(torch::Tensor H1, torch::Tensor meta, torch::Tensor A2, int64_t max_rows, int64_t I, int64_t SK1,
         int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  w10::act_kernel<<<(int)max_rows, 512, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()), meta.data_ptr<int>(),
      reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()), (int)I, (int)SK1, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void finalize(torch::Tensor Y, torch::Tensor pos, torch::Tensor tw, torch::Tensor w1p, torch::Tensor out,
              double eps, int64_t SK2, int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = out.size(0), H = out.size(1);
  TORCH_CHECK(H == 4096);
  w10::finalize_kernel<<<M, 512, 0, stream>>>(
      reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(),
      w1p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, (float)eps, (int)SK2,
      (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nv4_gemm(int64_t cfg, torch::Tensor problem_shapes, torch::Tensor ptr_w, torch::Tensor stride_w,
          torch::Tensor ptr_x, torch::Tensor stride_x, torch::Tensor ptr_s, torch::Tensor ptr_d,
          torch::Tensor stride_d, torch::Tensor alpha, torch::Tensor sched_ws, torch::Tensor gemm_ws,
          int64_t total_tokens, int64_t channels, int64_t groups) {
  w10::GemmIO io;
  io.problem_shapes = problem_shapes.data_ptr();
  io.ptr_w = ptr_w.data_ptr();
  io.stride_w = stride_w.data_ptr();
  io.ptr_x = ptr_x.data_ptr();
  io.stride_x = stride_x.data_ptr();
  io.ptr_s = ptr_s.data_ptr();
  io.ptr_d = ptr_d.data_ptr();
  io.stride_d = stride_d.data_ptr();
  io.alpha = alpha.data_ptr<float>();
  io.sched_ws = reinterpret_cast<uint8_t*>(sched_ws.data_ptr());
  io.sched_ws_size = sched_ws.numel();
  io.gemm_ws = reinterpret_cast<uint8_t*>(gemm_ws.data_ptr());
  io.gemm_ws_size = gemm_ws.numel();
  io.total_tokens = total_tokens;
  io.channels = channels;
  io.groups = (int)groups;
  auto stream = at::cuda::getCurrentCUDAStream();
  with_cfg(cfg, [&]<class G>() { w10::run_gemm<G>(io, stream, sm_count()); });
}


// fused-prologue forward: pro_kernel -> G1 -> act -> G2 -> finalize (5 launches)
void nv4_forward(int64_t cfg, torch::Tensor ids, torch::Tensor x, torch::Tensor tw, torch::Tensor out,
                 torch::Tensor pos, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor ps1,
                 torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1, torch::Tensor px2, torch::Tensor pd2,
                 torch::Tensor X1, torch::Tensor H1, torch::Tensor A2, torch::Tensor Y,
                 torch::Tensor pw1, torch::Tensor sw1, torch::Tensor sx1, torch::Tensor pss1, torch::Tensor sd1,
                 torch::Tensor alpha1, torch::Tensor sws1,
                 torch::Tensor pw2, torch::Tensor sw2, torch::Tensor sx2, torch::Tensor pss2, torch::Tensor sd2,
                 torch::Tensor alpha2, torch::Tensor sws2, torch::Tensor gws1, torch::Tensor gws2,
                 torch::Tensor w1p, int64_t RB) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int const M = ids.size(0);
  TORCH_CHECK(M * 8 <= w10::kRMax, "nv4_forward: M too large");
  int const H = x.size(1), I = A2.size(1);
  int const R = M * 8;
  auto mkio = [&](torch::Tensor ps, torch::Tensor pw, torch::Tensor sw, torch::Tensor px, torch::Tensor sx,
                  torch::Tensor pss, torch::Tensor pd, torch::Tensor sd, torch::Tensor al, torch::Tensor sws,
                  torch::Tensor gws, int64_t ch) {
    w10::GemmIO io;
    io.problem_shapes = ps.data_ptr();
    io.ptr_w = pw.data_ptr();
    io.stride_w = sw.data_ptr();
    io.ptr_x = px.data_ptr();
    io.stride_x = sx.data_ptr();
    io.ptr_s = pss.data_ptr();
    io.ptr_d = pd.data_ptr();
    io.stride_d = sd.data_ptr();
    io.alpha = al.data_ptr<float>();
    io.sched_ws = reinterpret_cast<uint8_t*>(sws.data_ptr());
    io.sched_ws_size = sws.numel();
    io.gemm_ws = reinterpret_cast<uint8_t*>(gws.data_ptr());
    io.gemm_ws_size = gws.numel();
    io.total_tokens = R;
    io.channels = ch;
    io.groups = w10::kE;
    return io;
  };
  w10::GemmIO io1 = mkio(ps1, pw1, sw1, px1, sx1, pss1, pd1, sd1, alpha1, sws1, gws1, 2 * I);
  w10::GemmIO io2 = mkio(ps2, pw2, sw2, px2, sx2, pss2, pd2, sd2, alpha2, sws2, gws2, H);
  with_cfg(cfg, [&]<class G>() {
    constexpr int TM = cute::size<0>(typename G::TileShape{});
    constexpr int TN = cute::size<1>(typename G::TileShape{});
    constexpr int CM = cute::size<0>(typename G::ClusterShape{});
    w10::GemmSetup<G> S1, S2;
    w10::setup_gemm<G>(S1, io1, stream, sm_count());
    w10::setup_gemm<G>(S2, io2, stream, sm_count());
    w10::ProArgs a;
    a.ids = ids.data_ptr<int>();
    a.M = M;
    a.local_start = 0;
    a.x = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    a.X1 = reinterpret_cast<__nv_bfloat16*>(X1.data_ptr());
    a.H = H;
    a.I = I;
    a.pos = pos.data_ptr<int>();
    a.rowtok = rowtok.data_ptr<int>();
    a.meta = meta.data_ptr<int>();
    a.ps1 = ps1.data_ptr<int>();
    a.ps2 = ps2.data_ptr<int>();
    a.px1 = px1.data_ptr<int64_t>();
    a.pd1 = pd1.data_ptr<int64_t>();
    a.px2 = px2.data_ptr<int64_t>();
    a.pd2 = pd2.data_ptr<int64_t>();
    a.x1_base = (int64_t)X1.data_ptr();
    a.h1_base = (int64_t)H1.data_ptr();
    a.a2_base = (int64_t)A2.data_ptr();
    a.y_base = (int64_t)Y.data_ptr();
    a.wt1 = S1.ws.work_tiles;
    a.dA1 = S1.ws.desc_A;
    a.dB1 = S1.ws.desc_B;
    a.swl1 = S1.swl;
    a.gx1 = S1.ws.grid.x;
    a.gy1 = S1.ws.grid.y;
    a.wt2 = S2.ws.work_tiles;
    a.dA2 = S2.ws.desc_A;
    a.dB2 = S2.ws.desc_B;
    a.swl2 = S2.swl;
    a.gx2 = S2.ws.grid.x;
    a.gy2 = S2.ws.grid.y;
    int nb = R > 2 * w10::kE ? R : 2 * w10::kE;
    if (nb > 264) nb = 264;
    using MP = typename G::Mainloop::Params;
    w10::pro_kernel<TM, TN, CM, TM, TN, CM, MP, MP><<<nb, 512, 0, stream>>>(a, S1.gemm.params().mainloop,
                                                                             S2.gemm.params().mainloop);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(S1.gemm.run(stream) == cutlass::Status::kSuccess, "nv4 gemm1 run failed");
    w10::act_kernel<<<R, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()), I, 1, (int)RB);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(S2.gemm.run(stream) == cutlass::Status::kSuccess, "nv4 gemm2 run failed");
    w10::finalize_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(),
        w1p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, 1e-8f, 1, (int)RB);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

'''
_NV4_DECL = r'''
void interleave_fp4(torch::Tensor w, torch::Tensor wi);
int64_t sched_ws_size(int64_t cfg, int64_t total_tokens, int64_t channels, int64_t groups);
std::vector<int64_t> info(int64_t cfg);
void route(torch::Tensor ids, int64_t local_start, torch::Tensor pos, torch::Tensor rowtok,
           torch::Tensor meta, torch::Tensor ps1, torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1,
           torch::Tensor px2, torch::Tensor pd2, torch::Tensor X1, torch::Tensor H1, torch::Tensor A2,
           torch::Tensor Y, int64_t H, int64_t I, int64_t SK1, int64_t SK2, int64_t R);
void gather(torch::Tensor x, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor X1, int64_t max_rows);
void act(torch::Tensor H1, torch::Tensor meta, torch::Tensor A2, int64_t max_rows, int64_t I, int64_t SK1,
         int64_t R);
void finalize(torch::Tensor Y, torch::Tensor pos, torch::Tensor tw, torch::Tensor w1p, torch::Tensor out,
              double eps, int64_t SK2, int64_t R);
void nv4_gemm(int64_t cfg, torch::Tensor problem_shapes, torch::Tensor ptr_w, torch::Tensor stride_w,
              torch::Tensor ptr_x, torch::Tensor stride_x, torch::Tensor ptr_s, torch::Tensor ptr_d,
              torch::Tensor stride_d, torch::Tensor alpha, torch::Tensor sched_ws, torch::Tensor gemm_ws,
              int64_t total_tokens, int64_t channels, int64_t groups);
void nv4_forward(int64_t cfg, torch::Tensor ids, torch::Tensor x, torch::Tensor tw, torch::Tensor out,
                 torch::Tensor pos, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor ps1,
                 torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1, torch::Tensor px2, torch::Tensor pd2,
                 torch::Tensor X1, torch::Tensor H1, torch::Tensor A2, torch::Tensor Y,
                 torch::Tensor pw1, torch::Tensor sw1, torch::Tensor sx1, torch::Tensor pss1, torch::Tensor sd1,
                 torch::Tensor alpha1, torch::Tensor sws1,
                 torch::Tensor pw2, torch::Tensor sw2, torch::Tensor sx2, torch::Tensor pss2, torch::Tensor sd2,
                 torch::Tensor alpha2, torch::Tensor sws2, torch::Tensor gws1, torch::Tensor gws2,
                 torch::Tensor w1p, int64_t RB);
'''
_NV4_EXT = None
_NV4_MIN = 8
_NV4_T16_MAX = 32
_NV4_MAX = 100000
_NV4_MAX_M = 1024   # rd9c: bf16 nv4 grouped GEMM up to this bs (ep8); Marlin above
_NV4_SKIP = ''
_NV4_FUSED = 1


def _nv4_skip(M):
    for rg in [r for r in _NV4_SKIP.split(",") if r]:
        lo, hi = (int(v) for v in rg.split("-"))
        if lo <= M <= hi:
            return True
    return False


def _nv4_ext():
    global _NV4_EXT
    if _NV4_EXT is None:
        import importlib.util
        from torch.utils.cpp_extension import load_inline
        fi = importlib.util.find_spec("flashinfer").submodule_search_locations[0] + "/data"
        _NV4_EXT = load_inline(
            name="nv4_ags6",
            cpp_sources=_NV4_DECL,
            cuda_sources=_NV4_SRC,
            functions=["interleave_fp4", "sched_ws_size", "info", "route", "gather", "act",
                       "finalize", "nv4_gemm", "nv4_forward"],
            extra_include_paths=[fi + "/cutlass/include", fi + "/cutlass/tools/util/include",
                                 fi + "/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG",
                               "-gencode=arch=compute_90a,code=sm_90a", "-DW10_PIPE=0",
                               "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                               "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
            extra_cflags=["-O3", "-std=c++20"],
            verbose=False,
        )
    return _NV4_EXT


def _nv4_fold_scales(sf):
    e, rows, kg = sf.shape
    return (sf.reshape(e, rows // 64, 2, 32, kg // 8, 8).permute(0, 1, 4, 3, 2, 5).contiguous()
            .reshape(e, rows // 64, kg // 8, 32, 16))


class _Nv4State:
    """Persistent NVFP4-family state for local experts [0, 32), H = I = 4096."""

    def __init__(self, weights, max_m=256):
        ext = _nv4_ext()
        dev = weights["w13"].device
        E, H, I = 32, 4096, 4096
        u8, i64 = torch.uint8, torch.int64
        w13 = weights["w13"][:E].contiguous()
        w2 = weights["w2"][:E].contiguous()
        self.w13 = torch.empty_like(w13)
        self.w2 = torch.empty_like(w2)
        ext.interleave_fp4(w13, self.w13)
        ext.interleave_fp4(w2, self.w2)
        s13 = weights["w13_sf"][:E].contiguous().view(u8)
        s2 = weights["w2_sf"][:E].contiguous().view(u8)
        self.ok = True
        for s in (s13, s2):   # PRMT+IMAD multiplier needs sign 0 and a non-subnormal exponent
            if not bool((s < 0x80).all()) or not bool((((s & 0x78) != 0) | (s == 0)).all()):
                self.ok = False
        self.s13 = _nv4_fold_scales(s13)
        self.s2 = _nv4_fold_scales(s2)
        self.alpha1 = (weights["w13_gs"][:E].float() * 128.0).contiguous()
        self.alpha2 = (weights["w2_gs"][:E].float() * 128.0).contiguous()
        self.pw1 = torch.tensor([self.w13.data_ptr() + e * 2 * I * H // 2 for e in range(E)], dtype=i64, device=dev)
        self.pw2 = torch.tensor([self.w2.data_ptr() + e * H * I // 2 for e in range(E)], dtype=i64, device=dev)
        self.ps1 = torch.tensor([self.s13.data_ptr() + e * 2 * I * H // 16 for e in range(E)], dtype=i64, device=dev)
        self.ps2 = torch.tensor([self.s2.data_ptr() + e * H * I // 16 for e in range(E)], dtype=i64, device=dev)
        self.sw1 = torch.full((E,), H, dtype=i64, device=dev)
        self.sx1 = torch.full((E,), H, dtype=i64, device=dev)
        self.sd1 = torch.full((E,), 2 * I, dtype=i64, device=dev)
        self.sw2 = torch.full((E,), I, dtype=i64, device=dev)
        self.sx2 = torch.full((E,), I, dtype=i64, device=dev)
        self.sd2 = torch.full((E,), H, dtype=i64, device=dev)
        R = max_m * 8
        bf = torch.bfloat16
        self.X1 = torch.empty((R, H), dtype=bf, device=dev)
        self.H1 = torch.empty((R, 2 * I), dtype=bf, device=dev)
        self.A2 = torch.empty((R, I), dtype=bf, device=dev)
        self.Y = torch.empty((R, H), dtype=bf, device=dev)
        self.pos = torch.empty((R,), dtype=torch.int32, device=dev)
        self.rowtok = torch.empty((R,), dtype=torch.int32, device=dev)
        self.meta = torch.zeros((128,), dtype=torch.int32, device=dev)
        self.pshape1 = torch.zeros((E * 3,), dtype=torch.int32, device=dev)
        self.pshape2 = torch.zeros((E * 3,), dtype=torch.int32, device=dev)
        self.px1 = torch.zeros((E,), dtype=i64, device=dev)
        self.pd1 = torch.zeros((E,), dtype=i64, device=dev)
        self.px2 = torch.zeros((E,), dtype=i64, device=dev)
        self.pd2 = torch.zeros((E,), dtype=i64, device=dev)
        ws = 0
        for cfg in (16, 32):
            for ch in (2 * I, H):
                ws = max(ws, int(ext.sched_ws_size(cfg, R, ch, E)))
        self.sws1 = torch.empty((ws,), dtype=u8, device=dev)
        self.sws2 = torch.empty((ws,), dtype=u8, device=dev)
        self.gws = torch.empty((1 << 20,), dtype=u8, device=dev)
        self.gws2 = torch.empty((1 << 20,), dtype=u8, device=dev)
        self.w1p = (weights["post_norm_w"].float() + 1.0).contiguous()
        self.max_m = max_m
        # warm both configs once (cudaFuncSetAttribute etc. outside any graph capture)
        for m, cfg in ((16, 16), (64, 32)):
            x = torch.zeros((m, H), dtype=bf, device=dev)
            ids = (torch.arange(m * 8, device=dev, dtype=torch.int32) % E).view(m, 8)
            tw = torch.full((m, 8), 0.125, dtype=torch.float32, device=dev)
            self.run(x, ids, tw, cfg)
        torch.cuda.synchronize()

    def run(self, x, ids, tw, cfg):
        ext = _nv4_ext()
        M = x.shape[0]
        if _NV4_FUSED and M * 8 <= 2048:
            out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
            ext.nv4_forward(cfg, ids, x, tw, out, self.pos, self.rowtok, self.meta, self.pshape1,
                            self.pshape2, self.px1, self.pd1, self.px2, self.pd2, self.X1, self.H1,
                            self.A2, self.Y, self.pw1, self.sw1, self.sx1, self.ps1, self.sd1,
                            self.alpha1, self.sws1, self.pw2, self.sw2, self.sx2, self.ps2, self.sd2,
                            self.alpha2, self.sws2, self.gws, self.gws2, self.w1p, self.max_m * 8)
            return out
        H, I = 4096, 4096
        R = M * 8
        out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
        RB = self.max_m * 8
        ext.route(ids, 0, self.pos, self.rowtok, self.meta, self.pshape1, self.pshape2, self.px1,
                  self.pd1, self.px2, self.pd2, self.X1, self.H1, self.A2, self.Y, H, I, 1, 1, RB)
        ext.gather(x, self.rowtok, self.meta, self.X1, R)
        ext.nv4_gemm(cfg, self.pshape1, self.pw1, self.sw1, self.px1, self.sx1, self.ps1, self.pd1,
                     self.sd1, self.alpha1, self.sws1, self.gws, R, 2 * I, 32)
        ext.act(self.H1, self.meta, self.A2, R, I, 1, RB)
        ext.nv4_gemm(cfg, self.pshape2, self.pw2, self.sw2, self.px2, self.sx2, self.ps2, self.pd2,
                     self.sd2, self.alpha2, self.sws2, self.gws, R, H, 32)
        ext.finalize(self.Y, self.pos, tw, self.w1p, out, 1e-8, 1, RB)
        return out


def _nv4_path(x, ids, tw, M, weights):
    st = weights["nv4"]
    cfg = 16 if M <= _NV4_T16_MAX else 32
    return st.run(x, ids, tw, cfg)


def _s4_prepare(weights):
    w = dict(weights)
    if (weights["w13"].shape[-1] == 2048 and weights["w2"].shape[-1] == 2048
            and weights["w13"].shape[1] == 8192 and weights["w13"].shape[0] >= 32):
        st = _Nv4State(weights, max_m=_NV4_MAX_M)
        if st.ok:
            w["nv4"] = st
    w.update(_marlin_prepare(weights))
    if weights["w13"].shape[-1] == 2048 and weights["w2"].shape[-1] == 2048 and \
            weights["w13"].shape[1] == 8192 and weights["w2"].shape[1] == 4096:
        w.update(rd_prepare(weights, sorted({c["MT"] for c in _RD_CFG} | {1, 2}), bf=_RD_CFG[0]["BF"]))
        hw5b_alloc(w, weights["w13"].device)
        w["rw3_flag"] = torch.zeros(4, dtype=torch.int32, device=weights["w13"].device)
        w["rw3_desc"] = torch.zeros(1024 * 12, dtype=torch.int64, device=weights["w13"].device)
        w["rw3_pool"] = torch.zeros(4, dtype=torch.int32, device=weights["w13"].device)
        w["rw3_hflag"] = torch.zeros(4, dtype=torch.int32, device=weights["w13"].device)
    return w










def _s4_kernel_fn(data, weights):
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"]
    tw = data["topk_weights"]
    M = x.shape[0]
    H = cfg["d_hidden"]
    I = cfg["d_expert"]
    ls = cfg["local_start"]
    EL = cfg["local_count"]
    TK = cfg["top_k"]
    if _rd_ok(M, H, I, EL, TK) and "rd_meta" in weights:
        if ids.dtype != torch.int32:
            ids = ids.int()
        if tw.dtype != torch.float32:
            tw = tw.float()
        return _rd_path(x.contiguous(), ids.contiguous(), tw.contiguous(), ls, EL, TK, weights)
    if (_NV4_MIN <= M <= _NV4_MAX_M and H == 4096 and I == 4096 and TK == 8 and ls == 0 and EL == 32
            and "nv4" in weights and M <= weights["nv4"].max_m):
        if ids.dtype != torch.int32:
            ids = ids.int()
        if tw.dtype != torch.float32:
            tw = tw.float()
        return _nv4_path(x.contiguous(), ids.contiguous(), tw.contiguous(), M, weights)
    return _marlin_fn(data, weights)


"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel plus two tiny ones.

route_kernel builds the per-expert token lists on device; moe_main streams each touched expert's
prepacked NVFP4 weights once (GEMM1 + SwiGLU, then GEMM2 + scaled output + sum of squares for the
post-expert RMSNorm); final_kernel applies the norm and the routing weights and sums per token.
Weights are only repacked (bit/byte permutations), never requantized.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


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
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


CUDA_SRC = r'''
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0  // skinny dequant: one scale build per row pair, HMUL2 half broadcasts (MID: +0.8% at bs16 with
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0  // fat dequant (WGALU scales): HMUL2 half broadcasts instead of byte_perm duplicates
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#endif
#ifndef OKC_DPRED
#define OKC_DPRED 1  // [moe-deep] vjeux kernel: result-unused atomicAdd as explicit red (REDG, no response wait)
#endif
#if OKC_DPRED
__device__ __forceinline__ void dp_red_f32(float* a, float v) {
  asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(__cvta_generic_to_global(a)), "f"(v) : "memory");
}
__device__ __forceinline__ void dp_red_s32(int* a, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(__cvta_generic_to_global(a)), "r"(v) : "memory");
}
#define DP_ADDF(a, v) dp_red_f32((a), (v))
#define DP_ADDI(a, v) dp_red_s32((a), (v))
#else
#define DP_ADDF(a, v) atomicAdd((a), (v))
#define DP_ADDI(a, v) atomicAdd((a), (v))
#endif
#ifndef OKC_DPCF
#define OKC_DPCF 1  // [moe-deep] WGS FINSS final pass in rolled loops (REGFIN's arithmetic, bit-identical)
#endif
#ifndef OKC_WGSREGFIN
#define OKC_WGSREGFIN 0  // WGS: cache ybuf float4 pairs in registers across CTA_SYNC in OKC_WGSFINSS
#endif
#ifndef OKC_WGSPAIR
#define OKC_WGSPAIR 0  // WGS: interleave 256-row units of paired jobs (same hot expert) with L2 evict_last on pass 1
#endif
#ifndef OKC_EARLYA
#define OKC_EARLYA 0
#endif
#ifndef OKC_XM1
#define OKC_XM1 0
#endif
#ifndef OKC_FASTDA
#define OKC_FASTDA 0
#endif
#ifndef OKC_GBREL
#define OKC_GBREL 0
#endif
#ifndef OKC_WSBOPT
#define OKC_WSBOPT 0  // WS: prefetch normw/gsB before mbar_wait, accumulate sq per job in registers, early doneA
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1  // WGS: x descriptor / code pointer from a per-segment slot-0 base + slot offset
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1  // WGS: scale layout [j][h] (template_v34 _wgs_copy) and one scale build per k16 step
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0  // dev: check the launch and synchronize after it (reports smem size and the CUDA error)
#endif
#ifndef OKC_KPERM3
#define OKC_KPERM3 1  // [lane2] KPERM3 (alygg77): K permuted inside every 256-K WGS stage; must match the prepared WGS copies (Python KPERM3)
#endif
#ifndef OKC_L2NOFENCE
#define OKC_L2NOFENCE 0  // [lane2] alygg77 NOFENCE: no fence.acq_rel.gpu before the split-unit read-back
#endif
#ifndef OKC_WGSPDLFIN
#define OKC_WGSPDLFIN 0
#endif
#ifndef OKC_WGS_SETREG
#define OKC_WGS_SETREG 0
#endif
#ifndef OKC_WGS_GS4_LO
#define OKC_WGS_GS4_LO 0
#endif
#ifndef OKC_WGSNS
#define OKC_WGSNS 3
#endif
#ifndef OKC_WEFREE_LO
#define OKC_WEFREE_LO 0
#endif
#ifndef OKC_WGSYHI
#define OKC_WGSYHI 0
#endif
#ifndef OKC_TBREL
#define OKC_TBREL 0
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif
#ifndef OKC_L2PST
#define OKC_L2PST 0  // [lane2] WGS split units: owner / contributor plain stores (needs OKC_WGSREORD 0)
#endif
#ifndef OKC_L2PST2
#define OKC_L2PST2 0  // [lane2] PST2 v2 master switch (needs OKC_L2PST)
#endif
#ifndef OKC_L2P2A
#define OKC_L2P2A 1  // [lane2] PST2 (a): split-unit contributor flags released by the helper warp
#endif
#ifndef OKC_L2P2B
#define OKC_L2P2B 1  // [lane2] PST2 (b): owner partials as weight-ring pseudo-stages
#endif
#ifndef OKC_L2P2C
#define OKC_L2P2C 1  // [lane2] PST2 (c): per-unit phase-A doneA releases by the helper warp
#endif
#ifndef OKC_L2P2P
#define OKC_L2P2P 0  // [lane2] PST2: pause both producers' copy issue while the helper fences a doneA batch
#endif
#ifndef OKC_L2P2FR
#define OKC_L2P2FR 1  // [lane2] PST2: helper batch fence = fence.release.gpu (0: fence.acq_rel.gpu)
#endif
#ifndef OKC_L2P2TL
#define OKC_L2P2TL 0  // [lane2] PST2 timeline stamps (DIAG; with OKC_DEBUG=1 and a >= 40 G int64 dbg buffer)
#endif
#if OKC_L2PST2 && !OKC_L2PST
#error "[lane2] OKC_L2PST2 extends OKC_L2PST"
#endif
#if OKC_L2PST2 && !(OKC_WGS_SETREG > 0)
#error "[lane2] OKC_L2PST2 needs the 640-thread SETREG build (its spare producer warp)"
#endif
#define L2HELPER (OKC_L2PST2 && (OKC_L2P2A || OKC_L2P2B || OKC_L2P2C))
#define L2NOFLUSH (OKC_L2PST2 && OKC_L2P2A && OKC_L2P2C)
#ifndef OKC_L2P2X
#define OKC_L2P2X 0  // [lane2] pst2c: a dummy x-ring entry per pseudo-stage, one counter for both rings
#endif
#if OKC_L2P2X && !(OKC_L2PST2 && OKC_L2P2B)
#error "[lane2] OKC_L2P2X pairs (b)'s pseudo-stages"
#endif
#if OKC_L2PST2 && OKC_L2P2B && !OKC_L2P2X
#define L2WQ(s) (((s) & 0xFFFFF) + ((s) >> 20))  // [lane2] weight-ring position: real stages + pseudo-stages
#define L2XQ(s) ((s) & 0xFFFFF)                  // [lane2] x-ring position: real stages only
#define L2PSTEP (1 << 20)
#else
#define L2WQ(s) (s)
#define L2XQ(s) (s)
#define L2PSTEP 1
#endif
#define L2EV_FLAG (1 << 29)
#define L2EV_DONEB (1 << 30)
#define L2EV_EXIT 0x7FFFFFFF
#define L2OI_PENDING (-2)
#ifndef OKC_EARLYFIN
#define OKC_EARLYFIN 0
#endif
#define EARLYFIN_ON (OKC_EARLYFIN && OKC_L2PST2 && OKC_L2P2C)
#define EFIN_M_MIN (OKC_EARLYFIN == 5 ? 192 : (OKC_EARLYFIN == 3 ? 96 : 0))
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0  // WGS: every consumer lane arrives on the empty slot (else lane 0 of each warp)
#endif
#ifndef OKC_WSX1R
#define OKC_WSX1R 0     // WS SKT=16: hold 2nd n-tile x in registers instead of x1s smem
#endif
#ifndef OKC_WGS_EARLYW
#define OKC_WGS_EARLYW 0  // WGS: 1 = wproducer starts during wgs_gather; 2 = both producers start early
#endif
#ifndef OKC_WGSFINFAST
#define OKC_WGSFINFAST 0  // WGS PDLFIN: bounded post-wait nj_b + uint4 doneAs reset in wgs_fin_k
#endif
#ifndef OKC_WGS_COST
#define OKC_WGS_COST 0    // WGS cost profile: 0 = v182x, 1 = SR112+GS4_LO (0.88x NTT<=4), 2 = +WEFREE_LO (0.84x)
#endif
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1  // SwiGLU's divide as MUFU.RCP + FMUL (no IEEE div.rn slow-path call in the epilogue)
#endif
#if OKC_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
#if OKC_WGS
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
  *a = v;
#endif
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
#if OKC_WGS
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
#else
  *a = v;
#endif
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? (OKC_WGS_SETREG ? 128 : 64) : OKC_WS ? 32 : 0);
#ifndef OKC_WSH0
#define OKC_WSH0 0  // [lane3 H0] alygg77 helper0 (Apache-2.0, 6cae49a6): logical thread = (physical + NT) % NTL in moe_fused
#endif
#if OKC_WSH0
#if OKC_WGS
#error "[lane3] OKC_WSH0 rotates warps: TINY / TINY2 (WS) builds only (WGS warpgroups must stay aligned)"
#endif
#define TIDX ((int)((threadIdx.x + NT) % NTL))
#else
#define TIDX ((int)threadIdx.x)
#endif
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#if OKC_WGS  // [moe-bound] the WGS (MAIN) builds: non-aligned barrier.sync (reached from the warp-specialised
// branches; PTX: an aligned barrier there is undefined behaviour; synccheck stops at it). Same barrier, count, order.
#define WS_JOIN() asm volatile("barrier.sync 2, %0;\n" ::"n"(NT + 64) : "memory")
#else  // TINY / TINY2 (WS): the aligned form stays (the non-aligned one cost d1 +0.88 us in the A/B)
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#endif
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
#if OKC_SKT > 8 && OKC_EPI4
#error "OKC_EPI4 assumes single-tile skinny jobs"
#endif
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8 || OKC_SKT == 16, "OKC_WS supports SKT 8 or 16");
static_assert(!OKC_WS || !SKDYN, "OKC_WS requires SKDYN == 0");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
#ifndef OKC_MMAX
#define OKC_MMAX 384
#endif
constexpr int MMAX = OKC_MMAX, EMAX = MMAX * 8, JMAX = 32 + EMAX / (OKC_SPLIT ? SK_T : FT_T) + 8;
constexpr int EMAX_FIX = EMAX > 4096 ? EMAX : 4096;
constexpr int XP_SK = HD + 8;   // skinny x row pitch (bf16)
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr int NST = 3;          // fat x stages
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  short* gpos;                           // WGS PDLFIN: [MMAX * 8] global copy of S.pos written by CTA 0
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#if OKC_XM1 == 1 || OKC_XM1 == 3
  int xm1_v[80];                       // M==1 job-interleaved unit schedule (32-bit for ULDS)
  int xm1_on;
#endif
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
#if OKC_L2PST2
  int l2oi[2];        // [lane2] PST2: per phase, owner info (helper -> weight producer)
  int l2pause;        // [lane2] PST2 (P): producers hold copy issue while the helper fences a doneA batch
#endif
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
};

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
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
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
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
#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
#if OKC_DQ7
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
#endif
#if OKC_DQIMAD
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#else
  r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}

// dequantize one 16-row x 64-K chunk word set and multiply-accumulate against b regs
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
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
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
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
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_WGS && OKC_WGSPAIR
      S.forder[fj + q] = (q + 1 < nfj || (q & 1)) ? ((q & 1) + 1) : 0;
#endif
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) {
      S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot;
#if OKC_WGS && OKC_WGSPAIR
      S.forder[sj] = 0;
#endif
    }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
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

// ---------------------------------------------------------------- skinny unit: CTA = 16 rows x full K, warps split K
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
  const int rbs = PB ? RB_B : RB_A;
  const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
  const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
  for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
  s = ldg_stream(sb);
}

// stage x rows of a skinny job into xs [nrows][XP_SK] (rows >= cnt zero-filled)
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = TIDX;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
#if OKC_PROBE
  // sensitivity probe for the precision check: keep only E4M3's 3 mantissa bits (round to nearest even)
  uint32_t b = __float_as_uint(v);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return __uint_as_float(b & 0xFFF00000u);
#else
  return v;
#endif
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
// returns per-token partial sum of squares (2 values) for this lane's two tokens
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
      if (tok0 + h < ntok) DP_ADDF(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}

// ---------------------------------------------------------------- the persistent kernel
// cost of one unit in quarter skinny-units: skinny = 4; fat (128 rows, nt n-tiles) ~ max(8, 5.5 + 2 nt) skinny units
__device__ __forceinline__ int fat_cost(int cnt) {
  int nt = (cnt + 7) >> 3;
  int c = 22 + 8 * nt;
  return c < 32 ? 32 : c;
}

struct UnitIter {
  int j, nj, njF, ubs, rbs, ul, uh;
  long long Jc, lo, hi;
  __device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
  __device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
  __device__ bool seek(const Smem& S) {
    while (j < nj && Jc < hi) {
      int c = cost(S, j), n = count(j);
      long long a = lo - Jc, b = hi - Jc;
      int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
      int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
      if (l < h) { ul = l; uh = h; return true; }
      Jc += (long long)c * n;
      ++j;
    }
    j = nj;
    return false;
  }
  // advance to the unit after (j, u); returns false at the end
  __device__ bool next(const Smem& S, int u, int& jn, int& un) {
    if (u + 1 < uh) { jn = j; un = u + 1; return true; }
    Jc += (long long)cost(S, j) * count(j);
    ++j;
    if (seek(S)) { jn = j; un = ul; return true; }
    return false;
  }
};

// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = TIDX; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
}

template <bool PB>
__device__ __forceinline__ void load_x_regs_base(const Params& p, const Smem& S, int j, int rbase, int lane, int warp,
                                                 uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const int r = rbase + g;
  if (r < cnt) {
    const __nv_bfloat16* row = PB ? (p.inter + (size_t)(st + r) * ID) : (p.x + (size_t)(S.ent[st + r] >> 3) * HD);
    const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#if OKC_FASTDA
    if constexpr (PB) {
      for (int it = 0;; ++it) {
        uint32_t bad = 0u;
#pragma unroll
        for (int c = 0; c < NCH; ++c) {
          const uint4 a = __ldcg(src + c * 8), b = __ldcg(src + c * 8 + 1);
          x[2 * c] = a; x[2 * c + 1] = b;
          bad |= __vcmpeq2(a.x, 0xFFFFFFFFu) | __vcmpeq2(a.y, 0xFFFFFFFFu)
               | __vcmpeq2(a.z, 0xFFFFFFFFu) | __vcmpeq2(a.w, 0xFFFFFFFFu)
               | __vcmpeq2(b.x, 0xFFFFFFFFu) | __vcmpeq2(b.y, 0xFFFFFFFFu)
               | __vcmpeq2(b.z, 0xFFFFFFFFu) | __vcmpeq2(b.w, 0xFFFFFFFFu);
        }
        if (bad == 0u) break;
        if (it >= 32) {
          while (ld_acquire(p.doneA + JMAX) < (int)gridDim.x) __nanosleep(32);
#pragma unroll
          for (int c = 0; c < NCH; ++c) {
            x[2 * c] = __ldcg(src + c * 8);
            x[2 * c + 1] = __ldcg(src + c * 8 + 1);
          }
          break;
        }
        __nanosleep(32);
      }
    } else
#endif
    {
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    }
  } else {
#pragma unroll
    for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
  }
}
template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  load_x_regs_base<PB>(p, S, j, 0, lane, warp, x);
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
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
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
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
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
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
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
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
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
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
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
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
        if (gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
      }
    }
#endif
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
          DP_ADDI(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { DP_ADDI(p.doneA + jj, k); S.dync[jj] = 0; }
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
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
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
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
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
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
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
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
#if !OKC_NOLOAD
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
#endif
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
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
        if (gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
  }
#if OKC_NOLOAD
  seq = seq0 + min(nU, OKC_NS);
#else
  seq = seq0 + nU;
#endif
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        DP_ADDI(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (TIDX == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#else
  for (int i = TIDX; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
#if OKC_FT_T > 8
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
#endif
#if OKC_FT_T > 32
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};

#endif

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#if OKC_WGALU
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if OKC_FTSC2
#define FMG0(r) bmul2l((r), p0)
#define FMG80(r) bmul2h((r), p0)
#define FMG1(r) bmul2l((r), p1)
#define FMG81(r) bmul2h((r), p1)
#else
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
#else
      const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
      const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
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
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
#if OKC_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
#endif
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
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
#if OKC_FATSTATIC
  int u = blockIdx.x;
  (void)ctr;
#else
  if (tid == 0) S.unit = atomicAdd(ctr, 1);
  CTA_SYNC();
  int u = S.unit;
  CTA_SYNC();
#endif
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
#else
  auto is_nat = [&](int j) { (void)j; return false; };  // wgmma needs sm90a
#endif
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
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
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
#if OKC_FATSTATIC
    const int un = u + gridDim.x;
#else
    if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
    CTA_SYNC();
    const int un = S.unit_next;
#endif
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
#endif
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
#if OKC_FT_T > 8
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
#endif
#if OKC_FT_T > 32
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
#endif
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
#if OKC_FT_T > 8
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
#endif
#if OKC_FT_T > 32
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
#endif
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) DP_ADDI(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(OKC_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (TIDX == 0) S.preissued = n > 0 ? n : 0;
#endif
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  static_assert(!OKC_XM1 || OKC_EARLYA, "OKC_XM1 requires OKC_EARLYA");
  static_assert(!OKC_FASTDA || (OKC_EARLYA && OKC_TBREL && OKC_SKT == 8), "OKC_FASTDA requires EARLYA+TBREL+SKT==8");
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if OKC_XM1
  int prev_xcnt = -1;
#endif
#if OKC_SKT > 8
  bool two = false;
#if OKC_WSX1R
  uint4 x1[2 * NCH];
#else
  __nv_bfloat16* x1s = reinterpret_cast<__nv_bfloat16*>(ring + OKC_NS * UNIT_BYTES) + warp * 8 * X1P;
#endif
#endif
#if OKC_WSB && OKC_WSBL
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#endif
  (void)rbs;
  constexpr int RSH = PB ? RB_B_LOG : RB_A_LOG;
  for (int i = 0; i < nU; ++i) {
    const int q = seq0 + i;
#if OKC_XM1 == 1
    const int v = __shfl_sync(0xffffffffu, S.xm1_on ? S.xm1_v[q] : (v0 + i), 0);
#elif OKC_XM1 == 3
    const int v = PB ? (v0 + i) : __shfl_sync(0xffffffffu, S.xm1_on ? S.xm1_v[q] : (v0 + i), 0);
#else
    const int v = v0 + i;
#endif
    const int j = njF + (v >> RSH);
#if OKC_WSB && OKC_WSBL == 2
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v & (RB_B - 1), n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
#endif
    if (j != curj) {
      curj = j;
#if OKC_SKT > 8
      two = S.jC[j] > 8;
#endif
      if (PB) {
#if OKC_FASTDA == 1
        if (lane == 0) { while (*reinterpret_cast<volatile const int*>(p.doneA + j) < RB_A) __nanosleep(32); }
        __syncwarp();
#elif OKC_FASTDA == 2
        // Direct sentinel poll in load_x_regs_base<true>
#else
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
#endif
      }
#if OKC_XM1
      const int jc_u = __shfl_sync(0xffffffffu, (int)S.jC[j], 0);
      const int skip_x = (!PB && p.M == 1 && jc_u == prev_xcnt) ? 1 : 0;
      prev_xcnt = jc_u;
      if (!__shfl_sync(0xffffffffu, skip_x, 0))
#endif
      {
        load_x_regs<PB>(p, S, j, lane, warp, x0);
#if OKC_SKT > 8
        if (two) {
#if OKC_WSX1R
          load_x_regs_base<PB>(p, S, j, 8, lane, warp, x1);
#else
          load_x1_smem<PB>(p, S, j, lane, warp, x1s);
#endif
        }
#endif
      }
    }
    const int sl = q % OKC_NS;
#if OKC_NOLOAD
    if (q < OKC_NS)
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#if OKC_SKT > 8 && !OKC_WSX1R
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define WS_MULG(r) bmul2l((r), sgp)
#define WS_MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define WS_MULG(r) bmul2((r), sg)
#define WS_MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if OKC_XNOLUT
      const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#define WS_MULG(r) bmul2((r), sg)
#define WS_MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#if OKC_SKT > 8
      if (two) {
#if OKC_WSX1R
        const uint32_t bb1[8] = {x1[2 * c].x, x1[2 * c].y, x1[2 * c].z, x1[2 * c].w,
                                 x1[2 * c + 1].x, x1[2 * c + 1].y, x1[2 * c + 1].z, x1[2 * c + 1].w};
#else
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb1[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#endif
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
          r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
          dq4(ww[st], r0, r1, r2, r3);
#endif
          const uint32_t a0 = WS_MULG(r0), a1 = WS_MULG8(r1), a2 = WS_MULG(r2), a3 = WS_MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb1[2 * st], bb1[2 * st + 1]);
        }
      } else
#endif
      {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
          r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
          dq4(ww[st], r0, r1, r2, r3);
#endif
#if OKC_XNOMMA
          float* aa = (st & 1) ? acc2 : acc;
          aa[0] += __uint_as_float(WS_MULG(r0) ^ b[2 * st]); aa[1] += __uint_as_float(WS_MULG8(r1) ^ b[2 * st + 1]);
          aa[2] += __uint_as_float(WS_MULG(r2)); aa[3] += __uint_as_float(WS_MULG8(r3));
#elif OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, WS_MULG(r0), WS_MULG8(r1), WS_MULG(r2), WS_MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16((st & 1) ? acc2 : acc, WS_MULG(r0), WS_MULG8(r1), WS_MULG(r2), WS_MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      }
#undef WS_MULG
#undef WS_MULG8
    }
#if OKC_SKT > 8
    if (!two)
#endif
    {
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
      acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
    }
#if OKC_WSB
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(&S.red[bb][warp][lane][4]) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot
#if OKC_WSRF
    if (warp == 0 && lane == 0) {  // refill this slot as soon as every compute warp released it (not the helper)
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(&S.red[bb][warp][lane][4]) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
  }
#if OKC_WSB && OKC_WSBL
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
#if OKC_XM1 == 1
    const int v = __shfl_sync(0xffffffffu, S.xm1_on ? S.xm1_v[q] : (v0 + ul), 0);
#else
    const int v = v0 + ul;
#endif
    const int j = njF + (v >> RB_B_LOG), rb = v & (RB_B - 1);
    const int gg = lane >> 2, tt = lane & 3;
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if OKC_WSBL == 2
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#else
    (void)lgs; (void)lnw0; (void)lnw1;
    const float gsc = p.gsB[ce] * TWO62;
    const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
#if OKC_SKT > 8
    const int ntiles = cnt > 8 ? 2 : 1;
    for (int nt = 0; nt < ntiles; ++nt)
#else
    constexpr int nt = 0;
#endif
    {
      float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][nt * 4]);
        sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = nt * 8 + 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
      }
    }
  }
#endif
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
#if OKC_XM1 == 1
  if (S.xm1_on) {
    const int v = S.xm1_v[q];
    if (q < nA) ring_issue<false>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
    else ring_issue<true>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
    return;
  }
#elif OKC_XM1 == 3
  if (q < nA && S.xm1_on) {
    ring_issue<false>(p, S, S.xm1_v[q], ring + sl * UNIT_BYTES, S.bars + sl);
    return;
  }
#endif
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
#if OKC_FASTDA
  if (nA == 0 && lane == 0)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + JMAX), "r"(1) : "memory");
#endif
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
#if OKC_WSBOPT
  int cur_jb = -1, cur_stb = 0, cur_cntb = 0;
  float sq_acc0 = 0.f, sq_acc1 = 0.f;
#if OKC_SKT > 8
  float sq_acc2 = 0.f, sq_acc3 = 0.f;
#endif
  auto flush_sq = [&]() {
    if (cur_jb >= 0 && gg == 0) {
      const int tk0 = 2 * tt, tk1 = 2 * tt + 1;
      if (tk0 < cur_cntb) DP_ADDF(&ss_cur()[cur_stb + tk0], sq_acc0);
      if (tk1 < cur_cntb) DP_ADDF(&ss_cur()[cur_stb + tk1], sq_acc1);
#if OKC_SKT > 8
      const int tk2 = 8 + 2 * tt, tk3 = 8 + 2 * tt + 1;
      if (tk2 < cur_cntb) DP_ADDF(&ss_cur()[cur_stb + tk2], sq_acc2);
      if (tk3 < cur_cntb) DP_ADDF(&ss_cur()[cur_stb + tk3], sq_acc3);
#endif
    }
  };
#endif
  int run_a = 0;
  for (int q = 0; q < Nh; ++q) {
#if !OKC_NOLOAD
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
#endif
    const bool PB = q >= nA;
#if OKC_XM1 == 1
    const int v = S.xm1_on ? S.xm1_v[q] : (PB ? b0 + (q - nA) : a0 + q);
#elif OKC_XM1 == 3
    const int v = (!PB && S.xm1_on) ? S.xm1_v[q] : (PB ? b0 + (q - nA) : a0 + q);
#else
    const int v = PB ? b0 + (q - nA) : a0 + q;
#endif
    const int j = njF + (PB ? (v >> RB_B_LOG) : (v >> RB_A_LOG));
    const int rb = v & (PB ? (RB_B - 1) : (RB_A - 1));
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if OKC_SKT > 8
    const bool two = cnt > 8;
#endif
#if OKC_WSBOPT
    const float gsc_raw = PB ? __ldg(p.gsB + ce) : __ldg(p.gsA + ce);
    const unsigned short nw0_raw = PB ? __ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0) : 0u;
    const unsigned short nw1_raw = PB ? __ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0 + 8) : 0u;
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
#if OKC_SKT > 8
    float4 sm2 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (two) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t2 = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
        sm2.x += t2.x; sm2.y += t2.y; sm2.z += t2.z; sm2.w += t2.w;
      }
    }
#endif
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);
    if (!PB) {
#if OKC_WSBOPT
      const float gsc = gsc_raw * TWO62;
#else
      const float gsc = p.gsA[ce] * TWO62;
#endif
#if OKC_SKT > 8
      for (int nt = 0; nt < (two ? 2 : 1); ++nt) {
        const float4 cur = nt ? sm2 : sm;
#else
      {
        constexpr int nt = 0;
        const float4 cur = sm;
#endif
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = nt * 8 + 2 * tt + h;
          if (tk < cnt) {
            const float gt = (h ? cur.y : cur.x) * gsc, up = (h ? cur.w : cur.z) * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        }
      }
      ++run_a;
#if OKC_XM1 == 1 || OKC_XM1 == 3
      const int vn = (S.xm1_on && q + 1 < nA) ? S.xm1_v[q + 1] : (v + 1);
#else
      const int vn = v + 1;
#endif
      if (OKC_EARLYA || OKC_WSBOPT) {
        if (q == nA - 1 || (vn >> RB_A_LOG) != (v >> RB_A_LOG)) {
#if OKC_FASTDA == 1
          __syncwarp();
          if (lane == 0) {
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + j), "r"(run_a) : "memory");
            if (q == nA - 1)
              asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + JMAX), "r"(1) : "memory");
          }
#elif OKC_FASTDA == 2
          if (q == nA - 1) {
            __syncwarp();
            if (lane == 0)
              asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + JMAX), "r"(1) : "memory");
          }
#elif OKC_TBREL
          __syncwarp();
          if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + j), "r"(run_a) : "memory");
#else
          __threadfence();
          __syncwarp();
          if (lane == 0) DP_ADDI(p.doneA + j, run_a);
#endif
          run_a = 0;
        }
      } else if (q == nA - 1) {
#if OKC_TBREL
        __syncwarp();
#else
        __threadfence();
        __syncwarp();
#endif
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
#if OKC_TBREL
            asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + jj), "r"(b - a) : "memory");
#else
            DP_ADDI(p.doneA + jj, b - a);
#endif
          }
        }
      }
    } else {
#if OKC_WSBOPT
      if (j != cur_jb) {
        flush_sq();
        cur_jb = j; cur_stb = st; cur_cntb = cnt;
        sq_acc0 = 0.f; sq_acc1 = 0.f;
#if OKC_SKT > 8
        sq_acc2 = 0.f; sq_acc3 = 0.f;
#endif
      }
      const float gsc = gsc_raw * TWO62;
      const float nw0 = 1.f + __uint_as_float(((uint32_t)nw0_raw) << 16), nw1 = 1.f + __uint_as_float(((uint32_t)nw1_raw) << 16);
#else
      const float gsc = p.gsB[ce] * TWO62;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
      const float sc0 = gsc * nw0, sc1 = gsc * nw1;
#if OKC_SKT > 8
      for (int nt = 0; nt < (two ? 2 : 1); ++nt) {
        const float4 cur = nt ? sm2 : sm;
#else
      {
        constexpr int nt = 0;
        const float4 cur = sm;
#endif
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = nt * 8 + 2 * tt + h;
          const float v0f = (h ? cur.y : cur.x) * sc0, v1f = (h ? cur.w : cur.z) * sc1;
          float sq = v0f * v0f + v1f * v1f;
          if (tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if OKC_WSBOPT
#if OKC_SKT > 8
          if (nt == 0) { if (h == 0) sq_acc0 += sq; else sq_acc1 += sq; }
          else { if (h == 0) sq_acc2 += sq; else sq_acc3 += sq; }
#else
          if (h == 0) sq_acc0 += sq; else sq_acc1 += sq;
#endif
#else
          if (gg == 0 && tk < cnt) DP_ADDF(&ss_cur()[st + tk], sq);
#endif
        }
      }
    }
  }
#if OKC_WSBOPT
  flush_sq();
#endif
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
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

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef OKC_WGSNX
#define OKC_WGSNX 3                             // x ring slots
#endif
constexpr int WGS_NS = OKC_WGSNS;               // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
static_assert(WGS_NS >= 2 && WGS_NS <= 4 && WGS_NX >= 2 && WGS_NX <= 8, "WGS ring bounds");
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr int WGS_FIXW_MAX = WGS_FIXW > 6144 ? WGS_FIXW : 6144;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW_MAX + 2 * WGS_SLOTS * 4 + (JMAX > 136 ? JMAX : 136) * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX_FIX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW_MAX;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX_FIX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW_MAX) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#ifndef OKC_WGSA
#if OKC_WGS_COST == 1
#define OKC_WGSA 99, 119, 123, 139, 173, 185, 200, 207   // SR112 + GS4_LO=1 (0.88x NTT<=4)
#elif OKC_WGS_COST == 2
#define OKC_WGSA 94, 113, 118, 133, 173, 185, 200, 207   // SR112 + GS4_LO=1 + WEFREE_LO=1 (0.84x NTT<=4)
#else
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#endif
#endif
#ifndef OKC_WGSB
#if OKC_WGS_COST == 1
#define OKC_WGSB 89, 93, 102, 110, 132, 144, 156, 174
#elif OKC_WGS_COST == 2
#define OKC_WGSB 85, 88, 98, 105, 132, 144, 156, 174
#else
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  const int idx = ((cnt + 7) >> 3) - 1;
#if OKC_FT_T > 64
  if (idx >= 8) return (pb ? 174 : 207) + (idx - 7) * 10;
#endif
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * idx)) & 255ull);
}
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0  // dev: per-warpgroup cycle counters (drain, fixup, epilogue) in p.dbg after the timeline slots
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#endif
#if OKC_L2PST && OKC_WGSREORD
#error "[lane2] OKC_L2PST needs OKC_WGSREORD 0: each owner (stage-0 holder) must be its CTA's last segment of the phase"
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0  // dev (debug builds): dbg slots 6/7 = per-phase stage counts by n-tiles (else: ranges / gather times)
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0  // dev: WGS waits time out with a printf + trap (tag says which wait)
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if OKC_WGSDBG
  uint32_t ok = 0;
  for (long long it = 0; it < (1ll << 22); ++it) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
  }
  printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)TIDX, tag, parity);
  __trap();
#else
  (void)tag;
  mbar_wait(bar, parity);
#endif
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
#if OKC_FT_T > 8
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
#endif
#if OKC_FT_T > 32
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
#endif
#if OKC_FT_T > 64
template <> struct WGSMMA<9> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<10> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<11> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<12> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]), "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]), "=f"(d[11][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
#endif
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ void wgs_u2jub(const Smem& S, int ubl, int u_ord, int& j, int& ub, int& prole) {
#if OKC_WGSPAIR
  const int jr = u_ord >> ubl, ubr = u_ord & ((1 << ubl) - 1);
  const int f = S.forder[jr];
  if (!f) { j = jr; ub = ubr; prole = 0; return; }
  const int j0 = jr - (f - 1);
  const int off_u = ((jr - j0) << ubl) + ubr;
  j = j0 + (off_u & 1);
  ub = off_u >> 1;
  prole = (off_u & 1) ? 2 : 1;
#else
  j = u_ord >> ubl; ub = u_ord & ((1 << ubl) - 1); prole = 0;
#endif
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
#if OKC_L2PST2
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);  // [lane2] defined below
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1);
#endif
#if OKC_L2PST2 && OKC_L2P2P
__device__ __forceinline__ void l2_pause_wait(Smem& S) {  // [lane2] PST2 (P): a producer holds its next copy
  int v;
  do {
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.l2pause)) : "memory");
    if (v) __nanosleep(32);
  } while (v);
}
#endif
static_assert(!OKC_WGS_EARLYW || OKC_WGSPR, "OKC_WGS_EARLYW requires OKC_WGSPR");
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGS_EARLYW
  // Non-aligned synccheck-clean early weight producer: wait for route() (barrier 7) + wgs_ranges() (barrier 8),
  // arrive non-blocking on barrier 2 (WS_JOIN), and stream WGS_NS weight stages while consumers run wgs_gather!
  asm volatile("barrier.sync 7, %0;\n" ::"n"(NT + 64) : "memory");
  asm volatile("barrier.sync 8, 64;\n" ::: "memory");
  asm volatile("barrier.arrive 2, %0;\n" ::"n"(NT + 64) : "memory");
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u_ord = gs >> 4, st = gs & 15;
      int j, ub, prole;
      wgs_u2jub(S, ubl, u_ord, j, ub, prole);
      (void)prole;
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_L2PST2 && OKC_L2P2P
      l2_pause_wait(S);
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      // Strictly evict_first (0x12F0... via L2H_ARG) on ALL weight TMA loads; never evict_last on weights.
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
#if OKC_L2PST2 && OKC_L2P2B
    {  // [lane2] PST2 (b): this CTA's last segment of the phase is an owner: its contributors' partials follow as ring
       // pseudo-stages, in stream order (one per 4 n-tiles). The owner info comes from the helper (S.l2oi).
      int info;
#if OKC_WGSDBG
      long long it = 0;
#endif
      do {
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(info) : "r"(smem_u32(&S.l2oi[pb])) : "memory");
#if OKC_WGSDBG
        if (++it > (1ll << 26)) { printf("PST2 hang: block %d phase %d owner info never published\n", (int)blockIdx.x, pb); __trap(); }
#endif
      } while (info == L2OI_PENDING);
      if (info >= 0) {
        const int klast = info & 0xFFFF, ntt = info >> 16;
#pragma unroll 1
        for (int k = (int)blockIdx.x + 1; k <= klast; ++k) {
          int* fl = wgs_cnt(p, pb) + k * 4;  // its 4 warpgroups' flags: one 16-byte acquire load
          uint32_t f0, f1, f2, f3;
#if OKC_WGSDBG
          long long it2 = 0;
#endif
#pragma unroll 1
          for (;;) {
            asm volatile("ld.acquire.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(f0), "=r"(f1), "=r"(f2), "=r"(f3) : "l"(fl) : "memory");
            if (f0 != 0u && f1 != 0u && f2 != 0u && f3 != 0u) break;
            __nanosleep(32);
#if OKC_WGSDBG
            if (++it2 > (1ll << 22)) {
              printf("PST2 hang: block %d phase %d waits for contributor %d flags %u %u %u %u\n", (int)blockIdx.x, pb, k,
                     f0, f1, f2, f3);
              __trap();
            }
#endif
          }
          asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic-proxy partials -> async-proxy (TMA) reads
#pragma unroll 1
          for (int nt0 = 0; nt0 < ntt; nt0 += 4) {
            const int nb = (ntt - nt0) < 4 ? (ntt - nt0) : 4;
            if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000000 + n);
            uint64_t* bar = S.bars + BW_F + ws;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4 * nb * 2048) : "memory");
            for (int w = 0; w < 4; ++w)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                           ::"r"(smem_u32(ring + ws * UNIT_BYTES + w * nb * 2048)),
                             "l"(wgs_fix(p, pb) + (size_t)(k * 4 + w) * WGS_FIXW + nt0 * 512), "r"(nb * 2048),
                             "r"(smem_u32(bar)) : "memory");
            if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
            ++n;
          }
          *reinterpret_cast<int4*>(fl) = make_int4(0, 0, 0, 0);  // clean for the next call (this producer is their only reader)
        }
      }
    }
#endif
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX_FIX + 8 * (JMAX > 176 ? JMAX : 176);  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGS_EARLYW
  asm volatile("barrier.sync 7, %0;\n" ::"n"(NT + 64) : "memory");
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
  asm volatile("barrier.sync 8, 64;\n" ::: "memory");
#if OKC_L2PST2 && OKC_L2P2B
  __threadfence_block();
  asm volatile("barrier.arrive 10, 64;\n" ::: "memory");  // [lane2] PST2 (b) on EARLYW: ranges ready for the helper
#endif
#if OKC_WGS_EARLYW >= 2
  asm volatile("barrier.arrive 2, %0;\n" ::"n"(NT + 64) : "memory");
#else
  WS_JOIN();
#endif
#else
#if OKC_WGSPR
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("barrier.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#if OKC_L2PST2 && OKC_L2P2B
  __threadfence_block();
  asm volatile("barrier.arrive 10, 64;\n" ::: "memory");  // [lane2] PST2 (b): ranges ready for the helper
#endif
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8, rdy0 = -1, rdy1 = -1;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u_ord = gs >> 4, st = gs & 15;
      int j, ub_unused, prole_unused;
      wgs_u2jub(S, ubl, u_ord, j, ub_unused, prole_unused);
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
#if OKC_L2PST2 && OKC_L2P2P
      l2_pause_wait(S);
#endif
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8) && j != rdy0 && j != rdy1) {
          while (ld_acquire(p.xready + j) < npad) __nanosleep(32);  // every row gathered
          rdy1 = rdy0; rdy0 = j;
        }
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
#if OKC_L2PST2 && OKC_L2P2X
    {  // [lane2] pst2c: one dummy x entry per owner pseudo-stage of this phase (the weight producer issues the partials)
      int info;
#if OKC_WGSDBG
      long long it = 0;
#endif
      do {
        asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(info) : "r"(smem_u32(&S.l2oi[pb])) : "memory");
#if OKC_WGSDBG
        if (++it > (1ll << 26)) { printf("pst2c hang: block %d phase %d owner info never published (x producer)\n", (int)blockIdx.x, pb); __trap(); }
#endif
      } while (info == L2OI_PENDING);
      const int cnt = info >= 0 ? ((info & 0xFFFF) - (int)blockIdx.x) * (((info >> 16) + 3) >> 2) : 0;
#pragma unroll 1
      for (int i = 0; i < cnt; ++i) {
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 8000000 + n);
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.bars + BX_F + xs)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        ++n;
      }
    }
#endif
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
#if OKC_KPERM3 && (!OKC_WGSSC2 || !OKC_GATHB)
#error "[lane2] KPERM3 is ported for the WGSSC2 scale layout and the GATHB x gather only"
#endif
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
#if OKC_GATHB
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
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
#if OKC_KPERM3
          {  // KPERM3 (alygg77): k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
#else
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
#endif
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
#else
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
      const int ntt = (cnt + 7) >> 3;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
      for (int kc = tid; kc < HD / 8; kc += NT) {  // 16 B chunk kc: stage kc >> 5, k8 kc & 31
        const uint4 v = __ldg(src + kc);
        dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
      }
    }
  }
#endif
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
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
#if OKC_WGSFINSS
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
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
#else
    float sq[2];
    epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
#endif
  }
}
#if OKC_L2PST
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1);  // [lane2] defined below
#endif
#if OKC_L2PST2 && OKC_L2P2B && !OKC_WGSPR
#error "[lane2] PST2 (b) needs OKC_WGSPR (the helper waits for the x producer's ranges on barrier 10)"
#endif
#if L2HELPER
// [lane2] PST2 mailbox post: S.wglast[w] is warpgroup w's pending release (0 = empty). The caller's warpgroup barrier
// orders the group's stores before this CTA-scope release store; no MEMBAR.GPU runs in a consumer warpgroup.
__device__ __forceinline__ void l2_post(int* box, int ev) {
  const uint32_t a = smem_u32(box);
  int cur;
#if OKC_WGSDBG
  long long it = 0;
#endif
  do {
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];\n" : "=r"(cur) : "r"(a) : "memory");
#if OKC_WGSDBG
    if (++it > (1ll << 26)) {
      printf("PST2 hang: block %d thread %d mailbox full (%d), posting %d\n", (int)blockIdx.x, (int)TIDX, cur, ev);
      __trap();
    }
#endif
  } while (cur != 0);
  asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(a), "r"(ev) : "memory");
}
// [lane2] --wpost: warp-level mailbox post, called under a warp-uniform guard (wp == 0). The warp spins together on
// the mailbox (a vote, so the exit is provably uniform) and lane 0 stores. A spin under a per-thread guard (wt == 0)
// leaves ptxas unable to prove the warp reconverges: every later stage loop then compiles as divergent.
__device__ __forceinline__ void l2_post_w(int* box, int ev) {
  const uint32_t a = smem_u32(box);
  int cur;
#if OKC_WGSDBG
  long long it = 0;
#endif
  do {
    asm volatile("ld.relaxed.cta.shared.b32 %0, [%1];\n" : "=r"(cur) : "r"(a) : "memory");
#if OKC_WGSDBG
    if (++it > (1ll << 26)) {
      printf("PST2 hang: block %d thread %d mailbox full (%d), posting %d\n", (int)blockIdx.x, (int)TIDX, cur, ev);
      __trap();
    }
#endif
  } while (__any_sync(0xffffffffu, cur != 0));
  if ((TIDX & 31) == 0) asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(a), "r"(ev) : "memory");
  __syncwarp();
}
__device__ __forceinline__ void l2_issue(const Params& p, int e) {
  if (e == 0) return;
#if EARLYFIN_ON
  if (e & L2EV_DONEB) {
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + 256 + ((e & 0x0FFFFFFF) - 1)), "r"(1) : "memory");
    return;
  }
#endif
  if (e & L2EV_FLAG) {
    int* f = wgs_cnt(p, (e >> 28) & 1) + ((e & 0x0FFFFFFF) - 1);
    asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" ::"l"(f), "r"(1) : "memory");
  } else {
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (e - 1)), "r"(1) : "memory");
  }
}
#if OKC_L2P2B
// [lane2] PST2 (b): this CTA's owner info for phase pb: -1 = its range does not end inside a unit it started, else the
// CTA holding the unit's stage 15 (its last contributor) | n-tiles << 16. Same test as the consumers' wgs_phase.
__device__ __forceinline__ int l2_owner_info(const Smem& S, int pb) {
  const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], ul = (g1 - 1) >> 4;
  if (!(g1 > g0 && (g1 & 15) != 0 && (ul << 4) >= g0)) return -1;
  int j, ub, pr;
  wgs_u2jub(S, pb ? 4 : 5, ul, j, ub, pr);
  const int klast = wgs_cta_of(S, pb, (ul << 4) + 15, (int)gridDim.x);
#if OKC_WGSDBG
  for (int k = (int)blockIdx.x + 1; k <= klast; ++k) {  // the no-empty-range invariant both sides rely on
    int k0, k1;
    wgs_range(S, S.njF + S.njS, pb, k, (int)gridDim.x, k0, k1);
    if (k0 == k1) { printf("PST2 invariant: block %d phase %d contributor %d has an empty range\n", (int)blockIdx.x, pb, k); __trap(); }
  }
#endif
  return klast | (((S.jC[j] + 7) >> 3) << 16);
}
#endif
// [lane2] PST2 release helper (a spare producer warp; inlined, it runs at the producer group's 32 registers).
// (b): first publishes the owner info, once the x producer has the ranges (barrier 10).
// Then lane 0 drains the four mailboxes. One fence per batch turns each taken event's relaxed global write into a
// release, cumulative over the posting warpgroup's stores (its bar.sync, then the CTA-scope release / acquire of the
// mailbox). Only this otherwise idle warp waits for the SM's in-flight TMA loads. Exits after an EXIT from each warpgroup.
__device__ __forceinline__ void wgs_rhelper(const Params& p, Smem& S) {
  asm volatile("barrier.sync 11, 64;\n" ::: "memory");  // warp 0 initialised the mailboxes, then arrived
#if OKC_L2P2B
  asm volatile("barrier.sync 10, 64;\n" ::: "memory");  // the x producer computed this CTA's stage ranges
  if ((TIDX & 31) == 0) {
    const int i0 = l2_owner_info(S, 0), i1 = l2_owner_info(S, 1);
    asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2oi[0])), "r"(i0) : "memory");
    asm volatile("st.release.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2oi[1])), "r"(i1) : "memory");
  }
#endif
  if ((TIDX & 31) != 0) return;
  int done = 0;
#if OKC_WGSDBG
  long long idle = 0;
#endif
#pragma unroll 1
  for (;;) {
    int ev[4] = {0, 0, 0, 0};
    bool any = false, dn = false;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if ((done >> w) & 1) continue;
      int v;
      asm volatile("ld.acquire.cta.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.wglast[w])) : "memory");
      if (v == 0) continue;
      asm volatile("st.relaxed.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.wglast[w])), "r"(0) : "memory");
      if (v == L2EV_EXIT) { done |= 1 << w; } else { ev[w] = v; any = true; dn |= !(v & L2EV_FLAG); }
    }
    if (any) {
#if OKC_L2P2P
      if (dn) asm volatile("st.relaxed.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2pause)), "r"(1) : "memory");
#endif
#if OKC_L2P2FR
      asm volatile("fence.release.gpu;\n" ::: "memory");
#else
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
#pragma unroll
      for (int w = 0; w < 4; ++w) l2_issue(p, ev[w]);
#if OKC_L2P2P
      if (dn) asm volatile("st.relaxed.cta.shared.b32 [%0], %1;\n" ::"r"(smem_u32(&S.l2pause)), "r"(0) : "memory");
#endif
#if OKC_WGSDBG
      idle = 0;
#endif
    } else if (done == 15) {
      break;
    } else {
      __nanosleep(64);
#if OKC_WGSDBG
      if (++idle > (1ll << 24)) {
        printf("PST2 hang: block %d release helper idle, exits seen 0x%x\n", (int)blockIdx.x, done);
        __trap();
      }
#endif
    }
  }
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
#if OKC_L2PST
  if (pd.kind == 4) {  // [lane2] contributor: its plain-stored partial (ordered by the barrier above) is complete
    if (wt == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
#endif
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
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
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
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
#if OKC_L2P2TL
  if (tid == 0 && p.dbg && pd.slot == (int)blockIdx.x)  // [lane2] timeline: base finisher, read-back + epilogue issued
    p.dbg[(size_t)gridDim.x * 38 + blockIdx.x * 2 + PB] = gtimer();
#endif
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = (NTT > 8) ? 1 : ((OKC_WGS_GS4_LO && NTT <= 4) ? 4 : OKC_WGSGS);
  constexpr int FCI = (GS == 4 && OKC_WGSFCI > 1) ? 1 : OKC_WGSFCI;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
#if OKC_WGSDESC0
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    constexpr bool WEFREE = (OKC_WEFREE_LO != 0) && (NTT <= 4);
    const int ws = (WGS_NS == 4) ? (int)((uint32_t)L2WQ(seq) & 3u) : (L2WQ(seq) % WGS_NS);
    const int xs = (WGS_NX == 4) ? (int)((uint32_t)L2XQ(seq) & 3u) : (WGS_NX == 2) ? (int)((uint32_t)L2XQ(seq) & 1u) : (L2XQ(seq) % WGS_NX);
    const uint32_t wpar = (WGS_NS == 4) ? (((uint32_t)L2WQ(seq) >> 2) & 1u) : ((uint32_t)(L2WQ(seq) / WGS_NS) & 1u);
    const uint32_t xpar = (WGS_NX == 4) ? (((uint32_t)L2XQ(seq) >> 2) & 1u) : (WGS_NX == 2) ? (((uint32_t)L2XQ(seq) >> 1) & 1u) : ((uint32_t)(L2XQ(seq) / WGS_NX) & 1u);
    wgs_wait(S.bars + BW_F + ws, wpar, 3000000 + seq);
#if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE;
#endif
    uint4 cw_all[WEFREE ? 4 : 1];
    uint2 sc_all[WEFREE ? 4 : 1];
    if constexpr (WEFREE) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      const uint32_t pcs_c = smem_u32(pc + (wp * 32 + lane) * 16);
#if OKC_KPERM3
      const uint32_t pcs_s = smem_u32(pc + 8192 + (wp * 32 + lane) * 8);  // KPERM3: this lane's [j][h] for all 4 load groups
#else
      const uint32_t pcs_s = smem_u32(pc + 8192 + (wp * 8 + g) * 8);
#endif
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(cw_all[0].x), "=r"(cw_all[0].y), "=r"(cw_all[0].z), "=r"(cw_all[0].w) : "r"(pcs_c) : "memory");
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n"
                   : "=r"(sc_all[0].x), "=r"(sc_all[0].y) : "r"(pcs_s) : "memory");
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + 2048];\n"
                   : "=r"(cw_all[1].x), "=r"(cw_all[1].y), "=r"(cw_all[1].z), "=r"(cw_all[1].w) : "r"(pcs_c) : "memory");
#if !OKC_KPERM3
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2 + 256];\n"
                   : "=r"(sc_all[1].x), "=r"(sc_all[1].y) : "r"(pcs_s) : "memory");
#endif
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + 4096];\n"
                   : "=r"(cw_all[2].x), "=r"(cw_all[2].y), "=r"(cw_all[2].z), "=r"(cw_all[2].w) : "r"(pcs_c) : "memory");
#if !OKC_KPERM3
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2 + 512];\n"
                   : "=r"(sc_all[2].x), "=r"(sc_all[2].y) : "r"(pcs_s) : "memory");
#endif
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4 + 6144];\n"
                   : "=r"(cw_all[3].x), "=r"(cw_all[3].y), "=r"(cw_all[3].z), "=r"(cw_all[3].w) : "r"(pcs_c) : "memory");
#if !OKC_KPERM3
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2 + 768];\n"
                   : "=r"(sc_all[3].x), "=r"(sc_all[3].y) : "r"(pcs_s) : "memory");
#endif
#if OKC_KPERM3
      sc_all[1] = sc_all[0]; sc_all[2] = sc_all[0]; sc_all[3] = sc_all[0];
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#else
      for (int lg = 0; lg < 4; ++lg) {
        cw_all[lg] = *reinterpret_cast<const uint4*>(pc + ((lg * 4 + wp) * 32 + lane) * 16);
#if OKC_KPERM3
        sc_all[lg] = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#else
        sc_all[lg] = *reinterpret_cast<const uint2*>(pc + 8192 + ((lg * 4 + wp) * 8 + g) * 8);
#endif
      }
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
    }
    wgs_wait(S.bars + BX_F + xs, xpar, 4000000 + seq);
#if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
    uint4 cwn;
    uint2 scn;
    if constexpr (!WEFREE) {
      cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_KPERM3
      // KPERM3: step j of every load group is scale block 4 t + j for this lane: its 4 [j][h] scale pairs come from one
      // 8-byte load per stage, and the scale build below is the same for all 4 load groups (hoisted by the unroll)
      scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#else
      scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#endif
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      uint4 cwg;
      uint2 scg;
      if constexpr (WEFREE) {
        cwg = cw_all[lg];
        scg = sc_all[lg];
      } else {
        cwg = cwn;
        scg = scn;
        if (lg < 3) {
          cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_KPERM3
          scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
#endif
        } else if (lane == 0) {
          mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
        }
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
#if OKC_WGSSC2
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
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
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
#if !L2NOFLUSH
        if (FIRST && ci == FCI && pd.kind) wgs_flush<PB>(p, S, pd);
#endif
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
#if OKC_L2P2TL
  if (slot >= 0 && s0 == 0 && tid == 0 && p.dbg)  // [lane2] timeline: the owner's last real stage is done
    p.dbg[(size_t)gridDim.x * 36 + blockIdx.x * 2 + PB] = gtimer();
#endif
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
#if OKC_L2PST
    if (s0 != 0) {  // [lane2] contributor (its CTA's first segment): plain-store the partial into this CTA's slot
      float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
        asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                     "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
#if OKC_L2PST2 && OKC_L2P2A
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");  // [lane2] PST2 (a): the partial stores precede the post
      if (wp == 0) l2_post_w(&S.wglast[wg], L2EV_FLAG | (PB << 28) | (slot * 4 + wg + 1));
#else
      pd = WgsPend{4, u, slot, 0};  // the flag is released deferred (wgs_flush kind 4), after the warpgroup barrier
#endif
      return;
    }
#if OKC_L2PST2 && OKC_L2P2B
    // [lane2] PST2 (b) owner: the contributors' partials arrive through the weight ring as pseudo-stages (issued by the
    // weight producer right after this segment's last stage, in the same k / n-tile order): wait, add, free the slot.
    // Each pseudo-stage moves the weight-ring position (seq's high bits), not the x-ring one.
#pragma unroll 1
    for (int k = (int)blockIdx.x + 1; k <= slot; ++k) {
#pragma unroll 1
      for (int nt0 = 0; nt0 < NTT; nt0 += 4) {
        const int nb = (NTT - nt0) < 4 ? (NTT - nt0) : 4;
        const int pq = L2WQ(seq);
        const int pws = (WGS_NS == 4) ? (pq & 3) : (pq % WGS_NS);
        const uint32_t ppar = (WGS_NS == 4) ? (((uint32_t)pq >> 2) & 1u) : ((uint32_t)(pq / WGS_NS) & 1u);
        wgs_wait(S.bars + BW_F + pws, ppar, 6000000 + pq);
#if OKC_L2P2X
        // [lane2] pst2c: the pseudo-stage's dummy x entry (no bytes): same slot discipline as a stage
        const int pxs = (WGS_NX == 4) ? (pq & 3) : (WGS_NX == 2) ? (pq & 1) : (pq % WGS_NX);
        wgs_wait(S.bars + BX_F + pxs, (WGS_NX == 4) ? (((uint32_t)pq >> 2) & 1u) : (WGS_NX == 2) ? (((uint32_t)pq >> 1) & 1u)
                                                     : ((uint32_t)(pq / WGS_NX) & 1u), 6500000 + pq);
#endif
        const float* sp4 = reinterpret_cast<const float*>(ring + pws * UNIT_BYTES + wg * nb * 2048) + wt * 4;
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          if (nt >= nt0 && nt < nt0 + nb) {
            const float4 v = *reinterpret_cast<const float4*>(sp4 + (nt - nt0) * 512);
            d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.bars + BW_E + pws);
#if OKC_L2P2X
        if (lane == 0) mbar_arrive1(S.bars + BX_E + pxs);
#endif
        seq += L2PSTEP;
      }
    }
#else
    // [lane2] owner (holds stage 0: its CTA's last segment of the phase): add the contributors' partials (CTAs
    // blockIdx.x + 1 .. slot, slot = the holder of stage 15) to the registers in CTA order, then the whole-unit epilogue
#pragma unroll 1
    for (int k = (int)blockIdx.x + 1; k <= slot; ++k) {
      int k0, k1;
      wgs_range(S, S.njF + S.njS, PB, k, (int)gridDim.x, k0, k1);
      if (k0 == k1) continue;  // an empty range holds no share (and never sets its flag)
      const int* fl = wgs_cnt(p, PB) + k * 4 + wg;
      while (ld_acquire(fl) == 0) __nanosleep(32);
      const float* cb = wgs_fix(p, PB) + (size_t)(k * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(cb + nt * 512));
        d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
      }
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");  // every thread of the warpgroup has polled and read
    if (wt == 0)
      for (int k = (int)blockIdx.x + 1; k <= slot; ++k) wgs_cnt(p, PB)[k * 4 + wg] = 0;  // flags clean for the next call
#endif
#else
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
#endif
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
#if OKC_L2P2TL
  if (slot >= 0 && s0 == 0 && tid == 0 && p.dbg)  // [lane2] timeline: PST2 / PST owner, adds + epilogue issued
    p.dbg[(size_t)gridDim.x * 38 + blockIdx.x * 2 + PB] = gtimer();
#endif
#if OKC_L2PST2 && OKC_L2P2C
  if (!PB) {  // [lane2] PST2 (c): post the doneA release to the helper now (no deferred MEMBAR in this warpgroup)
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wp == 0) l2_post_w(&S.wglast[wg], 1 + j * 16 + ((u & ((1 << UBL) - 1)) >> 1));
  }
#if EARLYFIN_ON
#if OKC_EARLYFIN >= 3
  else if (p.M >= EFIN_M_MIN) {
#else
  else {
#endif
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wp == 0) l2_post_w(&S.wglast[wg], L2EV_DONEB | (1 + j));
  }
#endif
#else
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
#endif
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u_ord = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
#if OKC_L2PST
    // [lane2] owner (holds stage 0): slot = the CTA holding the unit's stage 15 (its last contributor);
    // contributor: slot = this CTA (at most one contributor segment per CTA and phase)
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? wgs_cta_of(S, PB, (u_ord << 4) + 15, gridDim.x) : (int)blockIdx.x);
#else
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u_ord << 4, gridDim.x));
#endif
    int j, ub, prole_unused;
    wgs_u2jub(S, UBL, u_ord, j, ub, prole_unused);
    const int u = (j << UBL) | ub;
    const int ntt = (S.jC[j] + 7) >> 3;
    switch (ntt) {
#if OKC_FT_T <= 8
      default: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#elif OKC_FT_T <= 32
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#else
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#if OKC_FT_T > 64
      case 8: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 9: wgs_seg<PB, 9>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 10: wgs_seg<PB, 10>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 11: wgs_seg<PB, 11>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 12>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#else
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#endif
    }
    gs += s1 - s0;
  }
#if !L2NOFLUSH
  wgs_flush<PB>(p, S, pd);
#endif
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
#if OKC_WGSPAIR
  for (int j = 0; j < nj;) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    if (S.forder[j] == 1) {
      acc += (uint32_t)(wgs_cost(0, S.jC[j]) + wgs_cost(0, S.jC[j + 1])) << 9;
      accB += (uint32_t)(wgs_cost(1, S.jC[j]) + wgs_cost(1, S.jC[j + 1])) << 8;
      S.wcp[j + 1] = (int)acc; S.wcpB[j + 1] = (int)accB;
      j += 2;
    } else {
      acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
      accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
      ++j;
    }
  }
#else
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
#endif
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
#if OKC_WGSPAIR
  if (S.forder[lo] == 1) {
    const uint32_t c0 = (uint32_t)wgs_cost(pb, S.jC[lo]), c1 = (uint32_t)wgs_cost(pb, S.jC[lo + 1]);
    const uint32_t dx = x - (uint32_t)pre[lo], cpair = (c0 + c1) << 4;
    const uint32_t ub = dx / cpair, rem = dx - ub * cpair;
    const uint32_t st = rem < (c0 << 4) ? (rem / c0) : (16u + (rem - (c0 << 4)) / c1);
    return (lo << (9 - pb)) + (int)((ub << 5) + st);
  }
#endif
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }  // no local route: no stages
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if OKC_DEBUG && OKC_WGSFIT
  if (p.dbg) {  // per-phase stage counts by n-tiles (bytes 0..7), for the cost-model fit
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int* pre = pb ? S.wcpB : S.wcp;
  const int j = s >> (9 - pb);
#if OKC_WGSPAIR
  const int f = S.forder[j];
  uint32_t xe;
  if (!f) {
    xe = (uint32_t)pre[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  } else {
    const int ubl = pb ? 4 : 5, u_ord = s >> 4, st = s & 15;
    const int j0 = j - (f - 1);
    const int off_u = u_ord - (j0 << ubl), ub = off_u >> 1, odd = off_u & 1;
    const uint32_t c0 = (uint32_t)wgs_cost(pb, S.jC[j0]), c1 = (uint32_t)wgs_cost(pb, S.jC[j0 + 1]);
    xe = (uint32_t)pre[j0] + (uint32_t)ub * ((c0 + c1) << 4) + (odd ? (c0 << 4) + (uint32_t)(st + 1) * c1 : (uint32_t)(st + 1) * c0);
  }
#else
  const uint32_t xe = (uint32_t)pre[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
#endif
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if OKC_FATSTATIC
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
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
#if OKC_WS
  (void)cpf; (void)cBn;
#if OKC_XM1 == 1
  if (S.xm1_on) { v0 = 0; v1 = PB ? S.wsr[3] : S.wsr[1]; }
#elif OKC_XM1 == 3
  if (!PB && S.xm1_on) { v0 = 0; v1 = S.wsr[1]; }
#endif
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
  const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  static_assert(OKC_WGS_SETREG == 0 || (128 * 32 + 512 * OKC_WGS_SETREG <= 640 * 96), "setmaxnreg exceeds 640*96 launch budget");
  if (tid >= NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (OKC_WGS_SETREG > 0)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
    if (tid >= NT + 64) {
#if L2HELPER
      if (tid < NT + 96) wgs_rhelper(p, S);  // [lane2] PST2 helper warp
#endif
      return;
    }
#endif
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && (OKC_WGS_SETREG > 0)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(OKC_WGS_SETREG) : "memory");
#endif
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#else
    uint32_t m = 0;
    for (int i = ln; i < p.M * 8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int ejc = __popc(m);
      int v0, n;
#if OKC_XM1 == 1 || OKC_XM1 == 3
      if (p.M == 1 && ejc > 1 && gridDim.x >= 114 && gridDim.x <= 256) {
        const int G = (int)gridDim.x, c = (int)blockIdx.x;
        const int qA = (G == 132) ? 3 : (RB_A / G), rA = RB_A - qA * G;
        v0 = qA * c + (c < rA ? c : rA);
        n = min(OKC_FAST1, qA + (c < rA ? 1 : 0));
      } else
#endif
      {
        const int nS = ejc * RB_A - dyn_pool(ejc * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
        const float rG = __fdividef(1.f, (float)gridDim.x);
        v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG);
        const int v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
        n = min(OKC_FAST1, v1 - v0);
      }
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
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
#if OKC_XPF2
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
#if OKC_L2PST2
    S.wglast[0] = S.wglast[1] = S.wglast[2] = S.wglast[3] = 0;  // [lane2] PST2 mailboxes empty
    S.l2oi[0] = S.l2oi[1] = L2OI_PENDING;
    S.l2pause = 0;
#endif
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
#if !(OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN)
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
#if L2HELPER
  if (tid < 32) {  // [lane2] the mailboxes are initialised (tid 0 above): let the helper start
    __threadfence_block();
    asm volatile("barrier.arrive 11, 64;\n" ::: "memory");
  }
#endif
  route(p, S);
#if OKC_WGS && OKC_WGS_EARLYW >= 2
  if (tid < 32) {  // compute S.jrow before barrier 7 so both wproducer and xproducer can start during wgs_gather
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
#endif
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
#if OKC_WGS_EARLYW
  asm volatile("barrier.arrive 7, %0;\n" ::"n"(NT + 64) : "memory");
#else
  asm volatile("barrier.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
#endif
  DBG(1);
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN
  if (blockIdx.x == 0) {
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(S.pos);
    uint32_t* dp = reinterpret_cast<uint32_t*>(p.gpos);
    for (int i = tid; i < p.M * 4; i += NT) dp[i] = sp[i];
#if EARLYFIN_ON && OKC_EARLYFIN >= 3
    if (p.M >= EFIN_M_MIN) {
      unsigned char* jobof = reinterpret_cast<unsigned char*>(p.gpos + 4608);
      const int nj = S.njF + S.njS;
      const int lane = tid & 31, warp = WARP_IDX(tid);
      for (int j = warp; j < nj; j += NW) {
        const int st = S.jS[j], cnt = S.jC[j];
        for (int r = lane; r < cnt; r += 32) jobof[st + r] = (unsigned char)j;
      }
      CTA_SYNC();
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        asm volatile("st.release.gpu.global.b32 [%0], 1;\n" ::"l"(p.xready + 384) : "memory");
      }
    } else {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
#elif EARLYFIN_ON
    static_assert(MMAX <= NT, "EARLYFIN assumes MMAX <= NT");
    short* tperm = p.gpos + 4096;
    unsigned char* jobof = reinterpret_cast<unsigned char*>(p.gpos + 4608);
    const int nj = S.njF + S.njS;
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_EARLYFIN == 1
    unsigned char* s_jobof = reinterpret_cast<unsigned char*>(S.eid);
    int* bcnt = &S.wc[0][0];
    if (tid <= nj) bcnt[tid] = 0;
    for (int j = warp; j < nj; j += NW) {
      const int st = S.jS[j], cnt = S.jC[j];
      for (int r = lane; r < cnt; r += 32) {
        const unsigned char jb = (unsigned char)j;
        s_jobof[st + r] = jb;
        jobof[st + r] = jb;
      }
    }
    CTA_SYNC();
    int my_b = 0;
    if (tid < p.M) {
      int mj = -1;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        const int q = (int)S.pos[tid * 8 + sl];
        if (q >= 0) {
          const int j = (int)s_jobof[q];
          if (j > mj) mj = j;
        }
      }
      my_b = mj + 1;
      atomicAdd(&bcnt[my_b], 1);
    }
    CTA_SYNC();
    if (warp == 0) {
      int carry = 0;
      for (int b0 = 0; b0 <= nj; b0 += 32) {
        const int b = b0 + lane;
        const int v = (b <= nj) ? bcnt[b] : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += t; }
        if (b <= nj) bcnt[b] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
    }
    CTA_SYNC();
    if (tid < p.M) {
      const int idx = atomicAdd(&bcnt[my_b], 1);
      tperm[idx] = (short)tid;
    }
#else
    for (int j = warp; j < nj; j += NW) {
      const int st = S.jS[j], cnt = S.jC[j];
      for (int r = lane; r < cnt; r += 32) jobof[st + r] = (unsigned char)j;
    }
    if (tid < p.M) tperm[tid] = (short)tid;
#endif
    CTA_SYNC();
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      asm volatile("st.release.gpu.global.b32 [%0], 1;\n" ::"l"(p.xready + 384) : "memory");
    }
#else
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
  }
#else
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    constexpr int SS_ZMAX = EMAX > 256 ? EMAX : 256;
    for (int i = blockIdx.x * NT + tid; i < SS_ZMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x, E = S.njS;
#if OKC_XM1 == 1 || OKC_XM1 == 3
    if (p.M == 1 && E > 1 && G >= 114 && G <= 256) {
      int na = 0;
      const int qA = (G == 132) ? 3 : (RB_A / G), rA = RB_A - qA * G;
      int mA = c;
      for (int j = 0; j < E; ++j) {
        const int rb0 = qA * mA + (mA < rA ? mA : rA);
        const int len = qA + (mA < rA ? 1 : 0);
        const int base = j * RB_A + rb0;
        for (int u = 0; u < len; ++u) S.xm1_v[na++] = base + u;
        mA += rA;
        if (mA >= G) mA -= G;
      }
      S.wsr[0] = 0; S.wsr[1] = na;
#if OKC_XM1 == 1
      int nb = 0;
      const int qB = (G == 132) ? 1 : (RB_B / G), rB = RB_B - qB * G;
      int mB = c;
      for (int j = 0; j < E; ++j) {
        const int rb0 = qB * mB + (mB < rB ? mB : rB);
        const int len = qB + (mB < rB ? 1 : 0);
        const int base = j * RB_B + rb0;
        for (int u = 0; u < len; ++u) S.xm1_v[na + (nb++)] = base + u;
        mB += rB;
        if (mB >= G) mB -= G;
      }
      S.wsr[2] = 0; S.wsr[3] = nb;
#else
      const float rG = __fdividef(1.f, (float)G);
      const int nB = E * RB_B;
      S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
      S.xm1_on = 1;
    } else
#endif
    {
#if OKC_XM1 == 1 || OKC_XM1 == 3
      S.xm1_on = 0;
#endif
      const float rG = __fdividef(1.f, (float)G);
      const int nA = E * RB_A, nB = E * RB_B;
      S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
      S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
    }
  }
  WS_JOIN();
#endif
#if OKC_WGS
#if OKC_WGS_EARLYW < 2
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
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
#endif
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
#if !OKC_WGSFIT
  DBG(7);
#endif
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WS_JOIN();
#if !OKC_WGSFIT
  DBG(6);
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN && EARLYFIN_ON
#if OKC_EARLYFIN >= 3
    if (p.M >= EFIN_M_MIN) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#endif
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
#if OKC_L2P2TL
    if (tid == 0 && p.dbg) {  // [lane2] timeline: per phase, does this CTA's range end inside a unit it started?
#pragma unroll 1
      for (int pb = 0; pb < 2; ++pb) {
        const int tg0 = S.wgr[2 * pb], tg1 = S.wgr[2 * pb + 1], tul = (tg1 - 1) >> 4;
        unsigned long long info = 0;
        if (tg1 > tg0 && (tg1 & 15) != 0 && (tul << 4) >= tg0) {
          int tj, tub, tpr;
          wgs_u2jub(S, pb ? 4 : 5, tul, tj, tub, tpr);
          info = 1ull | ((unsigned long long)(wgs_cta_of(S, pb, (tul << 4) + 15, (int)gridDim.x) - (int)blockIdx.x) << 8)
                      | ((unsigned long long)((S.jC[tj] + 7) >> 3) << 16);
        }
        p.dbg[(size_t)gridDim.x * 32 + blockIdx.x * 2 + pb] = info;
      }
    }
#endif
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN && EARLYFIN_ON
#if OKC_EARLYFIN >= 3
  if (p.M < EFIN_M_MIN) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#else
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#if L2HELPER
  {  // [lane2] PST2: every release of this warpgroup is posted; the helper may exit after all four
    const int l2wg = WARP_IDX(tid) >> 2;
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + l2wg) : "memory");
    if ((tid & 127) == 0) l2_post(&S.wglast[l2wg], L2EV_EXIT);
  }
#endif
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN
  DBG(4);
  DBG(5);
  return;
#else
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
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
#endif
  constexpr int GB_FSEG = OKC_FINCOL ? (HD / (NT * 4)) : 1;
  const int gb_nfin = (OKC_GBREL >= 2 && !OKC_WGS && !OKC_FASTDA) ? min((int)gridDim.x, max(1, p.M * GB_FSEG)) : (int)gridDim.x;
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
#if OKC_GBREL >= 1
    __threadfence();
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(bc) : "memory");
    if ((int)blockIdx.x < gb_nfin) {
      while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(32);
      if (blockIdx.x == 0) p.ctr[3] = S.gen + 1;
    }
#else
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) DP_ADDI(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif
  }
#if OKC_GBREL >= 2 && !OKC_WGS && !OKC_FASTDA
  if ((int)blockIdx.x >= gb_nfin) return;
#endif
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gb_nfin, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
#if OKC_FASTDA
    for (int i = i0; i <= JMAX; i += G * NT) p.doneA[i] = 0;
    {
      const int nr = min(64, S.off[31] + S.cnt[31]);
      uint4* ir4 = reinterpret_cast<uint4*>(p.inter);
      const int n4 = nr * (ID / 8);
      const uint4 f4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
      for (int i = i0; i < n4; i += G * NT) ir4[i] = f4;
    }
#else
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#endif
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS && OKC_DPCF
  // [moe-deep] compact final pass: REGFIN's arithmetic and order in rolled loops (this code runs once per launch, cold
  // after the flush, so its size is on the critical path). Rows go to the ring (free now) by cp.async, one 16 KB
  // region per slot; each thread reads back only its own 32 B, so the copies need no CTA barrier before the reads.
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    static_assert(NW * 8 * 4 <= 1024, "red area");
    float* red = reinterpret_cast<float*>(xbuf);                                            // [NW][8] partials
    float* yreg = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(xbuf) + 1024);  // [8][HD] the token's rows
    const int lane = tid & 31, warp = WARP_IDX(tid);
#if OKC_DEBUG  // [moe-deep] DIAG stamps, first token of each CTA (extra dbg area): 0 entry, 1 issued, 2 landed, 3 reduced, 4 stored
#define DPX(j) do { if (TIDX == 0 && p.dbg && tk == (int)blockIdx.x) p.dbg[(size_t)gridDim.x * 8 + blockIdx.x * 8 + (j)] = gtimer(); } while (0)
#else
#define DPX(j) do { } while (0)
#endif
#pragma unroll 1
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      DPX(0);
      const uint32_t* pp = reinterpret_cast<const uint32_t*>(S.pos + tk * 8);  // the 8 slots' positions (short; 4-B aligned)
      const uint32_t pw0 = pp[0], pw1 = pp[1], pw2 = pp[2], pw3 = pp[3];
      const unsigned long long plo = ((unsigned long long)pw1 << 32) | pw0, phi = ((unsigned long long)pw3 << 32) | pw2;
      unsigned vm = 0;
#pragma unroll 1
      for (int sl = 0; sl < 8; ++sl) {
        const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
        if (q >= 0) {
          vm |= 1u << sl;
          const float* gsrc = p.ybuf + (size_t)q * HD + tid * 8;
          const uint32_t dst = smem_u32(yreg + (size_t)sl * HD + tid * 8);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gsrc) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 16u), "l"(gsrc + 4) : "memory");
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
      DPX(1);
      uint4 o = make_uint4(0u, 0u, 0u, 0u);
      if (vm != 0u) {  // uniform: every thread read the same positions
        float twl = 0.f;
        if (lane < 8 && ((vm >> lane) & 1u)) twl = p.topk_w[tk * 8 + lane];
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        DPX(2);
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
          if (!((vm >> sl) & 1u)) continue;
          const float4* ls = reinterpret_cast<const float4*>(yreg + (size_t)sl * HD + tid * 8);
          const float4 a = ls[0], b = ls[1];
          float ps = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
          if (lane == 0) red[warp * 8 + sl] = ps;
        }
        CTA_SYNC();
        float r_lane = 0.f;
        if (lane < 8 && ((vm >> lane) & 1u)) {
          float tsum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tsum += red[w * 8 + lane];
          r_lane = twl * rsqrtf(tsum * (1.f / HD) + 1e-8f);
        }
        DPX(3);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
          if (!((vm >> sl) & 1u)) continue;
          const float r = __shfl_sync(0xffffffffu, r_lane, sl);
          const float4* ls = reinterpret_cast<const float4*>(yreg + (size_t)sl * HD + tid * 8);
          const float4 a = ls[0], b = ls[1];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      DPX(4);
      if (vm != 0u && tk + (int)gridDim.x < p.M) CTA_SYNC();  // red and the regions are reused by the next token
    }
#undef DPX
  }
#elif OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
#if OKC_WGSREGFIN
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if ((qv[0] & qv[1] & qv[2] & qv[3] & qv[4] & qv[5] & qv[6] & qv[7]) >= 0) {
        float4 a_cache[6], b_cache[6];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          if (qv[sl] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            if (sl < 6) { a_cache[sl] = a; b_cache[sl] = b; }
            float ps = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
            if (lane == 0) red[warp * 8 + sl] = ps;
          }
        }
        CTA_SYNC();
        float r_lane = 0.f;
        if (lane < 8 && qv[lane] >= 0) {
          float tsum = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tsum += red[w * 8 + lane];
          r_lane = p.topk_w[tk * 8 + lane] * rsqrtf(tsum * (1.f / HD) + 1e-8f);
        }
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            const float r = __shfl_sync(0xffffffffu, r_lane, sl);
            float4 a, b;
            if (sl < 6) {
              a = a_cache[sl]; b = b_cache[sl];
            } else {
              const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
              a = __ldcg(src); b = __ldcg(src + 1);
            }
            acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
            acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
          }
        if (tk + (int)gridDim.x < p.M) CTA_SYNC();
      }
#else
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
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
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
#endif
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
#if OKC_FINPF
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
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
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
#endif
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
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
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
#endif
}

#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN
#if OKC_WGSYHI
__global__ void __launch_bounds__(NT, 2) wgs_fin_k(
    const float* __restrict__ ybuf,
    const short* __restrict__ gpos,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ xready,
    int* __restrict__ doneAs,
    int M)
{
  static_assert(HD == NT * 8, "8 columns per thread");
  __shared__ float red[NW * 8];
  __shared__ __align__(16) float yhi[2 * HD];
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int tk0 = (int)blockIdx.x;
#if EARLYFIN_ON && OKC_EARLYFIN >= 3
  __shared__ int s_tk;
  const unsigned char* jobof = reinterpret_cast<const unsigned char*>(gpos + 4608);
  const bool efin_act = (M >= EFIN_M_MIN);
  float tw0 = 0.f;
  if (tk0 < M && lane < 8) tw0 = __ldg(topk_w + tk0 * 8 + lane);
  if (!efin_act) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#if OKC_WGSFINFAST
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
    const int nj_b = min(JMAX, min(M * 8, 32 + (M * 8) / FT_T));
    for (int i = gid; i < nj_b; i += gstr) xready[i] = 0;
    uint4* d4 = reinterpret_cast<uint4*>(doneAs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = gid; i < nj_b * 4; i += gstr) d4[i] = z4;
#endif
  } else {
    if (tid == 0) {
      while (ld_acquire(xready + 384) == 0) __nanosleep(32);
    }
    __syncthreads();
  }
#elif EARLYFIN_ON
  __shared__ int s_tk;
  const short* tperm = gpos + 4096;
  const unsigned char* jobof = reinterpret_cast<const unsigned char*>(gpos + 4608);
  if (tid == 0) {
    while (ld_acquire(xready + 384) == 0) __nanosleep(32);
  }
  __syncthreads();
#else
  float tw0 = 0.f;
  if (tk0 < M && lane < 8) tw0 = __ldg(topk_w + tk0 * 8 + lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
#if OKC_WGSFINFAST
  {
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
    const int nj_b = min(JMAX, min(M * 8, 32 + (M * 8) / FT_T));
    for (int i = gid; i < nj_b; i += gstr) xready[i] = 0;
    uint4* d4 = reinterpret_cast<uint4*>(doneAs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = gid; i < nj_b * 4; i += gstr) d4[i] = z4;
  }
#endif
#endif
  for (int idx = tk0; idx < M; idx += (int)gridDim.x) {
#if EARLYFIN_ON && OKC_EARLYFIN < 3
    if (tid == 0) s_tk = (int)__ldcg(tperm + idx);
    __syncthreads();
    const int tk = s_tk;
    const float twl = (lane < 8) ? __ldg(topk_w + tk * 8 + lane) : 0.f;
#else
    const int tk = idx;
    const float twl = (tk == tk0) ? tw0 : ((lane < 8) ? __ldg(topk_w + tk * 8 + lane) : 0.f);
#endif
    const uint4 pv = __ldcg(reinterpret_cast<const uint4*>(gpos + tk * 8));
    const unsigned long long plo = ((unsigned long long)pv.y << 32) | pv.x;
    const unsigned long long phi = ((unsigned long long)pv.w << 32) | pv.z;
    unsigned vm = 0u;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
      if (q >= 0) vm |= (1u << sl);
    }
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (vm != 0u) {
#if EARLYFIN_ON && OKC_EARLYFIN >= 3
      if (efin_act) {
        if (warp == 0) {
          const int q = (lane < 8) ? (int)(short)(unsigned short)((lane < 4 ? plo : phi) >> (16 * (lane & 3))) : -1;
          const int* dj = (q >= 0) ? (xready + 256 + (int)__ldcg(jobof + q)) : nullptr;
          while (!__all_sync(0xffffffffu, dj == nullptr || ld_acquire(dj) >= 64)) __nanosleep(32);
        }
        __syncthreads();
      }
#elif EARLYFIN_ON
      if (warp == 0) {
        const int q = (lane < 8) ? (int)(short)(unsigned short)((lane < 4 ? plo : phi) >> (16 * (lane & 3))) : -1;
        const int* dj = (q >= 0) ? (xready + 256 + (int)__ldcg(jobof + q)) : nullptr;
        while (!__all_sync(0xffffffffu, dj == nullptr || ld_acquire(dj) >= 64)) __nanosleep(32);
      }
      __syncthreads();
#endif
      const int nv = __popc(vm);
      float4 ac0 = make_float4(0.f, 0.f, 0.f, 0.f), bc0 = ac0;
      float4 ac1 = ac0, bc1 = ac0, ac2 = ac0, bc2 = ac0, ac3 = ac0, bc3 = ac0;
      int sl0 = 0, sl1 = 0, sl2 = 0, sl3 = 0;
      if (nv > 0) {
        sl0 = (int)__fns(vm, 0, 1);
        const int q0 = (int)(short)(unsigned short)((sl0 < 4 ? plo : phi) >> (16 * (sl0 & 3)));
        const float4* s0 = reinterpret_cast<const float4*>(ybuf + (size_t)q0 * HD) + tid * 2;
        ac0 = __ldcg(s0); bc0 = __ldcg(s0 + 1);
      }
      if (nv > 1) {
        sl1 = (int)__fns(vm, 0, 2);
        const int q1 = (int)(short)(unsigned short)((sl1 < 4 ? plo : phi) >> (16 * (sl1 & 3)));
        const float4* s1 = reinterpret_cast<const float4*>(ybuf + (size_t)q1 * HD) + tid * 2;
        ac1 = __ldcg(s1); bc1 = __ldcg(s1 + 1);
      }
      if (nv > 2) {
        sl2 = (int)__fns(vm, 0, 3);
        const int q2 = (int)(short)(unsigned short)((sl2 < 4 ? plo : phi) >> (16 * (sl2 & 3)));
        const float4* s2 = reinterpret_cast<const float4*>(ybuf + (size_t)q2 * HD) + tid * 2;
        ac2 = __ldcg(s2); bc2 = __ldcg(s2 + 1);
      }
      if (nv > 3) {
        sl3 = (int)__fns(vm, 0, 4);
        const int q3 = (int)(short)(unsigned short)((sl3 < 4 ? plo : phi) >> (16 * (sl3 & 3)));
        const float4* s3 = reinterpret_cast<const float4*>(ybuf + (size_t)q3 * HD) + tid * 2;
        ac3 = __ldcg(s3); bc3 = __ldcg(s3 + 1);
      }
      if (__builtin_expect(nv > 4, 0)) {
        const int ncp = (nv < 6 ? nv : 6) - 4;
#pragma unroll 1
        for (int h = 0; h < ncp; ++h) {
          const int slh = (int)__fns(vm, 0, 5 + h);
          const int qh = (int)(short)(unsigned short)((slh < 4 ? plo : phi) >> (16 * (slh & 3)));
          const float* gsrc = ybuf + (size_t)qh * HD + tid * 8;
          const uint32_t dst = smem_u32(yhi + (size_t)h * HD + tid * 8);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gsrc) : "memory");
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + 16u), "l"(gsrc + 4) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
      }
      if (nv > 0) {
        float ps = ac0.x * ac0.x + ac0.y * ac0.y + ac0.z * ac0.z + ac0.w * ac0.w + bc0.x * bc0.x + bc0.y * bc0.y + bc0.z * bc0.z + bc0.w * bc0.w;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
        if (lane == 0) red[warp * 8 + sl0] = ps;
      }
      if (nv > 1) {
        float ps = ac1.x * ac1.x + ac1.y * ac1.y + ac1.z * ac1.z + ac1.w * ac1.w + bc1.x * bc1.x + bc1.y * bc1.y + bc1.z * bc1.z + bc1.w * bc1.w;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
        if (lane == 0) red[warp * 8 + sl1] = ps;
      }
      if (nv > 2) {
        float ps = ac2.x * ac2.x + ac2.y * ac2.y + ac2.z * ac2.z + ac2.w * ac2.w + bc2.x * bc2.x + bc2.y * bc2.y + bc2.z * bc2.z + bc2.w * bc2.w;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
        if (lane == 0) red[warp * 8 + sl2] = ps;
      }
      if (nv > 3) {
        float ps = ac3.x * ac3.x + ac3.y * ac3.y + ac3.z * ac3.z + ac3.w * ac3.w + bc3.x * bc3.x + bc3.y * bc3.y + bc3.z * bc3.z + bc3.w * bc3.w;
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
        if (lane == 0) red[warp * 8 + sl3] = ps;
      }
      if (__builtin_expect(nv > 4, 0)) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#pragma unroll 1
        for (int k = 4; k < nv; ++k) {
          const int sl = (int)__fns(vm, 0, k + 1);
          float4 a, b;
          if (k < 6) {
            const float4* ls = reinterpret_cast<const float4*>(yhi + (size_t)(k - 4) * HD + tid * 8);
            a = ls[0]; b = ls[1];
          } else {
            const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
            const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q * HD) + tid * 2;
            a = __ldcg(src); b = __ldcg(src + 1);
          }
          float ps = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
          if (lane == 0) red[warp * 8 + sl] = ps;
        }
      }
      __syncthreads();
      float r_lane = 0.f;
      if (lane < 8 && ((vm >> lane) & 1u)) {
        float tsum = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + lane];
        r_lane = twl * rsqrtf(tsum * (1.f / HD) + 1e-8f);
      }
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f, acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
      if (nv > 0) {
        const float r = __shfl_sync(0xffffffffu, r_lane, sl0);
        acc0 += r * ac0.x; acc1 += r * ac0.y; acc2 += r * ac0.z; acc3 += r * ac0.w;
        acc4 += r * bc0.x; acc5 += r * bc0.y; acc6 += r * bc0.z; acc7 += r * bc0.w;
      }
      if (nv > 1) {
        const float r = __shfl_sync(0xffffffffu, r_lane, sl1);
        acc0 += r * ac1.x; acc1 += r * ac1.y; acc2 += r * ac1.z; acc3 += r * ac1.w;
        acc4 += r * bc1.x; acc5 += r * bc1.y; acc6 += r * bc1.z; acc7 += r * bc1.w;
      }
      if (nv > 2) {
        const float r = __shfl_sync(0xffffffffu, r_lane, sl2);
        acc0 += r * ac2.x; acc1 += r * ac2.y; acc2 += r * ac2.z; acc3 += r * ac2.w;
        acc4 += r * bc2.x; acc5 += r * bc2.y; acc6 += r * bc2.z; acc7 += r * bc2.w;
      }
      if (nv > 3) {
        const float r = __shfl_sync(0xffffffffu, r_lane, sl3);
        acc0 += r * ac3.x; acc1 += r * ac3.y; acc2 += r * ac3.z; acc3 += r * ac3.w;
        acc4 += r * bc3.x; acc5 += r * bc3.y; acc6 += r * bc3.z; acc7 += r * bc3.w;
      }
      if (__builtin_expect(nv > 4, 0)) {
#pragma unroll 1
        for (int k = 4; k < nv; ++k) {
          const int sl = (int)__fns(vm, 0, k + 1);
          const float r = __shfl_sync(0xffffffffu, r_lane, sl);
          float4 a, b;
          if (k < 6) {
            const float4* ls = reinterpret_cast<const float4*>(yhi + (size_t)(k - 4) * HD + tid * 8);
            a = ls[0]; b = ls[1];
          } else {
            const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
            const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q * HD) + tid * 2;
            a = __ldcg(src); b = __ldcg(src + 1);
          }
          acc0 += r * a.x; acc1 += r * a.y; acc2 += r * a.z; acc3 += r * a.w;
          acc4 += r * b.x; acc5 += r * b.y; acc6 += r * b.z; acc7 += r * b.w;
        }
      }
      const __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0, acc1);
      const __nv_bfloat162 v1 = __floats2bfloat162_rn(acc2, acc3);
      const __nv_bfloat162 v2 = __floats2bfloat162_rn(acc4, acc5);
      const __nv_bfloat162 v3 = __floats2bfloat162_rn(acc6, acc7);
      o = make_uint4(*reinterpret_cast<const uint32_t*>(&v0),
                     *reinterpret_cast<const uint32_t*>(&v1),
                     *reinterpret_cast<const uint32_t*>(&v2),
                     *reinterpret_cast<const uint32_t*>(&v3));
    }
    *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
    if (vm != 0u && idx + (int)gridDim.x < M) __syncthreads();
  }
#if EARLYFIN_ON && OKC_EARLYFIN >= 3
  if (efin_act) {
    if (tid == 0) {
      int prev;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(prev) : "l"(xready + 385) : "memory");
      s_tk = (prev + 1 == (int)gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (!s_tk) return;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    const int nj_b = min(JMAX, min(M * 8, 32 + (M * 8) / FT_T));
    for (int i = tid; i < nj_b; i += NT) xready[i] = 0;
    uint4* d4 = reinterpret_cast<uint4*>(doneAs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = tid; i < nj_b * 4; i += NT) d4[i] = z4;
    uint4* db4 = reinterpret_cast<uint4*>(xready + 256);
    if (tid < 32) db4[tid] = z4;
    __syncthreads();
    if (tid == 0) {
      xready[384] = 0;
      asm volatile("st.release.gpu.global.b32 [%0], 0;\n" ::"l"(xready + 385) : "memory");
    }
  } else {
#if !OKC_WGSFINFAST
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
    for (int i = gid; i < JMAX; i += gstr) xready[i] = 0;
    for (int i = gid; i < JMAX * 16; i += gstr) doneAs[i] = 0;
#endif
  }
#elif EARLYFIN_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  {
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
#if OKC_WGSFINFAST
    const int nj_b = min(JMAX, min(M * 8, 32 + (M * 8) / FT_T));
    for (int i = gid; i < nj_b; i += gstr) xready[i] = 0;
    uint4* d4 = reinterpret_cast<uint4*>(doneAs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = gid; i < nj_b * 4; i += gstr) d4[i] = z4;
#else
    for (int i = gid; i < JMAX; i += gstr) xready[i] = 0;
    for (int i = gid; i < JMAX * 16; i += gstr) doneAs[i] = 0;
#endif
  }
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(prev) : "l"(xready + 385) : "memory");
    s_tk = (prev + 1 == (int)gridDim.x) ? 1 : 0;
  }
  __syncthreads();
  if (s_tk) {
    uint4* db4 = reinterpret_cast<uint4*>(xready + 256);
    if (tid < 32) db4[tid] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();
    if (tid == 0) {
      xready[384] = 0;
      asm volatile("st.release.gpu.global.b32 [%0], 0;\n" ::"l"(xready + 385) : "memory");
    }
  }
#else
#if !OKC_WGSFINFAST
  {
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
    for (int i = gid; i < JMAX; i += gstr) xready[i] = 0;
    for (int i = gid; i < JMAX * 16; i += gstr) doneAs[i] = 0;
  }
#endif
#endif
}
#else
__global__ void __launch_bounds__(NT, 2) wgs_fin_k(
    const float* __restrict__ ybuf,
    const short* __restrict__ gpos,
    const float* __restrict__ topk_w,
    __nv_bfloat16* __restrict__ out,
    int* __restrict__ xready,
    int* __restrict__ doneAs,
    int M)
{
  static_assert(HD == NT * 8, "8 columns per thread");
  __shared__ float red[NW * 8];
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int tk0 = (int)blockIdx.x;
  float tw0 = 0.f;
  if (tk0 < M && lane < 8) tw0 = __ldg(topk_w + tk0 * 8 + lane);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  {
    const int gid = tk0 * NT + tid, gstr = (int)gridDim.x * NT;
#if OKC_WGSFINFAST
    const int nj_b = min(JMAX, min(M * 8, 32 + (M * 8) / FT_T));
    for (int i = gid; i < nj_b; i += gstr) xready[i] = 0;
    uint4* d4 = reinterpret_cast<uint4*>(doneAs);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = gid; i < nj_b * 4; i += gstr) d4[i] = z4;
#else
    for (int i = gid; i < JMAX; i += gstr) xready[i] = 0;
    for (int i = gid; i < JMAX * 16; i += gstr) doneAs[i] = 0;
#endif
  }
  for (int tk = tk0; tk < M; tk += (int)gridDim.x) {
    const float twl = (tk == tk0) ? tw0 : ((lane < 8) ? __ldg(topk_w + tk * 8 + lane) : 0.f);
    const uint4 pv = __ldcg(reinterpret_cast<const uint4*>(gpos + tk * 8));
    const unsigned long long plo = ((unsigned long long)pv.y << 32) | pv.x;
    const unsigned long long phi = ((unsigned long long)pv.w << 32) | pv.z;
    unsigned vm = 0u;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
      if (q >= 0) vm |= (1u << sl);
    }
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (vm != 0u) {
      const int nv = __popc(vm);
      float4 ac0, ac1, ac2, ac3, bc0, bc1, bc2, bc3;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < nv) {
          const int sl = (int)__fns(vm, 0, k + 1);
          const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
          const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          if (k == 0) { ac0 = a; bc0 = b; }
          if (k == 1) { ac1 = a; bc1 = b; }
          if (k == 2) { ac2 = a; bc2 = b; }
          if (k == 3) { ac3 = a; bc3 = b; }
          float ps = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
          if (lane == 0) red[warp * 8 + sl] = ps;
        }
      }
      if (__builtin_expect(nv > 4, 0)) {
#pragma unroll 1
        for (int k = 4; k < nv; ++k) {
          const int sl = (int)__fns(vm, 0, k + 1);
          const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
          const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          float ps = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
          for (int o2 = 16; o2 > 0; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
          if (lane == 0) red[warp * 8 + sl] = ps;
        }
      }
      __syncthreads();
      float r_lane = 0.f;
      if (lane < 8 && ((vm >> lane) & 1u)) {
        float tsum = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + lane];
        r_lane = twl * rsqrtf(tsum * (1.f / HD) + 1e-8f);
      }
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f, acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (k < nv) {
          const int sl = (int)__fns(vm, 0, k + 1);
          const float r = __shfl_sync(0xffffffffu, r_lane, sl);
          const float4 a = (k == 0) ? ac0 : (k == 1) ? ac1 : (k == 2) ? ac2 : ac3;
          const float4 b = (k == 0) ? bc0 : (k == 1) ? bc1 : (k == 2) ? bc2 : bc3;
          acc0 += r * a.x; acc1 += r * a.y; acc2 += r * a.z; acc3 += r * a.w;
          acc4 += r * b.x; acc5 += r * b.y; acc6 += r * b.z; acc7 += r * b.w;
        }
      }
      if (__builtin_expect(nv > 4, 0)) {
#pragma unroll 1
        for (int k = 4; k < nv; ++k) {
          const int sl = (int)__fns(vm, 0, k + 1);
          const int q = (int)(short)(unsigned short)((sl < 4 ? plo : phi) >> (16 * (sl & 3)));
          const float r = __shfl_sync(0xffffffffu, r_lane, sl);
          const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc0 += r * a.x; acc1 += r * a.y; acc2 += r * a.z; acc3 += r * a.w;
          acc4 += r * b.x; acc5 += r * b.y; acc6 += r * b.z; acc7 += r * b.w;
        }
      }
      const __nv_bfloat162 v0 = __floats2bfloat162_rn(acc0, acc1);
      const __nv_bfloat162 v1 = __floats2bfloat162_rn(acc2, acc3);
      const __nv_bfloat162 v2 = __floats2bfloat162_rn(acc4, acc5);
      const __nv_bfloat162 v3 = __floats2bfloat162_rn(acc6, acc7);
      o = make_uint4(*reinterpret_cast<const uint32_t*>(&v0),
                     *reinterpret_cast<const uint32_t*>(&v1),
                     *reinterpret_cast<const uint32_t*>(&v2),
                     *reinterpret_cast<const uint32_t*>(&v3));
    }
    *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
    if (vm != 0u && tk + (int)gridDim.x < M) __syncthreads();
  }
}
#endif
#endif

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + ((OKC_SKT > 8 && !(OKC_WS && OKC_WSX1R)) ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (OKC_TINY && OKC_MMAX <= 8) ? 0 : ((size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2);
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX_FIX + (size_t)okc::EMAX_FIX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX_FIX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX_FIX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX_FIX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX_FIX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX_FIX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW_MAX) + 2 * okc::WGS_SLOTS * 4;
  p.gpos = reinterpret_cast<short*>(p.inter + 512 * okc::HD);  // disjoint from TINY2/MID p.inter[0..256*HD)
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
  p.gpos = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
#if OKC_WGS && OKC_WGSFINSS && OKC_WGSPDLFIN
  {
    if (g_okc_pdl) {
      cudaLaunchConfig_t cfg0 = {};
      cfg0.gridDim = dim3((unsigned)grid);
      cfg0.blockDim = dim3(okc::NTL);
      cfg0.dynamicSmemBytes = sm;
      cfg0.stream = st;
      cudaLaunchAttribute at0[1];
      at0[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at0[0].val.programmaticStreamSerializationAllowed = 1;
      cfg0.attrs = at0;
      cfg0.numAttrs = 1;
      if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg0, okc::moe_fused<true>, p);
      else cudaLaunchKernelEx(&cfg0, okc::moe_fused<false>, p);
    } else {
      if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
      else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
    }
    cudaLaunchConfig_t cfg1 = {};
    cfg1.gridDim = dim3((unsigned)(p.M > 0 ? p.M : 1));
    cfg1.blockDim = dim3(okc::NT);
    cfg1.dynamicSmemBytes = 0;
    cfg1.stream = st;
    cudaLaunchAttribute at1[1];
    at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at1[0].val.programmaticStreamSerializationAllowed = 1;
    cfg1.attrs = at1;
    cfg1.numAttrs = 1;
    cudaLaunchKernelEx(&cfg1, okc::wgs_fin_k, p.ybuf, p.gpos, p.topk_w, p.out, p.xready, p.doneAs, p.M);
  }
#else
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#endif
#if OKC_LAUNCHCHK
  {
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
    e = cudaStreamSynchronize(st);
    TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
  }
#endif
}


'''

BW_SRC = r'''
// H200 memory-pipeline microbenchmarks (diagnostics only).
#include <cuda_runtime.h>
#include <stdint.h>

namespace bw {

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// per-warp contiguous streaming with a register ring of PF 512-byte chunks (like the MoE kernel)
template <int PF>
__global__ void __launch_bounds__(256, 1) ring_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  const int lane = threadIdx.x & 31;
  const size_t warps = (size_t)gridDim.x * 8;
  const size_t wid = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const size_t chunks = n16 / 32;                // 512-byte chunks
  const size_t per = (chunks + warps - 1) / warps;
  const size_t c0 = wid * per, c1 = c0 + per < chunks ? c0 + per : chunks;
  unsigned acc = 0;
  uint4 ring[PF];
#pragma unroll
  for (int r = 0; r < PF; ++r) ring[r] = (c0 + r < c1) ? ldg_stream(src + (c0 + r) * 32 + lane) : make_uint4(0, 0, 0, 0);
  for (size_t c = c0; c < c1; c += PF) {
#pragma unroll
    for (int r = 0; r < PF; ++r) {
      uint4 v = ring[r];
      if (c + PF + r < c1) ring[r] = ldg_stream(src + (c + PF + r) * 32 + lane);
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x12345678u) out[0] = acc;
}

// high occupancy grid-stride copy-like reader
__global__ void __launch_bounds__(256) occ_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  unsigned acc = 0;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n16; i += 4 * stride) {
    uint4 a = ldg_stream(src + i), b = ldg_stream(src + i + stride), c = ldg_stream(src + i + 2 * stride),
          d = ldg_stream(src + i + 3 * stride);
    acc ^= a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.x ^ c.y ^ d.z;
  }
  for (; i < n16; i += stride) { uint4 a = ldg_stream(src + i); acc ^= a.x ^ a.w; }
  if (acc == 0x12345678u) out[0] = acc;
}

// cp.async (LDGSTS) ring into shared memory: 1 CTA/SM, NS stages of 16 KB (each thread copies 64 B per stage)
template <int NS>
__global__ void __launch_bounds__(256, 1) cpasync_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(16) uint4 sm[];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;  // 16 KB per stage
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  unsigned acc = 0;
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * 256 + tid);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + k * 256 + tid));
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
#pragma unroll
  for (int k = 0; k < NS - 1; ++k) issue(s0 + k, k);
  for (size_t s = s0; s < s1; ++s) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2));
    __syncthreads();
    issue(s + NS - 1, (int)((s - s0 + NS - 1) % NS));
    const uint4* st = sm + ((s - s0) % NS) * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BW_HAS_TMA 1
#endif

// TMA bulk (cp.async.bulk) ring: thread 0 issues 16 KB bulk copies into NS stages, full/empty mbarriers.
template <int NS>
__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(b));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(16384));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");
    }
  };
  if (tid == 0)
    for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    if (tid == 0) issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}


template <int SB, int NS, int P, bool MIX>
__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(MIX ? 257 : 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      constexpr int TB = MIX ? SB / 2 : SB;  // bytes via TMA
      if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(TB));
        for (int k = 0; k < P; ++k) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");
        }
      }
      if (MIX) {
        for (int i = tid; i < (SB - TB) / 16; i += 256) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(b) : "memory");
      }
    } else if (MIX) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      (void)b;
    }
  };
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}


template <int SB, int NS, int PD>
__global__ void __launch_bounds__(256) tmapf_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (tid == 0 && s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(SB));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(SB), "r"(b) : "memory");
      if (s + PD < s1) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src + (s + PD) * ST16), "r"(SB) : "memory");
    }
  };
  if (tid == 0) for (size_t s = s0 + NS; s < s0 + PD && s < s1; ++s)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src + s * ST16), "r"(SB) : "memory");
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}

}  // namespace bw

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {
  const uint4* p = (const uint4*)src.data_ptr();
  size_t n16 = src.numel() * src.element_size() / 16;
  unsigned* o = (unsigned*)out.data_ptr();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (mode) {
    case 0: bw::ring_kernel<16><<<(int)grid, 256, 0, st>>>(p, n16, o); break;
    case 1: bw::ring_kernel<32><<<(int)grid, 256, 0, st>>>(p, n16, o); break;
    case 2: bw::occ_kernel<<<(int)grid * 8, 256, 0, st>>>(p, n16, o); break;
    case 3: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::cpasync_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::cpasync_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 4: {
      size_t sm = 10 * 16384;
      cudaFuncSetAttribute(bw::cpasync_kernel<10>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::cpasync_kernel<10><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 5: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 6: {
      size_t sm = 12 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<12><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 7: bw::ring_kernel<8><<<(int)grid * 2, 256, 0, st>>>(p, n16, o); break;

    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 9: { constexpr int SB = 8192, NS = 12; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 10: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 16, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 11: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, true><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 14: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tmapf_kernel<SB, NS, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tmapf_kernel<SB, NS, 12><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 15: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tmapf_kernel<SB, NS, 9>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tmapf_kernel<SB, NS, 9><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 13: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, true><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
  }
}

'''

CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
# Programmatic dependent launch for embedders whose graph runs this kernel right after other kernels (the kernel
# waits on griddepcontrol.wait before touching their outputs). Off here: one launch per call gains nothing.
PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when every block-scale byte of the local experts
# is a positive normal e4m3 value (0x08..0x7E). prepare() checks the actual weights and keeps the LUT build otherwise.
PRMT_SCALES = True


def _scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True

_EXTS = {}
_HTAG_EXTS = {}
_EXT_LOCK = __import__("threading").Lock()
_HTAG_LOCKS = {}

_BANK_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1", "-DOKC_TBREL=1", "-DOKC_MMAX=8", "-DOKC_EARLYA=1", "-DOKC_GBREL=2")
_BANK_TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1", "-DOKC_MMAX=8", "-DOKC_TBREL=1", "-DOKC_EARLYA=1", "-DOKC_GBREL=2", "-DOKC_WSH0=1")


def _mid_defs(skt=16, mmax=32, wsbopt=0, sksc2=0, wsblk=2, ns=None, wsx1r=0):
    out = ["-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", f"-DOKC_SKT={skt}", f"-DOKC_MMAX={mmax}",
           "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
           "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", f"-DOKC_WSBLK={wsblk}", "-DOKC_FINPF=1"]
    if wsbopt:
        out.append("-DOKC_WSBOPT=1")
    if sksc2:
        out.append("-DOKC_SKSC2=1")
    if wsx1r:
        out.append("-DOKC_WSX1R=1")
    if ns is not None:
        out.append(f"-DOKC_NS={ns}")
    return tuple(out)


def _wgs_defs(mmax=256, ft_t=None, ns=None, nx=None, gathb=None, wefree_lo=0, earlyw=1, cost=1, finfast=1, pair=0, setreg=112, gs4_lo=1, pdlfin=1, earlyfin=0):
    if not pdlfin:
        setreg, gs4_lo = 0, 0  # single-launch WGMMA (DPCF=1): 5 warpgroups cap at REG:96; gs4_lo=0 guarantees STACK:0!
    out = ["-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1",
           f"-DOKC_WGS_SETREG={setreg}", f"-DOKC_WGS_GS4_LO={gs4_lo}"]
    if pdlfin:
        out.extend(["-DOKC_WGSREGFIN=1", "-DOKC_WGSPDLFIN=1", "-DOKC_WGSYHI=1"])
    if mmax is not None:
        out.append(f"-DOKC_MMAX={mmax}")
    if ft_t is not None:
        out.append(f"-DOKC_FT_T={ft_t}")
    if ns is not None:
        out.append(f"-DOKC_WGSNS={ns}")
    if nx is not None:
        out.append(f"-DOKC_WGSNX={nx}")
    if gathb is not None:
        out.append(f"-DOKC_GATHB={gathb}")
    if wefree_lo:
        out.append("-DOKC_WEFREE_LO=1")
    if earlyw:
        out.append(f"-DOKC_WGS_EARLYW={earlyw}")
    if cost:
        out.append(f"-DOKC_WGS_COST={cost}")
    if finfast:
        out.append("-DOKC_WGSFINFAST=1")
    if pair:
        out.append("-DOKC_WGSPAIR=1")
    if earlyfin:
        out.append(f"-DOKC_EARLYFIN={earlyfin}")
    return tuple(out)


TINY_DEFINES = ()
TINY_MAX_M = 0
TINY2_DEFINES = _BANK_TINY2_DEFINES
TINY2_MAX_M = 8
MID_DEFINES = _mid_defs(skt=16)
MID_MAX_M = 16
MAIN32_DEFINES = _wgs_defs(mmax=32, ft_t=32, ns=4, nx=4, gathb=2, wefree_lo=1, earlyw=1, cost=2, finfast=1)
MAIN32_MAX_M = 32
MAIN128_DEFINES = _wgs_defs(mmax=256, earlyw=1, cost=1, finfast=1)
MAIN128_MAX_M = 256
MAIN_DEFINES = _wgs_defs(mmax=512, nx=2, earlyw=1, cost=1, finfast=1)
DIAG = False               # prepare() prints an H200 timing/diagnostic table (untimed; for development only)
DIAG_VARIANTS = {}         # name -> defines, timed in diag mode
DIAG_BW = False            # also run the bandwidth microbenchmarks
DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))


ALT_SRCS = {}
MAIN_NS = 3


def _ext(defines=None):
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines in _EXTS:
        return _EXTS[defines]
    src = CUDA_SRC
    defs = [d for d in defines if not d.startswith("@")]
    if torch.cuda.get_device_capability()[0] < 9:  # small-smem dev GPUs: keep the ring at 1 slot
        defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
    for d in defines:
        if d.startswith("@"):
            src = ALT_SRCS[d[1:]]
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    defs = list({d.split("=", 1)[0]: d for d in defs}.values())
    mode = "wgs" if "-DOKC_WGS=1" in defs else "tiny"
    htag = __import__("hashlib").md5((src + "|" + "|".join(defs)).encode()).hexdigest()[:16]
    with _EXT_LOCK:
        if defines in _EXTS:
            return _EXTS[defines]
        if htag in _HTAG_EXTS:
            _EXTS[defines] = _HTAG_EXTS[htag]
            return _EXTS[defines]
        hlock = _HTAG_LOCKS.setdefault(htag, __import__("threading").Lock())
    with hlock:
        if htag not in _HTAG_EXTS:
            mod = load_inline(
                name=f"okc_ags6_{mode}_{htag}_sm{arch}",
                cpp_sources=CPP_SRC,
                cuda_sources=src,
                functions=["okc_run", "okc_set_pdl"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                                   *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
                                   f"-DOKC_FNST={4 if major >= 9 else 3}",
                                   *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
                verbose=False,
            )
            mod.okc_set_pdl(1 if PDL else 0)
            _HTAG_EXTS[htag] = mod
        with _EXT_LOCK:
            _EXTS[defines] = _HTAG_EXTS[htag]
    return _EXTS[defines]


# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of one lane: register R (0..3) is
# (h, j0) = (0,0) (1,0) (0,2) (1,2): rows g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the per-register rotation used by dq4().
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


# DQ7: a bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights (the kernel gets -DOKC_DQ7=1)
DQ7 = True


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                if DQ7:
                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28   # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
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
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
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
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


# KPERM3 (adapted from alygg77/okc-muse-spark-kernels, Apache-2.0): the WGS copies' K order inside every 256-K stage;
# must match the kernels' OKC_KPERM3 (its source default in this file)
KPERM3 = True


def _kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _pack_codes_nat(_kperm_codes(codes) if KPERM3 else codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j
    if KPERM3:  # the view's 7th dim is t (block 16 st + 4 t + j): [ub, st, q, warp, g, t, j, h] (alygg77 KPERM3)
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    else:
        s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, grp, warp, g, j, h (OKC_WGSSC2)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# the M >= 64 build when the scale bytes rule out the PRMT decode (the WGS kernel needs it): the mma.sync kernel
MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")


def _main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES


def _main128_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN128_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN128_DEFINES


def _main32_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN32_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN32_DEFINES


def _wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, MAIN128_DEFINES, MAIN32_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))


def _vj_prepare(weights):
    dev = weights["w13"].device
    lo, cnt = 0, 32
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    _keep_legacy_w = (not prmt) or (torch.cuda.get_device_capability(dev)[0] < 9) or DIAG
    _dw = torch.empty(16, dtype=torch.uint8, device=dev)
    state = {
        "w": [torch.cat(wA) if _keep_legacy_w else _dw,
              torch.cat(sA) if _keep_legacy_w else _dw,
              weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB) if _keep_legacy_w else _dw,
              torch.cat(sB) if _keep_legacy_w else _dw,
              weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),  # bf16 as given; the kernel forms 1 + w in FP32
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]) if _keep_legacy_w else _dw,
              torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]) if _keep_legacy_w else _dw,
              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]),
              torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt,
        "tiny1_scratch": _make_sub_scratch(dev, 4),
        "tiny_scratch": _make_sub_scratch(dev, 8),
        "mid_scratch": _make_sub_scratch(dev, 32),
        "scratch": _make_scratch(dev) if (_wgs_on() or __import__("os").environ.get("OKC_TOP3_ALL_SCRATCH") == "1") else _make_sub_scratch(dev, 8),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    del wA, sA, wB, sB
    if _wgs_on() or __import__("os").environ.get("OKC_TOP3_ALL_SCRATCH") == "1":  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        rowsAk = _kperm_rows(rowsA) if KPERM3 else rowsA  # KPERM3: phase A writes inter in phase B's K order
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsAk) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    for d in _active_vj_builds(state["sfx"]):
        _ext(d)
    torch.cuda.synchronize()
    if DIAG:
        _diag(state, weights)
    return state


MMAX_MAIN = 512
MMAX = 512
EMAX = MMAX * 8
JMAX = 32 + EMAX // 64 + 8
MAIN512_EXTRA = ()


def _active_vj_builds(sfx=("-DOKC_PRMTSC=1",)):
    raw = []
    if MAIN_DEFINES:
        raw.append(tuple(_main_defines(sfx)) + sfx)
        if MAIN512_EXTRA and sfx and "-DOKC_WGS=1" in tuple(_main_defines(sfx)):
            raw.append(tuple(_main_defines(sfx)) + tuple(MAIN512_EXTRA) + sfx)
    if MAIN128_DEFINES:
        raw.append(tuple(_main128_defines(sfx)) + sfx)
    if MAIN32_DEFINES:
        raw.append(tuple(_main32_defines(sfx)) + sfx)
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (sfx or "-DOKC_WGS=1" not in tuple(d)):
            raw.append(tuple(d) + sfx)
    seen = set()
    out = []
    for b in raw:
        key = tuple({x.split("=", 1)[0]: x for x in b}.values())
        if key not in seen:
            seen.add(key)
            out.append(b)
    return out


WGS_FIXF = 2 * 160 * 4 * 6144 + 2 * 160 * 4 + 176 * 16   # moe WGS_FIXF: stream-K fixups + doneAs after ybuf (zero between calls)
WGS_XROWS = EMAX + 8 * 176  # >= moe WGS_XROWS for FT_T >= 32 and JMAX=176


def _make_sub_scratch(dev, max_m):
    # Hermetically isolated scratch for non-WGS kernels (TINY/TINY2/MID): never touched by WGS or other tiers.
    em = max_m * 8
    sc = [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),
          torch.zeros(EMAX + em * 4096, dtype=torch.float32, device=dev),
          torch.zeros(max(64, em) * 4096, dtype=torch.bfloat16, device=dev)]
    sc[2].view(torch.int16)[:64 * 4096].fill_(-1)
    return sc


def _make_scratch(dev):
    sc = [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),  # counters + doneA (>= any build's JMAX) + ss copy 1
          torch.zeros(EMAX + EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
          torch.zeros((EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]  # inter, then WGS xA / xB
    sc[2].view(torch.int16)[:64 * 4096].fill_(-1)
    return sc


def _vj_kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    step = MMAX_MAIN if (sfx and "-DOKC_WGS=1" in tuple(_main_defines(sfx))) else 384
    sc = state["scratch"]
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfx)
        sc = state["tiny1_scratch"]
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _ext(tuple(TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
        sc = state["tiny_scratch"]
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
        sc = state["mid_scratch"]
    elif MAIN32_DEFINES and M <= MAIN32_MAX_M:
        ext = _ext(tuple(_main32_defines(sfx)) + sfx)
    elif MAIN128_DEFINES and M <= MAIN128_MAX_M:
        ext = _ext(tuple(_main128_defines(sfx)) + sfx)
    elif M > MMAX_MAIN and sfx and "-DOKC_WGS=1" in tuple(_main_defines(sfx)):
        ext = _ext(tuple(_main_defines(sfx)) + MAIN512_EXTRA + sfx)
        step = MMAX
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)
    for m0 in range(0, M, step):
        m1 = min(M, m0 + step)
        ext.okc_run(state["w"], sc, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# ---------------------------------------------------------------------------------------------- diagnostics
def _gen_input(bs, seed, dev):
    """Same distribution as the task's generate_input (normal dist, busiest-GPU relabel), written here."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=dev)
    z = torch.randn((256,), generator=gen, device=dev)
    u = torch.rand((256,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


def _time_graph(fn, reps=40):
    dev = torch.device("cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.add_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    del g
    return ts[len(ts) // 2], ts[0]


def _diag_bw(state):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    ext = load_inline(name=f"okc_bw_ags6_sm{arch}", cpp_sources="#include <torch/extension.h>\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",
                      cuda_sources=BW_SRC, functions=["bw_run"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = state["w"][0]
    nbytes = src.numel() * src.element_size()
    out = torch.zeros(4, dtype=torch.int32, device=src.device)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)
    names = {0: "ring16 1cta/sm", 1: "ring32 1cta/sm", 2: "occ 8cta/sm", 3: "cp.async 6x16KB", 4: "cp.async 10x16KB",
             5: "tma 6x16KB", 6: "tma 12x16KB", 7: "ring8 2cta/sm", 8: "tma 4x32KB", 9: "tma 12x8KB",
             10: "tma 6x16KB as 16x1KB", 11: "mix 4x32KB half tma", 12: "tma 4x16KB 2cta/sm", 13: "mix 3x36KB half tma",
             14: "tma 6x16KB + L2 pf 12 ahead", 15: "tma 5x36KB + L2 pf 9 ahead", 16: "tma 5x36KB",
             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",
             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}
    for mode in DIAG_BW_MODES:
        if mode >= 5 and mode != 7 and major < 9:
            continue
        ts = []
        for _ in range(5):
            flush.add_(1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ext.bw_run(src, out, mode, state["grid"])
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)


def _diag(state, weights):
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if DIAG_BW:
        try:
            _diag_bw(state)
        except Exception as ex:  # diagnostics must never break the run
            print(f"[diag-bw] failed: {ex}", flush=True)
    shapes = [1, 16, 32, 8, 128, 256]
    variants = {"main": tuple(MAIN_DEFINES)}
    variants.update(DIAG_VARIANTS)
    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_ext, [d for d in variants.values() if tuple(d) not in _EXTS]))
    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)
    lines = []
    for bs in shapes:
        d = _gen_input(bs, 1234 + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < 32)]).numel())
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, defs in variants.items():
            ext = _ext(defs)
            x = d["hidden_states"]
            idt = ids.to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)

            def fn():
                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, 0, 32, state["grid"])

            med, mn = _time_graph(fn)
            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")
        lines.append("  ".join(row))
        print("[diag] " + lines[-1], flush=True)
    # timeline of the main variant with debug timestamps
    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:
        ext = _ext(variants[dbgname])
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final", "ws_join", "gather"]
        for bs in shapes:
            d = _gen_input(bs, 1234 + bs, dev)
            x = d["hidden_states"]
            idt = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
            for _ in range(3):
                flush.add_(1)
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(state["w"], sc, x, idt, tw, out, 0, 32, G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k, n in enumerate(names):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)


# ===================== per-T dispatch & runtime A/B mode table =====================
_TOP3_ACTIVE_MODE = "ag_s6_default"
_HY_VJ_T = ((1, 32), (57, 1 << 30))


def _build_top3_modes():
    return {
        "ag_s6_default": dict(
            hy_vjt=((1, 8), (17, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=(), main32_max=0,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, gathb=3, pair=0, earlyw=0, cost=0, finfast=1, earlyfin=5),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Measured 5-seed winner A: TINY (TBREL=1) M=1..4 + TINY2 M=5..8 + S4 M=9..56 + WGSPAIR=0 (no 0x14F0) FINFAST=0 MMAX=384 for v16 & v32
        "oracle_p0_384": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Measured 5-seed winner B: TINY (TBREL=1) M=1..4 + TINY2 M=5..8 + S4 M=9..56 + WGSPAIR=0 FINFAST=0 MMAX=256 (LPT=1) for v16 & v32
        "oracle_p0_256": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=_wgs_defs(mmax=256, pair=0, earlyw=0, cost=0, finfast=0), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=512, main512_extra=(),
        ),
        # Measured 5-seed oracle hybrid: TINY M=1..4 + TINY2 M=5..8 + S4 M=9..56 + MMAX=384 FINFAST=0 at v16 + MMAX=256 FINFAST=1 WGSPAIR=0 at v32
        "oracle_p0_f256": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0), main128_max=132,
            main_defs=_wgs_defs(mmax=256, pair=0, earlyw=0, cost=0, finfast=1),
            mmax_main=256, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Single-launch WGMMA (WGSPDLFIN=0, DPCF=1, FT_T=32, GATHB=2, no WEFREE_LO/COST2) on d16 & d32 (M=9..32)
        "wgmma_d1632_1k_ft32": dict(
            hy_vjt=((1, 32), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=_wgs_defs(mmax=32, ft_t=32, gathb=2, wefree_lo=0, earlyw=0, cost=0, finfast=0, pair=0, pdlfin=0), main32_max=32,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Clean PDL WGMMA (WGSPDLFIN=1, FT_T=32, WGSNS=4, WGSNX=4, GATHB=2 STACK:0, no WEFREE_LO/COST2) on d16 & d32 (M=9..32)
        "wgmma_d1632_pdl_ft32": dict(
            hy_vjt=((1, 32), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=_wgs_defs(mmax=32, ft_t=32, ns=4, nx=4, gathb=2, wefree_lo=0, earlyw=0, cost=0, finfast=0, pair=0, pdlfin=1), main32_max=32,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Single-launch WGMMA (WGSPDLFIN=0, DPCF=1, FT_T=64, WGSNS=3) across ALL M (1..512 via TINY/TINY2 + MAIN32_1K + MAIN_PDL)
        "wgmma_d1632_1k_ft64": dict(
            hy_vjt=((1, 1 << 30),),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=_wgs_defs(mmax=64, wefree_lo=0, earlyw=0, cost=0, finfast=0, pair=0, pdlfin=0), main32_max=56,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Clean PDL WGMMA (WGSPDLFIN=1, FT_T=64, WGSNS=3) across ALL M (oracle_p0_384 MAIN extended down through M=9..56)
        "wgmma_d1632_pdl_ft64": dict(
            hy_vjt=((1, 1 << 30),),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=(), main32_max=0,
            main128_defs=(), main128_max=0,
            main_defs=_wgs_defs(mmax=None, pair=0, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Exact clean-bank baseline dispatch (for same-process debiased A/B on identical prepared weights/scratch)
        "bank_cln": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=_BANK_TINY_DEFINES, tiny_max=4,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=_wgs_defs(mmax=None, earlyw=0, cost=0, finfast=0), main128_max=132,
            main_defs=_wgs_defs(mmax=None, pair=1, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Isolated TINY2 ONLY on d1/v1 (M=1..8) + hy_c baseline on d16/d32 (S4) and v16/v32 (base WGS, DPCF=1 STACK:0)
        "tiny2_only_hyc": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=(), main128_max=0,
            main_defs=("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1"),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Isolated TINY2 on d1/v1 (M=1..8) + S4 everywhere else (M>=9)
        "tiny2_s4_all": dict(
            hy_vjt=((1, 8),),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=0,
            main32_defs=(), main32_max=0,
            main128_defs=(), main128_max=0,
            main_defs=(),
            mmax_main=512, main512_extra=(),
        ),
        # Isolated TINY2 on d1/v1 (M=1..8) + S4 on d16/d32 (M=9..56) + untouched bank_cln on v16/v32 (M>=57)
        "tiny2_bank_v1632": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=56,
            main128_defs=_wgs_defs(mmax=None, earlyw=0, cost=0, finfast=0), main128_max=132,
            main_defs=_wgs_defs(mmax=None, pair=1, earlyw=0, cost=0, finfast=0),
            mmax_main=384, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # Zero-risk free bank (WGSPAIR=0 on both v16 & v32): TINY2 M=1..8 + MMAX=256 LPT=1 + FINFAST=1; S4 at M=9..56
        "free_bank": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=0, earlyw=0, cost=0, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=0, earlyw=0, cost=0, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # Explicit WGSPAIR=0 isolated A/B preset (pair=0 on v16 & v32, MMAX=256 LPT=1, FINFAST=1, EARLYW=0, COST=0)
        "wgspair0": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=0, earlyw=0, cost=0, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=0, earlyw=0, cost=0, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # Explicit WGSPAIR=1 isolated A/B preset (pair=1 on v16 & v32, MMAX=256 LPT=1, FINFAST=1, EARLYW=0, COST=0, still 0x14F0-free)
        "wgspair1": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=1, earlyw=0, cost=0, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=1, earlyw=0, cost=0, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WGS v16/v32 upgrade (WGSPAIR=0 + EARLYW=1 + COST=1 + FINFAST=1 + MMAX=256 LPT=1); S4 at M=9..56
        "wgs_v1": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=0, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=0, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WGS v16/v32 upgrade with WGSPAIR=1 on both v16 & v32 (EARLYW=1 + COST=1 + FINFAST=1 + MMAX=256 LPT=1)
        "wgs_v1_pair1": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=1, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, pair=1, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WGS v16/v32 hybrid: WGSPAIR=0 at v16 (M<=132) + WGSPAIR=1 at v32 (M=133..256), both with MMAX=256 LPT=1 + EARLYW=1 + COST=1
        "wgs_v1_p01": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, pair=0, earlyw=1, cost=1, finfast=1), main128_max=132,
            main_defs=_wgs_defs(mmax=256, pair=1, earlyw=1, cost=1, finfast=1),
            mmax_main=256, main512_extra=("-DOKC_MMAX=512", "-DOKC_WGSNX=2"),
        ),
        # WGS v16/v32 upgrade with EARLYW=2 (both wproducer & xproducer start early) + COST=1
        "wgs_v2": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, earlyw=2, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, earlyw=2, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WGS v16/v32 upgrade with WEFREE_LO=1 + COST=2 + EARLYW=1
        "wgs_wefree": dict(
            hy_vjt=((1, 8), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=(), mid_max=16,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, wefree_lo=1, earlyw=1, cost=2, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, wefree_lo=1, earlyw=1, cost=2, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WS SKT=16 MID for decode 16 (M=9..24) + S4 for decode 32 (M=25..56) + WGS v1 for M>=57
        "ws16_s4d32": dict(
            hy_vjt=((1, 24), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=_mid_defs(skt=16, wsbopt=0, sksc2=0, wsblk=2), mid_max=24,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WS SKT=16 MID + WSBOPT=1 + SKSC2=1 + WSBLK=1 for decode 16 (M=9..24) + S4 d32 + WGS v1
        "ws16_wopt_s4d32": dict(
            hy_vjt=((1, 24), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=_mid_defs(skt=16, wsbopt=1, sksc2=1, wsblk=1), mid_max=24,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # WS SKT=16 MID extended through decode 32 (M=9..32) + WGS v1 for M>=57
        "ws16_d32": dict(
            hy_vjt=((1, 32), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=_mid_defs(skt=16, wsbopt=1, sksc2=1, wsblk=1), mid_max=32,
            main32_defs=(), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
        # Full Top-3 Stack: TINY2 (1..8) + WS SKT=16 MID (9..16) + MAIN32 FT_T=32 NS=4 (17..32) + MAIN256/512 (57+)
        "top3": dict(
            hy_vjt=((1, 32), (57, 1 << 30)),
            tiny_defs=(), tiny_max=0,
            tiny2_defs=_BANK_TINY2_DEFINES, tiny2_max=8,
            mid_defs=_mid_defs(skt=16, wsbopt=0, sksc2=0, wsblk=2), mid_max=16,
            main32_defs=_wgs_defs(mmax=32, ft_t=32, ns=4, nx=4, gathb=2, wefree_lo=1, earlyw=1, cost=2, finfast=1), main32_max=32,
            main128_defs=_wgs_defs(mmax=256, earlyw=1, cost=1, finfast=1), main128_max=256,
            main_defs=_wgs_defs(mmax=512, nx=2, earlyw=1, cost=1, finfast=1),
            mmax_main=512, main512_extra=(),
        ),
    }


_TOP3_MODES = _build_top3_modes()


def _parse_hy_vjt_env(spec: str):
    spec = spec.strip()
    if not spec:
        return ()
    ranges = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            hi = (1 << 30) if b.strip().lower() in ("inf", "max", "") else int(b.strip())
            ranges.append((int(a.strip()), hi))
        else:
            v = int(part)
            ranges.append((v, v))
    return tuple(ranges)


_L2PST2_DEFS = ('-DOKC_L2PST=1', '-DOKC_WGSREORD=0', '-DOKC_L2PST2=1', '-DOKC_L2P2X=1')  # [lane2] PST2 (pst2c + --wpost)


def _l2_pst2(cfg):
    """[lane2] PST2 on the mode's WGS builds for M >= 57 (main / main128); once (a re-applied mode keeps one copy)"""
    for k in ("main_defs", "main128_defs", "main32_defs"):
        d = tuple(cfg.get(k) or ())
        if "-DOKC_WGS=1" in d and "-DOKC_L2PST2=1" not in d:
            cfg[k] = d + _L2PST2_DEFS
    return cfg


def _top3_set_mode(mode=None, prebuild=False, **overrides):
    """Switch dispatch & kernel defines in-process without re-preparing weights/scratch."""
    global _TOP3_ACTIVE_MODE, _HY_VJ_T
    global TINY_DEFINES, TINY_MAX_M, TINY2_DEFINES, TINY2_MAX_M, MID_DEFINES, MID_MAX_M
    global MAIN32_DEFINES, MAIN32_MAX_M, MAIN128_DEFINES, MAIN128_MAX_M, MAIN_DEFINES, MMAX_MAIN, MAIN512_EXTRA
    if mode is not None:
        if mode not in _TOP3_MODES:
            raise ValueError(f"Unknown mode {mode!r}; valid: {sorted(_TOP3_MODES)}")
        cfg = dict(_TOP3_MODES[mode])
        _TOP3_ACTIVE_MODE = mode
    else:
        cfg = dict(
            hy_vjt=_HY_VJ_T,
            tiny_defs=TINY_DEFINES, tiny_max=TINY_MAX_M,
            tiny2_defs=TINY2_DEFINES, tiny2_max=TINY2_MAX_M,
            mid_defs=MID_DEFINES, mid_max=MID_MAX_M,
            main32_defs=MAIN32_DEFINES, main32_max=MAIN32_MAX_M,
            main128_defs=MAIN128_DEFINES, main128_max=MAIN128_MAX_M,
            main_defs=MAIN_DEFINES, mmax_main=MMAX_MAIN, main512_extra=MAIN512_EXTRA,
        )
    cfg.update(overrides)
    cfg = _l2_pst2(cfg)
    _HY_VJ_T = tuple(cfg["hy_vjt"])
    TINY_DEFINES = tuple(cfg["tiny_defs"])
    TINY_MAX_M = int(cfg["tiny_max"])
    TINY2_DEFINES = tuple(cfg["tiny2_defs"])
    TINY2_MAX_M = int(cfg["tiny2_max"])
    MID_DEFINES = tuple(cfg["mid_defs"])
    MID_MAX_M = int(cfg["mid_max"])
    MAIN32_DEFINES = tuple(cfg["main32_defs"])
    MAIN32_MAX_M = int(cfg["main32_max"])
    MAIN128_DEFINES = tuple(cfg["main128_defs"])
    MAIN128_MAX_M = int(cfg["main128_max"])
    MAIN_DEFINES = tuple(cfg["main_defs"])
    MMAX_MAIN = int(cfg["mmax_main"])
    MAIN512_EXTRA = tuple(cfg["main512_extra"])
    if prebuild:
        import concurrent.futures
        builds = _active_vj_builds(("-DOKC_PRMTSC=1",))
        if builds:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(builds)) as ex:
                for f in [ex.submit(_ext, b) for b in builds]:
                    f.result()
    return _TOP3_ACTIVE_MODE


def _apply_top3_env():
    env = __import__("os").environ
    mode = env.get("OKC_TOP3_MODE", "ag_s6_default").strip() or "ag_s6_default"
    _top3_set_mode(mode, prebuild=False)
    ov = {}
    if "OKC_HY_VJT" in env:
        ov["hy_vjt"] = _parse_hy_vjt_env(env["OKC_HY_VJT"])
    if "OKC_MID_MAX" in env:
        mm = int(env["OKC_MID_MAX"])
        ov["mid_max"] = mm
        if mm <= 0:
            ov["mid_defs"] = ()
    if any(k in env for k in ("OKC_MID_SKT", "OKC_MID_WOPT", "OKC_MID_SKSC2", "OKC_MID_WSBLK", "OKC_MID_NS", "OKC_MID_WSX1R")):
        wopt = int(env.get("OKC_MID_WOPT", "0"))
        ov["mid_defs"] = _mid_defs(
            skt=int(env.get("OKC_MID_SKT", "16")),
            wsbopt=wopt,
            sksc2=int(env.get("OKC_MID_SKSC2", str(wopt))),
            wsblk=int(env.get("OKC_MID_WSBLK", "1" if wopt else "2")),
            ns=int(env["OKC_MID_NS"]) if "OKC_MID_NS" in env else None,
            wsx1r=int(env.get("OKC_MID_WSX1R", "0")),
        )
    if "OKC_MAIN32_MAX" in env:
        m32 = int(env["OKC_MAIN32_MAX"])
        ov["main32_max"] = m32
        if m32 <= 0:
            ov["main32_defs"] = ()
    if any(k in env for k in ("OKC_EARLYW", "OKC_WGS_COST", "OKC_WEFREE", "OKC_FINFAST")):
        ew = int(env.get("OKC_EARLYW", "1"))
        wc = int(env.get("OKC_WGS_COST", "1"))
        wf = int(env.get("OKC_WEFREE", "0"))
        ff = int(env.get("OKC_FINFAST", "1"))
        ov["main128_defs"] = _wgs_defs(mmax=256, wefree_lo=wf, earlyw=ew, cost=wc, finfast=ff)
        ov["main_defs"] = _wgs_defs(mmax=512, nx=2, wefree_lo=wf, earlyw=ew, cost=wc, finfast=ff)
        if ov.get("main32_defs", MAIN32_DEFINES):
            ov["main32_defs"] = _wgs_defs(mmax=32, ft_t=32, ns=4, nx=4, gathb=2, wefree_lo=1, earlyw=ew, cost=(2 if wc else 0), finfast=ff)
    if ov:
        _top3_set_mode(None, prebuild=False, **ov)


_apply_top3_env()


def _hy_vj_ok(weights):
    w13, w2 = weights["w13"], weights["w2"]
    return (w13.dim() == 3 and w13.shape[0] >= 32 and tuple(w13.shape[1:]) == (8192, 2048)
            and w2.dim() == 3 and tuple(w2.shape[1:]) == (4096, 2048)
            and weights["post_norm_w"].dtype == torch.bfloat16
            and weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32)


def prepare(weights):
    __import__("gc").collect()
    st = _s4_prepare(weights)
    if _hy_vj_ok(weights):
        st["hy_vj"] = _vj_prepare(weights)
    return st


def kernel_fn(data, weights):
    cfg = data["config"]
    M = data["hidden_states"].shape[0]
    vj = weights.get("hy_vj")
    if (vj is not None and any(lo <= M <= hi for lo, hi in _HY_VJ_T) and cfg["local_start"] == vj["lo"]
            and cfg["local_count"] == vj["cnt"] and cfg["top_k"] == 8 and cfg["d_hidden"] == 4096
            and cfg["d_expert"] == 4096):
        return _vj_kernel_fn(data, vj)
    return _s4_kernel_fn(data, weights)


def _hy_prebuild():
    """Compile at import, in parallel, S4's nv4 extension and the active preset's deduplicated vjeux builds."""
    import concurrent.futures
    builds = _active_vj_builds(("-DOKC_PRMTSC=1",))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(builds) + 2) as ex:
        futs = [ex.submit(_rd_ext), ex.submit(_nv4_ext)] + [ex.submit(_ext, b) for b in builds]
        for f in futs:
            f.result()


_hy_prebuild()
