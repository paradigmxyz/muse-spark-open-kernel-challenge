# okc: problem=muse_bf16_proj
# v04 (proj-router r3, 2026-10-31): router m32 -> _i33rs_ MODE 6 (1, 2, 8, 6): no cluster; an aux warp zeroes 1/G of out + takes one
#   monotonic release ticket at t=0, CTA smem reduce over the 8 warps, red.add.v4 after all G=128 tickets (bounded wait).
# p1 (proj-int 2026-10-31): pruned fallback-only units (never the served route at any m; reachable only as _pg_ guard
#   fallbacks): m12 (_mk_/_m2_/_tc_/_g12_), ll (_ll_/_llk_/_llf_), ccl (_ccl_/_cclr_/_l6f_/_l6k_), _sp256_, duo_r/duo_s, w4.
#   Their base routes now fall back to stock. Every served route and kernel is unchanged.
# p2 (proj-int): + PI layer (team integration layer inside the _pg_ guard) + unit _dsg_ qkv_gate m8 (decode-layer t8sg harvest).
# p3 (proj-int): pruned _wsu_ (qkv m8 now _dsg_; guard fallback = T8 _t8sg_) and base g9w6 (_w6_, fallback-only).
# c22 (item31-hs-integ4): c22a + router m97-512 -> 'rk' (item14 rk unit / item4 C14b cfgs / item11-ofat bands; credit item4,
#   item11, item14, item33). FP32-atomic split-K: WARN-only (determinism) under OFFICIAL_RULES; H200 in-job A/B sqw x1.03-1.10 vs rd.
# c22a (item31-hs-integ4): c20 + PGO layer: the _pg_ guard demotes only on OFFICIAL_RULES BLOCKING classes (lossless/D-011
#   one-hot +-1, 2^40-spike pairs + sweep; official tolerance); BF16-max / FTZ / determinism probes are WARN-only (state['pg_warn']).
# c20 (item31-hs-integ3, 2026-10-29): official-rules arena line. router m1 -> c16 _r24_ (2-term hi/lo, verbatim c16 unit),
#   m4-8 -> c16 C6 _rqs_ [1,2,8,16]; C17 _rt1_ m2 / _efm_ m3 only. item13 order-robust cancellation fix: base qkv_gate/pooler
#   m2-7, m10-15 (unscored, mma12 placeholder class) -> stock (as c16b unpooler). Scored/nearby m keep their routes.
# c18b (item31-hs-integ, ARENA): c17f + _rt1_ m1-2 (hs-rtr1 final cfg) + no L2-retention hint (wsk x -> evict_normal; dead w11 prefetch plain)
# rt1 (item31-hs-rtr1): C17 router m1-2 _efr_ -> _rt1_ {"1": [1024, 1, 1, 1, 4, 0, 1], "2": [512, 2, 2, 1, 2, 0, 0]} (bit-permuted exact FP32 W, int-built FP64 operands)
# c16c (item31 owner, 2026-10-29 01:00Z): root RULINGS-2026-10-29 #3 -> router m1-8 on the exact FP32-weight GEMV duo_r
#   (2-term hi/lo r24 m1 and _rqs_ m4-8 routes removed; m>=9 hi/lo unchanged, as stock).
# c17a (item31-hs-integ): c16c + item31-hs-o skk 'I' layout: o128 sk64x128k64s1w4st6I, o256 sk128x128k64s1w4st5I (sksx o256 too)
#   c17t: dead unit _r24_ (router m1 2-term, unrouted since c16c) and dead unit _t8b3_ (T8 router r24/rb3, no routes) removed for the 1 MB budget
# c17b (item31-hs-integ): c17t + C17 layer: router m3-8 -> strict exact-FP32 unit _efr_ (item31-hs-rtr, FP64 FMA/reduce) inside _pg_
# c17d (item31-hs-integ): C17 router m3-8 unit -> _efm_ (FP64 mma.m8n8k4 split-K 4-CTA cluster; B200 m8 5.18 vs _efr_ 7.82 us)
# c17e (item31-hs-integ): router m1-2 duo_r -> _efr_ (RN-exact FP64; H200 gate-5 failed duo_r m1 on cancellation sets);
#   _efm_ self-check tolerance relative to RN_fp32(FP64 ref) (subnormal-W sets no longer drop the unit)
# c17f (item31-hs-integ): _efm_ cfg NT256 x 8-CTA cluster (H200 evj in-job m8 5.93 vs NT512/S4 8.65, efr 7.79, r8u 6.62, duo 11.53)
# c16b (item31 owner, 2026-10-28 23:20Z): unpooler m2-7 and m10-15 routed to stock up front (item28 I32ad exact-cancellation fixture
#   failed m12 at unpooler m2/m5 on planted weights; on judge weights the _pg_ guard already demoted exactly these m to stock).
# item31-merge cand (C6T13) = item31 C6T12 (cycle-13, sha 5714a45d, H200 cue 1.505) with:
#   - REMOVED unit _c11tq_ (qkv m33 FP32 red.add arithmetic-output atomics; item20 FAIL class on itj/ono/tih): qkv m33 -> base
#   - NEW unit layer C6T13 (inside the _pg_ prepare-time lossless guard): routes [('_m1x_', 'o', 1, 1, ['s16', 2, 8, 351]), ('_i33rs_', 'router', 9, 9, 'rs2'), ('_i33rs_', 'router', 16, 17, 'rs2'), ('_i33rs_', 'router', 32, 33, 'rs2'), ('_zpu_', 'unpooler', 32, 32, 'ux2'), ('_q3c_', 'qkv_gate', 18, 32, {'BN': 64, 'BK': 64, 'S': 3, 'num_warps': 4, 'num_stages': 8, 'LAYOUT': 1}), ('_qx8u_', 'qkv_gate', 17, 17, ['3.1.2.2.8.1.4.5.0.1.2']), ('_qx8u_', 'qkv_gate', 33, 33, ['5.1.4.1.8.2.4.3.1.2.2']), ('_olat_', 'o', 8, 8, [1, 1, 8, 1, 0, 1, 1]), ('_olat_', 'o', 16, 16, [1, 1, 8, 1, 0, 1, 2])]
#     _m1x_ = item4-m1x leaf (CREDIT item33 b-gemv1 v8 s16 kernel + item31-m1bw S12L PRMT-LUT exact-zero decode, no placeholder,
#             exact original-bf16 side list; packaged by item4); H200 evidence o m1: item4 def/jvt/vyq 5.10/5.06/5.02 us vs C6T12 5.58/5.56
#     _olat_ = item4-olat (CREDIT item4: sl12-lineage skinny GEMM, escapes patched to original bits in register, fixed-order reduce)
#             H200 evidence o m8 5.58/5.51/5.40 vs 5.70/5.76, o m16 5.73/5.60/5.58 vs 5.83/5.79 (def/jvt/vyq vs cue/ykm)
#     _i33rs_ = item33-b-router-small v2 (CREDIT item33: own CUDA FP32 router, hi/lo BF16 pair, W read once, cluster fixed-order
#             reduce, int arrival counters only; no codec), copied from item33 jab/ono I8 with its unit cfgs; H200 r8/r32 ~4.3/5.1 us
#             vs C6T12 _rqs_ 4.68/5.55 (ono/tih/itj/jab vs cue/ykm)
#   - FIX (credit item4 C13t): T8 _t8lt_ globals were unprefixed (packing bug) -> pooler m128 _t8lt_ route was dead (silent
#     lt5 fallback); item4 H200 after the fix: pooler m128 20.7-20.8 us (def/jvt/vyq) vs C6T12 22.1-22.6 (cue/ykm/hym)
#   - (cand-04+) DROPPED _fd32_: unpooler m32 served by the T8 _t8sg_ entry with fd32's geometry {'R': 2, 'WK': 4, 'ST': 2,
#     'STX': 2, 'XLD': 2} exactly as item4 C9S3 (bitwise == fd32 on B200, item4 job cho; H200 def/jvt 16.1-16.7 vs 16.2-16.7 us)
#   - (cand-05+) NEW _qx3u_ qkv_gate m17 / m33 (NEARBY shapes; item31-qkv cand_c6t unit: lossless 12-bit exact-bits decode, escapes
#     patched into A registers, cluster-DSMEM split-K fixed order; derived from item4-s-wsplit) H200 jwm (q32 batch): m17 11.06 vs
#     14.53, m33 13.71 vs 15.44 us (frozen v8 leaf; this packaged unit = item31-qkv cand_c6t version, H200 x1.18-1.20 / x1.12)
#   - (cand-06) _qx8u_ replaces _qx3u_: the exact v8 (qx8) leaf measured in H200 jwm (q32 batch arm qx3-n1733: m17 11.06 vs 14.53,
#     m33 13.71 vs 15.44 us), packaged with item4-pack mkunit.py (credit item4) -- same cfgs, no importlib/sys.modules
#   - (cand-07) NEW _q3c_ qkv_gate m18-32 (item31-fixup: champion g9w6 K loop + cluster-DSMEM one-way st.async.v4 push to the
#     owner rank, owner-mbarrier, rank-order FP32 sum = g9w6's order; no atomics, no global workspace); B200 v2 m32 13.8 -> 10.9 us;
#     H200 ghe (fixup q3h2 bench vs g9w6 14.25 us): BK128/S3/st5 12.85 (x1.109), BK64/S3/st8 12.49 (x1.149, cand-08 cfg)
#   - (cand-09) NEW _ltsu_ pooler m256 = item31-ltsweep pinned cuBLASLt key L1 66-18-1-0-0-0-35-0-2 (transposed-W copy, no
#     split-K, CUBLAS_COMPUTE_32F; own cuBLASLt leaf; removed by NOCT); H200 zgt paired vs C6T12: 24.61 vs 25.86 us x1.046 CI[1.030,1.062];
#     workspace limit 32 MB (cand-10; the leaf's 256 MB cost ~3% on every shape on B200: kvj/mpm 1.284/1.288 vs fsv 1.329)
#   - (cand-11) _i33wk_ (qkv m128) NOT included: latent race in its split-K "partials ready" cluster barrier (arrive.relaxed
#     + wait.acquire, no release; reported by item33-integrator 08:54Z; fixed version measured slower than clsk) -> qkv m128 = clsk
#   - (cand-12) router m8 back on C6 _rqs_ (item31-rfast): H200 rqs 4.69/4.66/4.47 (cue/ykm/hym) vs _i33rs_ 4.66/4.89 (xzs/uem)
#   - (wkfix) NEW _i33wkf_ qkv_gate m128/136 = item33 b-wsk-sync v2 leaf (CREDIT item33: b-wgmma-splitk v5 wsk code + correct
#     split-K sync: st.async push of FP32 partials + owner mbarrier complete_tx / try_wait.acquire.cluster; fixed rank-order sum)
#   - DROPPED units _ssl_ (o m8/9/16; o8/16 now olat, o9 -> base) and _rq3_ (router fallback behind _rqs_) for the 1 MB budget
#   - (cand-14) NEW _zpu_ unpooler m32 "ux2" (item31-d32b zp: smwz-family S12L 12-bit, x stage shared by a warp pair; strict
#     guard in prepare); H200 d32b ucr/qvm/kzv 16.45-16.50 vs smwz 17.0-17.17 us (vs our T8 route: in-job A/B pending)
#   - DROPPED units _ssl_ (o m8/9/16; o8/16 now olat, o9 -> base) and _rq3_ (router fallback behind _rqs_) and _fd32_ (see above) for the 1 MB budget
#   - lossless re-indentation (1 space/level, comments dropped; ast.dump identical to the composed source) to fit < 1 MB
# CREDITS: item4 (C6s strict base, units su16/fd32/ssl/wsu/rq3/sp256/ltl7 packaging, m1x, olat), item29 (proj-skinny base, sg12),
#   item32 (_ltl7_ cuBLASLt layout key), item33 (b-gemv1, router-small), item31 (segz/S12L, r24, rdet/rqs, smwz, _pg_ guard).
# item31-smwz (C6T9): + unit _smwz_ = item31-m32smx smw kernel (16/8 warps split K in one CTA, warp-private cp.async W+x rings, mma.sync, fixed-order smem reduce; S=1, deterministic) made STRICT with item31-m1bw's S12L exact-zero decode (escapes -> A operand exactly +0.0; escape weights contribute only fmaf(x, w_orig) in-loop; no placeholder) | routes [["pooler", 32, 32, "pw16"], ["pooler", 33, 33, "pw16m5r1"]]
# item31-rfast v2: + C6 unit _rqs_ (rq3 with st.async + owner-mbarrier phase 2, no 2nd cluster barrier; same summation order)
#   routes [[4, 8, [1, 2, 8, 16]], [9, 16, [2, 1, 8, 8]], [17, 32, [4, 1, 16, 4]], [33, 40, [5, 1, 16, 4]]]; C6 kernel_fn falls through to the next matching unit route (_rq3_) when a unit drops an m
# item31-rfast (2026-10-27): rdet candidate + C6 _rq3_ router routes [[4, 8, [2, 8, 16]], [9, 16, [1, 8, 8]], [17, 32, [1, 16, 4]], [33, 40, [5, 1, 16, 4]]]
#   (rq3 widened: explicit-MT cfgs; MT 5 = m33-40 replaces rd there: B200 5.8 us vs rd 7.4-7.8 / rk 6.9; MT 3 cases)
# item31-rdet (2026-10-27): DETERMINISTIC, FTZ-FREE ROUTER at every m. Changes vs cycle-12 C6T5G2 (c1c10478):
#   * C6 unit _rq3_ (item4 rq3: own CUDA, cluster-DSMEM split-K summed in rank order) widened: m4-8 [2,8,16] (= its m8 cfg),
#     m9-16 [1,8,8] (= its m9/m16 cfg), m17-32 [1,16,4] (new); was m8/9/16 only.
#   * base router routes rk / w4 (FP32 red.add atomics: run-to-run nondeterministic, subnormals flushed) -> rd
#     (item31-rdet: rk's tl.dot tiles; partial tiles -> workspace; one int32 acq_rel arrival per CTA; one-wave
#     barrier; CTA s sums slice s over the S partials in a compile-time fixed order; plain FP32 adds); rcat m513-1024
#     RED 1 (atomics) -> RED 0 (fixed-order last-arriver partial sum).
#   * _pg_ guard: the router is now checked like the BF16 layers (m 1..300: one-hot power-of-two rows bit-exact vs a*W or
#     a*(hi+lo), subnormal outputs never flushed, dense rel-L2 <= 2e-5, 3 replays bitwise) and demoted (unit dropped ->
#     base, else SGLang stock router math) on any miss.
# item4 sprint composed candidate C6T5 (item4-pack composer, /shared/item4/sprint/compose/compose_c3.py)
# base: /shared/item4/sprint/strict/C6s/solution.py sha256 156de8b13f6320df73b95bcfac5064a4897631bf1d5526927d63cdf773df4012 -- item4 strict C6s v2 (sha 156de8b1, H200 v2 rox 1.511/1.381)
# unit _segz_: item31-fmt11 seg m=1 GEMV S12z (own CUDA via load_inline; W.view(8N,K/8) segment trick; original bf16 operands via rebias IADD; escapes decode to exactly +0.0 and are added exactly from an original-bit side list; scale 1; no placeholder; unit-drop fallback = generic stock; S12 code = item4-lossless LEAF3 / s-qkv1 q1 layout) | evidence: B200 vs C6T2 (ytm): S12z qkv1 W4 x0.981, unp1 W8 x1.02, o1 P2W2 x0.946, pooler1 W4 x0.935 (pooler1 routed because C6s's sg12 pooler1 FAILS item32's tiny-column + spike audits: B200 sow/huo); strict per root 15:05Z; o1 = S12z shared-mask one-warp row pairs (VPC4): B200 ekl vs C6T4G x1.058 [1.027,1.075] | routes [['pooler', 1, 1, {'fmt': '12z', 'NWARP': 4}], ['qkv_gate', 1, 1, {'fmt': '12z', 'NWARP': 4}], ['unpooler', 1, 1, {'fmt': '12z', 'NWARP': 8}], ['o', 1, 1, {'fmt': '12y2', 'per_layer': {'o': {'NWARP': 1, 'NPAIR': 1, 'VPC': 4}}}]]
# unit _segz_ (+ item31-m1bw S12L, cycle-12 follow-up): m=1 routes on S12L = S12z's window / escapes / low bytes with the hi bytes from a PRMT table lookup (8-byte LUT {0, h0+1..h0+7}; code 0 = escape -> hi byte 0x00, low byte 0 -> EXACTLY +0.0, no zero-mask ops: 7 instead of 13 ALU ops per 8 weights) + fast epilogue (exact escape products x*w_orig join the lane partials, one transposed 5-SHFL butterfly, NWARP 1 stores from lanes 0/16; fixed order, FP32, deterministic) | routes [('pooler', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('qkv_gate', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('unpooler', 1, 1, {'fmt': '12L', 'NWARP': 4, 'SP': 1025}), ('o', 1, 1, {'fmt': '12L', 'SP': 1025, 'per_layer': {'o': {'NWARP': 1, 'NPAIR': 1, 'VPC': 4}}})]
# item4 sprint composed candidate C6 (item4-pack composer, /shared/item4/sprint/compose/compose_c3.py)
# base: C5_solution.py sha256 f888023d559da870b3be14b3646ecc127474a5c34ed0dccdc1a022e97f5fc752 -- C5 = s-pertile cand_c4 (C4 + s-pertile rows o17/o33/o256/qkv32/unp1/unp33; H200 v2 enn x1.4873 / x1.3658; cycle-10 early submission)
# unit _su16_: item4-s-unp16 leaf6 u12 (own CUDA: TMA weight ring, lossless 12-bit, mma.sync) | evidence: H200 batch12b item4-1027063350-prn vs C4: unpooler m17 su16s-mt3-il-s4 x1.031 [1.016,1.047] 0 wrong | routes [['unpooler', 17, 17, [3, 4, 2, 4, 4, 0, 3, 0, 1]]]
# unit _fd32_: item4-f-dec32 leaf1 (item29-b2 sg12 lossless Gluon kernels, x-reuse geometry R2) | evidence: prn vs C4: unpooler m32 fd32-u-r2w4s22x2 x1.061 [1.045,1.077] 0 wrong | routes [['unpooler', 32, 32, {'R': 2, 'WK': 4, 'ST': 2, 'STX': 2, 'XLD': 2}]]
# unit _ssl_: item4-s-slice leaf3 sl12 (own CUDA lossless 12-bit, o layer m<=16) | evidence: prn vs C4: o m8 sslice-o-mt1 x1.077 [1.056,1.093]; o m9 / m16 sslice-o-mt2 x1.068 [1.052,1.092] / x1.042 [1.026,1.061]; 0 wrong | routes [['o', 8, 8, [1, 1, 8, 1, 0, 1, 1]], ['o', 9, 9, [1, 1, 8, 1, 0, 1, 2]], ['o', 16, 16, [1, 1, 8, 1, 0, 1, 2]]]
# unit _wsu_: item4-s-wsplit leaf4 ws (own CUDA lossless 12-bit + cluster-DSMEM split-K; item31-wsx: escapes made exact by XOR-patching the decoded A registers to the original bf16 bits before the mma, no placeholder) | evidence: prn vs C4: qkv m8 ws8-1.1.2.2.8.2.4.0.5 x1.055 [1.040,1.071]; qkv m16 ws16-2.1.1.4.4.1.4.0.5 x1.054 [1.039,1.070]; qkv m9 ws16-2.2.1.4.4.2.4.0.3 x1.044 [1.026,1.059]; 0 wrong | routes [['qkv_gate', 8, 8, '1.1.2.2.8.2.4.0.5']] (item31-wsx: exact routes kept where they beat the C4 base on B200 v2)
# unit _rq3_: item4-router rq3 (own CUDA FP32 router, hi/lo BF16, cluster split-K; technique studied in v18) | evidence: prn vs C4: router m8 r2s8w16 x1.052 [1.033,1.068]; m9 / m16 r1s8w8 x1.051 [1.035,1.066] / x1.058 [1.041,1.079]; 0 wrong, deterministic | routes [['router', 8, 8, [2, 8, 16]], ['router', 9, 9, [1, 8, 8]], ['router', 16, 16, [1, 8, 8]]]
# item4 sprint composed candidate C4 (item4-pack composer, /shared/item4/sprint/compose/compose_c3.py)
# base: base_002.py sha256 dd37f0cedd68f2af451f211d4cbc022ad295a7c1f392355245c0699672900904 -- item29 proj-skinny-002 (= c16m2single + T8 sg12 on 17 exact-m bands + b3 router m8-16 + T8 ltx pooler m128; H200 v2 cmv x1.4763 / x1.3648)
# unit _sp256_: item4-s-pool256 ltx: cuBLASLt W^T row-major presentation + explicit FP32-clean algorithm key (own host-library code; technique studied in NathenFernandes/muse-bf16-proj v18) | evidence: H200 item4-1027001448-eri: pooler m256 L3E0:66-18-1-0-2-4-35-0-2 27.15 vs 29.09 us x1.071 [1.065,1.076] paired vs c16m2 kernel_fn, 0 wrong, bit-deterministic; m128 x1.023 marginal -> not routed | routes [['pooler', 256, 256, 'L3E0:66-18-1-0-2-4-35-0-2']]
# T8 proj-skinny composed candidate C3 (own code only): item4 c16m2 single + T8 b2 sg12 (own Gluon lossless-12-bit GEMV,
# v18 techniques re-implemented; 17 exact-m bands incl. the o layer, configs from in-job H200 sweeps luc/ufk) + T8 b3 router
# (rb3: lossless 12+12-bit hi/lo, cluster-ordered split-K, m8-16) + T8 ltx (our cuBLASLt search, W^T-packed) at pooler m128.
# base: c16m2single.py sha256 c2b262eaaa7311601319e6be69513fa3372e270b4fadeadc7bd50089c2e040c3
import math
import os
import types as _types
from typing import TypedDict
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.tools.tensor_descriptor import TensorDescriptor
try:
 from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _stock_gemm
except Exception:
 def _stock_gemm(x, w, b):
  return F.linear(x, w, b)
class Weights(TypedDict):
 qkv_gate: torch.Tensor
 o: torch.Tensor
 pooler: torch.Tensor
 unpooler: torch.Tensor
 router: torch.Tensor
class Config(TypedDict):
 m: int
 n: int
 k: int
 layer: str
class Inputs(TypedDict):
 x: torch.Tensor
 config: Config
_rc_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_rc_N_OUT, _rc_K_DIM = 256, 8192
_rc_WS_ROWS = 1024
_rc_PART_FLOATS = 1 << 22
_rc_N_CNT = 4096
_rc_N_SLOTS = 32
@triton.jit
def _rc__fence(dummy, INTERP: tl.constexpr):
 if not INTERP:
  tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.b32 $0, $1;", "=r,r", [dummy], dtype=tl.int32,
   is_pure=False, pack=1)
@triton.jit
def _rc__rcat_kernel(xa, wa, wb, out_ptr, wsz_ptr, wsp_ptr, cnt_ptr, M, stride_xm,
 N: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr, S: tl.constexpr,
 BM: tl.constexpr, BN2: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr, RED: tl.constexpr,
 MODE: tl.constexpr, TMA: tl.constexpr, INTERP: tl.constexpr):
 BN: tl.constexpr = BN2 // 2
 pid_n = tl.program_id(0)
 pid_m = tl.program_id(1)
 pid_s = tl.program_id(2)
 rm = pid_m * BM + tl.arange(0, BM)
 rk = tl.arange(0, BK)
 m_mask = rm < M
 k0 = pid_s * K_SPLIT
 if MODE == 0:
  WR: tl.constexpr = BN2
 else:
  WR: tl.constexpr = BN
 rw = pid_n * WR + tl.arange(0, WR)
 if not TMA:
  x_ptrs = xa + rm[:, None] * stride_xm + (k0 + rk)[None, :]
  wa_ptrs = wa + rw[:, None] * K + (k0 + rk)[None, :]
  wb_ptrs = wb + rw[:, None] * K + (k0 + rk)[None, :]
 if SWAP:
  acc_a = tl.zeros((WR, BM), dtype=tl.float32)
  acc_b = tl.zeros((WR, BM), dtype=tl.float32)
 else:
  acc_a = tl.zeros((BM, WR), dtype=tl.float32)
  acc_b = tl.zeros((BM, WR), dtype=tl.float32)
 for kk in range(0, K_SPLIT, BK):
  if TMA:
   xt = xa.load([pid_m * BM, k0 + kk])
   ta = wa.load([pid_n * WR, k0 + kk])
  else:
   xt = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
   ta = tl.load(wa_ptrs)
  if INTERP:
   xt = xt.to(tl.float32)
   ta = ta.to(tl.float32)
  if SWAP:
   acc_a = tl.dot(ta, tl.trans(xt), acc_a)
  else:
   acc_a = tl.dot(xt, tl.trans(ta), acc_a)
  if MODE == 2:
   if TMA:
    tb = wb.load([pid_n * WR, k0 + kk])
   else:
    tb = tl.load(wb_ptrs)
   if INTERP:
    tb = tb.to(tl.float32)
   if SWAP:
    acc_b = tl.dot(tb, tl.trans(xt), acc_b)
   else:
    acc_b = tl.dot(xt, tl.trans(tb), acc_b)
  if not TMA:
   x_ptrs += BK
   wa_ptrs += BK
   wb_ptrs += BK
 if MODE == 0:
  if SWAP:
   acc2 = tl.trans(acc_a)
  else:
   acc2 = acc_a
  hi, lo = tl.split(tl.reshape(acc2, (BM, BN, 2)))
  acc = hi + lo
 else:
  if SWAP:
   acc = tl.trans(acc_a + acc_b)
  else:
   acc = acc_a + acc_b
 rn = pid_n * BN + tl.arange(0, BN)
 o_ptrs = out_ptr + rm[:, None] * N + rn[None, :]
 o_mask = m_mask[:, None] & (rn[None, :] < N)
 if S == 1:
  tl.store(o_ptrs, acc, mask=o_mask)
 else:
  tile = pid_m * tl.num_programs(0) + pid_n
  if RED == 1:
   z_ptrs = wsz_ptr + rm[:, None] * N + rn[None, :]
   tl.atomic_add(z_ptrs, acc, mask=o_mask, sem="relaxed", scope="gpu")
  elif RED == 2:
   tl.store(o_ptrs, acc, mask=o_mask)
  else:
   MP = tl.num_programs(1) * BM
   p_ptrs = wsp_ptr + (pid_s * MP + rm)[:, None] * N + rn[None, :]
   tl.store(p_ptrs, acc, mask=o_mask)
  if RED != 2:
   _rc__fence(rm, INTERP)
   tl.debug_barrier()
   prev = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
   if prev == S - 1:
    _rc__fence(rm, INTERP)
    if RED == 1:
     tot = tl.load(z_ptrs, mask=o_mask, other=0.0, cache_modifier=".cg")
     tl.store(z_ptrs, tl.zeros((BM, BN), dtype=tl.float32), mask=o_mask)
    else:
     tot = tl.zeros((BM, BN), dtype=tl.float32)
     for s in range(0, S):
      pp = wsp_ptr + (s * MP + rm)[:, None] * N + rn[None, :]
      tot += tl.load(pp, mask=o_mask, other=0.0, cache_modifier=".cg")
    tl.store(o_ptrs, tot, mask=o_mask)
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
def _rc_prepare_router(router_w: torch.Tensor):
 r = router_w.contiguous().float()
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 n, k = r.shape
 wcat = torch.stack([hi, lo], dim=1).reshape(2 * n, k).contiguous()
 dev = r.device
 return {"wcat": wcat, "hi": hi.contiguous(), "lo": lo.contiguous(),
  "wsz": torch.zeros(_rc_N_SLOTS * _rc_WS_ROWS * n, dtype=torch.float32, device=dev),
  "wsp": torch.zeros(_rc_PART_FLOATS, dtype=torch.float32, device=dev),
  "cnt": torch.zeros(_rc_N_SLOTS * _rc_N_CNT, dtype=torch.int32, device=dev), "slots": {}}
def _rc_default_config(m: int):
 if m <= 64:
  return (64, 128, 64, 16, 4, 4, 1, 1)
 if m <= 128:
  return (128, 128, 64, 16, 4, 3, 0, 1)
 if m <= 256:
  return (128, 128, 64, 8, 4, 3, 0, 1)
 if m <= 512:
  return (128, 256, 64, 4, 8, 3, 0, 1)
 if m <= _rc_WS_ROWS:
  return (128, 256, 64, 2, 8, 3, 0, 1)
 return (128, 256, 64, 1, 8, 3, 0, 1)
def _rc_legal(m: int, cfg) -> bool:
 bm, bn2, bk, s, nw, ns, swap, red = cfg[:8]
 if (_rc_K_DIM // s) % bk or 2 * _rc_N_OUT % bn2:
  return False
 mp = triton.cdiv(m, bm) * bm
 if s > 1 and red == 1 and mp > _rc_WS_ROWS:
  return False
 if s > 1 and red == 0 and s * mp * _rc_N_OUT > _rc_PART_FLOATS:
  return False
 if s > 1 and triton.cdiv(m, bm) * (2 * _rc_N_OUT // bn2) > _rc_N_CNT:
  return False
 return True
_g3e__INTERP = os.environ.get("TRITON_INTERPRET") == "1"
@triton.jit
def _g3e__bf16_rn(v):
 b = v.to(tl.uint32, bitcast=True)
 b = b + 0x7FFF + ((b >> 16) & 1)
 return (b >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
@triton.jit
def _g3e__gemm_sk(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, N, K, stride_om,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr,
 TWO: tl.constexpr, OUT_F32: tl.constexpr, RB: tl.constexpr, OWN: tl.constexpr,
 INTERP: tl.constexpr):
 pid = tl.program_id(0)
 tm = tl.cdiv(M, BM)
 pid_m = pid % tm
 rest = pid // tm
 sk = rest % SPLIT_K
 pid_n = rest // SPLIT_K
 ksteps = K // BK
 k_lo = (sk * ksteps) // SPLIT_K
 k_hi = ((sk + 1) * ksteps) // SPLIT_K
 off_m = pid_m * BM
 off_n = pid_n * BN
 acc = tl.zeros((BM, BN), dtype=tl.float32)
 if TWO:
  for jj in range(2 * k_lo, 2 * k_hi):
   a = x_desc.load([off_m, (jj // 2) * BK])
   b = w_desc.load([off_n, jj * BK])
   if INTERP:
    acc = tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee")
   else:
    acc = tl.dot(a, tl.trans(b), acc)
 else:
  for ks in range(k_lo, k_hi):
   kk = ks * BK
   a = x_desc.load([off_m, kk])
   b = w_desc.load([off_n, kk])
   if INTERP:
    acc = tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)), acc, input_precision="ieee")
   else:
    acc = tl.dot(a, tl.trans(b), acc)
 if SPLIT_K == 1:
  rm = off_m + tl.arange(0, BM)
  rn = off_n + tl.arange(0, BN)
  msk = (rm[:, None] < M) & (rn[None, :] < N)
  optr = out_ptr + rm[:, None] * stride_om + rn[None, :]
  if OUT_F32:
   tl.store(optr, acc, mask=msk)
  else:
   tl.store(optr, _g3e__bf16_rn(acc), mask=msk)
 else:
  tile = pid_n * tm + pid_m
  ri = tl.arange(0, BM)
  ci = tl.arange(0, BN)
  wbase = ws_ptr + (tile * SPLIT_K).to(tl.int64) * (BM * BN)
  tl.store(wbase + sk * (BM * BN) + ri[:, None] * BN + ci[None, :], acc)
  tl.debug_barrier()
  old = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
  if old == SPLIT_K - 1 and OWN:
   p = tl.load(wbase + (1 - sk) * (BM * BN) + ri[:, None] * BN + ci[None, :], cache_modifier=".cg")
   s2 = acc + p
   rm = off_m + ri
   rn = off_n + ci
   msk = (rm[:, None] < M) & (rn[None, :] < N)
   optr = out_ptr + rm[:, None] * stride_om + rn[None, :]
   if OUT_F32:
    tl.store(optr, s2, mask=msk)
   else:
    tl.store(optr, _g3e__bf16_rn(s2), mask=msk)
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
  elif old == SPLIT_K - 1:
   for r0 in tl.static_range(0, BM, RB):
    rr = r0 + tl.arange(0, RB)
    s = tl.zeros((RB, BN), dtype=tl.float32)
    for j in tl.static_range(SPLIT_K):
     s += tl.load(wbase + j * (BM * BN) + rr[:, None] * BN + ci[None, :], cache_modifier=".cg")
    rm = off_m + rr
    rn = off_n + ci
    msk = (rm[:, None] < M) & (rn[None, :] < N)
    optr = out_ptr + rm[:, None] * stride_om + rn[None, :]
    if OUT_F32:
     tl.store(optr, s, mask=msk)
    else:
     tl.store(optr, _g3e__bf16_rn(s), mask=msk)
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
_g3e_WS_FLOATS = 264 * 128 * 128
_g3e_CNT_SLOTS = 4096
_sk6_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_sk6_WS_ROWS = 1024
_sk6_CNT_SLOTS = 8192
_sk6_WS_ELEMS = 256 * 8192
@triton.jit
def _sk6__sk_kernel(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, stride_xm,
 N: tl.constexpr, K: tl.constexpr, HL: tl.constexpr, SWAP: tl.constexpr,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KS: tl.constexpr, SPLITS: tl.constexpr,
 OUT_F32: tl.constexpr, INTERP: tl.constexpr, RED: tl.constexpr = 0):
 BW: tl.constexpr = BN * (2 if HL else 1)
 pid_n = tl.program_id(0)
 pid_k = tl.program_id(1)
 pid_m = tl.program_id(2)
 rw = pid_n * BW + tl.arange(0, BW)
 rm = pid_m * BM + tl.arange(0, BM)
 rk = tl.arange(0, BK)
 m_mask = rm < M
 k0 = pid_k * KS
 w_ptrs = w_ptr + rw[:, None] * K + (k0 + rk)[None, :]
 x_ptrs = x_ptr + rm[:, None] * stride_xm + (k0 + rk)[None, :]
 if SWAP:
  acc = tl.zeros((BW, BM), dtype=tl.float32)
 else:
  acc = tl.zeros((BM, BW), dtype=tl.float32)
 for kk in range(0, KS, BK):
  w = tl.load(w_ptrs)
  xt = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
  if INTERP:
   w = w.to(tl.float32)
   xt = xt.to(tl.float32)
  if SWAP:
   acc = tl.dot(w, tl.trans(xt), acc)
  else:
   acc = tl.dot(xt, tl.trans(w), acc)
  w_ptrs += BK
  x_ptrs += BK
 if SWAP:
  acc = tl.trans(acc)
 if HL:
  a_hi, a_lo = tl.split(tl.reshape(acc, (BM, BN, 2)))
  res = a_hi + a_lo
 else:
  res = acc
 rn = pid_n * BN + tl.arange(0, BN)
 o_off = rm[:, None] * N + rn[None, :]
 o_mask = m_mask[:, None] & (rn[None, :] < N)
 if SPLITS == 1:
  if OUT_F32:
   tl.store(out_ptr + o_off, res, mask=o_mask)
  else:
   tl.store(out_ptr + o_off, res.to(tl.bfloat16), mask=o_mask)
 elif RED == 2:
  q = res * 16777216.0
  a = q.to(tl.int64) + (1125899906842624 + 144115188075855872)
  wsi = ws_ptr.to(tl.pointer_type(tl.int64))
  old = tl.atomic_add(wsi + o_off, a, mask=o_mask, sem="relaxed")
  t = old + a
  last = o_mask & (t >= SPLITS * 144115188075855872)
  tot = ((t & 144115188075855871) - SPLITS * 1125899906842624).to(tl.float32) * (1.0 / 16777216.0)
  if OUT_F32:
   tl.store(out_ptr + o_off, tot, mask=last)
  else:
   tl.store(out_ptr + o_off, tot.to(tl.bfloat16), mask=last)
  tl.store(wsi + o_off, tl.zeros((BM, BN), dtype=tl.int64), mask=last)
 else:
  tile = pid_m * tl.num_programs(0) + pid_n
  old = tl.atomic_add(ws_ptr + o_off, res, mask=o_mask, sem="relaxed")
  dep = (tl.sum(tl.sum(tl.where(o_mask, old, 0.0), axis=1), axis=0) * 0.0).to(tl.int32)
  tl.debug_barrier()
  prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel")
  if prev == SPLITS - 1:
   tot = tl.load(ws_ptr + o_off, mask=o_mask, other=0.0, cache_modifier=".cg")
   if OUT_F32:
    tl.store(out_ptr + o_off, tot, mask=o_mask)
   else:
    tl.store(out_ptr + o_off, tot.to(tl.bfloat16), mask=o_mask)
   tl.store(ws_ptr + o_off, tl.zeros((BM, BN), dtype=tl.float32), mask=o_mask)
   tl.debug_barrier()
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="release")
_bg_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _bg__fence_all(NT: tl.constexpr, INTERP: tl.constexpr):
 if INTERP:
  return 0
 z = tl.zeros([NT], dtype=tl.int32)
 f = tl.inline_asm_elementwise("fence.acq_rel.gpu;\n\tmov.b32 $0, $1;", "=r,r", [z], dtype=tl.int32,
  is_pure=False, pack=1)
 return tl.sum(f, axis=0)
@triton.jit
def _bg__bigm_kernel(x_ptr, w_ptr, o_ptr, ws_ptr, cnt_ptr, x_desc, w_desc,
 M, N, K, sxm, swn, som,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
 USE_TMA: tl.constexpr, NUM_STAGES: tl.constexpr, INTERP: tl.constexpr,
 RED_ROWS: tl.constexpr, RED_WAIT: tl.constexpr, CNT_HALF: tl.constexpr, PART_BF16: tl.constexpr = 0, NT: tl.constexpr = 256,
 W_BLK: tl.constexpr = 0):
 pid = tl.program_id(0)
 tiles_m = tl.cdiv(M, BM)
 m_t = pid % tiles_m
 rest = pid // tiles_m
 split = rest % SPLIT
 n_t = rest // SPLIT
 tile = n_t * tiles_m + m_t
 kt = K // BK
 base = kt // SPLIT
 rem = kt % SPLIT
 k_lo = split * base + tl.minimum(split, rem)
 k_n = base + (split < rem).to(tl.int32)
 offs_m = m_t * BM + tl.arange(0, BM)
 offs_n = n_t * BN + tl.arange(0, BN)
 offs_k = tl.arange(0, BK)
 acc = tl.zeros((BM, BN), dtype=tl.float32)
 if USE_TMA:
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   kk = (k_lo + i) * BK
   a = x_desc.load([m_t * BM, kk])
   if W_BLK:
    b = w_desc.load([(n_t * kt + k_lo + i) * BN, 0])
   else:
    b = w_desc.load([n_t * BN, kk])
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
 else:
  mask_m = offs_m < M
  mask_n = offs_n < N
  a_ptrs = x_ptr + offs_m[:, None] * sxm + (k_lo * BK + offs_k)[None, :]
  b_ptrs = w_ptr + offs_n[:, None] * swn + (k_lo * BK + offs_k)[None, :]
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
   b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
   a_ptrs += BK
   b_ptrs += BK
 o_ptrs = o_ptr + offs_m[:, None] * som + offs_n[None, :]
 o_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
 if SPLIT == 1:
  tl.store(o_ptrs, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=o_mask)
 elif RED_WAIT == 2:
  tile_elems = BM * BN
  loc = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
  old = tl.atomic_add(ws_ptr + tile * tile_elems + loc, acc, sem="relaxed", scope="gpu")
  dep = (tl.sum(tl.sum(old, axis=1), axis=0) * 0.0).to(tl.int32)
  tl.debug_barrier()
  prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel", scope="gpu")
  if prev == SPLIT - 1:
   RBA: tl.constexpr = RED_ROWS
   colsa = tl.arange(0, BN)
   ocola = n_t * BN + colsa
   for r in tl.range(0, BM, RBA):
    rows = r + tl.arange(0, RBA)
    rloc = rows[:, None] * BN + colsa[None, :]
    sa = tl.load(ws_ptr + tile * tile_elems + rloc, cache_modifier=".cg")
    orow = m_t * BM + rows
    tl.store(o_ptr + orow[:, None] * som + ocola[None, :], sa.to(tl.bfloat16, fp_downcast_rounding="rtne"),
     mask=(orow[:, None] < M) & (ocola[None, :] < N))
    tl.store(ws_ptr + tile * tile_elems + rloc, tl.zeros((RBA, BN), dtype=tl.float32), cache_modifier=".cg")
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
 else:
  tile_elems = BM * BN
  loc = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
  if PART_BF16:
   tl.store(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + split) * tile_elems + loc,
    acc.to(tl.bfloat16, fp_downcast_rounding="rtne"))
  else:
   tl.store(ws_ptr + (tile * SPLIT + split) * tile_elems + loc, acc)
  dep = _bg__fence_all(NT, INTERP)
  tl.debug_barrier()
  RB: tl.constexpr = RED_ROWS
  cols = tl.arange(0, BN)
  ocol = n_t * BN + cols
  if RED_WAIT and not INTERP:
   tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="release", scope="gpu")
   c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
   it = 0
   while (c < SPLIT) & (it < 4000000):
    c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
    it += 1
   if c < SPLIT:
    tl.atomic_add(cnt_ptr + 2 * CNT_HALF - 1, 1, sem="relaxed", scope="gpu")
   dep2 = _bg__fence_all(NT, INTERP)
   for rb in tl.range(split, BM // RB, SPLIT):
    rows = rb * RB + tl.arange(0, RB)
    rloc = rows[:, None] * BN + cols[None, :]
    s = tl.zeros((RB, BN), dtype=tl.float32)
    for j in tl.static_range(SPLIT):
     if PART_BF16:
      s += tl.load(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + j) * tile_elems + rloc,
       cache_modifier=".cg").to(tl.float32)
     else:
      s += tl.load(ws_ptr + (tile * SPLIT + j) * tile_elems + rloc, cache_modifier=".cg")
    orow = m_t * BM + rows
    tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16, fp_downcast_rounding="rtne"),
     mask=(orow[:, None] < M) & (ocol[None, :] < N))
   tl.debug_barrier()
   done = tl.atomic_add(cnt_ptr + CNT_HALF + tile, 1, sem="acq_rel", scope="gpu")
   if done == SPLIT - 1:
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    tl.atomic_xchg(cnt_ptr + CNT_HALF + tile, 0, sem="relaxed", scope="gpu")
  else:
   prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel", scope="gpu")
   if prev == SPLIT - 1:
    dep2 = _bg__fence_all(NT, INTERP)
    for r in tl.range(0, BM, RB):
     rows = r + tl.arange(0, RB)
     rloc = rows[:, None] * BN + cols[None, :]
     s = tl.zeros((RB, BN), dtype=tl.float32)
     for j in tl.static_range(SPLIT):
      if PART_BF16:
       s += tl.load(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + j) * tile_elems
        + rloc, cache_modifier=".cg").to(tl.float32)
      else:
       s += tl.load(ws_ptr + (tile * SPLIT + j) * tile_elems + rloc, cache_modifier=".cg")
     orow = m_t * BM + rows
     tl.store(o_ptr + orow[:, None] * som + ocol[None, :],
      s.to(tl.bfloat16, fp_downcast_rounding="rtne"),
      mask=(orow[:, None] < M) & (ocol[None, :] < N))
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
def _bg_block_weight(w, BN, BK):
 N, K = w.shape
 assert N % BN == 0 and K % BK == 0
 return w.reshape(N // BN, BN, K // BK, BK).permute(0, 2, 1, 3).contiguous().reshape(N * K // BK, BK)
def _bg_ws_floats(c, m, n):
 if c["SPLIT"] == 1:
  return 0
 if c.get("RED", 0) == 2:
  return -(-m // c["BM"]) * -(-n // c["BN"]) * c["BM"] * c["BN"]
 return -(-m // c["BM"]) * -(-n // c["BN"]) * c["SPLIT"] * c["BM"] * c["BN"]
_bg_WS_FLOATS = 8 * 1024 * 1024
_bg_CNT_INTS = 8192
_bg_CNT_HALF = 4096
def _bg_num_sms(device):
 if str(device).startswith("cuda") and torch.cuda.is_available():
  return torch.cuda.get_device_properties(torch.device(device)).multi_processor_count
 return 132
def _bg_red_rows(c):
 rb = max(1, min(c["BM"], (32 * c["num_warps"] * 16) // c["BN"]))
 if c.get("RED", 0) == 1 and c["SPLIT"] > 1:
  t = max(1, c["BM"] // (2 * c["SPLIT"]))
  rb = min(rb, 1 << (t.bit_length() - 1))
 return rb
def _bg_make_state(device):
 return {"ws": torch.zeros(_bg_WS_FLOATS, dtype=torch.float32, device=device),
  "wsz": torch.zeros(_bg_WS_FLOATS, dtype=torch.float32, device=device),
  "cnt": torch.zeros(_bg_CNT_INTS, dtype=torch.int32, device=device), "sms": _bg_num_sms(device)}
_bg__OCC = {}
def _bg__occupancy(args, kw, device):
 key = tuple(sorted((k, v) for k, v in kw.items()))
 if key not in _bg__OCC:
  occ = 0
  try:
   k = _bg__bigm_kernel.warmup(*args, grid=(1,), **kw)
   k._init_handles()
   p = torch.cuda.get_device_properties(device)
   threads = 32 * kw["num_warps"]
   smem_sm = getattr(p, "shared_memory_per_multiprocessor", 233472)
   regs = -(-max(int(k.n_regs), 1) // 8) * 8
   occ = min(smem_sm // (int(k.metadata.shared) + 1024), 65536 // (regs * threads), 2048 // threads)
  except Exception:
   occ = 0
  _bg__OCC[key] = max(0, int(occ))
 return _bg__OCC[key]
def _bg_gemm(x, w, c, st, out=None, wb=None):
 M, K = x.shape
 N = w.shape[0]
 assert K % c["BK"] == 0
 if out is None:
  out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
 tiles = -(-M // c["BM"]) * -(-N // c["BN"])
 if c["SPLIT"] > 1 and (_bg_ws_floats(c, M, N) > st["ws"].numel() or tiles >= _bg_CNT_HALF):
  s = c["SPLIT"] if tiles < _bg_CNT_HALF else 1
  while s > 1 and _bg_ws_floats(dict(c, SPLIT=s), M, N) > st["ws"].numel():
   s -= 1
  c = dict(c, SPLIT=s)
 red_wait = int(c.get("RED", 0)) if c["SPLIT"] > 1 else 0
 use_tma = bool(c["USE_TMA"]) and TensorDescriptor is not None
 if use_tma:
  xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
  if c.get("BLK", 0):
   assert wb is not None and wb.shape[0] * wb.shape[1] == N * K and wb.shape[1] == c["BK"]
   wd = TensorDescriptor.from_tensor(wb, [c["BN"], c["BK"]])
  else:
   wd = TensorDescriptor.from_tensor(w, [c["BN"], c["BK"]])
 else:
  xd = wd = None
 grid = (tiles * c["SPLIT"],)
 args = (x, w, out, st["wsz"] if red_wait == 2 else st["ws"], st["cnt"], xd, wd, M, N, K, x.stride(0), w.stride(0), out.stride(0))
 kw = dict(BM=c["BM"], BN=c["BN"], BK=c["BK"], SPLIT=c["SPLIT"], USE_TMA=int(use_tma),
  NUM_STAGES=c["num_stages"], INTERP=_bg_INTERP, CNT_HALF=_bg_CNT_HALF, PART_BF16=int(bool(c.get("PB", 0))),
  NT=32 * c["num_warps"], W_BLK=int(bool(c.get("BLK", 0)) and use_tma), num_warps=c["num_warps"], num_stages=c["num_stages"])
 if red_wait == 1 and not _bg_INTERP:
  if grid[0] > st["sms"] * _bg__occupancy(args, dict(kw, RED_ROWS=_bg_red_rows(dict(c, RED=1)), RED_WAIT=1), x.device):
   red_wait = 0
 _bg__bigm_kernel[grid](*args, RED_ROWS=_bg_red_rows(dict(c, RED=red_wait)), RED_WAIT=red_wait, **kw)
 return out
_w7_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _w7_w7_to_bf16(v, INTERP: tl.constexpr):
 if INTERP:
  b = v.to(tl.uint32, bitcast=True)
  b = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
  return b.to(tl.uint16).to(tl.bfloat16, bitcast=True)
 else:
  return v.to(tl.bfloat16)
@triton.jit
def _spin_t0(dep, INTERP: tl.constexpr):
 # deadline helpers for Triton spin loops: %globaltimer (ns) when the wait starts (dep orders the read; 0 in the interpreter)
 if INTERP:
  return dep.to(tl.int64) * 0
 else:
  return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [dep], dtype=tl.int64, is_pure=False, pack=1)
@triton.jit
def _spin_chk(t0, v, INTERP: tl.constexpr):
 # returns the polled value v; traps once 2 s have passed since t0 (a genuine deadlock)
 if INTERP:
  return v
 else:
  return tl.inline_asm_elementwise(
   "{\n.reg .u64 t;\n.reg .pred p;\nmov.u64 t, %globaltimer;\nsub.u64 t, t, $1;\nsetp.lt.u64 p, t, 2000000000;\n@p bra OK;\ntrap;\nOK:\nmov.b32 $0, $2;\n}",
   "=r,l,r", [t0, v], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _w7_w7_splitk_gemm(x_ptr, w_ptr, o_ptr, ws_ptr, ctr_ptr, x_desc, w_desc,
 M, N, K, stride_xm, stride_wn, stride_om,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
 RCH: tl.constexpr, NUM_STAGES: tl.constexpr, USE_TMA: tl.constexpr,
 WARP_SPEC: tl.constexpr, REDUCE: tl.constexpr, INTERP: tl.constexpr):
 pid = tl.program_id(0)
 tile = pid // SPLIT
 s = pid % SPLIT
 num_m = tl.cdiv(M, BM)
 tm = tile % num_m
 tn = tile // num_m
 KB = K // BK
 kb0 = (s * KB) // SPLIT
 kb1 = ((s + 1) * KB) // SPLIT
 rm = tm * BM + tl.arange(0, BM)
 rn = tn * BN + tl.arange(0, BN)
 rk = tl.arange(0, BK)
 acc = tl.zeros((BM, BN), dtype=tl.float32)
 for kb in tl.range(kb0, kb1, num_stages=NUM_STAGES, warp_specialize=WARP_SPEC):
  k = kb * BK
  if USE_TMA:
   a = x_desc.load([tm * BM, k])
   b = w_desc.load([tn * BN, k])
  else:
   a = tl.load(x_ptr + rm[:, None] * stride_xm + (k + rk)[None, :], mask=(rm < M)[:, None], other=0.0)
   b = tl.load(w_ptr + rn[:, None] * stride_wn + (k + rk)[None, :], mask=(rn < N)[:, None], other=0.0)
  if INTERP:
   acc += tl.dot(a.to(tl.float32), tl.trans(b.to(tl.float32)))
  else:
   acc = tl.dot(a, tl.trans(b), acc)
 lm = tl.arange(0, BM)
 ln = tl.arange(0, BN)
 valid = (rm < M)[:, None] & (rn < N)[None, :]
 optr = o_ptr + rm[:, None] * stride_om + rn[None, :]
 if SPLIT == 1:
  tl.store(optr, _w7_w7_to_bf16(acc, INTERP), mask=valid)
 else:
  base = ws_ptr + tile * (SPLIT * BM * BN)
  tl.store(base + s * (BM * BN) + lm[:, None] * BN + ln[None, :], acc)
  tl.debug_barrier()
  if REDUCE == 0:
   old = tl.atomic_add(ctr_ptr + tile, 1, sem="release", scope="gpu")
   target = old - old % SPLIT + SPLIT
   cur = old + 1
   t0 = _spin_t0(cur, INTERP)
   while cur < target:   # bounded: trap 2 s after the wait starts
    cur = _spin_chk(t0, tl.atomic_add(ctr_ptr + tile, 0, sem="acquire", scope="gpu"), INTERP)
   c0 = s
   cstep = SPLIT
   go = True
  else:
   old = tl.atomic_add(ctr_ptr + tile, 1, sem="acq_rel", scope="gpu")
   c0 = 0
   cstep = 1
   go = (old % SPLIT) == (SPLIT - 1)
  if go:
   tl.debug_barrier()
   rc = tl.arange(0, RCH)
   for ch in range(c0, BM // RCH, cstep):
    lr = ch * RCH + rc
    loc = lr[:, None] * BN + ln[None, :]
    tot = tl.zeros((RCH, BN), dtype=tl.float32)
    for j in tl.static_range(SPLIT):
     tot += tl.load(base + j * (BM * BN) + loc, cache_modifier=".cg")
    gr = tm * BM + lr
    tl.store(o_ptr + gr[:, None] * stride_om + rn[None, :], _w7_w7_to_bf16(tot, INTERP),
     mask=(gr < M)[:, None] & (rn < N)[None, :])
_w7_NUM_SMS = 132
_w7_CTR_STRIDE = 4096
_w7_MAX_SPLIT = 16
_w7_WS_ELEMS = 8 * 1024 * 1024
def _w7__desc(t, block):
 from triton.tools.tensor_descriptor import TensorDescriptor
 return TensorDescriptor(t, list(t.shape), list(t.stride()), list(block))
def _w7_run_gemm(x, w, c, state, out=None):
 m, k = x.shape
 n = w.shape[0]
 if out is None:
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 BM, BN, BK, S = c["BM"], c["BN"], c["BK"], c["SPLIT"]
 tiles = triton.cdiv(m, BM) * triton.cdiv(n, BN)
 if c["TMA"]:
  xd, wd = _w7__desc(x, (BM, BK)), _w7__desc(w, (BN, BK))
 else:
  xd, wd = None, None
 ctr = state["w7_ctr"][S * _w7_CTR_STRIDE:]
 _w7_w7_splitk_gemm[(tiles * S,)](
  x, w, out, state["w7_ws"], ctr, xd, wd, m, n, k, x.stride(0), w.stride(0), out.stride(0),
  BM=BM, BN=BN, BK=BK, SPLIT=S, RCH=c.get("RCH", 16), NUM_STAGES=c["num_stages"], USE_TMA=c["TMA"],
  WARP_SPEC=c.get("WS", False), REDUCE=1 if _w7_INTERP else c.get("RED", 0), INTERP=_w7_INTERP, num_warps=c["num_warps"], num_stages=c["num_stages"])
 return out
_c7n_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_c7n_WS_ELEMS = 4 << 20
_c7n_CNT_SLOTS = 1 << 14
@triton.jit
def _c7n__fence_acq_rel():
 tl.inline_asm_elementwise("fence.acq_rel.gpu; // $0", "=r", [], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _c7n__epilogue(acc, out_ptr, ws_ptr, cnt_ptr, rm, rn, M, N, tile, pid_k,
 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT: tl.constexpr, FENCE: tl.constexpr,
 RED: tl.constexpr = 1):
 o_off = rm[:, None] * N + rn[None, :]
 o_mask = (rm < M)[:, None] & (rn < N)[None, :]
 if SPLIT == 1:
  tl.store(out_ptr + o_off, acc.to(tl.bfloat16), mask=o_mask)
 elif RED == 2:
  q = acc * 16777216.0
  a = q.to(tl.int64) + (1125899906842624 + 144115188075855872)
  wsi = ws_ptr.to(tl.pointer_type(tl.int64))
  old = tl.atomic_add(wsi + o_off, a, mask=o_mask, sem="relaxed")
  t = old + a
  last = o_mask & (t >= SPLIT * 144115188075855872)
  tot = ((t & 144115188075855871) - SPLIT * 1125899906842624).to(tl.float32) * (1.0 / 16777216.0)
  tl.store(out_ptr + o_off, tot.to(tl.bfloat16), mask=last)
  tl.store(wsi + o_off, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int64), mask=last)
 elif RED == 3:
  loc = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
  ws_mask = (rm < M)[:, None] & (tl.arange(0, BLOCK_N) < BLOCK_N)[None, :]
  ws_tile = ws_ptr + tile.to(tl.int64) * (BLOCK_M * BLOCK_N)
  tl.atomic_add(ws_tile + loc, acc, mask=ws_mask, sem="relaxed", scope="gpu")
  if FENCE:
   _c7n__fence_acq_rel()
  tl.debug_barrier()
  ticket = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
  if ticket == SPLIT - 1:
   if FENCE:
    _c7n__fence_acq_rel()
   tot = tl.load(ws_tile + loc, mask=ws_mask, other=0.0, cache_modifier=".cg")
   tl.store(ws_tile + loc, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32), mask=ws_mask, cache_modifier=".cg")
   tl.store(out_ptr + o_off, tot.to(tl.bfloat16), mask=o_mask)
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
 else:
  loc = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
  ws_mask = (rm < M)[:, None] & (tl.arange(0, BLOCK_N) < BLOCK_N)[None, :]
  ws_tile = ws_ptr + tile.to(tl.int64) * (SPLIT * BLOCK_M * BLOCK_N)
  tl.store(ws_tile + pid_k * (BLOCK_M * BLOCK_N) + loc, acc, mask=ws_mask, cache_modifier=".cg")
  if FENCE:
   _c7n__fence_acq_rel()
  tl.debug_barrier()
  ticket = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
  if ticket == SPLIT - 1:
   if FENCE:
    _c7n__fence_acq_rel()
   tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
   for s in tl.static_range(SPLIT):
    if s == pid_k:
     tot += acc
    else:
     tot += tl.load(ws_tile + s * (BLOCK_M * BLOCK_N) + loc, mask=ws_mask, other=0.0,
      cache_modifier=".cg")
   tl.store(out_ptr + o_off, tot.to(tl.bfloat16), mask=o_mask)
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
@triton.jit
def _c7n__dotd(x_desc, w_desc, out_ptr, ws_ptr, cnt_ptr, M, N, K, k_per_split,
 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr,
 NUM_STAGES: tl.constexpr, FENCE: tl.constexpr, INTERP: tl.constexpr, SWAP: tl.constexpr,
 RED: tl.constexpr = 1):
 pid_n = tl.program_id(0)
 pid_k = tl.program_id(1)
 pid_m = tl.program_id(2)
 rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
 rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
 k_lo = pid_k * k_per_split
 if SWAP:
  acct = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
 else:
  acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
 for k0 in tl.range(k_lo, k_lo + k_per_split, BLOCK_K, num_stages=NUM_STAGES):
  w = w_desc.load([pid_n * BLOCK_N, k0])
  x = x_desc.load([pid_m * BLOCK_M, k0])
  if INTERP:
   w = w.to(tl.float32)
   x = x.to(tl.float32)
  if SWAP:
   acct = tl.dot(w, tl.trans(x), acct)
  else:
   acc = tl.dot(x, tl.trans(w), acc)
 if SWAP:
  acc = tl.trans(acct)
 tile = pid_m * tl.num_programs(0) + pid_n
 _c7n__epilogue(acc, out_ptr, ws_ptr, cnt_ptr, rm, rn, M, N, tile, pid_k, BLOCK_M, BLOCK_N, SPLIT, FENCE, RED)
def _c7n__np2(v):
 return 1 << (max(1, v) - 1).bit_length()
_bg2_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _bg2__fence_all(NT: tl.constexpr, INTERP: tl.constexpr):
 if INTERP:
  return 0
 z = tl.zeros([NT], dtype=tl.int32)
 f = tl.inline_asm_elementwise("fence.acq_rel.gpu;\n\tmov.b32 $0, $1;", "=r,r", [z], dtype=tl.int32,
  is_pure=False, pack=1)
 return tl.sum(f, axis=0)
@triton.jit
def _bg2__bigm_kernel(x_ptr, w_ptr, o_ptr, ws_ptr, cnt_ptr, x_desc, w_desc,
 M, N, K, sxm, swn, som,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
 USE_TMA: tl.constexpr, NUM_STAGES: tl.constexpr, INTERP: tl.constexpr,
 RED_ROWS: tl.constexpr, RED_WAIT: tl.constexpr, CNT_HALF: tl.constexpr, PART_BF16: tl.constexpr = 0, NT: tl.constexpr = 256,
 W_BLK: tl.constexpr = 0):
 pid = tl.program_id(0)
 tiles_m = tl.cdiv(M, BM)
 m_t = pid % tiles_m
 rest = pid // tiles_m
 split = rest % SPLIT
 n_t = rest // SPLIT
 tile = n_t * tiles_m + m_t
 kt = K // BK
 base = kt // SPLIT
 rem = kt % SPLIT
 k_lo = split * base + tl.minimum(split, rem)
 k_n = base + (split < rem).to(tl.int32)
 offs_m = m_t * BM + tl.arange(0, BM)
 offs_n = n_t * BN + tl.arange(0, BN)
 offs_k = tl.arange(0, BK)
 acc = tl.zeros((BM, BN), dtype=tl.float32)
 if USE_TMA:
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   kk = (k_lo + i) * BK
   a = x_desc.load([m_t * BM, kk])
   if W_BLK:
    b = w_desc.load([(n_t * kt + k_lo + i) * BN, 0])
   else:
    b = w_desc.load([n_t * BN, kk])
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
 else:
  mask_m = offs_m < M
  mask_n = offs_n < N
  a_ptrs = x_ptr + offs_m[:, None] * sxm + (k_lo * BK + offs_k)[None, :]
  b_ptrs = w_ptr + offs_n[:, None] * swn + (k_lo * BK + offs_k)[None, :]
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   a = tl.load(a_ptrs, mask=mask_m[:, None], other=0.0)
   b = tl.load(b_ptrs, mask=mask_n[:, None], other=0.0)
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
   a_ptrs += BK
   b_ptrs += BK
 o_ptrs = o_ptr + offs_m[:, None] * som + offs_n[None, :]
 o_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
 if SPLIT == 1:
  tl.store(o_ptrs, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=o_mask)
 elif RED_WAIT == 2:
  tile_elems = BM * BN
  loc = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
  old = tl.atomic_add(ws_ptr + tile * tile_elems + loc, acc, sem="relaxed", scope="gpu")
  dep = (tl.sum(tl.sum(old, axis=1), axis=0) * 0.0).to(tl.int32)
  tl.debug_barrier()
  prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel", scope="gpu")
  if prev == SPLIT - 1:
   RBA: tl.constexpr = RED_ROWS
   colsa = tl.arange(0, BN)
   ocola = n_t * BN + colsa
   for r in tl.range(0, BM, RBA):
    rows = r + tl.arange(0, RBA)
    rloc = rows[:, None] * BN + colsa[None, :]
    sa = tl.load(ws_ptr + tile * tile_elems + rloc, cache_modifier=".cg")
    orow = m_t * BM + rows
    tl.store(o_ptr + orow[:, None] * som + ocola[None, :], sa.to(tl.bfloat16, fp_downcast_rounding="rtne"),
     mask=(orow[:, None] < M) & (ocola[None, :] < N))
    tl.store(ws_ptr + tile * tile_elems + rloc, tl.zeros((RBA, BN), dtype=tl.float32), cache_modifier=".cg")
   tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
 else:
  tile_elems = BM * BN
  loc = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
  if PART_BF16:
   tl.store(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + split) * tile_elems + loc,
    acc.to(tl.bfloat16, fp_downcast_rounding="rtne"))
  else:
   tl.store(ws_ptr + (tile * SPLIT + split) * tile_elems + loc, acc)
  dep = _bg2__fence_all(NT, INTERP)
  tl.debug_barrier()
  RB: tl.constexpr = RED_ROWS
  cols = tl.arange(0, BN)
  ocol = n_t * BN + cols
  if RED_WAIT and not INTERP:
   tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="release", scope="gpu")
   c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
   it = 0
   while (c < SPLIT) & (it < 4000000):
    c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
    it += 1
   if c < SPLIT:
    tl.atomic_add(cnt_ptr + 2 * CNT_HALF - 1, 1, sem="relaxed", scope="gpu")
   dep2 = _bg2__fence_all(NT, INTERP)
   for rb in tl.range(split, BM // RB, SPLIT):
    rows = rb * RB + tl.arange(0, RB)
    rloc = rows[:, None] * BN + cols[None, :]
    s = tl.zeros((RB, BN), dtype=tl.float32)
    for j in tl.static_range(SPLIT):
     if PART_BF16:
      s += tl.load(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + j) * tile_elems + rloc,
       cache_modifier=".cg").to(tl.float32)
     else:
      s += tl.load(ws_ptr + (tile * SPLIT + j) * tile_elems + rloc, cache_modifier=".cg")
    orow = m_t * BM + rows
    tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16, fp_downcast_rounding="rtne"),
     mask=(orow[:, None] < M) & (ocol[None, :] < N))
   tl.debug_barrier()
   done = tl.atomic_add(cnt_ptr + CNT_HALF + tile, 1, sem="acq_rel", scope="gpu")
   if done == SPLIT - 1:
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    tl.atomic_xchg(cnt_ptr + CNT_HALF + tile, 0, sem="relaxed", scope="gpu")
  else:
   prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel", scope="gpu")
   if prev == SPLIT - 1:
    dep2 = _bg2__fence_all(NT, INTERP)
    for r in tl.range(0, BM, RB):
     rows = r + tl.arange(0, RB)
     rloc = rows[:, None] * BN + cols[None, :]
     s = tl.zeros((RB, BN), dtype=tl.float32)
     for j in tl.static_range(SPLIT):
      if PART_BF16:
       s += tl.load(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + j) * tile_elems
        + rloc, cache_modifier=".cg").to(tl.float32)
      else:
       s += tl.load(ws_ptr + (tile * SPLIT + j) * tile_elems + rloc, cache_modifier=".cg")
     orow = m_t * BM + rows
     tl.store(o_ptr + orow[:, None] * som + ocol[None, :],
      s.to(tl.bfloat16, fp_downcast_rounding="rtne"),
      mask=(orow[:, None] < M) & (ocol[None, :] < N))
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
@triton.jit
def _bg2__bigm_tail_kernel(o_ptr, ws_ptr, cnt_ptr, x_desc, x2_desc, w_desc,
 M, N, K, som,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, TAIL: tl.constexpr,
 NUM_STAGES: tl.constexpr, INTERP: tl.constexpr, RED_ROWS: tl.constexpr, RED_WAIT: tl.constexpr,
 CNT_HALF: tl.constexpr, PART_BF16: tl.constexpr, NT: tl.constexpr, W_BLK: tl.constexpr):
 pid = tl.program_id(0)
 tiles_m = M // BM
 m_t = pid % tiles_m
 rest = pid // tiles_m
 split = rest % SPLIT
 n_t = rest // SPLIT
 tile = n_t * tiles_m + m_t
 last_m = m_t == tiles_m - 1
 kt = K // BK
 base = kt // SPLIT
 rem = kt % SPLIT
 k_lo = split * base + tl.minimum(split, rem)
 k_n = base + (split < rem).to(tl.int32)
 acc = tl.zeros((BM, BN), dtype=tl.float32)
 acc2 = tl.zeros((TAIL, BN), dtype=tl.float32)
 t_row = tiles_m * BM
 for i in tl.range(0, k_n, num_stages=NUM_STAGES):
  kk = (k_lo + i) * BK
  a = x_desc.load([m_t * BM, kk])
  a2 = x2_desc.load([t_row, kk])
  if W_BLK:
   b = w_desc.load([(n_t * kt + k_lo + i) * BN, 0])
  else:
   b = w_desc.load([n_t * BN, kk])
  if INTERP:
   acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   acc2 = tl.dot(a2.to(tl.float32), b.to(tl.float32).T, acc2)
  else:
   acc = tl.dot(a, b.T, acc)
   acc2 = tl.dot(a2, b.T, acc2)
 cols = tl.arange(0, BN)
 ocol = n_t * BN + cols
 rows1 = m_t * BM + tl.arange(0, BM)
 rows2 = t_row + tl.arange(0, TAIL)
 if SPLIT == 1:
  tl.store(o_ptr + rows1[:, None] * som + ocol[None, :], acc.to(tl.bfloat16, fp_downcast_rounding="rtne"),
   mask=(rows1[:, None] < M) & (ocol[None, :] < N))
  tl.store(o_ptr + rows2[:, None] * som + ocol[None, :], acc2.to(tl.bfloat16, fp_downcast_rounding="rtne"),
   mask=(rows2[:, None] < M) & (ocol[None, :] < N) & last_m)
 else:
  TR: tl.constexpr = BM + TAIL
  tile_elems = TR * BN
  loc1 = tl.arange(0, BM)[:, None] * BN + cols[None, :]
  loc2 = (BM + tl.arange(0, TAIL))[:, None] * BN + cols[None, :]
  pbase = (tile * SPLIT + split) * tile_elems
  if PART_BF16:
   wsb = ws_ptr.to(tl.pointer_type(tl.bfloat16))
   tl.store(wsb + pbase + loc1, acc.to(tl.bfloat16, fp_downcast_rounding="rtne"))
   tl.store(wsb + pbase + loc2, acc2.to(tl.bfloat16, fp_downcast_rounding="rtne"))
  else:
   tl.store(ws_ptr + pbase + loc1, acc)
   tl.store(ws_ptr + pbase + loc2, acc2)
  dep = _bg2__fence_all(NT, INTERP)
  tl.debug_barrier()
  RB: tl.constexpr = RED_ROWS
  if RED_WAIT and not INTERP:
   tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="release", scope="gpu")
   c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
   it = 0
   while (c < SPLIT) & (it < 4000000):
    c = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
    it += 1
   if c < SPLIT:
    tl.atomic_add(cnt_ptr + 2 * CNT_HALF - 1, 1, sem="relaxed", scope="gpu")
   dep2 = _bg2__fence_all(NT, INTERP)
   r_lo = split
   r_step = SPLIT
   r_hi = TR // RB
  else:
   prev = tl.atomic_add(cnt_ptr + tile, 1 + dep, sem="acq_rel", scope="gpu")
   dep2 = _bg2__fence_all(NT, INTERP)
   r_lo = 0
   r_step = 1
   r_hi = tl.where(prev == SPLIT - 1, TR // RB, 0)
  for rb in tl.range(r_lo, r_hi, r_step):
   rr = rb * RB + tl.arange(0, RB)
   rloc = rr[:, None] * BN + cols[None, :]
   s = tl.zeros((RB, BN), dtype=tl.float32)
   for j in tl.static_range(SPLIT):
    if PART_BF16:
     s += tl.load(ws_ptr.to(tl.pointer_type(tl.bfloat16)) + (tile * SPLIT + j) * tile_elems + rloc,
      cache_modifier=".cg").to(tl.float32)
    else:
     s += tl.load(ws_ptr + (tile * SPLIT + j) * tile_elems + rloc, cache_modifier=".cg")
   orow = tl.where(rr < BM, m_t * BM + rr, t_row + rr - BM)
   ok = (orow < M) & ((rr < BM) | last_m)
   tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16, fp_downcast_rounding="rtne"),
    mask=ok[:, None] & (ocol[None, :] < N))
  if RED_WAIT and not INTERP:
   tl.debug_barrier()
   done = tl.atomic_add(cnt_ptr + CNT_HALF + tile, 1, sem="acq_rel", scope="gpu")
   if done == SPLIT - 1:
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    tl.atomic_xchg(cnt_ptr + CNT_HALF + tile, 0, sem="relaxed", scope="gpu")
  else:
   if prev == SPLIT - 1:
    tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
def _bg2_block_weight(w, BN, BK):
 N, K = w.shape
 assert N % BN == 0 and K % BK == 0
 return w.reshape(N // BN, BN, K // BK, BK).permute(0, 2, 1, 3).contiguous().reshape(N * K // BK, BK)
def _bg2_tail_active(c, m):
 t = c.get("TAIL", 0)
 return bool(t) and m >= c["BM"] and 0 < m % c["BM"] <= t
def _bg2_ws_floats(c, m, n):
 if c["SPLIT"] == 1:
  return 0
 if _bg2_tail_active(c, m):
  return (m // c["BM"]) * -(-n // c["BN"]) * c["SPLIT"] * (c["BM"] + c["TAIL"]) * c["BN"]
 if c.get("RED", 0) == 2:
  return -(-m // c["BM"]) * -(-n // c["BN"]) * c["BM"] * c["BN"]
 return -(-m // c["BM"]) * -(-n // c["BN"]) * c["SPLIT"] * c["BM"] * c["BN"]
_bg2_WS_FLOATS = 8 * 1024 * 1024
_bg2_CNT_INTS = 8192
_bg2_CNT_HALF = 4096
def _bg2_num_sms(device):
 if str(device).startswith("cuda") and torch.cuda.is_available():
  return torch.cuda.get_device_properties(torch.device(device)).multi_processor_count
 return 132
def _bg2_red_rows(c):
 rb = max(1, min(c["BM"], (32 * c["num_warps"] * 16) // c["BN"]))
 if c.get("RED", 0) == 1 and c["SPLIT"] > 1:
  t = max(1, c["BM"] // (2 * c["SPLIT"]))
  rb = min(rb, 1 << (t.bit_length() - 1))
 return rb
def _bg2_make_state(device):
 return {"ws": torch.zeros(_bg2_WS_FLOATS, dtype=torch.float32, device=device),
  "wsz": torch.zeros(_bg2_WS_FLOATS, dtype=torch.float32, device=device),
  "cnt": torch.zeros(_bg2_CNT_INTS, dtype=torch.int32, device=device), "sms": _bg2_num_sms(device)}
_bg2__OCC = {}
def _bg2__occupancy(args, kw, device, kern=None):
 kern = kern or _bg2__bigm_kernel
 key = tuple(sorted((k, v) for k, v in kw.items())) + ((("kern", kern.fn.__name__ if hasattr(kern, "fn") else str(kern)),))
 if key not in _bg2__OCC:
  occ = 0
  try:
   k = kern.warmup(*args, grid=(1,), **kw)
   k._init_handles()
   p = torch.cuda.get_device_properties(device)
   threads = 32 * kw["num_warps"]
   smem_sm = getattr(p, "shared_memory_per_multiprocessor", 233472)
   regs = -(-max(int(k.n_regs), 1) // 8) * 8
   occ = min(smem_sm // (int(k.metadata.shared) + 1024), 65536 // (regs * threads), 2048 // threads)
  except Exception:
   occ = 0
  _bg2__OCC[key] = max(0, int(occ))
 return _bg2__OCC[key]
def _bg2_gemm(x, w, c, st, out=None, wb=None):
 M, K = x.shape
 N = w.shape[0]
 assert K % c["BK"] == 0
 if out is None:
  out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
 tiles = -(-M // c["BM"]) * -(-N // c["BN"])
 if c["SPLIT"] > 1 and (_bg2_ws_floats(c, M, N) > st["ws"].numel() or tiles >= _bg2_CNT_HALF):
  s = c["SPLIT"] if tiles < _bg2_CNT_HALF else 1
  while s > 1 and _bg2_ws_floats(dict(c, SPLIT=s), M, N) > st["ws"].numel():
   s -= 1
  c = dict(c, SPLIT=s)
 red_wait = int(c.get("RED", 0)) if c["SPLIT"] > 1 else 0
 use_tma = bool(c["USE_TMA"]) and TensorDescriptor is not None
 if use_tma and _bg2_tail_active(c, M):
  return _bg2__gemm_tail(x, w, c, st, out, wb, min(red_wait, 1))
 if use_tma:
  xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
  if c.get("BLK", 0):
   assert wb is not None and wb.shape[0] * wb.shape[1] == N * K and wb.shape[1] == c["BK"]
   wd = TensorDescriptor.from_tensor(wb, [c["BN"], c["BK"]])
  else:
   wd = TensorDescriptor.from_tensor(w, [c["BN"], c["BK"]])
 else:
  xd = wd = None
 grid = (tiles * c["SPLIT"],)
 args = (x, w, out, st["wsz"] if red_wait == 2 else st["ws"], st["cnt"], xd, wd, M, N, K, x.stride(0), w.stride(0), out.stride(0))
 kw = dict(BM=c["BM"], BN=c["BN"], BK=c["BK"], SPLIT=c["SPLIT"], USE_TMA=int(use_tma),
  NUM_STAGES=c["num_stages"], INTERP=_bg2_INTERP, CNT_HALF=_bg2_CNT_HALF, PART_BF16=int(bool(c.get("PB", 0))),
  NT=32 * c["num_warps"], W_BLK=int(bool(c.get("BLK", 0)) and use_tma), num_warps=c["num_warps"], num_stages=c["num_stages"])
 if red_wait == 1 and not _bg2_INTERP:
  if grid[0] > st["sms"] * _bg2__occupancy(args, dict(kw, RED_ROWS=_bg2_red_rows(dict(c, RED=1)), RED_WAIT=1), x.device):
   red_wait = 0
 _bg2__bigm_kernel[grid](*args, RED_ROWS=_bg2_red_rows(dict(c, RED=red_wait)), RED_WAIT=red_wait, **kw)
 return out
def _bg2__gemm_tail(x, w, c, st, out, wb, red_wait):
 M, K = x.shape
 N = w.shape[0]
 T = c["TAIL"]
 xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
 x2d = TensorDescriptor.from_tensor(x, [T, c["BK"]])
 if c.get("BLK", 0):
  assert wb is not None and wb.shape[0] * wb.shape[1] == N * K and wb.shape[1] == c["BK"]
  wd = TensorDescriptor.from_tensor(wb, [c["BN"], c["BK"]])
 else:
  wd = TensorDescriptor.from_tensor(w, [c["BN"], c["BK"]])
 grid = ((M // c["BM"]) * -(-N // c["BN"]) * c["SPLIT"],)
 args = (out, st["ws"], st["cnt"], xd, x2d, wd, M, N, K, out.stride(0))
 kw = dict(BM=c["BM"], BN=c["BN"], BK=c["BK"], SPLIT=c["SPLIT"], TAIL=T, NUM_STAGES=c["num_stages"], INTERP=_bg2_INTERP,
  CNT_HALF=_bg2_CNT_HALF, PART_BF16=int(bool(c.get("PB", 0))), NT=32 * c["num_warps"],
  W_BLK=int(bool(c.get("BLK", 0))), num_warps=c["num_warps"], num_stages=c["num_stages"])
 rr = lambda red: min(T, _bg2_red_rows(dict(c, RED=red)))
 if red_wait == 1 and not _bg2_INTERP:
  if grid[0] > st["sms"] * _bg2__occupancy(args, dict(kw, RED_ROWS=rr(1), RED_WAIT=1), x.device, _bg2__bigm_tail_kernel):
   red_wait = 0
 _bg2__bigm_tail_kernel[grid](*args, RED_ROWS=rr(red_wait), RED_WAIT=red_wait, **kw)
 return out
@triton.jit
def _c7n__woffs(rn, rk, K, PR: tl.constexpr, PC: tl.constexpr):
 if PC == 0:
  return rn[:, None] * K + rk[None, :]
 else:
  ro = (rn // PR) * (PR * K) + (rn % PR) * PC
  co = (rk // PC) * (PR * PC) + (rk % PC)
  return ro[:, None] + co[None, :]
@triton.jit
def _c7n__dot(x_ptr, w_ptr, out_ptr, ws_ptr, cnt_ptr, M, N, K, k_per_split, stride_xm,
 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr,
 NUM_STAGES: tl.constexpr, PR: tl.constexpr, PC: tl.constexpr, FENCE: tl.constexpr,
 INTERP: tl.constexpr, SWAP: tl.constexpr, RED: tl.constexpr = 1):
 pid_n = tl.program_id(0)
 pid_k = tl.program_id(1)
 pid_m = tl.program_id(2)
 rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
 rk = tl.arange(0, BLOCK_K)
 rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
 nmask = rn < N
 mmask = rm < M
 k_lo = pid_k * k_per_split
 if SWAP:
  acct = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
 else:
  acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
 for k0 in tl.range(k_lo, k_lo + k_per_split, BLOCK_K, num_stages=NUM_STAGES):
  w = tl.load(w_ptr + _c7n__woffs(rn, k0 + rk, K, PR, PC), mask=nmask[:, None], other=0.0)
  x = tl.load(x_ptr + rm[:, None] * stride_xm + (k0 + rk)[None, :], mask=mmask[:, None], other=0.0)
  if INTERP:
   w = w.to(tl.float32)
   x = x.to(tl.float32)
  if SWAP:
   acct = tl.dot(w, tl.trans(x), acct)
  else:
   acc += tl.dot(x, tl.trans(w))
 if SWAP:
  acc = tl.trans(acct)
 tile = pid_m * tl.num_programs(0) + pid_n
 _c7n__epilogue(acc, out_ptr, ws_ptr, cnt_ptr, rm, rn, M, N, tile, pid_k, BLOCK_M, BLOCK_N, SPLIT, FENCE, RED)
_clk_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _clk__cluster_sync(dep):
 return tl.inline_asm_elementwise(
  "barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;",
  "=r,r", [dep], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _clk__rank_base(local_off, rank):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmapa.shared::cluster.u32 $0, a, $2;\n\t}",
  "=r,r,r", [local_off, rank], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _clk__st_cluster2(addr, val):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .pred p, q;\n\t.reg .u32 t, u;\n\tadd.u32 t, $2, 4;\n\tsetp.eq.u32 p, t, $3;\n\t"
  "and.b32 u, $2, 7;\n\tsetp.eq.and.u32 p, u, 0, p;\n\t"
  "@p st.shared::cluster.v2.f32 [$2], {$4, $5};\n\t@!p st.shared::cluster.f32 [$2], $4;\n\t"
  "@!p st.shared::cluster.f32 [$3], $5;\n\tmov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\t}",
  "=r,=r,r,r,f,f", [addr, val], dtype=tl.int32, is_pure=False, pack=2)
@triton.jit
def _clk__ld_local(local_off):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}",
  "=f,r", [local_off], dtype=tl.float32, is_pure=False, pack=1)
@triton.jit
def _clk__prefetch_l2(ptr, ok, nbytes):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .pred p, q;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\t"
  "setp.ne.u32 q, $2, 0;\n\tand.pred p, p, q;\n\t@p cp.async.bulk.prefetch.L2.global [$1], $3;\n\t"
  "mov.u32 $0, 0;\n\t}",
  "=r,l,r,r", [ptr.to(tl.int64, bitcast=True), ok.to(tl.int32), nbytes], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _clk__clsk_kernel(x_desc, w_desc, o_ptr, ws_ptr, wb_ptr, M, N, K, som, red_off,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
 NUM_STAGES: tl.constexpr, RED: tl.constexpr, RPO: tl.constexpr, RP: tl.constexpr,
 RB: tl.constexpr, BNP: tl.constexpr, INTERP: tl.constexpr, PHASE: tl.constexpr,
 WBLK: tl.constexpr = 0, PF: tl.constexpr = 0):
 pid = tl.program_id(0)
 rank = pid % SPLIT
 tile = pid // SPLIT
 tiles_m = tl.cdiv(M, BM)
 m_t = tile % tiles_m
 n_t = tile // tiles_m
 kt = K // BK
 base = kt // SPLIT
 rem = kt % SPLIT
 k_lo = rank * base + tl.minimum(rank, rem)
 k_n = base + (rank < rem).to(tl.int32)
 tile_elems = BM * BN
 cols = tl.arange(0, BN)
 ocol = n_t * BN + cols
 if PHASE == 0:
  acc = tl.zeros((BM, BN), dtype=tl.float32)
  wt0 = n_t * kt + k_lo
  if PF > 0 and not INTERP:
   for j in tl.static_range(PF):
    _clk__prefetch_l2(wb_ptr + (wt0 + j).to(tl.int64) * (BN * BK), j < k_n, BN * BK * 2)
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   kk = (k_lo + i) * BK
   a = x_desc.load([m_t * BM, kk])
   if WBLK:
    b = w_desc.load([(wt0 + i) * BN, 0])
   else:
    b = w_desc.load([n_t * BN, kk])
   if PF > 0 and not INTERP:
    _clk__prefetch_l2(wb_ptr + (wt0 + i + PF).to(tl.int64) * (BN * BK), i + PF < k_n, BN * BK * 2)
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
  rows = tl.arange(0, BM)
  if SPLIT == 1:
   orow = m_t * BM + rows
   tl.store(o_ptr + orow[:, None] * som + ocol[None, :], acc.to(tl.bfloat16),
    mask=(orow[:, None] < M) & (ocol[None, :] < N))
  elif RED == 1 and not INTERP:
   owner = rows // RPO
   loc = ((rank * RPO + rows - owner * RPO) * BNP)[:, None] + cols[None, :]
   b0 = _clk__rank_base(red_off, 0)
   rb = tl.zeros((BM,), dtype=tl.int32) + b0
   for j in tl.static_range(1, SPLIT):
    bj = _clk__rank_base(red_off, j)
    rb = tl.where(owner == j, bj, rb)
   addr = rb[:, None] + loc * 4
   _clk__st_cluster2(addr, acc)
   dep = _clk__cluster_sync(0)
   for c in tl.static_range(RP // RB):
    lr = c * RB + tl.arange(0, RB)
    s = tl.zeros((RB, BN), dtype=tl.float32)
    lrc = tl.minimum(lr, RPO - 1)
    for j in tl.static_range(SPLIT):
     lo = red_off + dep * 64 + (((j * RPO + lrc) * BNP)[:, None] + cols[None, :]) * 4
     s += _clk__ld_local(lo)
    trow = rank * RPO + lr
    orow = m_t * BM + trow
    tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16),
     mask=((lr < RPO) & (trow < BM) & (orow < M))[:, None] & (ocol[None, :] < N))
  else:
   loc = rows[:, None] * BN + cols[None, :]
   tl.store(ws_ptr + (tile * SPLIT + rank) * tile_elems + loc, acc)
   if not INTERP:
    dep = _clk__cluster_sync(0)
    _clk__reduce_ws(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t, dep,
     BM, BN, SPLIT, RPO, RP, RB)
 else:
  _clk__reduce_ws(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t, 0, BM, BN, SPLIT, RPO, RP, RB)
@triton.jit
def _clk__reduce_ws(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t, dep,
 BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr, RPO: tl.constexpr, RP: tl.constexpr,
 RB: tl.constexpr):
 cols = tl.arange(0, BN)
 ocol = n_t * BN + cols
 tile_elems = BM * BN
 for c in tl.static_range(RP // RB):
  lr = c * RB + tl.arange(0, RB)
  trow = rank * RPO + lr
  ok = (lr < RPO) & (trow < BM)
  s = tl.zeros((RB, BN), dtype=tl.float32)
  for j in tl.static_range(SPLIT):
   p = ws_ptr + dep * 64 + (tile * SPLIT + j) * tile_elems + trow[:, None] * BN + cols[None, :]
   s += tl.load(p, mask=ok[:, None], other=0.0, cache_modifier=".cg")
  orow = m_t * BM + trow
  tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16),
   mask=(ok & (orow < M))[:, None] & (ocol[None, :] < N))
def _clk_make_cfg(BM, BN, BK, SPLIT, num_warps=8, num_stages=4, RED=1, RB=None, WBLK=0, PF=0):
 return {"BM": BM, "BN": BN, "BK": BK, "SPLIT": SPLIT, "num_warps": num_warps, "num_stages": num_stages,
  "RED": RED if SPLIT > 1 else 0, "RB": RB, "WBLK": int(WBLK or PF > 0), "PF": int(PF)}
def _clk_cfg_name(c):
 red = {0: "", 1: "D", 2: "G"}[c["RED"]] if c["SPLIT"] > 1 else ""
 return (f"cl{c['BM']}x{c['BN']}k{c['BK']}s{c['SPLIT']}w{c['num_warps']}st{c['num_stages']}{red}"
  f"{'B' if c.get('WBLK') else ''}{('p%d' % c['PF']) if c.get('PF') else ''}")
def _clk_parse_name(nm):
 import re
 g = re.fullmatch(r"cl(\d+)x(\d+)k(\d+)s(\d+)w(\d+)st(\d+)([DG]?)(B?)(?:p(\d+))?", nm)
 if not g:
  raise ValueError(nm)
 a = [int(v) for v in g.groups()[:6]]
 return _clk_make_cfg(*a, RED={"": 0, "D": 1, "G": 2}[g.group(7)], WBLK=1 if g.group(8) else 0,
  PF=int(g.group(9) or 0))
def _clk_block_weight(w, BN, BK):
 N, K = w.shape
 assert N % BN == 0 and K % BK == 0
 return w.reshape(N // BN, BN, K // BK, BK).permute(0, 2, 1, 3).contiguous().reshape(N * K // BK, BK)
def _clk__pow2(v):
 return 1 << max(0, (int(v) - 1).bit_length())
def _clk_derived(c):
 S, BM, BN = c["SPLIT"], c["BM"], c["BN"]
 rpo = -(-BM // S)
 rp = _clk__pow2(rpo)
 nt = 32 * c["num_warps"]
 rb = c.get("RB") or max(1, min(rp, (nt * 16) // BN))
 bnp = BN + 8
 return {"RPO": rpo, "RP": rp, "RB": min(rb, rp), "BNP": bnp, "red_bytes": S * rpo * bnp * 4}
_clk_SMEM_MAX = 232448
class _clk_Runner:
 def __init__(self, c, M, N, K, x, w, out, ws, wb=None):
  self.c = c
  self.M, self.N, self.K = M, N, K
  d = _clk_derived(c)
  self.d = d
  S = c["SPLIT"]
  tiles = -(-M // c["BM"]) * -(-N // c["BN"])
  self.tiles = tiles
  self.kw = dict(BM=c["BM"], BN=c["BN"], BK=c["BK"], SPLIT=S, NUM_STAGES=c["num_stages"], RED=c["RED"],
   RPO=d["RPO"], RP=d["RP"], RB=d["RB"], BNP=d["BNP"], INTERP=_clk_INTERP,
   WBLK=c.get("WBLK", 0), PF=c.get("PF", 0))
  if c.get("WBLK"):
   assert wb is not None and wb.shape == (N * K // c["BK"], c["BK"])
  self.wb = wb
  if c["RED"] == 2 or _clk_INTERP:
   assert ws is not None and ws.numel() >= tiles * S * c["BM"] * c["BN"]
  self.ws = ws
  self.ck = None
  self.red_off = 0
  if not _clk_INTERP:
   xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
   wd = TensorDescriptor.from_tensor(wb if c.get("WBLK") else w, [c["BN"], c["BK"]])
   self.wd = wd
   args = (xd, wd, out, ws if ws is not None else out, wb if c.get("WBLK") else w, M, N, K, out.stride(0), 0)
   ck = _clk__clsk_kernel.warmup(*args, grid=(tiles * S,), PHASE=0, num_warps=c["num_warps"],
    num_stages=c["num_stages"], **self.kw)
   names = list(_clk__clsk_kernel.arg_names)
   self.n_rt = len(args)
   allkw = dict(self.kw, PHASE=0)
   self.const_tail = tuple(allkw[nm] for nm in names[self.n_rt:])
   ck._init_handles()
   shared = int(ck.metadata.shared)
   if c["RED"] == 1:
    self.red_off = (shared + 127) // 128 * 128
    dyn = self.red_off + d["red_bytes"]
   else:
    dyn = shared
   if dyn > _clk_SMEM_MAX:
    raise RuntimeError(f"{_clk_cfg_name(c)}: smem {dyn} > {_clk_SMEM_MAX}")
   self.dyn = dyn
   self.max_clusters = None
   if S > 1:
    self.max_clusters = int(triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(
     ck.function, dyn, S))
   ck.packed_metadata = (ck.metadata.num_warps, S, dyn)
   ck._run.num_ctas = S
   self.ck = ck
   self.launch = ck[(tiles, 1, 1)]
 def __call__(self, x, w, out):
  c = self.c
  M, N, K = self.M, self.N, self.K
  wsrc = self.wb if c.get("WBLK") else w
  if _clk_INTERP:
   xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
   wd = TensorDescriptor.from_tensor(wsrc, [c["BN"], c["BK"]])
   grid = (self.tiles * c["SPLIT"],)
   ws = self.ws if self.ws is not None else out
   _clk__clsk_kernel[grid](xd, wd, out, ws, wsrc, M, N, K, out.stride(0), 0, PHASE=0, **self.kw)
   if c["SPLIT"] > 1:
    _clk__clsk_kernel[grid](xd, wd, out, ws, wsrc, M, N, K, out.stride(0), 0, PHASE=1, **self.kw)
   return out
  xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
  self.launch(xd, self.wd, out, self.ws if self.ws is not None else out, wsrc, M, N, K, out.stride(0),
   self.red_off, *self.const_tail)
  return out
_clr_LAYERS = ("qkv_gate", "pooler", "unpooler", "o")
_clr_WS_FLOATS = 24 << 20
def _clr_prepare(weights, eager_m=(128, 136, 256, 264)):
 dev = weights["qkv_gate"].device
 st = {"w": {k: weights[k].contiguous() for k in _clr_LAYERS}, "ws": None, "runners": {}, "bad": set(), "wb": {}}
 if any(_clr_CL.parse_name(nm)["RED"] == 2 for (_, _, _, nm) in _clr_ROUTES) or _clr_CL.INTERP:
  st["ws"] = torch.empty(_clr_WS_FLOATS, dtype=torch.float32, device=dev)
 for (ly, lo, hi, nm) in _clr_ROUTES:
  for m in eager_m:
   if lo <= m <= hi:
    x = torch.zeros((m, weights[ly].shape[1]), dtype=torch.bfloat16, device=dev)
    _clr_get_runner(st, ly, m, nm, x)
 return st
def _clr__ws_need(c, m, n):
 return -(-m // c["BM"]) * -(-n // c["BN"]) * c["SPLIT"] * c["BM"] * c["BN"]
def _clr_get_runner(st, layer, m, nm, x):
 key = (layer, m, nm)
 r = st["runners"].get(key)
 if r is not None or key in st["bad"]:
  return r
 c = _clr_CL.parse_name(nm)
 w = st["w"][layer]
 n, k = w.shape
 if k % c["BK"] or n % c["BN"]:
  st["bad"].add(key)
  return None
 ws = None
 if c["RED"] == 2 or (_clr_CL.INTERP and c["SPLIT"] > 1):
  if st["ws"] is None:
   st["ws"] = torch.empty(_clr_WS_FLOATS, dtype=torch.float32, device=w.device)
  if _clr__ws_need(c, m, n) > st["ws"].numel():
   st["bad"].add(key)
   return None
  ws = st["ws"]
 wb = None
 if c.get("WBLK"):
  bk = (layer, c["BN"], c["BK"])
  if bk not in st["wb"]:
   st["wb"][bk] = _clr_CL.block_weight(w, c["BN"], c["BK"])
  wb = st["wb"][bk]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
 try:
  r = _clr_CL.Runner(c, m, n, k, x, w, out, ws, wb)
 except Exception:
  st["bad"].add(key)
  return None
 st["runners"][key] = r
 return r
def _clr_run(data, st, nm):
 x, cfg = data["x"], data["config"]
 layer, m, n = cfg["layer"], x.shape[0], cfg["n"]
 if layer not in st["w"] or n != st["w"][layer].shape[0]:
  return None
 x = x.contiguous()
 r = _clr_get_runner(st, layer, m, nm, x)
 if r is None:
  return None
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 return r(x, st["w"][layer], out)
_rk_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_rk_N_OUT, _rk_K_DIM = 256, 8192
_rk_N_SLOTS = 128
_rk_SLOT_TILES = 64
_rk_SLOT_THREADS = 256
@triton.jit
def _rk__fence(dummy, INTERP: tl.constexpr):
 if not INTERP:
  tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.b32 $0, $1;", "=r,r", [dummy], dtype=tl.int32,
   is_pure=False, pack=1)
@triton.jit
def _rk__spin_until_ne(ptr, e, INTERP: tl.constexpr):
 # bounded: v = *ptr (acquire) once v != e; traps after 2 s of %globaltimer (a genuine deadlock)
 if INTERP:
  v = tl.load(ptr)
 else:
  v = tl.inline_asm_elementwise(
   "{\n.reg .pred p;\n.reg .u64 t0, t1;\nmov.u64 t0, %globaltimer;\nSPIN:\nld.acquire.gpu.global.b32 $0, [$1];\n"
   "setp.ne.s32 p, $0, $2;\n@p bra DONE;\nmov.u64 t1, %globaltimer;\nsub.u64 t1, t1, t0;\n"
   "setp.lt.u64 p, t1, 2000000000;\n@p bra SPIN;\ntrap;\nDONE:\n}",
   "=r,l,r", [ptr, e], dtype=tl.int32, is_pure=False, pack=1)
 return v
@triton.jit
def _rk_rk_kernel(x_ptr, wh_ptr, wl_ptr, out_ptr, arrive_ptr, done_ptr, M, sxm,
 K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
 S: tl.constexpr, SWAP: tl.constexpr, NT: tl.constexpr,
 POLL_FENCE: tl.constexpr, DIAG: tl.constexpr, MODE: tl.constexpr, INTERP: tl.constexpr,
 TMA: tl.constexpr = 0, BLK: tl.constexpr = 0):
 pid_n = tl.program_id(0)
 pid_m = tl.program_id(1)
 z = tl.program_id(2)
 tile = pid_m * tl.num_programs(0) + pid_n
 rm = pid_m * BM + tl.arange(0, BM)
 rn = pid_n * BN + tl.arange(0, BN)
 mmask = rm < M
 if SWAP:
  omask = (rn < N)[:, None] & mmask[None, :]
  offs = rn[:, None] + rm[None, :] * N
  zero = tl.zeros((BN, BM), dtype=tl.float32)
 else:
  omask = mmask[:, None] & (rn < N)[None, :]
  offs = rm[:, None] * N + rn[None, :]
  zero = tl.zeros((BM, BN), dtype=tl.float32)
 if z == 0:
  if DIAG != 2:
   tl.store(out_ptr + offs, zero, mask=omask)
   _rk__fence(z, INTERP)
   tl.debug_barrier()
  if DIAG == 0:
   tl.atomic_add(done_ptr + tile, -S, sem="release", scope="gpu")   # 0 -> -S: this call's out tile is zeroed
 else:
  sid = z - 1
  th = tl.arange(0, NT)
  rk = tl.arange(0, BK)
  NKB: tl.constexpr = K // BK
  kb0 = (sid * NKB) // S
  kb1 = ((sid + 1) * NKB) // S
  k0 = kb0 * BK
  if not TMA:
   x_ptrs = x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :]
  if MODE == 0:
   if BLK:
    rl = tl.arange(0, BN)
    wh_ptrs = wh_ptr + (pid_n * NKB + kb0) * (2 * BN * BK) + rl[:, None] * BK + rk[None, :]
    wl_ptrs = wh_ptrs + BN * BK
   elif not TMA:
    wh_ptrs = wh_ptr + rn[:, None] * K + (k0 + rk)[None, :]
    wl_ptrs = wl_ptr + rn[:, None] * K + (k0 + rk)[None, :]
   acc_h = zero
   acc_l = zero
   for kb in range(kb0, kb1):
    if TMA:
     wh = wh_ptr.load([pid_n * BN, kb * BK])
     wl = wl_ptr.load([pid_n * BN, kb * BK])
     x = x_ptr.load([pid_m * BM, kb * BK])
    else:
     wh = tl.load(wh_ptrs)
     wl = tl.load(wl_ptrs)
     x = tl.load(x_ptrs, mask=mmask[:, None], other=0.0)
    if INTERP:
     wh = wh.to(tl.float32)
     wl = wl.to(tl.float32)
     x = x.to(tl.float32)
    if SWAP:
     xt = tl.trans(x)
     acc_h = tl.dot(wh, xt, acc_h)
     acc_l = tl.dot(wl, xt, acc_l)
    else:
     acc_h = tl.dot(x, tl.trans(wh), acc_h)
     acc_l = tl.dot(x, tl.trans(wl), acc_l)
    if BLK:
     wh_ptrs += 2 * BN * BK
     wl_ptrs += 2 * BN * BK
     x_ptrs += BK
    elif not TMA:
     wh_ptrs += BK
     wl_ptrs += BK
     x_ptrs += BK
   res = acc_h + acc_l
  else:
   if BLK:
    rl2 = tl.arange(0, 2 * BN)
    wc_ptrs = wh_ptr + (pid_n * NKB + kb0) * (2 * BN * BK) + rl2[:, None] * BK + rk[None, :]
   elif not TMA:
    r2 = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
    wc_ptrs = wh_ptr + r2[:, None] * K + (k0 + rk)[None, :]
   acc = tl.zeros((BM, 2 * BN), dtype=tl.float32)
   for kb in range(kb0, kb1):
    if TMA:
     wc = wh_ptr.load([pid_n * 2 * BN, kb * BK])
     x = x_ptr.load([pid_m * BM, kb * BK])
    else:
     wc = tl.load(wc_ptrs)
     x = tl.load(x_ptrs, mask=mmask[:, None], other=0.0)
    if INTERP:
     wc = wc.to(tl.float32)
     x = x.to(tl.float32)
    acc = tl.dot(x, tl.trans(wc), acc)
    if BLK:
     wc_ptrs += 2 * BN * BK
     x_ptrs += BK
    elif not TMA:
     wc_ptrs += BK
     x_ptrs += BK
   a_hi, a_lo = tl.split(tl.reshape(acc, (BM, BN, 2)))
   res = a_hi + a_lo
  if DIAG == 0:
   _rk__spin_until_ne(done_ptr + tile + th * 0, 0, INTERP)   # this call's out tile is zeroed
   tl.debug_barrier()
   tl.atomic_add(done_ptr + tile, 1, sem="relaxed", scope="gpu")   # ack, one per CTA: the S acks return done to 0
  if POLL_FENCE:
   _rk__fence(z, INTERP)
  if DIAG == 2:
   tl.store(out_ptr + offs, res, mask=omask)
  else:
   tl.atomic_add(out_ptr + offs, res, mask=omask, sem="relaxed", scope="gpu")
def _rk_prepare_router(router_w: torch.Tensor):
 r = router_w.contiguous().float()
 n, k = r.shape
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 dev = r.device
 try:
  sms = torch.cuda.get_device_properties(dev).multi_processor_count if r.is_cuda else 132
 except Exception:
  sms = 132
 return {"hi": hi.contiguous(), "lo": lo.contiguous(), "sms": sms,
  "wcat": torch.stack([hi, lo], dim=1).reshape(2 * n, k).contiguous(), "w32": r,
  "arrive": torch.zeros(_rk_N_SLOTS * _rk_SLOT_TILES * _rk_SLOT_THREADS, dtype=torch.int32, device=dev),
  "done": torch.zeros(_rk_N_SLOTS * _rk_SLOT_TILES, dtype=torch.int32, device=dev), "slots": {}}
def _rk_legal(m, cfg):
 bm, bn, s, bk, nw, ns, swap, pf = cfg[:8]
 if _rk_N_OUT % bn or _rk_K_DIM % bk or s < 1 or s > _rk_K_DIM // bk:
  return False
 tiles = (_rk_N_OUT // bn) * triton.cdiv(m, bm)
 if tiles > _rk_SLOT_TILES or nw * 32 > _rk_SLOT_THREADS:
  return False
 smem = (2 * bn + bm) * bk * 2 * max(1, ns)
 return smem <= 220 * 1024
def _rk_blocked_layout(st, mode, bn, bk):
 key = ("blk", mode, bn, bk)
 if key not in st:
  tn, nkb = _rk_N_OUT // bn, _rk_K_DIM // bk
  if mode == 1:
   w = st["wcat"].view(tn, 2 * bn, nkb, bk).permute(0, 2, 1, 3)
  else:
   w = torch.stack([st["hi"].view(tn, bn, nkb, bk), st["lo"].view(tn, bn, nkb, bk)], dim=1).permute(0, 3, 1, 2, 4)
  st[key] = w.contiguous()
 return st[key]
def _rk_run(x: torch.Tensor, st, cfg):
 m, k = x.shape
 assert k == _rk_K_DIM
 bm, bn, s, bk, nw, ns, swap, pf = cfg[:8]
 diag = cfg[8] if len(cfg) > 8 else 0
 mode = cfg[9] if len(cfg) > 9 else 0
 tma = cfg[10] if len(cfg) > 10 else 0
 blk = cfg[11] if len(cfg) > 11 else 0
 if mode == 1:
  assert not swap
 out = torch.empty((m, _rk_N_OUT), dtype=torch.float32, device=x.device)
 tn, tm = _rk_N_OUT // bn, triton.cdiv(m, bm)
 assert tn * tm <= _rk_SLOT_TILES and nw * 32 <= _rk_SLOT_THREADS, "rk: grid exceeds the counter slot"
 sl = 0   # done[] is 0 at the start and the end of every call: one slot serves every config
 nt = nw * 32
 arrive = st["arrive"][sl * _rk_SLOT_TILES * _rk_SLOT_THREADS:(sl + 1) * _rk_SLOT_TILES * _rk_SLOT_THREADS]
 done = st["done"][sl * _rk_SLOT_TILES:(sl + 1) * _rk_SLOT_TILES]
 wa, wb = (st["wcat"], st["wcat"]) if mode == 1 else (st["hi"], st["lo"])
 xa = x
 if tma:
  from triton.tools.tensor_descriptor import TensorDescriptor
  if mode == 1:
   wa = wb = TensorDescriptor.from_tensor(st["wcat"], [2 * bn, bk])
  else:
   wa, wb = TensorDescriptor.from_tensor(st["hi"], [bn, bk]), TensorDescriptor.from_tensor(st["lo"], [bn, bk])
  xa = TensorDescriptor.from_tensor(x, [bm, bk])
 if blk:
  assert not tma
  wa = wb = _rk_blocked_layout(st, mode, bn, bk)
 _rk_rk_kernel[(tn, tm, s + 1)](xa, wa, wb, out, arrive, done, m, x.stride(0),
  K=_rk_K_DIM, N=_rk_N_OUT, BN=bn, BM=bm, BK=bk, S=s, SWAP=swap,
  NT=nt, POLL_FENCE=pf, DIAG=diag, MODE=mode, INTERP=_rk_INTERP, TMA=tma, BLK=blk, num_warps=nw, num_stages=ns)
 return out
_rk_DISPATCH = [
 (16, (16, 64, 128, 4, 3, 1, 0, 1, 0)),
 (32, (32, 64, 128, 4, 3, 1, 0, 1, 1)),
 (64, (64, 64, 64, 4, 5, 0, 1, 1, 1)),
 (128, (128, 64, 64, 8, 5, 0, 1, 1, 1)),
 (1024, (128, 64, 64, 8, 6, 0, 1, 1, 1)),
 ]
def _rk_auto_cfg(m, base, sms):
 bm, bn, bk, nw, ns, swap, mode, occ, tma = base
 tiles = (_rk_N_OUT // bn) * triton.cdiv(m, bm)
 s = max(1, min(_rk_K_DIM // bk, (occ * sms) // tiles - 1))
 return (bm, bn, s, bk, nw, ns, swap, 0, 0, mode, tma)
def _rk_pick(m, sms=132):
 for mmax, base in _rk_DISPATCH:
  if m <= mmax:
   cfg = _rk_auto_cfg(m, base, sms)
   if _rk_legal(m, cfg):
    return cfg
 return _rk_auto_cfg(m, _rk_DISPATCH[-1][1], sms)
_w5e_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _w5e_w5_stream(x_ptr, w_ptr, o_ptr, ws_ptr, cnt_ptr, M, N, K, KTP, stride_xm, stride_om, KS, NS, RS,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, PATH: tl.constexpr,
 STAGES: tl.constexpr, INTERP: tl.constexpr):
 pid = tl.program_id(0)
 pid_n = pid // SPLIT
 pid_k = pid % SPLIT
 rn = pid_n * BN + tl.arange(0, BN)
 rr = tl.arange(0, BN)
 rk = tl.arange(0, BK)
 rm = tl.arange(0, BM)
 m_ok = rm < M
 kt0 = pid_k * KTP
 k_lo = kt0 * BK
 w_ptrs = w_ptr + kt0 * KS + pid_n * NS + rr[:, None] * RS + rk[None, :]
 if PATH == 0:
  acc2 = tl.zeros((BN, BK), dtype=tl.float32)
  x_ptrs = x_ptr + k_lo + rk
  for i in tl.range(0, KTP, num_stages=STAGES):
   w = tl.load(w_ptrs + i * KS)
   xv = tl.load(x_ptrs + i * BK)
   acc2 += w.to(tl.float32) * xv.to(tl.float32)[None, :]
  acc = tl.sum(acc2, axis=1)
 elif PATH == 1:
  acc = tl.zeros((BM, BN), dtype=tl.float32)
  x_ptrs = x_ptr + rm[:, None] * stride_xm + (k_lo + rk)[None, :]
  for i in tl.range(0, KTP, num_stages=STAGES):
   w = tl.load(w_ptrs + i * KS)
   xv = tl.load(x_ptrs + i * BK, mask=m_ok[:, None], other=0.0)
   if INTERP:
    acc += tl.dot(xv.to(tl.float32), tl.trans(w.to(tl.float32)))
   else:
    acc += tl.dot(xv, tl.trans(w))
 else:
  acc = tl.zeros((BN, BM), dtype=tl.float32)
  x_ptrs = x_ptr + rm[None, :] * stride_xm + (k_lo + rk)[:, None]
  for i in tl.range(0, KTP, num_stages=STAGES):
   w = tl.load(w_ptrs + i * KS)
   xt = tl.load(x_ptrs + i * BK, mask=m_ok[None, :], other=0.0)
   if INTERP:
    acc += tl.dot(w.to(tl.float32), xt.to(tl.float32))
   else:
    acc += tl.dot(w, xt)
 if PATH == 0:
  o_off = rn
  o_msk = rn < N
  t_off = tl.arange(0, BN)
 elif PATH == 1:
  o_off = rm[:, None] * stride_om + rn[None, :]
  o_msk = m_ok[:, None]
  t_off = rm[:, None] * BN + tl.arange(0, BN)[None, :]
 else:
  o_off = rm[None, :] * stride_om + rn[:, None]
  o_msk = m_ok[None, :]
  t_off = rm[None, :] * BN + tl.arange(0, BN)[:, None]
 if SPLIT == 1:
  tl.store(o_ptr + o_off, acc.to(tl.bfloat16), mask=o_msk)
 else:
  TILE: tl.constexpr = BM * BN
  ws_tile = ws_ptr + pid_n * (SPLIT * TILE)
  tl.store(ws_tile + pid_k * TILE + t_off, acc, mask=o_msk)
  tl.debug_barrier()
  prev = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
  if prev == SPLIT - 1:
   tot = tl.load(ws_tile + t_off, mask=o_msk, other=0.0, cache_modifier=".cg")
   for s in tl.static_range(1, SPLIT):
    tot += tl.load(ws_tile + s * TILE + t_off, mask=o_msk, other=0.0, cache_modifier=".cg")
   tl.store(o_ptr + o_off, tot.to(tl.bfloat16), mask=o_msk)
   tl.atomic_xchg(cnt_ptr + pid_n, 0, sem="relaxed", scope="gpu")
_w5e_WS_ELEMS = 16 * 64 * 8192
_w5e_CNT_ELEMS = 8192 // 8
def _w5e__pack(w, bn, bk, pk):
 n, k = w.shape
 t = w.view(n // bn, bn, k // bk, bk)
 t = t.permute(2, 0, 1, 3) if pk == 1 else t.permute(0, 2, 1, 3)
 return t.contiguous().view(-1)
_w11_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_w11_WS_FLOATS = 16 * 64 * 8192
_w11_ACC_FLOATS = 64 * 8192
_w11_CNT_MAX = 8192
@triton.jit
def _w11__w11_fence(dummy, INTERP: tl.constexpr):
 if not INTERP:
  tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, $1;", "=r,r", [dummy], dtype=tl.int32,
   is_pure=False, pack=1)
@triton.jit
def _w11__w11_part(acc, rm, rn, nmask, s, M, N, ws_ptr, acc_ptr, RED: tl.constexpr):
 omask = (rm < M)[:, None] & nmask[None, :]
 if RED == 0:
  tl.store(ws_ptr + (s * M + rm)[:, None] * N + rn[None, :], acc, mask=omask, cache_modifier=".cg")
 else:
  tl.atomic_add(acc_ptr + rm[:, None] * N + rn[None, :], acc, mask=omask, sem="relaxed", scope="gpu")
@triton.jit
def _w11__w11_fin(acc, rm, rn, nmask, s, M, N, ws_ptr, acc_ptr, o_ptr, BM: tl.constexpr, BN: tl.constexpr,
 SPLIT: tl.constexpr, RED: tl.constexpr, RU: tl.constexpr):
 omask = (rm < M)[:, None] & nmask[None, :]
 if RED == 0:
  tot = tl.zeros((BM, BN), dtype=tl.float32)
  for j0 in range(0, SPLIT, RU):
   for jj in tl.static_range(RU):
    j = j0 + jj
    jp = ws_ptr + (j * M + rm)[:, None] * N + rn[None, :]
    pj = tl.load(jp, mask=omask & (j != s), other=0.0, cache_modifier=".cg")
    tot += tl.where(j == s, acc, pj)
 else:
  ap = acc_ptr + rm[:, None] * N + rn[None, :]
  tot = tl.load(ap, mask=omask, other=0.0, cache_modifier=".cg")
  tl.debug_barrier()
  tl.store(ap, tl.zeros((BM, BN), dtype=tl.float32), mask=omask, cache_modifier=".cg")
 tl.store(o_ptr + rm[:, None] * N + rn[None, :], tot.to(tl.bfloat16), mask=omask)
@triton.jit
def _w11__w11_prefetch(ptrs, INTERP: tl.constexpr):
 if not INTERP:
  tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;", "=r,l", [ptrs],
   dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _w11_w11_skgemm(x_ptr, w_ptr, o_ptr, ws_ptr, acc_ptr, cnt_ptr, M, N, K,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, KS: tl.constexpr,
 NT: tl.constexpr, RED: tl.constexpr, EV: tl.constexpr, ORD: tl.constexpr, MT: tl.constexpr,
 PK: tl.constexpr, RU: tl.constexpr, BAL: tl.constexpr, SWAP: tl.constexpr, PF: tl.constexpr,
 INTERP: tl.constexpr):
 pid = tl.program_id(0)
 pid_m = tl.program_id(1)
 if ORD == 0:
  tile = pid // SPLIT
  s = pid % SPLIT
 else:
  tile = pid % NT
  s = pid // NT
 rm0 = pid_m * (BM * MT) + tl.arange(0, BM)
 rm1 = rm0 + BM
 if BAL > 0:
  r0 = (tile * N) // BAL
  r1 = ((tile + 1) * N) // BAL
  rn = r0 + tl.arange(0, BN)
  nmask = rn < r1
 else:
  rn = tile * BN + tl.arange(0, BN)
  nmask = rn < N
 rk = tl.arange(0, BK)
 kbase = s * KS
 xp0 = x_ptr + rm0[:, None] * K + (kbase + rk)[None, :]
 xp1 = x_ptr + rm1[:, None] * K + (kbase + rk)[None, :]
 WSTEP: tl.constexpr = BN * PK + (1 - PK)
 if PK:
  wp = w_ptr + (tile * (K // BK) + kbase // BK).to(tl.int64) * (BN * BK) \
   + tl.arange(0, BN)[:, None] * BK + rk[None, :]
 else:
  wp = w_ptr + rn[:, None] * K + (kbase + rk)[None, :]
 acc0 = tl.zeros((BM, BN), dtype=tl.float32)
 acc1 = tl.zeros((BM, BN), dtype=tl.float32)
 accT = tl.zeros((BN, BM), dtype=tl.float32)
 if PF > 0:
  if PK:
   pfo = tl.arange(0, BN * BK // 64) * 64
   pfp = w_ptr + (tile * (K // BK) + kbase // BK).to(tl.int64) * (BN * BK) + pfo
  else:
   pfr = tl.minimum(rn, N - 1)
   pfp = w_ptr + pfr[:, None] * K + (kbase + tl.arange(0, BK // 64) * 64)[None, :]
 for kk in range(0, KS, BK):
  if PF > 0:
   kpf = tl.minimum(kk + PF * BK, KS - BK)
   _w11__w11_prefetch(pfp + kpf * WSTEP, INTERP)
  if BAL > 0:
   if EV:
    wv = tl.load(wp + kk, mask=nmask[:, None], other=0.0, eviction_policy="evict_first")
   else:
    wv = tl.load(wp + kk, mask=nmask[:, None], other=0.0)
  elif EV:
   wv = tl.load(wp + kk * WSTEP, eviction_policy="evict_first")
  else:
   wv = tl.load(wp + kk * WSTEP)
  xv0 = tl.load(xp0 + kk, mask=(rm0 < M)[:, None], other=0.0)
  if SWAP:
   if INTERP:
    accT += tl.dot(wv.to(tl.float32), tl.trans(xv0.to(tl.float32)))
   else:
    accT += tl.dot(wv, tl.trans(xv0))
  elif INTERP:
   acc0 += tl.dot(xv0.to(tl.float32), tl.trans(wv.to(tl.float32)))
  else:
   acc0 += tl.dot(xv0, tl.trans(wv))
  if MT == 2:
   xv1 = tl.load(xp1 + kk, mask=(rm1 < M)[:, None], other=0.0)
   if INTERP:
    acc1 += tl.dot(xv1.to(tl.float32), tl.trans(wv.to(tl.float32)))
   else:
    acc1 += tl.dot(xv1, tl.trans(wv))
 if SWAP:
  acc0 = tl.trans(accT)
 if SPLIT == 1:
  tl.store(o_ptr + rm0[:, None] * N + rn[None, :], acc0.to(tl.bfloat16),
   mask=(rm0 < M)[:, None] & nmask[None, :])
  if MT == 2:
   tl.store(o_ptr + rm1[:, None] * N + rn[None, :], acc1.to(tl.bfloat16),
    mask=(rm1 < M)[:, None] & nmask[None, :])
 else:
  cidx = pid_m * NT + tile
  dummy = tl.arange(0, BN)
  _w11__w11_part(acc0, rm0, rn, nmask, s, M, N, ws_ptr, acc_ptr, RED)
  if MT == 2:
   _w11__w11_part(acc1, rm1, rn, nmask, s, M, N, ws_ptr, acc_ptr, RED)
  tl.debug_barrier()
  _w11__w11_fence(dummy, INTERP)
  old = tl.atomic_add(cnt_ptr + cidx, 1, sem="acq_rel", scope="gpu")
  if old == SPLIT - 1:
   _w11__w11_fence(dummy, INTERP)
   _w11__w11_fin(acc0, rm0, rn, nmask, s, M, N, ws_ptr, acc_ptr, o_ptr, BM, BN, SPLIT, RED, RU)
   if MT == 2:
    _w11__w11_fin(acc1, rm1, rn, nmask, s, M, N, ws_ptr, acc_ptr, o_ptr, BM, BN, SPLIT, RED, RU)
   tl.atomic_xchg(cnt_ptr + cidx, 0, sem="relaxed", scope="gpu")
def _w11__bm(m, swap=0):
 if swap:
  return (16 if m <= 16 else (32 if m <= 32 else 64)), 1
 if m <= 16:
  return 16, 1
 if m <= 32:
  return 32, 1
 return 32, 2
def _w11__nt(c, n):
 return c["BAL"] if c.get("BAL") else n // c["BN"]
_osw_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _osw__osw(x_ptr, w_ptr, out_ptr, M, N, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
 EVICT: tl.constexpr, INTERP: tl.constexpr):
 pid = tl.program_id(0)
 offs_n = pid * BN + tl.arange(0, BN)
 offs_m = tl.arange(0, BM)
 offs_k = tl.arange(0, BK)
 mmask = offs_m < M
 wp = w_ptr + offs_n[:, None] * K + offs_k[None, :]
 xp = x_ptr + offs_m[None, :] * K + offs_k[:, None]
 acc = tl.zeros([BN, BM], dtype=tl.float32)
 for k0 in range(0, K, BK):
  if EVICT:
   w = tl.load(wp + k0, eviction_policy="evict_first")
  else:
   w = tl.load(wp + k0)
  xt = tl.load(xp + k0, mask=mmask[None, :], other=0.0)
  if INTERP:
   acc = tl.dot(w.to(tl.float32), xt.to(tl.float32), acc, input_precision="ieee")
  else:
   acc = tl.dot(w, xt, acc)
 optr = out_ptr + offs_m[None, :] * N + offs_n[:, None]
 tl.store(optr, acc.to(tl.bfloat16), mask=mmask[None, :])
def _osw_valid(m, n, k, BM, BN, BK, warps):
 return m <= BM and n % BN == 0 and k % BK == 0 and BM in (16, 32, 64) and BN >= 16
def _osw_osw(x, w, BM, BN, BK, warps=4, stages=4, evict=True, out=None):
 M, K = x.shape
 N = w.shape[0]
 assert _osw_valid(M, N, K, BM, BN, BK, warps), (M, N, K, BM, BN, BK)
 if out is None:
  out = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
 _osw__osw[(N // BN,)](x, w, out, M, N, K=K, BM=BM, BN=BN, BK=BK, EVICT=evict, INTERP=_osw_INTERP,
  num_warps=warps, num_stages=stages)
 return out
_skk_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
@triton.jit
def _skk__sk_kernel(x_desc, w_desc, o_ptr, ws_ptr, cnt_ptr, M, N, K, som,
 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
 NUM_STAGES: tl.constexpr, RPO: tl.constexpr, RP: tl.constexpr, RB: tl.constexpr,
 INTERP: tl.constexpr, PHASE: tl.constexpr, ORDER: tl.constexpr = 0, WBLK: tl.constexpr = 0,
 ARRIVE: tl.constexpr = 0, DIAG: tl.constexpr = 0, CL: tl.constexpr = 0, RED_OFF: tl.constexpr = 0,
 BNP: tl.constexpr = 0):
 pid = tl.program_id(0)
 tiles_m = tl.cdiv(M, BM)
 if ORDER == 0:
  rank = pid % SPLIT
  tile = pid // SPLIT
 else:
  ntiles = tiles_m * tl.cdiv(N, BN)
  rank = pid // ntiles
  tile = pid % ntiles
 m_t = tile % tiles_m
 n_t = tile // tiles_m
 kt = K // BK
 base = kt // SPLIT
 rem = kt % SPLIT
 k_lo = rank * base + tl.minimum(rank, rem)
 k_n = base + (rank < rem).to(tl.int32)
 cols = tl.arange(0, BN)
 ocol = n_t * BN + cols
 tile_elems = BM * BN
 if PHASE == 0:
  if SPLIT > 1 and ARRIVE == 1 and not INTERP:
   start = tl.load(cnt_ptr + tile, volatile=True)
  acc = tl.zeros((BM, BN), dtype=tl.float32)
  for i in tl.range(0, k_n, num_stages=NUM_STAGES):
   kk = (k_lo + i) * BK
   a = x_desc.load([m_t * BM, kk])
   if WBLK == 2:
    b = w_desc.load([(k_lo + i) * N + n_t * BN, 0])
   elif WBLK:
    b = w_desc.load([(n_t * kt + k_lo + i) * BN, 0])
   else:
    b = w_desc.load([n_t * BN, kk])
   if INTERP:
    acc = tl.dot(a.to(tl.float32), b.to(tl.float32).T, acc)
   else:
    acc = tl.dot(a, b.T, acc)
  rows = tl.arange(0, BM)
  if SPLIT == 1:
   orow = m_t * BM + rows
   tl.store(o_ptr + orow[:, None] * som + ocol[None, :], acc.to(tl.bfloat16),
    mask=(orow[:, None] < M) & (ocol[None, :] < N))
  elif CL == 1 and not INTERP:
   dep = _skk__cluster_sync(0)
   owner = rows // RPO
   loc = ((rank * RPO + rows - owner * RPO) * BNP)[:, None] + cols[None, :]
   b0 = _skk__rank_base(RED_OFF + dep, 0)
   rb = tl.zeros((BM,), dtype=tl.int32) + b0
   for j in tl.static_range(1, SPLIT):
    bj = _skk__rank_base(RED_OFF + dep, j)
    rb = tl.where(owner == j, bj, rb)
   _skk__st_cluster2(rb[:, None] + loc * 4, acc)
   dep2 = _skk__cluster_sync(dep)
   for c in tl.static_range(RP // RB):
    lr = c * RB + tl.arange(0, RB)
    sm = tl.zeros((RB, BN), dtype=tl.float32)
    lrc = tl.minimum(lr, RPO - 1)
    for j in tl.static_range(SPLIT):
     lo = RED_OFF + dep2 + (((j * RPO + lrc) * BNP)[:, None] + cols[None, :]) * 4
     sm += _skk__ld_local(lo)
    trow = rank * RPO + lr
    orow = m_t * BM + trow
    tl.store(o_ptr + orow[:, None] * som + ocol[None, :], sm.to(tl.bfloat16),
     mask=((lr < RPO) & (trow < BM) & (orow < M))[:, None] & (ocol[None, :] < N))
  elif DIAG == 2:
   slot = (tile * SPLIT + rank).to(tl.int64) * tile_elems
   tl.store(ws_ptr + slot + rows[:, None] * BN + cols[None, :], acc, mask=(rows[:, None] < M - 1000000))
  else:
   slot = (tile * SPLIT + rank).to(tl.int64) * tile_elems
   tl.store(ws_ptr + slot + rows[:, None] * BN + cols[None, :], acc)
   if not INTERP and DIAG != 1:
    tl.debug_barrier()
    if ARRIVE == 1:
     target = (start // SPLIT + 1) * SPLIT
     _skk__red_release(cnt_ptr + tile)
     cur = tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu")
    else:
     old = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
     target = (old // SPLIT + 1) * SPLIT
     cur = old + 1
    t0 = _spin_t0(cur, INTERP)
    while cur < target:   # bounded: trap 2 s after the wait starts
     cur = _spin_chk(t0, tl.atomic_add(cnt_ptr + tile, 0, sem="acquire", scope="gpu"), INTERP)
    tl.debug_barrier()
    if DIAG != 3:
     _skk__reduce(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t, BM, BN, SPLIT, RPO, RP, RB)
 else:
  _skk__reduce(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t, BM, BN, SPLIT, RPO, RP, RB)
@triton.jit
def _skk__cluster_sync(dep):
 return tl.inline_asm_elementwise(
  "barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;",
  "=r,r", [dep], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _skk__rank_base(local_off, rank):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmapa.shared::cluster.u32 $0, a, $2;\n\t}",
  "=r,r,r", [local_off, rank], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _skk__st_cluster2(addr, val):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .pred p, q;\n\t.reg .u32 t, u;\n\tadd.u32 t, $2, 4;\n\tsetp.eq.u32 p, t, $3;\n\t"
  "and.b32 u, $2, 7;\n\tsetp.eq.and.u32 p, u, 0, p;\n\t"
  "@p st.shared::cluster.v2.f32 [$2], {$4, $5};\n\t@!p st.shared::cluster.f32 [$2], $4;\n\t"
  "@!p st.shared::cluster.f32 [$3], $5;\n\tmov.u32 $0, 0;\n\tmov.u32 $1, 0;\n\t}",
  "=r,=r,r,r,f,f", [addr, val], dtype=tl.int32, is_pure=False, pack=2)
@triton.jit
def _skk__ld_local(local_off):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}",
  "=f,r", [local_off], dtype=tl.float32, is_pure=False, pack=1)
@triton.jit
def _skk__red_release(ptr):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .pred p;\n\t.reg .u32 t;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\t"
  "@p red.release.gpu.global.add.s32 [$1], 1;\n\tmov.u32 $0, 0;\n\t}",
  "=r,l", [ptr.to(tl.int64, bitcast=True)], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _skk__reduce(ws_ptr, o_ptr, M, N, som, tile, rank, m_t, n_t,
 BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr, RPO: tl.constexpr, RP: tl.constexpr,
 RB: tl.constexpr):
 cols = tl.arange(0, BN)
 ocol = n_t * BN + cols
 tile_elems = BM * BN
 for c in tl.static_range(RP // RB):
  lr = c * RB + tl.arange(0, RB)
  trow = rank * RPO + lr
  ok = (lr < RPO) & (trow < BM) & (m_t * BM + trow < M)
  s = tl.zeros((RB, BN), dtype=tl.float32)
  for j in tl.static_range(SPLIT):
   p = ws_ptr + (tile * SPLIT + j).to(tl.int64) * tile_elems + trow[:, None] * BN + cols[None, :]
   s += tl.load(p, mask=ok[:, None], other=0.0, cache_modifier=".cg")
  orow = m_t * BM + trow
  tl.store(o_ptr + orow[:, None] * som + ocol[None, :], s.to(tl.bfloat16),
   mask=ok[:, None] & (ocol[None, :] < N))
def _skk_make_cfg(BM, BN, BK, SPLIT, num_warps=8, num_stages=4, RB=None, ORDER=0, WBLK=0, ARRIVE=0, DIAG=0, CL=0):
 return {"BM": BM, "BN": BN, "BK": BK, "SPLIT": SPLIT, "num_warps": num_warps, "num_stages": num_stages,
  "RB": RB, "ORDER": ORDER, "WBLK": int(WBLK), "ARRIVE": int(ARRIVE), "DIAG": int(DIAG),
  "CL": int(CL and SPLIT > 1)}
def _skk_cfg_name(c):
 return (f"sk{c['BM']}x{c['BN']}k{c['BK']}s{c['SPLIT']}w{c['num_warps']}st{c['num_stages']}"
  f"{('I' if c.get('WBLK') == 2 else 'B') if c.get('WBLK') else ''}{'C' if c.get('CL') else ''}{'a' if c.get('ARRIVE') else ''}"
  f"{('o%d' % c['ORDER']) if c.get('ORDER') else ''}"
  f"{('r%d' % c['RB']) if c.get('RB') else ''}{('d%d' % c['DIAG']) if c.get('DIAG') else ''}")
def _skk_parse_name(nm):
 import re
 g = re.fullmatch(r"sk(\d+)x(\d+)k(\d+)s(\d+)w(\d+)st(\d+)([BI]?)(C?)(a?)(?:o(\d+))?(?:r(\d+))?(?:d(\d+))?", nm)
 if not g:
  raise ValueError(nm)
 a = [int(v) for v in g.groups()[:6]]
 return _skk_make_cfg(*a, WBLK=(2 if g.group(7) == "I" else 1) if g.group(7) else 0, CL=1 if g.group(8) else 0, ARRIVE=1 if g.group(9) else 0,
  ORDER=int(g.group(10) or 0), RB=int(g.group(11)) if g.group(11) else None,
  DIAG=int(g.group(12) or 0))
def _skk_block_weight(w, BN, BK, WBLK=1):
 N, K = w.shape
 assert N % BN == 0 and K % BK == 0
 if WBLK == 2:
  # item31-hs-o: k-interleaved W, block (k-step i, rows n..n+BN) at rows i*N+n: at k-step i all n-tiles read ONE
  # contiguous region (DRAM-friendly); same K order as 'B' -> bitwise-identical output
  return w.reshape(N, K // BK, BK).permute(1, 0, 2).contiguous().reshape(N * K // BK, BK)
 return w.reshape(N // BN, BN, K // BK, BK).permute(0, 2, 1, 3).contiguous().reshape(N * K // BK, BK)
def _skk__pow2(v):
 return 1 << max(0, (int(v) - 1).bit_length())
def _skk_derived(c):
 S, BM, BN = c["SPLIT"], c["BM"], c["BN"]
 rpo = -(-BM // S)
 rp = _skk__pow2(rpo)
 nt = 32 * c["num_warps"]
 rb = c.get("RB") or max(1, min(rp, (nt * 32) // BN))
 bnp = BN + 8
 red = S * rpo * bnp * 4
 ring = _skk_ring_bytes(c)
 red_off = ((ring - red) // 128) * 128 if c.get("CL") else 0
 return {"RPO": rpo, "RP": rp, "RB": min(rb, rp), "BNP": bnp, "red_bytes": red, "RED_OFF": red_off}
def _skk_ring_bytes(c):
 return (c["BM"] + c["BN"]) * c["BK"] * 2 * c["num_stages"]
def _skk_grid_size(c, M, N):
 return -(-M // c["BM"]) * -(-N // c["BN"]) * c["SPLIT"]
def _skk_ws_floats(c, M, N):
 return _skk_grid_size(c, M, N) * c["BM"] * c["BN"] if c["SPLIT"] > 1 else 0
_skk_SMEM_MAX = 232448
_skk__NSM = {}
def _skk_num_sms(dev):
 k = str(dev)
 if k not in _skk__NSM:
  _skk__NSM[k] = torch.cuda.get_device_properties(dev).multi_processor_count if k.startswith("cuda") else 132
 return _skk__NSM[k]
class _skk_Runner:
 def __init__(self, c, M, N, K, w, ws, dev):
  self.c = c
  self.M, self.N, self.K = M, N, K
  d = _skk_derived(c)
  S = c["SPLIT"]
  if K % c["BK"] or N % c["BN"]:
   raise ValueError("shape not divisible")
  if K // c["BK"] < S:
   raise ValueError("split > k blocks")
  if _skk_ring_bytes(c) > _skk_SMEM_MAX:
   raise ValueError("ring too large")
  self.grid = _skk_grid_size(c, M, N)
  if S > 1 and not _skk_INTERP and self.grid > _skk_num_sms(dev):
   raise ValueError(f"grid {self.grid} > SMs: software barrier needs one wave")
  self.tiles = self.grid // S
  self.kw = dict(BM=c["BM"], BN=c["BN"], BK=c["BK"], SPLIT=S, NUM_STAGES=c["num_stages"],
   RPO=d["RPO"], RP=d["RP"], RB=d["RB"], INTERP=_skk_INTERP, ORDER=c.get("ORDER", 0),
   WBLK=c.get("WBLK", 0), ARRIVE=c.get("ARRIVE", 0), DIAG=c.get("DIAG", 0),
   CL=c.get("CL", 0), RED_OFF=d["RED_OFF"], BNP=d["BNP"])
  if c.get("CL"):
   if c.get("ORDER"):
    raise ValueError("cluster reduce needs rank-fastest order")
   if d["RED_OFF"] < 0 or d["red_bytes"] > _skk_ring_bytes(c):
    raise ValueError("reduction buffer does not fit in the ring")
  self.ws = ws
  if S > 1:
   assert ws is not None and ws.numel() >= _skk_ws_floats(c, M, N)
  self.cnt = torch.zeros(max(1, self.tiles), dtype=torch.int32, device=dev)
  if c.get("WBLK"):
   assert w.shape == (N * K // c["BK"], c["BK"]), (tuple(w.shape), N, K)
  else:
   assert w.shape == (N, K)
  self.wd = TensorDescriptor.from_tensor(w, [c["BN"], c["BK"]])
  self.w = w
 def _build_cluster(self, x, out):
  c = self.c
  S = c["SPLIT"]
  xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
  ws = self.ws if self.ws is not None else out
  args = (xd, self.wd, out, ws, self.cnt, self.M, self.N, self.K, out.stride(0))
  ck = _skk__sk_kernel.warmup(*args, grid=(self.grid,), PHASE=0, num_warps=c["num_warps"],
   num_stages=c["num_stages"], **self.kw)
  names = list(_skk__sk_kernel.arg_names)
  allkw = dict(self.kw, PHASE=0)
  self.const_tail = tuple(allkw[nm] for nm in names[len(args):])
  ck._init_handles()
  shared = int(ck.metadata.shared)
  d = _skk_derived(c)
  if d["RED_OFF"] + d["red_bytes"] > shared or shared > _skk_SMEM_MAX:
   raise RuntimeError(f"{_skk_cfg_name(c)}: reduction region {d['RED_OFF']}+{d['red_bytes']} vs smem {shared}")
  self.max_clusters = int(triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, shared, S))
  ck.packed_metadata = (ck.metadata.num_warps, S, shared)
  ck._run.num_ctas = S
  self.ck = ck
  self.launch = ck[(self.tiles, 1, 1)]
 def __call__(self, x, out):
  c = self.c
  xd = TensorDescriptor.from_tensor(x, [c["BM"], c["BK"]])
  ws = self.ws if self.ws is not None else out
  args = (xd, self.wd, out, ws, self.cnt, self.M, self.N, self.K, out.stride(0))
  if c.get("CL") and not _skk_INTERP:
   if getattr(self, "launch", None) is None:
    self._build_cluster(x, out)
   self.launch(*args, *self.const_tail)
   return out
  _skk__sk_kernel[(self.grid,)](*args, PHASE=0, num_warps=c["num_warps"], num_stages=c["num_stages"], **self.kw)
  if _skk_INTERP and c["SPLIT"] > 1:
   _skk__sk_kernel[(self.grid,)](*args, PHASE=1, num_warps=c["num_warps"], num_stages=c["num_stages"],
    **self.kw)
  return out
_skr_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
_skr_WS_FLOATS = 16 << 20
def _skr_prepare(weights, routes=None, warm=True):
 rs = _skr_ROUTES if routes is None else routes
 dev = weights["qkv_gate"].device
 st = {"w": {k: weights[k].contiguous() for k in _skr_LAYERS}, "wb": {}, "runners": {}, "routes": list(rs), "ws": None}
 need = 0
 for (ly, lo, hi, nm) in rs:
  c = _skr_SK.parse_name(nm)
  n = st["w"][ly].shape[0]
  for m in range(lo, hi + 1):
   need = max(need, _skr_SK.ws_floats(c, m, n))
 if need:
  assert need <= _skr_WS_FLOATS, need
  st["ws"] = torch.empty(_skr_WS_FLOATS, dtype=torch.float32, device=dev)
 for (ly, lo, hi, nm) in rs:
  for m in range(lo, hi + 1):
   r = _skr__runner(st, ly, m, nm)
   if warm and str(dev).startswith("cuda"):
    x = torch.zeros((m, st["w"][ly].shape[1]), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, r.N), dtype=torch.bfloat16, device=dev)
    r(x, out)
 if str(dev).startswith("cuda"):
  torch.cuda.synchronize()
 return st
def _skr__runner(st, layer, m, nm):
 key = (layer, m, nm)
 r = st["runners"].get(key)
 if r is not None:
  return r
 c = _skr_SK.parse_name(nm)
 w = st["w"][layer]
 n, k = w.shape
 if c.get("WBLK"):
  bk = (layer, c["BN"], c["BK"], c["WBLK"])
  if bk not in st["wb"]:
   wb = _skr_SK.block_weight(w, c["BN"], c["BK"], c["WBLK"])
   if c["WBLK"] == 2:
    back = wb.reshape(k // c["BK"], n, c["BK"]).permute(1, 0, 2).reshape(n, k)
   else:
    back = wb.reshape(n // c["BN"], k // c["BK"], c["BN"], c["BK"]).permute(0, 2, 1, 3).reshape(n, k)
   assert torch.equal(back, w)
   st["wb"][bk] = wb
  w = st["wb"][bk]
 r = _skr_SK.Runner(c, m, n, k, w, st["ws"], w.device)
 st["runners"][key] = r
 return r
def _skr_run(data, st):
 x, cfg = data["x"], data["config"]
 layer, m, n = cfg["layer"], x.shape[0], cfg["n"]
 nm = None
 for (ly, lo, hi, name) in st["routes"]:
  if ly == layer and lo <= m <= hi:
   nm = name
   break
 if nm is None or layer not in st["w"] or n != st["w"][layer].shape[0]:
  return None
 r = st["runners"].get((layer, m, nm)) or _skr__runner(st, layer, m, nm)
 x = x.contiguous()
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 return r(x, out)
def _rc_run(x, st, cfg):
 m, k = x.shape
 assert k == _rc_K_DIM
 if cfg is None or not _rc_legal(m, cfg):
  cfg = _rc_default_config(m)
 bm, bn2, bk, s, nw, ns, swap, red = cfg[:8]
 assert len(cfg) == 8
 tma, mode = 0, 0
 if not _rc_legal(m, cfg):
  s = 1
 out = torch.empty((m, _rc_N_OUT), dtype=torch.float32, device=x.device)
 grid = (2 * _rc_N_OUT // bn2, triton.cdiv(m, bm), s)
 xa = x
 wa, wb = (st["wcat"], st["wcat"])
 key = (bm, bn2, bk, s, nw, ns, swap, red, tma, mode)
 slots = st.setdefault("slots", {})
 if key not in slots:
  slots[key] = min(len(slots), _rc_N_SLOTS - 1)
 sl = slots[key]
 nz = _rc_WS_ROWS * _rc_N_OUT
 wsz = st["wsz"][sl * nz:(sl + 1) * nz] if st["wsz"].numel() >= (sl + 1) * nz else st["wsz"]
 cnt = st["cnt"][sl * _rc_N_CNT:(sl + 1) * _rc_N_CNT] if st["cnt"].numel() >= (sl + 1) * _rc_N_CNT else st["cnt"]
 _rc__rcat_kernel[grid](xa, wa, wb, out, wsz, st["wsp"], cnt, m, x.stride(0),
  N=_rc_N_OUT, K=_rc_K_DIM, K_SPLIT=_rc_K_DIM // s, S=s, BM=bm, BN2=bn2, BK=bk, SWAP=swap, RED=red,
  MODE=mode, TMA=tma, INTERP=_rc_INTERP, num_warps=nw, num_stages=ns)
 return out
def _g3e_mm(x, layer, n, s, cfg):
 m, k = x.shape[0], x.shape[1]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 grid = -(-m // cfg["BM"]) * -(-n // cfg["BN"]) * cfg["SK"]
 is_router = False
 bm, bn, bk = cfg["BM"], cfg["BN"], cfg["BK"]
 xd = TensorDescriptor.from_tensor(x, [bm, bk])
 wd = TensorDescriptor.from_tensor(s["w"], [bn, bk])
 rb = 16
 while rb * 2 <= bm and cfg["SK"] * rb * 2 * bn <= 4096 * cfg["warps"]:
  rb *= 2
 rb = min(rb, bm)
 own = cfg["SK"] == 2 and bm * bn <= 2048 * cfg["warps"]
 _g3e__gemm_sk[(grid,)](xd, wd, out, s["ws"], s["cnt"], m, n, k, out.stride(0),
  BM=bm, BN=bn, BK=bk, SPLIT_K=cfg["SK"], TWO=is_router, OUT_F32=is_router, RB=rb, OWN=own,
  INTERP=_g3e__INTERP, num_warps=cfg["warps"], num_stages=cfg["stages"])
 return out
def _sk6_run(x, w, n, st, cfg, hl, out_f32):
 m, k = x.shape
 bm, bn, bk, s = cfg["BM"], cfg["BN"], cfg["BK"], cfg["SPLITS"]
 red = cfg.get("RED", 0)
 assert red in (0, 2) and (red == 0 or s <= 32)
 if m > _sk6_WS_ROWS:
  s = 1
 while s > 1 and (k // s) % bk:
  s //= 2
 assert k % (s * bk) == 0 and n % bn == 0
 tiles = (n // bn) * triton.cdiv(m, bm)
 assert tiles <= _sk6_CNT_SLOTS and (s == 1 or m * n <= _sk6_WS_ELEMS)
 out = torch.empty((m, n), dtype=torch.float32 if out_f32 else torch.bfloat16, device=x.device)
 grid = (n // bn, s, triton.cdiv(m, bm))
 _sk6__sk_kernel[grid](x, w, out, st["ws64"] if red == 2 else st["ws"], st["cnt"], m, x.stride(0),
  N=n, K=k, HL=hl, SWAP=cfg["SWAP"], BM=bm, BN=bn, BK=bk, KS=k // s, SPLITS=s,
  OUT_F32=out_f32, INTERP=_sk6_INTERP, RED=red, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
 return out
_BIGM_CFG = {'unpooler': {'BM': 64, 'BN': 128, 'BK': 64, 'SPLIT': 1, 'num_warps': 4, 'num_stages': 6, 'USE_TMA': 1, 'RED': 0, 'PB': 0, 'BLK': 1}}
def _w7_run(x, layer, n, state, c):
 m = x.shape[0]
 w = state[layer][:n]
 tiles = triton.cdiv(m, c["BM"]) * triton.cdiv(n, c["BN"])
 if c["SPLIT"] > 1 and tiles * c["SPLIT"] > _w7_NUM_SMS:
  return F.linear(x, w)
 return _w7_run_gemm(x, w, c, state)
def _c7n_run(x, layer, n, st, c):
 m, k = x.shape
 w = st["w"][layer]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 s = c["S"]
 kps = k // s
 pr, pc = c.get("PR", 0), c.get("PC", 0)
 red = c.get("RED", 1)
 ws, cnt = (st["ws64"][layer] if red == 2 else (st["wsz"][layer] if red == 3 else st["ws"][layer])), st["cnt"][layer]
 if c["path"] in ("dotD", "dotDT"):
  bm = c.get("BM") or max(16, min(64, _c7n__np2(m)))
  bn, bk = c["BN"], c["BK"]
  key = (layer, n, bn, bk)
  wd = st["wdesc"].get(key)
  if wd is None:
   wd = st["wdesc"][key] = TensorDescriptor(st["w"][layer], [n, k], [k, 1], [bn, bk])
  xd = TensorDescriptor(x, [m, k], [x.stride(0), 1], [bm, bk])
  _c7n__dotd[(n // bn, s, triton.cdiv(m, bm))](xd, wd, out, ws, cnt, m, n, k, kps,
   BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, SPLIT=s, NUM_STAGES=c["ST"],
   FENCE=not _c7n_INTERP, INTERP=_c7n_INTERP, SWAP=(c["path"] == "dotDT"),
   RED=red, num_warps=c["W"])
 else:
  bm = c.get("BM") or max(16, min(64, _c7n__np2(m)))
  _c7n__dot[(n // c["BN"], s, triton.cdiv(m, bm))](x, w, out, ws, cnt, m, n, k, kps, x.stride(0),
   BLOCK_M=bm, BLOCK_N=c["BN"], BLOCK_K=c["BK"], SPLIT=s,
   NUM_STAGES=c["ST"], PR=pr, PC=pc, FENCE=not _c7n_INTERP,
   INTERP=_c7n_INTERP, SWAP=(c["path"] == "dotT"), RED=red,
   num_warps=c["W"])
 return out
_BIGM2_CFG = {'unpooler': {'BM': 128, 'BN': 128, 'BK': 64, 'SPLIT': 1, 'num_warps': 4, 'num_stages': 5, 'USE_TMA': 1, 'RED': 0, 'PB': 0, 'BLK': 1, 'TAIL': 0}}
def _lt_go(state, layer, x, n, cfg):
 # NOCT: the cuBLASLt leaf of the 'lt' routes is gone (house rule: no shared-library loads); each route runs its own fallback
 return _run(state, layer, x, n, cfg["fb"][0], cfg["fb"][1])
def _lt5_go(state, layer, x, n, cfg):
 # NOCT: as _lt_go, for the 'lt5' routes
 return _run(state, layer, x, n, cfg["fb"][0], cfg["fb"][1])
_clr_CL = _types.SimpleNamespace(INTERP=_clk_INTERP, Runner=_clk_Runner, SMEM_MAX=_clk_SMEM_MAX, _clsk_kernel=_clk__clsk_kernel, _cluster_sync=_clk__cluster_sync, _ld_local=_clk__ld_local, _pow2=_clk__pow2, _prefetch_l2=_clk__prefetch_l2, _rank_base=_clk__rank_base, _reduce_ws=_clk__reduce_ws, _st_cluster2=_clk__st_cluster2, block_weight=_clk_block_weight, cfg_name=_clk_cfg_name, derived=_clk_derived, make_cfg=_clk_make_cfg, parse_name=_clk_parse_name)
_clr_ROUTES = [('qkv_gate', 97, 128, 'cl128x64k64s3w4st6GB')]
def _clsk_go(state, layer, x, n, cfg):
 out = _clr_run({"x": x, "config": {"layer": layer, "n": n}}, state["clsk"], cfg["nm"])
 if out is not None:
  return out
 return _run(state, layer, x, n, cfg["fb"][0], cfg["fb"][1])
def _rd_go(state, x, cfg):
 st = state["rd"]
 return _rd_run(x, st, _rd_cfg(x.shape[0], tuple(cfg), st["sms"]))
def _rk_go(state, x, cfg):
 return _rk_run(x, state["rk"], cfg if cfg is not None else _rk_pick(x.shape[0], state["rk"]["sms"]))
_W5E_PACKS = {('pooler', 64, 128, 1)}
def _w5e_run(x, layer, n, state, c):
 m, k = x.shape
 path = {"fma": 0, "dot": 1, "swap": 2}[c["path"]]
 if path == 0 and m != 1:
  raise ValueError("fma path is M == 1 only")
 bn, bk, split = c["BN"], c["BK"], c["SPLIT"]
 if n % bn or k % (split * bk):
  raise ValueError(f"config {c} does not tile N={n} K={k}")
 bm = 1 if path == 0 else max(16, triton.next_power_of_2(m))
 if bm > 64:
  raise ValueError("M too large for this kernel")
 pk = c.get("PK", 0)
 if pk == 0:
  w, ks, ns, rs = state[layer], bk, bn * k, k
 else:
  w = state["w5_packed"][(layer, bn, bk, pk)]
  ks, ns, rs = (n * bk, bn * bk, bk) if pk == 1 else (bn * bk, bn * k, bk)
 if x.stride(1) != 1:
  x = x.contiguous()
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 grid = ((n // bn) * split,)
 _w5e_w5_stream[grid](x, w, out, state["w5_ws"], state["w5_cnt"][layer], m, n, k, k // (split * bk), x.stride(0),
  out.stride(0), ks, ns, rs, BM=bm, BN=bn, BK=bk, SPLIT=split, PATH=path, STAGES=c["S"], INTERP=_w5e_INTERP,
  num_warps=c["W"], num_stages=c["S"])
 return out
_W11_PACKS = {('unpooler', 64, 128)}
def _w11_run(x, layer, n, state, c):
 m, k = x.shape
 w = state[f"w11_pk_{layer}_{c['BN']}_{c['BK']}"] if c.get("PK") else state[layer]
 out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
 bm, mt = _w11__bm(m, c.get("SWAP", 0))
 nt = _w11__nt(c, n)
 grid = (nt * c["SPLIT"], triton.cdiv(m, bm * mt))
 _w11_w11_skgemm[grid](x, w, out, state["w11_ws"], state["w11_acc"], state["w11_cnt"], m, n, k,
  BM=bm, BN=c["BN"], BK=c["BK"], SPLIT=c["SPLIT"], KS=k // c["SPLIT"], NT=nt,
  RED=c["RED"], EV=c["EV"], ORD=c["ORD"], MT=mt, PK=c.get("PK", 0), RU=min(4, c["SPLIT"]), BAL=c.get("BAL", 0),
  SWAP=c.get("SWAP", 0), PF=c.get("PF", 0), INTERP=_w11_INTERP,
  num_warps=c["W"], num_stages=c["ST"])
 return out
_skr_SK = _types.SimpleNamespace(INTERP=_skk_INTERP, Runner=_skk_Runner, SMEM_MAX=_skk_SMEM_MAX, _NSM=_skk__NSM, _cluster_sync=_skk__cluster_sync, _ld_local=_skk__ld_local, _pow2=_skk__pow2, _rank_base=_skk__rank_base, _red_release=_skk__red_release, _reduce=_skk__reduce, _sk_kernel=_skk__sk_kernel, _st_cluster2=_skk__st_cluster2, block_weight=_skk_block_weight, cfg_name=_skk_cfg_name, derived=_skk_derived, grid_size=_skk_grid_size, make_cfg=_skk_make_cfg, num_sms=_skk_num_sms, parse_name=_skk_parse_name, ring_bytes=_skk_ring_bytes, ws_floats=_skk_ws_floats)
_skr_ROUTES = [('o', 128, 128, 'sk64x128k64s1w4st6I'), ('o', 256, 256, 'sk128x128k64s1w4st5I'), ('unpooler', 128, 128, 'sk64x128k64s1w4st8B')]
def _sks_go(state, layer, x, n, cfg):
 if x.is_cuda:
  out = _skr_run({"x": x, "config": {"layer": layer, "n": n}}, state["sks"])
  if out is not None:
   return out
 return _run(state, layer, x, n, cfg["fb"][0], cfg["fb"][1])
def _osw_go(state, x, cfg):
 x = x if x.is_contiguous() else x.contiguous()
 return _osw_osw(x, state["osw"], cfg["BM"], cfg["BN"], cfg["BK"], cfg["warps"], cfg["stages"])
def _stock(x, layer, n, s):
 if layer != "router":
  return _stock_gemm(x, s[layer][: n], None)
 if x.shape[0] <= 8:
  return F.linear(x.float(), s["router"])
 if not x.is_cuda:
  return x.float() @ s["router_hi_t"].float() + x.float() @ s["router_lo_t"].float()
 acc = torch.mm(x, s["router_hi_t"], out_dtype=torch.float32)
 acc += torch.mm(x, s["router_lo_t"], out_dtype=torch.float32)
 return acc
_rd_INTERP = os.environ.get("TRITON_INTERPRET", "0") == "1"
_rd_N_OUT, _rd_K_DIM = 256, 8192
_rd_N_SLOTS = 256
_rd_SLOT_TILES = 64
@triton.jit
def _rd__fence(dummy, INTERP: tl.constexpr):
 if not INTERP:
  tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.b32 $0, $1;", "=r,r", [dummy], dtype=tl.int32,
   is_pure=False, pack=1)
@triton.jit
def _rd__spin_until_gt(ptr, e, INTERP: tl.constexpr):
 if INTERP:
  v = tl.load(ptr)
 else:
  v = tl.inline_asm_elementwise(
   "{\n.reg .pred p;\n.reg .u64 t0, t1;\nmov.u64 t0, %globaltimer;\nSPIN:\nld.acquire.gpu.global.b32 $0, [$1];\n"
   "setp.gt.s32 p, $0, $2;\n@p bra DONE;\nmov.u64 t1, %globaltimer;\nsub.u64 t1, t1, t0;\n"
   "setp.lt.u64 p, t1, 2000000000;\n@p bra SPIN;\ntrap;\nDONE:\n}",   # bounded: trap after 2 s of %globaltimer
   "=r,l,r", [ptr, e], dtype=tl.int32, is_pure=False, pack=1)
 return v
@triton.jit
def _rd__spin0_until_gt(ptr, e, INTERP: tl.constexpr):
 if INTERP:
  v = tl.load(ptr)
 else:
  v = tl.inline_asm_elementwise(
   "{\n.reg .pred p;\n.reg .u32 t;\n.reg .u64 t0, t1;\nmov.b32 $0, 0;\nmov.u32 t, %tid.x;\nsetp.ne.u32 p, t, 0;\n@p bra DONE;\n"
   "mov.u64 t0, %globaltimer;\nSPIN:\nld.acquire.gpu.global.b32 $0, [$1];\nsetp.le.s32 p, $0, $2;\n@!p bra DONE;\n"
   "mov.u64 t1, %globaltimer;\nsub.u64 t1, t1, t0;\nsetp.ge.u64 p, t1, 2000000000;\n@p bra TRAP;\nnanosleep.u32 20;\nbra SPIN;\n"
   "TRAP:\ntrap;\nDONE:\n}",   # bounded: trap after 2 s of %globaltimer
   "=r,l,r", [ptr, e], dtype=tl.int32, is_pure=False, pack=1)
 return v
@triton.jit(do_not_specialize=["SLOT"])
def _rd_kernel(x_ptr, wh_ptr, wl_ptr, out_ptr, ws_ptr, cnt_ptr, ep_ptr, SLOT, M, sxm,
 K: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
 S: tl.constexpr, SWAP: tl.constexpr, MODE: tl.constexpr, TMA: tl.constexpr, BLK: tl.constexpr,
 RED: tl.constexpr, RCH: tl.constexpr, SP: tl.constexpr, INTERP: tl.constexpr, FEN: tl.constexpr = 0, SPIN: tl.constexpr = 0):
 pid_n = tl.program_id(0)
 pid_m = tl.program_id(1)
 sid = tl.program_id(2)
 tile = pid_m * tl.num_programs(0) + pid_n
 rm = pid_m * BM + tl.arange(0, BM)
 rn = pid_n * BN + tl.arange(0, BN)
 lm = tl.arange(0, BM)
 ln = tl.arange(0, BN)
 mmask = rm < M
 if SWAP:
  zero = tl.zeros((BN, BM), dtype=tl.float32)
 else:
  zero = tl.zeros((BM, BN), dtype=tl.float32)
 rk = tl.arange(0, BK)
 NKB: tl.constexpr = K // BK
 kb0 = (sid * NKB) // S
 kb1 = ((sid + 1) * NKB) // S
 k0 = kb0 * BK
 if not TMA:
  x_ptrs = x_ptr + rm[:, None] * sxm + (k0 + rk)[None, :]
 if MODE == 0:
  if BLK:
   wh_ptrs = wh_ptr + (pid_n * NKB + kb0) * (2 * BN * BK) + ln[:, None] * BK + rk[None, :]
   wl_ptrs = wh_ptrs + BN * BK
  elif not TMA:
   wh_ptrs = wh_ptr + rn[:, None] * K + (k0 + rk)[None, :]
   wl_ptrs = wl_ptr + rn[:, None] * K + (k0 + rk)[None, :]
  acc_h = zero
  acc_l = zero
  for kb in range(kb0, kb1):
   if TMA:
    wh = wh_ptr.load([pid_n * BN, kb * BK])
    wl = wl_ptr.load([pid_n * BN, kb * BK])
    x = x_ptr.load([pid_m * BM, kb * BK])
   else:
    wh = tl.load(wh_ptrs)
    wl = tl.load(wl_ptrs)
    x = tl.load(x_ptrs, mask=mmask[:, None], other=0.0)
   if INTERP:
    wh = wh.to(tl.float32)
    wl = wl.to(tl.float32)
    x = x.to(tl.float32)
   if SWAP:
    xt = tl.trans(x)
    acc_h = tl.dot(wh, xt, acc_h)
    acc_l = tl.dot(wl, xt, acc_l)
   else:
    acc_h = tl.dot(x, tl.trans(wh), acc_h)
    acc_l = tl.dot(x, tl.trans(wl), acc_l)
   if BLK:
    wh_ptrs += 2 * BN * BK
    wl_ptrs += 2 * BN * BK
    x_ptrs += BK
   elif not TMA:
    wh_ptrs += BK
    wl_ptrs += BK
    x_ptrs += BK
  res = acc_h + acc_l
 else:
  if BLK:
   rl2 = tl.arange(0, 2 * BN)
   wc_ptrs = wh_ptr + (pid_n * NKB + kb0) * (2 * BN * BK) + rl2[:, None] * BK + rk[None, :]
  elif not TMA:
   r2 = pid_n * (2 * BN) + tl.arange(0, 2 * BN)
   wc_ptrs = wh_ptr + r2[:, None] * K + (k0 + rk)[None, :]
  acc = tl.zeros((BM, 2 * BN), dtype=tl.float32)
  for kb in range(kb0, kb1):
   if TMA:
    wc = wh_ptr.load([pid_n * 2 * BN, kb * BK])
    x = x_ptr.load([pid_m * BM, kb * BK])
   else:
    wc = tl.load(wc_ptrs)
    x = tl.load(x_ptrs, mask=mmask[:, None], other=0.0)
   if INTERP:
    wc = wc.to(tl.float32)
    x = x.to(tl.float32)
   acc = tl.dot(x, tl.trans(wc), acc)
   if BLK:
    wc_ptrs += 2 * BN * BK
    x_ptrs += BK
   elif not TMA:
    wc_ptrs += BK
    x_ptrs += BK
  a_hi, a_lo = tl.split(tl.reshape(acc, (BM, BN, 2)))
  res = a_hi + a_lo
 if S == 1:
  if SWAP:
   tl.store(out_ptr + rn[:, None] + rm[None, :] * N, res, mask=(rn < N)[:, None] & mmask[None, :])
  else:
   tl.store(out_ptr + rm[:, None] * N + rn[None, :], res, mask=mmask[:, None] & (rn < N)[None, :])
 else:
  E: tl.constexpr = BM * BN
  CH: tl.constexpr = (E + S - 1) // S
  if SWAP:
   woff = ln[:, None] + lm[None, :] * BN
  else:
   woff = lm[:, None] * BN + ln[None, :]
  j = tl.arange(0, RCH)
  sp = tl.arange(0, SP)
  off = sid * CH + j
  jm = (j < CH) & (off < E)
  msk = (sp < S)[:, None] & jm[None, :]
  r = off // BN
  c = off % BN
  gm = pid_m * BM + r
  if RED == 2:
   wq = ws_ptr.to(tl.pointer_type(tl.int64), bitcast=True) + tile * (S * E)
   ep = tl.load(ep_ptr + tile, cache_modifier=".cg")
   tagv = (SLOT.to(tl.int64) << 24) | (ep.to(tl.int64) & 0xFFFFFF)
   tag = tagv << 32
   word = (res.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF) | tag
   tl.store(wq + sid * E + woff, word, cache_modifier=".cg")
   pp = wq + sp[:, None] * E + off[None, :]
   wv = tl.load(pp, mask=msk, other=tag, cache_modifier=".cg")
   n_bad = tl.sum((((wv >> 32) & 0xFFFFFFFF) != tagv).to(tl.int32))
   t0 = _spin_t0(n_bad, INTERP)
   while n_bad > 0:   # bounded: trap 2 s after the wait starts
    wv = tl.load(pp, mask=msk, other=tag, volatile=True)
    n_bad = _spin_chk(t0, tl.sum((((wv >> 32) & 0xFFFFFFFF) != tagv).to(tl.int32)), INTERP)
   vals = (wv & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
   tot = tl.sum(vals, axis=0)
   tl.store(out_ptr + gm * N + pid_n * BN + c, tot, mask=jm & (gm < M))
   if sid == 0:
    tl.debug_barrier()
    tl.store(ep_ptr + tile, (ep + 1).to(tl.int32))
  else:
   wbase = ws_ptr + tile * (S * E)
   tl.store(wbase + sid * E + woff, res)
   if FEN:
    _rd__fence(lm, INTERP)
   tl.debug_barrier()
   t = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
   last = (t // S + 1) * S - 1
   if SPIN:
    _rd__spin0_until_gt(cnt_ptr + tile + tl.zeros([1], dtype=tl.int32), last, INTERP)
    tl.debug_barrier()
   else:
    _rd__spin_until_gt(cnt_ptr + tile + j * 0, last, INTERP)
   if FEN:
    _rd__fence(j, INTERP)
   vals = tl.load(wbase + sp[:, None] * E + off[None, :], mask=msk, other=0.0, cache_modifier=".cg")
   if RED == 3:
    tot = tl.load(wbase + off, mask=jm, other=0.0, cache_modifier=".cg")
    for s in range(1, S):
     tot += tl.load(wbase + s * E + off, mask=jm, other=0.0, cache_modifier=".cg")
   else:
    tot = tl.sum(vals, axis=0)
   tl.store(out_ptr + gm * N + pid_n * BN + c, tot, mask=jm & (gm < M))
def _rd_prepare_router(router_w: torch.Tensor):
 r = router_w.contiguous().float()
 n, k = r.shape
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 dev = r.device
 try:
  sms = torch.cuda.get_device_properties(dev).multi_processor_count if r.is_cuda else 132
 except Exception:
  sms = 132
 return {"hi": hi.contiguous(), "lo": lo.contiguous(), "sms": sms,
  "wcat": torch.stack([hi, lo], dim=1).reshape(2 * n, k).contiguous(),
  "ws": torch.zeros(4 * 160 * 128 * 64, dtype=torch.float32, device=dev),
  "cnt": torch.zeros(_rd_N_SLOTS * _rd_SLOT_TILES, dtype=torch.int32, device=dev),
  "ep": torch.ones(_rd_N_SLOTS * _rd_SLOT_TILES, dtype=torch.int32, device=dev), "slots": {}}
def _rd_blocked_layout(st, mode, bn, bk):
 key = ("blk", mode, bn, bk)
 if key not in st:
  tn, nkb = _rd_N_OUT // bn, _rd_K_DIM // bk
  if mode == 1:
   w = st["wcat"].view(tn, 2 * bn, nkb, bk).permute(0, 2, 1, 3)
  else:
   w = torch.stack([st["hi"].view(tn, bn, nkb, bk), st["lo"].view(tn, bn, nkb, bk)], dim=1).permute(0, 3, 1, 2, 4)
  st[key] = w.contiguous()
 return st[key]
def _rd_cfg(m, base, sms, occ=1):
 bm, bn, bk, nw, ns, swap, mode, tma, blk, red = base[:10]
 tiles = (_rd_N_OUT // bn) * triton.cdiv(m, bm)
 s = base[10] if len(base) > 10 and base[10] else max(1, min(_rd_K_DIM // bk, (occ * sms) // tiles))
 return (bm, bn, bk, nw, ns, swap, mode, tma, blk, red, s) + tuple(base[11:13])
def _rd_run(x: torch.Tensor, st, cfg):
 m, k = x.shape
 assert k == _rd_K_DIM and x.dtype == torch.bfloat16
 bm, bn, bk, nw, ns, swap, mode, tma, blk, red, s = cfg[:11]
 fen = cfg[11] if len(cfg) > 11 else 0
 spin = cfg[12] if len(cfg) > 12 else 0
 if mode == 1:
  assert not swap
 tn, tm = _rd_N_OUT // bn, triton.cdiv(m, bm)
 tiles = tn * tm
 assert tiles <= _rd_SLOT_TILES
 if s > 1:
  assert tiles * s <= st["sms"], "rd RED 0 needs one co-resident wave"
 assert tiles * s * bm * bn * 2 <= st["ws"].numel()
 if x.stride(1) != 1:
  x = x.contiguous()
 out = torch.empty((m, _rd_N_OUT), dtype=torch.float32, device=x.device)
 key = tuple(cfg) + (tm,)
 slots = st["slots"]
 if key not in slots:
  assert len(slots) < _rd_N_SLOTS, "rd: out of counter slots"
  slots[key] = len(slots)
 sl = slots[key]
 cnt = st["cnt"][sl * _rd_SLOT_TILES:(sl + 1) * _rd_SLOT_TILES]
 ep = st["ep"][sl * _rd_SLOT_TILES:(sl + 1) * _rd_SLOT_TILES]
 wa, wb = (st["wcat"], st["wcat"]) if mode == 1 else (st["hi"], st["lo"])
 xa = x
 if tma:
  from triton.tools.tensor_descriptor import TensorDescriptor
  dk = ("desc", mode, bn, bk)
  if dk not in st:
   if mode == 1:
    d = TensorDescriptor.from_tensor(st["wcat"], [2 * bn, bk])
    st[dk] = (d, d)
   else:
    st[dk] = (TensorDescriptor.from_tensor(st["hi"], [bn, bk]), TensorDescriptor.from_tensor(st["lo"], [bn, bk]))
  wa, wb = st[dk]
  xa = TensorDescriptor.from_tensor(x, [bm, bk])
 if blk:
  assert not tma
  wa = wb = _rd_blocked_layout(st, mode, bn, bk)
 E = bm * bn
 rch = triton.next_power_of_2(max(32, triton.cdiv(E, s)))
 _rd_kernel[(tn, tm, s)](xa, wa, wb, out, st["ws"], cnt, ep, sl, m, x.stride(0),
  K=_rd_K_DIM, N=_rd_N_OUT, BN=bn, BM=bm, BK=bk, S=s, SWAP=swap, MODE=mode, TMA=tma,
  BLK=blk, RED=red, RCH=rch, SP=triton.next_power_of_2(s), INTERP=_rd_INTERP, FEN=fen, SPIN=spin, num_warps=nw, num_stages=ns)
 return out
_rd_BASES = [
 (16, (16, 64, 128, 4, 4, 1, 0, 0, 0, 0)),
 (32, (32, 64, 128, 4, 4, 1, 0, 1, 0, 0)),
 (64, (64, 64, 64, 4, 5, 0, 1, 1, 0, 0)),
 (96, (64, 64, 64, 4, 5, 0, 1, 1, 0, 0)),
 (128, (128, 32, 64, 8, 6, 0, 1, 1, 0, 0)),
 (256, (64, 64, 64, 4, 6, 0, 1, 1, 0, 0)),
 (512, (128, 64, 64, 8, 6, 0, 1, 1, 0, 0)),
 ]
def _rd_pick(m, sms):
 for mmax, base in _rd_BASES:
  if m <= mmax:
   return _rd_cfg(m, base, sms)
 return _rd_cfg(m, _rd_BASES[-1][1], sms)
_ROUTES = {
 'qkv_gate': [
 [1, 1, 'stock', None],
 [2, 7, 'stock', None],
 [8, 8, 'stock', None],
 [9, 9, 'stock', None],
 [10, 15, 'stock', None],
 [16, 16, 'stock', None],
 [17, 24, 'stock', None],
 [25, 32, 'stock', None],
 [97, 120, 'clsk', {'nm': 'cl128x64k64s3w4st6GB', 'fb': ['g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 3, 'warps': 4, 'stages': 8}]}],
 [121, 128, 'clsk', {'nm': 'cl128x64k64s3w4st6GB', 'fb': ['lt5', {'key': '66-80-1-0-0-2-35-0-7', 'fb': ['g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 3, 'warps': 4, 'stages': 8}]}]}],
 [129, 144, 'lt5', {'key': '66-315-1-0-0-1-35-0-2', 'fb': ['stock', None]}],
 [177, 192, 'lt5', {'key': '66-15-1-0-0-1-35-0-2', 'fb': ['stock', None]}],
 [241, 256, 'lt', {'key': '66-134-1-0-0-2-35-0-9', 'fb': ['stock', None]}],
 [257, 264, 'lt5', {'key': '66-319-1-0-0-1-35-0-2', 'fb': ['stock', None]}],
 [320, 320, 'lt5', {'key': '66-27-1-0-0-0-35-0-2', 'fb': ['stock', None]}],
 [369, 384, 'lt5', {'key': '66-17-1-0-0-0-35-0-4', 'fb': ['stock', None]}],
 ],
 'o': [
 [1, 1, 'stock', None],
 [2, 15, 'sk6', {'impl': 'sk', 'SWAP': 1, 'BM': 16, 'BN': 64, 'BK': 64, 'SPLITS': 1, 'num_warps': 4, 'num_stages': 8}],
 [16, 16, 'sk6', {'SWAP': 1, 'BM': 16, 'BN': 64, 'BK': 64, 'SPLITS': 1, 'num_warps': 4, 'num_stages': 10}],
 [17, 17, 'osw', {'BM': 32, 'BN': 64, 'BK': 128, 'warps': 4, 'stages': 4}],
 [18, 32, 'c7n', {'path': 'dotDT', 'BN': 64, 'BK': 256, 'S': 1, 'W': 4, 'ST': 4, 'BM': 32}],
 [113, 120, 'lt', {'key': '66-18-1-0-0-3-35-0-5', 'fb': ['stock', None]}],
 [121, 127, 'lt5', {'key': '66-17-1-0-0-0-35-0-2', 'fb': ['lt', {'key': '66-18-1-0-0-3-35-0-5', 'fb': ['stock', None]}]}],
 [128, 128, 'sks', {'nm': 'sk64x128k64s1w4st6B', 'fb': ['lt5', {'key': '66-17-1-0-0-0-35-0-2', 'fb': ['lt', {'key': '66-18-1-0-0-3-35-0-5', 'fb': ['stock', None]}]}]}],
 [129, 144, 'lt5', {'key': '66-399-1-0-0-5-35-0-5', 'fb': ['stock', None]}],
 [177, 192, 'lt5', {'key': '66-33-1-0-0-7-35-0-5', 'fb': ['stock', None]}],
 [241, 255, 'lt5', {'key': '66-20-1-0-0-4-35-0-3', 'fb': ['stock', None]}],
 [256, 256, 'sks', {'nm': 'sk128x128k64s1w4st5B', 'fb': ['lt5', {'key': '66-20-1-0-0-4-35-0-3', 'fb': ['stock', None]}]}],
 [257, 272, 'lt5', {'key': '66-405-1-0-0-5-35-0-3', 'fb': ['lt', {'key': '66-405-1-0-1-1-35-0-3', 'fb': ['stock', None]}]}],
 [384, 384, 'lt5', {'key': '66-28-1-0-0-0-35-0-3', 'fb': ['stock', None]}],
 [497, 512, 'lt5', {'key': '66-20-1-0-0-0-35-0-3', 'fb': ['stock', None]}],
 ],
 'pooler': [
 [1, 1, 'stock', None],
 [2, 7, 'stock', None],
 [8, 9, 'stock', None],
 [10, 15, 'stock', None],
 [16, 16, 'stock', None],
 [17, 32, 'w5e', {'path': 'swap', 'BN': 64, 'BK': 128, 'SPLIT': 2, 'W': 4, 'S': 5, 'PK': 1}],
 [33, 47, 'w5e', {'path': 'dot', 'BN': 64, 'BK': 128, 'SPLIT': 2, 'W': 4, 'S': 4, 'PK': 1}],
 [48, 48, 'c7n', {'path': 'dot', 'BN': 32, 'BK': 128, 'S': 1, 'W': 4, 'ST': 6, 'BM': 64}],
 [97, 112, 'lt5', {'key': '66-316-1-0-0-3-35-0-5', 'fb': ['g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 2, 'warps': 4, 'stages': 8}]}],
 [113, 120, 'g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 2, 'warps': 4, 'stages': 8}],
 [121, 128, 'lt5', {'key': '66-124-1-0-0-2-35-0-7', 'fb': ['g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 2, 'warps': 4, 'stages': 8}]}],
 [129, 144, 'lt5', {'key': '66-317-1-0-0-1-35-0-2', 'fb': ['lt', {'key': '66-399-2-2-1-3-35-0-5', 'fb': ['stock', None]}]}],
 [177, 192, 'lt5', {'key': '66-18-1-0-0-1-35-0-2', 'fb': ['stock', None]}],
 [193, 208, 'lt5', {'key': '66-18-1-0-0-1-35-0-2', 'fb': ['w7', {'BM': 128, 'BN': 128, 'BK': 64, 'SPLIT': 2, 'num_warps': 8, 'num_stages': 6, 'TMA': True, 'WS': False, 'RCH': 16}]}],
 [209, 240, 'w7', {'BM': 128, 'BN': 128, 'BK': 64, 'SPLIT': 2, 'num_warps': 8, 'num_stages': 6, 'TMA': True, 'WS': False, 'RCH': 16}],
 [241, 256, 'g3e', {'kind': 'mm', 'BM': 64, 'BN': 128, 'BK': 64, 'SK': 1, 'warps': 4, 'stages': 8}],
 [257, 263, 'lt', {'key': '66-401-1-0-0-1-35-0-4', 'fb': ['stock', None]}],
 [264, 272, 'lt5', {'key': '66-323-1-0-0-1-35-0-2', 'fb': ['lt', {'key': '66-401-1-0-0-1-35-0-4', 'fb': ['stock', None]}]}],
 [369, 384, 'lt5', {'key': '66-28-1-0-0-0-35-0-2', 'fb': ['stock', None]}],
 [497, 512, 'lt5', {'key': '66-20-1-0-0-0-35-0-3', 'fb': ['stock', None]}],
 ],
 'unpooler': [
 [1, 1, 'stock', None],
 [2, 7, 'stock', None],
 [8, 8, 'stock', None],
 [9, 9, 'stock', None],
 [10, 15, 'stock', None],
 [16, 16, 'stock', None],
 [17, 32, 'w11', {'BN': 64, 'BK': 128, 'SPLIT': 1, 'W': 4, 'ST': 5, 'RED': 0, 'EV': 1, 'ORD': 0, 'PK': 1, 'SWAP': 1}],
 [97, 127, 'bigm', {'BM': 64, 'BN': 128, 'BK': 64, 'SPLIT': 1, 'num_warps': 4, 'num_stages': 6, 'USE_TMA': 1, 'RED': 0, 'PB': 0, 'BLK': 1}],
 [128, 128, 'sks', {'nm': 'sk64x128k64s1w4st8B', 'fb': ['bigm', {'BM': 64, 'BN': 128, 'BK': 64, 'SPLIT': 1, 'num_warps': 4, 'num_stages': 6, 'USE_TMA': 1, 'RED': 0, 'PB': 0, 'BLK': 1}]}],
 [129, 144, 'lt', {'key': '66-399-1-0-1-3-35-0-5', 'fb': ['stock', None]}],
 [177, 192, 'lt5', {'key': '66-33-1-0-0-3-35-0-5', 'fb': ['stock', None]}],
 [193, 256, 'bigm2', {'BM': 128, 'BN': 128, 'BK': 64, 'SPLIT': 1, 'num_warps': 4, 'num_stages': 5, 'USE_TMA': 1, 'RED': 0, 'PB': 0, 'BLK': 1, 'TAIL': 0}],
 [512, 512, 'lt5', {'key': '66-24-1-0-0-6-35-0-5', 'fb': ['stock', None]}],
 ],
 'router': [
 [1, 1, 'stock', None],
 [2, 2, 'stock', None],
 [3, 3, 'stock', None],
 [4, 8, 'stock', None],
 [9, 16, 'rd', [16, 32, 128, 4, 4, 1, 0, 0, 0, 0, 0, 0, 1]],
 [17, 32, 'rd', [32, 64, 128, 4, 4, 1, 0, 1, 0, 0, 0, 0, 1]],
 [33, 96, 'rd', [64, 64, 128, 4, 4, 0, 1, 1, 0, 0, 0, 0, 1]],
 [97, 128, 'rk', [128, 32, 15, 64, 8, 6, 0, 0, 0, 1, 1]],
 [129, 192, 'rk', [64, 64, 10, 64, 4, 6, 0, 0, 0, 1, 1]],
 [193, 256, 'rk', [64, 64, 7, 64, 4, 8, 0, 0, 0, 1, 1]],
 [257, 512, 'rk', None],
 [513, 768, 'rcat', [64, 256, 64, 8, 8, 4, 0, 0]],
 [769, 1024, 'rcat', [128, 256, 64, 8, 8, 3, 0, 0]],
 ],
 }
_MAXM = 4096
_LUT = {}
for _layer, _rs in _ROUTES.items():
 for _lo, _hi, _impl, _cfg in _rs:
  for _m in range(_lo, _hi + 1):
   _LUT[(_layer, _m)] = (_impl, _cfg)
_STOCK = ("stock", None)
_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
def route(layer, m):
 return _LUT.get((layer, m), _STOCK)[0]
def prepare(weights):
 dev = weights["qkv_gate"].device
 w = {k: v.contiguous() for k, v in weights.items()}
 r = w["router"]
 hi = r.to(torch.bfloat16)
 lo = (r - hi.float()).to(torch.bfloat16)
 st = {"w": w}
 st["stock"] = dict(w)
 st["stock"]["router_hi_t"] = hi.t().contiguous()
 st["stock"]["router_lo_t"] = lo.t().contiguous()
 st["rcat"] = _rc_prepare_router(weights["router"])
 st["g3e"] = {name: {"w": w[name],
  "ws": torch.empty(_g3e_WS_FLOATS, dtype=torch.float32, device=dev),
  "cnt": torch.zeros(_g3e_CNT_SLOTS, dtype=torch.int32, device=dev)}
  for name in ("qkv_gate", "pooler")}
 st["sk6"] = {"ws": torch.zeros(_sk6_WS_ELEMS, dtype=torch.float32, device=dev),
  "cnt": torch.zeros(_sk6_CNT_SLOTS, dtype=torch.int32, device=dev),
  "ws64": torch.zeros(_sk6_WS_ELEMS, dtype=torch.int64, device=dev)}
 st["bigm"] = {"bigm": _bg_make_state(dev), "wb": {}}
 for _l, _c in _BIGM_CFG.items():
  if _c.get("BLK"):
   st["bigm"]["wb"][_l] = _bg_block_weight(w[_l], _c["BN"], _c["BK"])
 global _w7_NUM_SMS
 if dev.type == "cuda":
  _w7_NUM_SMS = torch.cuda.get_device_properties(dev).multi_processor_count
 st["w7"] = dict(w)
 st["w7"]["w7_ws"] = torch.empty(_w7_WS_ELEMS, dtype=torch.float32, device=dev)
 st["w7"]["w7_ctr"] = torch.zeros((_w7_MAX_SPLIT + 1) * _w7_CTR_STRIDE, dtype=torch.int32, device=dev)
 st["c7n"] = {"w": {l: w[l] for l in ('o', 'pooler', 'unpooler')}, "wdesc": {},
  "ws": {l: torch.empty(_c7n_WS_ELEMS, dtype=torch.float32, device=dev) for l in ('o', 'pooler', 'unpooler')},
  "ws64": {l: torch.zeros(_c7n_WS_ELEMS // 2, dtype=torch.int64, device=dev) for l in ('o', 'pooler', 'unpooler')},
  "wsz": {l: torch.zeros(_c7n_WS_ELEMS // 2, dtype=torch.float32, device=dev) for l in ('o', 'pooler', 'unpooler')},
  "cnt": {l: torch.zeros(_c7n_CNT_SLOTS, dtype=torch.int32, device=dev) for l in ('o', 'pooler', 'unpooler')}}
 st["bigm2"] = {"st": _bg2_make_state(dev), "wb": {}}
 for _l, _c in _BIGM2_CFG.items():
  if _c.get("BLK"):
   st["bigm2"]["wb"][_l] = _bg2_block_weight(w[_l], _c["BN"], _c["BK"])
 st["clsk"] = _clr_prepare(w)
 st["rk"] = _rk_prepare_router(w["router"])
 st["rd"] = _rd_prepare_router(w["router"])
 st["w5e"] = {k: v.contiguous() for k, v in w.items()}
 st["w5e"]["w5_packed"] = {key: _w5e__pack(st["w5e"][key[0]], *key[1:]) for key in sorted(_W5E_PACKS)}
 st["w5e"]["w5_ws"] = torch.empty(_w5e_WS_ELEMS, dtype=torch.float32, device=dev)
 st["w5e"]["w5_cnt"] = {l: torch.zeros(_w5e_CNT_ELEMS, dtype=torch.int32, device=dev) for l in ("pooler", "unpooler")}
 st["w11"] = {k: v.contiguous() for k, v in w.items()}
 st["w11"]["w11_ws"] = torch.empty(_w11_WS_FLOATS, dtype=torch.float32, device=dev)
 st["w11"]["w11_acc"] = torch.zeros(_w11_ACC_FLOATS, dtype=torch.float32, device=dev)
 st["w11"]["w11_cnt"] = torch.zeros(_w11_CNT_MAX, dtype=torch.int32, device=dev)
 for _l, _bn, _bk in sorted(_W11_PACKS):
  _wl = st["w11"][_l]
  _n, _k = _wl.shape
  st["w11"][f"w11_pk_{_l}_{_bn}_{_bk}"] = _wl.view(_n // _bn, _bn, _k // _bk, _bk).permute(0, 2, 1, 3).contiguous()
 st["sks"] = _skr_prepare(w)
 st["osw"] = w["o"].contiguous()
 return st
def gemm(state, layer, x, n=None):
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _N[layer]
 impl, cfg = _LUT.get((layer, m), _STOCK)
 return _run(state, layer, x, n, impl, cfg)
def _run(state, layer, x, n, impl, cfg):
 if impl == "stock":
  return _stock(x, layer, n, state["stock"])
 if impl == "rcat":
  return _rc_run(x, state["rcat"], cfg)
 if impl == "g3e":
  return _g3e_mm(x, layer, n, state["g3e"][layer], cfg)
 if impl == "sk6":
  return _sk6_run(x, state["w"][layer][: n], n, state["sk6"], cfg, False, False)
 if impl == "bigm":
  bg = state["bigm"]
  return _bg_gemm(x.contiguous(), state["w"][layer][: n], cfg, bg["bigm"], wb=bg["wb"].get(layer))
 if impl == "w7":
  return _w7_run(x, layer, n, state["w7"], cfg)
 if impl == "c7n":
  return _c7n_run(x, layer, n, state["c7n"], cfg)
 if impl == "bigm2":
  return _bg2_gemm(x.contiguous(), state["w"][layer], cfg, state["bigm2"]["st"], wb=state["bigm2"]["wb"].get(layer))
 if impl == "lt":
  return _lt_go(state, layer, x, n, cfg)
 if impl == "lt5":
  return _lt5_go(state, layer, x, n, cfg)
 if impl == "clsk":
  return _clsk_go(state, layer, x, n, cfg)
 if impl == "rk":
  return _rk_go(state, x, cfg)
 if impl == "rd":
  return _rd_go(state, x, cfg)
 if impl == "w5e":
  return _w5e_run(x, layer, n, state["w5e"], cfg)
 if impl == "w11":
  return _w11_run(x, layer, n, state["w11"], cfg)
 if impl == "sks":
  return _sks_go(state, layer, x, n, cfg)
 if impl == "osw":
  return _osw_go(state, x, cfg)
 raise AssertionError(impl)
def kernel_fn(data, state):
 return gemm(state, data["config"]["layer"], data["x"], data["config"]["n"])
def _cpu_leaf(layer, m):
 impl, cfg = _LUT.get((layer, m), _STOCK)
 while impl in ("lt", "lt5", "rcl", "sks", "m12"):
  impl, cfg = cfg["fb"]
 return impl
_T8_BASE_PREPARE = prepare
_T8_BASE_KERNEL = kernel_fn
import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
_t8sg_NK = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192), 'unpooler': (8192, 4096)}
def _t8sg__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32) & 65535
def _t8sg_choose_base(e):
 hist = torch.bincount(e.flatten(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 win = cs[16:257] - cs[1:242]
 return 108
def _t8sg__i32(t):
 t = t.to(torch.int64)
 t = torch.where(t >= 2 ** 31, t - 2 ** 32, t)
 return t.to(torch.int32).contiguous()
def _t8sg__reord(a, NRB, C):
 return a.reshape(NRB, 2, 8, C, 4, 2, 4, 2).permute(0, 3, 2, 4, 6, 5, 1, 7).reshape(NRB, C, 32, 4, 8)
def _t8sg_pack12(w):
 assert w.dtype == torch.bfloat16 and w.dim() == 2
 N, K = w.shape
 assert N % 16 == 0 and K % 64 == 0
 NRB, C = (N // 16, K // 64)
 b = _t8sg__bits(w)
 s = b >> 15 & 1
 e = b >> 7 & 255
 m = b & 127
 base = _t8sg_choose_base(e)
 c = e - base
 ok = (c >= 0) & (c <= 15)
 c = torch.where(ok, c, torch.zeros_like(c))
 s = torch.where(ok, s, torch.zeros_like(s))
 m = torch.where(ok, m, torch.zeros_like(m))
 low = _t8sg__reord((c & 1) << 7 | m, NRB, C)
 ci = _t8sg__reord(c >> 1, NRB, C)
 s = _t8sg__reord(s, NRB, C)
 del b, e, m, c
 la = low[..., 0] | low[..., 1] << 8 | low[..., 2] << 16 | low[..., 3] << 24
 lb = low[..., 4] | low[..., 5] << 8 | low[..., 6] << 16 | low[..., 7] << 24
 pb = [s[..., i] << 7 | ci[..., i] | s[..., 4 + i] << 3 | ci[..., 4 + (i + 1) % 4] << 4 for i in range(4)]
 p = pb[0] | pb[1] << 8 | pb[2] << 16 | pb[3] << 24
 q = _t8sg__i32(torch.stack([la, lb, p], dim=2))
 rows, cols = torch.nonzero(~ok, as_tuple=True)
 scale = 2.0 ** (base - 108)
 dpre = w[rows, cols].double() * 2.0 ** (108 - base) - 2.0 ** (-19)
 return {'q': q, 'base': base, 'scale': scale, 'N': N, 'K': K, 'NRB': NRB, 'C': C, 'esc_r': rows, 'esc_c': cols, 'esc_d': dpre}
def _t8sg_decode_ref(q, N, K):
 q = q.to(torch.int64) & 4294967295
 la, lb, p = (q[:, :, 0], q[:, :, 1], q[:, :, 2])
 ha = (p & 2273806215) + 909522486
 rot = (p << 4 | p >> 28) & 4294967295
 hb = (rot & 2273806215) + 909522486
 def byte(x, i):
  return x >> 8 * i & 255
 vals = []
 for j in range(8):
  lo, hi = (la, ha) if j < 4 else (lb, hb)
  vals.append(byte(lo, j % 4) | byte(hi, j % 4) << 8)
 v = torch.stack(vals, dim=-1)
 NRB, C = (N // 16, K // 64)
 v = v.reshape(NRB, C, 8, 4, 4, 2, 2, 2).permute(0, 6, 2, 1, 3, 5, 4, 7)
 return v.reshape(N, K)
def _t8sg__bf16_bits(t):
 return t.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 65535
def _t8sg_esc_pack(enc, NKS, n_rows=None):
 N, K, C = (enc['N'], enc['K'], enc['C'])
 NRB = (N if n_rows is None else n_rows) // 16
 assert C % NKS == 0
 KS = K // NKS
 dev = enc['q'].device
 sel = enc['esc_r'] < NRB * 16
 r, c, d = (enc['esc_r'][sel], enc['esc_c'][sel], enc['esc_d'][sel])
 grp = r // 16 * NKS + c // KS
 G = NRB * NKS
 cnt = torch.bincount(grp, minlength=G) if r.numel() else torch.zeros(G, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if cnt.numel() else 0
 ES = max(1, (mx + 15) // 16)
 ed = torch.zeros(G, ES, 3, 32, 4, dtype=torch.int64, device=dev)
 ei = torch.full((G, ES, 32, 4), -1, dtype=torch.int64, device=dev)
 if r.numel():
  order = torch.argsort(grp, stable=True)
  grp, r, c, d = (grp[order], r[order], c[order], d[order])
  start = torch.zeros(G + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(r.numel(), device=dev) - start[grp]
  e, jj = (slot // 16, slot % 16)
  r16 = r % 16
  g, h = (r16 % 8, r16 // 8)
  t = jj % 8 // 2
  reg = h + 2 * (jj // 8)
  half = jj % 2
  lane = 4 * g + t
  hi = d.to(torch.bfloat16).double()
  r1 = d - hi
  mid = r1.to(torch.bfloat16).double()
  lo = (r1 - mid).to(torch.bfloat16).double()
  assert torch.equal(hi + mid + lo, d), 'escape delta not exact in 3 bf16 limbs'
  for pl, part in enumerate((hi, mid, lo)):
   bits = _t8sg__bf16_bits(part).to(torch.int64) << 16 * half
   ed.index_put_((grp, e, torch.full_like(grp, pl), lane, reg), bits, accumulate=True)
  kk = torch.full((G, ES, 16), -1, dtype=torch.int64, device=dev)
  kk[grp, e, jj] = c
  tt = torch.arange(4, device=dev)
  jmap = torch.stack([2 * tt, 2 * tt + 1, 2 * tt + 8, 2 * tt + 9], dim=1)
  kl = kk[:, :, jmap]
  ei = kl[:, :, None, :, :].expand(G, ES, 8, 4, 4).reshape(G, ES, 32, 4).clone()
 return (_t8sg__i32(ed).reshape(NRB, NKS, ES, 3, 32, 4).contiguous(), ei.to(torch.int32).reshape(NRB, NKS, ES, 32, 4).contiguous(), ES)
def _t8sg_stream_pack(q, n_rows, GX, S, WK, WR, R, KU, LAYOUT):
 NRB, C = (q.shape[0], q.shape[1])
 nrb = n_rows // 16
 assert nrb == GX * WR * R and C == S * WK * KU
 v = q[:nrb].reshape(GX, WR, R, S, WK, KU, 384)
 if LAYOUT == 1:
  v = v.permute(5, 3, 0, 4, 1, 2, 6)
 else:
  v = v.permute(3, 0, 4, 1, 5, 2, 6)
 return v.contiguous().view(-1)
@gluon.jit
def _t8sg__prmt(a, b, SEL: gl.constexpr):
 if SEL == 20800:
  r = gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5140;', '=r,r,r', [a, b], dtype=gl.uint32, is_pure=True, pack=1)
 else:
  r = gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x7362;', '=r,r,r', [a, b], dtype=gl.uint32, is_pure=True, pack=1)
 return r
_t8sg__MMA = 'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '
_t8sg__ASM_MAIN = '{ .reg .f32 t<4>;\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$4,$8,$12,$16}, {$20,$24}, {$28,$29,$30,$31};\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$5,$9,$13,$17}, {$21,$25}, {t0,t1,t2,t3};\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$6,$10,$14,$18}, {$22,$26}, {t0,t1,t2,t3};\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$7,$11,$15,$19}, {$23,$27}, {t0,t1,t2,t3};\n' + 'mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }'
_t8sg__CON_MAIN = '=f,=f,=f,=f,' + ','.join(['r'] * 24) + ',f,f,f,f'
_t8sg__ASM_MAIN = gl.constexpr(_t8sg__ASM_MAIN)
_t8sg__CON_MAIN = gl.constexpr(_t8sg__CON_MAIN)
_t8sg__ASM_ESC = '{ .reg .f32 t<4>; .reg .b32 b<2>;\nprmt.b32 b0, $16, $17, 0x5410; prmt.b32 b1, $18, $19, 0x5410;\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$4,$5,$6,$7}, {b0,b1}, {$20,$21,$22,$23};\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$8,$9,$10,$11}, {b0,b1}, {t0,t1,t2,t3};\n' + _t8sg__MMA + '{t0,t1,t2,t3}, {$12,$13,$14,$15}, {b0,b1}, {t0,t1,t2,t3};\n' + 'mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }'
_t8sg__CON_ESC = '=f,=f,=f,=f,' + ','.join(['r'] * 16) + ',f,f,f,f'
_t8sg__ASM_ESC = gl.constexpr(_t8sg__ASM_ESC)
_t8sg__CON_ESC = gl.constexpr(_t8sg__CON_ESC)
_t8sg__LDNA = gl.constexpr('ld.global.nc.L1::no_allocate.v4.b32 {$0,$1,$2,$3}, [$4];')
_t8sg__LDNC = gl.constexpr('ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];')
_t8sg__CON_LD = gl.constexpr('=r,=r,=r,=r,l,l,l,l')
@gluon.jit
def _t8sg__ix5(n: gl.constexpr, d: gl.constexpr, S: gl.constexpr):
 v = gl.arange(0, n, layout=S)
 if d != 0:
  v = gl.expand_dims(v, 0)
 if d != 1:
  v = gl.expand_dims(v, 1)
 if d != 2:
  v = gl.expand_dims(v, 2)
 if d != 3:
  v = gl.expand_dims(v, 3)
 if d != 4:
  v = gl.expand_dims(v, 4)
 return v
@gluon.jit
def _t8sg__ix4(n: gl.constexpr, d: gl.constexpr, S: gl.constexpr):
 v = gl.arange(0, n, layout=S)
 if d != 0:
  v = gl.expand_dims(v, 0)
 if d != 1:
  v = gl.expand_dims(v, 1)
 if d != 2:
  v = gl.expand_dims(v, 2)
 if d != 3:
  v = gl.expand_dims(v, 3)
 return v
@gluon.jit
def _t8sg__ldw(wq_ptr, woff, LD: gl.constexpr):
 if LD == 1:
  p0 = wq_ptr + woff
  la = gl.inline_asm_elementwise(_t8sg__LDNA, _t8sg__CON_LD, [p0], dtype=gl.int32, is_pure=True, pack=4)
  lb = gl.inline_asm_elementwise(_t8sg__LDNA, _t8sg__CON_LD, [p0 + 128], dtype=gl.int32, is_pure=True, pack=4)
  p = gl.inline_asm_elementwise(_t8sg__LDNA, _t8sg__CON_LD, [p0 + 256], dtype=gl.int32, is_pure=True, pack=4)
 elif LD == 2:
  la = gl.load(wq_ptr + woff, cache_modifier='.cg')
  lb = gl.load(wq_ptr + woff + 128, cache_modifier='.cg')
  p = gl.load(wq_ptr + woff + 256, cache_modifier='.cg')
 else:
  la = gl.load(wq_ptr + woff, eviction_policy='evict_first')
  lb = gl.load(wq_ptr + woff + 128, eviction_policy='evict_first')
  p = gl.load(wq_ptr + woff + 256, eviction_policy='evict_first')
 return (la, lb, p)
@gluon.jit
def _t8sg__ldx(x_ptr, xoff, xmask):
 xa = gl.load(x_ptr + xoff, mask=xmask, other=0)
 xb = gl.load(x_ptr + xoff + 4, mask=xmask, other=0)
 return (xa, xb)
@gluon.jit
def _t8sg__ldx2(x_ptr, xoff, xmask, XLD: gl.constexpr):
 if XLD == 1:
  p0 = x_ptr + xoff
  xa = gl.inline_asm_elementwise(_t8sg__LDNC, _t8sg__CON_LD, [p0], dtype=gl.int32, is_pure=True, pack=4)
  xb = gl.inline_asm_elementwise(_t8sg__LDNC, _t8sg__CON_LD, [p0 + 4], dtype=gl.int32, is_pure=True, pack=4)
 elif XLD == 2:
  xa = gl.load(x_ptr + xoff)
  xb = gl.load(x_ptr + xoff + 4)
 else:
  xa = gl.load(x_ptr + xoff, mask=xmask, other=0)
  xb = gl.load(x_ptr + xoff + 4, mask=xmask, other=0)
 return (xa, xb)
@gluon.jit
def _t8sg__step(la, lb, p, xa, xb, acc, MODE: gl.constexpr):
 la = la.to(gl.uint32, bitcast=True)
 lb = lb.to(gl.uint32, bitcast=True)
 p = p.to(gl.uint32, bitcast=True)
 if MODE == 3:
  acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa ^ xb).to(gl.float32, bitcast=True), 3)
 else:
  ha = (p & 2273806215) + 909522486
  rot = p << 4 | p >> 28
  hb = (rot & 2273806215) + 909522486
  d0 = gl.expand_dims(_t8sg__prmt(la, ha, 20800), 2)
  d1 = gl.expand_dims(_t8sg__prmt(la, ha, 29538), 2)
  d2 = gl.expand_dims(_t8sg__prmt(lb, hb, 20800), 2)
  d3 = gl.expand_dims(_t8sg__prmt(lb, hb, 29538), 2)
  xa = gl.expand_dims(xa.to(gl.uint32, bitcast=True), 3)
  xb = gl.expand_dims(xb.to(gl.uint32, bitcast=True), 3)
  if MODE == 2:
   acc += (d0 ^ d1 ^ d2 ^ d3 ^ (xa ^ xb)).to(gl.float32, bitcast=True)
  else:
   acc = gl.inline_asm_elementwise(_t8sg__ASM_MAIN, _t8sg__CON_MAIN, [d0, d1, d2, d3, xa, xb, acc], dtype=gl.float32, is_pure=True, pack=4)
 return acc
@gluon.jit
def _t8sg__esc_mma(eh, em, el, xg, acc):
 xg = xg.to(gl.uint16, bitcast=True).to(gl.uint32)
 return gl.inline_asm_elementwise(_t8sg__ASM_ESC, _t8sg__CON_ESC, [gl.expand_dims(eh, 2), gl.expand_dims(em, 2), gl.expand_dims(el, 2), xg, acc], dtype=gl.float32, is_pure=True, pack=4)
_t8sg__PATCH = '{ .reg .pred p, q; .reg .b32 sq, ix, xr, sh;\n' + ''.join((f'mov.b32 ${i}, ${i + 20};\n' for i in range(20))) + 'SGPL:\n shr.u32 sq, $16, 26;\n setp.ne.u32 p, sq, $40;\n @p bra SGPD;\n shr.u32 ix, $16, 22; and.b32 ix, ix, 15;\n shr.u32 sh, $16, 17; and.b32 sh, sh, 16;\n and.b32 xr, $16, 0xFFFF; shl.b32 xr, xr, sh;\n' + ''.join((f' setp.eq.u32 q, ix, {r}; @q xor.b32 ${r}, ${r}, xr;\n' for r in range(16))) + ' mov.b32 $16, $17; mov.b32 $17, $18; mov.b32 $18, $19; mov.b32 $19, 0xFFFFFFFF;\n bra SGPL;\nSGPD:\n}'
_t8sg__CON_PATCH = ','.join(['=r'] * 20) + ',' + ','.join(['r'] * 24)
_t8sg__PATCH = gl.constexpr(_t8sg__PATCH)
_t8sg__CON_PATCH = gl.constexpr(_t8sg__CON_PATCH)
_t8sg__PATCHT = gl.constexpr('{ .reg .pred p, q; .reg .b32 sq, ix, xr, sh;\n' + 'SGPL:\n shr.u32 sq, $16, 26;\n setp.ne.u32 p, sq, $40;\n @p bra SGPD;\n shr.u32 ix, $16, 22; and.b32 ix, ix, 15;\n shr.u32 sh, $16, 17; and.b32 sh, sh, 16;\n and.b32 xr, $16, 0xFFFF; shl.b32 xr, xr, sh;\n' + ''.join((f' setp.eq.u32 q, ix, {r}; @q xor.b32 ${r}, ${r}, xr;\n' for r in range(16))) + ' mov.b32 $16, $17; mov.b32 $17, $18; mov.b32 $18, $19; mov.b32 $19, 0xFFFFFFFF;\n bra SGPL;\nSGPD:\n}')
_t8sg__CON_PATCHT = gl.constexpr(','.join(['=r'] * 20) + ',' + ','.join((str(i) for i in range(20))) + ',' + ','.join(['r'] * 4))
@gluon.jit
def _t8sg__dec(la, lb, p):
 la = la.to(gl.uint32, bitcast=True)
 lb = lb.to(gl.uint32, bitcast=True)
 p = p.to(gl.uint32, bitcast=True)
 ha = (p & 2273806215) + 909522486
 rot = p << 4 | p >> 28
 hb = (rot & 2273806215) + 909522486
 return (_t8sg__prmt(la, ha, 20800), _t8sg__prmt(la, ha, 29538), _t8sg__prmt(lb, hb, 20800), _t8sg__prmt(lb, hb, 29538))
@gluon.jit
def _t8sg__patch(d0, d1, d2, d3, ev, u):
 return gl.inline_asm_elementwise(_t8sg__PATCH, _t8sg__CON_PATCH, [d0, d1, d2, d3, ev, u], dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32, gl.uint32), is_pure=True, pack=4)
@gluon.jit
def _t8sg__mma(d0, d1, d2, d3, xa, xb, acc, MODE: gl.constexpr):
 d0 = gl.expand_dims(d0, 2)
 d1 = gl.expand_dims(d1, 2)
 d2 = gl.expand_dims(d2, 2)
 d3 = gl.expand_dims(d3, 2)
 xa = gl.expand_dims(xa.to(gl.uint32, bitcast=True), 3)
 xb = gl.expand_dims(xb.to(gl.uint32, bitcast=True), 3)
 if MODE == 2:
  acc += (d0 ^ d1 ^ d2 ^ d3 ^ (xa ^ xb)).to(gl.float32, bitcast=True)
 else:
  acc = gl.inline_asm_elementwise(_t8sg__ASM_MAIN, _t8sg__CON_MAIN, [d0, d1, d2, d3, xa, xb, acc], dtype=gl.float32, is_pure=True, pack=4)
 return acc
@gluon.jit
def _t8sg__smem_base(dep):
 return gl.inline_asm_elementwise('mov.u32 $0, global_smem;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
_t8sg__CPA3 = gl.constexpr('{ .reg .b32 d;\n and.b32 d, $12, 0;\n add.u32 d, d, $4;\n cp.async.cg.shared.global [d], [$8], 16;\n cp.async.cg.shared.global [d+512], [$8+512], 16;\n cp.async.cg.shared.global [d+1024], [$8+1024], 16;\n cp.async.commit_group;\n mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0; }')
_t8sg__CON_CPA3 = gl.constexpr('=r,=r,=r,=r,r,r,r,r,l,l,l,l,r,r,r,r')
_t8sg__LDS3 = gl.constexpr('{ .reg .b32 a;\n add.u32 a, $12, $16;\n ld.shared.v4.b32 {$0,$1,$2,$3}, [a];\n ld.shared.v4.b32 {$4,$5,$6,$7}, [a+512];\n ld.shared.v4.b32 {$8,$9,$10,$11}, [a+1024]; }')
_t8sg__CON_LDS3 = gl.constexpr(','.join(['=r'] * 12) + ',' + ','.join(['r'] * 8))
@gluon.jit
def _t8sg__cpa3(dst, src, dep):
 return gl.inline_asm_elementwise(_t8sg__CPA3, _t8sg__CON_CPA3, [dst, src, dep], dtype=gl.int32, is_pure=False, pack=4)
@gluon.jit
def _t8sg__commit0(dep):
 return gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__lds3(addr, dep):
 return gl.inline_asm_elementwise(_t8sg__LDS3, _t8sg__CON_LDS3, [addr, dep], dtype=(gl.int32, gl.int32, gl.int32), is_pure=False, pack=4)
@gluon.jit
def _t8sg__waitg(dep, N: gl.constexpr):
 if N == 0:
  r = gl.inline_asm_elementwise('cp.async.wait_group 0;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 1:
  r = gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 2:
  r = gl.inline_asm_elementwise('cp.async.wait_group 2;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 3:
  r = gl.inline_asm_elementwise('cp.async.wait_group 3;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 4:
  r = gl.inline_asm_elementwise('cp.async.wait_group 4;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 5:
  r = gl.inline_asm_elementwise('cp.async.wait_group 5;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 elif N == 6:
  r = gl.inline_asm_elementwise('cp.async.wait_group 6;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 else:
  r = gl.inline_asm_elementwise('cp.async.wait_group 7;\n\tmov.u32 $0, 0;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
 return r
@gluon.jit
def _t8sg__cl_arrive_release(dep):
 return gl.inline_asm_elementwise('barrier.cluster.arrive.release.aligned;\n\tmov.u32 $0, $1;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__cl_wait(dep):
 return gl.inline_asm_elementwise('barrier.cluster.wait.acquire.aligned;\n\tmov.u32 $0, $1;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__cl_arrive_relaxed(dep):
 return gl.inline_asm_elementwise('barrier.cluster.arrive.relaxed.aligned;\n\tmov.u32 $0, $1;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__cl_arrive_wait_relaxed(dep):
 return gl.inline_asm_elementwise('barrier.cluster.arrive.relaxed.aligned;\n\tbarrier.cluster.wait.aligned;\n\tmov.u32 $0, $1;', '=r,r', [dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__ld_smem(off, dep):
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}', '=f,r,r', [off, dep], dtype=gl.float32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__mb_init(off, cnt_bytes, dep):
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a, t;\n\t.reg .pred p;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\t@p mbarrier.init.shared::cta.b64 [a], 1;\n\t@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [a], $2;\n\tfence.mbarrier_init.release.cluster;\n\tmov.u32 $0, $3;\n\t}', '=r,r,r,r', [off, cnt_bytes, dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__st_async0(off, mb_off, val):
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a, b, ra, rb;\n\tmov.u32 a, global_smem;\n\tadd.u32 b, a, $2;\n\tadd.u32 a, a, $1;\n\tmapa.shared::cluster.u32 ra, a, 0;\n\tmapa.shared::cluster.u32 rb, b, 0;\n\tst.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rb];\n\tmov.u32 $0, 0;\n\t}', '=r,r,r,r', [off, mb_off, val.to(gl.int32, bitcast=True)], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__mb_wait0(mb_off, dep):
 # bounded: lazy %globaltimer deadline (first clock read after 257 failed try_waits, then every 256), trap after 2 s
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a, n;\n\t.reg .u64 t0, t1;\n\t.reg .pred p;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [a], 0;\n\t@p bra WTD;\n\tmov.u64 t0, 0;\n\tWTR:\n\tmov.u32 n, 256;\n\tWTW:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [a], 0;\n\t@p bra WTD;\n\tsub.u32 n, n, 1;\n\tsetp.ne.u32 p, n, 0;\n\t@p bra WTW;\n\tmov.u64 t1, %globaltimer;\n\tsetp.eq.u64 p, t0, 0;\n\t@p mov.u64 t0, t1;\n\tsub.u64 t1, t1, t0;\n\tsetp.lt.u64 p, t1, 2000000000;\n\t@p bra WTR;\n\ttrap;\n\tWTD:\n\tmov.u32 $0, $2;\n\t}', '=r,r,r', [mb_off, dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__mb_init_all(off, cnt_bytes, dep):
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a, t;\n\t.reg .pred p;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\t@p mbarrier.init.shared::cta.b64 [a], 1;\n\t@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [a], $2;\n\tfence.mbarrier_init.release.cluster;\n\tmov.u32 $0, $3;\n\t}', '=r,r,r,r', [off, cnt_bytes, dep], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__push(off, mb_off, val, owner, me):
 return gl.inline_asm_elementwise('{\n\t.reg .u32 a, b, ra, rb;\n\t.reg .pred p;\n\tmov.u32 a, global_smem;\n\tadd.u32 b, a, $2;\n\tadd.u32 a, a, $1;\n\tsetp.eq.u32 p, $4, $5;\n\t@p st.shared.b32 [a], $3;\n\t@!p mapa.shared::cluster.u32 ra, a, $4;\n\t@!p mapa.shared::cluster.u32 rb, b, $4;\n\t@!p st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $3, [rb];\n\tmov.u32 $0, 0;\n\t}', '=r,r,r,r,r,r', [off, mb_off, val.to(gl.int32, bitcast=True), owner, me], dtype=gl.int32, is_pure=False, pack=1)
@gluon.jit
def _t8sg__sx_W1_X1(x_ptr, wq_ptr, ev_ptr, out_ptr, ws_ptr, cnt_ptr, scale, M, N, KW, SSTR, red_off, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SK: gl.constexpr, LAYOUT: gl.constexpr, LD: gl.constexpr, CUT: gl.constexpr, MODE: gl.constexpr, PATCH: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, RED: gl.constexpr, LR: gl.constexpr, R0: gl.constexpr, R1: gl.constexpr, R2: gl.constexpr, R3: gl.constexpr, L1: gl.constexpr):
 if RED == 3:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP: gl.constexpr = 1 if WK <= 4 else WK // 4
  if pid_k == 0:
   one0 = _t8sg__mb_init(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4) * 4 * REP + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 elif RED == 5:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP5: gl.constexpr = 1 if WK <= 4 else WK // 4
  one0 = _t8sg__mb_init_all(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4 // SK) * 4 * REP5 + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 else:
  pid_n = gl.program_id(0)
  pid_k = gl.program_id(1)
  GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = ((pid_k * GX + pid_n) * WK + wkw) * WR + wrw
 if LAYOUT == 1:
  woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
  US = SSTR
 else:
  woff = gw * (KU * R * 384) + rw * 384 + lanew * 4 + cw
  US: gl.constexpr = R * 384
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = ntx * 8 + lanex // 4
 if XLD != 0:
  xmx = gl.minimum(xmx, M - 1)
 xoff = xmx * KW + (pid_k * WK + wkx) * (KU * 32) + lanex % 4 * 8 + cx
 xmask = (xmx < M) & (xoff >= 0)
 if PATCH:
  ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 la0, lb0, p0 = _t8sg__ldw(wq_ptr, woff + 0 * US, LD)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + 0, xmask, XLD)
 if CUT:
  if M < 0:
   gl.store(cnt_ptr + woff, la0 ^ lb0 ^ p0)
   gl.store(cnt_ptr + xoff, xa0 ^ xb0)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 1, 1):
  if MODE == 3:
   acc += gl.expand_dims((la0 ^ lb0 ^ p0).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
  else:
   d0, d1, d2, d3 = _t8sg__dec(la0, lb0, p0)
   xa_, xb_ = (xa0, xb0)
   la0, lb0, p0 = _t8sg__ldw(wq_ptr, woff + (i + 0 + 1) * US, LD)
   xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 0 + 1) * 32, xmask, XLD)
   if CUT:
    if M < 0:
     gl.store(cnt_ptr + woff, la0 ^ lb0 ^ p0)
     gl.store(cnt_ptr + xoff, xa0 ^ xb0)
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 0))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 if MODE == 3:
  acc += gl.expand_dims((la0 ^ lb0 ^ p0).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
 else:
  d0, d1, d2, d3 = _t8sg__dec(la0, lb0, p0)
  xa_, xb_ = (xa0, xb0)
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 1))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 res = gl.sum(acc, axis=0)
 TS: gl.constexpr = WR * 32 * NT * R * 4
 if RED == 3:
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  laneR = iR % 32
  rowR = (pid_n * (WR * R) + iR // 32 * R + rR) * 16 + laneR // 4 + 8 * (cR // 2)
  mcolR = ntR * 8 + 2 * (laneR % 4) + cR % 2
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  if pid_k != 0:
   _t8sg__cl_wait(one)
   _t8sg__st_async0(red_off + 16 + 4 * ((pid_k - 1) * TS + flatR), red_off + flatR * 0, resr)
   _t8sg__cl_arrive_wait_relaxed(one)
  else:
   _t8sg__cl_wait(one)
   dep = _t8sg__mb_wait0(red_off + flatR * 0, flatR)
   tot = resr
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * ((s - 1) * TS + flatR), dep)
   _t8sg__cl_arrive_relaxed(one)
   gl.store(out_ptr + mcolR * N + rowR, (tot * scale).to(gl.bfloat16), mask=(mcolR < M) & (rowR < N))
 elif RED == 5:
  OWN: gl.constexpr = TS // SK
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  _t8sg__cl_wait(one)
  _t8sg__push(red_off + 16 + 4 * (pid_k * OWN + flatR % OWN), red_off + flatR * 0, resr, flatR // OWN, flatR * 0 + pid_k)
  gl.barrier()
  dep = _t8sg__mb_wait0(red_off + one * 0, one)
  for q in gl.static_range((OWN + WK * WR * 32 - 1) // (WK * WR * 32)):
   jj = one + q * (WK * WR * 32)
   jv = jj < OWN
   jc = gl.where(jv, jj, 0)
   tot = _t8sg__ld_smem(red_off + 16 + 4 * jc, dep)
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * (s * OWN + jc), dep)
   fl = pid_k * OWN + jc
   c1 = fl % 4
   r1 = fl // 4 % R
   n1 = fl // (4 * R) % NT
   i1 = fl // (4 * R * NT)
   l1 = i1 % 32
   row1 = (pid_n * (WR * R) + i1 // 32 * R + r1) * 16 + l1 // 4 + 8 * (c1 // 2)
   mc1 = n1 * 8 + 2 * (l1 % 4) + c1 % 2
   gl.store(out_ptr + mc1 * N + row1, (tot * scale).to(gl.bfloat16), mask=jv & (mc1 < M) & (row1 < N))
 else:
  i4 = _t8sg__ix4(WR * 32, 0, T0)
  nt4 = _t8sg__ix4(NT, 1, T1)
  r4 = _t8sg__ix4(R, 2, T2)
  c4 = _t8sg__ix4(4, 3, T3)
  lane4 = i4 % 32
  row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
  mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
  optr = out_ptr + mcol * N + row
  omask = (mcol < M) & (row < N)
  if SK == 1:
   gl.store(optr, (res * scale).to(gl.bfloat16), mask=omask)
  else:
   flat = ((i4 * NT + nt4) * R + r4) * 4 + c4
   base = ws_ptr + pid_n * (SK * TS)
   gl.store(base + pid_k * TS + flat, res, cache_modifier='.cg')
   gl.barrier()
   prev = gl.atomic_add(cnt_ptr + pid_n, 1, sem='acq_rel', scope='gpu')
   if prev == SK - 1:
    tot = gl.load(base + flat, cache_modifier='.cg')
    for s in gl.static_range(1, SK):
     tot += gl.load(base + s * TS + flat, cache_modifier='.cg')
    gl.store(optr, (tot * scale).to(gl.bfloat16), mask=omask)
    gl.atomic_xchg(cnt_ptr + pid_n, 0, sem='relaxed', scope='gpu')
@gluon.jit
def _t8sg__sx_W2_X2(x_ptr, wq_ptr, ev_ptr, out_ptr, ws_ptr, cnt_ptr, scale, M, N, KW, SSTR, red_off, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SK: gl.constexpr, LAYOUT: gl.constexpr, LD: gl.constexpr, CUT: gl.constexpr, MODE: gl.constexpr, PATCH: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, RED: gl.constexpr, LR: gl.constexpr, R0: gl.constexpr, R1: gl.constexpr, R2: gl.constexpr, R3: gl.constexpr, L1: gl.constexpr):
 if RED == 3:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP: gl.constexpr = 1 if WK <= 4 else WK // 4
  if pid_k == 0:
   one0 = _t8sg__mb_init(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4) * 4 * REP + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 elif RED == 5:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP5: gl.constexpr = 1 if WK <= 4 else WK // 4
  one0 = _t8sg__mb_init_all(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4 // SK) * 4 * REP5 + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 else:
  pid_n = gl.program_id(0)
  pid_k = gl.program_id(1)
  GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = ((pid_k * GX + pid_n) * WK + wkw) * WR + wrw
 if LAYOUT == 1:
  woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
  US = SSTR
 else:
  woff = gw * (KU * R * 384) + rw * 384 + lanew * 4 + cw
  US: gl.constexpr = R * 384
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = ntx * 8 + lanex // 4
 if XLD != 0:
  xmx = gl.minimum(xmx, M - 1)
 xoff = xmx * KW + (pid_k * WK + wkx) * (KU * 32) + lanex % 4 * 8 + cx
 xmask = (xmx < M) & (xoff >= 0)
 if PATCH:
  ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 la0, lb0, p0 = _t8sg__ldw(wq_ptr, woff + 0 * US, LD)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + 0, xmask, XLD)
 la1, lb1, p1 = _t8sg__ldw(wq_ptr, woff + 1 * US, LD)
 xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + 32, xmask, XLD)
 if CUT:
  if M < 0:
   gl.store(cnt_ptr + woff, la0 ^ lb0 ^ p0 ^ la1 ^ lb1 ^ p1)
   gl.store(cnt_ptr + xoff, xa0 ^ xb0 ^ xa1 ^ xb1)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  if MODE == 3:
   acc += gl.expand_dims((la0 ^ lb0 ^ p0).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
  else:
   d0, d1, d2, d3 = _t8sg__dec(la0, lb0, p0)
   xa_, xb_ = (xa0, xb0)
   la0, lb0, p0 = _t8sg__ldw(wq_ptr, woff + (i + 0 + 2) * US, LD)
   xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 0 + 2) * 32, xmask, XLD)
   if CUT:
    if M < 0:
     gl.store(cnt_ptr + woff, la0 ^ lb0 ^ p0)
     gl.store(cnt_ptr + xoff, xa0 ^ xb0)
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 0))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
  if MODE == 3:
   acc += gl.expand_dims((la1 ^ lb1 ^ p1).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa1 ^ xb1).to(gl.float32, bitcast=True), 3)
  else:
   d0, d1, d2, d3 = _t8sg__dec(la1, lb1, p1)
   xa_, xb_ = (xa1, xb1)
   la1, lb1, p1 = _t8sg__ldw(wq_ptr, woff + (i + 1 + 2) * US, LD)
   xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + (i + 1 + 2) * 32, xmask, XLD)
   if CUT:
    if M < 0:
     gl.store(cnt_ptr + woff, la1 ^ lb1 ^ p1)
     gl.store(cnt_ptr + xoff, xa1 ^ xb1)
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 1))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 if MODE == 3:
  acc += gl.expand_dims((la0 ^ lb0 ^ p0).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
 else:
  d0, d1, d2, d3 = _t8sg__dec(la0, lb0, p0)
  xa_, xb_ = (xa0, xb0)
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 2))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 if MODE == 3:
  acc += gl.expand_dims((la1 ^ lb1 ^ p1).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa1 ^ xb1).to(gl.float32, bitcast=True), 3)
 else:
  d0, d1, d2, d3 = _t8sg__dec(la1, lb1, p1)
  xa_, xb_ = (xa1, xb1)
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 1))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 res = gl.sum(acc, axis=0)
 TS: gl.constexpr = WR * 32 * NT * R * 4
 if RED == 3:
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  laneR = iR % 32
  rowR = (pid_n * (WR * R) + iR // 32 * R + rR) * 16 + laneR // 4 + 8 * (cR // 2)
  mcolR = ntR * 8 + 2 * (laneR % 4) + cR % 2
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  if pid_k != 0:
   _t8sg__cl_wait(one)
   _t8sg__st_async0(red_off + 16 + 4 * ((pid_k - 1) * TS + flatR), red_off + flatR * 0, resr)
   _t8sg__cl_arrive_wait_relaxed(one)
  else:
   _t8sg__cl_wait(one)
   dep = _t8sg__mb_wait0(red_off + flatR * 0, flatR)
   tot = resr
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * ((s - 1) * TS + flatR), dep)
   _t8sg__cl_arrive_relaxed(one)
   gl.store(out_ptr + mcolR * N + rowR, (tot * scale).to(gl.bfloat16), mask=(mcolR < M) & (rowR < N))
 elif RED == 5:
  OWN: gl.constexpr = TS // SK
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  _t8sg__cl_wait(one)
  _t8sg__push(red_off + 16 + 4 * (pid_k * OWN + flatR % OWN), red_off + flatR * 0, resr, flatR // OWN, flatR * 0 + pid_k)
  gl.barrier()
  dep = _t8sg__mb_wait0(red_off + one * 0, one)
  for q in gl.static_range((OWN + WK * WR * 32 - 1) // (WK * WR * 32)):
   jj = one + q * (WK * WR * 32)
   jv = jj < OWN
   jc = gl.where(jv, jj, 0)
   tot = _t8sg__ld_smem(red_off + 16 + 4 * jc, dep)
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * (s * OWN + jc), dep)
   fl = pid_k * OWN + jc
   c1 = fl % 4
   r1 = fl // 4 % R
   n1 = fl // (4 * R) % NT
   i1 = fl // (4 * R * NT)
   l1 = i1 % 32
   row1 = (pid_n * (WR * R) + i1 // 32 * R + r1) * 16 + l1 // 4 + 8 * (c1 // 2)
   mc1 = n1 * 8 + 2 * (l1 % 4) + c1 % 2
   gl.store(out_ptr + mc1 * N + row1, (tot * scale).to(gl.bfloat16), mask=jv & (mc1 < M) & (row1 < N))
 else:
  i4 = _t8sg__ix4(WR * 32, 0, T0)
  nt4 = _t8sg__ix4(NT, 1, T1)
  r4 = _t8sg__ix4(R, 2, T2)
  c4 = _t8sg__ix4(4, 3, T3)
  lane4 = i4 % 32
  row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
  mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
  optr = out_ptr + mcol * N + row
  omask = (mcol < M) & (row < N)
  if SK == 1:
   gl.store(optr, (res * scale).to(gl.bfloat16), mask=omask)
  else:
   flat = ((i4 * NT + nt4) * R + r4) * 4 + c4
   base = ws_ptr + pid_n * (SK * TS)
   gl.store(base + pid_k * TS + flat, res, cache_modifier='.cg')
   gl.barrier()
   prev = gl.atomic_add(cnt_ptr + pid_n, 1, sem='acq_rel', scope='gpu')
   if prev == SK - 1:
    tot = gl.load(base + flat, cache_modifier='.cg')
    for s in gl.static_range(1, SK):
     tot += gl.load(base + s * TS + flat, cache_modifier='.cg')
    gl.store(optr, (tot * scale).to(gl.bfloat16), mask=omask)
    gl.atomic_xchg(cnt_ptr + pid_n, 0, sem='relaxed', scope='gpu')
@gluon.jit
def _t8sg__sc_C2_X1(x_ptr, wq_ptr, ev_ptr, out_ptr, ws_ptr, cnt_ptr, scale, M, N, KW, SSTR, red_off, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SK: gl.constexpr, LAYOUT: gl.constexpr, SMB: gl.constexpr, MODE: gl.constexpr, PATCH: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, LC: gl.constexpr, RED: gl.constexpr, LR: gl.constexpr, R0: gl.constexpr, R1: gl.constexpr, R2: gl.constexpr, R3: gl.constexpr, L1: gl.constexpr):
 NWT: gl.constexpr = WK * WR * 32
 smem = gl.allocate_shared_memory(gl.int8, [SMB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny = gl.allocate_shared_memory(gl.int32, [NWT], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny.store(gl.zeros([NWT], gl.int32, LC))
 if RED == 3:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP: gl.constexpr = 1 if WK <= 4 else WK // 4
  if pid_k == 0:
   one0 = _t8sg__mb_init(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4) * 4 * REP + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 elif RED == 5:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP5: gl.constexpr = 1 if WK <= 4 else WK // 4
  one0 = _t8sg__mb_init_all(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4 // SK) * 4 * REP5 + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 else:
  pid_n = gl.program_id(0)
  pid_k = gl.program_id(1)
  GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = ((pid_k * GX + pid_n) * WK + wkw) * WR + wrw
 if LAYOUT == 1:
  woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
  US = SSTR
 else:
  woff = gw * (KU * R * 384) + rw * 384 + lanew * 4 + cw
  US: gl.constexpr = R * 384
 sb = _t8sg__smem_base(woff * 0)
 NWR: gl.constexpr = WK * WR * R
 saddr = sb + ((wkw * WR + wrw) * R + rw) * 1536 + lanew * 16 + cw * 4
 wsrc = wq_ptr + woff
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = ntx * 8 + lanex // 4
 if XLD != 0:
  xmx = gl.minimum(xmx, M - 1)
 xoff = xmx * KW + (pid_k * WK + wkx) * (KU * 32) + lanex % 4 * 8 + cx
 xmask = (xmx < M) & (xoff >= 0)
 if PATCH:
  ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 dz = woff * 0
 dz = _t8sg__cpa3(saddr + 0 * (NWR * 1536), wsrc + 0 * US, dz)
 dz = _t8sg__cpa3(saddr + 1 * (NWR * 1536), wsrc + 1 * US, dz)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + 0, xmask, XLD)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  wt = _t8sg__waitg(dz, 1)
  la, lb, p = _t8sg__lds3(saddr + 0 * (NWR * 1536), wt)
  if MODE == 3:
   acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
   dz = la ^ lb ^ p
  else:
   d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
   dz = (d0 ^ d3).to(gl.int32, bitcast=True)
  xa_, xb_ = (xa0, xb0)
  dz = _t8sg__cpa3(saddr + 0 * (NWR * 1536), wsrc + (i + 0 + 2) * US, dz)
  xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 0 + 1) * 32, xmask, XLD)
  if MODE != 3:
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 0))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
  wt = _t8sg__waitg(dz, 1)
  la, lb, p = _t8sg__lds3(saddr + 1 * (NWR * 1536), wt)
  if MODE == 3:
   acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
   dz = la ^ lb ^ p
  else:
   d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
   dz = (d0 ^ d3).to(gl.int32, bitcast=True)
  xa_, xb_ = (xa0, xb0)
  dz = _t8sg__cpa3(saddr + 1 * (NWR * 1536), wsrc + (i + 1 + 2) * US, dz)
  xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 1 + 1) * 32, xmask, XLD)
  if MODE != 3:
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 1))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 wt = _t8sg__waitg(dz, 1)
 la, lb, p = _t8sg__lds3(saddr + 0 * (NWR * 1536), wt)
 if MODE == 3:
  acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
  dz = la ^ lb ^ p
 else:
  d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
  dz = (d0 ^ d3).to(gl.int32, bitcast=True)
 xa_, xb_ = (xa0, xb0)
 dz = _t8sg__commit0(dz)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (KU - 2 + 1) * 32, xmask, XLD)
 if MODE != 3:
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 2))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 wt = _t8sg__waitg(dz, 1)
 la, lb, p = _t8sg__lds3(saddr + 1 * (NWR * 1536), wt)
 if MODE == 3:
  acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
  dz = la ^ lb ^ p
 else:
  d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
  dz = (d0 ^ d3).to(gl.int32, bitcast=True)
 xa_, xb_ = (xa0, xb0)
 dz = _t8sg__commit0(dz)
 if MODE != 3:
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 1))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 res = gl.sum(acc, axis=0)
 TS: gl.constexpr = WR * 32 * NT * R * 4
 if RED == 3:
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  laneR = iR % 32
  rowR = (pid_n * (WR * R) + iR // 32 * R + rR) * 16 + laneR // 4 + 8 * (cR // 2)
  mcolR = ntR * 8 + 2 * (laneR % 4) + cR % 2
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  if pid_k != 0:
   _t8sg__cl_wait(one)
   _t8sg__st_async0(red_off + 16 + 4 * ((pid_k - 1) * TS + flatR), red_off + flatR * 0, resr)
   _t8sg__cl_arrive_wait_relaxed(one)
  else:
   _t8sg__cl_wait(one)
   dep = _t8sg__mb_wait0(red_off + flatR * 0, flatR)
   tot = resr
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * ((s - 1) * TS + flatR), dep)
   _t8sg__cl_arrive_relaxed(one)
   gl.store(out_ptr + mcolR * N + rowR, (tot * scale).to(gl.bfloat16), mask=(mcolR < M) & (rowR < N))
 elif RED == 5:
  OWN: gl.constexpr = TS // SK
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  _t8sg__cl_wait(one)
  _t8sg__push(red_off + 16 + 4 * (pid_k * OWN + flatR % OWN), red_off + flatR * 0, resr, flatR // OWN, flatR * 0 + pid_k)
  gl.barrier()
  dep = _t8sg__mb_wait0(red_off + one * 0, one)
  for q in gl.static_range((OWN + WK * WR * 32 - 1) // (WK * WR * 32)):
   jj = one + q * (WK * WR * 32)
   jv = jj < OWN
   jc = gl.where(jv, jj, 0)
   tot = _t8sg__ld_smem(red_off + 16 + 4 * jc, dep)
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * (s * OWN + jc), dep)
   fl = pid_k * OWN + jc
   c1 = fl % 4
   r1 = fl // 4 % R
   n1 = fl // (4 * R) % NT
   i1 = fl // (4 * R * NT)
   l1 = i1 % 32
   row1 = (pid_n * (WR * R) + i1 // 32 * R + r1) * 16 + l1 // 4 + 8 * (c1 // 2)
   mc1 = n1 * 8 + 2 * (l1 % 4) + c1 % 2
   gl.store(out_ptr + mc1 * N + row1, (tot * scale).to(gl.bfloat16), mask=jv & (mc1 < M) & (row1 < N))
 else:
  i4 = _t8sg__ix4(WR * 32, 0, T0)
  nt4 = _t8sg__ix4(NT, 1, T1)
  r4 = _t8sg__ix4(R, 2, T2)
  c4 = _t8sg__ix4(4, 3, T3)
  lane4 = i4 % 32
  row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
  mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
  optr = out_ptr + mcol * N + row
  omask = (mcol < M) & (row < N)
  if SK == 1:
   gl.store(optr, (res * scale).to(gl.bfloat16), mask=omask)
  else:
   flat = ((i4 * NT + nt4) * R + r4) * 4 + c4
   base = ws_ptr + pid_n * (SK * TS)
   gl.store(base + pid_k * TS + flat, res, cache_modifier='.cg')
   gl.barrier()
   prev = gl.atomic_add(cnt_ptr + pid_n, 1, sem='acq_rel', scope='gpu')
   if prev == SK - 1:
    tot = gl.load(base + flat, cache_modifier='.cg')
    for s in gl.static_range(1, SK):
     tot += gl.load(base + s * TS + flat, cache_modifier='.cg')
    gl.store(optr, (tot * scale).to(gl.bfloat16), mask=omask)
    gl.atomic_xchg(cnt_ptr + pid_n, 0, sem='relaxed', scope='gpu')
 smem._keep_alive()
 tiny._keep_alive()
@gluon.jit
def _t8sg__sc_C2_X2(x_ptr, wq_ptr, ev_ptr, out_ptr, ws_ptr, cnt_ptr, scale, M, N, KW, SSTR, red_off, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SK: gl.constexpr, LAYOUT: gl.constexpr, SMB: gl.constexpr, MODE: gl.constexpr, PATCH: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, LC: gl.constexpr, RED: gl.constexpr, LR: gl.constexpr, R0: gl.constexpr, R1: gl.constexpr, R2: gl.constexpr, R3: gl.constexpr, L1: gl.constexpr):
 NWT: gl.constexpr = WK * WR * 32
 smem = gl.allocate_shared_memory(gl.int8, [SMB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny = gl.allocate_shared_memory(gl.int32, [NWT], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny.store(gl.zeros([NWT], gl.int32, LC))
 if RED == 3:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP: gl.constexpr = 1 if WK <= 4 else WK // 4
  if pid_k == 0:
   one0 = _t8sg__mb_init(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4) * 4 * REP + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 elif RED == 5:
  pid_k = gl.program_id(0)
  pid_n = gl.program_id(1)
  GX = gl.num_programs(1)
  one0 = gl.arange(0, WK * WR * 32, layout=L1)
  REP5: gl.constexpr = 1 if WK <= 4 else WK // 4
  one0 = _t8sg__mb_init_all(red_off + one0 * 0, (SK - 1) * (WR * 32 * NT * R * 4 // SK) * 4 * REP5 + one0 * 0, one0)
  _t8sg__cl_arrive_release(one0)
 else:
  pid_n = gl.program_id(0)
  pid_k = gl.program_id(1)
  GX = gl.num_programs(0)
 wkw = _t8sg__ix4(WK, 0, W0)
 iw = _t8sg__ix4(WR * 32, 1, W1)
 rw = _t8sg__ix4(R, 2, W2)
 cw = _t8sg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = ((pid_k * GX + pid_n) * WK + wkw) * WR + wrw
 if LAYOUT == 1:
  woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
  US = SSTR
 else:
  woff = gw * (KU * R * 384) + rw * 384 + lanew * 4 + cw
  US: gl.constexpr = R * 384
 sb = _t8sg__smem_base(woff * 0)
 NWR: gl.constexpr = WK * WR * R
 saddr = sb + ((wkw * WR + wrw) * R + rw) * 1536 + lanew * 16 + cw * 4
 wsrc = wq_ptr + woff
 wkx = _t8sg__ix4(WK, 0, X0)
 ix = _t8sg__ix4(WR * 32, 1, X1)
 ntx = _t8sg__ix4(NT, 2, X2)
 cx = _t8sg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = ntx * 8 + lanex // 4
 if XLD != 0:
  xmx = gl.minimum(xmx, M - 1)
 xoff = xmx * KW + (pid_k * WK + wkx) * (KU * 32) + lanex % 4 * 8 + cx
 xmask = (xmx < M) & (xoff >= 0)
 if PATCH:
  ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 dz = woff * 0
 dz = _t8sg__cpa3(saddr + 0 * (NWR * 1536), wsrc + 0 * US, dz)
 dz = _t8sg__cpa3(saddr + 1 * (NWR * 1536), wsrc + 1 * US, dz)
 xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + 0, xmask, XLD)
 xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + 32, xmask, XLD)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  wt = _t8sg__waitg(dz, 1)
  la, lb, p = _t8sg__lds3(saddr + 0 * (NWR * 1536), wt)
  if MODE == 3:
   acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
   dz = la ^ lb ^ p
  else:
   d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
   dz = (d0 ^ d3).to(gl.int32, bitcast=True)
  xa_, xb_ = (xa0, xb0)
  dz = _t8sg__cpa3(saddr + 0 * (NWR * 1536), wsrc + (i + 0 + 2) * US, dz)
  xa0, xb0 = _t8sg__ldx2(x_ptr, xoff + (i + 0 + 2) * 32, xmask, XLD)
  if MODE != 3:
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 0))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
  wt = _t8sg__waitg(dz, 1)
  la, lb, p = _t8sg__lds3(saddr + 1 * (NWR * 1536), wt)
  if MODE == 3:
   acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa1 ^ xb1).to(gl.float32, bitcast=True), 3)
   dz = la ^ lb ^ p
  else:
   d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
   dz = (d0 ^ d3).to(gl.int32, bitcast=True)
  xa_, xb_ = (xa1, xb1)
  dz = _t8sg__cpa3(saddr + 1 * (NWR * 1536), wsrc + (i + 1 + 2) * US, dz)
  xa1, xb1 = _t8sg__ldx2(x_ptr, xoff + (i + 1 + 2) * 32, xmask, XLD)
  if MODE != 3:
   if PATCH:
    d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (i + 1))
   acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 wt = _t8sg__waitg(dz, 1)
 la, lb, p = _t8sg__lds3(saddr + 0 * (NWR * 1536), wt)
 if MODE == 3:
  acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa0 ^ xb0).to(gl.float32, bitcast=True), 3)
  dz = la ^ lb ^ p
 else:
  d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
  dz = (d0 ^ d3).to(gl.int32, bitcast=True)
 xa_, xb_ = (xa0, xb0)
 dz = _t8sg__commit0(dz)
 if MODE != 3:
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 2))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 wt = _t8sg__waitg(dz, 1)
 la, lb, p = _t8sg__lds3(saddr + 1 * (NWR * 1536), wt)
 if MODE == 3:
  acc += gl.expand_dims((la ^ lb ^ p).to(gl.float32, bitcast=True), 2) + gl.expand_dims((xa1 ^ xb1).to(gl.float32, bitcast=True), 3)
  dz = la ^ lb ^ p
 else:
  d0, d1, d2, d3 = _t8sg__dec(la, lb, p)
  dz = (d0 ^ d3).to(gl.int32, bitcast=True)
 xa_, xb_ = (xa1, xb1)
 dz = _t8sg__commit0(dz)
 if MODE != 3:
  if PATCH:
   d0, d1, d2, d3, ev = _t8sg__patch(d0, d1, d2, d3, ev, cw * 0 + (KU - 1))
  acc = _t8sg__mma(d0, d1, d2, d3, xa_, xb_, acc, MODE)
 res = gl.sum(acc, axis=0)
 TS: gl.constexpr = WR * 32 * NT * R * 4
 if RED == 3:
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  laneR = iR % 32
  rowR = (pid_n * (WR * R) + iR // 32 * R + rR) * 16 + laneR // 4 + 8 * (cR // 2)
  mcolR = ntR * 8 + 2 * (laneR % 4) + cR % 2
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  if pid_k != 0:
   _t8sg__cl_wait(one)
   _t8sg__st_async0(red_off + 16 + 4 * ((pid_k - 1) * TS + flatR), red_off + flatR * 0, resr)
   _t8sg__cl_arrive_wait_relaxed(one)
  else:
   _t8sg__cl_wait(one)
   dep = _t8sg__mb_wait0(red_off + flatR * 0, flatR)
   tot = resr
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * ((s - 1) * TS + flatR), dep)
   _t8sg__cl_arrive_relaxed(one)
   gl.store(out_ptr + mcolR * N + rowR, (tot * scale).to(gl.bfloat16), mask=(mcolR < M) & (rowR < N))
 elif RED == 5:
  OWN: gl.constexpr = TS // SK
  resr = gl.convert_layout(res, LR)
  iR = _t8sg__ix4(WR * 32, 0, R0)
  ntR = _t8sg__ix4(NT, 1, R1)
  rR = _t8sg__ix4(R, 2, R2)
  cR = _t8sg__ix4(4, 3, R3)
  flatR = ((iR * NT + ntR) * R + rR) * 4 + cR
  one = gl.arange(0, WK * WR * 32, layout=L1)
  _t8sg__cl_wait(one)
  _t8sg__push(red_off + 16 + 4 * (pid_k * OWN + flatR % OWN), red_off + flatR * 0, resr, flatR // OWN, flatR * 0 + pid_k)
  gl.barrier()
  dep = _t8sg__mb_wait0(red_off + one * 0, one)
  for q in gl.static_range((OWN + WK * WR * 32 - 1) // (WK * WR * 32)):
   jj = one + q * (WK * WR * 32)
   jv = jj < OWN
   jc = gl.where(jv, jj, 0)
   tot = _t8sg__ld_smem(red_off + 16 + 4 * jc, dep)
   for s in gl.static_range(1, SK):
    tot += _t8sg__ld_smem(red_off + 16 + 4 * (s * OWN + jc), dep)
   fl = pid_k * OWN + jc
   c1 = fl % 4
   r1 = fl // 4 % R
   n1 = fl // (4 * R) % NT
   i1 = fl // (4 * R * NT)
   l1 = i1 % 32
   row1 = (pid_n * (WR * R) + i1 // 32 * R + r1) * 16 + l1 // 4 + 8 * (c1 // 2)
   mc1 = n1 * 8 + 2 * (l1 % 4) + c1 % 2
   gl.store(out_ptr + mc1 * N + row1, (tot * scale).to(gl.bfloat16), mask=jv & (mc1 < M) & (row1 < N))
 else:
  i4 = _t8sg__ix4(WR * 32, 0, T0)
  nt4 = _t8sg__ix4(NT, 1, T1)
  r4 = _t8sg__ix4(R, 2, T2)
  c4 = _t8sg__ix4(4, 3, T3)
  lane4 = i4 % 32
  row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
  mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
  optr = out_ptr + mcol * N + row
  omask = (mcol < M) & (row < N)
  if SK == 1:
   gl.store(optr, (res * scale).to(gl.bfloat16), mask=omask)
  else:
   flat = ((i4 * NT + nt4) * R + r4) * 4 + c4
   base = ws_ptr + pid_n * (SK * TS)
   gl.store(base + pid_k * TS + flat, res, cache_modifier='.cg')
   gl.barrier()
   prev = gl.atomic_add(cnt_ptr + pid_n, 1, sem='acq_rel', scope='gpu')
   if prev == SK - 1:
    tot = gl.load(base + flat, cache_modifier='.cg')
    for s in gl.static_range(1, SK):
     tot += gl.load(base + s * TS + flat, cache_modifier='.cg')
    gl.store(optr, (tot * scale).to(gl.bfloat16), mask=omask)
    gl.atomic_xchg(cnt_ptr + pid_n, 0, sem='relaxed', scope='gpu')
 smem._keep_alive()
 tiny._keep_alive()
def _t8sg__lcm(a, b):
 import math
 return a * b // math.gcd(a, b)
def _t8sg__slice_chain(L, rank, d):
 lay = L
 for dim in reversed(range(rank)):
  if dim != d:
   lay = gl.SliceLayout(dim, lay)
 return lay
_t8sg__LAY = {}
def _t8sg_layouts(WK, WR, NT, R):
 key = (WK, WR, NT, R)
 if key not in _t8sg__LAY:
  L5 = gl.BlockedLayout(size_per_thread=[1, 1, NT, R, 4], threads_per_warp=[1, 32, 1, 1, 1], warps_per_cta=[WK, WR, 1, 1, 1], order=[4, 3, 2, 1, 0])
  LW, LX, LT = (gl.SliceLayout(2, L5), gl.SliceLayout(3, L5), gl.SliceLayout(0, L5))
  d = {}
  for nm, P in (('W', LW), ('X', LX), ('T', LT)):
   for j in range(4):
    d[f'{nm}{j}'] = _t8sg__slice_chain(P, 4, j)
  d['F1'] = _t8sg__slice_chain(L5, 5, 1)
  d['F2'] = _t8sg__slice_chain(L5, 5, 2)
  d['L5'] = L5
  LR = gl.BlockedLayout(size_per_thread=[1, NT, R, max(1, 4 // WK)], threads_per_warp=[32, 1, 1, 1], warps_per_cta=[WR, 1, 1, WK], order=[3, 2, 1, 0])
  d['LR'] = LR
  for j in range(4):
   d[f'R{j}'] = _t8sg__slice_chain(LR, 4, j)
  d['L1'] = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[WK * WR], order=[0])
  _t8sg__LAY[key] = d
 return _t8sg__LAY[key]
def _t8sg_nt_of(M):
 return 1 if M <= 8 else 2 if M <= 16 else 4
def _t8sg_cfg(R=1, WR=1, WK=8, S=1, ST=2, LAYOUT=1, LD=0, CUT=0, MODE=0, MAXNREG=None, **kw):
 d = {'R': R, 'WR': WR, 'WK': WK, 'S': S, 'ST': ST, 'LAYOUT': LAYOUT, 'LD': LD, 'CUT': CUT, 'MODE': MODE, 'MAXNREG': MAXNREG}
 d.update(kw)
 return d
def _t8sg_geometry(n, K, c):
 R, WR, WK, S, ST = (c['R'], c['WR'], c['WK'], c['S'], c['ST'])
 C = K // 64
 assert n % (16 * R * WR) == 0, 'rows'
 GX = n // (16 * R * WR)
 assert C % (S * WK) == 0, 'K split'
 KU = C // (S * WK)
 if c.get('CP'):
  U = _t8sg__lcm(c['CP'], max(c.get('STX', 1), 1))
 else:
  U = _t8sg__lcm(ST, max(c.get('STX', ST), 1)) if c.get('V', 2) == 2 else ST
 assert KU >= U and KU % U == 0, 'KU vs ST/CP'
 G = GX * S * WK * WR
 return dict(GX=GX, KU=KU, G=G, SSTR=G * R * 384, NW=WK * WR, grid=GX * S)
class _t8sg_Layer:
 def __init__(self, w):
  w = w.contiguous()
  self.w_ref = w
  self.enc = _t8sg_pack12(w)
  self.N, self.K = w.shape
  self.esc = {}
  self.streams = {}
  dec = _t8sg_decode_ref(self.enc['q'], self.N, self.K)
  pre = _t8sg__bits(w)
  e = pre >> 7 & 255
  okm = (e - self.enc['base'] >= 0) & (e - self.enc['base'] <= 15)
  want = torch.where(okm, pre & 32895 | e - self.enc['base'] + 108 << 7, torch.full_like(pre, 13824))
  assert torch.equal(dec.to(torch.int32), want), 'sg12 codec mismatch'
  val = (want.to(torch.int32) << 16).view(torch.float32).double() * self.enc['scale']
  assert torch.equal(_t8sg__bits(val.to(torch.bfloat16))[okm], pre[okm]), 'sg12 inverse guard'
  del dec, pre, e, okm, want, val
 def escapes(self, NKS, n):
  key = (NKS, n)
  if key not in self.esc:
   self.esc[key] = _t8sg_esc_pack(self.enc, NKS, n)
  return self.esc[key]
 def patches(self, n, c):
  gm = _t8sg_geometry(n, self.K, c)
  key = ('p', n, c['R'], c['WR'], c['WK'], c['S'])
  if key not in self.streams:
   ev = _t8sg_patch_table(self.enc, self.w_ref, n, gm['GX'], c['S'], c['WK'], c['WR'], c['R'], gm['KU'])
   assert ev is not None, 'sg12: escape list overflow / inexact'
   dec = _t8sg_emulate_patch(self.enc, n, ev, gm['GX'], c['S'], c['WK'], c['WR'], c['R'], gm['KU'])
   pre = _t8sg__bits(self.w_ref[:n])
   e = pre >> 7 & 255
   val = (dec.to(torch.int32) << 16).view(torch.float32).double() * self.enc['scale']
   assert torch.equal(_t8sg__bits(val.to(torch.bfloat16)), pre), 'sg12 patch inverse guard'
   del dec, pre, e, val
   self.streams[key] = ev
  return self.streams[key]
 def stream(self, n, c):
  gm = _t8sg_geometry(n, self.K, c)
  key = (n, c['R'], c['WR'], c['WK'], c['S'], c['LAYOUT'])
  if key not in self.streams:
   self.streams[key] = _t8sg_stream_pack(self.enc['q'], n, gm['GX'], c['S'], c['WK'], c['WR'], c['R'], gm['KU'], c['LAYOUT'])
  return self.streams[key]
class _t8sg_Scratch:
 def __init__(self, dev, ws_floats=1 << 21, n_cnt=1 << 14):
  self.ws = torch.empty(ws_floats, device=dev, dtype=torch.float32)
  self.cnt = torch.zeros(n_cnt, device=dev, dtype=torch.int32)
  self.next = 0
 def counters(self, n):
  assert self.next + n <= self.cnt.numel()
  v = self.cnt[self.next:self.next + n]
  self.next += n
  return v
def _t8sg_sg12(x, L, n, scr, c, cnt=None, out=None):
 M, K = x.shape
 assert 1 <= M <= 32 and K == L.K
 gm = _t8sg_geometry(n, K, c)
 NT = _t8sg_nt_of(M)
 ed, ei, ES = L.escapes(c['S'] * c['WK'], n)
 wq = L.stream(n, c)
 if out is None:
  out = torch.empty((M, n), device=x.device, dtype=torch.bfloat16)
 if c['S'] > 1:
  assert gm['GX'] * c['S'] * _t8sg_WRT(c, NT) <= scr.ws.numel()
  cnt = scr.cnt if cnt is None else cnt
 else:
  cnt = scr.cnt
 fn = _t8sg_KERNELS[c['ST'], ES]
 lay = {k: v for k, v in _t8sg_layouts(c['WK'], c['WR'], NT, c['R']).items() if k[0] in 'WXTF' or k == 'L5'}
 fn[gm['GX'], c['S']](x.view(torch.int32), x, wq, ed, ei, out, scr.ws, cnt, L.enc['scale'], M, n, K, K // 2, gm['SSTR'], WK=c['WK'], WR=c['WR'], NT=NT, R=c['R'], KU=gm['KU'], SK=c['S'], LAYOUT=c['LAYOUT'], LD=c['LD'], CUT=c['CUT'], MODE=c['MODE'], **lay, num_warps=gm['NW'], **{'maxnreg': c['MAXNREG']} if c.get('MAXNREG') else {})
 return out
def _t8sg_patch_table(enc, w, n, GX, S, WK, WR, R, KU, E=4):
 r, c = (enc['esc_r'], enc['esc_c'])
 sel = r < n
 r, c = (r[sel], c[sel])
 G = GX * S * WK * WR
 dev = enc['q'].device
 ev = torch.full((G * R * 32 * E,), -1, dtype=torch.int64, device=dev)
 if r.numel() == 0:
  return _t8sg__i32(ev).view(G, R, 32, E)
 true = w[r, c].double() * 2.0 ** (108 - enc['base'])
 tb = true.to(torch.bfloat16)
 if not torch.equal(tb.double(), true):
  return None
 xor = (_t8sg__bf16_bits(tb) ^ 13824).to(torch.int64)
 rb, h, g = (r // 16, r % 16 // 8, r % 8)
 ch, t, q, s, e = (c // 64, c % 64 // 16, c % 16 // 8, c % 8 // 2, c % 2)
 lane = g * 4 + t
 reg = (q * 2 + h) * 4 + s
 j, rr = (rb % R, rb // R)
 px, wr = (rr // WR, rr % WR)
 pk, rem = (ch // (WK * KU), ch % (WK * KU))
 wk, u = (rem // KU, rem % KU)
 if KU > 62:
  return None
 gw = ((pk * GX + px) * WK + wk) * WR + wr
 lst = (gw * R + j) * 32 + lane
 key = lst * 64 + u
 order = torch.argsort(key)
 lst, u, reg, e, xor = (lst[order], u[order], reg[order], e[order], xor[order])
 cnt = torch.bincount(lst, minlength=G * R * 32)
 if int(cnt.max()) > E:
  return None
 start = torch.cumsum(cnt, 0) - cnt
 pos = torch.arange(lst.numel(), device=dev) - start[lst]
 ev[lst * E + pos] = u << 26 | reg << 22 | e << 21 | xor
 return _t8sg__i32(ev).view(G, R, 32, E)
def _t8sg_emulate_patch(enc, n, ev, GX, S, WK, WR, R, KU):
 dec = _t8sg_decode_ref(enc['q'], enc['N'], enc['K'])[:n].clone()
 e = ev.reshape(-1).to(torch.int64) & 4294967295
 idx = torch.nonzero(e != 4294967295, as_tuple=True)[0]
 if idx.numel():
  v = e[idx]
  E = ev.shape[-1]
  lst = idx // E
  lane = lst % 32
  j = lst // 32 % R
  gw = lst // (32 * R)
  wr = gw % WR
  wk = gw // WR % WK
  px = gw // (WR * WK) % GX
  pk = gw // (WR * WK * GX)
  u = v >> 26
  reg = v >> 22 & 15
  half = v >> 21 & 1
  xr = v & 65535
  dq, s = (reg // 4, reg % 4)
  q, h = (dq // 2, dq % 2)
  g, t = (lane // 4, lane % 4)
  rb = (px * WR + wr) * R + j
  ch = (pk * WK + wk) * KU + u
  row = rb * 16 + h * 8 + g
  col = ch * 64 + t * 16 + q * 8 + s * 2 + half
  dec[row, col] = dec[row, col] ^ xr.to(dec.dtype)
 return dec
def _t8sg__launch(fn, x, L, n, scr, c, out, cons, smb=None):
 M, K = x.shape
 gm = _t8sg_geometry(n, K, c)
 NT = _t8sg_nt_of(M)
 ev = L.patches(n, c)
 wq = L.stream(n, c)
 if out is None:
  out = torch.empty((M, n), device=x.device, dtype=torch.bfloat16)
 RED = c.get('RED', 0) if c['S'] > 1 else 0
 if c['S'] > 1 and RED == 0:
  assert gm['GX'] * c['S'] * _t8sg_WRT(c, NT) <= scr.ws.numel()
 lay = {k: v for k, v in _t8sg_layouts(c['WK'], c['WR'], NT, c['R']).items() if k[0] != 'F'}
 kw = dict(WK=c['WK'], WR=c['WR'], NT=NT, R=c['R'], KU=gm['KU'], SK=c['S'], LAYOUT=c['LAYOUT'], MODE=c['MODE'], PATCH=c.get('PATCH', 1), XLD=c.get('XLD', 0), RED=RED, **cons, **lay)
 extra = {'maxnreg': c['MAXNREG']} if c.get('MAXNREG') else {}
 args = (x.view(torch.int32), wq, ev, out, scr.ws, scr.cnt, L.enc['scale'], M, n, K // 2, gm['SSTR'])
 if RED not in (3, 5):
  k = fn[gm['GX'], c['S']](*args, 0, **kw, num_warps=gm['NW'], **extra)
  if smb is not None:
   _t8sg__check_alloc(k, smb)
  return out
 key = (id(fn), M, n, tuple(sorted(((k_, v_) for k_, v_ in c.items()))))
 run_ = _t8sg__CL.get(key)
 if run_ is None:
  ck = fn.warmup(*args, 0, grid=(c['S'], gm['GX']), **kw, num_warps=gm['NW'], **extra)
  ck._init_handles()
  if smb is not None:
   _t8sg__check_alloc(ck, smb)
  shared = int(ck.metadata.shared)
  red_off = (shared + 127) // 128 * 128
  dyn = red_off + 16 + 4 * c['S'] * _t8sg_WRT(c, NT)
  assert dyn <= 220 * 1024
  triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, dyn, c['S'])
  ck.packed_metadata = (ck.metadata.num_warps, c['S'], dyn)
  ck._run.num_ctas = c['S']
  names = list(fn.arg_names)
  assert all((nm in kw for nm in names[len(args) + 1:])), names
  tail = tuple((kw[nm] for nm in names[len(args) + 1:]))
  run_ = (ck[1, gm['GX'], 1], red_off, tail)
  _t8sg__CL[key] = run_
 launch, red_off, tail = run_
 launch(*args, red_off, *tail)
 return out
_t8sg__CL = {}
def _t8sg_sx12(x, L, n, scr, c, out=None):
 assert 1 <= x.shape[0] <= 32 and x.shape[1] == L.K
 fn = _t8sg_KERNELS2[(c['ST'], c.get('STX', c['ST'])) + ((1,) if c.get('FU') else ())]
 return _t8sg__launch(fn, x, L, n, scr, c, out, dict(LD=c['LD'], CUT=c['CUT']))
_t8sg__CHECKED = set()
def _t8sg__check_alloc(k, SMB):
 key = id(k)
 if key in _t8sg__CHECKED:
  return
 asm = getattr(k, 'asm', None)
 if asm is not None and 'llir' in asm:
  assert f'@global_smem, i32 {SMB})' in asm['llir'] or f'@global_smem, i64 {SMB})' in asm['llir'], 'sg12: unexpected shared-memory allocation layout'
  _t8sg__CHECKED.add(key)
def _t8sg_sc12(x, L, n, scr, c, out=None):
 assert 1 <= x.shape[0] <= 32 and x.shape[1] == L.K
 gm = _t8sg_geometry(n, L.K, c)
 CP = c['CP']
 fn = _t8sg_KERNELS3[(CP, c.get('STX', 1)) + ((1,) if c.get('FU') else ())]
 SMB = CP * gm['NW'] * c['R'] * 1536
 LC = gl.BlockedLayout(size_per_thread=[1], threads_per_warp=[32], warps_per_cta=[gm['NW']], order=[0])
 return _t8sg__launch(fn, x, L, n, scr, c, out, dict(SMB=SMB, LC=LC), smb=SMB)
def _t8sg_run(x, L, n, scr, c, out=None):
 if c.get('CP'):
  return _t8sg_sc12(x, L, n, scr, c, out)
 return _t8sg_sx12(x, L, n, scr, c, out) if c.get('V', 2) == 2 else _t8sg_sg12(x, L, n, scr, c, out=out)
def _t8sg_WRT(c, NT):
 return c['WR'] * 32 * NT * c['R'] * 4
_t8sg_KERNELS = {}
_t8sg_KERNELS2 = {(1, 1): _t8sg__sx_W1_X1, (2, 2): _t8sg__sx_W2_X2}
_t8sg_KERNELS3 = {(2, 1): _t8sg__sc_C2_X1, (2, 2): _t8sg__sc_C2_X2}
def _t8sg__t8_nts(lo, hi):
 return sorted({_t8sg_nt_of(m) for m in range(lo, hi + 1)})
def _t8sg__t8_n(layer, m):
 return 1024 if layer == 'unpooler' and m <= 8 else _t8sg_NK[layer][0]
def _t8sg__t8_key(c):
 return tuple(sorted(((k, v) for k, v in c.items())))
def _t8sg__t8_e2e(L, w, n, scr, c, m):
 K = w.shape[1]
 eye = torch.eye(K, device=w.device, dtype=torch.bfloat16)
 bad = torch.zeros((), dtype=torch.int64, device=w.device)
 wn = w[:n].float()
 for k0 in range(0, K, m):
  o = _t8sg_run(eye[k0:k0 + m], L, n, scr, c)
  bad += (o.float() != wn[:, k0:k0 + m].t()).sum()
 nb = int(bad)
 del eye
 return nb
def _t8sg_t8_prepare(weights, routes):
 w0 = weights['qkv_gate']
 if not w0.is_cuda or torch.cuda.get_device_capability(w0.device)[0] < 9:
  raise RuntimeError('sg12 needs CUDA sm_90+')
 st = {'L': {}, 'ok': set(), 'scr': _t8sg_Scratch(w0.device), 'guard': {}}
 for layer, lo, hi, c in routes:
  if layer not in _t8sg_NK or _t8sg__t8_n(layer, lo) != _t8sg__t8_n(layer, hi) or (not 1 <= lo <= hi <= 32):
   st['guard'][layer, lo, hi] = 'bad route'
   continue
  if layer not in st['L']:
   try:
    st['L'][layer] = _t8sg_Layer(weights[layer])
   except Exception as e:
    st['L'][layer] = None
    st['guard'][layer] = f'{type(e).__name__}: {e}'[:200]
  L = st['L'][layer]
  if L is None:
   continue
  cc = _t8sg_cfg(**c)
  n = _t8sg__t8_n(layer, lo)
  for nt in _t8sg__t8_nts(lo, hi):
   try:
    nb = _t8sg__t8_e2e(L, weights[layer], n, st['scr'], cc, nt * 8)
   except Exception as e:
    nb = f'{type(e).__name__}: {e}'[:200]
   st['guard'][layer, lo, hi, nt] = nb
   if nb == 0:
    st['ok'].add((layer, _t8sg__t8_key(c), nt, n))
 torch.cuda.synchronize(w0.device)
 return st
def _t8sg_t8_run(data, st, c):
 x = data['x']
 layer = data['config']['layer']
 n = data['config']['n']
 m = x.shape[0]
 if x.dim() != 2 or x.dtype != torch.bfloat16 or (not 1 <= m <= 32):
  return None
 if (layer, _t8sg__t8_key(c), _t8sg_nt_of(m), n) not in st['ok']:
  return None
 if not x.is_contiguous():
  x = x.contiguous()
 return _t8sg_run(x, st['L'][layer], n, st['scr'], _t8sg_cfg(**c))
import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
import os
import torch
_T8_ROUTES = [('_t8sg_', 'pooler', 1, 1, {'WK': 8, 'CP': 2, 'STX': 2, 'XLD': 2}), ('_t8sg_', 'pooler', 8, 8, {'WK': 8, 'CP': 2, 'STX': 2, 'XLD': 1}), ('_t8sg_', 'pooler', 9, 9, {'CUT': 0, 'WK': 8, 'ST': 2, 'STX': 2, 'XLD': 1}), ('_t8sg_', 'pooler', 16, 16, {'WK': 8, 'CP': 2, 'STX': 2, 'XLD': 1}), ('_t8sg_', 'pooler', 17, 17, {'WK': 8, 'CP': 2, 'STX': 1}), ('_t8sg_', 'pooler', 32, 32, {'CUT': 0, 'WK': 8, 'ST': 1, 'STX': 1}), ('_t8sg_', 'unpooler', 8, 8, {'CUT': 0, 'WK': 16, 'ST': 2, 'STX': 2}), ('_t8sg_', 'unpooler', 9, 9, {'WR': 2, 'WK': 4, 'CP': 2, 'STX': 2}), ('_t8sg_', 'unpooler', 16, 16, {'WR': 2, 'WK': 4, 'CP': 2, 'STX': 2, 'XLD': 2}), ('_t8sg_', 'unpooler', 17, 17, {'WR': 2, 'WK': 4, 'CP': 2, 'STX': 1}), ('_t8sg_', 'unpooler', 32, 32, {'R': 2, 'WK': 4, 'ST': 2, 'STX': 2, 'XLD': 2}), ('_t8sg_', 'qkv_gate', 8, 8, {'CUT': 0, 'WK': 4, 'S': 4, 'ST': 2, 'STX': 2, 'RED': 3}), ('_t8sg_', 'qkv_gate', 9, 9, {'WK': 8, 'CP': 2, 'STX': 2}), ('_t8sg_', 'qkv_gate', 16, 16, {'WK': 4, 'S': 2, 'CP': 2, 'STX': 2, 'RED': 3}), ('_t8sg_', 'o', 8, 8, {'WK': 4, 'WR': 2, 'R': 1, 'ST': 2, 'STX': 2}), ('_t8sg_', 'o', 9, 9, {'WK': 4, 'WR': 2, 'R': 1, 'ST': 2, 'STX': 2}), ('_t8sg_', 'o', 16, 16, {'WK': 4, 'WR': 2, 'R': 1, 'ST': 2, 'STX': 2})]
_T8_MODS = {'_t8sg_': (_t8sg_t8_prepare, _t8sg_t8_run)}
def _t8_route(layer, m):
 for pre, ly, lo, hi, cfg in _T8_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _T8_BASE_PREPARE(weights), "mods": {}}
 for pre, (prep, run) in _T8_MODS.items():
  mine = [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _T8_ROUTES if p == pre]
  try:
   st["mods"][pre] = prep(weights, mine)
  except Exception as e:
   print("T8: module", pre, "disabled:", type(e).__name__, str(e)[:200])
 return st
def kernel_fn(data, state):
 r = _t8_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["mods"]:
  out = _T8_MODS[r[0]][1](data, state["mods"][r[0]], r[1])
  if out is not None:
   return out
 return _T8_BASE_KERNEL(data, state["base"])
_C3_BASE_PREPARE = prepare
_C3_BASE_KERNEL = kernel_fn
_C3_BASE_ROUTE = route
import os
import torch
_C3_ROUTES = []
_C3_PREP = {}
_C3_RUN = {}
_C3_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
def _c3_route(layer, m):
 for pre, ly, lo, hi, cfg in _C3_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C3_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C3_PREP.items():
  mine = [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C3_ROUTES if p == pre]
  try:
   st["units"][pre] = prep(weights, mine)
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 r = _c3_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _C3_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _C3_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c3_route(layer, m)
 return ("C4:" + r[0]) if r is not None else str(_C3_BASE_ROUTE(layer, m))
_C3_BASE_GEMM = gemm
def gemm(state, layer, x, n=None):
 if "units" not in state:
  return _C3_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C3_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
import sys
_PT_OVR = {
 ('o', 17): ('osw', {'BK': 128, 'BM': 32, 'BN': 64, 'stages': 6, 'warps': 4}),
 ('o', 33): ('osw', {'BK': 128, 'BM': 64, 'BN': 64, 'stages': 6, 'warps': 4}),
 ('o', 256): ('sksx', {'nm': 'sk128x128k64s1w4st5I'}),
 ('unpooler', 33): ('w11', {'BK': 128, 'BN': 64, 'EV': 0, 'ORD': 0, 'PK': 1, 'RED': 0, 'SPLIT': 1, 'ST': 5, 'SWAP': 1, 'W': 4}),
 }
_PT_BASE_PREPARE, _PT_BASE_KERNEL, _PT_BASE_ROUTE = prepare, kernel_fn, route
def _pt_c16(st):
 while isinstance(st, dict) and "base" in st and ("mods" in st or "units" in st):
  st = st["base"]
 return st
def _pt_n(layer, m):
 return 1024 if (layer == "unpooler" and m <= 8) else _N[layer]
def _pt_go(st, layer, x, n, impl, c):
 if impl == "rk":
  return _rk_run(x, st["rk"], tuple(c))
 if impl == "sksx":
  x = x.contiguous()
  r = _skr__runner(st["sks"], layer, x.shape[0], c["nm"])
  return r(x, torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device))
 return _run(st, layer, x, n, impl, c)
def _pt_s2(st, layer, m, n, impl, c, W):
 K = W.shape[1]
 I = torch.eye(K, dtype=torch.bfloat16, device=W.device)
 Wn = W[:n]
 bad = torch.zeros((), dtype=torch.int64, device=W.device)
 starts = list(range(0, K - m + 1, m))
 if starts[-1] != K - m:
  starts.append(K - m)
 for k0 in starts:
  out = _pt_go(st, layer, I[k0:k0 + m], n, impl, c)
  bad += (out.view(torch.int16) != Wn[:, k0:k0 + m].t().contiguous().view(torch.int16)).sum()
 del I
 return int(bad)
def route(layer, m):
 if (layer, m) in _PT_OVR:
  return "pt:" + _PT_OVR[(layer, m)][0]
 return _PT_BASE_ROUTE(layer, m)
def prepare(weights):
 st = _PT_BASE_PREPARE(weights)
 s = _pt_c16(st)
 dev = weights["qkv_gate"].device
 act = {}
 s["pt_guard"] = {}
 for (layer, m), (impl, c) in _PT_OVR.items():
  n = _pt_n(layer, m)
  if impl == "w11" and c.get("PK"):
   k = f"w11_pk_{layer}_{c['BN']}_{c['BK']}"
   if k not in s["w11"]:
    wl = s["w11"][layer]
    nn, kk = wl.shape
    p = wl.view(nn // c["BN"], c["BN"], kk // c["BK"], c["BK"]).permute(0, 2, 1, 3).contiguous()
    assert torch.equal(p.permute(0, 2, 1, 3).reshape(nn, kk), wl)
    s["w11"][k] = p
  elif impl == "w5e" and c.get("PK"):
   key = (layer, c["BN"], c["BK"], c["PK"])
   if key not in s["w5e"]["w5_packed"]:
    s["w5e"]["w5_packed"][key] = _w5e__pack(s["w5e"][layer], *key[1:])
  elif impl == "sksx":
   _skr__runner(s["sks"], layer, m, c["nm"])
  if not str(dev).startswith("cuda"):
   continue
  try:
   x = torch.zeros((m, weights[layer].shape[1]), dtype=torch.bfloat16, device=dev)
   _pt_go(s, layer, x, n, impl, c)
   nb = _pt_s2(s, layer, m, n, impl, c, s["w"][layer]) if layer != "router" else 0
  except Exception as e:
   nb = -1
   print(f"s-pertile: {layer} m{m} {impl} failed ({type(e).__name__}: {str(e)[:120]}) -> base path", file=sys.stderr)
  s["pt_guard"][(layer, m)] = nb
  if nb == 0:
   act[(layer, m)] = (impl, c)
  elif nb > 0:
   print(f"s-pertile guard: {layer} m{m} {impl} {c} identity mismatches {nb} -> base path", file=sys.stderr)
 s["pt_ovr"] = act
 if str(dev).startswith("cuda"):
  torch.cuda.synchronize()
 return st
def kernel_fn(data, state):
 x = data["x"]
 layer, m = data["config"]["layer"], x.shape[0]
 s = _pt_c16(state)
 o = s["pt_ovr"].get((layer, m))
 if o is None:
  return _PT_BASE_KERNEL(data, state)
 return _pt_go(s, layer, x, data["config"]["n"], o[0], o[1])
_C6_BASE_PREPARE = prepare
_C6_BASE_KERNEL = kernel_fn
_C6_BASE_ROUTE = route
import types as _types
import hashlib
import os
import torch
_su16__u12_ESC_CAP = 32
_su16__u12_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

#define U12D __device__ __forceinline__

U12D uint32_t u12_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r;
}
U12D uint32_t u12_rotr4(uint32_t a) {
  uint32_t r; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(r) : "r"(a)); return r;
}
U12D void u12_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
U12D uint32_t u12_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
U12D uint4 u12_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
U12D void u12_bar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
U12D void u12_bar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
U12D void u12_bar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
U12D void u12_bar_wait(uint32_t bar, uint32_t par) {   // bounded: lazy %globaltimer deadline, trap after 2 s
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra UWD_%=;\nmov.u64 t0, 0;\nUWR_%=:\nmov.u32 n, 256;\nUWW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra UWD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra UWW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra UWR_%=;\ntrap;\nUWD_%=:\n}\n"
               :: "r"(bar), "r"(par) : "memory");
}
U12D void u12_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
U12D uint4 u12_ldg_stream(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
U12D void u12_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
U12D void u12_cp_arrive(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
U12D void u12_bulk_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}

// MT n8 token tiles; TPC 16-row tiles per CTA; RT row tiles per consumer warp; CH 64-k chunks per stage;
// STG ring stages; EF: L2 evict_first hint on weight copies; XM x path: 0 one cp.async.bulk per token row,
// 1 cp.async 16 B by the 32 producer lanes tracked with cp.async.mbarrier.arrive.noinc, 2 consumer warps load their x
// fragments from global (L1-cached __ldg, one stage of register prefetch), 3 one 2-D TMA tensor copy per stage (box
// CH*64 x MTOK, rows >= m zero-filled by TMA); DG (timing diagnostics only,
// wrong results): 1 consumers skip decode + MMA, 2 no x copies.
template <int MT, int TPC, int RT, int CH, int STG, int EF, int XM, int DG, int IL, int WM, int PD, int KS>
__global__ void __launch_bounds__((TPC / RT * CH + 1) * 32, (TPC >= 4 ? 1 : 4 / TPC))
u12_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
           const uint32_t* __restrict__ esc, int m, int N, int K, uint32_t base4,
           const __grid_constant__ CUtensorMap xmap) {
  constexpr int NWC = TPC / RT * CH;
  constexpr int UB = 1536;
  constexpr int WST = TPC * CH * UB;
  constexpr int MTOK = MT * 8;
  constexpr int XRB = CH * 128;
  constexpr int XRS = XM == 3 ? XRB : XRB + 16;
  constexpr int WSZ = WM ? 0 : WST;            // WM 1: weights bypass shared memory
  constexpr int XOFF = WSZ;
  constexpr int SST = WSZ + (XM == 2 ? 0 : MTOK * XRS);
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ __align__(8) uint64_t fullb[STG], emptyb[STG];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = blockIdx.x;                    // CTA index: weight stream + escape tables
  const int kp = KS > 1 ? b % KS : 0;          // k part (= cluster rank, cluster dims (KS,1,1))
  const int rb = b / KS;                       // row block
  const int nst = K / (64 * CH * KS);
  const int kc0 = kp * nst * CH * 64;          // first k of this CTA
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STG; ++s) {
      u12_bar_init(u12_smem(&fullb[s]), (XM == 1 && !(DG & 2)) ? 33 : 1);
      u12_bar_init(u12_smem(&emptyb[s]), NWC);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (KS > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const uint32_t sbase = (u12_smem(smem) + 1023u) & ~1023u;
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;
  if (warp == NWC) {
    // ---------------- producer warp: lane 0 arms the stage, lane 0 copies the weights, lanes 1..m one x row each
    // IL 0: each CTA's stages contiguous; IL 1: stage-major (all CTAs' stage st adjacent -> DRAM spread)
    const uint8_t* wcta = IL ? wp + (size_t)b * WST : wp + (size_t)b * nst * WST;
    const size_t wstep = IL ? (size_t)gridDim.x * WST : (size_t)WST;
    uint64_t pol = 0;
    if constexpr (EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int st = 0; st < ((WM == 1 && XM == 2) ? 0 : nst); ++st) {
      const int slot = st % STG;
      if (st >= STG) u12_bar_wait(u12_smem(&emptyb[slot]), ((st / STG) - 1) & 1);
      const uint32_t fb = u12_smem(&fullb[slot]);
      const uint32_t sb = sbase + slot * SST;
      constexpr bool XB = (XM == 0) && !(DG & 2);   // XM 2: consumers read x from global themselves
      constexpr bool XT = (XM == 3) && !(DG & 2);
      if (lane == 0) u12_bar_expect(fb, (uint32_t)(WSZ + (XB ? m * XRB : 0) + (XT ? MTOK * XRB : 0)));
      __syncwarp();
      if (lane == 0) {
        if constexpr (WM == 0) {
          if constexpr (EF) u12_bulk_ef(sb, wcta + st * wstep, WST, fb, pol);
          else u12_bulk(sb, wcta + st * wstep, WST, fb);
        }
        if constexpr (XT)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(sb + XOFF), "l"(reinterpret_cast<uint64_t>(&xmap)), "r"(kc0 + st * (CH * 64)), "r"(0), "r"(fb) : "memory");
      } else if constexpr (XB) {
        for (int t = lane - 1; t < m; t += 31)
          u12_bulk(sb + XOFF + t * XRS, x + (size_t)t * K + kc0 + st * (CH * 64), XRB, fb);
      }
      if constexpr (XM == 1 && !(DG & 2)) {
        constexpr int PR = XRB / 16;   // 16-B pieces per token row
        const __nv_bfloat16* xs = x + kc0 + st * (CH * 64);
        for (int i = lane; i < m * PR; i += 32) {
          const int r = i / PR, pc = i - r * PR;
          u12_cp16(sb + XOFF + r * XRS + pc * 16, xs + (size_t)r * K + pc * 8);
        }
        u12_cp_arrive(fb);
      }
    }
  } else {
    // ---------------- consumer warps
    const int w = warp, cs = w % CH;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t my_e = esc[((size_t)b * NWC + w) * 32 + lane];
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
    int ep = 0;
    uint4 xn[MT][2];
    const __nv_bfloat16* xrow[MT];
#pragma unroll
    for (int n = 0; n < MT; ++n) xrow[n] = x + (size_t)min(n * 8 + g, m - 1) * K + kc0 + cs * 64 + t * 16;
    auto xload = [&](int s2) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const uint4* p = reinterpret_cast<const uint4*>(xrow[n] + s2 * (CH * 64));
        xn[n][0] = __ldg(p);
        xn[n][1] = __ldg(p + 1);
      }
    };
    if constexpr (XM == 2) xload(0);
    // WM 1: this warp's weight units straight from global into a PD-deep register ring (same stream layout)
    const uint8_t* wg = (IL ? wp + (size_t)b * WST : wp + (size_t)b * nst * WST) + (size_t)(w * RT) * UB + lane * 16;
    const size_t wstep = IL ? (size_t)gridDim.x * WST : (size_t)WST;
    auto wload = [&](uint4 (&dst)[RT][3], int s2) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < 3; ++l) dst[j][l] = u12_ldg_stream(wg + s2 * wstep + j * UB + l * 512);
    };
    // one stage: wv = this warp's RT units (already in registers); refill = called once wv is decoded
    auto stage = [&](int st, uint4 (&wv)[RT][3], auto refill) {
      const int slot = st % STG;
      const uint32_t sb = sbase + slot * SST;
      if constexpr (XM != 2 || WM == 0) u12_bar_wait(u12_smem(&fullb[slot]), (st / STG) & 1);
      if constexpr (WM == 0) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < 3; ++l) wv[j][l] = u12_lds(sb + (w * RT + j) * UB + l * 512 + lane * 16);
      }
      uint4 xv[MT][2];
      if constexpr (XM == 2) {
#pragma unroll
        for (int n = 0; n < MT; ++n) { xv[n][0] = xn[n][0]; xv[n][1] = xn[n][1]; }
        if (st + 1 < nst) xload(st + 1);
      } else {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          const uint32_t xa = sb + XOFF + (n * 8 + g) * XRS + cs * 128 + t * 32;
          xv[n][0] = u12_lds(xa);
          xv[n][1] = u12_lds(xa + 16);
        }
      }
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t Lw[8] = {wv[j][0].x, wv[j][0].y, wv[j][0].z, wv[j][0].w, wv[j][1].x, wv[j][1].y, wv[j][1].z, wv[j][1].w};
        const uint32_t Cw[4] = {wv[j][2].x, wv[j][2].y, wv[j][2].z, wv[j][2].w};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const uint32_t C = Cw[s];
          const uint32_t ha = (C & 0x87878787u) + base4;
          const uint32_t hb = (u12_rotr4(C) & 0x87878787u) + base4;
          A[j][4 * s + 0] = u12_prmt(Lw[2 * s], ha, 0x5140u);
          A[j][4 * s + 1] = u12_prmt(Lw[2 * s], ha, 0x7362u);
          A[j][4 * s + 2] = u12_prmt(Lw[2 * s + 1], hb, 0x5140u);
          A[j][4 * s + 3] = u12_prmt(Lw[2 * s + 1], hb, 0x7362u);
        }
      }
      refill();
      if constexpr (DG & 1) {
        uint32_t f = 0;
#pragma unroll
        for (int j = 0; j < RT; ++j) f ^= A[j][0] ^ A[j][7] ^ A[j][15];
#pragma unroll
        for (int n = 0; n < MT; ++n) f ^= xv[n][0].x ^ xv[n][1].w;
        acc[0][0][0] += __uint_as_float(f & 0x3f7fffffu);
      } else {
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const uint32_t useq = (uint32_t)(st * RT + j);
          while ((nxt >> 17) == useq) {
            if (lane == (int)((nxt >> 12) & 31u)) {
              const uint32_t reg = (nxt >> 8) & 15u;
              const uint32_t xr = (nxt & 0x7Fu) << (8 + ((nxt >> 7) & 1u) * 16);
#pragma unroll
              for (int r = 0; r < 16; ++r)
                if (reg == (uint32_t)r) A[j][r] ^= xr;
            }
            ++ep;
            nxt = ep < 32 ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
          }
#pragma unroll
          for (int n = 0; n < MT; ++n) {
            const uint32_t b0[8] = {xv[n][0].x, xv[n][0].y, xv[n][0].z, xv[n][0].w, xv[n][1].x, xv[n][1].y, xv[n][1].z, xv[n][1].w};
#pragma unroll
            for (int s = 0; s < 4; ++s)
              u12_mma(acc[j][n], A[j][4 * s], A[j][4 * s + 1], A[j][4 * s + 2], A[j][4 * s + 3], b0[2 * s], b0[2 * s + 1]);
          }
        }
      }
      if constexpr (XM != 2 || WM == 0) {
        __syncwarp();
        if (lane == 0) u12_bar_arrive(u12_smem(&emptyb[slot]));
      }
    };
    if constexpr (WM == 0) {
#pragma unroll 1
      for (int st = 0; st < nst; ++st) {
        uint4 wv[RT][3];
        stage(st, wv, [] {});
      }
    } else {
      uint4 wr[PD][RT][3];
#pragma unroll
      for (int p = 0; p < PD; ++p)
        if (p < nst) wload(wr[p], p);
#pragma unroll 1
      for (int st0 = 0; st0 < nst; st0 += PD) {
#pragma unroll
        for (int p = 0; p < PD; ++p) {
          const int st = st0 + p;
          if (st < nst) stage(st, wr[p], [&] { if (st + PD < nst) wload(wr[p], st + PD); });
        }
      }
    }
  }
  __syncthreads();
  // ---------------- epilogue: FP32 partials of the CH k-warps per row tile, summed in fixed order
  float4* red = reinterpret_cast<float4*>(smem);
  if (warp < NWC) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
        red[((warp * RT + j) * MT + n) * 32 + lane] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
  }
  __syncthreads();
  constexpr int NSLOT = TPC * MT * 32;
  constexpr int NT = (NWC + 1) * 32;
  auto emit = [&](int i, float4 v) {
    const int ln = i & 31, rest = i >> 5, n = rest % MT, tl = rest / MT;
    const int g = ln >> 2, t = ln & 3;
    const int row = (rb * TPC + tl) * 16 + g;
    const int tok = n * 8 + 2 * t;
    if (tok < m) {
      out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x);
      out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z);
    }
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w);
    }
  };
  // recv: [KS][NSLOT] float4 after the ring (rank 0's copy receives every rank's CTA sum; fixed-order final sum)
  float4* recv = reinterpret_cast<float4*>(smem + (sbase - u12_smem(smem)) + STG * SST);
  if constexpr (KS > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // all CTAs of the cluster started
  for (int i = tid; i < NSLOT; i += NT) {
    const int ln = i & 31, rest = i >> 5, n = rest % MT, tl = rest / MT;   // tl = tp * RT + j
    const int tp = tl / RT, j = tl % RT;
    float4 v = red[(((tp * CH + 0) * RT + j) * MT + n) * 32 + ln];
#pragma unroll
    for (int c = 1; c < CH; ++c) {
      const float4 u = red[(((tp * CH + c) * RT + j) * MT + n) * 32 + ln];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    if constexpr (KS == 1) {
      emit(i, v);
    } else {
      const uint32_t la = u12_smem(recv + (size_t)kp * NSLOT + i);
      uint32_t ra;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(0));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
  }
  if constexpr (KS > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (kp == 0) {
      for (int i = tid; i < NSLOT; i += NT) {
        float4 v = recv[i];
#pragma unroll
        for (int q = 1; q < KS; ++q) {
          const float4 u = recv[(size_t)q * NSLOT + i];
          v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
        }
        emit(i, v);
      }
    }
  }
}

typedef CUresult (*u12_encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static bool u12_encode_x(CUtensorMap* tm, void* ptr, int K, int m, int box_k, int box_m) {
  static u12_encode_fn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess || !p) return false;
    fn = reinterpret_cast<u12_encode_fn>(p);
  }
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_k, (cuuint32_t)box_m};
  cuuint32_t es[2] = {1, 1};
  return fn(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <int MT, int TPC, int RT, int CH, int STG, int EF, int XM, int DG, int IL, int WM, int PD, int KS>
static int u12_launch_t(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, const torch::Tensor& esc,
                        int64_t base4, int query) {
  constexpr int NWC = TPC / RT * CH;
  constexpr int SST = (WM ? 0 : TPC * CH * 1536) + (XM == 2 ? 0 : MT * 8 * (CH * 128 + (XM == 3 ? 0 : 16)));
  constexpr int RED = NWC * RT * MT * 32 * 16;
  constexpr int RECV = KS > 1 ? KS * TPC * MT * 32 * 16 : 0;
  constexpr int SMEM = ((STG * SST > RED) ? STG * SST : RED) + RECV + 1024;
  auto kern = u12_kernel<MT, TPC, RT, CH, STG, EF, XM, DG, IL, WM, PD, KS>;
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999);
  }
  if (query == 3) return SMEM;
  static bool init = false;
  if (!init) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess) return -6;
    if (KS > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    init = true;
  }
  const int m = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  if (m < 1 || m > MT * 8 || N % (TPC * 16) || K % (64 * CH * KS)) return -5;
  const int grid = N / (TPC * 16) * KS;
  CUtensorMap tm;
  memset(&tm, 0, sizeof(tm));
  if constexpr (XM == 3) {
    if (!u12_encode_x(&tm, x.data_ptr(), K, m, CH * 64, MT * 8)) return -7;
  }
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3(grid, 1, 1);
  lc.blockDim = dim3((NWC + 1) * 32, 1, 1);
  lc.dynamicSmemBytes = SMEM;
  lc.stream = at::cuda::getCurrentCUDAStream();
  if (KS > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = KS;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  cudaLaunchKernelEx(&lc, kern, (const uint8_t*)wp.data_ptr<uint8_t>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), reinterpret_cast<const uint32_t*>(esc.data_ptr()), m, N, K,
                     (uint32_t)base4, tm);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}

int u12_run(int64_t inst, torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base4, int64_t query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
_su16__u12_CPP_SRC = "int u12_run(int64_t inst, torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base4, int64_t query);"
_su16__u12_INSTANCES = [
 (2, 4, 2, 4, 6, 0, 3, 0),
 (2, 4, 2, 4, 6, 1, 3, 0),
 (2, 4, 2, 4, 4, 0, 3, 0),
 (2, 4, 1, 4, 5, 0, 3, 0),
 (2, 4, 2, 4, 6, 0, 1, 0),
 (2, 2, 1, 4, 5, 0, 3, 0),
 (3, 4, 2, 4, 5, 0, 3, 0),
 (3, 4, 2, 4, 5, 1, 3, 0),
 (4, 4, 2, 4, 5, 0, 3, 0),
 (2, 4, 2, 4, 6, 0, 3, 1),
 (2, 4, 2, 4, 6, 0, 3, 3),
 (2, 4, 2, 2, 10, 0, 3, 0),
 ]
_su16__u12__EXT = {}
def _su16__u12_pad(inst):
 p = tuple(int(v) for v in inst) + (0,) * (12 - len(inst))
 return p[:10] + (max(1, p[10]), max(1, p[11]))
def _su16__u12_geo_of(inst):
 p = _su16__u12_pad(inst)
 return (p[1], p[2], p[3], p[8], p[11])
def _su16__u12_build(instances=None):
 instances = list(_su16__u12_INSTANCES if instances is None else instances)
 cases = "\n".join(f"    case {i}: return u12_launch_t<{', '.join(map(str, _su16__u12_pad(inst)))}>(wp, x, out, esc, base4, (int)query);"
  for i, inst in enumerate(instances))
 src = _su16__u12_CUDA_SRC.replace("@@CASES@@", cases)
 major, minor = torch.cuda.get_device_capability()
 arch = f"{major}{minor}" + ("a" if major >= 9 else "")
 key = hashlib.sha256((src + arch).encode()).hexdigest()[:12]
 if key in _su16__u12__EXT:
  return _su16__u12__EXT[key], instances
 from torch.utils.cpp_extension import load_inline
 ext = load_inline(name=f"item4_u12_{key}", cpp_sources=_su16__u12_CPP_SRC, cuda_sources=src, functions=["u12_run"],
  extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
  verbose=False)
 _su16__u12__EXT[key] = ext
 return ext, instances
def _su16__u12__i32(t):
 t = t.to(torch.int64) & 0xFFFFFFFF
 return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
def _su16__u12_choose_base(hi7):
 hist = torch.bincount(hi7.flatten().to(torch.int64), minlength=128).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 win = cs[8:129] - cs[0:121]
 return int(torch.argmax(win))
def _su16__u12__frag(a, NRB, C):
 v = a.reshape(NRB, 2, 8, C, 4, 4, 2, 2)
 v = v.permute(0, 3, 2, 4, 5, 6, 1, 7)
 return v.reshape(NRB, C, 8, 4, 4, 8)
def _su16__u12_pack_units(w):
 assert w.dtype == torch.bfloat16 and w.dim() == 2
 N, K = w.shape
 assert N % 16 == 0 and K % 64 == 0
 NRB, C = N // 16, K // 64
 bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 f = _su16__u12__frag(bits, NRB, C)
 del bits
 lo = f & 0xFF
 sign = (f >> 15) & 1
 hi7 = (f >> 8) & 0x7F
 base = _su16__u12_choose_base(hi7)
 d = hi7 - base
 inwin = (d >= 0) & (d < 8)
 idx = torch.where(inwin, d, torch.zeros_like(d))
 sh = torch.tensor([0, 8, 16, 24], dtype=torch.int64, device=w.device)
 lo64 = lo.to(torch.int64)
 L0 = (lo64[..., 0:4] << sh).sum(-1)
 L1 = (lo64[..., 4:8] << sh).sum(-1)
 ia, ib = idx[..., 0:4].to(torch.int64), idx[..., 4:8].to(torch.int64)
 sa, sb = sign[..., 0:4].to(torch.int64), sign[..., 4:8].to(torch.int64)
 sb_prev = torch.roll(sb, shifts=1, dims=-1)
 cbyte = ia | (sb_prev << 3) | (ib << 4) | (sa << 7)
 Cw = (cbyte << sh).sum(-1)
 p0 = torch.stack([L0[..., 0], L1[..., 0], L0[..., 1], L1[..., 1]], dim=-1)
 p1 = torch.stack([L0[..., 2], L1[..., 2], L0[..., 3], L1[..., 3]], dim=-1)
 units = torch.stack([p0, p1, Cw], dim=2)
 units = _su16__u12__i32(units.reshape(NRB, C, 3, 32, 4)).contiguous()
 er, ec, eg, et, es, ei = torch.nonzero(~inwin, as_tuple=True)
 xor7 = (hi7[er, ec, eg, et, es, ei] ^ base).to(torch.int64)
 esc = (er, ec, eg * 4 + et, es, ei, xor7)
 return units, base, esc
def _su16__u12_decode_units(units, base, esc):
 u = units.to(torch.int64) & 0xFFFFFFFF
 p0, p1, p2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]
 base4 = base * 0x01010101
 out = []
 for s in range(4):
  pl = p0 if s < 2 else p1
  L0 = pl[..., 2 * (s % 2)]
  L1 = pl[..., 2 * (s % 2) + 1]
  Cc = p2[..., s]
  ha = ((Cc & 0x87878787) + base4) & 0xFFFFFFFF
  rot = ((Cc >> 4) | (Cc << 28)) & 0xFFFFFFFF
  hb = ((rot & 0x87878787) + base4) & 0xFFFFFFFF
  byte = lambda v, i: (v >> (8 * i)) & 0xFF
  vals = []
  for i in range(8):
   Lx, Hx = (L0, ha) if i < 4 else (L1, hb)
   vals.append(byte(Lx, i % 4) | (byte(Hx, i % 4) << 8))
  out.append(torch.stack(vals, dim=-1))
 v = torch.stack(out, dim=-2)
 er, ec, el, es, ei, x7 = esc
 if er.numel():
  v[er, ec, el, es, ei] ^= (x7 << 8)
 return v
def _su16__u12_units_to_matrix(v, N, K):
 NRB, C = N // 16, K // 64
 v = v.reshape(NRB, C, 8, 4, 4, 2, 2, 2)
 v = v.permute(0, 6, 2, 1, 3, 4, 5, 7)
 return v.reshape(N, K)
def _su16__u12_stream(units, esc, TPC, RT, CH, IL=0, KS=1):
 NRB, C = units.shape[:2]
 assert NRB % TPC == 0 and C % (CH * KS) == 0 and TPC % RT == 0
 NB, NSTL, NWC = NRB // TPC, C // (CH * KS), TPC // RT * CH
 dev = units.device
 u = units.view(NB, TPC // RT, RT, KS, NSTL, CH, 3 * 32 * 4)
 if IL:
  u = u.permute(4, 0, 3, 1, 5, 2, 6).contiguous()
 else:
  u = u.permute(0, 3, 4, 1, 5, 2, 6).contiguous()
 wp = u.view(torch.uint8).reshape(-1)
 G = NB * KS * NWC
 tab = torch.full((G, _su16__u12_ESC_CAP), -1, dtype=torch.int32, device=dev)
 er, ec, el, es, ei, x7 = esc
 if er.numel():
  rb = er // TPC
  tl = er % TPC
  tp, j = tl // RT, tl % RT
  kp, rem = ec // (NSTL * CH), ec % (NSTL * CH)
  st, cs = rem // CH, rem % CH
  gw = (rb * KS + kp) * NWC + tp * CH + cs
  useq = st * RT + j
  assert int(useq.max()) < (1 << 15) - 1
  cnt = torch.bincount(gw, minlength=G)
  if int(cnt.max()) > _su16__u12_ESC_CAP:
   return None
  order = torch.argsort(gw * (1 << 15) + useq, stable=True)
  gs, us = gw[order], useq[order]
  rank = torch.arange(gs.numel(), device=dev) - torch.searchsorted(gs, gs)
  reg = es[order] * 4 + ei[order] // 2
  half = ei[order] % 2
  ent = (us.long() << 17) | (el[order].long() << 12) | (reg.long() << 8) | (half.long() << 7) | x7[order].long()
  tab[gs, rank] = _su16__u12__i32(ent)
 return wp.contiguous(), tab.contiguous()
def _su16__u12_emulate(wp, tab, base, x, N, K, TPC, RT, CH, IL=0, KS=1):
 m = x.shape[0]
 NB, NSTL, NWC = N // (16 * TPC), K // (64 * CH * KS), TPC // RT * CH
 NCTA = NB * KS
 UB = 1536
 WST = TPC * CH * UB
 w32 = wp.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
 tab64 = tab.to(torch.int64) & 0xFFFFFFFF
 xb = x.view(torch.int16).to(torch.int64) & 0xFFFF
 out = torch.zeros(m, N, dtype=torch.float64)
 base4 = base * 0x01010101
 lanes = torch.arange(32)
 g, t = lanes // 4, lanes % 4
 def bf(bitsv):
  return (bitsv.to(torch.int32) << 16).view(torch.float32).double()
 for b in range(NCTA):
  kp, rb = b % KS, b // KS
  for w in range(NWC):
   tp, cs = w // CH, w % CH
   ents = [int(e) for e in tab64[b * NWC + w] if int(e) != 0xFFFFFFFF]
   for st in range(NSTL):
    for j in range(RT):
     off = ((st * NCTA + b) if IL else (b * NSTL + st)) * WST + (w * RT + j) * UB
     pw = w32[off // 4: off // 4 + 384].view(3, 32, 4)
     A = []
     for s in range(4):
      pl = pw[0] if s < 2 else pw[1]
      L0, L1, Cc = pl[:, 2 * (s % 2)], pl[:, 2 * (s % 2) + 1], pw[2][:, s]
      ha = ((Cc & 0x87878787) + base4) & 0xFFFFFFFF
      hb = ((((Cc >> 4) | (Cc << 28)) & 0x87878787) + base4) & 0xFFFFFFFF
      sel = lambda a_, b_, lo_, hi_: (((a_ >> (8 * lo_)) & 0xFF) | (((b_ >> (8 * lo_)) & 0xFF) << 8) |
       (((a_ >> (8 * hi_)) & 0xFF) << 16) | (((b_ >> (8 * hi_)) & 0xFF) << 24))
      A += [sel(L0, ha, 0, 1), sel(L0, ha, 2, 3), sel(L1, hb, 0, 1), sel(L1, hb, 2, 3)]
     A = torch.stack(A, 0)
     useq = st * RT + j
     for e in ents:
      if e >> 17 == useq:
       ln, reg, half, x7 = (e >> 12) & 31, (e >> 8) & 15, (e >> 7) & 1, e & 0x7F
       A[reg, ln] ^= x7 << (8 + 16 * half)
     rt = rb * TPC + tp * RT + j
     c = kp * NSTL * CH + st * CH + cs
     for s in range(4):
      for q in range(4):
       for h in range(2):
        wv = bf((A[4 * s + q] >> (16 * h)) & 0xFFFF)
        rows = 16 * rt + g + 8 * (q & 1)
        ks = 64 * c + 16 * t + 4 * s + 2 * (q >> 1) + h
        xv = bf(xb[:, ks])
        out.index_add_(1, rows, xv * wv[None, :])
 return out
class _su16__u12_U12Layer:
 def __init__(self, w, TPC, RT, CH, IL=0, KS=1):
  self.N, self.K = w.shape
  self.geo = (TPC, RT, CH, IL, KS)
  units, base, esc = _su16__u12_pack_units(w)
  dec = _su16__u12_units_to_matrix(_su16__u12_decode_units(units, base, esc), self.N, self.K)
  bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
  self.exact = bool(torch.equal(dec, bits))
  del dec, bits
  self.base = base
  self.base4 = base * 0x01010101
  self.n_esc = int(esc[0].numel())
  s = _su16__u12_stream(units, esc, TPC, RT, CH, IL, KS) if self.exact else None
  self.ok = s is not None
  if self.ok:
   self.wp, self.esc = s
  del units
def _su16__u12_run(ext, inst_id, L, x, n):
 out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
 rc = ext.u12_run(inst_id, L.wp, x, out, L.esc, L.base4, 0)
 if rc:
  raise RuntimeError(f"u12 launch failed: {rc}")
 return out
_su16__u12_NS = _types.SimpleNamespace(CPP_SRC=_su16__u12_CPP_SRC, CUDA_SRC=_su16__u12_CUDA_SRC, ESC_CAP=_su16__u12_ESC_CAP, INSTANCES=_su16__u12_INSTANCES, U12Layer=_su16__u12_U12Layer, _EXT=_su16__u12__EXT, _frag=_su16__u12__frag, _i32=_su16__u12__i32, build=_su16__u12_build, choose_base=_su16__u12_choose_base, decode_units=_su16__u12_decode_units, emulate=_su16__u12_emulate, geo_of=_su16__u12_geo_of, pack_units=_su16__u12_pack_units, pad=_su16__u12_pad, run=_su16__u12_run, stream=_su16__u12_stream, units_to_matrix=_su16__u12_units_to_matrix)
def _su16_unit_prepare(weights, routes):
 st = {"r": {}}
 insts = []
 for layer, lo, hi, inst in routes:
  inst = tuple(int(v) for v in inst)
  assert not (len(inst) > 7 and inst[7]), "timing-diagnostic instance"
  if inst not in insts:
   insts.append(inst)
 ext, insts = _su16__u12_NS.build(insts)
 for layer, lo, hi, inst in routes:
  inst = tuple(int(v) for v in inst)
  iid = insts.index(inst)
  w = weights[layer].contiguous()
  L = _su16__u12_NS.U12Layer(w, *_su16__u12_NS.geo_of(inst))
  if not (L.exact and L.ok):
   raise RuntimeError(f"u12 pack exact={L.exact} esc_ok={L.ok}")
  rows = inst[0] * 8
  K = w.shape[1]
  for c0 in range(0, K, rows):
   cc = torch.arange(c0, min(K, c0 + rows), device=w.device)
   x = torch.zeros(cc.numel(), K, dtype=torch.bfloat16, device=w.device)
   x[torch.arange(cc.numel(), device=w.device), cc] = 1.0
   if not torch.equal(_su16__u12_NS.run(ext, iid, L, x, w.shape[0]), w[:, cc].t()):
    raise RuntimeError("u12 identity guard mismatch")
  for m in range(lo, hi + 1):
   st["r"][(layer, m)] = (ext, iid, L, w.shape[0])
 torch.cuda.synchronize()
 return st
def _su16_unit_run(data, st, cfg):
 x = data["x"]
 e = st["r"].get((data["config"]["layer"], x.shape[0]))
 if e is None or data["config"]["n"] != e[3]:
  return None
 if not x.is_contiguous():
  x = x.contiguous()
 return _su16__u12_NS.run(e[0], e[1], e[2], x, data["config"]["n"])
import types as _types
import torch
import triton
from triton.experimental import gluon
import triton.experimental.gluon.language as gl
import os
import sys
import types as _types
import os
import sys
import torch
import types as _types
import hashlib
import os
import torch
import sys
WSX_PEPL = 6
import types as _types
import hashlib
import os
import torch
import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
import types as _types
import hashlib
import os
import torch
_rqs__rq_N_OUT, _rqs__rq_K_DIM = 256, 8192
_rqs__rq_NCH = _rqs__rq_K_DIM // 64
_rqs__rq_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t rq_cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t rq_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t rq_map0(uint32_t a) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ void rq_st_cluster4(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void rq_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void rq_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void rq_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

template <int MT, int RT, int S, int NW>
__global__ void __launch_bounds__(NW * 32) rq_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int m, int sxm) {
  constexpr int KU = 128 / (S * NW);
  constexpr int NV = RT * MT * 32;            // float4 partial slots per CTA (one per lane per (row tile, 8-token tile))
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int rank = (int)rq_cta_rank();
  const int tile0 = (blockIdx.x / S) * RT;   // RT row tiles per CTA share the x fragments
  const int g = lane & 3;
  extern __shared__ __align__(16) unsigned char rq_sm[];
  float4* part = reinterpret_cast<float4*>(rq_sm);          // [NW][NV]
  float4* recv = part + NW * NV;                             // [S][NO] receive slots (this rank owns slots v = slot * S + rank)
  constexpr int NO3 = (RT * MT * 32 + S - 1) / S;
  uint64_t* rbar = reinterpret_cast<uint64_t*>(recv + S * NO3);  // item31-rfast: receive mbarrier (tx = remote partial bytes)
  if (threadIdx.x == 0) {
    const uint32_t b = rq_smem_u32(rbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"((S - 1) * NO3 * 16) : "memory");
  }
  int4 w[KU][RT][8];
  uint32_t xw[KU][MT][8];
#pragma unroll
  for (int k = 0; k < KU; k++) {
    const int c = (rank * NW + warp) * KU + k;
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
      const int4* p = wp + ((size_t)((tile0 + rt) * 128 + c) * 8) * 32 + lane;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(w[k][rt][j].x), "=r"(w[k][rt][j].y), "=r"(w[k][rt][j].z), "=r"(w[k][rt][j].w) : "l"(p + j * 32));
      }
    }
#pragma unroll
    for (int n = 0; n < MT; n++) {
      int tok = n * 8 + (lane >> 2);
      tok = tok < m ? tok : m - 1;
      const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)tok * sxm + c * 64 + g * 16);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint4 v;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(xp + h));
        xw[k][n][4 * h + 0] = v.x; xw[k][n][4 * h + 1] = v.y; xw[k][n][4 * h + 2] = v.z; xw[k][n][4 * h + 3] = v.w;
      }
    }
  }
  rq_arrive_relaxed();                        // phase 1: "this CTA is running" (overlaps the loads)
  float acc[RT][MT][4];
#pragma unroll
  for (int rt = 0; rt < RT; rt++)
#pragma unroll
    for (int n = 0; n < MT; n++) { acc[rt][n][0] = 0.f; acc[rt][n][1] = 0.f; acc[rt][n][2] = 0.f; acc[rt][n][3] = 0.f; }
#pragma unroll
  for (int k = 0; k < KU; k++) {
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
#pragma unroll
      for (int n = 0; n < MT; n++) {
#pragma unroll
        for (int p = 0; p < 2; p++) {
#pragma unroll
          for (int q = 0; q < 4; q++) {
            const int4 a = w[k][rt][p * 4 + q];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(acc[rt][n][0]), "+f"(acc[rt][n][1]), "+f"(acc[rt][n][2]), "+f"(acc[rt][n][3])
                         : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(xw[k][n][2 * q]), "r"(xw[k][n][2 * q + 1]));
          }
        }
      }
    }
  }
#pragma unroll
  for (int rt = 0; rt < RT; rt++)
#pragma unroll
    for (int n = 0; n < MT; n++)
      part[warp * NV + (rt * MT + n) * 32 + lane] = make_float4(acc[rt][n][0], acc[rt][n][1], acc[rt][n][2], acc[rt][n][3]);
  __syncthreads();
  rq_wait_acquire();                          // phase 1 complete: every CTA of the cluster has started
  // distributed reduction: slot v (0..NV-1) is owned by rank v % S; every rank sends each of its NV warp-summed partial
  // slots to the owner's receive area recv[src rank][v / S]; then every owner sums its NV / S slots over the S source
  // ranks in rank order (fixed order -> deterministic) and stores them.
  constexpr int NO = (NV + S - 1) / S;        // slots owned per rank
  for (int v = threadIdx.x; v < NV; v += NW * 32) {
    float4 s = part[v];
#pragma unroll
    for (int k = 1; k < NW; k++) { const float4 t = part[k * NV + v]; s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w; }
    const int owner = v % S, slot = v / S;
    float4* dst = &recv[rank * NO + slot];
    if (owner == rank) *dst = s;
    else {
      uint32_t a = rq_smem_u32(dst), r, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(owner));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(rq_smem_u32(rbar)), "r"(owner));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(r), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rb) : "memory");
    }
  }
  __syncthreads();                            // own-slot (local) stores visible to the summing threads
  // phase 2 (item31-rfast): wait until the S - 1 remote partial blocks have landed (complete_tx), no cluster barrier
  // bounded: lazy %globaltimer deadline, trap after 2 s
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@p bra RQD_%=;\nmov.u64 t0, 0;\nRQR_%=:\nmov.u32 n, 256;\nRQW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@p bra RQD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra RQW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra RQR_%=;\ntrap;\nRQD_%=:\n}\n"
               :: "r"(rq_smem_u32(rbar)) : "memory");
  for (int slot = threadIdx.x; slot < NO; slot += NW * 32) {
    const int v = slot * S + rank;
    if (v >= NV) break;
    float4 s = recv[slot];
#pragma unroll
    for (int r = 1; r < S; r++) { const float4 t = recv[r * NO + slot]; s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w; }
    const int ln = v & 31, n = (v >> 5) % MT, rt = (v >> 5) / MT;
    const int row = (tile0 + rt) * 16 + (ln >> 2);
    const int tok = n * 8 + (ln & 3) * 2;
    if (tok < m) { out[(size_t)tok * 256 + row] = s.x; out[(size_t)tok * 256 + row + 8] = s.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * 256 + row] = s.y; out[(size_t)(tok + 1) * 256 + row + 8] = s.w; }
  }
}

template <int MT, int RT, int S, int NW>
static int rq_launch_t(int64_t w, int64_t x, int64_t out, int m, int sxm, int64_t stream) {
  auto fn = rq_kernel<MT, RT, S, NW>;
  const int bytes = (NW * RT * MT * 32 + S * ((RT * MT * 32 + S - 1) / S)) * 16 + 16;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (S > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 / RT * S); cfg.blockDim = dim3(NW * 32); cfg.dynamicSmemBytes = bytes; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return (int)cudaLaunchKernelEx(&cfg, fn, (const int4*)w, (const __nv_bfloat16*)x, (float*)out, m, sxm);
}

#define RQ_CASE(MT, RT, S, NW) if (mt == MT && rt == RT && s == S && nw == NW) return rq_launch_t<MT, RT, S, NW>(w, x, out, m, sxm, stream);
int rq_launch(int mt, int rt, int s, int nw, int64_t w, int64_t x, int64_t out, int m, int sxm, int64_t stream) {
  @@CASES@@
  return -99;
}
'''
_rqs__rq_CPP_SRC = "#include <stdint.h>\nint rq_launch(int mt, int rt, int s, int nw, int64_t w, int64_t x, int64_t out, int m, int sxm, int64_t stream);\n"
_rqs__rq_CFGS = [(1, 16, 8), (1, 16, 4), (1, 8, 8), (1, 8, 16), (2, 8, 16), (1, 4, 8)]
_rqs__rq_MTS = (1, 2, 4)
_rqs__rq_ONLY = ((1, 2, 8, 16), (2, 1, 8, 8), (4, 1, 16, 4), (5, 1, 16, 4))
_rqs__rq_EXTRA = ((5, 1, 16, 4),)
_rqs__rq__EXT = None
def _rqs__rq__cases(cfgs=None, mts=None):
 return "\n  ".join(f"RQ_CASE({mt}, {rt}, {s}, {nw})" for mt, rt, s, nw in _rqs__rq_ONLY)
def _rqs__rq_ext(verbose=False):
 global _rqs__rq__EXT
 if _rqs__rq__EXT is None:
  from torch.utils.cpp_extension import load_inline
  src = _rqs__rq_CUDA_SRC.replace("@@CASES@@", _rqs__rq__cases())
  cap = torch.cuda.get_device_capability()
  arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] >= 9 else "")
  name = "item4_rqs_" + hashlib.sha256((src + arch).encode()).hexdigest()[:12]
  _rqs__rq__EXT = load_inline(name, _rqs__rq_CPP_SRC, cuda_sources=src, functions=["rq_launch"],
   extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
   verbose=verbose)
 return _rqs__rq__EXT
def _rqs__rq_pack(w32):
 w32 = w32.contiguous().float()
 hi = w32.to(torch.bfloat16)
 lo = (w32 - hi.float()).to(torch.bfloat16)
 planes = []
 for pl in (hi, lo):
  v = pl.view(16, 16, _rqs__rq_NCH, 4, 4, 4)
  v = v.view(16, 2, 8, _rqs__rq_NCH, 4, 4, 2, 2)
  v = v.permute(0, 3, 5, 2, 4, 6, 1, 7)
  planes.append(v)
 p = torch.stack(planes, dim=2)
 p = p.contiguous().view(16, _rqs__rq_NCH, 8, 32, 8)
 return p.view(torch.int32).contiguous().view(-1, 4)
def _rqs__rq_twin(wp, x, m):
 wb = wp.contiguous().view(torch.bfloat16).view(16, _rqs__rq_NCH, 2, 4, 32, 8).float().double()
 xr = torch.zeros((32 * ((m + 7) // 8) if m > 0 else 8, _rqs__rq_K_DIM), dtype=torch.float64)
 xr[:m] = x[:m].double()
 xr[m:] = x[m - 1].double()
 MT = (m + 7) // 8
 out = torch.zeros((MT * 8, 256), dtype=torch.float64)
 lanes = torch.arange(32)
 r, g = lanes // 4, lanes % 4
 for q in range(4):
  for p in range(2):
   a = wb[:, :, p, q]
   A = torch.zeros((16, _rqs__rq_NCH, 16, 16), dtype=torch.float64)
   for e1 in range(2):
    A[:, :, r, g * 2 + e1] = a[:, :, lanes, 0 + e1]
    A[:, :, r + 8, g * 2 + e1] = a[:, :, lanes, 2 + e1]
    A[:, :, r, 8 + g * 2 + e1] = a[:, :, lanes, 4 + e1]
    A[:, :, r + 8, 8 + g * 2 + e1] = a[:, :, lanes, 6 + e1]
   B = torch.zeros((_rqs__rq_NCH, 16, MT * 8), dtype=torch.float64)
   cs = torch.arange(_rqs__rq_NCH)
   for gg in range(4):
    for e1 in range(2):
     B[:, gg * 2 + e1, :] = xr[:MT * 8, cs * 64 + gg * 16 + 4 * q + e1].T
     B[:, 8 + gg * 2 + e1, :] = xr[:MT * 8, cs * 64 + gg * 16 + 4 * q + 2 + e1].T
   C = torch.einsum("tcrk,ckn->tnr", A, B)
   out += C.permute(1, 0, 2).reshape(MT * 8, 256)
 return out[:m].float()
def _rqs__rq_pick(m):
 mt = 1 if m <= 8 else 2 if m <= 16 else 4
 return (mt,) + _rqs__rq_CFG_BY_MT[mt]
_rqs__rq_CFG_BY_MT = {1: (1, 16, 8), 2: (1, 16, 8), 4: (2, 16, 8)}
def _rqs__rq_prepare(weights):
 w = weights["router"]
 st = {"wp": _rqs__rq_pack(w), "dev": w.device}
 if w.is_cuda:
  _rqs__rq_ext()
 return st
def _rqs__rq_run(x, st, cfg):
 mt, rt, s, nw = cfg
 m = x.shape[0]
 assert x.dtype == torch.bfloat16 and x.shape[1] == _rqs__rq_K_DIM and x.stride(1) == 1 and 1 <= m <= 8 * mt
 if not x.is_cuda:
  return _rqs__rq_twin(st["wp"], x, m)
 out = torch.empty((m, _rqs__rq_N_OUT), dtype=torch.float32, device=x.device)
 rc = _rqs__rq_ext().rq_launch(mt, rt, s, nw, st["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), m, x.stride(0),
  torch.cuda.current_stream().cuda_stream)
 if rc:
  raise RuntimeError(f"rq launch failed rc={rc} cfg={cfg}")
 return out
def _rqs__rq_kernel_fn(data, state):
 x = data["x"]
 return _rqs__rq_run(x, state, _rqs__rq_pick(x.shape[0]))
_rqs__rq_NS = _types.SimpleNamespace(CFGS=_rqs__rq_CFGS, CFG_BY_MT=_rqs__rq_CFG_BY_MT, CPP_SRC=_rqs__rq_CPP_SRC, CUDA_SRC=_rqs__rq_CUDA_SRC, K_DIM=_rqs__rq_K_DIM, MTS=_rqs__rq_MTS, NCH=_rqs__rq_NCH, N_OUT=_rqs__rq_N_OUT, _EXT=_rqs__rq__EXT, _cases=_rqs__rq__cases, ext=_rqs__rq_ext, kernel_fn=_rqs__rq_kernel_fn, pack=_rqs__rq_pack, pick=_rqs__rq_pick, prepare=_rqs__rq_prepare, run=_rqs__rq_run, twin=_rqs__rq_twin)
def _rqs_unit_prepare(weights, routes):
 w = weights["router"]
 st = {"rq": _rqs__rq_NS.prepare(weights), "cfg": {}, "dropped": {}}
 if not w.is_cuda:
  return st
 for layer, lo, hi, cfg in routes:
  assert layer == "router"
  for m in range(lo, hi + 1):
   mt = 1 if m <= 8 else 2 if m <= 16 else 4
   c = tuple(int(v) for v in cfg) if len(cfg) == 4 else (mt,) + tuple(int(v) for v in cfg)
   if not 1 <= m <= 8 * c[0]:
    st["dropped"][m] = "m > 8 MT"
    continue
   ok = True
   for sd in (11, 12):
    g = torch.Generator(device=w.device).manual_seed(sd + m)
    x = torch.randn(m, w.shape[1], generator=g, device=w.device).to(torch.bfloat16)
    ref = x.double() @ w.double().t()
    try:
     out = _rqs__rq_NS.run(x, st["rq"], c).double()
     torch.cuda.synchronize()
    except Exception as e:
     ok, err = False, f"{type(e).__name__}: {e}"[:200]
     break
    err = float((out - ref).norm() / ref.norm())
    ok = ok and err <= 1e-5 and bool(torch.isfinite(out).all())
   if ok:
    st["cfg"][m] = c
   else:
    st["dropped"][m] = err
 torch.cuda.synchronize()
 return st
def _rqs_unit_run(data, st, cfg):
 x = data["x"]
 c = st["cfg"].get(x.shape[0]) if data["config"]["layer"] == "router" else None
 if c is None:
  return None
 if not x.is_contiguous():
  x = x.contiguous()
 return _rqs__rq_NS.run(x, st["rq"], c)
_C6_ROUTES = [('_su16_', 'unpooler', 17, 17, [3, 4, 2, 4, 4, 0, 3, 0, 1]), ('_rqs_', 'router', 4, 8, [1, 2, 8, 16]), ('_rqs_', 'router', 9, 16, [2, 1, 8, 8]), ('_rqs_', 'router', 17, 32, [4, 1, 16, 4]), ('_rqs_', 'router', 33, 40, [5, 1, 16, 4])]
_C6_PREP = {'_rqs_': _rqs_unit_prepare, '_su16_': _su16_unit_prepare}
_C6_RUN = {'_rqs_': _rqs_unit_run, '_su16_': _su16_unit_run}
_C6_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
def _c6_route(layer, m):
 for pre, ly, lo, hi, cfg in _C6_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C6_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C6_PREP.items():
  mine = [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C6_ROUTES if p == pre]
  try:
   st["units"][pre] = prep(weights, mine)
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 layer, m = data["config"]["layer"], data["x"].shape[0]
 for pre, ly, lo, hi, cfg in _C6_ROUTES:
  if ly == layer and lo <= m <= hi and pre in state["units"]:
   out = _C6_RUN[pre](data, state["units"][pre], cfg)
   if out is not None:
    return out
 return _C6_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c6_route(layer, m)
 return ("C6:" + r[0]) if r is not None else str(_C6_BASE_ROUTE(layer, m))
_C6_BASE_GEMM = gemm
def gemm(state, layer, x, n=None):
 if "units" not in state:
  return _C6_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C6_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
_C6T5_BASE_PREPARE = prepare
_C6T5_BASE_KERNEL = kernel_fn
_C6T5_BASE_ROUTE = route
import hashlib
import os
import torch
_segz_STRICT_IDENTITY = """
NO PLACEHOLDER VALUE IN ANY ACCUMULATOR. Routes (m = 1): pooler, qkv_gate, unpooler, o = S12z (segk, SP bit 6; o: shared-nibble mask variant SP bit 7, one-warp row pairs VPC 4).
  14-binade window [B+2, B+15] (B even). In-window weights: the A operands fed to mma.sync ARE the original bf16 bits
  (LEAF3/q1 hi-byte LOP3 + one IADD rebias 112+c -> B+c). Escapes (exponent outside the window, ~0.055%: zeros,
  denormals, inf/NaN, tiny such as 2^-60 / min-normal / subnormal, huge) carry the all-zero code and decode to EXACTLY
  +0.0 (per-byte mask from the code bits: prmt sign-replicate of (c3c2c1 + 0x7F)), so the tensor core adds exactly 0
  for them; their contribution x[k]*w_orig[n,k] (ORIGINAL bf16 bits from a per-CTA side list, exact FP32 product,
  FP32 denormals preserved) is reduced separately and added last in a fixed order:
      out[n] = sum_{k not esc} x[k]*w[n,k]  (+ exact 0s)  +  sum_{k esc} x[k]*w_orig[n,k]
  = stock's sum up to FP32 summation order; no x*P term exists. Output scale 1; deterministic.
  prepare() guards (any failure -> this layer runs GENERIC STOCK cuBLAS (F.linear), never the base's m=1 route):
  CPU inverse (decode == original bits, +0 at escapes), S2 identity over all K columns bit-exact, one-hot
  x = +-BF16max at 128 columns vs the FP64 reference, spike pairs (x = +-BF16max at up to 64 escape columns + x = 1 at
  the next column) bit-exact on the escape rows vs the FP32 sum of the two exact products.
"""
_segz_M32 = (1 << 32) - 1
def _segz__i32(t):
 t = t.to(torch.int64) & _segz_M32
 return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).contiguous()
def _segz__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
def _segz_choose_window(e, width, lo_off):
 hist = torch.bincount(e.flatten(), minlength=256).cpu().to(torch.int64)
 cs = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(hist, 0)])
 best, bv = 0, -1
 for B in range(0, 256):
  lo, hi = B + lo_off, B + lo_off + width - 1
  if hi > 254 or lo < 1:
   continue
  v = int(cs[hi + 1] - cs[lo])
  if v > bv:
   best, bv = B, v
 return best
def _segz__lane_maps(dev):
 r = torch.arange(16, device=dev).view(16, 1).expand(16, 64)
 kk = torch.arange(64, device=dev).view(1, 64).expand(16, 64)
 g, hr = r % 8, r // 8
 t, j, q = kk // 16, (kk % 16) // 4, kk % 4
 reg = (q // 2) * 2 + hr
 p = reg * 2 + (q % 2)
 return g * 4 + t, j, p
def _segz__scatter(field, lane, j, p):
 T, U = field.shape[:2]
 d = torch.zeros(T, U, 32, 4, 8, dtype=torch.int64, device=field.device)
 d[:, :, lane, j, p] = field
 return d
def _segz__pack4(b):
 return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
def _segz__rotl(v, n):
 n %= 32
 return ((v << n) | (v >> (32 - n))) & _segz_M32 if n else v
def _segz__rotr(v, n):
 return _segz__rotl(v, 32 - n)
def _segz_encode_blocks(w, fmt, SEG=8, esc_lo=False, cmin=1):
 assert w.dtype == torch.bfloat16 and w.dim() == 2 and SEG in (8, 16)
 N, K = w.shape
 assert (N * SEG) % 16 == 0 and K % (64 * SEG) == 0
 dev = w.device
 V = w.reshape(N * SEG, K // SEG)
 T, U = N * SEG // 16, K // SEG // 64
 b = _segz__bits(V)
 s, e, m = (b >> 15) & 1, (b >> 7) & 0xFF, b & 0x7F
 if fmt == 12:
  B = _segz_choose_window(e, 16 - cmin, cmin)
  c = e - B
  ok = (c >= cmin) & (c <= 15)
  bias, ph = 112, 2.0 ** -15
 else:
  B = _segz_choose_window(e, 8, 0)
  c = e - B
  ok = (c >= 0) & (c <= 7)
  bias, ph = 120, 2.0 ** -7
 z = torch.zeros_like(c)
 lo_orig = ((e & 1) << 7) | m
 c, s, m = torch.where(ok, c, z), torch.where(ok, s, z), torch.where(ok, m, z)
 low = ((c & 1) << 7) | m
 if esc_lo:
  low = torch.where(ok, low, lo_orig)
 def blk(t):
  return t.view(T, 16, U, 64).permute(0, 2, 1, 3)
 lane, j, p = _segz__lane_maps(dev)
 lowd = _segz__scatter(blk(low), lane, j, p)
 L0 = _segz__pack4(lowd[..., 0:4])
 L1 = _segz__pack4(lowd[..., 4:8])
 Lw = torch.stack([L0, L1], -1).reshape(T, U, 32, 8)
 if fmt == 12:
  hi4 = blk((s << 3) | (c >> 1))
  hid = _segz__scatter(hi4, lane, j, p)
  sa, ca = hid[..., 0:4] >> 3, hid[..., 0:4] & 7
  sb, cb = hid[..., 4:8] >> 3, hid[..., 4:8] & 7
  cbr = torch.roll(cb, shifts=-1, dims=-1)
  Cw = _segz__pack4((sa << 7) | ca | (sb << 3) | (cbr << 4))
  words = torch.cat([Lw, Cw], -1)
 else:
  sd = _segz__scatter(blk(s), lane, j, p)
  c2d = _segz__scatter(blk((c >> 2) & 1), lane, j, p)
  c1d = _segz__scatter(blk((c >> 1) & 1), lane, j, p)
  sa, c2a, c1a = sd[..., 0:4], c2d[..., 0:4], c1d[..., 0:4]
  sb, c2b, c1b = sd[..., 4:8], c2d[..., 4:8], c1d[..., 4:8]
  c2bn = torch.roll(c2b, shifts=-1, dims=-1)
  c1bn = torch.roll(c1b, shifts=-1, dims=-1)
  Hs = _segz__pack4((sa << 7) | (c2a << 1) | c1a | (sb << 4) | (c2bn << 6) | (c1bn << 5))
  X3 = Hs[..., 3]
  sp = lambda v, b0: _segz__pack4(torch.stack([(v >> (8 * i + b0)) & 3 for i in range(4)], -1))
  H0 = Hs[..., 0] | (sp(X3, 0) << 2)
  H1 = Hs[..., 1] | (sp(X3, 4) << 2)
  H2 = Hs[..., 2] | (sp(X3, 6) << 2)
  words = torch.cat([Lw, torch.stack([H0, H1, H2], -1)], -1)
 okw = ok.view(N, K)
 rows, cols = torch.nonzero(~okw, as_tuple=True)
 wv = w[rows, cols].float().double()
 wpre = wv * (2.0 ** (bias - B))
 wpre_bf = wpre.float().to(torch.bfloat16)
 exact = bool(torch.isfinite(wpre).all()) and bool(torch.equal(wpre_bf.double(), wpre)) and \
  bool(torch.equal((wpre_bf.double() * 2.0 ** (B - bias)).float().to(torch.bfloat16).view(torch.int16),
  w[rows, cols].view(torch.int16)))
 return {"words": words, "B": B, "bias": bias, "scale": 2.0 ** (B - bias), "ph": ph, "N": N, "K": K, "fmt": fmt,
  "esc_r": rows, "esc_k": cols, "esc_wpre": wpre_bf, "esc_exact": exact, "T": T, "U": U, "SEG": SEG}
def _segz_decode_words(words, fmt):
 v = words & _segz_M32
 L0 = v[..., 0:8:2]
 L1 = v[..., 1:8:2]
 if fmt == 12:
  C = v[..., 8:12]
  ha = (C & 0x87878787) | 0x38383838
  hb = (_segz__rotl(C, 4) & 0x87878787) | 0x38383838
 else:
  H0, H1, H2 = v[..., 8], v[..., 9], v[..., 10]
  X3 = (_segz__rotr(H0, 2) & 0x03030303) | (_segz__rotl(H1, 2) & 0x30303030) | (_segz__rotl(H2, 4) & 0xC0C0C0C0)
  Hs = torch.stack([H0, H1, H2, X3], -1)
  ha = (Hs & 0x83838383) | 0x3C3C3C3C
  hb = (_segz__rotl(Hs, 3) & 0x83838383) | 0x3C3C3C3C
 def by(x, i):
  return (x >> (8 * i)) & 0xFF
 def p5140(a, b):
  return by(a, 0) | (by(b, 0) << 8) | (by(a, 1) << 16) | (by(b, 1) << 24)
 def p7362(a, b):
  return by(a, 2) | (by(b, 2) << 8) | (by(a, 3) << 16) | (by(b, 3) << 24)
 a = torch.stack([p5140(L0, ha), p7362(L0, ha), p5140(L1, hb), p7362(L1, hb)], -1)
 return torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
def _segz_check_lossless(enc, w):
 if not enc["esc_exact"]:
  return False
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 hb = _segz_decode_words(enc["words"], enc["fmt"])
 lane, j, p = _segz__lane_maps(hb.device)
 pre = hb[:, :, lane, j, p // 2, p % 2]
 pre = pre.permute(0, 2, 1, 3).reshape(N, K)
 s, e, m = (pre >> 15) & 1, (pre >> 7) & 0xFF, pre & 0x7F
 tb = (s << 15) | ((e - enc["bias"] + enc["B"]) << 7) | m
 want = _segz__bits(w)
 okm = torch.ones_like(want, dtype=torch.bool)
 okm[enc["esc_r"], enc["esc_k"]] = False
 if not torch.equal(tb[okm], want[okm]):
  return False
 phb = 0x3800 if enc["fmt"] == 12 else 0x3C00
 if enc["esc_r"].numel() and not bool((pre[enc["esc_r"], enc["esc_k"]] == phb).all()):
  return False
 return True
def _segz_row_escape_counts(w, fmt):
 e = (_segz__bits(w) >> 7) & 0xFF
 if fmt == 12:
  B = _segz_choose_window(e, 15, 1)
  c = e - B
  ok = (c >= 1) & (c <= 15)
 else:
  B = _segz_choose_window(e, 8, 0)
  c = e - B
  ok = (c >= 0) & (c <= 7)
 return (~ok).sum(1)
def _segz_cta_layout(enc, NPAIR, NWARP):
 words, T, U, fmt = enc["words"], enc["T"], enc["U"], enc["fmt"]
 WPU = 12 if fmt == 12 else 11
 assert T % NPAIR == 0 and U % NWARP == 0
 UW = U // NWARP
 NCTA = T // NPAIR
 WPL = NPAIR * UW * WPU
 assert WPL % 2 == 0
 v = words.view(NCTA, NPAIR, NWARP, UW, 32, WPU).permute(0, 2, 4, 1, 3, 5).reshape(NCTA, NWARP, 32, WPL)
 NS = WPL // 4
 full = v[..., :NS * 4].reshape(NCTA, NWARP, 32, NS, 4).permute(0, 1, 3, 2, 4)
 parts = [full.reshape(NCTA, NWARP, -1)]
 if WPL % 4:
  parts.append(v[..., NS * 4:].reshape(NCTA, NWARP, -1))
 flat = torch.cat(parts, -1).reshape(-1)
 return _segz__i32(flat), {"NCTA": NCTA, "WPL": WPL, "NS": NS, "TAIL": WPL % 4, "UW": UW}
def _segz_esc_table(enc, NPAIR, ecap_mult=32, phb=None):
 N, K = enc["N"], enc["K"]
 rows_per = (16 // enc.get("SEG", 8)) * NPAIR
 NCTA = N // rows_per
 assert K <= 8192 and rows_per <= 8
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 cta = r // rows_per
 cnt = torch.bincount(cta, minlength=NCTA) if r.numel() else torch.zeros(NCTA, dtype=torch.int64, device=r.device)
 mx = int(cnt.max()) if r.numel() else 0
 ECAP = max(ecap_mult, (mx + ecap_mult - 1) // ecap_mult * ecap_mult)
 if phb is None:
  phb = 0x3800 if enc["fmt"] == 12 else 0x3C00
 tab = torch.full((NCTA, ECAP), phb << 16, dtype=torch.int64, device=r.device)
 if r.numel():
  order = torch.argsort(cta * (1 << 40) + (r % rows_per) * (1 << 20) + k)
  cta_s, r_s, k_s = cta[order], r[order], k[order]
  wb = (enc["esc_wpre"].view(torch.int16).to(torch.int64) & 0xFFFF)[order]
  start = torch.cumsum(cnt, 0) - cnt
  pos = torch.arange(r_s.numel(), device=r.device) - start[cta_s]
  tab[cta_s, pos] = (wb << 16) | ((r_s % rows_per) << 13) | k_s
 return _segz__i32(tab.reshape(-1)), ECAP, cnt
def _segz_emulate(enc, x, NPAIR):
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 hb = _segz_decode_words(enc["words"], enc["fmt"])
 lane, j, p = _segz__lane_maps(hb.device)
 pre = hb[:, :, lane, j, p // 2, p % 2].permute(0, 2, 1, 3).reshape(N, K)
 pre = torch.where(pre >= 2 ** 15, pre - 2 ** 16, pre).to(torch.int16).view(torch.bfloat16).double()
 acc = pre @ x.double()
 if enc["esc_r"].numel():
  corr = x.double()[enc["esc_k"]] * (enc["esc_wpre"].double() - enc["ph"])
  acc.index_add_(0, enc["esc_r"], corr)
 return acc * enc["scale"]
def _segz_cta_layout_planes(encs, NWARP):
 vs = []
 for enc in encs:
  words, T, U, fmt = enc["words"], enc["T"], enc["U"], enc["fmt"]
  WPU = 12 if fmt == 12 else 11
  UW = U // NWARP
  vs.append(words.view(T, NWARP, UW, 32, WPU).permute(0, 1, 3, 2, 4).reshape(T, NWARP, 32, UW * WPU))
 v = torch.cat(vs, -1)
 NCTA, _, _, WPL = v.shape
 NS = WPL // 4
 full = v[..., :NS * 4].reshape(NCTA, NWARP, 32, NS, 4).permute(0, 1, 3, 2, 4)
 parts = [full.reshape(NCTA, NWARP, -1)]
 if WPL % 4:
  parts.append(v[..., NS * 4:].reshape(NCTA, NWARP, -1))
 return _segz__i32(torch.cat(parts, -1).reshape(-1)), {"NCTA": NCTA, "WPL": WPL}
def _segz_esc_table_planes(encs, ecap_mult=8):
 tabs = []
 for p, enc in enumerate(encs):
  tab, E, cnt = _segz_esc_table(enc, 1, ecap_mult)
  NCTA = enc["N"] // 2
  t = tab.view(NCTA, E).to(torch.int64) & _segz_M32
  tabs.append(t | ((2 * p) << 13))
 t = torch.cat(tabs, 1)
 return _segz__i32(t.reshape(-1)), t.shape[1]
def _segz_choose_window_even(e, width=15, lo_off=1, bias=112):
 hist = torch.bincount(e.flatten(), minlength=256).cpu().to(torch.int64)
 cs = torch.cat([torch.zeros(1, dtype=torch.int64), torch.cumsum(hist, 0)])
 best, bv = None, -1
 for B in range(0, 256):
  lo, hi = B + lo_off, B + lo_off + width - 1
  if hi > 254 or lo < 1 or (B - bias) % 2:
   continue
  v = int(cs[hi + 1] - cs[lo])
  if v > bv:
   best, bv = B, v
 return best
def _segz_encode_c12(w, esc_lo=False, SEG=8):
 assert w.dtype == torch.bfloat16 and w.dim() == 2
 e = (_segz__bits(w) >> 7) & 0xFF
 B = _segz_choose_window_even(e)
 enc = _segz_encode_blocks_B(w, 12, B, esc_lo, SEG)
 d2 = (B - 112) // 2
 enc["dh"] = int(((d2 * 0x01010101) + 2 ** 31) % 2 ** 32 - 2 ** 31)
 return enc
def _segz_encode_blocks_B(w, fmt, Bfix, esc_lo=False, SEG=8):
 global _segz_choose_window
 keep = _segz_choose_window
 try:
  _segz_choose_window = lambda e, width, lo_off: Bfix
  return _segz_encode_blocks(w, fmt, SEG, esc_lo=esc_lo)
 finally:
  _segz_choose_window = keep
def _segz_decode_true(words, dh):
 v = words & _segz_M32
 L0, L1, C = v[..., 0:8:2], v[..., 1:8:2], v[..., 8:12]
 D = dh & _segz_M32
 ha = (((C & 0x87878787) | 0x38383838) + D) & _segz_M32
 hb = (((_segz__rotl(C, 4) & 0x87878787) | 0x38383838) + D) & _segz_M32
 def by(x, i):
  return (x >> (8 * i)) & 0xFF
 a = torch.stack([by(L0, 0) | (by(ha, 0) << 8) | (by(L0, 1) << 16) | (by(ha, 1) << 24),
  by(L0, 2) | (by(ha, 2) << 8) | (by(L0, 3) << 16) | (by(ha, 3) << 24),
  by(L1, 0) | (by(hb, 0) << 8) | (by(L1, 1) << 16) | (by(hb, 1) << 24),
  by(L1, 2) | (by(hb, 2) << 8) | (by(L1, 3) << 16) | (by(hb, 3) << 24)], -1)
 return torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
def _segz_patch_table(enc, w, NPAIR, NWARP, capw_mult=4):
 N, K, U = enc["N"], enc["K"], enc["U"]
 KS = K // 8
 UW = U // NWARP
 NCTA = N // (2 * NPAIR)
 n, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = w.device
 if n.numel() == 0:
  return torch.zeros(NCTA * NWARP * capw_mult, dtype=torch.int32, device=dev), capw_mult
 lane_m, j_m, p_m = _segz__lane_maps(dev)
 vrow, col = n * 8 + k // KS, k % KS
 T, r = vrow // 16, vrow % 16
 u, kk = col // 64, col % 64
 lane, j, p = lane_m[r, kk], j_m[r, kk], p_m[r, kk]
 cta, pair = T // NPAIR, T % NPAIR
 warp, ui = u // UW, u % UW
 step = (pair * UW + ui) * 4 + j
 orig = _segz__bits(w)[n, k]
 ent = (orig << 16) | (lane << 11) | (1 << 10) | ((p // 2) << 8) | ((p % 2) << 7) | step
 gw = cta * NWARP + warp
 cnt = torch.bincount(gw, minlength=NCTA * NWARP)
 mx = int(cnt.max())
 CAPW = max(capw_mult, (mx + capw_mult - 1) // capw_mult * capw_mult)
 if CAPW > 32 or int(step.max()) > 31:
  raise RuntimeError(f"S12c patch capacity {mx} / steps")
 order = torch.argsort(gw * (1 << 20) + torch.arange(gw.numel(), device=dev))
 gs, es = gw[order], ent[order]
 start = torch.cumsum(cnt, 0) - cnt
 pos = torch.arange(gs.numel(), device=dev) - start[gs]
 tab = torch.zeros(NCTA * NWARP, CAPW, dtype=torch.int64, device=dev)
 tab[gs, pos] = es
 return _segz__i32(tab.reshape(-1)), CAPW
def _segz_check_compliant(enc, w, tab, NPAIR, NWARP, CAPW):
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 KS, UW = K // 8, U // NWARP
 hb = _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(hb.device)
 t = (tab.to(torch.int64) & _segz_M32).view(N // (2 * NPAIR), NWARP, CAPW)
 valid = ((t >> 10) & 1) == 1
 if valid.any():
  cta = torch.arange(t.shape[0], device=t.device).view(-1, 1, 1).expand_as(t)[valid]
  warp = torch.arange(NWARP, device=t.device).view(1, -1, 1).expand_as(t)[valid]
  e = t[valid]
  step, half, reg, lane, orig = e & 127, (e >> 7) & 1, (e >> 8) & 3, (e >> 11) & 31, (e >> 16) & 0xFFFF
  pair, rem = step // (UW * 4), step % (UW * 4)
  ui, j = rem // 4, rem % 4
  hb[cta * NPAIR + pair, warp * UW + ui, lane, j, reg, half] = orig
 pre = hb[:, :, lane_m, j_m, p_m // 2, p_m % 2].permute(0, 2, 1, 3).reshape(N, K)
 return bool(torch.equal(pre, _segz__bits(w)))
def _segz_encode_x11(w, esc_lo=False, SEG=8):
 e = (_segz__bits(w) >> 7) & 0xFF
 B = _segz_choose_window_even(e, 8, 0, 120)
 global _segz_choose_window
 keep = _segz_choose_window
 try:
  _segz_choose_window = lambda e_, width, lo_off: B
  enc = _segz_encode_blocks(w, 11, SEG, esc_lo=esc_lo)
 finally:
  _segz_choose_window = keep
 d2 = (B - 120) // 2
 enc["dh"] = int(((d2 * 0x01010101) + 2 ** 31) % 2 ** 32 - 2 ** 31)
 return enc
def _segz_decode_true11(words, dh):
 v = words & _segz_M32
 L0, L1 = v[..., 0:8:2], v[..., 1:8:2]
 H0, H1, H2 = v[..., 8], v[..., 9], v[..., 10]
 X3 = (_segz__rotr(H0, 2) & 0x03030303) | (_segz__rotl(H1, 2) & 0x30303030) | (_segz__rotl(H2, 4) & 0xC0C0C0C0)
 Hs = torch.stack([H0, H1, H2, X3], -1)
 D = dh & _segz_M32
 ha = (((Hs & 0x83838383) | 0x3C3C3C3C) + D) & _segz_M32
 hb = (((_segz__rotl(Hs, 3) & 0x83838383) | 0x3C3C3C3C) + D) & _segz_M32
 def by(x, i):
  return (x >> (8 * i)) & 0xFF
 a = torch.stack([by(L0, 0) | (by(ha, 0) << 8) | (by(L0, 1) << 16) | (by(ha, 1) << 24),
  by(L0, 2) | (by(ha, 2) << 8) | (by(L0, 3) << 16) | (by(ha, 3) << 24),
  by(L1, 0) | (by(hb, 0) << 8) | (by(L1, 1) << 16) | (by(hb, 1) << 24),
  by(L1, 2) | (by(hb, 2) << 8) | (by(L1, 3) << 16) | (by(hb, 3) << 24)], -1)
 return torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
def _segz_xmask_table(enc, w, NPAIR, NWARP, ecap_mult=8):
 N, K, U = enc["N"], enc["K"], enc["U"]
 KS = K // 8
 UW = U // NWARP
 NCTA = N // (2 * NPAIR)
 dev = w.device
 n, k = enc["esc_r"].long(), enc["esc_k"].long()
 if n.numel() == 0:
  return torch.zeros(NCTA * ecap_mult, dtype=torch.int32, device=dev), ecap_mult
 hb = _segz_decode_true11(enc["words"], enc["dh"]) if enc["fmt"] == 11 else _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(dev)
 vrow, col = n * 8 + k // KS, k % KS
 T, r = vrow // 16, vrow % 16
 u, kk = col // 64, col % 64
 lane, j, p = lane_m[r, kk], j_m[r, kk], p_m[r, kk]
 cta, pair = T // NPAIR, T % NPAIR
 warp, ui = u // UW, u % UW
 step = (pair * UW + ui) * 4 + j
 dec = hb[T, u, lane, j, p // 2, p % 2]
 M16 = dec ^ _segz__bits(w)[n, k]
 if int(step.max()) > 31 or NWARP > 8:
  raise RuntimeError("S11x mask entry field overflow")
 ent = (M16 << 16) | (warp << 13) | (step << 8) | (lane << 3) | ((p // 2) << 1) | (p % 2)
 cnt = torch.bincount(cta, minlength=NCTA)
 ECAP = max(ecap_mult, (int(cnt.max()) + ecap_mult - 1) // ecap_mult * ecap_mult)
 order = torch.argsort(cta * (1 << 24) + torch.arange(cta.numel(), device=dev))
 cs, es = cta[order], ent[order]
 start = torch.cumsum(cnt, 0) - cnt
 pos = torch.arange(cs.numel(), device=dev) - start[cs]
 tab = torch.zeros(NCTA, ECAP, dtype=torch.int64, device=dev)
 tab[cs, pos] = es
 return _segz__i32(tab.reshape(-1)), ECAP
def _segz_check_compliant_x(enc, w, tab, NPAIR, NWARP, ECAP):
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 UW = U // NWARP
 hb = _segz_decode_true11(enc["words"], enc["dh"]) if enc["fmt"] == 11 else _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(hb.device)
 t = (tab.to(torch.int64) & _segz_M32).view(N // (2 * NPAIR), ECAP)
 nz = t != 0
 if nz.any():
  cta = torch.arange(t.shape[0], device=t.device).view(-1, 1).expand_as(t)[nz]
  e = t[nz]
  half, reg, lane, step, warp, m = e & 1, (e >> 1) & 3, (e >> 3) & 31, (e >> 8) & 31, (e >> 13) & 7, (e >> 16) & 0xFFFF
  pair, rem = step // (UW * 4), step % (UW * 4)
  ui, j = rem // 4, rem % 4
  idx = (cta * NPAIR + pair, warp * UW + ui, lane, j, reg, half)
  hb[idx] = hb[idx] ^ m
 pre = hb[:, :, lane_m, j_m, p_m // 2, p_m % 2].permute(0, 2, 1, 3).reshape(N, K)
 return bool(torch.equal(pre, _segz__bits(w)))
def _segz_true_placeholder(enc):
 base = 0x38 if enc["fmt"] == 12 else 0x3C
 d2 = (enc["B"] - (112 if enc["fmt"] == 12 else 120)) // 2
 phb = (base + d2) << 8
 val = torch.tensor([phb], dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float().item()
 return phb, val
def _segz_ymask_table(enc, w, NPAIR, NWARP, ecap_mult=8):
 N, K, U = enc["N"], enc["K"], enc["U"]
 KS = K // 8
 UW = U // NWARP
 NCTA = N // (2 * NPAIR)
 dev = w.device
 n, k = enc["esc_r"].long(), enc["esc_k"].long()
 if n.numel() == 0:
  return torch.zeros(NCTA * ecap_mult, dtype=torch.int32, device=dev), ecap_mult
 hb = _segz_decode_true11(enc["words"], enc["dh"]) if enc["fmt"] == 11 else _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(dev)
 vrow, col = n * 8 + k // KS, k % KS
 T, r = vrow // 16, vrow % 16
 u, kk = col // 64, col % 64
 lane, j, p = lane_m[r, kk], j_m[r, kk], p_m[r, kk]
 cta, pair = T // NPAIR, T % NPAIR
 warp, ui = u // UW, u % UW
 step = (pair * UW + ui) * 4 + j
 dec = hb[T, u, lane, j, p // 2, p % 2]
 orig = _segz__bits(w)[n, k]
 if not bool(((dec & 0xFF) == (orig & 0xFF)).all()):
  raise RuntimeError("S11y: escape low byte not in place (encode with esc_lo=True)")
 if int(step.max()) > 31 or NWARP > 8:
  raise RuntimeError("S11y mask entry field overflow")
 M8 = (dec >> 8) ^ (orig >> 8)
 ent = (M8 << 16) | (warp << 13) | (step << 8) | (lane << 3) | p
 cnt = torch.bincount(cta, minlength=NCTA)
 ECAP = max(ecap_mult, (int(cnt.max()) + ecap_mult - 1) // ecap_mult * ecap_mult)
 order = torch.argsort(cta * (1 << 24) + torch.arange(cta.numel(), device=dev))
 cs, es = cta[order], ent[order]
 start = torch.cumsum(cnt, 0) - cnt
 pos = torch.arange(cs.numel(), device=dev) - start[cs]
 tab = torch.zeros(NCTA, ECAP, dtype=torch.int64, device=dev)
 tab[cs, pos] = es
 return _segz__i32(tab.reshape(-1)), ECAP
def _segz_check_compliant_y(enc, w, tab, NPAIR, NWARP, ECAP):
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 UW = U // NWARP
 hb = _segz_decode_true11(enc["words"], enc["dh"]) if enc["fmt"] == 11 else _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(hb.device)
 t = (tab.to(torch.int64) & _segz_M32).view(N // (2 * NPAIR), ECAP)
 nz = t != 0
 if nz.any():
  cta = torch.arange(t.shape[0], device=t.device).view(-1, 1).expand_as(t)[nz]
  e = t[nz]
  p, lane, step, warp, m8 = e & 7, (e >> 3) & 31, (e >> 8) & 31, (e >> 13) & 7, (e >> 16) & 0xFF
  pair, rem = step // (UW * 4), step % (UW * 4)
  ui, j = rem // 4, rem % 4
  idx = (cta * NPAIR + pair, warp * UW + ui, lane, j, p // 2, p % 2)
  hb[idx] = hb[idx] ^ (m8 << 8)
 pre = hb[:, :, lane_m, j_m, p_m // 2, p_m % 2].permute(0, 2, 1, 3).reshape(N, K)
 return bool(torch.equal(pre, _segz__bits(w)))
def _segz_ptable(enc, w, NPAIR, NWARP, capw_mult=4):
 N, K, U = enc["N"], enc["K"], enc["U"]
 KS = K // 8
 UW = U // NWARP
 NCTA = N // (2 * NPAIR)
 dev = w.device
 n, k = enc["esc_r"].long(), enc["esc_k"].long()
 if n.numel() == 0:
  return torch.zeros(NCTA * NWARP * capw_mult, dtype=torch.int32, device=dev), capw_mult
 lane_m, j_m, p_m = _segz__lane_maps(dev)
 vrow, col = n * 8 + k // KS, k % KS
 T, r = vrow // 16, vrow % 16
 u, kk = col // 64, col % 64
 lane, j, p = lane_m[r, kk], j_m[r, kk], p_m[r, kk]
 cta, pair = T // NPAIR, T % NPAIR
 warp, ui = u // UW, u % UW
 step = (pair * UW + ui) * 4 + j
 if int(step.max()) > 31:
  raise RuntimeError("S12p step field")
 gw = cta * NWARP + warp
 key = (gw * 32 + lane) * 64 + step
 order = torch.argsort(key * 8 + (p // 2) * 2 + (p % 2))
 gl = (gw * 32 + lane)[order]
 first = torch.ones_like(gl, dtype=torch.bool)
 first[1:] = gl[1:] != gl[:-1]
 idx = torch.arange(gl.numel(), device=dev)
 start = torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), 0).values
 slot = idx - start
 if int(slot.max()) > 2:
  raise RuntimeError("S12p: > 3 escapes in one lane's slice")
 orig = _segz__bits(w)[n, k][order]
 ent = (orig << 16) | (1 << 15) | (slot << 13) | (lane[order] << 8) | (step[order] << 3) | ((p[order] // 2) << 1) | \
  (p[order] % 2)
 gws = gw[order]
 cnt = torch.bincount(gws, minlength=NCTA * NWARP)
 CAPW = max(capw_mult, (int(cnt.max()) + capw_mult - 1) // capw_mult * capw_mult)
 if CAPW > 32:
  raise RuntimeError("S12p capacity")
 st = torch.cumsum(cnt, 0) - cnt
 pos = idx - st[gws]
 tab = torch.zeros(NCTA * NWARP, CAPW, dtype=torch.int64, device=dev)
 tab[gws, pos] = ent
 return _segz__i32(tab.reshape(-1)), CAPW
def _segz_check_compliant_p(enc, w, tab, NPAIR, NWARP, CAPW):
 N, K, T, U = enc["N"], enc["K"], enc["T"], enc["U"]
 UW = U // NWARP
 hb = _segz_decode_true(enc["words"], enc["dh"])
 lane_m, j_m, p_m = _segz__lane_maps(hb.device)
 t = (tab.to(torch.int64) & _segz_M32).view(N // (2 * NPAIR), NWARP, CAPW)
 valid = ((t >> 15) & 1) == 1
 if valid.any():
  cta = torch.arange(t.shape[0], device=t.device).view(-1, 1, 1).expand_as(t)[valid]
  warp = torch.arange(NWARP, device=t.device).view(1, -1, 1).expand_as(t)[valid]
  e = t[valid]
  half, reg, step, lane, slot, orig = e & 1, (e >> 1) & 3, (e >> 3) & 31, (e >> 8) & 31, (e >> 13) & 3, (e >> 16) & 0xFFFF
  key = ((cta * NWARP + warp) * 32 + lane) * 4 + slot
  if torch.unique(key).numel() != key.numel():
   return False
  o = torch.argsort(key)
  kk = ((cta * NWARP + warp) * 32 + lane)[o]
  st_o, sl_o = step[o], slot[o]
  same = kk[1:] == kk[:-1]
  if bool((same & (st_o[1:] < st_o[:-1])).any()) or bool((same & (sl_o[1:] != sl_o[:-1] + 1)).any()):
   return False
  firsts = torch.ones_like(kk, dtype=torch.bool)
  firsts[1:] = ~same
  if bool((sl_o[firsts] != 0).any()):
   return False
  pair, rem = step // (UW * 4), step % (UW * 4)
  ui, j = rem // 4, rem % 4
  hb[cta * NPAIR + pair, warp * UW + ui, lane, j, reg, half] = orig
 pre = hb[:, :, lane_m, j_m, p_m // 2, p_m % 2].permute(0, 2, 1, 3).reshape(N, K)
 return bool(torch.equal(pre, _segz__bits(w)))
def _segz_encode_z12(w, SEG=8):
 e = (_segz__bits(w) >> 7) & 0xFF
 B = _segz_choose_window_even(e, 14, 2, 112)
 global _segz_choose_window
 keep = _segz_choose_window
 try:
  _segz_choose_window = lambda e_, width, lo_off: B
  enc = _segz_encode_blocks(w, 12, SEG, cmin=2)
 finally:
  _segz_choose_window = keep
 d2 = (B - 112) // 2
 enc["dh"] = int(((d2 * 0x01010101) + 2 ** 31) % 2 ** 32 - 2 ** 31)
 return enc
def _segz_decode_z12(words, dh):
 v = words & _segz_M32
 L0, L1, C = v[..., 0:8:2], v[..., 1:8:2], v[..., 8:12]
 D = dh & _segz_M32
 def zmask(t):
  u = ((t & 0x07070707) + 0x7F7F7F7F) & _segz_M32
  return sum((((u >> (8 * i + 7)) & 1) * 0xFF) << (8 * i) for i in range(4))
 Cr = _segz__rotl(C, 4)
 ha = ((((C & 0x87878787) | 0x38383838) + D) & _segz_M32) & zmask(C)
 hb = ((((Cr & 0x87878787) | 0x38383838) + D) & _segz_M32) & zmask(Cr)
 def by(x, i):
  return (x >> (8 * i)) & 0xFF
 a = torch.stack([by(L0, 0) | (by(ha, 0) << 8) | (by(L0, 1) << 16) | (by(ha, 1) << 24),
  by(L0, 2) | (by(ha, 2) << 8) | (by(L0, 3) << 16) | (by(ha, 3) << 24),
  by(L1, 0) | (by(hb, 0) << 8) | (by(L1, 1) << 16) | (by(hb, 1) << 24),
  by(L1, 2) | (by(hb, 2) << 8) | (by(L1, 3) << 16) | (by(hb, 3) << 24)], -1)
 return torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
def _segz__z_to_l_cword(C):
 C = C & _segz_M32
 out = torch.zeros_like(C)
 for i in range(4):
  byte = (C >> (8 * i)) & 0xFF
  sa, ca, sb = (byte >> 7) & 1, byte & 7, (byte >> 3) & 1
  cbn = (byte >> 4) & 7
  ib = (i + 1) % 4
  out |= (ca << (4 * i)) | (sa << (8 * i + 7)) | (sb << (8 * i + 3)) | (cbn << (16 + 4 * ib))
 return out
def _segz_encode_L12(w, SEG=8):
 enc = _segz_encode_z12(w, SEG)
 words = enc["words"].clone()
 words[..., 8:12] = _segz__z_to_l_cword(words[..., 8:12])
 enc["words"] = words
 enc["dh"] = int(enc["B"] // 2)
 assert enc["B"] % 2 == 0 and 0 < enc["dh"] and enc["dh"] + 7 < 128
 return enc
def _segz_decode_L12(words, h0):
 v = words & _segz_M32
 L0, L1, C = v[..., 0:8:2], v[..., 1:8:2], v[..., 8:12]
 lutt = torch.tensor([0] + [h0 + q for q in range(1, 8)], dtype=torch.int64, device=v.device)
 T = C & 0x77777777
 def look(sel):
  return sum(lutt[(sel >> (4 * i)) & 7] << (8 * i) for i in range(4))
 ha = look(T & 0xFFFF) | (C & 0x80808080)
 hb = look(T >> 16) | ((C << 4) & 0x80808080)
 def by(x, i):
  return (x >> (8 * i)) & 0xFF
 a = torch.stack([by(L0, 0) | (by(ha, 0) << 8) | (by(L0, 1) << 16) | (by(ha, 1) << 24),
  by(L0, 2) | (by(ha, 2) << 8) | (by(L0, 3) << 16) | (by(ha, 3) << 24),
  by(L1, 0) | (by(hb, 0) << 8) | (by(L1, 1) << 16) | (by(hb, 1) << 24),
  by(L1, 2) | (by(hb, 2) << 8) | (by(L1, 3) << 16) | (by(hb, 3) << 24)], -1)
 return torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
_segz_SEG_CUDA_SRC = r"""
#ifndef SEGKD
#define SEGKD 0
#endif
// item31-fmt11 "seg" m=1 GEMV kernels (own code).  Format: segfmt.py.  out[n] = sum_k W[n,k] x[k], W viewed as
// V = W.view(8N, K/8); one 16-row mma tile = 2 original rows x full K; B column j = x segment j; out = diag sums.
// CTA = NPAIR tiles (2*NPAIR rows) x full K, NWARP warps split the K/8/64 units of every tile; ALL weight loads of a
// thread are issued at kernel start (one-shot, like the pure-stream floor kernel: many small CTAs, 16-B loads).
// Decode: S12 = item4-lossless LEAF3 / item4-s-qkv1 q1 word layout (7 ALU ops / 8 weights); S11 = item4-s-format F11
// decode formulas (fmt11f.py: Hs/X3 + 0x83/0x3C masks), own word layout.  mma.sync m16n8k16 bf16 -> f32 accumulate.
// Escapes: per-CTA fixed-capacity entries (wpre bf16 << 16 | row << 13 | k), corrected in FP32 before the reduction.
// Reduction: diagonal extraction -> warp butterfly (fixed order) -> smem over warps (fixed order). Deterministic,
// one launch, no workspace, no atomics.
#ifdef __CUDACC_RTC__
typedef unsigned int uint32_t;
#else
#include <cuda_runtime.h>
#include <stdint.h>
#endif
#include <cuda_bf16.h>

#define DI __device__ __forceinline__

template <int NA>
DI int4 sg_ldw(const int4* p) {
  int4 v;
  if constexpr (NA == 1) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else if constexpr (NA == 2) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::evict_first.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  } else {
    asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  }
  return v;
}
template <int NA>
DI int2 sg_ldw2(const int2* p) {
  int2 v;
  if constexpr (NA >= 1) {
    asm volatile("ld.global.nc.L1::no_allocate.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  } else {
    asm volatile("ld.global.nc.v2.s32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  }
  return v;
}
DI uint4 sg_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DI int sg_lde(const int* p) {
  int v;
  asm volatile("ld.global.nc.L1::no_allocate.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
DI uint32_t sg_lop(uint32_t a, uint32_t m, uint32_t o) {   // (a & m) | o
  uint32_t h;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(h) : "r"(a), "r"(m), "r"(o));
  return h;
}
DI uint32_t sg_mux(uint32_t a, uint32_t b, uint32_t m) {   // (a & ~m) | (b & m)
  uint32_t h;
  asm("lop3.b32 %0, %1, %2, %3, 0xd8;" : "=r"(h) : "r"(a), "r"(b), "r"(m));
  return h;
}
DI void sg_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void sg_prmt4(uint32_t L0, uint32_t L1, uint32_t ha, uint32_t hb, uint32_t (&a)[4]) {
  a[0] = __byte_perm(L0, ha, 0x5140);
  a[1] = __byte_perm(L0, ha, 0x7362);
  a[2] = __byte_perm(L1, hb, 0x5140);
  a[3] = __byte_perm(L1, hb, 0x7362);
}

// Scheduling point (technique from item4-s-qkv1 q1 / v18 "order points"): a branch ptxas cannot prove dead ends
// the basic block, so every load written before it is issued before any later use (ptxas otherwise sinks loads).
__device__ __noinline__ void sg_never() { asm volatile("trap;"); }
DI void sg_sched_point(int v) {
  uint32_t t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if (t == 0xFFFFFFFFu && v == 0x7FFFFFFF) sg_never();
}

// one block (16 V-rows x 64 k) of words w[0..WPU) with x B-fragments X[0..7]
// zero-placeholder mask (S12z): per byte 0xFF iff the code's low 3 hi-info bits (c3c2c1) are nonzero, else 0x00
// (PRMT sign-replicate of (t & 7) + 0x7F); escapes carry c3c2c1 = 0, s = 0, low byte 0 -> they decode to +0.0.
DI uint32_t sg_zmask(uint32_t t) {
  const uint32_t u = sg_lop(t, 0x07070707u, 0u) + 0x7F7F7F7Fu;
  uint32_t m;   // PTX prmt generic mode: selector nibble msb set -> replicate the selected byte's sign bit
  asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(m) : "r"(u));     // (__byte_perm ignores the sign-replicate bit)
  return m;
}

// shared nibble test (S12z v2): u = (C & 0x77777777) + 0x77777777 -> bit 3 of byte i set iff ca(i) != 0, bit 7 iff
// cb(i+1) != 0; masks by prmt sign-replicate (ha: u << 4, bytes in order; hb: u, bytes rotated by one)
DI void sg_zmask2(uint32_t C, uint32_t& ma, uint32_t& mb) {
  const uint32_t u = sg_lop(C, 0x77777777u, 0u) + 0x77777777u;
  const uint32_t u4 = u << 4;
  asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(ma) : "r"(u4));
  asm("prmt.b32 %0, %1, 0, 0xA98B;" : "=r"(mb) : "r"(u));
}

template <int FMT, int NACC>
DI void sg_block(float (&accs)[NACC][4], const uint32_t* w, const uint32_t (&X)[8], uint32_t D = 0u, bool td = false,
                 bool zp = false, bool zp2 = false, bool lt = false, uint32_t LA = 0u, uint32_t LB = 0u) {
  uint32_t A[4];
  if constexpr (FMT == 12) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t C = w[8 + j];
      if (lt) {
        // S12L (item31-m1bw): hi bytes by PRMT table lookup of the 3-bit pair codes (C nibbles 0-3: a weights, 4-7:
        // b weights; bit 3 of every nibble = a sign: s_a(i) at bit 8i+7, s_b(i) at bit 8i+3) in the 8-byte LUT
        // {0, h0+1, ..., h0+7}: code 0 (escape) -> hi byte 0x00, its low byte is 0 -> EXACTLY +0.0, no mask ops.
        const uint32_t T = C & 0x77777777u;
        uint32_t pa, pb;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pa) : "r"(LA), "r"(LB), "r"(T));
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(pb) : "r"(LA), "r"(LB), "r"(T >> 16));
        const uint32_t ha = sg_lop(C, 0x80808080u, pa);
        const uint32_t hb = sg_lop(C << 4, 0x80808080u, pb);
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
        sg_mma(accs[j % NACC], A, X[2 * j], X[2 * j + 1]);
        continue;
      }
      const uint32_t Cr = __funnelshift_l(C, C, 4);
      uint32_t ha = sg_lop(C, 0x87878787u, 0x38383838u);
      uint32_t hb = sg_lop(Cr, 0x87878787u, 0x38383838u);
      if (td) { ha += D; hb += D; }
      if (zp2) {
        uint32_t ma, mb;
        sg_zmask2(C, ma, mb);
        ha &= ma;
        hb &= mb;
      } else if (zp) {
        ha &= sg_zmask(C);
        hb &= sg_zmask(Cr);
      }
      sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
      sg_mma(accs[j % NACC], A, X[2 * j], X[2 * j + 1]);
    }
  } else {
    const uint32_t H0 = w[8], H1 = w[9], H2 = w[10];
    const uint32_t t0 = __funnelshift_r(H0, H0, 2), t1 = __funnelshift_l(H1, H1, 2), t2 = __funnelshift_l(H2, H2, 4);
    const uint32_t X3 = sg_mux(sg_mux(t0, t1, 0x30303030u), t2, 0xC0C0C0C0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t Hs = j == 0 ? H0 : j == 1 ? H1 : j == 2 ? H2 : X3;
      uint32_t ha = sg_lop(Hs, 0x83838383u, 0x3C3C3C3Cu);
      uint32_t hb = sg_lop(__funnelshift_l(Hs, Hs, 3), 0x83838383u, 0x3C3C3C3Cu);
      if (td) { ha += D; hb += D; }
      sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
      sg_mma(accs[j % NACC], A, X[2 * j], X[2 * j + 1]);
    }
  }
}

// SEG 16 variant: the same A fragments against two B's (segments 0-7 and 8-15) -> 1 original row per 16-row tile
template <int FMT>
DI void sg_block2(float (&a0)[4], float (&a1)[4], const uint32_t* w, const uint32_t (&X0)[8], const uint32_t (&X1)[8],
                  uint32_t D = 0u, bool td = false) {
  uint32_t A[4];
  if constexpr (FMT == 12) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t C = w[8 + j];
      uint32_t ha = sg_lop(C, 0x87878787u, 0x38383838u);
      uint32_t hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u);
      if (td) { ha += D; hb += D; }
      sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
      sg_mma(a0, A, X0[2 * j], X0[2 * j + 1]);
      sg_mma(a1, A, X1[2 * j], X1[2 * j + 1]);
    }
  } else {
    const uint32_t H0 = w[8], H1 = w[9], H2 = w[10];
    const uint32_t t0 = __funnelshift_r(H0, H0, 2), t1 = __funnelshift_l(H1, H1, 2), t2 = __funnelshift_l(H2, H2, 4);
    const uint32_t X3 = sg_mux(sg_mux(t0, t1, 0x30303030u), t2, 0xC0C0C0C0u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t Hs = j == 0 ? H0 : j == 1 ? H1 : j == 2 ? H2 : X3;
      uint32_t ha = sg_lop(Hs, 0x83838383u, 0x3C3C3C3Cu);
      uint32_t hb = sg_lop(__funnelshift_l(Hs, Hs, 3), 0x83838383u, 0x3C3C3C3Cu);
      if (td) { ha += D; hb += D; }
      sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
      sg_mma(a0, A, X0[2 * j], X0[2 * j + 1]);
      sg_mma(a1, A, X1[2 * j], X1[2 * j + 1]);
    }
  }
}

// FMT 12/11; NWARP warps; NPAIR 16-row V tiles per CTA; EPT escape entries per thread; KS = K/8; NA load hint;
// XO: 0 = x loads after the W loads, 1 = x loads first; SP bit0: order point after all loads, bit1: after the escape x gathers.
template <int FMT, int NWARP, int NPAIR, int EPT, int KS, int NA, int XO, int SP, int MINB, int PERM, int SEG = 8,
          int VPC = 1>
__global__ void __launch_bounds__(NWARP * 32 * VPC, MINB) segk(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int ECAP, float scale, const int* __restrict__ rowidx, int dh,
                                                   float phr) {
  constexpr int WPU = FMT == 12 ? 12 : 11;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  constexpr int TAIL = WPL % 4;
  static_assert(TAIL == 0 || TAIL == 2, "tail");
  constexpr int NT = NWARP * 32;
  static_assert(SEG == 8 || SEG == 16, "SEG");
  constexpr int RPT = 16 / SEG;            // original rows per 16-row tile
  constexpr int XG = SEG / 8;              // B operands (x segment groups) per tile
  constexpr int ROWS = RPT * NPAIR;
  // SP bit 5: TRUE domain (original bf16 operands: hi-byte rebias by dh, placeholder value phr, scale = 1)
  constexpr bool TD = (SP & 32) != 0;
  const float PH = TD ? phr : (FMT == 12 ? 3.0517578125e-05f : 0.0078125f);
  const int PADE = TD ? (__float_as_int(phr) & 0xFFFF0000) : (FMT == 12 ? (0x3800 << 16) : (0x3C00 << 16));
  // VPC > 1 (needs NWARP == 1): every warp of the block is an independent "virtual CTA" (one row pair x full K),
  // like item33 g1's one-warp row groups: no cross-warp reduction at all.
  static_assert(VPC == 1 || NWARP == 1, "VPC needs NWARP 1");
  __shared__ float red[NWARP * VPC][ROWS];
  __shared__ float redp[NWARP * VPC][ROWS];
  const int vw = threadIdx.x >> 5;
  const int tid = VPC > 1 ? (threadIdx.x & 31) : threadIdx.x, warp = VPC > 1 ? 0 : vw, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x * VPC + (VPC > 1 ? vw : 0);
  const int rw = VPC > 1 ? vw : warp;     // reduction slot of this warp
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[XG][UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
  auto ldx_all = [&]() {
#pragma unroll
    for (int h = 0; h < XG; ++h) {
#pragma unroll
      for (int i = 0; i < UW; ++i) {
        const char* p = xb + (size_t)h * 8 * KS * 2 + i * 128;
        const uint4 a = sg_ldx(p), b = sg_ldx(p + 16);
        X[h][i][0] = a.x; X[h][i][1] = a.y; X[h][i][2] = a.z; X[h][i][3] = a.w;
        X[h][i][4] = b.x; X[h][i][5] = b.y; X[h][i][6] = b.z; X[h][i][7] = b.w;
      }
    }
  };
  if constexpr (XO == 1) ldx_all();
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<NA>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  if constexpr (TAIL == 2) {
    const int2 v = sg_ldw2<NA>(reinterpret_cast<const int2*>(base + NS * 128) + lane);
    wv[4 * NS] = (uint32_t)v.x; wv[4 * NS + 1] = (uint32_t)v.y;
  }
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if constexpr (PERM) orow = rowidx[orow];          // escape-balanced row pairing: CTA rows are a permutation
  // SEGK-DIET (dp-proj-gemv-fix, fast epilogue only): DK
  constexpr bool DK = SEGKD && (SP & 1024) != 0;
  const bool hasE = !DK || (tid & ~31) < ECAP;   // warp-uniform: this warp owns >= 1 escape slot
  int ent[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) ent[e] = PADE;
  if (hasE) {
#pragma unroll
    for (int e = 0; e < EPT; ++e) {
      const int idx = tid + e * NT;
      ent[e] = idx < ECAP ? sg_lde(esc + (size_t)cta * ECAP + idx) : PADE;
    }
  }
  if constexpr (XO == 0) ldx_all();
#if SEGKD
  // DK: lane-only values while the loads are in flight; the identity shuffles make them values ptxas cannot
  // rematerialize (from the dh parameter / SR_TID) below the data wait
  uint32_t LUTA = (uint32_t)dh * 0x01010100u + 0x03020100u, LUTB = (uint32_t)dh * 0x01010101u + 0x07060504u;
  uint32_t dk_sa = (uint32_t)__cvta_generic_to_shared(&red[rw][(lane >> 4) & 1]);
  __nv_bfloat16* dk_op = out + orow;
  if constexpr (DK) {
    LUTA = __shfl_sync(0xffffffffu, LUTA, lane);
    LUTB = __shfl_sync(0xffffffffu, LUTB, lane);
    dk_sa = __shfl_sync(0xffffffffu, dk_sa, lane);
  }
#endif
  if constexpr (SP & 1) sg_sched_point(ECAP);
  float xe[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) xe[e] = 0.f;
  if (hasE) {
#pragma unroll
    for (int e = 0; e < EPT; ++e) xe[e] = __bfloat162float(x[ent[e] & 8191]);
  }
  if constexpr (SP & 2) sg_sched_point(ECAP + 1);
  // NACC independent accumulator sets per tile (step j uses set j % NACC): shorter HMMA dependency chains -> less
  // compute latency between the last byte arriving and the CTA retiring
  constexpr int NACC = 1 << ((SP >> 3) & 3);
  // SP bit 9: S12L table decode (dh = h0: LUT bytes {0, h0+1, ..., h0+7})
  constexpr bool LT = (SP & 512) != 0;
#if !SEGKD
  const uint32_t LUTA = (uint32_t)dh * 0x01010100u + 0x03020100u, LUTB = (uint32_t)dh * 0x01010101u + 0x07060504u;
#endif
  float acc[NPAIR][4];
  float acc2[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc2[p][0] = acc2[p][1] = acc2[p][2] = acc2[p][3] = 0.f;
    float accs[NACC][4];
#pragma unroll
    for (int a = 0; a < NACC; ++a) accs[a][0] = accs[a][1] = accs[a][2] = accs[a][3] = 0.f;
    if constexpr ((SP & 4) != 0) {   // DIAG: no decode / mma (all loads kept alive)
      uint32_t h = 0;
#pragma unroll
      for (int i = 0; i < WPL; ++i) h ^= wv[i];
#pragma unroll
      for (int i = 0; i < UW; ++i) h ^= X[0][i][0] ^ X[XG - 1][i][7];
      accs[0][0] = __int_as_float(h & 0x0fffffff);
    } else {
      if constexpr (SEG == 16) {
#pragma unroll
        for (int i = 0; i < UW; ++i)
          sg_block2<FMT>(accs[0], acc2[p], wv + (p * UW + i) * WPU, X[0][i], X[XG - 1][i], (uint32_t)dh, TD);
      } else {
#pragma unroll
        for (int i = 0; i < UW; ++i)
          sg_block<FMT, NACC>(accs, wv + (p * UW + i) * WPU, X[0][i], (uint32_t)dh, TD, (SP & 64) != 0,
                              (SP & 128) != 0, LT, LUTA, LUTB);
      }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float a = accs[0][r];
#pragma unroll
      for (int q = 1; q < NACC; ++q) a += accs[q][r];
      acc[p][r] = a;
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    if constexpr (SEG == 16) {   // row p: C1[g][g] (segments 0-7) + C2[g+8][g] (segments 8-15)
      v[p] = dl ? (((g & 1) ? acc[p][1] : acc[p][0]) + ((g & 1) ? acc2[p][3] : acc2[p][2])) : 0.f;
    } else {
      v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
      v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
    }
  }
  // SP bit 10 (item31-m1bw; zero-placeholder codecs only, ROWS == 2): fast epilogue. The exact escape products
  // x*w_orig join the lane partials directly (no placeholder term exists to cancel), then ONE transposed butterfly
  // (level 16 exchanges the two rows, levels 8..1 reduce one value): 5 SHFL instead of 20; with NWARP == 1 the
  // row sums are stored straight from lanes 0 / 16 (no smem, no barrier). Fixed order, deterministic, FP32.
  constexpr bool FE = (SP & 1024) != 0;
  static_assert(!FE || (ROWS == 2 && SEG == 8), "FE");
  if constexpr (FE) {
    float v0 = v[0], v1 = v[1];
    if (hasE) {   // DK: warp-uniform skip (padded slots only add x[0] * 0)
#pragma unroll
      for (int e = 0; e < EPT; ++e) {
        const float cp = xe[e] * __int_as_float(ent[e] & 0xFFFF0000);
        const int r = (ent[e] >> 13) & 7;
        v0 += (r == 0) ? cp : 0.f;
        v1 += (r == 1) ? cp : 0.f;
      }
    }
    const bool hi = (lane & 16) != 0;
    float a = hi ? v1 : v0;
    const float b = hi ? v0 : v1;
    a += __shfl_xor_sync(0xffffffffu, b, 16);
#pragma unroll
    for (int o = 8; o >= 1; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if constexpr (NWARP == 1) {
      if ((lane & 15) == 0) {
        int orw = cta * ROWS + (lane >> 4);
        if constexpr (PERM) orw = rowidx[orw];
        out[orw] = __float2bfloat16_rn(a * scale);
      }
    } else {
#if SEGKD
      if constexpr (DK) {
        if ((lane & 15) == 0) asm volatile("st.shared.f32 [%0], %1;" :: "r"(dk_sa), "f"(a) : "memory");
      } else
#endif
      {
        if ((lane & 15) == 0) red[rw][lane >> 4] = a;
      }
      __syncthreads();
      if (tid < ROWS) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < NWARP; ++w) s += red[w][tid];
#if SEGKD
        if constexpr (DK) *dk_op = __float2bfloat16_rn(s * scale);
        else
#endif
        out[orow] = __float2bfloat16_rn(s * scale);
      }
    }
    return;
  }
  // escapes: the placeholder part (-x*P) joins the main sum (so it cancels the decoded placeholder exactly, in any
  // order), the true part (+x*wpre) is reduced separately and added last -> identity columns are bit-exact.
  float vp[ROWS];
#pragma unroll
  for (int q = 0; q < ROWS; ++q) vp[q] = 0.f;
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const float cn = -xe[e] * PH;
    const float cp = xe[e] * __int_as_float(ent[e] & 0xFFFF0000);
    const int r = (ent[e] >> 13) & 7;
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
      if (!LT) v[q] += (r == q) ? cn : 0.f;     // S12L: no placeholder term at all
      vp[q] += (r == q) ? cp : 0.f;
    }
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
      vp[q] += __shfl_xor_sync(0xffffffffu, vp[q], o);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) {
      red[rw][q] = v[q];
      redp[rw][q] = vp[q];
    }
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f, sp = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[VPC > 1 ? vw : w][tid];
#pragma unroll
    for (int w = 0; w < NWARP; ++w) sp += redp[VPC > 1 ? vw : w][tid];
    s += sp;
    out[orow] = __float2bfloat16_rn(s * scale);
  }
}

// Router (FP32 weights) m = 1: W = hi + lo (BF16 hi + lo split, FP32 accumulation; the split SGLang uses above 8
// tokens, allowed at any m), both planes losslessly coded (plane 0 FMT0, plane 1 FMT1) in the seg layout: CTA = 2
// rows x full K x 2 planes; per-lane word list = [plane-0 words (UW*WPU0)] [plane-1 words (UW*WPU1)].
// Escape entries: row field 0/1 = plane 0, 2/3 = plane 1 (placeholder P of that plane). out (FP32) =
// scale0 * S_hi + scale1 * S_lo, every partial reduced in a fixed order.
template <int FMT0, int FMT1, int NWARP, int EPT, int KS, int SP>
__global__ void __launch_bounds__(NWARP * 32) segr(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
                                                   int ECAP, float scale0, float scale1) {
  constexpr int WPU0 = FMT0 == 12 ? 12 : 11, WPU1 = FMT1 == 12 ? 12 : 11;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = UW * (WPU0 + WPU1);
  constexpr int NS = WPL / 4;
  constexpr int TAIL = WPL % 4;
  static_assert(TAIL == 0 || TAIL == 2, "tail");
  constexpr int NT = NWARP * 32;
  constexpr float PH0 = FMT0 == 12 ? 3.0517578125e-05f : 0.0078125f;
  constexpr float PH1 = FMT1 == 12 ? 3.0517578125e-05f : 0.0078125f;
  constexpr int PADE = FMT0 == 12 ? (0x3800 << 16) : (0x3C00 << 16);
  __shared__ float red[NWARP][4];
  __shared__ float redp[NWARP][4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  if constexpr (TAIL == 2) {
    const int2 v = sg_ldw2<1>(reinterpret_cast<const int2*>(base + NS * 128) + lane);
    wv[4 * NS] = (uint32_t)v.x; wv[4 * NS + 1] = (uint32_t)v.y;
  }
  int ent[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int idx = tid + e * NT;
    ent[e] = idx < ECAP ? sg_lde(esc + (size_t)cta * ECAP + idx) : PADE;
  }
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  if constexpr (SP & 1) sg_sched_point(ECAP);
  float xe[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) xe[e] = __bfloat162float(x[ent[e] & 8191]);
  float a0[1][4] = {{0.f, 0.f, 0.f, 0.f}}, a1[1][4] = {{0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int i = 0; i < UW; ++i) sg_block<FMT0, 1>(a0, wv + i * WPU0, X[i]);
#pragma unroll
  for (int i = 0; i < UW; ++i) sg_block<FMT1, 1>(a1, wv + UW * WPU0 + i * WPU1, X[i]);
  const bool dl = t == (g >> 1);
  float v[4], vp[4];
  v[0] = dl ? ((g & 1) ? a0[0][1] : a0[0][0]) : 0.f;
  v[1] = dl ? ((g & 1) ? a0[0][3] : a0[0][2]) : 0.f;
  v[2] = dl ? ((g & 1) ? a1[0][1] : a1[0][0]) : 0.f;
  v[3] = dl ? ((g & 1) ? a1[0][3] : a1[0][2]) : 0.f;
#pragma unroll
  for (int q = 0; q < 4; ++q) vp[q] = 0.f;
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int r = (ent[e] >> 13) & 7;
    const float cn = -xe[e] * (r >= 2 ? PH1 : PH0);
    const float cp = xe[e] * __int_as_float(ent[e] & 0xFFFF0000);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      v[q] += (r == q) ? cn : 0.f;
      vp[q] += (r == q) ? cp : 0.f;
    }
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
      vp[q] += __shfl_xor_sync(0xffffffffu, vp[q], o);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      red[warp][q] = v[q];
      redp[warp][q] = vp[q];
    }
  }
  __syncthreads();
  if (tid < 2) {
    float s0 = 0.f, p0 = 0.f, s1 = 0.f, p1 = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s0 += red[w][tid];
#pragma unroll
    for (int w = 0; w < NWARP; ++w) p0 += redp[w][tid];
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s1 += red[w][2 + tid];
#pragma unroll
    for (int w = 0; w < NWARP; ++w) p1 += redp[w][2 + tid];
    out[cta * 2 + tid] = (s0 + p0) * scale0 + (s1 + p1) * scale1;
  }
}

// ================================================================================================================
// segc: COMPLIANT S12 (root rule 2026-10-27 08:31Z): the A operands fed to the MMA are the ORIGINAL bf16 bits, output
// scale 1. Decode = LEAF3/q1 hi-byte LOP3 (c in 1..15 with OR 0x38) + one IADD per hi-byte word that rebiases the
// exponent from 112+c to B+c (window base B even -> e0 unchanged, the hi7 field moves by (B-112)/2, no carry across
// bytes). Escapes (exponent outside [B+1, B+15]) are patched with their ORIGINAL bf16 bits into the A register half
// before the mma: per-warp entry list (lane < CAPW holds entry `lane`): orig16 << 16 | lane << 11 | 1 << 10 | reg << 8
// | half << 7 | step; a warp-uniform step bitmask (redux.or) gates a rare slow path (~1 escape per warp at S12).
DI void sgc_patch(uint32_t (&A)[4], uint32_t ent, int sidx, int lane, int capw) {
#pragma unroll 1
  for (int e = 0; e < capw; ++e) {
    const uint32_t v = __shfl_sync(0xffffffffu, ent, e);
    const bool hit = ((v >> 10) & 1u) && (int)(v & 127u) == sidx && (int)((v >> 11) & 31u) == lane;
    const int r = (v >> 8) & 3;
    const uint32_t val = v >> 16;
    const bool hh = (v >> 7) & 1u;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      if (hit && r == rr) A[rr] = hh ? ((A[rr] & 0xFFFFu) | (val << 16)) : ((A[rr] & 0xFFFF0000u) | val);
    }
  }
}

template <int NWARP, int NPAIR, int CAPW, int KS, int SP>
__global__ void __launch_bounds__(NWARP * 32) segc(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int dh, const int* __restrict__ rowidx) {
  constexpr int WPU = 12;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  static_assert(WPL % 4 == 0, "S12 words");
  static_assert(NPAIR * UW * 4 <= 32, "step mask");
  static_assert(CAPW <= 32, "capw");
  constexpr int ROWS = 2 * NPAIR;
  __shared__ float red[NWARP][ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  uint32_t ent = 0;
  if (lane < CAPW) ent = (uint32_t)sg_lde(esc + ((size_t)cta * NWARP + warp) * CAPW + lane);
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if (rowidx != nullptr) orow = rowidx[orow];
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  if constexpr (SP & 1) sg_sched_point(dh);
  const uint32_t smask = __reduce_or_sync(0xffffffffu, ((ent >> 10) & 1u) ? (1u << (ent & 31u)) : 0u);
  const uint32_t D = (uint32_t)dh;
  float acc[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
#pragma unroll
    for (int i = 0; i < UW; ++i) {
      const uint32_t* w = wv + (p * UW + i) * WPU;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sidx = (p * UW + i) * 4 + j;
        const uint32_t C = w[8 + j];
        const uint32_t ha = sg_lop(C, 0x87878787u, 0x38383838u) + D;
        const uint32_t hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u) + D;
        uint32_t A[4];
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
        if (smask & (1u << sidx)) sgc_patch(A, ent, sidx, lane, CAPW);
        sg_mma(acc[p], A, X[i][2 * j], X[i][2 * j + 1]);
      }
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
    v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) red[warp][q] = v[q];
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[w][tid];
    out[orow] = __float2bfloat16_rn(s);
  }
}

// ================================================================================================================
// segx: COMPLIANT S11 (root rule 08:31Z): F11 code, A operands = ORIGINAL bf16 bits: hi-byte LOP3 + one IADD rebias
// (120+c -> B+c, B even), escapes (1.36%) corrected BEFORE the MMA by XOR masks: per-CTA escape entries
// (M16 = placeholder ^ original bits) are scattered once into a zeroed shared-memory mask image of every warp's A
// fragments (one uint4 per lane per k16 step), then each step does A ^= LDS.128(mask). Output scale 1, no float math
// on escapes. Entry: M16 << 16 | warp << 13 | step << 8 | lane << 3 | reg << 1 | half (padding = 0 -> no-op).
template <int NWARP, int NPAIR, int EPT, int KS, int SP, int FMT = 11>
__global__ void __launch_bounds__(NWARP * 32) segx(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int ECAP, int dh, const int* __restrict__ rowidx) {
  constexpr int WPU = FMT == 12 ? 12 : 11;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  constexpr int TAIL = WPL % 4;
  static_assert(TAIL == 0 || TAIL == 2, "tail");
  constexpr int NSTEP = NPAIR * UW * 4;
  static_assert(NSTEP <= 32 && NWARP <= 8, "entry fields");
  constexpr int NT = NWARP * 32;
  constexpr int ROWS = 2 * NPAIR;
  __shared__ uint4 msk[NWARP][NSTEP][32];
  __shared__ float red[NWARP][ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  if constexpr (TAIL == 2) {
    const int2 v = sg_ldw2<1>(reinterpret_cast<const int2*>(base + NS * 128) + lane);
    wv[4 * NS] = (uint32_t)v.x; wv[4 * NS + 1] = (uint32_t)v.y;
  }
  int ent[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int idx = tid + e * NT;
    ent[e] = idx < ECAP ? sg_lde(esc + (size_t)cta * ECAP + idx) : 0;
  }
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if (rowidx != nullptr) orow = rowidx[orow];
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  if constexpr (SP & 1) sg_sched_point(dh);
#pragma unroll
  for (int s = 0; s < NSTEP; ++s) msk[warp][s][lane] = make_uint4(0u, 0u, 0u, 0u);
  __syncthreads();
  unsigned short* m16 = reinterpret_cast<unsigned short*>(&msk[0][0][0]);
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const uint32_t v = (uint32_t)ent[e];
    if (v != 0u) {
      const int wt = (v >> 13) & 7, st = (v >> 8) & 31, ln = (v >> 3) & 31, rg = (v >> 1) & 3, hf = v & 1;
      m16[(((wt * NSTEP + st) * 32 + ln) * 4 + rg) * 2 + hf] = (unsigned short)(v >> 16);
    }
  }
  __syncthreads();
  const uint32_t D = (uint32_t)dh;
  float acc[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
#pragma unroll
    for (int i = 0; i < UW; ++i) {
      const uint32_t* w = wv + (p * UW + i) * WPU;
      uint32_t H0 = 0, H1 = 0, H2 = 0, X3 = 0;
      if constexpr (FMT == 11) {
        H0 = w[8]; H1 = w[9]; H2 = w[10];
        const uint32_t t0 = __funnelshift_r(H0, H0, 2), t1 = __funnelshift_l(H1, H1, 2), t2 = __funnelshift_l(H2, H2, 4);
        X3 = sg_mux(sg_mux(t0, t1, 0x30303030u), t2, 0xC0C0C0C0u);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sidx = (p * UW + i) * 4 + j;
        uint32_t ha, hb;
        if constexpr (FMT == 11) {
          const uint32_t Hs = j == 0 ? H0 : j == 1 ? H1 : j == 2 ? H2 : X3;
          ha = sg_lop(Hs, 0x83838383u, 0x3C3C3C3Cu) + D;
          hb = sg_lop(__funnelshift_l(Hs, Hs, 3), 0x83838383u, 0x3C3C3C3Cu) + D;
        } else {
          const uint32_t C = w[8 + j];
          ha = sg_lop(C, 0x87878787u, 0x38383838u) + D;
          hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u) + D;
        }
        uint32_t A[4];
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
        const uint4 M = msk[warp][sidx][lane];
        A[0] ^= M.x; A[1] ^= M.y; A[2] ^= M.z; A[3] ^= M.w;
        sg_mma(acc[p], A, X[i][2 * j], X[i][2 * j + 1]);
      }
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
    v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) red[warp][q] = v[q];
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[w][tid];
    out[orow] = __float2bfloat16_rn(s);
  }
}

// ================================================================================================================
// segy: COMPLIANT S11/S12 with hi-byte-only XOR masks: escapes keep their ORIGINAL low byte (e0|m) in place, so only
// the hi byte differs from the decode; the per-CTA entries (M8 = decoded placeholder hi byte ^ original hi byte) are
// scattered into a zeroed smem image of the ha/hb words (uint2 per lane per k16 step, 16 KB / CTA at W4); every step
// does ha ^= M.x, hb ^= M.y (LDS.64 + 2 LOP) BEFORE the PRMT -> the A operands are the original bf16 bits.
template <int NWARP, int NPAIR, int EPT, int KS, int SP, int FMT = 11>
__global__ void __launch_bounds__(NWARP * 32) segy(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int ECAP, int dh, const int* __restrict__ rowidx) {
  constexpr int WPU = FMT == 12 ? 12 : 11;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  constexpr int TAIL = WPL % 4;
  static_assert(TAIL == 0 || TAIL == 2, "tail");
  constexpr int NSTEP = NPAIR * UW * 4;
  static_assert(NSTEP <= 32 && NWARP <= 8, "entry fields");
  constexpr int NT = NWARP * 32;
  constexpr int ROWS = 2 * NPAIR;
  __shared__ uint2 msk[NWARP][NSTEP][32];      // hi-byte XOR masks: .x for ha (A0/A1), .y for hb (A2/A3)
  __shared__ float red[NWARP][ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  if constexpr (TAIL == 2) {
    const int2 v = sg_ldw2<1>(reinterpret_cast<const int2*>(base + NS * 128) + lane);
    wv[4 * NS] = (uint32_t)v.x; wv[4 * NS + 1] = (uint32_t)v.y;
  }
  int ent[EPT];
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const int idx = tid + e * NT;
    ent[e] = idx < ECAP ? sg_lde(esc + (size_t)cta * ECAP + idx) : 0;
  }
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if (rowidx != nullptr) orow = rowidx[orow];
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  if constexpr (SP & 1) sg_sched_point(dh);
  {
    uint4* z = reinterpret_cast<uint4*>(&msk[warp][0][0]);
#pragma unroll
    for (int s = 0; s < NSTEP / 2; ++s) z[s * 32 + lane] = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  unsigned char* m8 = reinterpret_cast<unsigned char*>(&msk[0][0][0]);
#pragma unroll
  for (int e = 0; e < EPT; ++e) {
    const uint32_t v = (uint32_t)ent[e];
    if (v != 0u) {     // entry: M8 << 16 | warp << 13 | step << 8 | lane << 3 | p (p = 4 * word + byte)
      const int wt = (v >> 13) & 7, st = (v >> 8) & 31, ln = (v >> 3) & 31, p = v & 7;
      m8[((wt * NSTEP + st) * 32 + ln) * 8 + p] = (unsigned char)(v >> 16);
    }
  }
  __syncthreads();
  const uint32_t D = (uint32_t)dh;
  float acc[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
#pragma unroll
    for (int i = 0; i < UW; ++i) {
      const uint32_t* w = wv + (p * UW + i) * WPU;
      uint32_t H0 = 0, H1 = 0, H2 = 0, X3 = 0;
      if constexpr (FMT == 11) {
        H0 = w[8]; H1 = w[9]; H2 = w[10];
        const uint32_t t0 = __funnelshift_r(H0, H0, 2), t1 = __funnelshift_l(H1, H1, 2), t2 = __funnelshift_l(H2, H2, 4);
        X3 = sg_mux(sg_mux(t0, t1, 0x30303030u), t2, 0xC0C0C0C0u);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int sidx = (p * UW + i) * 4 + j;
        uint32_t ha, hb;
        if constexpr (FMT == 11) {
          const uint32_t Hs = j == 0 ? H0 : j == 1 ? H1 : j == 2 ? H2 : X3;
          ha = sg_lop(Hs, 0x83838383u, 0x3C3C3C3Cu) + D;
          hb = sg_lop(__funnelshift_l(Hs, Hs, 3), 0x83838383u, 0x3C3C3C3Cu) + D;
        } else {
          const uint32_t C = w[8 + j];
          ha = sg_lop(C, 0x87878787u, 0x38383838u) + D;
          hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u) + D;
        }
        const uint2 M = msk[warp][sidx][lane];
        ha ^= M.x;
        hb ^= M.y;
        uint32_t A[4];
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
        sg_mma(acc[p], A, X[i][2 * j], X[i][2 * j + 1]);
      }
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
    v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) red[warp][q] = v[q];
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[w][tid];
    out[orow] = __float2bfloat16_rn(s);
  }
}

// ================================================================================================================
// segp: COMPLIANT S12 with per-lane patch slots (sg12-style, escapes off the critical path): per-warp entry list
// (lane < CAPW holds entry `lane`: orig16 << 16 | valid << 15 | slot << 13 | lane << 8 | step << 3 | reg << 1 | half),
// pushed once through shared memory to the target lane's slot (STS + __syncwarp + LDS.128), then each k16 step does a
// rarely-taken divergent `if (slot0.step == step)` that writes the ORIGINAL bf16 bits into the A register half before
// the mma. A operands = original bf16 bits (LEAF3/q1 decode + 1 IADD rebias), output scale 1.
template <int NWARP, int NPAIR, int CAPW, int KS, int SP>
__global__ void __launch_bounds__(NWARP * 32) segp(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int dh, const int* __restrict__ rowidx) {
  constexpr int WPU = 12;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  static_assert(WPL % 4 == 0, "S12 words");
  static_assert(NPAIR * UW * 4 <= 32, "step field");
  static_assert(CAPW <= 32, "capw");
  constexpr int ROWS = 2 * NPAIR;
  __shared__ uint4 psm[NWARP][32];
  __shared__ float red[NWARP][ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  uint32_t ent = 0;
  if (lane < CAPW) ent = (uint32_t)sg_lde(esc + ((size_t)cta * NWARP + warp) * CAPW + lane);
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if (rowidx != nullptr) orow = rowidx[orow];
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  psm[warp][lane] = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (SP & 1) sg_sched_point(dh);
  __syncwarp();
  if ((ent >> 15) & 1u) reinterpret_cast<uint32_t*>(&psm[warp][(ent >> 8) & 31u])[(ent >> 13) & 3u] = ent;
  __syncwarp();
  const uint4 sl = psm[warp][lane];
  uint32_t s0 = sl.x, s1 = sl.y, s2 = sl.z;
  uint32_t k0 = (s0 & 0x8000u) ? ((s0 >> 3) & 31u) : 63u;     // step of the next pending patch (63 = none)
  const uint32_t D = (uint32_t)dh;
  float acc[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
#pragma unroll
    for (int i = 0; i < UW; ++i) {
      const uint32_t* w = wv + (p * UW + i) * WPU;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t sidx = (uint32_t)((p * UW + i) * 4 + j);
        const uint32_t C = w[8 + j];
        const uint32_t ha = sg_lop(C, 0x87878787u, 0x38383838u) + D;
        const uint32_t hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u) + D;
        uint32_t A[4];
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A);
        while (k0 == sidx) {    // rare, divergent
          const int r = (s0 >> 1) & 3;
          const uint32_t val = s0 >> 16;
          const bool hh = s0 & 1u;
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            if (r == rr) A[rr] = hh ? ((A[rr] & 0xFFFFu) | (val << 16)) : ((A[rr] & 0xFFFF0000u) | val);
          }
          s0 = s1; s1 = s2; s2 = 0u;
          k0 = (s0 & 0x8000u) ? ((s0 >> 3) & 31u) : 63u;
        }
        sg_mma(acc[p], A, X[i][2 * j], X[i][2 * j + 1]);
      }
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
    v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) red[warp][q] = v[q];
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[w][tid];
    out[orow] = __float2bfloat16_rn(s);
  }
}

// segq = segp with ONE divergent patch test per 4-step unit (instead of per step); A registers of the unit decoded
// first, patched with ORIGINAL bits (rare path), then the 4 mma.
template <int NWARP, int NPAIR, int CAPW, int KS, int SP>
__global__ void __launch_bounds__(NWARP * 32) segq(const int4* __restrict__ wq, const int* __restrict__ esc,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int dh, const int* __restrict__ rowidx) {
  constexpr int WPU = 12;
  constexpr int U = KS / 64;
  static_assert(U % NWARP == 0, "units per warp");
  constexpr int UW = U / NWARP;
  constexpr int WPL = NPAIR * UW * WPU;
  constexpr int NS = WPL / 4;
  static_assert(WPL % 4 == 0, "S12 words");
  static_assert(NPAIR * UW * 4 <= 32, "step field");
  static_assert(CAPW <= 32, "capw");
  constexpr int ROWS = 2 * NPAIR;
  __shared__ uint4 psm[NWARP][32];
  __shared__ float red[NWARP][ROWS];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cta = blockIdx.x;
  const uint32_t* base = reinterpret_cast<const uint32_t*>(wq) + ((size_t)cta * NWARP + warp) * 32 * WPL;
  uint32_t wv[WPL];
  uint32_t X[UW][8];
  const char* xb = reinterpret_cast<const char*>(x) + ((size_t)g * KS + warp * UW * 64 + 16 * t) * 2;
#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int4 v = sg_ldw<1>(reinterpret_cast<const int4*>(base) + q * 32 + lane);
    wv[4 * q] = (uint32_t)v.x; wv[4 * q + 1] = (uint32_t)v.y; wv[4 * q + 2] = (uint32_t)v.z; wv[4 * q + 3] = (uint32_t)v.w;
  }
  uint32_t ent = 0;
  if (lane < CAPW) ent = (uint32_t)sg_lde(esc + ((size_t)cta * NWARP + warp) * CAPW + lane);
  int orow = cta * ROWS + (tid < ROWS ? tid : 0);
  if (rowidx != nullptr) orow = rowidx[orow];
#pragma unroll
  for (int i = 0; i < UW; ++i) {
    const uint4 a = sg_ldx(xb + i * 128), b = sg_ldx(xb + i * 128 + 16);
    X[i][0] = a.x; X[i][1] = a.y; X[i][2] = a.z; X[i][3] = a.w;
    X[i][4] = b.x; X[i][5] = b.y; X[i][6] = b.z; X[i][7] = b.w;
  }
  psm[warp][lane] = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (SP & 1) sg_sched_point(dh);
  __syncwarp();
  if ((ent >> 15) & 1u) reinterpret_cast<uint32_t*>(&psm[warp][(ent >> 8) & 31u])[(ent >> 13) & 3u] = ent;
  __syncwarp();
  const uint4 sl = psm[warp][lane];
  uint32_t s0 = sl.x, s1 = sl.y, s2 = sl.z;
  uint32_t k0 = (s0 & 0x8000u) ? ((s0 >> 3) & 31u) : 63u;     // step of the next pending patch (63 = none)
  const uint32_t D = (uint32_t)dh;
  float acc[NPAIR][4];
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
#pragma unroll
    for (int i = 0; i < UW; ++i) {
      const uint32_t* w = wv + (p * UW + i) * WPU;
      const uint32_t ubase = (uint32_t)((p * UW + i) * 4);
      uint32_t A[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t C = w[8 + j];
        const uint32_t ha = sg_lop(C, 0x87878787u, 0x38383838u) + D;
        const uint32_t hb = sg_lop(__funnelshift_l(C, C, 4), 0x87878787u, 0x38383838u) + D;
        sg_prmt4(w[2 * j], w[2 * j + 1], ha, hb, A[j]);
      }
      // one (rarely true, divergent) test per 4-step unit; the patch writes the ORIGINAL bits before the mma
      while (k0 - ubase < 4u) {
        const int jj = (int)(k0 - ubase), r = (s0 >> 1) & 3;
        const uint32_t val = s0 >> 16;
        const bool hh = s0 & 1u;
#pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            if (jj == j2 && r == rr) A[j2][rr] = hh ? ((A[j2][rr] & 0xFFFFu) | (val << 16)) : ((A[j2][rr] & 0xFFFF0000u) | val);
          }
        }
        s0 = s1; s1 = s2; s2 = 0u;
        k0 = (s0 & 0x8000u) ? ((s0 >> 3) & 31u) : 63u;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) sg_mma(acc[p], A[j], X[i][2 * j], X[i][2 * j + 1]);
    }
  }
  float v[ROWS];
  const bool dl = t == (g >> 1);
#pragma unroll
  for (int p = 0; p < NPAIR; ++p) {
    v[2 * p] = dl ? ((g & 1) ? acc[p][1] : acc[p][0]) : 0.f;
    v[2 * p + 1] = dl ? ((g & 1) ? acc[p][3] : acc[p][2]) : 0.f;
  }
#pragma unroll
  for (int q = 0; q < ROWS; ++q) {
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int q = 0; q < ROWS; ++q) red[warp][q] = v[q];
  }
  __syncthreads();
  if (tid < ROWS) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) s += red[w][tid];
    out[orow] = __float2bfloat16_rn(s);
  }
}
"""
_segz__ROWS = {"unpooler": 1024}
_segz__EXT = {}
_segz_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int seg_launch(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, double scale, int grid, int64_t rowidx,
               int dh, double phr, int64_t stream);
int seg_launch_r(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, double s0, double s1, int grid,
                 int64_t stream);
int seg_launch_c(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int dh, int grid, int64_t rowidx, int64_t stream);
int seg_launch_x(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, int dh, int grid, int64_t rowidx,
                 int64_t stream);
"""
def _segz__inst(c):
 return (f"segk<{c['FMT']}, {c['NWARP']}, {c['NPAIR']}, {c['EPT']}, {c['KS']}, {c['NA']}, {c['XO']}, {c['SP']}, {c['MINB']}, {c['PERM']}, {c.get('SEG', 8)}, {c.get('VPC', 1)}>",
  c["NWARP"] * 32 * c.get("VPC", 1))
def _segz__c(FMT, NWARP, NPAIR, EPT, KS, PERM=0, SP=1, XO=0):
 return {"FMT": FMT, "NWARP": NWARP, "NPAIR": NPAIR, "EPT": EPT, "KS": KS, "NA": 1, "XO": XO, "SP": SP, "MINB": 1,
  "PERM": PERM}
def _segz__r(FMT, FMT1, NWARP, EPT, KS=1024, SP=1):
 return {"KIND": "r", "FMT": FMT, "FMT1": FMT1, "NWARP": NWARP, "EPT": EPT, "KS": KS, "SP": SP}
def _segz__cc(NWARP, NPAIR, CAPW, KS, SP=1):
 return {"KIND": "c", "NWARP": NWARP, "NPAIR": NPAIR, "CAPW": CAPW, "KS": KS, "SP": SP}
def _segz__xx(NWARP, NPAIR, EPT, KS, SP=1, FMT=11):
 return {"KIND": "x", "NWARP": NWARP, "NPAIR": NPAIR, "EPT": EPT, "KS": KS, "SP": SP, "FMT": FMT}
def _segz__c(FMT, NWARP, NPAIR, EPT, KS, PERM=0, SP=1, XO=0):
 return {"FMT": FMT, "NWARP": NWARP, "NPAIR": NPAIR, "EPT": EPT, "KS": KS, "NA": 1, "XO": XO, "SP": SP, "MINB": 1,
  "PERM": PERM, "SEG": 8, "VPC": 1}
def _segz__yy(NWARP, NPAIR, EPT, KS, FMT=11, SP=1):
 return {"KIND": "y", "NWARP": NWARP, "NPAIR": NPAIR, "EPT": EPT, "KS": KS, "SP": SP, "FMT": FMT}
def _segz__pp(NWARP, NPAIR, CAPW, KS, SP=1):
 return {"KIND": "p", "NWARP": NWARP, "NPAIR": NPAIR, "CAPW": CAPW, "KS": KS, "SP": SP}
def _segz__cv(FMT, NWARP, NPAIR, EPT, KS, SP, VPC):
 d = _segz__c(FMT, NWARP, NPAIR, EPT, KS, 0, SP)
 d["VPC"] = VPC
 return d
_segz_PREBUILT = [_segz__c(12, 4, 1, 1, 1024, 0, 97), _segz__c(12, 8, 1, 1, 512, 0, 97), _segz__cv(12, 1, 1, 1, 128, 225, 4)]
_SEGZ_DIET = 1   # dp-proj-gemv-fix SEGK-DIET knob (segk fast-epilogue routes, m1): 0 = item31 code as scored
def _segz_build(cfgs):
 src = f"#define SEGKD {int(bool(_SEGZ_DIET))}\n" + _segz_SEG_CUDA_SRC
 cases, rcases, ccases, xcases = [], [], [], []
 for i, c in enumerate(cfgs):
  if c.get("KIND") in ("x", "y"):
   kk = "segx" if c["KIND"] == "x" else "segy"
   kn = f"{kk}<{c['NWARP']}, {c['NPAIR']}, {c['EPT']}, {c['KS']}, {c['SP']}, {c.get('FMT', 11)}>"
   xcases.append(f"    case {i}: {{ static bool a{i} = false; if (!a{i}) {{ cudaFuncSetAttribute({kn}, "
    f"cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared); a{i} = true; }} "
    f"{kn}<<<grid, {c['NWARP'] * 32}, 0, st>>>(wq_, esc_, x_, out_, ECAP, dh, ri_); break; }}")
   continue
  if c.get("KIND") in ("c", "p", "q"):
   kn = f"seg{c['KIND']}<{c['NWARP']}, {c['NPAIR']}, {c['CAPW']}, {c['KS']}, {c['SP']}>"
   ccases.append(f"    case {i}: {kn}<<<grid, {c['NWARP'] * 32}, 0, st>>>(wq_, esc_, x_, out_, dh, ri_); break;")
   continue
  if c.get("KIND") == "r":
   kn = f"segr<{c['FMT']}, {c['FMT1']}, {c['NWARP']}, {c['EPT']}, {c['KS']}, {c['SP']}>"
   rcases.append(f"    case {i}: {kn}<<<grid, {c['NWARP'] * 32}, 0, st>>>(wq_, esc_, x_, out_, ECAP, (float)s0, "
    f"(float)s1); break;")
   continue
  kn, nt = _segz__inst(c)
  cases.append(f"    case {i}: {kn}<<<grid, {nt}, 0, st>>>(wq_, esc_, x_, out_, ECAP, (float)scale, ri_, dh, (float)phr); break;")
 src += """
int seg_launch(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, double scale, int grid, int64_t rowidx,
               int dh, double phr, int64_t stream) {
  const int* ri_ = reinterpret_cast<const int*>(rowidx);
  const int4* wq_ = reinterpret_cast<const int4*>(wq);
  const int* esc_ = reinterpret_cast<const int*>(esc);
  const __nv_bfloat16* x_ = reinterpret_cast<const __nv_bfloat16*>(x);
  __nv_bfloat16* out_ = reinterpret_cast<__nv_bfloat16*>(out);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (id) {
%s
    default: return -99;
  }
  return (int)cudaGetLastError();
}
int seg_launch_r(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, double s0, double s1, int grid,
                 int64_t stream) {
  const int4* wq_ = reinterpret_cast<const int4*>(wq);
  const int* esc_ = reinterpret_cast<const int*>(esc);
  const __nv_bfloat16* x_ = reinterpret_cast<const __nv_bfloat16*>(x);
  float* out_ = reinterpret_cast<float*>(out);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (id) {
%s
    default: return -99;
  }
  return (int)cudaGetLastError();
}
int seg_launch_c(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int dh, int grid, int64_t rowidx, int64_t stream) {
  const int4* wq_ = reinterpret_cast<const int4*>(wq);
  const int* esc_ = reinterpret_cast<const int*>(esc);
  const int* ri_ = reinterpret_cast<const int*>(rowidx);
  const __nv_bfloat16* x_ = reinterpret_cast<const __nv_bfloat16*>(x);
  __nv_bfloat16* out_ = reinterpret_cast<__nv_bfloat16*>(out);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (id) {
%s
    default: return -99;
  }
  return (int)cudaGetLastError();
}
int seg_launch_x(int id, int64_t wq, int64_t esc, int64_t x, int64_t out, int ECAP, int dh, int grid, int64_t rowidx,
                 int64_t stream) {
  const int4* wq_ = reinterpret_cast<const int4*>(wq);
  const int* esc_ = reinterpret_cast<const int*>(esc);
  const int* ri_ = reinterpret_cast<const int*>(rowidx);
  const __nv_bfloat16* x_ = reinterpret_cast<const __nv_bfloat16*>(x);
  __nv_bfloat16* out_ = reinterpret_cast<__nv_bfloat16*>(out);
  cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
  switch (id) {
%s
    default: return -99;
  }
  return (int)cudaGetLastError();
}
""" % ("\n".join(cases), "\n".join(rcases), "\n".join(ccases), "\n".join(xcases))
 from torch.utils.cpp_extension import load_inline
 maj, mnr = torch.cuda.get_device_capability()
 arch = f"{maj}{mnr}"
 key = "item31_fmt11_seg_" + hashlib.sha256((src + arch).encode()).hexdigest()[:12]
 if key not in _segz__EXT:
  import tempfile
  bdir = os.path.join(tempfile.gettempdir(), key)
  os.makedirs(bdir, exist_ok=True)
  _segz__EXT[key] = load_inline(key, _segz_CPP, cuda_sources=src, build_directory=bdir, functions=["seg_launch", "seg_launch_r", "seg_launch_c", "seg_launch_x"],
   extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
   no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)
 return _segz__EXT[key]
class _segz_SegLayerC:
 def __init__(self, w, NWARP=4, NPAIR=1, SP=1, capw_mult=4, kind="c"):
  N, K = w.shape
  self.N, self.K = N, K
  self.rowidx = None
  enc = _segz_encode_c12(w)
  self.wq, meta = _segz_cta_layout(enc, NPAIR, NWARP)
  tabf, chk = (_segz_ptable, _segz_check_compliant_p) if kind in ("p", "q") else (_segz_patch_table, _segz_check_compliant)
  self.esc, self.CAPW = tabf(enc, w, NPAIR, NWARP, capw_mult)
  self.esc_cols = torch.unique(enc["esc_k"])[:64].tolist() if enc["esc_k"].numel() else []
  self.esc_rc = (enc["esc_r"], enc["esc_k"])
  if not chk(enc, w, self.esc, NPAIR, NWARP, self.CAPW):
   raise RuntimeError("S12c/p inverse (true decode + original-bit patches) != W")
  self.dh = int(enc["dh"])
  self.grid = meta["NCTA"]
  self.cfg = {"KIND": kind, "NWARP": NWARP, "NPAIR": NPAIR, "CAPW": self.CAPW, "KS": K // 8, "SP": SP}
  del enc
class _segz_SegLayerX:
 def __init__(self, w, NWARP=4, NPAIR=1, SP=1, ecap_mult=8, fmt=11, kind="x"):
  N, K = w.shape
  self.N, self.K = N, K
  pe = _segz_row_escape_counts(w, fmt)
  o = torch.argsort(pe, stable=True)
  lo, hi = o[:N // 2], o[N // 2:].flip(0)
  self.rowidx = torch.stack([lo, hi], 1).reshape(-1).to(torch.int32).contiguous()
  w = w[self.rowidx.long()].contiguous()
  y = kind == "y"
  enc = _segz_encode_x11(w, y) if fmt == 11 else _segz_encode_c12(w, y)
  self.wq, meta = _segz_cta_layout(enc, NPAIR, NWARP)
  tabf, chk = (_segz_ymask_table, _segz_check_compliant_y) if y else (_segz_xmask_table, _segz_check_compliant_x)
  self.esc, self.ECAP = tabf(enc, w, NPAIR, NWARP, ecap_mult)
  if not chk(enc, w, self.esc, NPAIR, NWARP, self.ECAP):
   raise RuntimeError("S11x/y inverse (true decode ^ original-bit masks) != W")
  NT = NWARP * 32
  self.dh = int(enc["dh"])
  self.grid = meta["NCTA"]
  self.cfg = {"KIND": kind, "NWARP": NWARP, "NPAIR": NPAIR, "EPT": (self.ECAP + NT - 1) // NT, "KS": K // 8,
   "SP": SP, "FMT": fmt}
  del enc
class _segz_SegRouter:
 def __init__(self, w32, fmt=12, fmt1=12, NWARP=4, ecap_mult=8, SP=1):
  N, K = w32.shape
  self.N, self.K = N, K
  hi = w32.to(torch.bfloat16)
  lo = (w32 - hi.float()).to(torch.bfloat16)
  self.ref = (hi.float() + lo.float()).contiguous()
  encs = []
  for plane, f in ((hi, fmt), (lo, fmt1)):
   enc = _segz_encode_blocks(plane.contiguous(), f)
   if not _segz_check_lossless(enc, plane.contiguous()):
    raise RuntimeError("seg router plane codec not bit-exact")
   encs.append(enc)
  self.wq, meta = _segz_cta_layout_planes(encs, NWARP)
  self.esc, self.ECAP = _segz_esc_table_planes(encs, ecap_mult)
  NT = NWARP * 32
  self.grid = meta["NCTA"]
  self.s0, self.s1 = float(encs[0]["scale"]), float(encs[1]["scale"])
  self.cfg = {"KIND": "r", "FMT": fmt, "FMT1": fmt1, "NWARP": NWARP, "EPT": (self.ECAP + NT - 1) // NT,
   "KS": K // 8, "SP": SP}
  self.rowidx = None
  del encs
class _segz_SegLayer:
 def __init__(self, w, fmt, NWARP, NPAIR, NA, XO, SP, ecap_mult, MINB=1, PERM=0, SEG=8, VPC=1):
  N, K = w.shape
  self.N, self.K = N, K
  self.rowidx = None
  TD = isinstance(fmt, str) and fmt[2:] in ("t", "z", "y2", "L")
  LT = isinstance(fmt, str) and fmt == "12L"
  ZP = isinstance(fmt, str) and fmt in ("12z", "12y2", "12L")
  ZP2 = isinstance(fmt, str) and fmt == "12y2"
  if TD:
   fmt = int(fmt[:2])
   SP |= 32 | (64 if (ZP and not LT) else 0) | (128 if ZP2 else 0) | (512 if LT else 0)
   assert not (SP & 1024) or ZP, "fast epilogue needs a zero-placeholder codec"
  if PERM:
   pe = _segz_row_escape_counts(w, fmt)
   o = torch.argsort(pe, stable=True)
   R = (16 // SEG) * NPAIR
   NCTA = N // R
   lo, hi = o[:N // 2], o[N // 2:].flip(0)
   perm = torch.stack([lo, hi], 1).reshape(-1)
   if R > 2:
    perm = perm.view(NCTA, R)
   self.rowidx = perm.reshape(-1).to(torch.int32).contiguous()
   w = w[self.rowidx.long()].contiguous()
  if TD:
   if LT:
    enc = _segz_encode_L12(w, SEG)
   elif ZP:
    enc = _segz_encode_z12(w, SEG)
   else:
    enc = _segz_encode_x11(w, False, SEG) if fmt == 11 else _segz_encode_c12(w, False, SEG)
   enc["esc_wpre"] = w[enc["esc_r"], enc["esc_k"]].contiguous()
   phb, phv = (0, 0.0) if ZP else _segz_true_placeholder(enc)
   self.dh, self.phr = int(enc["dh"]), float(phv)
   dec = _segz_decode_L12(enc["words"], enc["dh"]) if LT else _segz_decode_z12(enc["words"], enc["dh"]) if ZP else (
    _segz_decode_true11(enc["words"], enc["dh"]) if fmt == 11 else _segz_decode_true(enc["words"], enc["dh"]))
   lm, jm, pm = _segz__lane_maps(dec.device)
   pre = dec[:, :, lm, jm, pm // 2, pm % 2].permute(0, 2, 1, 3).reshape(N, K)
   okm = torch.ones(N, K, dtype=torch.bool, device=w.device)
   okm[enc["esc_r"], enc["esc_k"]] = False
   if not torch.equal(pre[okm], _segz__bits(w)[okm]) or not bool((pre[~okm] == phb).all()):
    raise RuntimeError("seg true-domain decode != original bits")
   del dec, pre, okm
  else:
   enc = _segz_encode_blocks(w, fmt, SEG)
   self.dh, self.phr = 0, 0.0
   if not _segz_check_lossless(enc, w):
    raise RuntimeError("seg codec round trip not bit-exact")
  self.wq, meta = _segz_cta_layout(enc, NPAIR, NWARP)
  em = ecap_mult or (16 if fmt == 12 else 32)
  self.esc, self.ECAP, cnt = _segz_esc_table(enc, NPAIR, em, (0 if ZP else _segz_true_placeholder(enc)[0]) if TD else None)
  self.esc_cols = torch.unique(enc["esc_k"])[:64].tolist() if enc["esc_k"].numel() else []
  self.esc_rc = (enc["esc_r"], enc["esc_k"])
  NT = NWARP * 32
  assert VPC == 1 or (NWARP == 1 and meta["NCTA"] % VPC == 0), "VPC"
  self.grid = meta["NCTA"] // VPC
  self.scale = 1.0 if TD else float(enc["scale"])
  self.cfg = {"FMT": fmt, "NWARP": NWARP, "NPAIR": NPAIR, "EPT": (self.ECAP + NT - 1) // NT, "KS": K // SEG,
   "NA": NA, "XO": XO, "SP": SP, "MINB": MINB, "PERM": 1 if PERM else 0, "SEG": SEG,
   "VPC": VPC}
  self.bytes = self.wq.numel() * 4 + self.esc.numel() * 4
  self.n_esc = int(enc["esc_r"].numel())
  del enc
def _segz__launch(st, L, x, out):
 if isinstance(L, _segz_SegLayerX):
  r = st["ext"].seg_launch_x(L.id, L.wq.data_ptr(), L.esc.data_ptr(), x.data_ptr(), out.data_ptr(), L.ECAP, L.dh,
   L.grid, L.rowidx.data_ptr(), torch.cuda.current_stream().cuda_stream)
  if r != 0:
   raise RuntimeError(f"seg S11x launch error {r}")
  return out
 if isinstance(L, _segz_SegLayerC):
  r = st["ext"].seg_launch_c(L.id, L.wq.data_ptr(), L.esc.data_ptr(), x.data_ptr(), out.data_ptr(), L.dh, L.grid,
   0, torch.cuda.current_stream().cuda_stream)
  if r != 0:
   raise RuntimeError(f"seg S12c launch error {r}")
  return out
 if isinstance(L, _segz_SegRouter):
  r = st["ext"].seg_launch_r(L.id, L.wq.data_ptr(), L.esc.data_ptr(), x.data_ptr(), out.data_ptr(), L.ECAP,
   L.s0, L.s1, L.grid, torch.cuda.current_stream().cuda_stream)
  if r != 0:
   raise RuntimeError(f"seg router launch error {r}")
  return out
 r = st["ext"].seg_launch(L.id, L.wq.data_ptr(), L.esc.data_ptr(), x.data_ptr(), out.data_ptr(), L.ECAP, L.scale,
  L.grid, 0 if L.rowidx is None else L.rowidx.data_ptr(), L.dh, L.phr,
  torch.cuda.current_stream().cuda_stream)
 if r != 0:
  raise RuntimeError(f"seg launch error {r}")
 return out
def _segz_prepare(weights, layers=("pooler", "qkv_gate"), fmt=12, NWARP=8, NPAIR=1, NA=1, XO=0, SP=1, ecap_mult=0, s2=True,
 per_layer=None, MINB=1, PERM=0, SEG=8, VPC=1):
 st = {"L": {}}
 for ly in layers:
  if ly not in weights:
   continue
  o = dict(fmt=fmt, NWARP=NWARP, NPAIR=NPAIR, NA=NA, XO=XO, SP=SP, ecap_mult=ecap_mult, MINB=MINB, PERM=PERM, SEG=SEG, VPC=VPC)
  o.update((per_layer or {}).get(ly, {}))
  if ly == "router":
   ro = dict(fmt=fmt, NWARP=NWARP, SP=SP)
   ro.update((per_layer or {}).get(ly, {}))
   st["L"][ly] = _segz_SegRouter(weights[ly].contiguous(), **ro)
   continue
  w = weights[ly][:_segz__ROWS.get(ly, weights[ly].shape[0])].contiguous()
  if o["fmt"] in ("11x", "12x", "11y", "12y"):
   st["L"][ly] = _segz_SegLayerX(w, NWARP=o["NWARP"], NPAIR=o["NPAIR"], SP=o["SP"], fmt=int(o["fmt"][:2]),
    kind=o["fmt"][2])
   continue
  if o["fmt"] in ("12c", "12p", "12q"):
   st["L"][ly] = _segz_SegLayerC(w, NWARP=o["NWARP"], NPAIR=o["NPAIR"], SP=o["SP"], kind=o["fmt"][2])
   continue
  st["L"][ly] = _segz_SegLayer(w, **o)
 cfgs = [L.cfg for L in st["L"].values()]
 uniq = list(_segz_PREBUILT)
 for c in cfgs:
  if c not in uniq:
   uniq.append(c)
 st["ext"] = _segz_build(uniq)
 for L in st["L"].values():
  L.id = uniq.index(L.cfg)
 if s2:
  for ly, L in st["L"].items():
   rt = isinstance(L, _segz_SegRouter)
   w = L.ref if rt else weights[ly][:L.N].contiguous()
   N, K = w.shape
   o = torch.empty(K, N, dtype=torch.float32 if rt else torch.bfloat16, device=w.device)
   e = torch.zeros(K, K, dtype=torch.bfloat16, device=w.device)
   e.fill_diagonal_(1.0)
   for k in range(K):
    _segz__launch(st, L, e[k], o[k])
   vt = torch.int32 if rt else torch.int16
   bad = int((o.view(vt) != w.t().contiguous().view(vt)).sum())
   del o, e
   if bad:
    raise RuntimeError(f"seg S2 identity mismatches {bad} ({ly})")
   if isinstance(L, (_segz_SegLayerC, _segz_SegLayerX)) or (isinstance(L, _segz_SegLayer) and L.cfg["SP"] & 32):
    bmax = torch.tensor(3.3895313892515355e38, dtype=torch.bfloat16, device=w.device)
    gcols = torch.Generator(device="cpu").manual_seed(31)
    cols = torch.unique(torch.cat([torch.arange(0, K, max(1, K // 64)),
     torch.randint(0, K, (64,), generator=gcols)])).tolist()
    for sgn in (1.0, -1.0):
     for kk in cols:
      xe = torch.zeros(1, K, dtype=torch.bfloat16, device=w.device)
      xe[0, kk] = bmax * sgn
      oo = torch.empty(1, N, dtype=torch.bfloat16, device=w.device)
      _segz__launch(st, L, xe[0], oo[0])
      ref = (xe.double() @ w.double().t()).to(torch.bfloat16)
      if not torch.equal(oo.view(torch.int16), ref.view(torch.int16)):
       raise RuntimeError(f"seg extreme-input check failed ({ly}, k={kk}, sign {sgn})")
    for kk in getattr(L, "esc_cols", [])[:64]:
     k2 = (kk + 1) % K
     for sgn in (1.0, -1.0):
      xe = torch.zeros(1, K, dtype=torch.bfloat16, device=w.device)
      xe[0, kk] = bmax * sgn
      xe[0, k2] = 1.0
      oo = torch.empty(1, N, dtype=torch.bfloat16, device=w.device)
      _segz__launch(st, L, xe[0], oo[0])
      ref = (xe.float()[:, kk:kk + 1] * w.float()[:, kk].view(1, -1) +
       xe.float()[:, k2:k2 + 1] * w.float()[:, k2].view(1, -1)).to(torch.bfloat16)
      er, ec = L.esc_rc
      rows = er[(ec == kk)].long()
      bad_e = isinstance(L, _segz_SegLayer) and \
       not torch.equal(oo[0, rows].view(torch.int16), ref[0, rows].view(torch.int16))
      d = (oo.float() - ref.float()).abs()
      bad_a = bool((d > ref.float().abs() * 2.0 ** -6 + 1e-30).any()) or bool(torch.isnan(oo.float()).any())
      if bad_e or bad_a:
       raise RuntimeError(f"seg spike-pair check failed ({ly}, k={kk})")
 torch.cuda.synchronize()
 return st
def _segz_kernel_fn(data, state):
 x = data["x"]
 ly = data["config"]["layer"]
 L = state["L"][ly]
 assert x.shape[0] == 1 and x.shape[1] == L.K and data["config"]["n"] == L.N
 if not x.is_contiguous():
  x = x.contiguous()
 out = torch.empty((1, L.N), device=x.device, dtype=torch.float32 if ly == "router" else torch.bfloat16)
 return _segz__launch(state, L, x, out)
_segz_UNIT_ROUTES = [('pooler', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('qkv_gate', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('unpooler', 1, 1, {'fmt': '12L', 'NWARP': 4, 'SP': 1025}), ('o', 1, 1, {'fmt': '12L', 'SP': 1025, 'per_layer': {'o': {'NWARP': 1, 'NPAIR': 1, 'VPC': 4}}})]
_segz__LEAF_SERVED = set()
def _segz_unit_prepare(weights, routes=None):
 st = {"L": {}, "dropped": {}, "ext": None, "W": {}}
 for layer, lo, hi, kw in (routes if routes is not None else _segz_UNIT_ROUTES):
  if not (lo == 1 and hi == 1) or layer in st["L"]:
   continue
  st["W"][layer] = weights[layer][:_segz__ROWS.get(layer, weights[layer].shape[0])]
  try:
   kw2 = {a: b for a, b in kw.items() if a != "layers"}
   s1 = _segz_prepare({layer: weights[layer]}, layers=(layer,), **kw2)
   st["L"][layer] = s1
  except Exception as e:
   st["dropped"][layer] = f"{type(e).__name__}: {e}"[:200]
 _segz__LEAF_SERVED.clear()
 _segz__LEAF_SERVED.update(st["L"].keys())
 return st
def _segz_unit_run(data, st, cfg=None):
 layer = data["config"]["layer"]
 if data["x"].shape[0] != 1 or layer not in st["W"]:
  return None
 s1 = st["L"].get(layer)
 if s1 is None:
  x = data["x"] if data["x"].is_contiguous() else data["x"].contiguous()
  return torch.nn.functional.linear(x, st["W"][layer])
 return _segz_kernel_fn(data, s1)
def _segz_owns(cfg, data):
 return data["x"].shape[0] == 1 and data["config"]["layer"] in _segz__LEAF_SERVED
import hashlib
import math
import torch
_r24_N_OUT, _r24_K_DIM = 256, 8192
_r24_RPC = 2
_r24_NCTA = _r24_N_OUT // _r24_RPC
_r24_BLOCK_WORDS = _r24_RPC * _r24_K_DIM * 3 // 4
_r24_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint4 r24_ldg(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 r24_ldx(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t r24_w(const uint4* v, int s) {
  const uint4 q = v[s >> 2];
  const int c = s & 3;
  return c == 0 ? q.x : (c == 1 ? q.y : (c == 2 ? q.z : q.w));
}
__device__ __forceinline__ float r24_f(uint32_t u) { return __uint_as_float(u); }

// NT threads; XC = 1024 / NT x chunks (8 k each) per thread; WPT = 3072 / NT uint4 W loads per thread; ECAP escapes / CTA.
// DEC 0: per-weight FP32 FMUL by 2^base; DEC 1: bf16x2 pairs, one fma.rn.bf16x2 by (2^base, 2^base) per pair, then expand.
// DIAG 1: timing diagnostic, no decode (wrong results by design).
__device__ __forceinline__ uint32_t r24_bmul(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(s), "r"(0x80008000u));
  return d;
}
template <int NT, int ECAP, int DEC, int DIAG>
__global__ void __launch_bounds__(NT) r24_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                const int* __restrict__ ek, const float* __restrict__ ew,
                                                float* __restrict__ out, float shi, float slo, uint32_t shi2, uint32_t slo2) {
  constexpr int XC = 1024 / NT;
  constexpr int WPT = 3072 / NT;
  constexpr int NWARP = NT / 32;
  __shared__ __align__(16) __nv_bfloat16 xs[8192];
  __shared__ float red[2][NWARP];
  const int t = threadIdx.x;
  const int b = blockIdx.x;
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  uint4 xv[XC];
#pragma unroll
  for (int i = 0; i < XC; ++i) xv[i] = r24_ldx(xp + t + NT * i);
  const uint4* wb = wp + (size_t)b * 3072;
  uint4 wv[WPT];
#pragma unroll
  for (int j = 0; j < WPT; ++j) wv[j] = r24_ldg(wb + j * NT + t);
  int ekv = 0;
  float ewv = 0.f;
  if (t < ECAP) {
    asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(ekv) : "l"(ek + b * ECAP + t));
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(ewv) : "l"(ew + b * ECAP + t));
  }
#pragma unroll
  for (int i = 0; i < XC; ++i) reinterpret_cast<uint4*>(xs)[t + NT * i] = xv[i];
  float ah0 = 0.f, al0 = 0.f, ah1 = 0.f, al1 = 0.f;
  uint32_t dg = 0;
#pragma unroll
  for (int i = 0; i < XC; ++i) {
    const uint32_t xw[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int s = ((i * 2 + r) * 2 + g) * 3;
        const uint32_t A = r24_w(wv, s), B = r24_w(wv, s + 1), C = r24_w(wv, s + 2);
        if (DIAG) { dg ^= A + B + C; continue; }
        uint32_t Cl;
        asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(Cl) : "r"(C << 1), "r"(C >> 3), "r"(0x80808080u));
        float h[4], l[4];
        if (DEC == 0) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t sel = ((4 + q) << 12) | (q << 8) | (q << 4) | q;
            h[q] = __fmul_rn(r24_f(__byte_perm(A, C, sel) & 0x87FF0000u), shi);
            l[q] = __fmul_rn(r24_f(__byte_perm(B, Cl, sel) & 0x87FF0000u), slo);
          }
        } else {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const uint32_t sel = p == 0 ? 0x5140u : 0x7362u;
            const uint32_t H = r24_bmul(__byte_perm(A, C, sel) & 0x87FF87FFu, shi2);
            const uint32_t L = r24_bmul(__byte_perm(B, Cl, sel) & 0x87FF87FFu, slo2);
            h[2 * p] = r24_f(H << 16); h[2 * p + 1] = r24_f(H & 0xFFFF0000u);
            l[2 * p] = r24_f(L << 16); l[2 * p + 1] = r24_f(L & 0xFFFF0000u);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int e = g * 4 + q;          // k = 8 * ci + e
          const uint32_t xx = xw[e >> 1];
          const float xf = r24_f((e & 1) ? (xx & 0xFFFF0000u) : (xx << 16));
          if (r == 0) { ah0 = __fmaf_rn(xf, h[q], ah0); al0 = __fmaf_rn(xf, l[q], al0); }
          else        { ah1 = __fmaf_rn(xf, h[q], ah1); al1 = __fmaf_rn(xf, l[q], al1); }
        }
      }
    }
  }
  float a0 = __fadd_rn(ah0, al0), a1 = __fadd_rn(ah1, al1);
  if (DIAG) a0 = r24_f(dg & 0x3FFFFFFFu);
  __syncthreads();   // xs complete
  if (t < ECAP) {
    const int k = ekv & 0xFFFF;
    const float xe = __bfloat162float(xs[k]);
    const float c = __fmul_rn(xe, ewv);
    if (ekv >> 16) a1 = __fadd_rn(a1, c); else a0 = __fadd_rn(a0, c);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a0 = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a0, o));
    a1 = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a1, o));
  }
  const int lane = t & 31, warp = t >> 5;
  if (lane == 0) { red[0][warp] = a0; red[1][warp] = a1; }
  __syncthreads();
  if (warp == 0) {
    float v0 = lane < NWARP ? red[0][lane] : 0.f;
    float v1 = lane < NWARP ? red[1][lane] : 0.f;
#pragma unroll
    for (int o = NWARP / 2; o > 0; o >>= 1) {
      v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, o));
      v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, o));
    }
    if (lane == 0) { out[b * 2] = v0; out[b * 2 + 1] = v1; }
  }
}


// v3 (MODE 1): escape table embedded after the W blocks (int2 {k | row << 16, w bits} per slot, ECAP slots per CTA);
// warp 0 holds ECAP / 32 entries per lane; ONE __syncthreads; warp 0 sums (warp partials + escapes) in a fixed tree.
template <int NT, int ECAP, int DEC>
__global__ void __launch_bounds__(NT) r24b_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                 float* __restrict__ out, float shi, float slo, uint32_t shi2, uint32_t slo2) {
  constexpr int XC = 1024 / NT;
  constexpr int WPT = 3072 / NT;
  constexpr int NWARP = NT / 32;
  constexpr int EPL = ECAP / 32;
  __shared__ __align__(16) __nv_bfloat16 xs[8192];
  __shared__ float red[2][NWARP];
  const int t = threadIdx.x;
  const int b = blockIdx.x;
  const int lane = t & 31, warp = t >> 5;
  const uint4* xp = reinterpret_cast<const uint4*>(x);
  uint4 xv[XC];
#pragma unroll
  for (int i = 0; i < XC; ++i) xv[i] = r24_ldx(xp + t + NT * i);
  const uint4* wb = wp + (size_t)b * 3072;
  uint4 wv[WPT];
#pragma unroll
  for (int j = 0; j < WPT; ++j) wv[j] = r24_ldg(wb + j * NT + t);
  uint32_t ekv[EPL], ewv[EPL];
  if (warp == 0) {
    const uint2* et = reinterpret_cast<const uint2*>(wp + 128 * 3072) + b * ECAP;
#pragma unroll
    for (int u = 0; u < EPL; ++u)
      asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(ekv[u]), "=r"(ewv[u]) : "l"(et + u * 32 + lane));
  }
#pragma unroll
  for (int i = 0; i < XC; ++i) reinterpret_cast<uint4*>(xs)[t + NT * i] = xv[i];
  float ah0 = 0.f, al0 = 0.f, ah1 = 0.f, al1 = 0.f;
#pragma unroll
  for (int i = 0; i < XC; ++i) {
    const uint32_t xw[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int s = ((i * 2 + r) * 2 + g) * 3;
        const uint32_t A = r24_w(wv, s), B = r24_w(wv, s + 1), C = r24_w(wv, s + 2);
        uint32_t Cl;
        asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(Cl) : "r"(C << 1), "r"(C >> 3), "r"(0x80808080u));
        float h[4], l[4];
        if (DEC == 0) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t sel = ((4 + q) << 12) | (q << 8) | (q << 4) | q;
            h[q] = __fmul_rn(r24_f(__byte_perm(A, C, sel) & 0x87FF0000u), shi);
            l[q] = __fmul_rn(r24_f(__byte_perm(B, Cl, sel) & 0x87FF0000u), slo);
          }
        } else {
#pragma unroll
          for (int p = 0; p < 2; ++p) {
            const uint32_t sel = p == 0 ? 0x5140u : 0x7362u;
            const uint32_t H = r24_bmul(__byte_perm(A, C, sel) & 0x87FF87FFu, shi2);
            const uint32_t L = r24_bmul(__byte_perm(B, Cl, sel) & 0x87FF87FFu, slo2);
            h[2 * p] = r24_f(H << 16); h[2 * p + 1] = r24_f(H & 0xFFFF0000u);
            l[2 * p] = r24_f(L << 16); l[2 * p + 1] = r24_f(L & 0xFFFF0000u);
          }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int e = g * 4 + q;
          const uint32_t xx = xw[e >> 1];
          const float xf = r24_f((e & 1) ? (xx & 0xFFFF0000u) : (xx << 16));
          if (r == 0) { ah0 = __fmaf_rn(xf, h[q], ah0); al0 = __fmaf_rn(xf, l[q], al0); }
          else        { ah1 = __fmaf_rn(xf, h[q], ah1); al1 = __fmaf_rn(xf, l[q], al1); }
        }
      }
    }
  }
  float a0 = __fadd_rn(ah0, al0), a1 = __fadd_rn(ah1, al1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a0 = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a0, o));
    a1 = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a1, o));
  }
  if (lane == 0) { red[0][warp] = a0; red[1][warp] = a1; }
  __syncthreads();   // red + xs complete
  if (warp == 0) {
    float v0 = lane < NWARP ? red[0][lane] : 0.f;
    float v1 = lane < NWARP ? red[1][lane] : 0.f;
#pragma unroll
    for (int u = 0; u < EPL; ++u) {
      const float c = __fmul_rn(__bfloat162float(xs[ekv[u] & 0xFFFF]), r24_f(ewv[u]));
      if (ekv[u] >> 16) v1 = __fadd_rn(v1, c); else v0 = __fadd_rn(v0, c);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, o));
      v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, o));
    }
    if (lane == 0) { *reinterpret_cast<float2*>(out + b * 2) = make_float2(v0, v1); }
  }
}


// MODE 2 (r24t): tensor-core "diagonal" GEMV. Per warp-chunk of 128 k: mma.m16n8k16 with A row i = (row r = i >> 3,
// segment g = i & 7) = W[r][base + 16 g + kk], B column n = x[base + 16 n + kk]; only the diagonal C[(r, g)][g] is used
// (lane 4 g + (g >> 1)). Weights decode straight into bf16x2 A fragments (PRMT + LOP3 + fma.rn.bf16x2 by 2^base, exact,
// zero-preserving); hi and lo into separate FP32 accumulators. Escapes as MODE 1 (warp 0, after the single barrier).
__device__ __forceinline__ void r24_mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NT, int ECAP, int NACC>
__global__ void __launch_bounds__(NT) r24t_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                 float* __restrict__ out, uint32_t shi2, uint32_t slo2) {
  constexpr int NWARP = NT / 32;
  constexpr int CPW = 64 / NWARP;          // 128-k chunks per warp
  constexpr int WPL = CPW * 6 / 4;         // uint4 per lane
  constexpr int EPL = ECAP / 32;
  __shared__ __align__(16) __nv_bfloat16 xs[8192];
  __shared__ float red[2][NWARP];
  const int t = threadIdx.x;
  const int b = blockIdx.x;
  const int lane = t & 31, warp = t >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const uint32_t* xw32 = reinterpret_cast<const uint32_t*>(x);
  uint32_t xb[CPW][2];
#pragma unroll
  for (int u = 0; u < CPW; ++u) {
    const int k = (warp * CPW + u) * 128 + g * 16 + 2 * t4;
    asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(xb[u][0]) : "l"(xw32 + (k >> 1)));
    asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(xb[u][1]) : "l"(xw32 + ((k + 8) >> 1)));
  }
  const uint4* wb = wp + ((size_t)(b * NWARP + warp) * WPL) * 32 + lane;
  uint4 wv[WPL];
#pragma unroll
  for (int j = 0; j < WPL; ++j) wv[j] = r24_ldg(wb + j * 32);
  uint32_t ekv[EPL], ewv[EPL];
  if (warp == 0) {
    const uint2* et = reinterpret_cast<const uint2*>(wp + 128 * 3072) + b * ECAP;
#pragma unroll
    for (int u = 0; u < EPL; ++u)
      asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(ekv[u]), "=r"(ewv[u]) : "l"(et + u * 32 + lane));
    // x -> smem for the escape pass (warp 0 only; 16 KB, L2-resident by now)
  }
  {
    const uint4* xp = reinterpret_cast<const uint4*>(x);
#pragma unroll
    for (int i = 0; i < 1024 / NT; ++i) reinterpret_cast<uint4*>(xs)[t + NT * i] = __ldg(xp + t + NT * i);
  }
  float ah[NACC][4], al[NACC][4];
#pragma unroll
  for (int n = 0; n < NACC; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) { ah[n][e] = 0.f; al[n][e] = 0.f; }
#pragma unroll
  for (int u = 0; u < CPW; ++u) {
    uint32_t ahf[4], alf[4];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int s = u * 6 + p * 3;
      const uint32_t A = r24_w(wv, s), B = r24_w(wv, s + 1), C = r24_w(wv, s + 2);
      uint32_t Cl;
      asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(Cl) : "r"(C << 1), "r"(C >> 3), "r"(0x80808080u));
      // group p: weights (r0,k) (r0,k+1) (r1,k) (r1,k+1) with k = 2 t4 + 8 p  -> a[0 + 2p] = r0 pair, a[1 + 2p] = r1 pair
      ahf[2 * p]     = r24_bmul(__byte_perm(A, C, 0x5140u) & 0x87FF87FFu, shi2);
      ahf[2 * p + 1] = r24_bmul(__byte_perm(A, C, 0x7362u) & 0x87FF87FFu, shi2);
      alf[2 * p]     = r24_bmul(__byte_perm(B, Cl, 0x5140u) & 0x87FF87FFu, slo2);
      alf[2 * p + 1] = r24_bmul(__byte_perm(B, Cl, 0x7362u) & 0x87FF87FFu, slo2);
    }
    // mma A regs: a0 = (row g, k 2t4..+1) a1 = (row g+8, ...) a2 = (row g, k +8) a3 = (row g+8, k +8)
    const uint32_t ha[4] = {ahf[0], ahf[1], ahf[2], ahf[3]};
    const uint32_t la[4] = {alf[0], alf[1], alf[2], alf[3]};
    r24_mma(ah[u % NACC], ha, xb[u][0], xb[u][1]);
    r24_mma(al[u % NACC], la, xb[u][0], xb[u][1]);
  }
#pragma unroll
  for (int n = 1; n < NACC; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) { ah[0][e] = __fadd_rn(ah[0][e], ah[n][e]); al[0][e] = __fadd_rn(al[0][e], al[n][e]); }
  const bool diag = (t4 == (g >> 1));
  const int c = g & 1;
  float a0 = diag ? __fadd_rn(c ? ah[0][1] : ah[0][0], c ? al[0][1] : al[0][0]) : 0.f;
  float a1 = diag ? __fadd_rn(c ? ah[0][3] : ah[0][2], c ? al[0][3] : al[0][2]) : 0.f;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a0 = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a0, o));
    a1 = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a1, o));
  }
  if (lane == 0) { red[0][warp] = a0; red[1][warp] = a1; }
  __syncthreads();
  if (warp == 0) {
    float v0 = lane < NWARP ? red[0][lane] : 0.f;
    float v1 = lane < NWARP ? red[1][lane] : 0.f;
#pragma unroll
    for (int u = 0; u < EPL; ++u) {
      const float cc = __fmul_rn(__bfloat162float(xs[ekv[u] & 0xFFFF]), r24_f(ewv[u]));
      if (ekv[u] >> 16) v1 = __fadd_rn(v1, cc); else v0 = __fadd_rn(v0, cc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, o));
      v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, o));
    }
    if (lane == 0) { *reinterpret_cast<float2*>(out + b * 2) = make_float2(v0, v1); }
  }
}

void r24_launch(torch::Tensor wp, torch::Tensor x, torch::Tensor ek, torch::Tensor ew, torch::Tensor out,
                double shi, double slo, int64_t shi2, int64_t slo2, int64_t nt, int64_t ecap, int64_t dec, int64_t diag) {
  auto st = at::cuda::getCurrentCUDAStream();
  const uint4* w = reinterpret_cast<const uint4*>(wp.data_ptr<int>());
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const int* k = ek.data_ptr<int>();
  const float* e = ew.data_ptr<float>();
  float* o = out.data_ptr<float>();
  const float a = (float)shi, c = (float)slo;
#define R24B_CASE(NT_, EC_, DEC_) if (nt == NT_ && ecap == EC_ && dec == DEC_ && diag == 2) { r24b_kernel<NT_, EC_, DEC_><<<128, NT_, 0, st>>>(w, xp, o, a, c, (uint32_t)shi2, (uint32_t)slo2); return; }
#define R24T_CASE(NT_, EC_, NA_) if (nt == NT_ && ecap == EC_ && dec == NA_ && diag == 3) { r24t_kernel<NT_, EC_, (NA_ > 0 ? NA_ : 1)><<<128, NT_, 0, st>>>(w, xp, o, (uint32_t)shi2, (uint32_t)slo2); return; }
#define R24_CASE(NT_, EC_, DEC_, DIAG_) if (DIAG_ == 3) { R24T_CASE(NT_, EC_, DEC_) } else if (DIAG_ == 2) { R24B_CASE(NT_, EC_, DEC_) } else if (nt == NT_ && ecap == EC_ && dec == DEC_ && diag == DIAG_) { r24_kernel<NT_, EC_, DEC_, DIAG_><<<128, NT_, 0, st>>>(w, xp, k, e, o, a, c, (uint32_t)shi2, (uint32_t)slo2); return; }
  @@CASES@@
#undef R24_CASE
#undef R24B_CASE
#undef R24T_CASE
  TORCH_CHECK(false, "r24: no case");
}
'''
_r24_CPP_SRC = ("void r24_launch(torch::Tensor wp, torch::Tensor x, torch::Tensor ek, torch::Tensor ew, torch::Tensor out, "
 "double shi, double slo, int64_t shi2, int64_t slo2, int64_t nt, int64_t ecap, int64_t dec, int64_t diag);")
_r24_CASES = [(1024, 64, 1, 0)]
_r24_EXT = None
_r24_EXTS = {}
_r24_VERBOSE = False
def _r24_ext():
 global _r24_EXT
 key = tuple(sorted(_r24_CASES))
 _r24_EXT = _r24_EXTS.get(key)
 if _r24_EXT is None:
  assert all(c[1] <= c[0] or c[3] >= 2 for c in _r24_CASES)
  from torch.utils.cpp_extension import load_inline
  src = _r24_CUDA_SRC.replace("@@CASES@@", "\n  ".join("R24_CASE(%d, %d, %d, %d)" % tuple(c) for c in _r24_CASES))
  src = "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n" + src
  cap = torch.cuda.get_device_capability()
  arch = f"{cap[0]}{cap[1]}" + ("a" if cap[0] >= 9 else "")
  name = "item31_r24_" + hashlib.sha256((src + arch).encode()).hexdigest()[:12]
  _r24_EXT = load_inline(name, _r24_CPP_SRC, cuda_sources=src, functions=["r24_launch"],
   extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
   verbose=_r24_VERBOSE)
  _r24_EXTS[key] = _r24_EXT
 return _r24_EXT
def _r24_bf16_bits(t):
 return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def _r24_window(e, nz, width=15):
 """base b maximizing #nonzero with b+1 <= e <= b+width."""
 h = torch.bincount(e[nz].flatten().long(), minlength=256).double()
 cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=h.device), h.cumsum(0)])
 b = torch.arange(0, 256 - width, device=h.device)
 cov = cs[b + 1 + width] - cs[b + 1]
 return int(torch.argmax(cov))
def _r24_encode(W, ecap=64):
 """W FP32 [256, 8192] -> dict(wp int32 [128*12288], ek int32 [128, ecap], ew f32 [128, ecap], shi, slo, nesc).
    Raises if not representable (escape overflow or base > 127)."""
 assert W.dtype == torch.float32 and tuple(W.shape) == (_r24_N_OUT, _r24_K_DIM)
 W = W.contiguous()
 assert bool(torch.isfinite(W).all()), "non-finite weights"
 dev = W.device
 hi = W.to(torch.bfloat16)
 lo = (W - hi.float()).to(torch.bfloat16)
 hb, lb = _r24_bf16_bits(hi), _r24_bf16_bits(lo)
 eh, el = (hb >> 7) & 0xFF, (lb >> 7) & 0xFF
 nzh, nzl = (hb & 0x7FFF) != 0, (lb & 0x7FFF) != 0
 bh = _r24_window(eh, nzh)
 bl = _r24_window(el, nzl) if bool(nzl.any()) else 0
 if bh > 127 or bl > 127:
  raise RuntimeError(f"r24: window base too large ({bh}, {bl})")
 ch, cl = eh - bh, el - bl
 okh = ~nzh | ((ch >= 1) & (ch <= 15))
 okl = ~nzl | ((cl >= 1) & (cl <= 15))
 esc = ~(okh & okl)
 esc = esc | (~nzh & nzl)
 zh = esc | ~nzh
 zl = esc | ~nzl
 ch = torch.where(zh, torch.zeros_like(ch), ch)
 cl = torch.where(zl, torch.zeros_like(cl), cl)
 sh = torch.where(zh, torch.zeros_like(hb), (hb >> 15) & 1)
 sl = torch.where(zl, torch.zeros_like(lb), (lb >> 15) & 1)
 mh = torch.where(zh, torch.zeros_like(hb), hb & 0x7F)
 ml = torch.where(zl, torch.zeros_like(lb), lb & 0x7F)
 A = ((ch & 1) << 7) | mh
 B = ((cl & 1) << 7) | ml
 C = (sh << 7) | (sl << 6) | (((cl >> 1) & 7) << 3) | ((ch >> 1) & 7)
 dh = torch.where(zh, torch.zeros_like(hb), (sh << 15) | ((ch + bh) << 7) | mh)
 dl = torch.where(zl, torch.zeros_like(lb), (sl << 15) | ((cl + bl) << 7) | ml)
 ne = ~esc
 if not bool(((dh == (hb & torch.where(nzh, 0xFFFF, 0))) | ~ne).all()) or not bool(((dl == (lb & torch.where(nzl, 0xFFFF, 0))) | ~ne).all()):
  raise RuntimeError("r24: codec not exact")
 def words(P):
  P = P.to(torch.int64).view(_r24_NCTA, 2, 1024, 2, 4)
  return (P[..., 0] | (P[..., 1] << 8) | (P[..., 2] << 16) | (P[..., 3] << 24))
 WA, WB, WC = words(A), words(B), words(C)
 S = torch.stack([WA, WB, WC], dim=-1)
 idx = torch.nonzero(esc)
 nesc = idx.shape[0]
 cta = idx[:, 0] // 2
 cnt = torch.bincount(cta, minlength=_r24_NCTA)
 if nesc and int(cnt.max()) > ecap:
  raise RuntimeError(f"r24: {int(cnt.max())} escapes in one CTA > {ecap}")
 ek = torch.zeros(_r24_NCTA, ecap, dtype=torch.int32, device=dev)
 ew = torch.zeros(_r24_NCTA, ecap, dtype=torch.float32, device=dev)
 if nesc:
  order = torch.argsort(cta * 10 ** 7 + idx[:, 0] % 2 * 10 ** 6 + idx[:, 1], stable=True)
  idx = idx[order]
  cta = cta[order]
  start = torch.cumsum(cnt, 0) - cnt
  slot = torch.arange(nesc, device=dev) - start[cta]
  ek[cta, slot] = (idx[:, 1] | ((idx[:, 0] % 2) << 16)).to(torch.int32)
  ew[cta, slot] = W[idx[:, 0], idx[:, 1]]
 return dict(S=S, Pbytes=(A.to(torch.int64), B.to(torch.int64), C.to(torch.int64)), ek=ek.contiguous(), ew=ew.contiguous(), shi=2.0 ** bh, slo=2.0 ** bl, bh=bh, bl=bl,
  nesc=nesc, emax=int(cnt.max()) if nesc else 0, ecap=ecap, packs={})
def _r24_pack(enc, NT):
 if NT in enc["packs"]:
  return enc["packs"][NT]
 XC = 1024 // NT
 S = enc["S"]
 S = S.view(_r24_NCTA, 2, XC, NT, 2, 3)
 S = S.permute(0, 3, 2, 1, 4, 5).contiguous()
 S = S.view(_r24_NCTA, NT, 3072 // NT, 4)
 S = S.permute(0, 2, 1, 3).contiguous()
 wp = S.view(-1).to(torch.int64)
 wp = torch.where(wp >= 2 ** 31, wp - 2 ** 32, wp).to(torch.int32)
 et = torch.stack([enc["ek"], enc["ew"].view(torch.int32)], dim=-1).reshape(-1)
 wp = torch.cat([wp, et]).contiguous()
 enc["packs"][NT] = wp
 return wp
def _r24_pack_t(enc, NT):
 key = ("t", NT)
 if key in enc["packs"]:
  return enc["packs"][key]
 NWARP = NT // 32
 CPW = 64 // NWARP
 S = enc["S"]
 planes = []
 for w in range(3):
  Bt = enc["Pbytes"][w]
  v = Bt.view(_r24_NCTA, 2, 64, 8, 2, 4, 2)
  v = v.permute(0, 2, 3, 5, 4, 1, 6)
  word = v[..., 0, 0] | (v[..., 0, 1] << 8) | (v[..., 1, 0] << 16) | (v[..., 1, 1] << 24)
  planes.append(word)
 Wd = torch.stack(planes, dim=-1)
 Wd = Wd.view(_r24_NCTA, NWARP, CPW, 32, 6)
 Wd = Wd.permute(0, 1, 3, 2, 4).reshape(_r24_NCTA, NWARP, 32, CPW * 6 // 4, 4)
 Wd = Wd.permute(0, 1, 3, 2, 4).contiguous().view(-1)
 wp = torch.where(Wd >= 2 ** 31, Wd - 2 ** 32, Wd).to(torch.int32)
 et = torch.stack([enc["ek"], enc["ew"].view(torch.int32)], dim=-1).reshape(-1)
 wp = torch.cat([wp, et]).contiguous()
 enc["packs"][key] = wp
 return wp
def _r24_run(x, enc, NT=1024, DEC=1, DIAG=0):
 if not x.is_contiguous():
  x = x.contiguous()
 out = torch.empty((1, _r24_N_OUT), dtype=torch.float32, device=x.device)
 st = enc["ext"] if "ext" in enc else _r24_ext()
 st.r24_launch(_r24_pack_t(enc, NT) if DIAG == 3 else _r24_pack(enc, NT), x, enc["ek"], enc["ew"], out, enc["shi"], enc["slo"],
  ((enc["bh"] + 127) << 7) * 0x10001, ((enc["bl"] + 127) << 7) * 0x10001, NT, enc["ecap"], DEC, DIAG)
 return out
def _r24_selfcheck(enc, NT, DEC, MODE=0):
 """Kernel vs the codec's exact semantics: one-hot power-of-two rows at escape + random + extreme columns bit-exact
    (a*(hi+lo) or a*W), dense rows rel-L2 <= 1e-6 vs FP64 (hi+lo), 3 replays bit-identical. False on any miss."""
 W = enc["W"]
 dev = W.device
 hi = W.to(torch.bfloat16).double()
 lo = (W - W.to(torch.bfloat16).float()).to(torch.bfloat16).double()
 cols = set(torch.randperm(_r24_K_DIM, generator=torch.Generator().manual_seed(11))[:24].tolist())
 ekc = (enc["ek"] & 0xFFFF)[enc["ew"] != 0]
 cols |= set(ekc[:40].tolist())
 cols |= set(torch.argsort(W.abs().max(0).values, descending=True)[:4].tolist())
 cols = sorted(cols)
 for a in (1.0, -(2.0 ** 100), 2.0 ** -100):
  X = torch.zeros(len(cols), _r24_K_DIM, dtype=torch.bfloat16, device=dev)
  X[torch.arange(len(cols), device=dev), torch.tensor(cols, device=dev)] = a
  Y = torch.cat([_r24_run(X[i:i + 1], enc, NT, DEC, (0, 2, 3)[MODE]) for i in range(len(cols))])
  ci = torch.tensor(cols, device=dev)
  Eh = (a * (hi[:, ci] + lo[:, ci])).t().float()
  Ew = (a * W.double()[:, ci]).t().float()
  if not bool(((Y == Eh) | (Y == Ew)).all()):
   return False
 g = torch.Generator(device=dev).manual_seed(4243)
 xd = torch.randn(1, _r24_K_DIM, generator=g, device=dev).to(torch.bfloat16)
 ys = [_r24_run(xd, enc, NT, DEC, (0, 2, 3)[MODE]) for _ in range(3)]
 ref = xd.double() @ (hi + lo).t()
 if not bool(torch.isfinite(ys[0]).all()) or float((ys[0].double() - ref).norm() / ref.norm()) > 1e-6:
  return False
 return all(torch.equal(ys[0].view(torch.int32), y.view(torch.int32)) for y in ys[1:])
def _r24_unit_prepare(weights, routes):
 """routes: [(layer, lo, hi, cfg)], cfg {'NT': 1024, 'DEC': 1}; only router m1 is served (lo = hi = 1)."""
 W = weights["router"].contiguous()
 cfgs = []
 for ly, lo, hi, cfg in routes:
  assert ly == "router" and lo == 1 and hi == 1, "r24 serves router m1 only"
  cfgs.append((int(cfg.get("NT", 1024)), int(cfg.get("DEC", 1)), int(cfg.get("MODE", 0))))
 enc = None
 for ecap in (64, 256, 1024):
  try:
   enc = _r24_encode(W, ecap)
   break
  except RuntimeError as e:
   if "escapes in one CTA" not in str(e):
    raise
 if enc is None:
  raise RuntimeError("r24: escape table overflow")
 enc["W"] = W
 _r24_CASES[:] = sorted({(nt, enc["ecap"], dec, (0, 2, 3)[mode]) for nt, dec, mode in cfgs})
 enc["ext"] = _r24_ext()
 for nt, dec, mode in cfgs:
  if mode == 2:
   _r24_pack_t(enc, nt)
  else:
   _r24_pack(enc, nt)
  if not _r24_selfcheck(enc, nt, dec, mode):
   raise RuntimeError(f"r24: self-check failed NT={nt} DEC={dec} MODE={mode}")
 torch.cuda.synchronize()
 return {"enc": enc, "info": {k: enc[k] for k in ("bh", "bl", "nesc", "emax", "ecap")}}
def _r24_unit_run(data, st, cfg):
 x = data["x"]
 if data["config"]["layer"] != "router" or x.shape[0] != 1 or x.shape[1] != _r24_K_DIM:
  return None
 return _r24_run(x, st["enc"], int(cfg.get("NT", 1024)), int(cfg.get("DEC", 1)), (0, 2, 3)[int(cfg.get("MODE", 0))])
_C6T5_ROUTES = [('_r24_', 'router', 1, 1, {'NT': 1024, 'DEC': 1, 'MODE': 2}), ('_segz_', 'pooler', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('_segz_', 'qkv_gate', 1, 1, {'fmt': '12L', 'NWARP': 8, 'SP': 1025}), ('_segz_', 'unpooler', 1, 1, {'fmt': '12L', 'NWARP': 4, 'SP': 1025}), ('_segz_', 'o', 1, 1, {'fmt': '12L', 'SP': 1025, 'per_layer': {'o': {'NWARP': 1, 'NPAIR': 1, 'VPC': 4}}})]
_C6T5_PREP = {'_segz_': _segz_unit_prepare, '_r24_': _r24_unit_prepare}
_C6T5_RUN = {'_segz_': _segz_unit_run, '_r24_': _r24_unit_run}
_C6T5_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
def _c6t5_route(layer, m):
 for pre, ly, lo, hi, cfg in _C6T5_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C6T5_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C6T5_PREP.items():
  mine = [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C6T5_ROUTES if p == pre]
  try:
   st["units"][pre] = prep(weights, mine)
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 r = _c6t5_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _C6T5_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _C6T5_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c6t5_route(layer, m)
 return ("C6T5:" + r[0]) if r is not None else str(_C6T5_BASE_ROUTE(layer, m))
_C6T5_BASE_GEMM = gemm
def gemm(state, layer, x, n=None):
 if "units" not in state:
  return _C6T5_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C6T5_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
_C6T9_BASE_PREPARE = prepare
_C6T9_BASE_KERNEL = kernel_fn
_C6T9_BASE_ROUTE = route
_C6T9_BASE_GEMM = gemm
_smwz_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {  // internal linkage: no symbol clash with other extension modules
struct ZA { const int4* w; const __nv_bfloat16* x; const int* esc; __nv_bfloat16* out; long long s_str, cta_str, warp_str; int m, N, K, rec; uint32_t lua, lub; };
__device__ __forceinline__ void cpa16(uint32_t d, const void* s, int n) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(n) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t p) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p)); }
__device__ __forceinline__ void ldsm2(uint32_t& a, uint32_t& b, uint32_t p) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(p)); }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void lds128(uint4& d, uint32_t p) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "r"(p) : "memory"); }
__device__ __forceinline__ uint32_t wsel(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// MT n8 token tiles, R 16-row tiles per warp, WR x WK warps (K split), NSTEP 64-k steps per warp, PF ring stages,
// PART: m < 8 MT allowed (x rows >= m zero-filled by cp.async src-size 0)
template <int MT, int R, int WR, int WK, int NSTEP, int PF, int PART>
__global__ void __launch_bounds__(WR * WK * 32, 1) zk(const ZA a) {
  constexpr int NW = WR * WK, NT = NW * 32, RB = WR * R * 16, MTOK = MT * 8, RBP = RB + 4, WST = R * 1536, STG = WST + MTOK * 128;
  constexpr int RING = NW * PF * STG, REDB = WK * MTOK * RBP * 4, KK = WK * NSTEP * 64;
  static_assert(PF >= 2 && PF <= NSTEP && NSTEP <= 16 && R <= 3, "cfg");
  extern __shared__ __align__(128) unsigned char smem[];
  float* red = (float*)smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wr = warp % WR, wk = warp / WR, bx = blockIdx.x, m = a.m;
  int* myel = (int*)(smem + (RING > REDB ? RING : REDB)) + warp * a.rec;
  const uint32_t ring_s = (uint32_t)__cvta_generic_to_shared(smem) + warp * (PF * STG);
  const int xr = lane >> 3, xc = lane & 7, ulim = (m - xr + 3) >> 2;
  const __nv_bfloat16* xsrc = a.x + (size_t)xr * KK + wk * 64 + xc * 8;
  const __nv_bfloat16* xsrc0 = a.x + wk * 64 + xc * 8;
  const uint32_t xd0 = ring_s + WST + xr * 128 + ((xc ^ xr) << 4), xd1 = ring_s + WST + xr * 128 + ((xc ^ (xr + 4)) << 4);
  const int4* wcur = a.w + (bx * a.cta_str + warp * a.warp_str) * 96 + lane;
  auto issue = [&](int st) {
    const uint32_t so = (st % PF) * STG;
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int q = 0; q < 3; ++q) cpa16(ring_s + so + (j * 3 + q) * 512 + lane * 16, wcur + j * 96 + q * 32, 16);
    wcur += a.s_str * 96;
#pragma unroll
    for (int u = 0; u < MTOK / 4; ++u) {
      const bool ok = !PART || u < ulim;
      cpa16((u & 1 ? xd1 : xd0) + so + u * 512, (ok ? xsrc + (size_t)u * 4 * KK : xsrc0) + st * (WK * 64), ok ? 16 : 0);
    }
  };
  {
    const uint32_t es = (uint32_t)__cvta_generic_to_shared(myel);
    for (int i = lane; i < a.rec / 4; i += 32) cpa16(es + i * 16, a.esc + ((size_t)bx * NW + warp) * a.rec + i * 4, 16);
  }
#pragma unroll
  for (int p = 0; p < PF - 1; ++p) { issue(p); asm volatile("cp.async.commit_group;" ::: "memory"); }
  float acc[R][MT][4];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][t][e] = 0.f;
  const int lr = lane & 7, lm = lane >> 3, g8 = lane >> 2, t4 = lane & 3;
  const uint32_t lsm = ring_s + WST + ((lm >> 1) * 8 + lr) * 128 + (((lm & 1) ^ lr) << 4);
  const uint32_t lsm2 = ring_s + WST + ((MT - 1) * 8 + lr) * 128 + (((lm & 1) ^ lr) << 4);
  int ei = 0, ecnt = 0;
  uint32_t nxt = 0xFFFFFFFFu, nx2 = 0xFFFFFFFFu;
#pragma unroll
  for (int s = 0; s < NSTEP; ++s) {
    __syncwarp();
    if (s + PF - 1 < NSTEP) issue(s + PF - 1);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group %0;" :: "n"(PF - 1) : "memory");
    __syncwarp();
    if (s == 0) { ecnt = myel[0]; nxt = ecnt > 0 ? (uint32_t)myel[4] : 0xFFFFFFFFu; nx2 = ecnt > 1 ? (uint32_t)myel[5] : 0xFFFFFFFFu; }
    const uint32_t ws_ = ring_s + (s % PF) * STG;
    uint4 cur[R][3];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int q = 0; q < 3; ++q) lds128(cur[j][q], ws_ + (j * 3 + q) * 512 + lane * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b[MT][2];
#pragma unroll
      for (int t = 0; t + 1 < MT; t += 2) ldsm4(b[t][0], b[t][1], b[t + 1][0], b[t + 1][1], (lsm ^ (i << 5)) + (s % PF) * STG + t * 1024);
      if (MT & 1) ldsm2(b[MT - 1][0], b[MT - 1][1], (lsm2 ^ (i << 5)) + (s % PF) * STG);
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const uint32_t la = wsel(cur[j][0], i), lb = wsel(cur[j][1], i), p = wsel(cur[j][2], i), T = p & 0x77777777u;
        // S12L exact-zero decode (escape code 0 -> 0x0000), hi bytes by PRMT table lookup
        const uint32_t ha = __byte_perm(a.lua, a.lub, T) | (p & 0x80808080u), hb = __byte_perm(a.lua, a.lub, T >> 16) | ((p << 4) & 0x80808080u);
        uint32_t a0 = __byte_perm(la, ha, 0x5140), a1 = __byte_perm(la, ha, 0x7362), a2 = __byte_perm(lb, hb, 0x5140), a3 = __byte_perm(lb, hb, 0x7362);
        // escapes: the owner lane ORs the ORIGINAL bf16 bits into its 0x0000 half -> the MMA multiplies x by w_orig
        while ((nxt >> 24) == (uint32_t)((s << 4) | (i << 2) | j)) {   // nx2: next entry already in a register
          const uint32_t v = ((nxt & 0xFFFFu) << ((nxt >> 12) & 16u)) & (lane == (int)((nxt >> 19) & 31u) ? 0xFFFFFFFFu : 0u);
          const uint32_t rg = (nxt >> 17) & 3u;
          a0 |= rg == 0 ? v : 0u; a1 |= rg == 1 ? v : 0u; a2 |= rg == 2 ? v : 0u; a3 |= rg == 3 ? v : 0u;
          ++ei;
          nxt = nx2;
          nx2 = ei + 1 < ecnt ? (uint32_t)myel[5 + ei] : 0xFFFFFFFFu;
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) mma(acc[j][t], a0, a1, a2, a3, b[t][0], b[t][1]);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float* q = red + (wk * MTOK + t * 8 + 2 * t4) * RBP + (wr * R + j) * 16 + g8;
      q[0] = acc[j][t][0]; q[RBP] = acc[j][t][1]; q[8] = acc[j][t][2]; q[RBP + 8] = acc[j][t][3];
    }
  __syncthreads();
  for (int e = tid; e < RB * MTOK; e += NT) {
    const int r = e % RB, n = e / RB;
    if (n < m) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += red[(w * MTOK + n) * RBP + r];
      a.out[(size_t)n * a.N + bx * RB + r] = __float2bfloat16_rn(sum);
    }
  }
}
template <int MT, int R, int WR, int WK, int NSTEP, int PF, int PART>
int zl(const ZA& a, int q) {
  constexpr int NW = WR * WK, RB = WR * R * 16, RING = NW * PF * (R * 1536 + MT * 1024), REDB = WK * MT * 8 * (RB + 4) * 4;
  const int smem = (RING > REDB ? RING : REDB) + NW * a.rec * 4;
  if (q == 1) return smem;
  if (q == 5 || q == 6) { cudaFuncAttributes f; cudaFuncGetAttributes(&f, zk<MT, R, WR, WK, NSTEP, PF, PART>); return q == 5 ? f.numRegs : (int)f.localSizeBytes; }
  static int mx = 0;
  if (smem > mx) { cudaFuncSetAttribute(zk<MT, R, WR, WK, NSTEP, PF, PART>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); mx = smem; }
  if (a.m > MT * 8 || a.m < 1 || (!PART && a.m != MT * 8) || a.K != WK * NSTEP * 64 || a.N % RB) return -97;
  zk<MT, R, WR, WK, NSTEP, PF, PART><<<a.N / RB, NW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(a);
  return (int)cudaGetLastError();
}
}  // namespace
int smwz_run(int64_t inst, torch::Tensor w, torch::Tensor x, torch::Tensor esc, torch::Tensor out, int64_t s_str, int64_t cta_str,
             int64_t warp_str, int64_t rec, int64_t lua, int64_t lub, int64_t N, int64_t q) {
  ZA a{(const int4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (const int*)esc.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
       s_str, cta_str, warp_str, (int)x.size(0), (int)N, (int)x.size(1), (int)rec, (uint32_t)lua, (uint32_t)lub};
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
_smwz_CPP = ("int smwz_run(int64_t inst, torch::Tensor w, torch::Tensor x, torch::Tensor esc, torch::Tensor out, int64_t s_str, "
 "int64_t cta_str, int64_t warp_str, int64_t rec, int64_t lua, int64_t lub, int64_t N, int64_t q);")
_smwz_CFGS = {"pw16": (4, 2, 1, 16, 8, 2, 0), "pw16m5r1": (5, 1, 2, 8, 16, 2, 1), "uw16": (4, 2, 2, 8, 8, 2, 0),
 "pw16m2": (2, 2, 1, 16, 8, 2, 0), "uw16m2": (2, 2, 2, 8, 8, 2, 0), "qw8r1": (4, 1, 1, 8, 16, 2, 0),
 "pw16m3": (3, 2, 1, 16, 8, 2, 1), "qw8m3": (3, 1, 1, 8, 16, 2, 1)}
_smwz_EXT = {}
def _smwz_build(names):
 import hashlib
 ids = {n: i for i, n in enumerate(_smwz_CFGS)}
 cases = "\n".join(f"    case {ids[n]}: return zl<{', '.join(map(str, _smwz_CFGS[n]))}>(a, (int)q);" for n in sorted(set(names), key=ids.get))
 src = _smwz_CUDA.replace("@@CASES@@", cases)
 mj, mn = torch.cuda.get_device_capability()
 arch = f"{mj}{mn}" + ("a" if mj >= 9 else "")
 key = hashlib.sha256((src + arch).encode()).hexdigest()[:12]
 if key not in _smwz_EXT:
  from torch.utils.cpp_extension import load_inline
  _smwz_EXT[key] = load_inline(name=f"item31_smwz_{key}", cpp_sources=_smwz_CPP, cuda_sources=src, functions=["smwz_run"],
   extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"])
 return _smwz_EXT[key]
def _smwz_bits(w):
 return w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
class _smwz_Layer:
 def __init__(self, ext, w, cfg):
  MT, R, WR, WK, NSTEP, PF, PART = _smwz_CFGS[cfg]
  N, K = w.shape
  RB, NW = WR * R * 16, WR * WK
  if N % RB or K != WK * NSTEP * 64:
   raise RuntimeError(f"smwz {cfg}: {N}x{K} does not fit")
  NB, NRB, C = N // RB, N // 16, K // 64
  b = _smwz_bits(w)
  e = (b >> 7) & 255
  hist = torch.bincount(e.flatten(), minlength=256).cpu()
  cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
  B = max(range(0, 240, 2), key=lambda B_: (int(cs[B_ + 16] - cs[B_ + 2]), -B_))
  c = e - B
  ok = (c >= 2) & (c <= 15)
  rows, cols = torch.nonzero(~ok, as_tuple=True)
  z = torch.zeros_like(c)
  def ro(a_):
   return a_.reshape(NRB, 2, 8, C, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(NRB, C, 32, 4, 8)
  lo = ro(torch.where(ok, ((c & 1) << 7) | (b & 127), z))
  cd = ro(torch.where(ok, c >> 1, z))
  sg = ro(torch.where(ok, (b >> 15) & 1, z))
  del e, c, z
  la = lo[..., 0] | lo[..., 1] << 8 | lo[..., 2] << 16 | lo[..., 3] << 24
  lb = lo[..., 4] | lo[..., 5] << 8 | lo[..., 6] << 16 | lo[..., 7] << 24
  p = sum((cd[..., i] << (4 * i)) | (cd[..., 4 + i] << (16 + 4 * i)) | (sg[..., i] << (8 * i + 7)) | (sg[..., 4 + i] << (8 * i + 3)) for i in range(4))
  q = torch.stack([la, lb, p], dim=2) & 0xFFFFFFFF
  del lo, cd, sg, la, lb, p
  q = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32)
  self.wq = q.reshape(NB, WR, R, NSTEP, WK, 384).permute(3, 0, 4, 1, 2, 5).contiguous().view(-1)
  del q
  self.strides = (NB * NW * R, NW * R, R)
  h0 = B // 2
  lut = [0] + [h0 + i for i in range(1, 8)]
  self.lua, self.lub = (lut[0] | lut[1] << 8 | lut[2] << 16 | lut[3] << 24), (lut[4] | lut[5] << 8 | lut[6] << 16 | lut[7] << 24)
  rl, cc = rows % RB, cols // 64
  wr_, j, r16, k64 = rl // (R * 16), (rl % (R * 16)) // 16, rl % 16, cols % 64
  kk = k64 % 16
  gw = (rows // RB) * NW + (cc % WK) * WR + wr_
  code = ((cc // WK) << 12) | ((k64 // 16) << 10) | (j << 8) | (((r16 & 7) * 4 + (kk & 7) // 2) << 3) | (((r16 >> 3) + 2 * (kk >> 3)) << 1) | (kk & 1)
  ent = (code << 16) | b[rows, cols]
  del b
  o = torch.argsort(gw * (1 << 32) + ent)
  gw, ent = gw[o], ent[o]
  G = NB * NW
  cnt = torch.bincount(gw, minlength=G)
  rec = 4 + (max(4, int(cnt.max()) if rows.numel() else 0) + 3) // 4 * 4
  Rr = torch.zeros(G, rec, dtype=torch.int64, device=w.device)
  Rr[:, 0] = cnt
  if rows.numel():
   st = torch.zeros(G + 1, dtype=torch.long, device=w.device)
   st[1:] = torch.cumsum(cnt, 0)
   Rr[gw, 4 + torch.arange(rows.numel(), device=w.device) - st[gw]] = ent
  self.esc = torch.where(Rr >= 2 ** 31, Rr - 2 ** 32, Rr).to(torch.int32).contiguous().view(-1)
  self.rec, self.B, self.nesc, self.N, self.K, self.MTOK, self.PART = rec, B, int(rows.numel()), N, K, MT * 8, PART
  self.inst, self.ext = list(_smwz_CFGS).index(cfg), ext
  zz = torch.empty(1, K, dtype=torch.bfloat16, device=w.device)
  a = (self.wq, zz, self.esc, zz, *self.strides, rec, self.lua, self.lub, N)
  self.smem, self.regs, lmem = (ext.smwz_run(self.inst, *a, qq) for qq in (1, 5, 6))
  if self.smem < 0 or self.smem > 232448 or lmem:
   raise RuntimeError(f"smwz {cfg}: smem {self.smem} lmem {lmem}")
 def run(self, x):
  out = torch.empty(x.shape[0], self.N, dtype=torch.bfloat16, device=x.device)
  r = self.ext.smwz_run(self.inst, self.wq, x, self.esc, out, *self.strides, self.rec, self.lua, self.lub, self.N, 0)
  if r:
   raise RuntimeError(f"smwz launch {r}")
  return out
def _smwz_guard(L, w, ms):
 dev, (N, K) = w.device, w.shape
 wf = w.float()
 bm = float(torch.finfo(torch.bfloat16).max)
 g = torch.Generator(device=dev).manual_seed(7)
 e = ((_smwz_bits(w) >> 7) & 255) - L.B
 js = torch.unique(torch.cat([torch.nonzero(((e < 2) | (e > 15)).any(0)).flatten(), torch.randint(K, (64,), generator=g, device=dev)]))
 del e
 for m in ms:
  def same(X, E):
   Y = torch.empty_like(E)
   for s0 in range(0, X.shape[0], m):
    t = min(m, X.shape[0] - s0)
    xb = torch.zeros(m, K, dtype=torch.bfloat16, device=dev)
    xb[:t] = X[s0:s0 + t]
    Y[s0:s0 + t] = L.run(xb)[:t]
   return bool(((Y.view(torch.int16) == E.view(torch.int16)) | ((Y == 0) & (E == 0))).all())
  for c0 in range(0, K, 2048):
   cc = torch.arange(c0, min(K, c0 + 2048), device=dev)
   X = torch.zeros(cc.numel(), K, dtype=torch.bfloat16, device=dev)
   X[torch.arange(cc.numel(), device=dev), cc] = 1.0
   if not same(X, w[:, cc].t().contiguous()):
    return False
  cols = torch.randint(K, (64,), generator=g, device=dev)
  for amp in (bm, -bm, 2.0 ** -126):
   X = torch.zeros(64, K, dtype=torch.bfloat16, device=dev)
   X[torch.arange(64, device=dev), cols] = amp
   if not same(X, (amp * wf[:, cols].t()).to(torch.bfloat16)):
    return False
  for A in (bm, 2.0 ** 40):
   cs = (js + 4099) % K
   X = torch.zeros(js.numel(), K, dtype=torch.bfloat16, device=dev)
   r = torch.arange(js.numel(), device=dev)
   X[r, js] = A
   X[r, cs] = 1.0
   if not same(X, (A * wf[:, js].t() + wf[:, cs].t()).to(torch.bfloat16)):
    return False
  x = torch.randn(m, K, generator=g, device=dev).to(torch.bfloat16)
  ref = x.double() @ w.double().t()
  o = L.run(x)
  if not bool(torch.isfinite(o.float()).all()) or float((o.double() - ref).norm() / ref.norm()) > 2e-3:
   return False
  if not all(torch.equal(o.view(torch.int16), L.run(x).view(torch.int16)) for _ in range(2)):
   return False
 torch.cuda.synchronize()
 return True
def _smwz_unit_prepare(weights, routes):
 st = {"L": {}, "dropped": {}, "info": []}
 ext = _smwz_build(sorted({r[3] for r in routes}))
 for layer, lo, hi, cfg in routes:
  if (layer, cfg) in st["L"] or (layer, cfg) in st["dropped"]:
   continue
  try:
   w = weights[layer].contiguous()
   L = _smwz_Layer(ext, w, cfg)
   ms = sorted({m for ly, a, b, c in routes if ly == layer and c == cfg for m in (a, b)})
   if not _smwz_guard(L, w, ms):
    raise RuntimeError(f"guard failed (m {ms})")
   st["L"][(layer, cfg)] = L
   st["info"].append(dict(layer=layer, cfg=cfg, B=L.B, nesc=L.nesc, rec=L.rec, smem=L.smem, regs=L.regs))
  except Exception as e:
   st["dropped"][(layer, cfg)] = f"{type(e).__name__}: {e}"[:200]
 return st
def _smwz_unit_run(data, st, cfg):
 x = data["x"]
 L = st["L"].get((data["config"]["layer"], cfg))
 m = x.shape[0]
 if L is None or m > L.MTOK or (not L.PART and m != L.MTOK) or int(data["config"].get("n", L.N)) != L.N or x.shape[1] != L.K:
  return None
 return L.run(x if x.is_contiguous() else x.contiguous())
import types as _types
import os
import torch
_C6T9_ROUTES = [('_smwz_', 'pooler', 32, 32, 'pw16')]
_C6T9_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
_C6T9_PREP = {'_smwz_': _smwz_unit_prepare}
_C6T9_RUN = {'_smwz_': _smwz_unit_run}
def _c6t9_route(layer, m):
 for pre, ly, lo, hi, cfg in _C6T9_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C6T9_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C6T9_PREP.items():
  try:
   st["units"][pre] = prep(weights, [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C6T9_ROUTES if p == pre])
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 r = _c6t9_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _C6T9_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _C6T9_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c6t9_route(layer, m)
 return ("C6T9:" + r[0]) if r is not None else str(_C6T9_BASE_ROUTE(layer, m))
def gemm(state, layer, x, n=None):
 if "units" not in state or "base" not in state:
  return _C6T9_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C6T9_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
_C6T13_BASE_PREPARE, _C6T13_BASE_KERNEL, _C6T13_BASE_ROUTE, _C6T13_BASE_GEMM = prepare, kernel_fn, route, gemm
import hashlib
import tempfile
import time
_m1x_HERE = os.path.dirname(os.path.abspath(__file__))
_m1x_NK = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (1024, 4096)}
_m1x_DEFAULT_CFG = {'qkv_gate': (1, 2, 8, 1, 6, 0, 22), 'pooler': (1, 2, 8, 1, 0, 0, 22), 'o': ('s16', 2, 8, 22), 'unpooler': (1, 1, 8, 1, 6, 0, 22)}
_m1x__MAIN = [(1, 2, 8), (1, 1, 16), (1, 4, 4), (2, 1, 16), (2, 2, 8),
 (1, 1, 8), (1, 2, 4), (1, 4, 2), (2, 1, 8), (2, 2, 4),
 (1, 2, 1), (1, 1, 2), (2, 2, 1), (2, 1, 2)]
_m1x_INST = [(1, 1, 8, 0, 7, 6, 51), (1, 2, 8, 0, 8, 0, 52), (1, 2, 8, 0, 8, 3, 52)]
_m1x_S16_INST = [(2, 8, 151), (2, 8, 351)]
_M1X_KS16D = 1   # dp-proj-gemv-fix KS16-DIET knob (k_s16, o m1): 0 = item33 code as scored
_m1x_M8_INST = []
_m1x__G2_SRC = r'''// item33-b-gemv1 "SOL-up" m=1 GEMV on lossless 12-bit weights (own code), v2.
// Bottom-up from the pure-read floor kernel (item4-s-sol k_rd mode 0: many small CTAs, every thread issues all its
// 16-B loads at once, one tile per CTA): each CTA owns RPC whole row groups x full K -> NO cross-CTA reduce.
//
// Weight block = 1536 B = 32 lanes x 48 B, as 3 planes of 512 B (La | Lb | P), lane l at +16*l in each plane.
// Lane word i (i = 0..3) of (La, Lb, P) = group i = 8 weights; prescaled bf16 decode (item4-lossless LEAF3 idea):
//   ha = (P & 0x87878787) | 0x38383838 ; hb = (rotl(P, 4) & 0x87878787) | 0x38383838
//   w01 = prmt(La, ha, 0x5140)  w23 = prmt(La, ha, 0x7362)  w45 = prmt(Lb, hb, 0x5140)  w67 = prmt(Lb, hb, 0x7362)
// Row group = RP row pairs (2*RP rows). Block (g, j, p): row pair p of group g, k in [512 j, 512 j + 512);
//   lane l: k0 = 512 j + 16 l + 4 i, w0..3 = row (2p)[k0..k0+3], w4..7 = row (2p+1)[k0..k0+3] of the group.
//   One mma m16n8k16 per group: A = {w01 (r0, k0..1), w45 (r1, k0..1), w23 (r0, k2..3), w67 (r1, k2..3)},
//   B = {x[k0..1], x[k2..3]}. Lane (gr, q) feeds A rows gr / gr+8 and B column gr, so D[gr][gr] (r0) and
//   D[gr+8][gr] (r1) are the sums of lane group gr's own products: the tensor core is a 4-lane x 16-term dot
//   reducer, and every lane may own any k (here: 16 contiguous k -> x = 2 LDG.128 per k-pass, shared by RP pairs).
// Warp s of a group handles k-passes [s*UJ, s*UJ + UJ) for all RP pairs (U = RP*UJ blocks per lane).
// Escapes (weights outside the 15-binade window, code 0 = prescaled 2^-15): per row group E <= 32 slots
//   int4 {k | rsel << 16, dh, dl, 0}; out += x[k] * dh + x[k] * dl (dh + dl = w_true - w0 exactly), folded into the
//   lane partials of warp s == 0 before the one butterfly.
// out[r] = bf16(sum); every reduction has a fixed order (bitwise deterministic).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ uint4 ldw(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ int ldsl(const void* p) {
  int r;
  asm volatile("ld.global.nc.L1::no_allocate.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldx(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// (p & 0x87878787) | 0x38383838 in ONE lop3 (ptxas otherwise emits and + or: one immediate per LOP3)
__device__ __forceinline__ uint32_t hix(uint32_t p) {
  uint32_t r;
  asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(r) : "r"(p), "r"(0x38383838u));
  return r;
}
// ST (decode mode): 0 = prescaled window (exponent 112 + c; the kernel multiplies by 2^(base-112) at the end);
//   1 = STRICT, byte add: high byte = (P & 0x87) + (0x38 + d/2) with d = base - 112 even -> the ORIGINAL bf16 bits;
//   2 = STRICT, word add: prescaled words + (d << 7) per bf16 half (any d).  ka / kb: constants for rows r0 / r1.
// per byte 0xFF iff (t & 7) != 0 else 0x00 (PTX prmt sign-replicate mode)
__device__ __forceinline__ uint32_t zmask(uint32_t t) {
  return prmt((t & 0x07070707u) + 0x7F7F7F7Fu, 0u, 0xBA98u);
}
template <int ST>
__device__ __forceinline__ void grp(float* c, uint32_t la, uint32_t lb, uint32_t p, uint32_t xa, uint32_t xb,
                                    uint32_t ka, uint32_t kb) {
  uint32_t ha, hb;
  if (ST == 1) {
    ha = (p & 0x87878787u) + ka;
    hb = (__funnelshift_l(p, p, 4) & 0x87878787u) + kb;
  } else if (ST == 3) {
    // S12z (item31 segz): byte add to the ORIGINAL bits, then zero the high byte where the code c3c2c1 == 0
    // (escapes: code 0, sign 0, low byte 0 -> exactly +0.0; no placeholder ever reaches the accumulator)
    const uint32_t r = __funnelshift_l(p, p, 4);
    ha = ((p & 0x87878787u) + ka) & zmask(p);
    hb = ((r & 0x87878787u) + kb) & zmask(r);
  } else if (ST == 5) {
    // S12L (item31 m1bw): nibble j = 3-bit code of weight j (a0..a3, b0..b3) + a sign in bit 3; ka/kb = the 8-byte
    // hi-byte LUT {0, h0+1, ..., h0+7} (code 0 = escape -> hi byte 0x00, low byte 0 -> exactly +0.0)
    const uint32_t T = p & 0x77777777u;
    ha = prmt(ka, kb, T) | (p & 0x80808080u);
    hb = prmt(ka, kb, T >> 16) | ((p << 4) & 0x80808080u);
  } else if (ST == 4) {
    // as 3, both masks from one nibble-wise flag word: u nibble = c + 7 (no carry out): bit 3 = a-code != 0,
    // bit 7 = b-code != 0 (b weights' hi byte i comes from byte i-1: the rotation is folded into the PRMT selector)
    const uint32_t r = __funnelshift_l(p, p, 4);
    const uint32_t u = (p & 0x77777777u) + 0x77777777u;
    ha = ((p & 0x87878787u) + ka) & prmt(u << 4, 0u, 0xBA98u);
    hb = ((r & 0x87878787u) + kb) & prmt(u, 0u, 0xA98Bu);
  } else {
    ha = hix(p);
    hb = hix(__funnelshift_l(p, p, 4));
  }
  uint32_t w01 = prmt(la, ha, 0x5140), w23 = prmt(la, ha, 0x7362);
  uint32_t w45 = prmt(lb, hb, 0x5140), w67 = prmt(lb, hb, 0x7362);
  if (ST == 2) {
    w01 += ka; w23 += ka; w45 += kb; w67 += kb;
  }
  mma(c, w01, w45, w23, w67, xa, xb);
}

template <int RP, int UJ>
struct G2Max {  // max threads per CTA so all loads fit in registers without spills
  static constexpr int R = 12 * RP * UJ + 8 * UJ + 8 * RP + 16;
  static constexpr int v = R <= 64 ? 1024 : R <= 128 ? 512 : 256;
};

// DIAG: 0 full; 1 loads only (xor-sink like the floor kernel) + store; 2 no x loads (x = const), no escapes
// XL: 0 x loads issued with the W loads, escapes: warp s == 0 gathers x[k] from global after the order point;
//     1 x loads of k-pass jj issued right before its mma (L1 hits), escapes as 0;
//     2 escapes per (row group, warp) with warp-local k: every warp stores its x registers to its smem slice
//       (UJ KB) and its lanes < E read x[k] from there (no dependent global load on the critical path);
//     3 no escapes at all (timing diagnosis only: results wrong where weights escape)
//     4 escapes per (row group, warp) as 2, x[k] taken from the owner lane's x registers by shuffle
//     5 escapes per (row group, warp) as 2, x[k] gathered from global (L1) by the warp's own lanes
//     6 as 0, but the escape slots are stored right after the row group's weight blocks (same DRAM stream)
// MINB: 0 = default; else __launch_bounds__(threads, MINB) caps the registers (more resident CTAs per SM)
// ACC: accumulator chains per row pair (1 or 2)
// AC = ACC + 10 * ST (ST: decode mode, see grp)
template <int RP, int UJ, int WPR, int DIAG, int XL, int MINB, int AC, int NT>
__global__ void __launch_bounds__(NT, MINB > 0 ? MINB : 1) k_g2(const char* __restrict__ w, const char* __restrict__ x,
                                                          const int4* __restrict__ esc,
                                                          __nv_bfloat16* __restrict__ out, int E, float scale,
                                                          float scale2, int f32, uint32_t ka, uint32_t kb) {
  constexpr int ACC = AC % 10, ST = AC / 10;
  constexpr int KP = UJ * WPR;  // k-passes per row group
  constexpr int NR = 2 * RP;    // rows per group
  __shared__ float red[32][NR];
  extern __shared__ uint4 sx[];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const int rgl = wid / WPR, s = wid % WPR;
  const int rg = blockIdx.x * (blockDim.x / (32 * WPR)) + rgl;
  // XL 6: each row group's tile = KP*RP blocks + EP escape slots (EP = E rounded up to 8: keeps 128-B alignment)
  const size_t gstride = (size_t)KP * RP * 1536 + (XL == 6 ? (size_t)((E + 7) & ~7) * 16 : (XL == 7 || XL == 8) ? (size_t)((E + 3) & ~3) * 4 : 0);
  int sl8 = 0;
  if (XL == 8 && s == 0 && lane < E) sl8 = ldsl((const int*)(w + (size_t)rg * gstride + (size_t)KP * RP * 1536) + lane);
  const char* wb = w + (size_t)rg * gstride + (size_t)s * UJ * RP * 1536 + lane * 16;
  const char* xb = x + ((size_t)s * UJ * 512 + lane * 16) * 2;
  uint4 la[UJ][RP], lb[UJ][RP], pp[UJ][RP], xv[UJ][2];
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj)
#pragma unroll
    for (int p = 0; p < RP; ++p) {
      const char* b = wb + (jj * RP + p) * 1536;
      la[jj][p] = ldw(b);
      lb[jj][p] = ldw(b + 512);
      pp[jj][p] = ldw(b + 1024);
    }
  if (DIAG != 2 && XL != 1) {
#pragma unroll
    for (int jj = 0; jj < UJ; ++jj) {
      xv[jj][0] = ldx(xb + jj * 1024);
      xv[jj][1] = ldx(xb + jj * 1024 + 16);
    }
  }
  int4 ev = make_int4(0, 0, 0, 0);
  constexpr bool PW = XL == 2 || XL == 4 || XL == 5;  // per-(row group, warp) escape tables
  const bool eo = (PW ? true : s == 0) && lane < E && DIAG == 0 && XL != 3;
  if (eo) {
    if (XL == 6)
      ev = __ldg((const int4*)(w + (size_t)rg * gstride + (size_t)KP * RP * 1536) + lane);
    else if (XL == 7)
      ev.x = __ldg((const int*)(w + (size_t)rg * gstride + (size_t)KP * RP * 1536) + lane);
    else if (XL == 8)
      ev.x = sl8;
    else
      ev = __ldg(esc + (PW ? ((size_t)rg * WPR + s) : (size_t)rg) * E + lane);
  }
  // order point: a branch ptxas cannot prove dead (E >= 1 always): no consumer is scheduled above the loads
  if (E < 0) __trap();
  float ex = 0.f;
  if (XL == 2 && DIAG == 0) {
    uint4* my = sx + wid * UJ * 64;
#pragma unroll
    for (int jj = 0; jj < UJ; ++jj) {
      my[jj * 64 + 2 * lane] = xv[jj][0];
      my[jj * 64 + 2 * lane + 1] = xv[jj][1];
    }
    __syncwarp();
    if (eo) ex = __bfloat162float(((const __nv_bfloat16*)my)[ev.x & 0xFFFF]);
  } else if (eo && XL == 5) {
    ex = __bfloat162float(*(const __nv_bfloat16*)(x + 2 * ((size_t)s * UJ * 512 + (ev.x & 0xFFFF))));
  } else if (eo && (XL == 7 || XL == 8)) {
    ex = __bfloat162float(*(const __nv_bfloat16*)(x + 2 * (ev.x & 0x3FFF)));
  } else if (eo && XL != 4) {
    ex = __bfloat162float(*(const __nv_bfloat16*)(x + 2 * (ev.x & 0xFFFF)));
  }
  float v[NR];
  if (DIAG == 1) {
    uint32_t a = 0;
#pragma unroll
    for (int jj = 0; jj < UJ; ++jj) {
#pragma unroll
      for (int p = 0; p < RP; ++p)
        a ^= la[jj][p].x ^ la[jj][p].y ^ la[jj][p].z ^ la[jj][p].w ^ lb[jj][p].x ^ lb[jj][p].y ^ lb[jj][p].z ^
             lb[jj][p].w ^ pp[jj][p].x ^ pp[jj][p].y ^ pp[jj][p].z ^ pp[jj][p].w;
      a ^= xv[jj][0].x ^ xv[jj][0].y ^ xv[jj][0].z ^ xv[jj][0].w ^ xv[jj][1].x ^ xv[jj][1].y ^ xv[jj][1].z ^ xv[jj][1].w;
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) v[r] = (float)(a & 1);
  } else {
    // ACC independent accumulator chains per row pair: group gi of unit jj -> chain (4*jj + gi) % ACC
    float c[RP][ACC][4];
#pragma unroll
    for (int p = 0; p < RP; ++p)
#pragma unroll
      for (int a = 0; a < ACC; ++a) c[p][a][0] = c[p][a][1] = c[p][a][2] = c[p][a][3] = 0.f;
#pragma unroll
    for (int jj = 0; jj < UJ; ++jj) {
      uint4 X0, X1;
      if (DIAG == 2) {
        X0 = X1 = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
      } else if (XL == 1) {
        X0 = ldx(xb + jj * 1024);
        X1 = ldx(xb + jj * 1024 + 16);
      } else {
        X0 = xv[jj][0];
        X1 = xv[jj][1];
      }
#pragma unroll
      for (int p = 0; p < RP; ++p) {
        grp<ST>(c[p][(4 * jj + 0) % ACC], la[jj][p].x, lb[jj][p].x, pp[jj][p].x, X0.x, X0.y, ka, kb);
        grp<ST>(c[p][(4 * jj + 1) % ACC], la[jj][p].y, lb[jj][p].y, pp[jj][p].y, X0.z, X0.w, ka, kb);
        grp<ST>(c[p][(4 * jj + 2) % ACC], la[jj][p].z, lb[jj][p].z, pp[jj][p].z, X1.x, X1.y, ka, kb);
        grp<ST>(c[p][(4 * jj + 3) % ACC], la[jj][p].w, lb[jj][p].w, pp[jj][p].w, X1.z, X1.w, ka, kb);
      }
    }
    const int gr = lane >> 2, q = lane & 3;
    const bool mine = q == (gr >> 1);
    const bool h = gr & 1;
#pragma unroll
    for (int p = 0; p < RP; ++p) {
      float a0 = c[p][0][0], a1 = c[p][0][1], a2 = c[p][0][2], a3 = c[p][0][3];
#pragma unroll
      for (int a = 1; a < ACC; ++a) { a0 += c[p][a][0]; a1 += c[p][a][1]; a2 += c[p][a][2]; a3 += c[p][a][3]; }
      v[2 * p] = mine ? (h ? a1 : a0) * scale : 0.f;
      v[2 * p + 1] = mine ? (h ? a3 : a2) * scale2 : 0.f;
    }
    if (DIAG == 0 && XL == 4) {
      // per-warp escapes; x[k] comes from the owner lane's registers (uniform select + one shuffle), so no
      // dependent global gather sits on the critical path. Slots in order; zero-delta padding skipped.
      unsigned msk = __ballot_sync(0xffffffffu, eo && ((ev.y | ev.z) != 0));
      while (msk) {
        const int e = __ffs(msk) - 1;
        msk &= msk - 1;
        const int kx = __shfl_sync(0xffffffffu, ev.x, e);
        const float dh = __int_as_float(__shfl_sync(0xffffffffu, ev.y, e));
        const float dl = __int_as_float(__shfl_sync(0xffffffffu, ev.z, e));
        const int kl = kx & 0xFFFF, within = kl & 511;
        const int idx = (kl >> 9) * 8 + ((within & 15) >> 1);
        uint32_t wv = 0;
#pragma unroll
        for (int i = 0; i < UJ * 8; ++i) {
          const uint4 X = xv[i >> 3][(i >> 2) & 1];
          const uint32_t c = (i & 3) == 0 ? X.x : (i & 3) == 1 ? X.y : (i & 3) == 2 ? X.z : X.w;
          wv = idx == i ? c : wv;
        }
        wv = __shfl_sync(0xffffffffu, wv, within >> 4);
        const float xk = __uint_as_float((kl & 1) ? (wv & 0xFFFF0000u) : (wv << 16));
        const float ec = xk * dh + xk * dl;
        const int rs = kx >> 16;
        if (lane == 0) {
#pragma unroll
          for (int r = 0; r < NR; ++r) v[r] += (rs == r) ? ec : 0.f;
        }
      }
    } else if (DIAG == 0 && (XL == 7 || XL == 8)) {
      // z mode: the slot holds the ORIGINAL bf16 weight; the escape itself decoded to exactly +0
      const float e = ex * __int_as_float(ev.x & 0xFFFF0000);
      const int rs = (ev.x >> 14) & 3;
#pragma unroll
      for (int r = 0; r < NR; ++r) v[r] += (rs == r) ? e : 0.f;
    } else if (DIAG == 0 && XL != 3) {
      const float e = ex * __int_as_float(ev.y) + ex * __int_as_float(ev.z);
      const int rs = ev.x >> 16;
#pragma unroll
      for (int r = 0; r < NR; ++r) v[r] += (rs == r) ? e : 0.f;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int r = 0; r < NR; ++r) v[r] += __shfl_xor_sync(0xffffffffu, v[r], o);
  }
  if (WPR > 1) {
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < NR; ++r) red[wid][r] = v[r];
    }
    __syncthreads();
    if (s != 0 || lane != 0) return;
#pragma unroll
    for (int t = 1; t < WPR; ++t)
#pragma unroll
      for (int r = 0; r < NR; ++r) v[r] += red[wid + t][r];
  }
  if (lane == 0 && f32) {  // router hi + lo: group = (hi row, lo row) of one output, FP32 out
    ((float*)out)[rg] = v[0] + v[1];
    return;
  }
  if (lane == 0) {
    if (NR == 2) {
      __nv_bfloat162 o2;
      o2.x = __float2bfloat16_rn(v[0]);
      o2.y = __float2bfloat16_rn(v[1]);
      *(__nv_bfloat162*)(out + NR * rg) = o2;
    } else {
      __nv_bfloat162 o2, o3;
      o2.x = __float2bfloat16_rn(v[0]);
      o2.y = __float2bfloat16_rn(v[1]);
      o3.x = __float2bfloat16_rn(v[2]);
      o3.y = __float2bfloat16_rn(v[3]);
      uint2 u;
      u.x = *(uint32_t*)&o2;
      u.y = *(uint32_t*)&o3;
      *(uint2*)(out + NR * rg) = u;
    }
  }
}

// ---------------------------------------------------------------- std16: standard mma layout (16 rows per warp tile)
// Tile = 16 rows x K; WPR = K / (64 UJ) warps split K; block (t, j) = 16 rows x 64 k (1536 B).
// Lane (g, q), group i: k0 = 64 j + 16 q + 4 i; w0..3 = row g [k0..k0+3], w4..7 = row g+8 [k0..k0+3] -> exactly
// the A fragment of mma i (slots 2q.., 2q+8.. <-> k0.., k0+2..); B = x at the same k (depends on q only), so every
// D column is the same dot product: lane (g, q) c0 = row g, c2 = row g+8 partial (no cross-lane reduce).
// Escapes: per row E <= 4 slots int2 {k, d} (a delta that is not one fp32 takes 2 slots: hi, lo); lane r < 16 of
// warp 0 loads its row's slots with the stream and gathers x[k] before the mma.
template <int UJ, int WPR, int AC>
__global__ void __launch_bounds__(WPR * 32) k_s16(const char* __restrict__ w, const char* __restrict__ x,
                                                   const int4* __restrict__ esc, __nv_bfloat16* __restrict__ out,
                                                   int E, float scale, uint32_t ka, uint32_t kb) {
  constexpr int ACC = AC % 10, ST = (AC / 10) % 10, EMX = (AC >= 100 && AC < 200) ? 8 : 4;   // AC >= 100: up to 8 slots per row
  constexpr bool PK = AC >= 200 && AC < 300;   // per-tile packed slots in the weight stream (z codecs only)
  constexpr bool PR = AC >= 300 && AC < 400;   // per-row packed slots: [N, 4] int32 {k | bf16 << 16}
  __shared__ float red[WPR][16];
  const int lane = threadIdx.x & 31, s = threadIdx.x >> 5;
  const int t = blockIdx.x;
  const int g = lane >> 2, q = lane & 3;
  const size_t tstride = (size_t)WPR * UJ * 1536 + (PK ? (size_t)((E + 3) & ~3) * 4 : 0);
  const char* wb = w + (size_t)t * tstride + (size_t)s * UJ * 1536 + lane * 16;
  int psl = 0;
  if constexpr (PK) {
    if (s == 0 && lane < E) psl = ldsl((const int*)(w + (size_t)t * tstride + (size_t)WPR * UJ * 1536) + lane);
  }
  const char* xb = x + ((size_t)s * UJ * 64 + q * 16) * 2;
  uint4 la[UJ], lb[UJ], pp[UJ], xv[UJ][2];
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    la[jj] = ldw(wb + jj * 1536);
    lb[jj] = ldw(wb + jj * 1536 + 512);
    pp[jj] = ldw(wb + jj * 1536 + 1024);
  }
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    xv[jj][0] = ldx(xb + jj * 128);
    xv[jj][1] = ldx(xb + jj * 128 + 16);
  }
#if KS16D
  // KS16-DIET (dp-proj-gemv-fix): escape work in warp 0 only, lane-only addresses before the data land, no divergent STS
  // branch, the scale once per row (see mk_ks16.py). Same sums in the same order.
  const bool eo = s == 0 && lane < 16;
  int2 ev[EMX];
  float ex[EMX];
#pragma unroll
  for (int e = 0; e < EMX; ++e) {
    ev[e] = make_int2(0, 0);
    ex[e] = 0.f;
  }
  if (s == 0) {   // warp-uniform
    if constexpr (PR) {
      int4 q4 = make_int4(0, 0, 0, 0);
      if (lane < 16) q4 = __ldg(esc + (size_t)t * 16 + lane);
      ev[0] = make_int2(q4.x & 0xFFF, q4.x & 0xFFFF0000); ev[1] = make_int2(q4.y & 0xFFF, q4.y & 0xFFFF0000);
      ev[2] = make_int2(q4.z & 0xFFF, q4.z & 0xFFFF0000); ev[3] = make_int2(q4.w & 0xFFF, q4.w & 0xFFFF0000);
    } else if constexpr (!PK) {
#pragma unroll
      for (int e = 0; e < EMX; ++e)
        if (lane < 16 && e < E) ev[e] = __ldg((const int2*)esc + ((size_t)t * 16 + lane) * E + e);
    }
  }
  // lane-only addresses while the loads are in flight (the empty asm pins them here)
  // (the identity shuffle makes ra a value ptxas cannot rematerialize from SR_TID after the data wait)
  const uint32_t ra = __shfl_sync(0xffffffffu, (uint32_t)__cvta_generic_to_shared(&red[s][g]), lane);
  __nv_bfloat16* op = out + (size_t)t * 16 + lane;
  if (E < 0) __trap();
  if (s == 0) {   // warp-uniform
#pragma unroll
    for (int e = 0; e < EMX; ++e)
      if (!PK && lane < 16 && e < E) ex[e] = __bfloat162float(*(const __nv_bfloat16*)(x + 2 * ev[e].x));
  }
  // ACC independent accumulator chains (1, 2, 4): group n of the lane's 4*UJ groups goes to chain n % ACC
  float c[ACC][4];
#pragma unroll
  for (int a = 0; a < ACC; ++a) c[a][0] = c[a][1] = c[a][2] = c[a][3] = 0.f;
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    grp<ST>(c[(4 * jj + 0) % ACC], la[jj].x, lb[jj].x, pp[jj].x, xv[jj][0].x, xv[jj][0].y, ka, kb);
    grp<ST>(c[(4 * jj + 1) % ACC], la[jj].y, lb[jj].y, pp[jj].y, xv[jj][0].z, xv[jj][0].w, ka, kb);
    grp<ST>(c[(4 * jj + 2) % ACC], la[jj].z, lb[jj].z, pp[jj].z, xv[jj][1].x, xv[jj][1].y, ka, kb);
    grp<ST>(c[(4 * jj + 3) % ACC], la[jj].w, lb[jj].w, pp[jj].w, xv[jj][1].z, xv[jj][1].w, ka, kb);
  }
  float r0 = c[0][0], r1 = c[0][2];
#pragma unroll
  for (int a = 1; a < ACC; ++a) { r0 += c[a][0]; r1 += c[a][2]; }
  if constexpr (PK) {
    r0 *= scale;
    r1 *= scale;
  }
  // all 4 lanes (q) of row group g hold the same partial (every D column is the same dot product): store from all
  asm volatile("st.shared.f32 [%0], %1;\n\tst.shared.f32 [%0+32], %2;" :: "r"(ra), "f"(r0), "f"(r1) : "memory");
  __syncthreads();
  if constexpr (PK) {
    if (s != 0) return;
    const float pr = lane < E ? __bfloat162float(*(const __nv_bfloat16*)(x + 2 * (psl & 0xFFF))) *
                                    __int_as_float(psl & 0xFFFF0000) : 0.f;
    float v = 0.f;
    if (lane < 16) {
      v = red[0][lane];
#pragma unroll
      for (int u = 1; u < WPR; ++u) v += red[u][lane];
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) {   // slots sorted by (row, k): fixed order per row
      if (e >= E) break;
      const float p = __shfl_sync(0xffffffffu, pr, e);
      const int r = (__shfl_sync(0xffffffffu, psl, e) >> 12) & 15;
      if (lane == r) v += p;
    }
    if (lane < 16) out[(size_t)t * 16 + lane] = __float2bfloat16_rn(v);
    return;
  }
  if (!eo) return;
  float v = red[0][lane];
#pragma unroll
  for (int u = 1; u < WPR; ++u) v += red[u][lane];
  v *= scale;   // == scaling every warp partial (scale is a power of two)
#pragma unroll
  for (int e = 0; e < EMX; ++e)
    if (e < E) v += ex[e] * __int_as_float(ev[e].y);
  *op = __float2bfloat16_rn(v);
}
#else
  const bool eo = s == 0 && lane < 16;
  int2 ev[EMX];
  if constexpr (PR) {
    int4 q4 = make_int4(0, 0, 0, 0);
    if (eo) q4 = __ldg(esc + (size_t)t * 16 + lane);
    ev[0] = make_int2(q4.x & 0xFFF, q4.x & 0xFFFF0000); ev[1] = make_int2(q4.y & 0xFFF, q4.y & 0xFFFF0000);
    ev[2] = make_int2(q4.z & 0xFFF, q4.z & 0xFFFF0000); ev[3] = make_int2(q4.w & 0xFFF, q4.w & 0xFFFF0000);
  }
#pragma unroll
  for (int e = 0; e < EMX; ++e) {
    if (!PR) ev[e] = make_int2(0, 0);
    if (!PR && !PK && eo && e < E) ev[e] = __ldg((const int2*)esc + ((size_t)t * 16 + lane) * E + e);
  }
  if (E < 0) __trap();
  float ex[EMX];
#pragma unroll
  for (int e = 0; e < EMX; ++e) ex[e] = (!PK && eo && e < E) ? __bfloat162float(*(const __nv_bfloat16*)(x + 2 * ev[e].x)) : 0.f;
  // ACC independent accumulator chains (1, 2, 4): group n of the lane's 4*UJ groups goes to chain n % ACC
  float c[ACC][4];
#pragma unroll
  for (int a = 0; a < ACC; ++a) c[a][0] = c[a][1] = c[a][2] = c[a][3] = 0.f;
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    grp<ST>(c[(4 * jj + 0) % ACC], la[jj].x, lb[jj].x, pp[jj].x, xv[jj][0].x, xv[jj][0].y, ka, kb);
    grp<ST>(c[(4 * jj + 1) % ACC], la[jj].y, lb[jj].y, pp[jj].y, xv[jj][0].z, xv[jj][0].w, ka, kb);
    grp<ST>(c[(4 * jj + 2) % ACC], la[jj].z, lb[jj].z, pp[jj].z, xv[jj][1].x, xv[jj][1].y, ka, kb);
    grp<ST>(c[(4 * jj + 3) % ACC], la[jj].w, lb[jj].w, pp[jj].w, xv[jj][1].z, xv[jj][1].w, ka, kb);
  }
  float r0 = c[0][0], r1 = c[0][2];
#pragma unroll
  for (int a = 1; a < ACC; ++a) { r0 += c[a][0]; r1 += c[a][2]; }
  if (q == 0) {
    red[s][g] = r0 * scale;
    red[s][g + 8] = r1 * scale;
  }
  __syncthreads();
  if constexpr (PK) {
    if (s != 0) return;
    const float pr = lane < E ? __bfloat162float(*(const __nv_bfloat16*)(x + 2 * (psl & 0xFFF))) *
                                    __int_as_float(psl & 0xFFFF0000) : 0.f;
    float v = 0.f;
    if (lane < 16) {
      v = red[0][lane];
#pragma unroll
      for (int u = 1; u < WPR; ++u) v += red[u][lane];
    }
#pragma unroll
    for (int e = 0; e < 32; ++e) {   // slots sorted by (row, k): fixed order per row
      if (e >= E) break;
      const float p = __shfl_sync(0xffffffffu, pr, e);
      const int r = (__shfl_sync(0xffffffffu, psl, e) >> 12) & 15;
      if (lane == r) v += p;
    }
    if (lane < 16) out[(size_t)t * 16 + lane] = __float2bfloat16_rn(v);
    return;
  }
  if (!eo) return;
  float v = red[0][lane];
#pragma unroll
  for (int u = 1; u < WPR; ++u) v += red[u][lane];
#pragma unroll
  for (int e = 0; e < EMX; ++e)
    if (e < E) v += ex[e] * __int_as_float(ev[e].y);
  out[(size_t)t * 16 + lane] = __float2bfloat16_rn(v);
}
#endif

int s16(int64_t w, int64_t x, int64_t esc, int64_t out, int ntiles, int UJ, int WPR, int acc, int E, double scale,
        int ka, int kb, int64_t stream) {
  void (*f)(const char*, const char*, const int4*, __nv_bfloat16*, int, float, uint32_t, uint32_t) = nullptr;
#define S16C(U_, W_, A_) if (UJ == U_ && WPR == W_ && acc == A_) f = k_s16<U_, W_, A_>;
  S16_INST
  if (!f) return -100;
  if (E > (acc >= 300 ? 4 : acc >= 200 ? 32 : acc >= 100 ? 8 : 4) || E < 1) return -102;
  f<<<ntiles, WPR * 32, 0, (cudaStream_t)stream>>>((const char*)w, (const char*)x, (const int4*)esc,
                                                  (__nv_bfloat16*)out, E, (float)scale, (uint32_t)ka, (uint32_t)kb);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- m8: std16 tiles, M <= 8 tokens, cluster split-K
// Same weight layout as std16 (block (t, j) = 16 rows x 64 k). Grid = ntiles * S CTAs, cluster (S, 1, 1): rank r owns
// k-chunks [r * WPR * UJ, +WPR * UJ). Lane (g, q) feeds token g as B column g (x row g, zero if g >= M):
// c0, c1 = rows g, tokens 2q, 2q+1; c2, c3 = row g+8. CTA reduce over warps in smem (fixed order), escapes of the
// CTA's k range added per (row, token), then ranks > 0 push their 128 partials into rank 0's smem with st.async
// (mbarrier complete_tx); rank 0 sums ranks in order and stores bf16 out[n, 16 t + row].
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

// D (diag): 0 full; 1 no cluster (launch without cluster dims, every CTA stores its own partial: wrong results,
// timing only) ; 2 cluster launch + barrier but no push / mbarrier wait (wrong results, timing only)
template <int UJ, int WPR, int S, int ACC, int D>
__global__ void __launch_bounds__(WPR * 32) k_m8(const char* __restrict__ w, const char* __restrict__ x,
                                                  const int2* __restrict__ esc, __nv_bfloat16* __restrict__ out,
                                                  int M, int N, int K, int E, float scale) {
  __shared__ float red[WPR][128];
  __shared__ float part[S][128];
  __shared__ float esx[32][8];
  __shared__ int2 esl[32];
  __shared__ __align__(8) uint64_t bar;
  const int tid = threadIdx.x, lane = tid & 31, s = tid >> 5;
  uint32_t rank = 0;
  if (S > 1 && D != 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  if (D == 1) rank = blockIdx.x % S;
  const int t = blockIdx.x / S;
  const int g = lane >> 2, q = lane & 3;
  const int KP = K >> 6;
  const int j0 = (int)rank * WPR * UJ + s * UJ;
  const char* wb = w + ((size_t)t * KP + j0) * 1536 + lane * 16;
  const char* xb = x + ((size_t)g * K + (size_t)j0 * 64 + q * 16) * 2;
  if (S > 1 && D == 0) {
    if (rank == 0 && tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(&bar)));
      asm volatile("fence.mbarrier_init.release.cluster;");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&bar)), "r"((S - 1) * 512)
                   : "memory");
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }
  if (S > 1 && D == 2) asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  uint4 la[UJ], lb[UJ], pp[UJ], xv[UJ][2];
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    la[jj] = ldw(wb + jj * 1536);
    lb[jj] = ldw(wb + jj * 1536 + 512);
    pp[jj] = ldw(wb + jj * 1536 + 1024);
  }
  const bool xg = g < M;
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    xv[jj][0] = xg ? ldx(xb + jj * 128) : make_uint4(0, 0, 0, 0);
    xv[jj][1] = xg ? ldx(xb + jj * 128 + 16) : make_uint4(0, 0, 0, 0);
  }
  const bool eo = tid < E;
  int2 ev = make_int2(0, 0);
  if (eo) ev = __ldg(esc + ((size_t)t * S + rank) * E + tid);
  if (E < 0) __trap();
  if (eo) {
    const int k = ev.x & 0xFFFF;
#pragma unroll
    for (int n = 0; n < 8; ++n)
      esx[tid][n] = n < M ? __bfloat162float(*(const __nv_bfloat16*)(x + 2 * ((size_t)n * K + k))) : 0.f;
    esl[tid] = ev;
  }
  float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int jj = 0; jj < UJ; ++jj) {
    float* c0 = c[0];
    float* c1 = c[ACC == 1 ? 0 : 1];
    grp<0>(c0, la[jj].x, lb[jj].x, pp[jj].x, xv[jj][0].x, xv[jj][0].y, 0u, 0u);
    grp<0>(c1, la[jj].y, lb[jj].y, pp[jj].y, xv[jj][0].z, xv[jj][0].w, 0u, 0u);
    grp<0>(c0, la[jj].z, lb[jj].z, pp[jj].z, xv[jj][1].x, xv[jj][1].y, 0u, 0u);
    grp<0>(c1, la[jj].w, lb[jj].w, pp[jj].w, xv[jj][1].z, xv[jj][1].w, 0u, 0u);
  }
  // red[s][row * 8 + token]
  red[s][g * 8 + 2 * q] = ACC == 1 ? c[0][0] : c[0][0] + c[1][0];
  red[s][g * 8 + 2 * q + 1] = ACC == 1 ? c[0][1] : c[0][1] + c[1][1];
  red[s][(g + 8) * 8 + 2 * q] = ACC == 1 ? c[0][2] : c[0][2] + c[1][2];
  red[s][(g + 8) * 8 + 2 * q + 1] = ACC == 1 ? c[0][3] : c[0][3] + c[1][3];
  __syncthreads();
  if (tid >= 128) return;
  float v = red[0][tid];
#pragma unroll
  for (int u = 1; u < WPR; ++u) v += red[u][tid];
  v *= scale;
  const int r = tid >> 3, n = tid & 7;
  for (int e = 0; e < E; ++e) {
    const int2 sl = esl[e];
    if ((sl.x >> 16) == r) v += esx[e][n] * __int_as_float(sl.y);
  }
  if (S > 1 && D == 2) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (S > 1 && D == 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank != 0) {
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(smem_u32(&part[rank][tid])));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(rb) : "r"(smem_u32(&bar)));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ra),
                   "r"(__float_as_uint(v)), "r"(rb)
                   : "memory");
      return;
    }
    asm volatile(   // bounded: lazy %globaltimer deadline, trap after 2 s
        "{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@p bra W8D_%=;\nmov.u64 t0, 0;\nW8R_%=:\nmov.u32 n, 256;\nW8W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@p bra W8D_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra W8W_%=;\n"
        "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra W8R_%=;\ntrap;\nW8D_%=:\n}\n"
        ::"r"(smem_u32(&bar)) : "memory");
#pragma unroll
    for (int u = 1; u < S; ++u) v += part[u][tid];
  }
  if (n < M) out[(size_t)n * N + (size_t)t * 16 + r] = __float2bfloat16_rn(v);
}

int m8(int64_t w, int64_t x, int64_t esc, int64_t out, int ntiles, int M, int N, int K, int UJ, int WPR, int S, int acc,
       int E, double scale, int64_t stream) {
  void (*f)(const char*, const char*, const int2*, __nv_bfloat16*, int, int, int, int, float) = nullptr;
  const int D = acc / 10;
  acc %= 10;
#define M8C(U_, W_, S_, A_) \
  if (UJ == U_ && WPR == W_ && S == S_ && acc == A_) f = D == 1 ? k_m8<U_, W_, S_, A_, 1> : D == 2 ? k_m8<U_, W_, S_, A_, 2> : k_m8<U_, W_, S_, A_, 0>;
  M8_INST
  if (!f) return -100;
  if (E > 32 || E < 1) return -102;
  if (M < 1 || M > 8) return -105;
  if (UJ * WPR * S * 64 != K || WPR * 32 < 128) return -106;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ntiles * S, 1, 1);
  cfg.blockDim = dim3(WPR * 32, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = D == 1 ? 1 : S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, f, (const char*)w, (const char*)x, (const int2*)esc, (__nv_bfloat16*)out,
                                     M, N, K, E, (float)scale);
  return (int)e;
}

typedef void (*g2fn_t)(const char*, const char*, const int4*, __nv_bfloat16*, int, float, float, int, uint32_t,
                       uint32_t);
struct G2Ent { long long key; g2fn_t f; int maxt; };
#define G2KEY(RP, UJ, W, D, XL, MB, AC) \
  ((RP) * 10000000000LL + (UJ) * 1000000000LL + (W) * 10000000LL + (D) * 1000000LL + (XL) * 10000LL + (MB) * 100LL + (AC))
#define G2NT(RP, UJ, MB) ((MB) > 0 ? 256 : G2Max<RP, UJ>::v)
#define G2E(RP, UJ, W, D, XL, MB, AC) \
  {G2KEY(RP, UJ, W, D, XL, MB, AC), k_g2<RP, UJ, W, D, XL, MB, AC, G2NT(RP, UJ, MB)>, G2NT(RP, UJ, MB)},
static const G2Ent G2TAB[] = {
G2_INST
    {-1, nullptr, 0}};

int g2(int64_t w, int64_t x, int64_t esc, int64_t out, int ngroups, int RP, int UJ, int WPR, int RPC, int E,
       double scale, int diag, int xl, int minb, int acc, double scale2, int f32, int ka, int kb, int64_t stream) {
  const long long key = G2KEY(RP, UJ, WPR, diag, xl, minb, acc);
  if (f32 && RP != 1) return -107;
  g2fn_t f = nullptr;
  int maxt = 0;
  for (const G2Ent* e = G2TAB; e->key >= 0; ++e)
    if (e->key == key) { f = e->f; maxt = e->maxt; break; }
  if (!f) return -100;
  if (ngroups % RPC) return -101;
  if (E > 32 || E < 1) return -102;
  const int threads = 32 * WPR * RPC;
  if (threads > maxt) return -103;
  const int smem = xl == 2 ? (threads / 32) * UJ * 1024 : 0;
  if (smem > 48 * 1024) return -104;
  f<<<ngroups / RPC, threads, smem, (cudaStream_t)stream>>>((const char*)w, (const char*)x, (const int4*)esc,
                                                         (__nv_bfloat16*)out, E, (float)scale, (float)scale2, f32,
                                                            (uint32_t)ka, (uint32_t)kb);
  return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- pure-read floor (own copy of the s-sol recipe)
template <int U>
__global__ void k_rd(const char* __restrict__ p, long long bytes, unsigned* out) {
  const long long T = blockDim.x, tile = T * 16 * U, nt = bytes / tile;
  unsigned acc = 0;
  for (long long t = blockIdx.x; t < nt; t += gridDim.x) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = ldw(p + t * tile + u * T * 16 + threadIdx.x * 16);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9E3779B9u) out[blockIdx.x] = acc;
}
int rd(int64_t p, int64_t bytes, int ncta, int threads, int U, int64_t out, int64_t stream) {
  void (*f)(const char*, long long, unsigned*) = U == 1 ? k_rd<1> : U == 2 ? k_rd<2> : U == 4 ? k_rd<4> : k_rd<8>;
  f<<<ncta, threads, 0, (cudaStream_t)stream>>>((const char*)p, (long long)bytes, (unsigned*)out);
  return (int)cudaGetLastError();
}
'''
_m1x_W16 = True
def _m1x_choose_base(e, even=False, w16=_m1x_W16):
 """window holding the most exponents ([b, b+15] if w16 else [b+1, b+15]); even=True: only b with (b - 112) even."""
 hist = torch.bincount(e.flatten().long(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 win = (cs[16:257] - cs[0:241]) if w16 else (cs[16:257] - cs[1:242])
 if even:
  win = win.clone()
  win[1::2] = -1
 return int(torch.argmax(win))
def _m1x_choose_base_z(e):
 """S12z window [b+2, b+15], (b - 112) even, holding the most exponents (same window rule as item31 segz)."""
 hist = torch.bincount(e.flatten().long(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 best, bc = None, -1
 for b in range(0, 240):
  if (b - 112) % 2 or not (0 <= 0x38 + (b - 112) // 2 <= 0x78):
   continue
  c = int(cs[b + 16] - cs[b + 2])
  if c > bc:
   best, bc = b, c
 return best
def _m1x_lut(base):
 """S12L hi-byte LUT words (signed int32) for window [base+2, base+15], base even: bytes {0, h0+1, ..., h0+7}."""
 h0 = base // 2
 assert base % 2 == 0 and h0 + 7 <= 127
 lut = [0] + [h0 + c for c in range(1, 8)]
 a = lut[0] | (lut[1] << 8) | (lut[2] << 16) | (lut[3] << 24)
 b = lut[4] | (lut[5] << 8) | (lut[6] << 16) | (lut[7] << 24)
 return tuple(v - (1 << 32) if v >= (1 << 31) else v for v in (a, b))
def _m1x_strict_consts(base, st):
 """kernel constants (as signed int32) for the STRICT decodes: ST 1 byte add, ST 2 word add."""
 d = base - 112
 if st in (1, 3, 4, 5):
  assert d % 2 == 0 and 0 <= 0x38 + d // 2 <= 0x78, base
  k = (0x38 + d // 2) * 0x01010101
 elif st == 2:
  k = (d * 0x80 * 0x10001) % (1 << 32)
 else:
  return 0
 return k - (1 << 32) if k >= (1 << 31) else k
def _m1x_order_weights(w, rp):
 """W [N, K] -> [NB, 32 lanes, 4 groups, 8] in kernel order (block (g, j, p), see g2.cu). rp = 0: std16."""
 if rp == 0:
  return _m1x_order_s16(w)
 N, K = w.shape
 assert N % (2 * rp) == 0 and K % 512 == 0
 t = w.reshape(N // (2 * rp), rp, 2, K // 512, 32, 4, 4)
 t = t.permute(0, 3, 1, 4, 5, 2, 6)
 return t.reshape(-1, 32, 4, 8)
def _m1x_order_s16(w):
 """std16: W [N, K] -> [NB, 32 lanes (g, q), 4 groups, 8]; block (t, j) = rows 16t.., k 64j..; see k_s16."""
 N, K = w.shape
 t = w.reshape(N // 16, 2, 8, K // 64, 4, 4, 4)
 t = t.permute(0, 3, 2, 4, 5, 1, 6)
 return t.reshape(-1, 32, 4, 8)
def _m1x_unorder_s16(t, N, K):
 t = t.reshape(N // 16, K // 64, 8, 4, 4, 2, 4).permute(0, 5, 2, 1, 3, 4, 6)
 return t.reshape(N, K)
def _m1x_unorder_weights(t, N, K, rp):
 if rp == 0:
  return _m1x_unorder_s16(t, N, K)
 t = t.reshape(N // (2 * rp), K // 512, rp, 32, 4, 2, 4).permute(0, 2, 5, 1, 3, 4, 6)
 return t.reshape(N, K)
def _m1x_encode(w, rp, row_bases=None, even=False, z=False, lay=None):
 """bf16 W [N, K] -> dict(blocks uint8 [NB*1536], base, esc (rows, k, val)).
    row_bases: optional per-row-parity bases (b_even, b_odd) (router hi / lo rows; scale per row-sel)."""
 assert w.dtype == torch.bfloat16
 N, K = w.shape
 b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 s, e, m = (b >> 15) & 1, (b >> 7) & 0xFF, b & 0x7F
 if row_bases is None:
  base = _m1x_choose_base_z(e) if z else _m1x_choose_base(e, even)
  brow = torch.full((N, 1), base, dtype=torch.int32, device=w.device)
 else:
  base = row_bases[0]
  brow = torch.tensor(row_bases, dtype=torch.int32, device=w.device).repeat(N // 2).view(N, 1)
 c = e - brow
 ok = (c >= (2 if z else (0 if _m1x_W16 else 1))) & (c <= 15)
 rows, cols = torch.nonzero(~ok, as_tuple=True)
 c = torch.where(ok, c, 0)
 s = torch.where(ok, s, 0)
 m = torch.where(ok, m, 0)
 low = (((c & 1) << 7) | m)
 ci = c >> 1
 low, s, ci = (_m1x_order_weights(t, rp) for t in (low, s, ci))
 la = low[..., 0] | (low[..., 1] << 8) | (low[..., 2] << 16) | (low[..., 3] << 24)
 lb = low[..., 4] | (low[..., 5] << 8) | (low[..., 6] << 16) | (low[..., 7] << 24)
 if lay == "L":
  p = torch.zeros_like(ci[..., 0])
  for j in range(8):
   sb = s[..., (j - 1) // 2] if j % 2 else s[..., 4 + j // 2]
   p = p | ((ci[..., j] | (sb << 3)) << (4 * j))
 else:
  pb = [(s[..., i] << 7) | ci[..., i] | (s[..., 4 + i] << 3) | (ci[..., 4 + (i + 1) % 4] << 4) for i in range(4)]
  p = pb[0] | (pb[1] << 8) | (pb[2] << 16) | (pb[3] << 24)
 blk = torch.stack([la, lb, p], 1)
 blk = blk.to(torch.int64) & 0xFFFFFFFF
 blk = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32).contiguous()
 w0r = ((brow.view(-1)[rows].to(torch.int64) - 127 + 1023) << 52).view(torch.float64)
 if z:
  w0r = torch.zeros_like(w0r)
 return {"blk": blk, "base": base, "N": N, "K": K, "rp": rp, "esc_r": rows, "esc_k": cols,
  "esc_v": w[rows, cols].float(), "scale": 2.0 ** (base - 112), "w0": w0r, "brow": brow, "z": z, "lay": lay}
def _m1x_decode_blocks(enc):
 """Exact emulation of the kernel's per-group decode -> true bf16 W [N, K] (escapes restored)."""
 blk = enc["blk"].to(torch.int64) & 0xFFFFFFFF
 la, lb, p = blk[:, 0], blk[:, 1], blk[:, 2]
 M = 0xFFFFFFFF
 ha = (p & 0x87878787) | 0x38383838
 hb = ((((p << 4) | (p >> 28)) & M) & 0x87878787) | 0x38383838
 if enc.get("lay") == "L":
  h0 = enc["base"] // 2
  lut = [0] + [h0 + c for c in range(1, 8)]
  lt = torch.tensor(lut, dtype=torch.int64, device=p.device)
  T = p & 0x77777777
  def lk(t):
   return sum(lt[(t >> (4 * i)) & 7] << (8 * i) for i in range(4))
  ha = lk(T) | (p & 0x80808080)
  hb = lk(T >> 16) | ((p << 4) & 0x80808080)
  ws = []
  for lo, hi in ((la, ha), (lb, hb)):
   for i in range(4):
    ws.append(((lo >> (8 * i)) & 0xFF) | (((hi >> (8 * i)) & 0xFF) << 8))
  tb = _m1x_unorder_weights(torch.stack(ws, -1), enc["N"], enc["K"], enc["rp"])
  if enc["esc_r"].numel():
   if not bool((tb[enc["esc_r"], enc["esc_k"]] == 0).all()):
    raise RuntimeError("m1x S12L: an escape does not decode to exactly +0.0")
  tb = torch.where(tb >= 2 ** 15, tb - 2 ** 16, tb).to(torch.int16)
  out = tb.view(torch.bfloat16).clone()
  if enc["esc_r"].numel():
   out[enc["esc_r"], enc["esc_k"]] = enc["esc_v"].to(torch.bfloat16)
  return out
 def byte(v, i):
  return (v >> (8 * i)) & 0xFF
 ws = []
 for lo, hi in ((la, ha), (lb, hb)):
  for i in range(4):
   ws.append(byte(lo, i) | (byte(hi, i) << 8))
 pre = torch.stack(ws, -1)
 N, K = enc["N"], enc["K"]
 pre = _m1x_unorder_weights(pre, N, K, enc["rp"])
 s, e, m = (pre >> 15) & 1, (pre >> 7) & 0xFF, pre & 0x7F
 tb = (s << 15) | ((e - 112 + enc["brow"].to(torch.int64)) << 7) | m
 if enc.get("z"):
  zc = ((e >> 1) & 7) == 0
  tb = torch.where(zc, pre & 0xFF, tb)
  if enc["esc_r"].numel():
   ez = tb[enc["esc_r"], enc["esc_k"]]
   if not bool((ez == 0).all()):
    raise RuntimeError("m1x S12z: an escape does not decode to exactly +0.0")
  if bool((zc.sum() != enc["esc_r"].numel())):
   raise RuntimeError("m1x S12z: zero-code count != escape count")
 tb = torch.where(tb >= 2 ** 15, tb - 2 ** 16, tb).to(torch.int16)
 out = tb.view(torch.bfloat16).clone()
 if enc["esc_r"].numel():
  out[enc["esc_r"], enc["esc_k"]] = enc["esc_v"].to(torch.bfloat16)
 return out
def _m1x_embed_escapes(blk, tab, NG, E):
 """XL 6: per row group [its weight blocks | EP escape slots (int4)], EP = E rounded up to 8."""
 EP = (E + 7) // 8 * 8
 w = blk.reshape(NG, -1)
 t = torch.zeros(NG, EP * 4, dtype=torch.int32, device=blk.device)
 t[:, :E * 4] = tab.reshape(NG, E * 4)
 return torch.cat([w, t], 1).contiguous()
def _m1x_embed_escapes7(blk, tab, NG, E):
 """XL 7 (z mode only): per row group [its weight blocks | EP int32 slots], EP = E rounded up to 4;
    slot = k | rsel << 14 | (bf16 bits of the ORIGINAL weight) << 16 (exact: dh = w, dl = 0)."""
 EP = (E + 3) // 4 * 4
 t4 = tab.reshape(NG, E, 4).to(torch.int64)
 k = t4[..., 0] & 0xFFFF
 rsel = (t4[..., 0] >> 16) & 0xFFFF
 dh = t4[..., 1] & 0xFFFFFFFF
 assert bool((t4[..., 2] == 0).all()) and bool(((dh & 0xFFFF) == 0).all()) and bool((rsel < 4).all()) and bool((k < 16384).all())
 v = k | (rsel << 14) | (dh & 0xFFFF0000)
 t = torch.zeros(NG, EP, dtype=torch.int64, device=blk.device)
 t[:, :E] = v
 t = torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
 w = blk.reshape(NG, -1)
 return torch.cat([w, t], 1).contiguous()
def _m1x_esc_table_warp(enc, uj, wpr):
 """XL 2 layout: int32 [NG, WPR, E, 4]: {k_local | rsel << 16, dh, dl, 0} with k_local = k - s*UJ*512."""
 rp, N = enc["rp"], enc["N"]
 NG = N // (2 * rp)
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = enc["blk"].device
 g = r // (2 * rp)
 rsel = r % (2 * rp)
 s = k // (uj * 512)
 kl = k % (uj * 512)
 gw = g * wpr + s
 cnt = torch.bincount(gw, minlength=NG * wpr) if gw.numel() else torch.zeros(NG * wpr, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if gw.numel() else 0
 E = max(4, (mx + 3) // 4 * 4)
 if E > 32:
  return None, E
 tab = torch.zeros(NG * wpr, E, 4, dtype=torch.int32, device=dev)
 if gw.numel():
  d = enc["esc_v"].double() - enc["w0"].double()
  dh = d.float()
  dl = (d - dh.double()).float()
  assert torch.equal(dh.double() + dl.double(), d), "escape delta not exact in hi+lo"
  order = torch.argsort((gw * 8 + rsel) * 65536 + kl, stable=True)
  gs = gw[order]
  start = torch.zeros(NG * wpr + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(gs.numel(), device=dev) - start[gs]
  tab[gs, slot, 0] = (kl[order] | (rsel[order] << 16)).to(torch.int32)
  tab[gs, slot, 1] = dh[order].view(torch.int32)
  tab[gs, slot, 2] = dl[order].view(torch.int32)
 return tab.contiguous(), E
def _m1x_esc_table_row(enc, cap=8):
 """std16: int32 [N, E, 2] {k, d} per output row (delta not exact in one fp32 -> 2 slots hi, lo);
    E = pow2 >= max slots per row (<= cap) or None."""
 N = enc["N"]
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = enc["blk"].device
 d = enc["esc_v"].double() - enc["w0"].double()
 dh = d.float()
 dl = (d - dh.double()).float()
 assert torch.equal(dh.double() + dl.double(), d), "escape delta not exact in hi+lo"
 two = dl != 0
 r = torch.cat([r, r[two]]); k = torch.cat([k, k[two]]); v = torch.cat([dh, dl[two]])
 cnt = torch.bincount(r, minlength=N) if r.numel() else torch.zeros(N, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if r.numel() else 0
 E = 1
 while E < mx:
  E *= 2
 if E > cap:
  return None, E
 tab = torch.zeros(N, E, 2, dtype=torch.int32, device=dev)
 if r.numel():
  order = torch.argsort(r * 65536 + k, stable=True)
  rs = r[order]
  start = torch.zeros(N + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(rs.numel(), device=dev) - start[rs]
  tab[rs, slot, 0] = k[order].to(torch.int32)
  tab[rs, slot, 1] = v[order].view(torch.int32)
 return tab.contiguous(), E
def _m1x_embed_tile_slots(enc):
 """s16 PK: per 16-row tile, int32 slots k | (row % 16) << 12 | bf16(w) << 16 sorted by (row, k), E = max per tile
    rounded up to 4 (<= 32), appended after each tile's K/64 weight blocks. Returns (blk, E) or (None, E)."""
 N, K = enc["N"], enc["K"]
 assert enc.get("z") and K <= 4096
 NT = N // 16
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = enc["blk"].device
 tl = r // 16
 cnt = torch.bincount(tl, minlength=NT) if r.numel() else torch.zeros(NT, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if r.numel() else 0
 E = max(4, (mx + 3) // 4 * 4)
 if E > 32:
  return None, E
 t = torch.zeros(NT, E, dtype=torch.int64, device=dev)
 if r.numel():
  wb = enc["esc_v"].to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF
  order = torch.argsort(r * 65536 + k, stable=True)
  ts = tl[order]
  start = torch.zeros(NT + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(ts.numel(), device=dev) - start[ts]
  t[ts, slot] = k[order] | ((r[order] % 16) << 12) | (wb[order] << 16)
 t = torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
 return torch.cat([enc["blk"].reshape(NT, -1), t], 1).contiguous(), E
def _m1x_esc_table_m8(enc, S, cap=32):
 """m8: int32 [NT, S, E, 2] {k | row << 16, d} per (tile, rank) (delta not one fp32 -> 2 slots hi, lo)."""
 N, K = enc["N"], enc["K"]
 NT = N // 16
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = enc["blk"].device
 d = enc["esc_v"].double() - enc["w0"].double()
 dh = d.float()
 dl = (d - dh.double()).float()
 assert torch.equal(dh.double() + dl.double(), d), "escape delta not exact in hi+lo"
 two = dl != 0
 r = torch.cat([r, r[two]]); k = torch.cat([k, k[two]]); v = torch.cat([dh, dl[two]])
 cell = (r // 16) * S + k // (K // S)
 cnt = torch.bincount(cell, minlength=NT * S) if r.numel() else torch.zeros(NT * S, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if r.numel() else 0
 E = 1
 while E < mx:
  E *= 2
 if E > cap:
  return None, E
 tab = torch.zeros(NT * S, E, 2, dtype=torch.int32, device=dev)
 if r.numel():
  order = torch.argsort(cell * (1 << 24) + (r % 16) * 65536 + k, stable=True)
  cs = cell[order]
  start = torch.zeros(NT * S + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(cs.numel(), device=dev) - start[cs]
  tab[cs, slot, 0] = (k[order] | ((r[order] % 16) << 16)).to(torch.int32)
  tab[cs, slot, 1] = v[order].view(torch.int32)
 return tab.contiguous(), E
def _m1x_esc_table(enc):
 """int32 [NG, E, 4]: {k | rsel << 16, dh bits, dl bits, 0}; E = pow2 >= max per group (<= 32) or None."""
 rp, N = enc["rp"], enc["N"]
 NG = N // (2 * rp)
 r, k = enc["esc_r"].long(), enc["esc_k"].long()
 dev = enc["blk"].device
 g = r // (2 * rp)
 rsel = r % (2 * rp)
 cnt = torch.bincount(g, minlength=NG) if g.numel() else torch.zeros(NG, dtype=torch.long, device=dev)
 mx = int(cnt.max()) if g.numel() else 0
 E = max(4, (mx + 3) // 4 * 4)
 if E > 32:
  return None, E
 tab = torch.zeros(NG, E, 4, dtype=torch.int32, device=dev)
 if g.numel():
  d = enc["esc_v"].double() - enc["w0"].double()
  dh = d.float()
  dl = (d - dh.double()).float()
  assert torch.equal(dh.double() + dl.double(), d), "escape delta not exact in hi+lo"
  order = torch.argsort((g * 8 + rsel) * 65536 + k, stable=True)
  gs = g[order]
  start = torch.zeros(NG + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(gs.numel(), device=dev) - start[gs]
  tab[gs, slot, 0] = (k[order] | (rsel[order] << 16)).to(torch.int32)
  tab[gs, slot, 1] = dh[order].view(torch.int32)
  tab[gs, slot, 2] = dl[order].view(torch.int32)
 return tab.contiguous(), E
_m1x__HX_CT = {"L": "int64_t", "i": "int", "d": "double", "f": "float"}
_m1x_FUNCS = [("g2", "LLLLiiiiiidiiiidiiiL"), ("rd", "LLiiiLL"), ("s16", "LLLLiiiiidiiL"), ("m8", "LLLLiiiiiiiiidL")]
def _m1x__binding(modname, funcs):
 out = ["#include <Python.h>", "#include <cstdint>"]
 for fname, codes in funcs:
  out.append(f"int {fname}({', '.join(_m1x__HX_CT[c] for c in codes)});")
 for fname, codes in funcs:
  decl = " ".join(f"{_m1x__HX_CT[c]} a{i};" for i, c in enumerate(codes))
  refs = ", ".join(f"&a{i}" for i in range(len(codes)))
  call = ", ".join(f"a{i}" for i in range(len(codes)))
  out.append(
   f"static PyObject* py_{fname}(PyObject*, PyObject* args) {{ {decl}\n"
   f"  if (!PyArg_ParseTuple(args, \"{codes}\", {refs})) return NULL;\n"
   f"  int r = {fname}({call});\n"
   f"  return PyLong_FromLong(r); }}")
 out.append("static PyMethodDef hx_methods[] = {")
 out += [f"  {{\"{f}\", py_{f}, METH_VARARGS, \"\"}}," for f, _ in funcs]
 out.append("  {NULL, NULL, 0, NULL}};")
 out.append(f"static struct PyModuleDef hx_mod = {{PyModuleDef_HEAD_INIT, \"{modname}\", NULL, -1, hx_methods}};")
 out.append(f"PyMODINIT_FUNC PyInit_{modname}(void) {{ return PyModule_Create(&hx_mod); }}")
 return "\n".join(out)
def _m1x_cuda_source(inst=_m1x_INST):
 src = _m1x__G2_SRC
 lst = "\n".join(f"G2E({rp}, {uj}, {w}, {d}, {xl}, {mb}, {ac})" for (rp, uj, w, d, xl, mb, ac) in inst)
 s16 = " ".join(f"S16C({u}, {w}, {a})" for (u, w, a) in _m1x_S16_INST)
 m8 = " ".join(f"M8C({u}, {w}, {s_}, {a})" for (u, w, s_, a) in _m1x_M8_INST)
 return (f"#define KS16D {int(bool(_M1X_KS16D))}\n" + src).replace("G2_INST", lst).replace("S16_INST", s16).replace("M8_INST", m8)
_m1x__MOD = {}
def _m1x_build(inst=_m1x_INST, arch=None):
 from torch.utils.cpp_extension import load_inline
 src = _m1x_cuda_source(inst)
 if arch is None:
  cc = torch.cuda.get_device_capability()
  arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 9 else f"sm_{cc[0]}{cc[1]}"
 flags = ["-O3", "-std=c++17", f"-gencode=arch=compute_{arch[3:]},code={arch}", "-diag-suppress=177,550"]
 h = hashlib.md5((src + repr(_m1x_FUNCS) + repr(flags)).encode()).hexdigest()[:10]
 name = f"m1x_g2_{h}"
 if name in _m1x__MOD:
  return _m1x__MOD[name]
 kw = dict(name=name, cpp_sources=_m1x__binding(name, _m1x_FUNCS), cuda_sources=src, functions=None,
  extra_cuda_cflags=flags, extra_cflags=["-O1"], no_implicit_headers=True, verbose=False)
 t0 = time.time()
 try:
  mod = load_inline(**kw)
 except (PermissionError, OSError):
  kw["build_directory"] = tempfile.mkdtemp(prefix="hx_")
  mod = load_inline(**kw)
 print(f"[b-gemv1] built {name} {arch} in {time.time() - t0:.1f} s", flush=True)
 _m1x__MOD[name] = mod
 return mod
def _m1x__full(c):
 c = tuple(c)
 return c + (0, 2)[len(c) - 5:] if len(c) < 7 else c
def _m1x__check_cfg(layer, c):
 rp, uj, wpr, rpc, xl = c[:5]
 N, K = _m1x_NK[layer]
 assert uj * wpr == K // 512, (layer, c)
 NG = N // (2 * rp)
 assert NG % rpc == 0, (layer, c)
 return NG
def _m1x_prepare(weights, cfg=None, diag=0, zenc=False, **_):
 cfg = dict(_m1x_DEFAULT_CFG if cfg is None else {k: (tuple(v) if v[0] in ("s16", "m8") else _m1x__full(v))
  for k, v in cfg.items()})
 if "router" in cfg:
  cfg["router"] = _m1x__full(cfg["router"])
 mod = _m1x_build()
 st = {"mod": mod, "L": {}, "diag": int(diag)}
 for layer, c in cfg.items():
  if layer == "router":
   _, uj, wpr, rpc, xl, mb, ac = c
   assert uj * wpr == 16 and 256 % rpc == 0, c
   wf = weights["router"].float().contiguous()
   hi = wf.to(torch.bfloat16)
   lo = (wf - hi.float()).to(torch.bfloat16)
   w2 = torch.stack([hi, lo], 1).reshape(512, wf.shape[1]).contiguous()
   def _e(t):
    return ((t.view(torch.int16).to(torch.int32) >> 7) & 0xFF)
   sto = ac // 10
   bh, bl = _m1x_choose_base(_e(hi), sto == 1), _m1x_choose_base(_e(lo), sto == 1)
   enc = _m1x_encode(w2, 1, (bh, bl))
   dec = _m1x_decode_blocks(enc)
   assert torch.equal(dec.view(torch.int16), w2.view(torch.int16)), "router: codec not lossless"
   del dec
   tab, E = _m1x_esc_table_warp(enc, uj, wpr) if xl in (2, 4, 5) else _m1x_esc_table(enc)
   assert tab is not None, f"router: {E} escapes in one row group"
   st["L"]["router"] = {"blk": enc["blk"], "esc": tab, "E": E,
    "scale": 1.0 if sto else 2.0 ** (bh - 112), "scale2": 1.0 if sto else 2.0 ** (bl - 112),
    "ka": _m1x_strict_consts(bh, sto), "kb": _m1x_strict_consts(bl, sto),
    "NG": 256, "cfg": c, "n_esc": int(enc["esc_r"].numel())}
   continue
  if c[0] == "m8":
   N, K = _m1x_NK[layer]
   _, uj, wpr, S, ac = c
   assert uj * wpr * S * 64 == K and N % 16 == 0 and wpr * 32 >= 128, (layer, c)
   w = weights[layer][:N].contiguous()
   enc = _m1x_encode(w, 0)
   dec = _m1x_decode_blocks(enc)
   assert torch.equal(dec.view(torch.int16), w.view(torch.int16)), f"{layer}: codec not lossless"
   del dec
   tab, E = _m1x_esc_table_m8(enc, S)
   assert tab is not None, f"{layer}: {E} escapes in one (tile, rank)"
   st["L"][layer] = {"blk": enc["blk"], "esc": tab, "E": E, "scale": enc["scale"], "NG": N // 16, "cfg": c,
    "n_esc": int(enc["esc_r"].numel())}
   continue
  if c[0] == "s16":
   N, K = _m1x_NK[layer]
   assert c[1] * c[2] * 64 == K and N % 16 == 0, (layer, c)
   w = weights[layer][:N].contiguous()
   sto = (c[3] // 10) % 10
   enc = _m1x_encode(w, 0, even=sto == 1, z=sto in (3, 4, 5) or (zenc and sto == 1), lay="L" if sto == 5 else None)
   dec = _m1x_decode_blocks(enc)
   assert torch.equal(dec.view(torch.int16), w.view(torch.int16)), f"{layer}: codec not lossless"
   del dec
   tab, E = _m1x_esc_table_row(enc)
   assert tab is not None, f"{layer}: {E} escapes in one row"
   if c[3] >= 300 and E > 4:
    c = (c[0], c[1], c[2], c[3] - 300 + 100)
   if c[3] >= 300:
    assert E <= 4 and enc.get("z") and K <= 4096, f"{layer}: PR needs <= 4 escapes per row ({E})"
    t2 = tab.to(torch.int64) & 0xFFFFFFFF
    assert bool(((t2[..., 1] & 0xFFFF) == 0).all())
    pk = t2[..., 0] | (t2[..., 1] & 0xFFFF0000)
    pk = torch.cat([pk, torch.zeros(N, 4 - E, dtype=torch.int64, device=pk.device)], 1)
    tab = torch.where(pk >= 2 ** 31, pk - 2 ** 32, pk).to(torch.int32).contiguous()
    E = 4
   elif c[3] >= 200:
    blk7, E = _m1x_embed_tile_slots(enc)
    assert blk7 is not None, f"{layer}: {E} escapes in one tile"
    enc["blk"], tab = blk7, torch.zeros(4, dtype=torch.int32, device=w.device)
   elif E > 4 and c[3] < 100:
    c = (c[0], c[1], c[2], c[3] + 100)
   k = _m1x_strict_consts(enc["base"], sto % 10)
   st["L"][layer] = {"blk": enc["blk"], "esc": tab, "E": E, "scale": 1.0 if sto else enc["scale"],
    "ka": k if sto != 5 else _m1x_lut(enc["base"])[0], "kb": k if sto != 5 else _m1x_lut(enc["base"])[1], "NG": N // 16, "cfg": c, "n_esc": int(enc["esc_r"].numel()), "esc_cols": enc["esc_k"].unique().tolist()[:64]}
   continue
  NG = _m1x__check_cfg(layer, c)
  N, K = _m1x_NK[layer]
  w = weights[layer][:N].contiguous()
  sto = c[6] // 10
  enc = _m1x_encode(w, c[0], even=sto == 1, z=sto in (3, 4, 5) or (zenc and sto == 1), lay="L" if sto == 5 else None)
  dec = _m1x_decode_blocks(enc)
  assert torch.equal(dec.view(torch.int16), w.view(torch.int16)), f"{layer}: codec not lossless"
  del dec
  tab, E = _m1x_esc_table_warp(enc, c[1], c[2]) if c[4] in (2, 4, 5) else _m1x_esc_table(enc)
  assert tab is not None, f"{layer}: {E} escapes in one row group"
  if c[4] == 6:
   enc["blk"] = _m1x_embed_escapes(enc["blk"], tab, NG, E)
  if c[4] in (7, 8):
   assert enc.get("z") and K < 16384 and c[0] <= 2
   enc["blk"] = _m1x_embed_escapes7(enc["blk"], tab, NG, E)
  k = _m1x_strict_consts(enc["base"], sto)
  st["L"][layer] = {"blk": enc["blk"], "esc": tab, "E": E, "scale": 1.0 if sto else enc["scale"], "ka": k if sto != 5 else _m1x_lut(enc["base"])[0], "kb": k if sto != 5 else _m1x_lut(enc["base"])[1],
   "NG": NG, "cfg": c, "n_esc": int(enc["esc_r"].numel()), "esc_cols": enc["esc_k"].unique().tolist()[:64]}
 torch.cuda.synchronize()
 return st
def _m1x_kernel_fn(data, st):
 x = data["x"]
 if not x.is_contiguous():
  x = x.contiguous()
 layer = data["config"]["layer"]
 L = st["L"][layer]
 if layer == "router":
  rp, uj, wpr, rpc, xl, mb, ac = L["cfg"]
  out = torch.empty((1, 256), dtype=torch.float32, device=x.device)
  r = st["mod"].g2(L["blk"].data_ptr(), x.data_ptr(), L["esc"].data_ptr(), out.data_ptr(), 256, 1, uj, wpr, rpc,
   L["E"], L["scale"], st["diag"], xl, mb, ac, L["scale2"], 1, L["ka"], L["kb"],
   torch.cuda.current_stream().cuda_stream)
  if r:
   raise RuntimeError(f"b-gemv1 router launch failed: {r}")
  return out
 if L["cfg"][0] == "m8":
  _, uj, wpr, S, ac = L["cfg"]
  M = x.shape[0]
  N, K = _m1x_NK[layer]
  out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
  r = st["mod"].m8(L["blk"].data_ptr(), x.data_ptr(), L["esc"].data_ptr(), out.data_ptr(), L["NG"], M, N, K, uj, wpr,
   S, ac, L["E"], L["scale"], torch.cuda.current_stream().cuda_stream)
  if r:
   raise RuntimeError(f"b-gemv1 m8 launch failed: {r}")
  return out
 out = torch.empty((1, _m1x_NK[layer][0]), dtype=torch.bfloat16, device=x.device)
 if L["cfg"][0] == "s16":
  _, uj, wpr, ac = L["cfg"]
  r = st["mod"].s16(L["blk"].data_ptr(), x.data_ptr(), L["esc"].data_ptr(), out.data_ptr(), L["NG"], uj, wpr, ac,
   L["E"], L["scale"], L["ka"], L["kb"], torch.cuda.current_stream().cuda_stream)
  if r:
   raise RuntimeError(f"b-gemv1 s16 launch failed: {r}")
  return out
 rp, uj, wpr, rpc, xl, mb, ac = L["cfg"]
 r = st["mod"].g2(L["blk"].data_ptr(), x.data_ptr(), L["esc"].data_ptr(), out.data_ptr(), L["NG"], rp, uj, wpr,
  rpc, L["E"], L["scale"], st["diag"], xl, mb, ac, L["scale"], 0, L["ka"], L["kb"],
  torch.cuda.current_stream().cuda_stream)
 if r:
  raise RuntimeError(f"b-gemv1 g2 launch failed: {r}")
 return out
_m1x_UNIT_CFG = {"qkv_gate": [1, 2, 8, 1, 6, 0, 22], "pooler": [1, 2, 8, 1, 6, 0, 22], "o": ["s16", 2, 8, 22], "unpooler": [1, 1, 8, 1, 6, 0, 22], "router": [1, 2, 8, 1, 5, 0, 22]}
def _m1x_unit_prepare(weights, routes):
 layers = {ly for ly, lo, hi, cfg in routes}
 return _m1x_prepare(weights, cfg={k: v for k, v in _m1x_UNIT_CFG.items() if k in layers})
def _m1x_unit_run(data, st, cfg):
 c = data["config"]
 layer = c["layer"]
 if data["x"].shape[0] != 1 or layer not in st["L"]:
  return None
 N, K = (256, 8192) if layer == "router" else _m1x_NK[layer]
 if c["n"] != N or c["k"] != K or data["x"].shape[1] != K:
  return None
 return _m1x_kernel_fn(data, st)
def _m1x_guard(weights, st):
 """exactness guard: one-hot +-BF16max (incl. every escape column, up to 64) bitwise vs the double reference,
    spike pairs at escape columns (BF16max at k + 1 at k2), item32-style cancellation rows, a random x vs FP64."""
 bmax = 3.3895313892515355e38
 for layer, L in st["L"].items():
  N, K = _m1x_NK[layer]
  w = weights[layer][:N].contiguous()
  dev = w.device
  g = torch.Generator(device="cpu").manual_seed(4)
  cols = set(torch.randint(0, K, (24,), generator=g).tolist())
  ecols = sorted(set(L.get("esc_cols", [])))[:64]
  cols |= set(ecols)
  for kk in sorted(cols):
   for sgn in (1.0, -1.0):
    x = torch.zeros(1, K, dtype=torch.bfloat16, device=dev)
    x[0, kk] = bmax * sgn
    o = _m1x_kernel_fn({"x": x, "config": {"layer": layer, "n": N, "k": K}}, st)
    ref = (x.double() @ w.double().t()).to(torch.bfloat16)
    if not torch.equal(o.view(torch.int16), ref.view(torch.int16)):
     raise RuntimeError(f"m1x guard: one-hot max mismatch {layer} k={kk}")
  for kk in ecols[:16]:
   k2 = (kk + 1) % K
   x = torch.zeros(1, K, dtype=torch.bfloat16, device=dev)
   x[0, kk] = 2.0 ** 40
   x[0, k2] = 1.0
   o = _m1x_kernel_fn({"x": x, "config": {"layer": layer, "n": N, "k": K}}, st).float()
   ref = (x.double() @ w.double().t())
   bad = (o.double() - ref).abs() > ref.abs() * 2.0 ** -7 + 1e-30
   if bool(bad.any()):
    raise RuntimeError(f"m1x guard: spike pair {layer} k={kk}")
  x = torch.randn(1, K, generator=g).to(torch.bfloat16).to(dev)
  o = _m1x_kernel_fn({"x": x, "config": {"layer": layer, "n": N, "k": K}}, st).double()
  ref = x.double() @ w.double().t()
  rel = float((o - ref).norm() / ref.norm())
  if not rel < 5e-3:
   raise RuntimeError(f"m1x guard: random rel {rel} {layer}")
 torch.cuda.synchronize()
def _m1xo_unit_prepare(weights, routes):
 """item4-m1x per-layer prepare + its own exactness guard (one-hot +-BF16max incl. escape columns, spike pairs)."""
 st = {"L": {}, "mod": None, "diag": 0}
 for ly, lo, hi, cfg in routes:
  s1 = _m1x_prepare({ly: weights[ly]}, cfg={ly: list(cfg)})
  _m1x_guard(weights, s1)
  st["L"][ly] = s1["L"][ly]
  st["mod"] = s1["mod"]
 return st
def _m1xo_unit_run(data, st, cfg):
 c = data["config"]
 layer = c["layer"]
 x = data["x"]
 if x.shape[0] != 1 or layer not in st["L"] or layer == "router":
  return None
 N, K = _m1x_NK[layer]
 if c["n"] != N or c["k"] != K or x.shape[1] != K:
  return None
 return _m1x_kernel_fn(data, st)
_olc_HEADER = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define SLD __device__ __forceinline__

SLD uint4 sl_ldw(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
SLD uint4 sl_ldw256(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
SLD uint4 sl_ldx(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
SLD uint32_t sl_lde(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
SLD uint4 sl_lds(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}
SLD uint32_t sl_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
SLD uint32_t sl_lop_hi(uint32_t p) {   // (p & 0x87878787) + 0x36363636 as one LOP3
  uint32_t d;
  asm("and.b32 %0, %1, 0x87878787; add.u32 %0, %0, 0x36363636;" : "=r"(d) : "r"(p));
  return d;
}
SLD uint32_t sl_rotl4(uint32_t p) {
  uint32_t d;
  asm("shf.l.wrap.b32 %0, %1, %1, 4;" : "=r"(d) : "r"(p));
  return d;
}
SLD void sl_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SLD uint32_t sl_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SLD uint32_t sl_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
SLD uint32_t sl_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
SLD void sl_mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
SLD void sl_mbar_expect(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(tx) : "memory");
}
SLD void sl_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
SLD void sl_cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
SLD void sl_cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
// bounded waits: lazy %globaltimer deadline (first clock read after 257 failed try_waits, then every 256), trap after 2 s
SLD void sl_wait_cta(uint32_t bar) {
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@p bra OWD_%=;\nmov.u64 t0, 0;\nOWR_%=:\nmov.u32 n, 256;\nOWW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n@p bra OWD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra OWW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra OWR_%=;\ntrap;\nOWD_%=:\n}\n"
               :: "r"(bar) : "memory");
}
SLD void sl_wait_cluster(uint32_t bar) {
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@p bra OCD_%=;\nmov.u64 t0, 0;\nOCR_%=:\nmov.u32 n, 256;\nOCW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@p bra OCD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra OCW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra OCR_%=;\ntrap;\nOCD_%=:\n}\n"
               :: "r"(bar) : "memory");
}
SLD void sl_st_async(uint32_t raddr, float4 v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
SLD void sl_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// unit = 3 words (La, Lb, P) of 8 weights -> A fragment a0..a3 (prescaled bf16x2)
SLD void sl_decode(uint32_t la, uint32_t lb, uint32_t p, uint32_t (&a)[4]) {
  const uint32_t ha = sl_lop_hi(p);
  const uint32_t hb = sl_lop_hi(sl_rotl4(p));
  a[0] = sl_prmt(la, ha, 0x5140u);
  a[1] = sl_prmt(la, ha, 0x7362u);
  a[2] = sl_prmt(lb, hb, 0x5140u);
  a[3] = sl_prmt(lb, hb, 0x7362u);
}

// escape entry: u << 24 | lane << 19 | word << 17 | half << 16 | prescaled bf16 bits; 0xFFFFFFFF = end
SLD void sl_patch(uint32_t (&a)[4], uint32_t e) {
  const uint32_t w = (e >> 17) & 3u;
  const uint32_t v = e & 0xFFFFu;
  const bool hi = (e >> 16) & 1u;
  const uint32_t keep = hi ? 0x0000FFFFu : 0xFFFF0000u;
  const uint32_t put = hi ? (v << 16) : v;
#pragma unroll
  for (int r = 0; r < 4; ++r)
    if (w == (uint32_t)r) a[r] = (a[r] & keep) | put;
}

SLD float4 sl_add(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

SLD void ol_cp16z(uint32_t dst, const void* src, uint32_t sz) {   // 16-B cp.async, zero-filled beyond sz bytes
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
SLD void ol_cp16z_ca(uint32_t dst, const void* src, uint32_t sz) {   // L1-allocating variant (MODE 5)
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
SLD void ol_cp_wait_n(int n) {   // n folds to a constant after unrolling
  switch (n) {
    case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
    case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
    case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
    case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
    case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
    case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
    case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
    case 7: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
    case 8: asm volatile("cp.async.wait_group 8;" ::: "memory"); break;
    case 9: asm volatile("cp.async.wait_group 9;" ::: "memory"); break;
    case 10: asm volatile("cp.async.wait_group 10;" ::: "memory"); break;
    case 11: asm volatile("cp.async.wait_group 11;" ::: "memory"); break;
    case 12: asm volatile("cp.async.wait_group 12;" ::: "memory"); break;
    case 13: asm volatile("cp.async.wait_group 13;" ::: "memory"); break;
    case 14: asm volatile("cp.async.wait_group 14;" ::: "memory"); break;
    case 15: asm volatile("cp.async.wait_group 15;" ::: "memory"); break;
    default: asm volatile("cp.async.wait_group 16;" ::: "memory"); break;
  }
}
SLD void ol_cp_commit_wait() {
  asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;" ::: "memory");
}

// olat (item4-olat): sl12 lineage (item4-s-slice, original-bits window 108 in the composed base) + MODE 3/4:
//   MODE 0 = W all-in registers (LDG.128 .nc no_allocate), x B fragments loaded per lane from global (L1/L2).
//   MODE 3 = W all-in registers; x staged ONCE per CTA in shared memory (cp.async 16 B, rows >= m zero-filled,
//            row stride K/S + 8 elements -> conflict-free LDS.128), B fragments read from smem right before use
//            (x no longer held in registers; x L2->SM traffic = CTAs * m * K/S * 2 B, shared by the WR row warps).
//   MODE 4 = MODE 3 with the x copy issued BEFORE the W loads (x first: it is on the critical path of the first mma).
//   MODE 5 = MODE 3 with cp.async.ca (L1-allocating: co-resident CTAs of an SM share x through L1, as MODE 0's LDG.nc does).
//   MODE 6 = MODE 0 with the x B fragments loaded per k64 step (MT * 8 x registers live instead of KC * MT * 8).
//   MODE 7 = whole CTA slice in flight at t0 WITHOUT register cost: x (cp.async.ca, group 0) then every lane copies its own
//            W pieces with cp.async.cg into smem, one commit group per k64 step; step s computes after wait_group(KC-1-s)
//            (compute overlaps the stream inside the warp; lanes read only their own pieces -> no CTA sync for W).
//   MODE 8/9 = MODE 5 inside a ROW cluster of 2/4 CTAs: CTA rank r stages only token tiles n = r (mod XC) of x, the
//            B fragments of the other tiles are read from the peer's smem (ld.shared::cluster) -> x L2->SM traffic / XC.
// RT 16-row tiles per warp, WR x WK warps (rows x k), S = cluster split-K, MINB = min CTAs/SM (launch bounds),
// MT = n8 token tiles (m <= 8 MT). N, K fixed. grid = (N / (16 RT WR)) * S, cluster (S, 1, 1).
// Escapes: exact ORIGINAL bf16 bits patched in register before the mma (no placeholder, no correction term).
template <int RT, int WR, int WK, int S, int MODE, int MINB, int N, int K, int MT>
__global__ void __launch_bounds__(WR * WK * 32, MINB)
olk_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ esc, const __nv_bfloat16* __restrict__ x,
            __nv_bfloat16* __restrict__ out, int m, float scale, int ecap) {
  constexpr int NW = WR * WK, NT = NW * 32;
  constexpr int ROWS = 16 * RT * WR;
  constexpr int KC = K / (S * WK * 64);           // k64 steps per warp
  constexpr int UPW = KC * RT * 96;                // uint4 per warp
  constexpr int E = WR * RT * MT * 32;             // float4 partial elements per CTA
  constexpr bool CL = S > 1;
  constexpr bool XS = MODE == 3 || MODE == 4 || MODE == 5 || MODE == 7 || MODE == 8 || MODE == 9;
  constexpr bool XJ = MODE == 6;
  constexpr int XC = MODE == 8 ? 2 : (MODE == 9 ? 4 : 1);   // x shared over a row cluster of XC CTAs (DSMEM)
  constexpr int MTL = (MT + XC - 1) / XC;                   // token tiles held in this CTA's smem
  constexpr bool WSM = MODE == 7;                  // W via per-lane cp.async into smem, one commit group per k64 step
  constexpr int KS = K / S;                        // this CTA's k range
  constexpr int XLD = KS + 8;                      // smem x row stride (elements)
  static_assert(KC >= 1 && K == KC * S * WK * 64, "K split");
  static_assert(KC * RT * 4 <= 255, "unit index (8 bits in the escape entry)");
  static_assert(XC == 1 || S == 1, "DSMEM x sharing needs S == 1");
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) uint64_t s_bar[1];
  // smem map: [xs (MODE 3/4): 8 MT * XLD bf16] [red (WK > 1): NW*RT*MT*32 float4] [recv (leader, CL): (S-1)*E float4]
  constexpr int XBYTES = XS ? 8 * MTL * XLD * 2 : 0;
  constexpr int RBYTES = WK > 1 ? NW * RT * MT * 32 * 16 : 0;
  constexpr int WBYTES = WSM ? NW * UPW * 16 : 0;
  float4* red = reinterpret_cast<float4*>(smem + XBYTES + WBYTES);
  float4* recv = reinterpret_cast<float4*>(smem + XBYTES + WBYTES + RBYTES);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wr = warp % WR, wk = warp / WR;
  const int cta = blockIdx.x;
  const int tile = cta / S;
  const uint32_t rank = CL ? sl_rank() : 0u;
  const int g = lane >> 2, t = lane & 3;
  const uint32_t rbar = sl_smem(&s_bar[0]);
  const uint32_t xs0 = sl_smem(smem);
  const uint32_t wsm0 = sl_smem(smem + XBYTES) + (uint32_t)(warp * UPW + lane) * 16u;

  if (tid == 0) {
    if (CL && rank == 0) {
      sl_mbar_init(rbar, 1);
      sl_mbar_expect(rbar, (uint32_t)((S - 1) * E * 16));
    }
    if (CL) sl_fence_init();
  }
  auto stage_x = [&]() {
    constexpr int CR = KS / 8;                     // 16-B chunks per x row
    const __nv_bfloat16* xr = x + (size_t)rank * KS;
#pragma unroll 4
    const int xcr = XC > 1 ? (int)sl_rank() : 0;
    for (int i = tid; i < 8 * MTL * CR; i += NT) {
      const int lr = i / CR, c = i - lr * CR;
      const int r = 8 * ((lr >> 3) * XC + xcr) + (lr & 7);   // global token row held at local row lr
      const bool ok = r < m;
      if (MODE == 5 || MODE == 7 || XC > 1) ol_cp16z_ca(xs0 + (uint32_t)(lr * XLD + c * 8) * 2u, xr + (size_t)(ok ? r : 0) * K + c * 8, ok ? 16u : 0u);
      else ol_cp16z(xs0 + (uint32_t)(lr * XLD + c * 8) * 2u, xr + (size_t)(ok ? r : 0) * K + c * 8, ok ? 16u : 0u);
    }
  };
  if (MODE == 4 || MODE == 7) stage_x();
  if (WSM) {
    asm volatile("cp.async.commit_group;" ::: "memory");          // group 0: x
    const uint4* wp = wq + ((size_t)cta * NW + warp) * UPW + lane;
#pragma unroll
    for (int s = 0; s < KC; ++s) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int p = 0; p < 3; ++p)
          ol_cp16z(wsm0 + (uint32_t)(((s * RT + j) * 3 + p) * 32 * 16), wp + ((s * RT + j) * 3 + p) * 32, 16u);
      asm volatile("cp.async.commit_group;" ::: "memory");        // group 1 + s: W step s (this lane's pieces)
    }
  }
  // escape list of this warp (one coalesced load; latency hidden behind the weight stream)
  const int gw = cta * NW + warp;
  // ecap (4..32, chosen in prepare = smallest power of two >= the max list length) entries per warp: 16-128 B
  const uint32_t my_e = lane < ecap ? sl_lde(esc + (size_t)gw * ecap + lane) : 0xFFFFFFFFu;

  uint4 w[KC][RT][3];
  if (!WSM) {
    const uint4* wp = wq + ((size_t)cta * NW + warp) * UPW + lane;
#pragma unroll
    for (int s = 0; s < KC; ++s)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int p = 0; p < 3; ++p) w[s][j][p] = sl_ldw(wp + ((s * RT + j) * 3 + p) * 32);
  }
  // x: token 8n + g, k = kb + 64 s + 16 t + [0, 16)
  const int kb = (int)rank * (K / S) + wk * (K / (S * WK));
  const int kl = wk * (K / (S * WK));               // k offset inside this CTA's range (smem x)
  uint4 xv[(XS || XJ) ? 1 : KC][XS ? 1 : MT][2];
  if constexpr (!XS && !XJ) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const __nv_bfloat16* xp = x + (size_t)(8 * n + g) * K + kb + 16 * t;
#pragma unroll
      for (int s = 0; s < KC; ++s) {
        if (8 * n + g < m) {
          xv[s][n][0] = sl_ldx(xp + 64 * s);
          xv[s][n][1] = sl_ldx(xp + 64 * s + 8);
        } else {
          xv[s][n][0] = make_uint4(0u, 0u, 0u, 0u);
          xv[s][n][1] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  } else {
    if (MODE == 3 || MODE == 5 || XC > 1) stage_x();
    if (WSM) ol_cp_wait_n(KC);                       // x (group 0) landed; W groups may still be in flight
    else ol_cp_commit_wait();
    __syncthreads();
    if (XC > 1) {                                    // every CTA's x slice visible cluster-wide
      sl_cl_arrive();
      sl_cl_wait();
    }
  }
  if (CL) {
    if (!XS) __syncthreads();   // (XS already synced)       // leader's mbarrier init by tid 0 precedes every thread's cluster arrive
    sl_cl_arrive();
  }

  constexpr int CH = MT > 1 ? 1 : 2;              // independent mma chains per (tile, token tile)
  float acc2[RT][MT][CH][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int h = 0; h < CH; ++h)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc2[j][n][h][c] = 0.f;
  int ep = 0;
  uint32_t nxt = __shfl_sync(0xffffffffu, my_e, 0);
#pragma unroll
  for (int s = 0; s < KC; ++s) {
    if constexpr (WSM) {
      ol_cp_wait_n(KC - 1 - s);                      // this lane's W pieces of step s landed (own copies: no sync)
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int p = 0; p < 3; ++p) w[s][j][p] = sl_lds(wsm0 + (uint32_t)(((s * RT + j) * 3 + p) * 32 * 16));
    }
    uint32_t A[RT][4][4];
#pragma unroll
    for (int j = 0; j < RT; ++j) {
      const uint32_t la[4] = {w[s][j][0].x, w[s][j][0].y, w[s][j][0].z, w[s][j][0].w};
      const uint32_t lb[4] = {w[s][j][1].x, w[s][j][1].y, w[s][j][1].z, w[s][j][1].w};
      const uint32_t pp[4] = {w[s][j][2].x, w[s][j][2].y, w[s][j][2].z, w[s][j][2].w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        sl_decode(la[q], lb[q], pp[q], A[j][q]);
        const uint32_t u = (uint32_t)((s * RT + j) * 4 + q);
        while ((nxt >> 24) == u) {          // warp-uniform
          if ((uint32_t)lane == ((nxt >> 19) & 31u)) sl_patch(A[j][q], nxt);
          ++ep;
          nxt = ep < ecap ? __shfl_sync(0xffffffffu, my_e, ep) : 0xFFFFFFFFu;
        }
      }
    }
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      uint4 x0, x1;
      if constexpr (XS) {
        if constexpr (XC > 1) {
          const uint32_t la = xs0 + (uint32_t)((8 * (n / XC) + g) * XLD + kl + 64 * s + 16 * t) * 2u;
          const uint32_t ra = sl_mapa(la, (uint32_t)(n % XC));
          asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0.x), "=r"(x0.y), "=r"(x0.z), "=r"(x0.w) : "r"(ra));
          asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x1.x), "=r"(x1.y), "=r"(x1.z), "=r"(x1.w) : "r"(ra + 16u));
        } else {
          const uint4* xa = reinterpret_cast<const uint4*>(smem + (size_t)((8 * n + g) * XLD + kl + 64 * s + 16 * t) * 2);
          x0 = xa[0];
          x1 = xa[1];
        }
      } else if constexpr (XJ) {
        if (8 * n + g < m) {
          const __nv_bfloat16* xp = x + (size_t)(8 * n + g) * K + kb + 16 * t + 64 * s;
          x0 = sl_ldx(xp);
          x1 = sl_ldx(xp + 8);
        } else {
          x0 = make_uint4(0u, 0u, 0u, 0u);
          x1 = x0;
        }
      } else {
        x0 = xv[(XS || XJ) ? 0 : s][XS ? 0 : n][0];
        x1 = xv[(XS || XJ) ? 0 : s][XS ? 0 : n][1];
      }
      const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          sl_mma(acc2[j][n][CH > 1 ? (q & 1) : 0], A[j][q][0], A[j][q][1], A[j][q][2], A[j][q][3], xb[2 * q], xb[2 * q + 1]);
    }
  }
  float acc[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = CH > 1 ? acc2[j][n][0][c] + acc2[j][n][CH - 1][c] : acc2[j][n][0][c];

  // ---- reduction: warps (smem) -> CTA partial; cluster: push to leader (st.async) -> leader sums in rank order
  // element i = ((wr' * RT + j') * MT + n') * 32 + lane'
  if (WK > 1) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
        red[((warp * RT + j) * MT + n) * 32 + lane] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
    __syncthreads();
  }
  if (CL) sl_cl_wait();
  constexpr int EPT = WK > 1 ? (E + NT - 1) / NT : RT * MT;
#pragma unroll
  for (int ee = 0; ee < EPT; ++ee) {
    int i;
    float4 v;
    if (WK > 1) {
      i = tid + ee * NT;
      if (i >= E) break;
      v = red[i];                                   // warp wk = 0 (warp index wr): same element index
#pragma unroll
      for (int q = 1; q < WK; ++q) v = sl_add(v, red[(size_t)q * WR * RT * MT * 32 + i]);
    } else {
      const int j = ee / MT, n = ee % MT;
      i = ((wr * RT + j) * MT + n) * 32 + lane;
      v = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
    }
    if (CL) {
      if (rank != 0) {
        const uint32_t ra = sl_mapa(sl_smem(recv + (size_t)(rank - 1) * E + i), 0);
        sl_st_async(ra, v, sl_mapa(rbar, 0));
        continue;
      }
      sl_wait_cluster(rbar);
#pragma unroll
      for (int r = 1; r < S; ++r) v = sl_add(v, recv[(size_t)(r - 1) * E + i]);
    }
    const int l2 = i & 31, n2 = (i >> 5) % MT, tj = (i >> 5) / MT;   // tj = wr' * RT + j'
    const int row = tile * ROWS + tj * 16 + (l2 >> 2);
    const int t0 = 8 * n2 + 2 * (l2 & 3);
    if (t0 < m) {
      out[(size_t)t0 * N + row] = __float2bfloat16_rn(v.x * scale);
      out[(size_t)t0 * N + row + 8] = __float2bfloat16_rn(v.z * scale);
    }
    if (t0 + 1 < m) {
      out[(size_t)(t0 + 1) * N + row] = __float2bfloat16_rn(v.y * scale);
      out[(size_t)(t0 + 1) * N + row + 8] = __float2bfloat16_rn(v.w * scale);
    }
  }
  if constexpr (XC > 1) {
    sl_cl_arrive();
    sl_cl_wait();
  }
}

template <int RT, int WR, int WK, int S, int MODE, int MINB, int N, int K, int MT>
static int olk_launch_t(int64_t wq, int64_t esc, int64_t x, int64_t out, int m, float scale, int64_t stream, int query, int ecap) {
  constexpr int NW = WR * WK, NT = NW * 32, ROWS = 16 * RT * WR;
  constexpr int E = WR * RT * MT * 32;
  constexpr bool XS = MODE == 3 || MODE == 4 || MODE == 5 || MODE == 7 || MODE == 8 || MODE == 9;
  constexpr int XC = MODE == 8 ? 2 : (MODE == 9 ? 4 : 1);
  constexpr int MTL = (MT + XC - 1) / XC;
  constexpr int KC = K / (S * WK * 64), UPW = KC * RT * 96;
  auto kern = olk_kernel<RT, WR, WK, S, MODE, MINB, N, K, MT>;
  const size_t smem = (XS ? (size_t)8 * MTL * (K / S + 8) * 2 : 0) + (MODE == 7 ? (size_t)NW * UPW * 16 : 0) + (WK > 1 ? (size_t)NW * RT * MT * 32 * 16 : 0) +
                      (S > 1 ? (size_t)(S - 1) * E * 16 : 0);
  static bool ready = false;
  if (!ready) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
      cudaGetLastError();   // clear: a refused instance must not poison the next launch
      return -2;
    }
    if (S > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return -3;
    ready = true;
  }
  if (query == 2) {
    cudaFuncAttributes fa;
    if (cudaFuncGetAttributes(&fa, kern) != cudaSuccess) return -10;
    return fa.numRegs * 1000 + (int)(fa.localSizeBytes > 999 ? 999 : fa.localSizeBytes);
  }
  if (query == 0 && (m < 1 || m > 8 * MT)) return -5;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  lc.gridDim = dim3((N / ROWS) * S, 1, 1);
  lc.blockDim = dim3(NT, 1, 1);
  lc.dynamicSmemBytes = smem;
  lc.stream = (cudaStream_t)stream;
  if (S > 1 || XC > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S > 1 ? S : XC;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    lc.attrs = at;
    lc.numAttrs = 1;
  }
  if (query == 1) {
    int v = 0;
    cudaError_t e = (S > 1 || XC > 1) ? cudaOccupancyMaxActiveClusters(&v, kern, &lc)
                          : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kern, NT, smem);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kern, reinterpret_cast<const uint4*>(wq), reinterpret_cast<const uint32_t*>(esc),
                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out), m, scale, ecap);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
"""
_olc_CPP = r"""
#include <pybind11/pybind11.h>
#include <stdint.h>
int olk_launch(int cfg, int64_t wq, int64_t esc, int64_t x, int64_t out, int m, double scale, int64_t stream, int query, int ecap);
"""
def _olc_source(cfgs, N=1024, K=4096):
 """cfgs: list of (RT, WR, WK, S, MODE, NP) [slice N, K] or (RT, WR, WK, S, MODE, NP, N, K[, MT])."""
 cases = []
 for i, c in enumerate(cfgs):
  RT, WR, WK, S, MODE, NP = c[:6]
  n, k = (c[6], c[7]) if len(c) > 6 else (N, K)
  mt = c[8] if len(c) > 8 else 1
  cases.append(f"    case {i}: return olk_launch_t<{RT},{WR},{WK},{S},{MODE},{NP},{n},{k},{mt}>(wq, esc, x, out, m, (float)scale, stream, query, ecap);")
 return _olc_HEADER + (
  "\nint olk_launch(int cfg, int64_t wq, int64_t esc, int64_t x, int64_t out, int m, double scale, int64_t stream, int query, int ecap) {\n"
  "  switch (cfg) {\n" + "\n".join(cases) + "\n    default: return -99;\n  }\n}\n")
_olc_NS = _types.SimpleNamespace(CPP=_olc_CPP, HEADER=_olc_HEADER, source=_olc_source)
_ol__HERE = os.path.dirname(os.path.abspath(__file__))
_ol_N_SLICE, _ol_K_UNP = 1024, 4096
_ol_ESC_CAP = 32
def _ol_cfg_mt(c):
 """MT (n8 token tiles) of a 6/7-tuple cfg or a 9-tuple full instance."""
 return c[8] if len(c) > 8 else (c[6] if len(c) == 7 else 1)
def _ol_cfg_name(c):
 RT, WR, WK, S, MODE, NP = c[:6]
 mt = _ol_cfg_mt(c)
 return (f"ol{MODE}_rt{RT}wr{WR}wk{WK}s{S}b{NP}" + (f"mt{mt}" if mt > 1 else "")
  + (f"_n{c[6]}k{c[7]}" if len(c) > 8 else ""))
def _ol_geometry(c, N=_ol_N_SLICE, K=_ol_K_UNP):
 RT, WR, WK, S, MODE, NP = c[:6]
 ROWS = 16 * RT * WR
 assert N % ROWS == 0
 T = N // ROWS
 KC = K // (S * WK * 64)
 assert KC * S * WK * 64 == K and KC >= 1
 NW = WR * WK
 return dict(RT=RT, WR=WR, WK=WK, S=S, MODE=MODE, NP=NP, ROWS=ROWS, T=T, KC=KC, NW=NW, CTAS=T * S, NT=NW * 32,
  G=T * S * NW, MT=_ol_cfg_mt(c))
def _ol__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def _ol_choose_base(e):
 hist = torch.bincount(e.flatten(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 win = cs[16:257] - cs[1:242]
 return 108
def _ol__i32(t):
 t = t.to(torch.int64) & 0xFFFFFFFF
 return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
def _ol_encode(w):
 """W bf16 [N, K] -> canonical blocks int32 [N/16, K/64, 3, 32, 4] (planes La, Lb, P; lane; q) + escapes.
    Unit (tile T16, chunk C64, lane (g,t), q): k0 = 64 C64 + 16 t + 4 q; weights
      La bytes (a0 lo, a0 hi, a1 lo, a1 hi) = W[16T+g][k0], W[16T+g][k0+1], W[16T+g+8][k0], W[16T+g+8][k0+1]
      Lb bytes (a2, a3)                       = W[16T+g][k0+2], [k0+3], W[16T+g+8][k0+2], [k0+3]
    P byte i: bit7 s_a(i) | bits2..0 c_a(i)>>1 | bit3 s_b(i) | bits6..4 c_b((i+1)%4)>>1."""
 assert w.dtype == torch.bfloat16 and w.dim() == 2
 N, K = w.shape
 assert N % 16 == 0 and K % 64 == 0
 b = _ol__bits(w)
 s = (b >> 15) & 1
 e = (b >> 7) & 0xFF
 m = b & 0x7F
 base = _ol_choose_base(e)
 c = e - base
 ok = (c >= 0) & (c <= 15)
 c = torch.where(ok, c, torch.zeros_like(c))
 s = torch.where(ok, s, torch.zeros_like(s))
 m = torch.where(ok, m, torch.zeros_like(m))
 low = ((c & 1) << 7) | m
 ci = c >> 1
 T16, C64 = N // 16, K // 64
 def arr(t):
  t = t.view(T16, 2, 8, C64, 4, 4, 2, 2)
  t = t.permute(0, 3, 2, 4, 5, 6, 1, 7)
  return t.reshape(T16, C64, 32, 4, 2, 4)
 lo, sg, cc = arr(low), arr(s), arr(ci)
 La = lo[..., 0, 0] | (lo[..., 0, 1] << 8) | (lo[..., 0, 2] << 16) | (lo[..., 0, 3] << 24)
 Lb = lo[..., 1, 0] | (lo[..., 1, 1] << 8) | (lo[..., 1, 2] << 16) | (lo[..., 1, 3] << 24)
 P = torch.zeros_like(La)
 for i in range(4):
  pb = (sg[..., 0, i] << 7) | cc[..., 0, i] | (sg[..., 1, i] << 3) | (cc[..., 1, (i + 1) % 4] << 4)
  P = P | (pb << (8 * i))
 blocks = torch.stack([_ol__i32(La), _ol__i32(Lb), _ol__i32(P)], dim=2)
 rows, cols = torch.nonzero(~ok, as_tuple=True)
 pre = 2.0 ** (108 - base)
 tv = w[rows, cols].float()
 pv = (tv.double() * pre)
 pb16 = pv.float().to(torch.bfloat16)
 exact = bool(torch.equal(pb16.double(), pv)) and bool(torch.isfinite(pv).all())
 enc = {"blocks": blocks.contiguous(), "base": base, "N": N, "K": K, "scale": 2.0 ** (base - 108),
  "esc_r": rows, "esc_k": cols, "esc_v16": _ol__bits(pb16) if rows.numel() else rows.to(torch.int32),
  "esc_exact": exact, "n_esc": int(rows.numel())}
 return enc
def _ol_decode_units(blocks):
 """int32 [..., 3, 32, 4] -> decoded words int64 [..., 32, 4(q), 4(a0..a3)] (prescaled bf16x2)."""
 w = blocks.to(torch.int64) & 0xFFFFFFFF
 La, Lb, P = w[..., 0, :, :], w[..., 1, :, :], w[..., 2, :, :]
 ha = (P & 0x87878787) + 0x36363636
 rot = ((P << 4) | (P >> 28)) & 0xFFFFFFFF
 hb = (rot & 0x87878787) + 0x36363636
 def byte(v, i):
  return (v >> (8 * i)) & 0xFF
 def prmt(lo, hi, i0, i1):
  return byte(lo, i0) | (byte(hi, i0) << 8) | (byte(lo, i1) << 16) | (byte(hi, i1) << 24)
 return torch.stack([prmt(La, ha, 0, 1), prmt(La, ha, 2, 3), prmt(Lb, hb, 0, 1), prmt(Lb, hb, 2, 3)], dim=-1)
def _ol__h2f(h):
 h = torch.where(h >= 2 ** 15, h - 2 ** 16, h).to(torch.int16)
 return h.view(torch.bfloat16).double()
def _ol_decode_matrix(enc):
 """Prescaled-decoded blocks + escapes -> exact true W bf16 [N, K] (the S1 round-trip guard)."""
 N, K = enc["N"], enc["K"]
 T16, C64 = N // 16, K // 64
 a = _ol_decode_units(enc["blocks"])
 halves = torch.stack([a & 0xFFFF, (a >> 16) & 0xFFFF], -1)
 hv = halves.view(T16, C64, 8, 4, 4, 2, 2, 2)
 pre = hv.permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(N, K)
 s = (pre >> 15) & 1
 e = (pre >> 7) & 0xFF
 m = pre & 0x7F
 tb = (s << 15) | ((e - 108 + enc["base"]) << 7) | m
 tb = torch.where(tb >= 2 ** 15, tb - 2 ** 16, tb).to(torch.int16)
 out = tb.view(torch.bfloat16).clone()
 if enc["n_esc"]:
  v = enc["esc_v16"].to(torch.int64)
  out[enc["esc_r"], enc["esc_k"]] = (_ol__h2f(v) * enc["scale"]).to(torch.bfloat16)
 return out
def _ol_stream(enc, c):
 """Stream-ordered weights int32 [CTAS * NW * KC * RT * 3 * 32 * 4] and escape lists int32 [G, 32], or None."""
 gm = _ol_geometry(c, enc["N"], enc["K"])
 RT, WR, WK, S, KC, NW, T = gm["RT"], gm["WR"], gm["WK"], gm["S"], gm["KC"], gm["NW"], gm["T"]
 blocks = enc["blocks"]
 dev = blocks.device
 tile = torch.arange(T, device=dev).view(T, 1, 1, 1, 1, 1)
 rank = torch.arange(S, device=dev).view(1, S, 1, 1, 1, 1)
 wk = torch.arange(WK, device=dev).view(1, 1, WK, 1, 1, 1)
 wr = torch.arange(WR, device=dev).view(1, 1, 1, WR, 1, 1)
 sx = torch.arange(KC, device=dev).view(1, 1, 1, 1, KC, 1)
 j = torch.arange(RT, device=dev).view(1, 1, 1, 1, 1, RT)
 T16 = (tile * WR + wr) * RT + j
 C64 = (rank * WK + wk) * KC + sx
 T16, C64 = torch.broadcast_tensors(T16, C64)
 sel = blocks[T16.reshape(-1), C64.reshape(-1)]
 wq = sel.contiguous().view(-1)
 G = gm["G"]
 ecap = 4
 esc = torch.full((G, ecap), -1, dtype=torch.int32, device=dev)
 if enc["n_esc"]:
  r, k = enc["esc_r"].to(dev), enc["esc_k"].to(dev)
  T16e, rr = r // 16, r % 16
  h, g = rr // 8, rr % 8
  C64e, kk = k // 64, k % 64
  t, q, L, p = kk // 16, (kk % 16) // 4, (kk % 4) // 2, kk % 2
  lane = 4 * g + t
  word = 2 * L + h
  tile_e, rem = T16e // (WR * RT), T16e % (WR * RT)
  wr_e, j_e = rem // RT, rem % RT
  rank_e, rem2 = C64e // (WK * KC), C64e % (WK * KC)
  wk_e, s_e = rem2 // KC, rem2 % KC
  gw = (tile_e * S + rank_e) * NW + wk_e * WR + wr_e
  u = (s_e * RT + j_e) * 4 + q
  cnt = torch.bincount(gw, minlength=G)
  if int(cnt.max()) > _ol_ESC_CAP:
   return None
  while ecap < int(cnt.max()):
   ecap *= 2
  esc = torch.full((G, ecap), -1, dtype=torch.int32, device=dev)
  key = gw * 256 + u
  order = torch.argsort(key, stable=True)
  gws, us = gw[order], u[order]
  start = torch.zeros(G + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(gws.numel(), device=dev) - start[gws]
  v16 = enc["esc_v16"].to(dev).to(torch.int64)[order]
  entry = (us.long() << 24) | (lane[order].long() << 19) | (word[order].long() << 17) | (p[order].long() << 16) | v16
  esc[gws, slot] = _ol__i32(entry)
 return {"wq": wq, "esc": esc.contiguous(), "cfg": c, "gm": gm, "max_esc": int(((esc != -1).sum(1)).max()), "ecap": ecap}
_ol__EXT = {}
def _ol_build(cfgs, name=None):
 key = tuple(cfgs)
 if key in _ol__EXT:
  return _ol__EXT[key]
 from torch.utils.cpp_extension import load_inline
 import hashlib
 src = _olc_NS.source(list(cfgs))
 nm = name or ("item4_olat_olk_" + hashlib.sha256(src.encode()).hexdigest()[:12])
 ext = load_inline(nm, _olc_NS.CPP, cuda_sources=src, functions=["olk_launch"],
  extra_cuda_cflags=["-O3", "-std=c++17"], no_implicit_headers=True,
  with_pytorch_error_handling=False, verbose=False)
 _ol__EXT[key] = ext
 return ext
class _ol_Runner:
 def __init__(self, ext, idx, sp, scale, N=_ol_N_SLICE):
  self.ext, self.idx, self.sp, self.scale, self.N = ext, idx, sp, float(scale), N
  self.wq, self.esc = sp["wq"].data_ptr(), sp["esc"].data_ptr()
  self.ecap = int(sp.get("ecap", 32))
 def __call__(self, x, out=None):
  m = x.shape[0]
  if out is None:
   out = torch.empty((m, self.N), dtype=torch.bfloat16, device=x.device)
  rc = self.ext.olk_launch(self.idx, self.wq, self.esc, x.data_ptr(), out.data_ptr(), m, self.scale,
   torch.cuda.current_stream().cuda_stream, 0, self.ecap)
  if rc != 0:
   raise RuntimeError(f"olk launch {_ol_cfg_name(self.sp['cfg'])} rc {rc}")
  return out
 def regs(self):
  return self.ext.olk_launch(self.idx, 0, 0, 0, 0, 1, 1.0, 0, 2, 32)
 def occupancy(self):
  return self.ext.olk_launch(self.idx, 0, 0, 0, 0, 1, 1.0, 0, 1, 32)
def _ol_guard_identity(run, w_slice, rows_per=8):
 """e2e guard: one-hot rows through the kernel must return W's columns bit for bit. Returns #mismatching columns."""
 N, K = w_slice.shape
 dev = w_slice.device
 bad = torch.zeros((), dtype=torch.int64, device=dev)
 eye = torch.eye(K, dtype=torch.bfloat16, device=dev)
 for i in range(0, K, rows_per):
  o = run(eye[i:i + rows_per].contiguous())
  bad += (o.float() != w_slice[:, i:i + rows_per].t().float()).any(1).sum()
 return int(bad)
def _ol_full(c, N, K):
 return tuple(c[:6]) + (N, K, _ol_cfg_mt(c))
def _ol_prepare_layer(w, cfg_for_m, guard=True, ext=None, insts=None):
 """General [N, K] bf16 layer (N % 16 == 0, K % 64 == 0), m <= 8: cfg_for_m {m: 6-tuple}.  ext/insts: a shared build
    whose instance list contains full(c, N, K) for every routed c (else one is built here)."""
 N, K = w.shape
 enc = _ol_encode(w.contiguous())
 st = {"runners": {}, "N": N, "K": K, "info": {"base": enc["base"], "n_esc": enc["n_esc"], "esc_exact": enc["esc_exact"]}}
 if not enc["esc_exact"]:
  st["info"]["fail"] = "escape not exactly representable prescaled"
  return st
 if not torch.equal(_ol_decode_matrix(enc).view(torch.int16), w.contiguous().view(torch.int16)):
  st["info"]["fail"] = "codec round trip"
  return st
 if not w.is_cuda:
  return st
 if ext is None:
  insts = sorted(set(_ol_full(c, N, K) for c in cfg_for_m.values()))
  ext = _ol_build(insts)
 guarded = {}
 for mm, c in cfg_for_m.items():
  fc = _ol_full(c, N, K)
  if fc not in guarded:
   sp = _ol_stream(enc, c)
   if sp is None:
    guarded[fc] = None
    st["info"][f"fail_{_ol_cfg_name(fc)}"] = "escape cap"
    continue
   r = _ol_Runner(ext, insts.index(fc), sp, enc["scale"], N)
   nb = _ol_guard_identity(r, w) if guard else 0
   st["info"][f"guard_{_ol_cfg_name(fc)}"] = nb
   guarded[fc] = r if nb == 0 else None
  if guarded[fc] is not None:
   st["runners"][mm] = guarded[fc]
 return st
def _ol_handles(m, st):
 return m in st["runners"]
def _ol_handles_x(x, st):
 """shape/layout check (host only, no sync): m routed and x 16-B aligned for the vector loads."""
 return x.shape[0] in st["runners"] and x.dtype == torch.bfloat16 and x.shape[1] == st.get("K", _ol_K_UNP) and x.data_ptr() % 16 == 0
def _ol_kernel_fn(data, st):
 x = data["x"]
 if not x.is_contiguous():
  x = x.contiguous()
 return st["runners"][x.shape[0]](x)
_ol_NS = _types.SimpleNamespace(prepare_layer=_ol_prepare_layer, handles_x=_ol_handles_x, cfg_name=_ol_cfg_name)
def _olat_unit_prepare(weights, routes):
 st = {}
 by = {}
 for ly, lo, hi, cfg in routes:
  for mm in range(lo, hi + 1):
   by.setdefault(ly, {})[mm] = tuple(cfg)
 for ly, cfm in by.items():
  w = weights[ly]
  if ly == "unpooler" and max(cfm) <= 8:
   w = w[:1024]
  s2 = _ol_NS.prepare_layer(w.contiguous(), cfm)
  if s2["runners"]:
   st[ly] = s2
 return st
def _olat_unit_run(data, st, cfg):
 c = data["config"]
 x = data["x"]
 s2 = st.get(c["layer"])
 if (s2 is None or c["n"] != s2["N"] or x.dim() != 2 or x.shape[1] != s2["K"] or x.shape[0] not in s2["runners"]
  or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16 != 0):
  return None
 return s2["runners"][x.shape[0]](x)
_i33rs_N_OUT, _i33rs_K_DIM = (256, 8192)
_i33rs_NCH = _i33rs_K_DIM // 64
_i33rs_CUDA_SRC = '''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rsk {

__device__ __forceinline__ void ldw(int4& v, const int4* p) {
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
}
__device__ __forceinline__ void ldx(uint32_t* v, const void* p) {
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
}
__device__ __forceinline__ uint32_t crank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void c_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void c_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void c_wait_acquire() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void st_cluster(const void* local, uint32_t rank, float4 v) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(local), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(r), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

__device__ __forceinline__ void store_slot(float* __restrict__ out, int v, float4 s, int t0, int MT, int m) {
  const int ln = v & 31, nt = (v >> 5) % MT, rt = (v >> 5) / MT;
  const int row = (t0 + rt) * 16 + (ln >> 2);
  const int tok = nt * 8 + (ln & 3) * 2;
  if (tok < m) { out[(size_t)tok * 256 + row] = s.x; out[(size_t)tok * 256 + row + 8] = s.z; }
  if (tok + 1 < m) { out[(size_t)(tok + 1) * 256 + row] = s.y; out[(size_t)(tok + 1) * 256 + row + 8] = s.w; }
}

template <int MT, int RT, int KU, int NW, int MODE, int S>
__global__ void __launch_bounds__((NW + ((MODE == 6 || MODE == 16) ? 1 : 0)) * 32) rs_kernel(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, float4* __restrict__ ws,
                                                     int* __restrict__ cnt, int m, int sxm) {
  static_assert(S * NW * KU == 128, "K split");
  static_assert(MODE != 6 || NW > 1, "MODE 6 needs NW > 1");
  constexpr int NV = RT * MT * 32;           // float4 partial slots per CTA
  constexpr int NT = NW * 32;
  constexpr int NI = (NV + NT - 1) / NT;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int tg = blockIdx.x / S;
  const int split = (MODE == 1 || MODE == 4 || MODE == 8) ? (int)crank() : (int)(blockIdx.x % S);
  const int t0 = tg * RT;
  extern __shared__ __align__(16) unsigned char rs_smem[];
  float4* part = reinterpret_cast<float4*>(rs_smem);       // [NW][NV]
  constexpr int NO4 = NV / S;                  // MODE 4: slots owned per rank (NV % S == 0)
  __shared__ __align__(8) uint64_t rs_mbar;
  if (MODE == 4 && threadIdx.x == 0) {
    const uint32_t mb = (uint32_t)__cvta_generic_to_shared(&rs_mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1; }" :: "r"(mb), "r"(NO4 * (S - 1) * 16) : "memory");
  }
  // MODE 6 (no cluster): warp NW is an aux warp (no W / x / mma): it zeroes 1/G of out at t=0 and arrives (release) on an
  // in-call counter (G = gridDim.x CTAs, a power of 2, all co-resident: checked at prepare; see the wait); after the
  // CTA\'s smem reduce over its NW warps every thread red.add.v4\'s its (token, 4 rows) items once all G tickets are in.
  const bool aux = ((MODE == 6 || MODE == 16)) && (warp == NW);
  int4 w[KU][RT][8];
  uint32_t xw[KU][MT][8];
  // MODE 16 = MODE 6 + STAGGERED ISSUE: warp w issues its W / x loads only after warp w-1 has issued its own (named-barrier
  // chain, ids 1..NW-1). An SM\'s requests are served about in issue order and ptxas puts all LDGs of a warp on ONE
  // scoreboard (its first mma waits for its last load), so with round-robin issue every warp computes only after the whole
  // burst; staggered, warp w\'s data land at ~w/NW of the burst and its mma overlaps the later warps\' loads.
  static_assert(MODE != 16 || NW <= 16, "MODE 16: barrier ids 1..NW-1");
  if (MODE == 16 && !aux && warp > 0) asm volatile("bar.sync %0, 64;" :: "r"(warp) : "memory");
  if (!aux) {
#pragma unroll
  for (int k = 0; k < KU; k++) {
    const int c = (split * NW + warp) * KU + k;
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
      const int4* p = wp + ((size_t)((t0 + rt) * 128 + c) * 8) * 32 + lane;
#pragma unroll
      for (int j = 0; j < 8; j++) ldw(w[k][rt][j], p + j * 32);
    }
#pragma unroll
    for (int nt = 0; nt < MT; nt++) {
      int tok = nt * 8 + (lane >> 2);
      tok = tok < m ? tok : m - 1;
      const __nv_bfloat16* xp = x + (size_t)tok * sxm + c * 64 + (lane & 3) * 16;
      ldx(&xw[k][nt][0], xp);
      ldx(&xw[k][nt][4], xp + 8);
    }
  }
  }
  if (MODE == 16 && !aux && warp < NW - 1) asm volatile("bar.arrive %0, 64;" :: "r"(warp + 1) : "memory");
  if ((MODE == 6 || MODE == 16) && aux && lane == 0) {
    const int G = (int)gridDim.x;
    float4* o4 = reinterpret_cast<float4*>(out);
    const int n4 = m * 64, per = (n4 + G - 1) / G, b = (int)blockIdx.x * per, e = min(n4, b + per);
    for (int i = b; i < e; ++i) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    unsigned rs_tk;   // (the ticket value is not needed any more: the same atom as before, kept for its timing)
    asm volatile("atom.add.release.gpu.u32 %0, [%1], 1;" : "=r"(rs_tk) : "l"(cnt) : "memory");   // arrival (see the wait)
  }
  // keep every load issued before the first mma: ptxas does not move memory ops across a barrier (without one it
  // interleaves loads with mma to save registers -> few bytes in flight; found in b02/b03: 32 regs, 2x slower)
  // (bar.sync does NOT stop it for ld.global.nc; barrier.cluster.arrive does -- also valid for a 1-CTA implicit cluster)
  c_arrive_relaxed();
  // two accumulator planes (hi / lo) x RT x MT independent mma chains; summed hi + lo in a fixed order afterwards
  float acc2[2][RT][MT][4];
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int rt = 0; rt < RT; rt++)
#pragma unroll
      for (int nt = 0; nt < MT; nt++) { acc2[p][rt][nt][0] = 0.f; acc2[p][rt][nt][1] = 0.f; acc2[p][rt][nt][2] = 0.f; acc2[p][rt][nt][3] = 0.f; }
  if (!aux)
#pragma unroll
  for (int k = 0; k < KU; k++)
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int p = 0; p < 2; p++)
#pragma unroll
        for (int rt = 0; rt < RT; rt++)
#pragma unroll
          for (int nt = 0; nt < MT; nt++) {
            const int4 a = w[k][rt][p * 4 + q];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                         : "+f"(acc2[p][rt][nt][0]), "+f"(acc2[p][rt][nt][1]), "+f"(acc2[p][rt][nt][2]), "+f"(acc2[p][rt][nt][3])
                         : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(xw[k][nt][2 * q]), "r"(xw[k][nt][2 * q + 1]));
          }
  float acc[RT][MT][4];
#pragma unroll
  for (int rt = 0; rt < RT; rt++)
#pragma unroll
    for (int nt = 0; nt < MT; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) acc[rt][nt][e] = acc2[0][rt][nt][e] + acc2[1][rt][nt][e];
  if ((MODE == 6 || MODE == 16)) {
    const unsigned rs_G = gridDim.x, rs_sh = 32u - (31u - (unsigned)__clz((int)rs_G)), rs_low = (1u << rs_sh) - 1u;
    if (aux && lane == 0) {          // bounded wait (trap after 2 s of %globaltimer): every CTA of this call zeroed its slice of out
      // in-call counter (0 before and after every call): arrival +1, departure +(2^32 / G - 1), G = gridDim.x a power of 2
      // (checked at prepare): v = (arrivals - departures) + departures * 2^sh, G arrivals + G departures = 2^32 = 0
      if (rs_G < 2u || (rs_G & (rs_G - 1u))) __trap();
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (unsigned it = 1;; ++it) {
        unsigned v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
        if ((v & rs_low) + (v >> rs_sh) >= rs_G) break;   // = arrivals
        if ((it & 255u) == 0u) {   // the clock is read every 256 polls (keeps the poll loop as tight as the base\'s)
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 2000000000ull) __trap();
        }
      }
    }
    __syncwarp();
    c_wait_acquire();
    if (!aux) {
#pragma unroll
      for (int rt = 0; rt < RT; rt++)
#pragma unroll
        for (int nt = 0; nt < MT; nt++)
          part[warp * NV + (rt * MT + nt) * 32 + lane] = make_float4(acc[rt][nt][0], acc[rt][nt][1], acc[rt][nt][2], acc[rt][nt][3]);
    }
    __syncthreads();                 // partials in smem + (via the aux warp\'s acquire) out zeroed by every CTA
    const float* pf = reinterpret_cast<const float*>(part);
    for (int it = threadIdx.x; it < RT * MT * 32; it += (NW + 1) * 32) {   // item = (rt, token, 4 rows) -> one red.add.v4
      const int rt = it / (MT * 32), rem = it % (MT * 32), t = rem >> 2, r4 = rem & 3;
      if (t < m) {
        const int nt = t >> 3, tl = t & 7;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int r = r4 * 4 + j, ln = (r & 7) * 4 + (tl >> 1), comp = (tl & 1) + 2 * (r >> 3);
          const int idx = ((rt * MT + nt) * 32 + ln) * 4 + comp;
          float s = pf[idx];
#pragma unroll
          for (int q = 1; q < NW; q++) s += pf[q * NV * 4 + idx];
          v[j] = s;
        }
        atomicAdd(reinterpret_cast<float4*>(out + (size_t)t * 256 + (t0 + rt) * 16 + r4 * 4), make_float4(v[0], v[1], v[2], v[3]));
      }
    }
    // departure after this CTA\'s red.adds (not next to the other CTAs\' polls on the same line): the G departures return the
    // counter to 0; each comes after its own CTA\'s wait, so no CTA can still be waiting when the counter wraps to 0
    if (aux && lane == 0) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(cnt), "r"(rs_low) : "memory");
    return;
  }
  if (MODE != 1 && MODE != 4) c_wait_acquire();   // pairs the arrive (MODE 1/4 wait before their DSMEM traffic)
  if (NW > 1) {
#pragma unroll
    for (int rt = 0; rt < RT; rt++)
#pragma unroll
      for (int nt = 0; nt < MT; nt++)
        part[warp * NV + (rt * MT + nt) * 32 + lane] = make_float4(acc[rt][nt][0], acc[rt][nt][1], acc[rt][nt][2], acc[rt][nt][3]);
    __syncthreads();
  }
  float4 mine[NI];
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const int v = threadIdx.x + i * NT;
    if (v < NV) {
      if (NW > 1) {
        float4 s = part[v];
#pragma unroll
        for (int q = 1; q < NW; q++) s = add4(s, part[q * NV + v]);
        mine[i] = s;
      } else {
        const int rt = (v >> 5) / MT, nt = (v >> 5) % MT;   // NW == 1: v == lane + 32 * (rt * MT + nt)
        mine[i] = make_float4(acc[rt][nt][0], acc[rt][nt][1], acc[rt][nt][2], acc[rt][nt][3]);
      }
    }
  }
  if (MODE == 8 || MODE == 9) {                // DIAGNOSTIC (wrong for S > 1): no cross-CTA reduce; 9 also writes the slab
    if (MODE == 9) {
#pragma unroll
      for (int i = 0; i < NI; i++) { const int v = threadIdx.x + i * NT; if (v < NV) __stcg(&ws[((size_t)tg * S + split) * NV + v], mine[i]); }
    }
    if (split == 0) {
#pragma unroll
      for (int i = 0; i < NI; i++) { const int v = threadIdx.x + i * NT; if (v < NV) store_slot(out, v, mine[i], t0, MT, m); }
    }
    return;
  }
  if (MODE == 0) {
#pragma unroll
    for (int i = 0; i < NI; i++) { const int v = threadIdx.x + i * NT; if (v < NV) store_slot(out, v, mine[i], t0, MT, m); }
    return;
  }
  if (MODE == 1) {
    constexpr int NO = (NV + S - 1) / S;
    float4* recv = part + NW * NV;                             // [S][NO]
    c_wait_acquire();                                          // every CTA of the cluster is running
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const int v = threadIdx.x + i * NT;
      if (v < NV) {
        const int owner = v % S, slot = v / S;
        float4* dst = recv + split * NO + slot;
        if (owner == split) *dst = mine[i];
        else st_cluster(dst, (uint32_t)owner, mine[i]);
      }
    }
    c_arrive_release();
    c_wait_acquire();
    for (int slot = threadIdx.x; slot < NO; slot += NT) {
      const int v = slot * S + split;
      if (v < NV) {
        float4 s = recv[slot];
#pragma unroll
        for (int r = 1; r < S; r++) s = add4(s, recv[r * NO + slot]);
        store_slot(out, v, s, t0, MT, m);
      }
    }
    return;
  }
  if (MODE == 4) {
    // point-to-point: st.async into the owner\'s recv slot + complete_tx on the owner\'s mbarrier; no 2nd cluster barrier
    float4* recv = part + NW * NV;                             // [S][NO4]
    c_wait_acquire();                                          // every CTA of the cluster runs + its mbarrier is initialised
    const uint32_t mb_local = (uint32_t)__cvta_generic_to_shared(&rs_mbar);
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const int v = threadIdx.x + i * NT;
      if (v < NV) {
        const int owner = v % S, slot = v / S;
        float4* dst = recv + split * NO4 + slot;
        if (owner == split) *dst = mine[i];
        else {
          uint32_t a = (uint32_t)__cvta_generic_to_shared(dst), ra, rb;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(owner));
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(mb_local), "r"(owner));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ra), "f"(mine[i].x), "f"(mine[i].y), "f"(mine[i].z), "f"(mine[i].w), "r"(rb) : "memory");
        }
      }
    }
    __syncthreads();                                           // own-slot plain stores visible CTA-wide
    {
      uint32_t done = 0;
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (unsigned it = 1; !done; ++it) {   // bounded: traps after 2 s of %globaltimer (clock read every 256 polls)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(mb_local) : "memory");
        if (!done && (it & 255u) == 0u) {
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
          if (t1 - t0 > 2000000000ull) __trap();
        }
      }
    }
    for (int slot = threadIdx.x; slot < NO4; slot += NT) {
      const int v = slot * S + split;
      float4 s = recv[slot];
#pragma unroll
      for (int r = 1; r < S; r++) s = add4(s, recv[r * NO4 + slot]);
      store_slot(out, v, s, t0, MT, m);
    }
    return;
  }
  // MODE 2 / 3: global slabs + last arriver (2: atom.acq_rel.gpu; 3: thread-0 __threadfence + relaxed atomicAdd)
  // counters are 128 B apart (one L2 line each)
  __shared__ int rs_last;
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const int v = threadIdx.x + i * NT;
    if (v < NV) __stcg(&ws[((size_t)tg * S + split) * NV + v], mine[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {                     // gpu-scope release of the CTA\'s slab (cumulative via bar.sync) + acquire
    int prev;
    if (MODE == 2) asm volatile("atom.add.acq_rel.gpu.s32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt + tg * 32) : "memory");
    else { __threadfence(); prev = atomicAdd(cnt + tg * 32, 1); __threadfence(); }
    rs_last = (prev == S - 1);
  }
  __syncthreads();
  if (!rs_last) return;
#pragma unroll
  for (int i = 0; i < NI; i++) {
    const int v = threadIdx.x + i * NT;
    if (v < NV) {
      float4 t[S];
#pragma unroll
      for (int sp = 0; sp < S; sp++) t[sp] = (sp == split) ? mine[i] : __ldcg(&ws[((size_t)tg * S + sp) * NV + v]);
      float4 s = t[0];
#pragma unroll
      for (int sp = 1; sp < S; sp++) s = add4(s, t[sp]);
      store_slot(out, v, s, t0, MT, m);
    }
  }
  if (threadIdx.x == 0) asm volatile("st.relaxed.gpu.s32 [%0], 0;" :: "l"(cnt + tg * 32) : "memory");
}


// ---- MODE 5: FP32-FMA single pass, NO cross-CTA reduce (duo-style geometry, own code) ----
// CTA = R whole rows x all K; NW warps split K (KW = 8192 / NW cols each); lane holds float4 W[r][warp*KW + i*128 + 4*lane]
// for i < NI = KW / 128 (all issued first), then per token: 8-B x loads (4 bf16), FP32 FFMA; warp shfl reduce
// (fixed xor order) -> smem -> fixed-order sum over warps -> out. Exact FP32 products of the FP32 weights.
template <int M, int R, int NW>
__global__ void __launch_bounds__(NW * 32) rf_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int m, int sxm) {
  constexpr int KW = 8192 / NW, NI = KW / 128;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int row0 = blockIdx.x * R;
  __shared__ float red[NW][R * M];
  float4 wv[R][NI];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int i = 0; i < NI; i++) {
      const float* p = w + (size_t)(row0 + r) * 8192 + warp * KW + i * 128 + lane * 4;
      asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(wv[r][i].x), "=f"(wv[r][i].y), "=f"(wv[r][i].z), "=f"(wv[r][i].w) : "l"(p));
    }
  c_arrive_relaxed();
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int t = 0; t < M; t++) acc[r][t] = 0.f;
#pragma unroll
  for (int t = 0; t < M; t++) {
    if (t < m) {
      uint32_t xv[NI][2];
#pragma unroll
      for (int i = 0; i < NI; i++) {
        const __nv_bfloat16* p = x + (size_t)t * sxm + warp * KW + i * 128 + lane * 4;
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(xv[i][0]), "=r"(xv[i][1]) : "l"(p));
      }
#pragma unroll
      for (int i = 0; i < NI; i++) {
        const float x0 = __uint_as_float(xv[i][0] << 16), x1 = __uint_as_float(xv[i][0] & 0xffff0000u);
        const float x2 = __uint_as_float(xv[i][1] << 16), x3 = __uint_as_float(xv[i][1] & 0xffff0000u);
#pragma unroll
        for (int r = 0; r < R; r++) {
          float a = acc[r][t];
          a = fmaf(wv[r][i].x, x0, a); a = fmaf(wv[r][i].y, x1, a); a = fmaf(wv[r][i].z, x2, a); a = fmaf(wv[r][i].w, x3, a);
          acc[r][t] = a;
        }
      }
    }
  }
  c_wait_acquire();
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int t = 0; t < M; t++) {
      float v = acc[r][t];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[warp][r * M + t] = v;
    }
  __syncthreads();
  for (int v = threadIdx.x; v < R * M; v += NW * 32) {
    const int r = v / M, t = v % M;
    if (t < m) {
      float s = red[0][v];
#pragma unroll
      for (int q = 1; q < NW; q++) s += red[q][v];
      out[(size_t)t * 256 + row0 + r] = s;
    }
  }
}

template <int MT, int RT, int KU, int NW, int MODE>
static int launch_t(int64_t wp, int64_t x, int64_t out, int64_t ws, int64_t cnt, int m, int sxm, int64_t stream, int query) {
  if constexpr (MODE == 5) {
    auto fn = rf_kernel<MT * 8, RT, NW>;
    if (query == 1) { int nb = -1; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, NW * 32, 0); return nb; }
    if (query == 2) return -1;
    if (query == 3) { cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, fn); return fa.numRegs * 1000 + (int)(fa.localSizeBytes); }
    fn<<<256 / RT, NW * 32, 0, (cudaStream_t)stream>>>((const float*)wp, (const __nv_bfloat16*)x, (float*)out, m, sxm);
    return (int)cudaGetLastError();
  } else {
  constexpr int S = 128 / (NW * KU);
  constexpr int NV = RT * MT * 32;
  constexpr int NO = (NV + S - 1) / S;
  auto fn = rs_kernel<MT, RT, KU, NW, MODE, S>;
  const int bytes = (NW > 1 ? NW * NV * 16 : 16) + (MODE == 1 ? S * NO * 16 : 0) + (MODE == 4 ? NV * 16 : 0);
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if ((MODE == 1 || MODE == 4 || MODE == 8) && S > 8) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    configured = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16 / RT * S); cfg.blockDim = dim3((NW + ((MODE == 6 || MODE == 16) ? 1 : 0)) * 32); cfg.dynamicSmemBytes = bytes; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = (MODE == 1 || MODE == 4 || MODE == 8) ? 1 : 0;
  if (query == 1) {   // max active blocks per SM
    int nb = -1; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, (NW + ((MODE == 6 || MODE == 16) ? 1 : 0)) * 32, bytes); return nb;
  }
  if (query == 2) {   // max active clusters (MODE 1) on the device
    if (MODE != 1 && MODE != 4 && MODE != 8) return -1;
    int nc = -1; cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, fn, &cfg); return e == cudaSuccess ? nc : -1000 - (int)e;
  }
  if (query == 3) {   // registers per thread
    cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, fn); return fa.numRegs * 1000 + (int)(fa.localSizeBytes);
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, fn, (const int4*)wp, (const __nv_bfloat16*)x, (float*)out, (float4*)ws, (int*)cnt, m, sxm);
  return (int)e;
  }
}

}  // namespace rsk

#define RS_CASE(MT, RT, KU, NW, MODE) \\
  if (rt == RT && ku == KU && nw == NW && mode == MODE) return rsk::launch_t<MT, RT, KU, NW, MODE>(wp, x, out, ws, cnt, m, sxm, stream, query);
int rs_launch_mt@@MT@@(int rt, int ku, int nw, int mode, int64_t wp, int64_t x, int64_t out, int64_t ws, int64_t cnt,
              int m, int sxm, int64_t stream, int query) {
  @@CASES@@
  return -99;
}
'''
_i33rs__ARGS = 'int rt, int ku, int nw, int mode, int64_t wp, int64_t x, int64_t out, int64_t ws, int64_t cnt, int m, int sxm, int64_t stream, int query'
def _i33rs__cpp_src(mts):
 decl = ''.join((f'int rs_launch_mt{mt}({_i33rs__ARGS});\n' for mt in mts))
 body = ''.join((f'  if (mt == {mt}) return rs_launch_mt{mt}(rt, ku, nw, mode, wp, x, out, ws, cnt, m, sxm, stream, query);\n' for mt in mts))
 return f'#include <torch/extension.h>\n#include <stdint.h>\n{decl}int rs_launch(int mt, {_i33rs__ARGS}) {{\n{body}  return -98;\n}}\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{ m.def("rs_launch", &rs_launch); }}\n'
_i33rs_GEOMS = [(1, 2, 4, 1), (1, 2, 8, 1), (1, 2, 4, 4), (1, 2, 8, 4), (1, 1, 8, 4), (2, 2, 4, 4), (1, 4, 4, 4), (1, 4, 2, 4), (2, 1, 8, 4), (1, 1, 16, 4), (2, 2, 2, 4), (1, 8, 2, 4), (2, 4, 2, 4), (1, 1, 16, 2), (1, 2, 8, 9), (1, 2, 4, 8), (1, 2, 16, 4), (1, 2, 8, 6), (1, 2, 8, 16)]
_i33rs_MTS = (1, 2, 3, 4, 5)
_i33rs_DEFAULT = {'all': [1, 2, 8, 1]}
_i33rs__EXT = None
def _i33rs__cases(mt, geoms):
 return '\n  '.join((f'RS_CASE({mt}, {rt}, {ku}, {nw}, {mo})' for rt, ku, nw, mo in geoms))
def _i33rs_ext(geoms=None, mts=_i33rs_MTS, verbose=False):
 global _i33rs__EXT
 geoms = [tuple(g) for g in geoms or _i33rs_GEOMS]
 key = (tuple(geoms), tuple(mts))
 if _i33rs__EXT is None or _i33rs__EXT[0] != key:
  srcs = [_i33rs_CUDA_SRC.replace('@@MT@@', str(mt)).replace('@@CASES@@', _i33rs__cases(mt, geoms)) for mt in mts]
  cpp = _i33rs__cpp_src(mts)
  cap = torch.cuda.get_device_capability()
  arch = f'{cap[0]}{cap[1]}' + ('a' if cap[0] >= 9 else '')
  name = 'i33_rs_' + hashlib.sha256((''.join(srcs) + cpp + arch).encode()).hexdigest()[:12]
  os.environ.setdefault('MAX_JOBS', str(max(4, min(16, os.cpu_count() or 4))))
  import tempfile
  from torch.utils.cpp_extension import load
  d = os.path.join(tempfile.gettempdir(), name + '_src')
  os.makedirs(d, exist_ok=True)
  paths = []
  for fn, txt in [('main.cpp', cpp)] + [(f'rs_mt{mt}.cu', sr) for mt, sr in zip(mts, srcs)]:
   p = os.path.join(d, fn)
   if not os.path.exists(p) or open(p).read() != txt:
    open(p, 'w').write(txt)
   paths.append(p)
  mod = load(name, paths, extra_cflags=['-O2', '-std=c++20'], extra_cuda_cflags=['-O3', '-std=c++20', f'-gencode=arch=compute_{arch},code=sm_{arch}'], verbose=verbose)
  _i33rs__EXT = (key, mod)
 return _i33rs__EXT[1]
def _i33rs_pack(w32):
 w32 = w32.contiguous().float()
 hi = w32.to(torch.bfloat16)
 lo = (w32 - hi.float()).to(torch.bfloat16)
 P = torch.stack([hi, lo], 0)
 P = P.view(2, 16, 2, 8, 128, 4, 4, 2, 2)
 P = P.permute(1, 4, 0, 6, 3, 5, 7, 2, 8).contiguous()
 return P.view(torch.int32).reshape(-1)
def _i33rs_emulate(x, wp_i32):
 P = wp_i32.view(torch.bfloat16).view(16, 128, 2, 4, 8, 4, 2, 2, 2)
 P = P.permute(2, 0, 7, 4, 1, 5, 3, 6, 8).reshape(2, 256, 8192)
 W = P[0].double() + P[1].double()
 return (x.double() @ W.t()).float()
def _i33rs__cfg_list(m, cfgs):
 c = cfgs.get(str(m)) or cfgs.get(m) or cfgs.get('all')
 if c and isinstance(c[0], (list, tuple)):
  return [[int(v) for v in g] for g in c]
 return [[int(v) for v in c]]
def _i33rs__fits(E, m, g, sms):
 rt, ku, nw, mode = g
 mt = (m + 7) // 8
 q1 = E.rs_launch(mt, rt, ku, nw, mode, 0, 0, 0, 0, 0, m, _i33rs_K_DIM, 0, 1)
 q2 = E.rs_launch(mt, rt, ku, nw, mode, 0, 0, 0, 0, 0, m, _i33rs_K_DIM, 0, 2)
 q3 = E.rs_launch(mt, rt, ku, nw, mode, 0, 0, 0, 0, 0, m, _i33rs_K_DIM, 0, 3)
 if mode == 5:
  grid, S = (256 // rt, 1)
 else:
  S = 128 // (nw * ku)
  grid = 16 // rt * S
 ok = q2 >= grid // S if mode in (1, 4, 8) else q1 * sms >= grid
 if mode in (6, 16) and (grid < 2 or grid & (grid - 1)):
  ok = False   # the in-call counter needs a power-of-2 grid
 return (ok and q3 % 1000 == 0, (tuple(g), 'grid', grid, 'blk/SM', q1, 'clusters', q2, 'regs', q3 // 1000, 'lmem', q3 % 1000, 'ok', ok))
def _i33rs_prepare(weights, cfgs=None, geoms=None, verbose=True, **kw):
 w = weights['router']
 dev = w.device
 E = _i33rs_ext(geoms)
 cfgs = dict(cfgs or _i33rs_DEFAULT)
 wp = _i33rs_pack(w).to(dev)
 sms = torch.cuda.get_device_properties(dev).multi_processor_count
 st = {'wp': wp, 'w32': w.contiguous().float(), 'cfgs': cfgs, 'E': E, 'ws': torch.zeros(2 * 1024 * 1024, dtype=torch.float32, device=dev), 'cnt': torch.zeros(128 * 32, dtype=torch.int32, device=dev)}
 per_m, info = ({}, {})
 for m in range(1, 41):
  cands = _i33rs__cfg_list(m, cfgs)
  pick, inf = (None, [])
  for g in cands:
   ok, i = _i33rs__fits(E, m, g, sms)
   inf.append(i)
   if ok:
    pick = g
    break
  per_m[m] = tuple(pick or cands[-1])
  info[m] = inf
 st['per_m'], st['info'] = (per_m, info)
 if verbose:
  for m in (1, 8, 9, 16, 17, 24, 32, 33):
   print('rs info', m, 'pick', per_m[m], info[m], flush=True)
 g = torch.Generator(device='cpu').manual_seed(1)
 diag = any((g[3] in (8, 9) for g in per_m.values()))
 for m in () if diag else (1, 8, 9, 16, 17, 32, 33):
  x = torch.randn(m, _i33rs_K_DIM, generator=g).to(torch.bfloat16).to(dev)
  o = _i33rs_kernel_fn({'x': x, 'config': {'m': m, 'n': _i33rs_N_OUT, 'k': _i33rs_K_DIM, 'layer': 'router'}}, st)
  ref = x.double() @ w.double().t()
  err = float((o.double() - ref).norm() / ref.norm())
  o2 = _i33rs_kernel_fn({'x': x, 'config': {'m': m, 'n': _i33rs_N_OUT, 'k': _i33rs_K_DIM, 'layer': 'router'}}, st)
  assert torch.equal(o, o2) or per_m[m][3] in (6, 16), f'rs: nondeterministic at m={m}'   # MODE 6: FP32 red.add order
  assert err < 2e-05, f'rs: self-check m={m} rel err {err}'
 torch.cuda.synchronize()
 return st
_i33rs_PM_OVR = {}   # call-time knob (lanes): {str(m): [rt, ku, nw, mode]} overrides the prepared per-m geometry; {} = served (rs MODE 16 at m 8/16/32)
def _i33rs_kernel_fn(data, state):
 x = data['x']
 m = x.shape[0]
 rt, ku, nw, mode = (_i33rs_PM_OVR.get(str(m)) if _i33rs_PM_OVR else None) or state['per_m'][m]
 mt = (m + 7) // 8
 out = torch.empty((m, _i33rs_N_OUT), dtype=torch.float32, device=x.device)
 wptr = state['w32'].data_ptr() if mode == 5 else state['wp'].data_ptr()
 e = state['E'].rs_launch(mt, rt, ku, nw, mode, wptr, x.data_ptr(), out.data_ptr(), state['ws'].data_ptr(), state['cnt'].data_ptr() + (4 * 32 * (64 + m) if mode in (6, 16) else 0), m, x.stride(0), torch.cuda.current_stream().cuda_stream, 0)
 if e != 0:
  raise RuntimeError(f'rs_launch error {e} (m={m}, cfg={(rt, ku, nw, mode)})')
 return out
_i33rs_UNIT_CFGS = {'8': [[1, 2, 8, 16], [1, 2, 16, 4], [1, 2, 8, 4]], '9': [1, 1, 16, 4], '16': [[1, 2, 8, 16], [1, 2, 16, 4], [1, 1, 16, 4]], '32': [[1, 2, 8, 16], [1, 2, 8, 6], [1, 2, 4, 4]], 'all': [[1, 1, 8, 4], [1, 2, 4, 4], [1, 2, 8, 4]]}  # proj-router: K-split 4 (64 CTAs x 512 thr) at m 8 / 16
def _i33rs_unit_prepare(weights, routes):
 return _i33rs_prepare(weights, cfgs=_i33rs_UNIT_CFGS, verbose=False)
def _i33rs_unit_run(data, st, cfg):
 m = data['x'].shape[0]
 c = data['config']
 if c['layer'] != 'router' or m not in st['per_m'] or c['n'] != _i33rs_N_OUT or (c['k'] != _i33rs_K_DIM) or (data['x'].shape[1] != _i33rs_K_DIM):
  return None
 return _i33rs_kernel_fn(data, st)
import types as _types
import hashlib
import os
import torch
import sys
_qx8u__qx8_QX8_CU_SOURCE = r"""// item31-qkv "qx8" (= qx7 + XS 3: XS 1 cp.async x with an XOR swizzle instead of row padding -> the whole x slice fits
// resident at m32 with 3 CTAs/SM: XR = XP, every part issued up front, waits are satisfied early) "qx7" (= qx5 diag bits + XS 2: x parts by cp.async.bulk row copies completing on mbarriers; consumers wait
// on the mbarrier only (no named barrier / convoy); with XR = XP the whole x slice is resident (no refills at all))
// (v3: EXACT-BITS decode (no prescaled domain, output scale 1; root rule 08:31Z) + escapes patched into
// the A registers before the MMA; no escape warp): lossless-12-bit skinny GEMM (out[m, n] = x[m, k] . W[n, k], 1 <= m <= 32) for qkv_gate-class shapes.
// Own code (item31-qkv), DERIVED from item4-s-wsplit's "ws" kernel (ws.cu): same 12-bit fragment-native unit format
// (item4-lossless / item14 mma12), same 7-op PRMT decode, same escape warp and the same cluster-DSMEM
// "push, one barrier, local reduce" split-K protocol (all credited to item4-s-wsplit / item14 / item4-lossless;
// the register-direct swap-AB mma.sync streaming + cluster split-K technique was studied by them in v18 (MIT)).
//
// What is NEW here (item31-qkv): x is staged ONCE per CTA in shared memory (cp.async, XR-deep ring of PCH-chunk parts,
// one named barrier per part per k-warp group) and shared by the WR row-warps of the CTA; B fragments are read with
// conflict-free LDS.128 (row stride = odd number of 16-B units) using ws's k-permutation (lane t owns k t*16..t*16+15
// of each 64-k chunk).  This cuts x L2->SM traffic by WR x and frees the x prefetch registers, so the weight stream can
// be kept ST units deep per warp (>= 64 KB in flight per SM) at m = 16..32.
//
// Geometry (template MT, RT, WR, WK, S, ST, PF, MINB, XS, PCH, XR):
//   grid (S, N / (16 RT WR)), cluster (S, 1, 1): one cluster = one row group (ROWS = 16 RT WR rows), its S CTAs split K.
//   CTA = WR x WK compute warps + 1 escape warp. Compute warp (wr, wk) of rank r owns row tiles (by WR + wr) RT + j and
//   KU consecutive 64-k chunks starting at (r WK + wk) KU.  Weights register-direct (ld.global.nc.L1::no_allocate,
//   ST chunks in flight) from a STEP-MAJOR physical order (ws layout).
//   XS 0: x B fragments from global (ws behaviour).  XS 1: from the shared x ring (k-warp group wk has its own ring of
//   XR buffers x [m][PCH*64 + 8] bf16; part p = chunks [p PCH, (p+1) PCH) of the group's K range).
#include <cuda_bf16.h>
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#else
#include <cuda/std/cstdint>
using namespace cuda::std;
#endif

#define QXD __device__ __forceinline__
#define KU_ANY_ST true
#define QX_EPL 4  // escape entries per escape-warp lane: <= 128 escapes per row group (checked in prepare)

QXD int4 qx_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
QXD uint4 qx_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
QXD uint4 qx_lds(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
QXD uint32_t qx_hi(uint32_t c, uint32_t e0k) {  // (c & 0x87878787) + E0 * 0x01010101: sign | (exp >> 1) per byte
  return (c & 0x87878787u) + e0k;
}
QXD uint32_t qx_prmt(uint32_t a, uint32_t b, uint32_t sel) {  // volatile: keeps the decode next to its MMAs
  uint32_t d;
  asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
QXD void qx_mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
QXD uint32_t qx_smem(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
QXD void qx_cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
QXD void qx_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
QXD void qx_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
template <int ID, int NT>
QXD void qx_barc() { asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(NT) : "memory"); }
template <int WK, int NT>
QXD void qx_bar(int wk) {  // compile-time barrier ids (a runtime id makes ptxas reserve all 16)
  if (WK == 1 || wk == 0) qx_barc<1, NT>();
  else if (WK == 2 || wk == 1) qx_barc<2, NT>();
  else if (WK == 3 || wk == 2) qx_barc<3, NT>();
  else qx_barc<4, NT>();
}
QXD void qx_mb_init(uint32_t a, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(cnt) : "memory"); }
QXD void qx_mb_expect(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}
QXD void qx_bulk_row(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
QXD void qx_mb_wait(uint32_t a, uint32_t parity) {   // bounded: lazy %globaltimer deadline, trap after 2 s
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra QXD_%=;\nmov.u64 t0, 0;\nQXR_%=:\nmov.u32 n, 256;\nQXW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra QXD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra QXW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra QXR_%=;\ntrap;\nQXD_%=:\n}\n"
               ::"r"(a), "r"(parity) : "memory");
}
QXD uint32_t qx_mapa(uint32_t a, uint32_t rank) {
  uint32_t d;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(rank));
  return d;
}
QXD void qx_st4_cluster(uint32_t a, float4 v) {
  asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
QXD void qx_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
QXD void qx_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
QXD void qx_cwait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
QXD uint32_t qx_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

// dynamic smem bytes of the x ring
template <int MT, int WK, int XS, int PCH, int XR>
struct QxSmem {
  static constexpr int ROWB = XS == 3 ? PCH * 128 : (PCH * 64 + 8) * 2;  // bytes per token row (XS 3: swizzled, no pad)
  static constexpr int BUF = MT * 8 * ROWB;                 // one part buffer (allocated for 8 MT rows)
  static constexpr int BYTES = XS ? WK * XR * BUF : 0;
};

// v3 format (item31-qkv): per matrix E0; a weight with exponent e in [2 E0, 2 E0 + 15] is stored as low byte
// ((e & 1) << 7 | mantissa) + nibble (sign, (e >> 1) - E0); decode rebuilds the ORIGINAL bf16 bits exactly:
// high byte = (nibble & 0x87) + E0 (no carries: E0 + 7 <= 127).  Every other weight (zero, denormal, out of window)
// is an ESCAPE: its original 16 bits are patched into the decoded A register before the MMA by the owning lane
// (per-warp lane-parallel list of <= 32 entries: local chunk | j << 8 | row << 12 | kk << 16, bf16 bits).
template <int MT, int RT, int WR, int WK, int S, int ST, int PF, int MINB, int XS, int PCH, int XR>
__global__ void __launch_bounds__(WR * WK * 32, MINB) qx_gemm(const int4* __restrict__ wp,
                                                       const __nv_bfloat16* __restrict__ x,
                                                       __nv_bfloat16* __restrict__ out,
                                                       const int2* __restrict__ esc, int m, int N, int K, int KU,
                                                       int BL, float scale, int diag) {
  constexpr int NW = WR * WK, RTW = WR * RT, ROWS = 16 * RTW;
  constexpr int NP = MT * 4, PPO = (NP + S - 1) / S;
  constexpr int NSLOT = PPO * RTW * 8;
  using SM = QxSmem<MT, WK, XS, PCH, XR>;
  __shared__ __align__(16) float4 red[S * WK * NSLOT];
  __shared__ __align__(8) unsigned long long xfull[XS == 2 ? WK * XR : 1];
  __shared__ int xcnt[XS == 2 ? WK * XR : 1];
  extern __shared__ __align__(16) unsigned char qx_dyn[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int rank = (int)qx_rank();  // == blockIdx.x (cluster dims (S, 1, 1), grid.x == S)
  const int by = blockIdx.y;
  const int GX = gridDim.y;
  const int G = GX * S * NW;
  {
    const int wr = warp % WR, wk = warp / WR;
    const int gw = (by * S + rank) * NW + warp;
    const int c0 = (rank * WK + wk) * KU;
    const int4* wq = wp + (size_t)gw * RT * 96 + lane;
    const size_t sstr = (size_t)G * RT * 96;
    const int2 my_esc = ((diag & 1) || (PF & 256)) ? make_int2(255, 0) : __ldg(esc + (size_t)gw * 32 + lane);
    // PF bit 256 (proj-codec P): one packed 32-bit escape entry per lane, see _qx8u__qx8_pack_tab
    const uint32_t my_ep = ((diag & 1) || !(PF & 256)) ? 15u : (uint32_t)__ldg(reinterpret_cast<const int*>(esc) + (size_t)gw * 32 + lane);
    const uint32_t e0k = (uint32_t)BL;  // E0 * 0x01010101

    float acc[RT][MT][4];
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int n = 0; n < MT; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][n][c] = 0.f;

    int4 w[ST][RT][3];
    // XS 0: x B fragments from global (L1/L2), prefetched ST chunks ahead together with the weights (ws style)
    uint4 xv[XS ? 1 : ST][MT][2];
    const __nv_bfloat16* xg[MT];
#pragma unroll
    for (int n = 0; n < MT; ++n) xg[n] = x + (size_t)min(n * 8 + g, m - 1) * K + (size_t)c0 * 64 + t * 16;
    const int4* wn = wq;
    int xn = 0;
    auto load = [&](int slot) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < 3; ++l) w[slot][j][l] = qx_ldw(wn + j * 96 + l * 32);
      wn += sstr;
      if constexpr (!XS && !(PF & 16)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          xv[slot][n][0] = qx_ldx(xg[n] + xn);
          xv[slot][n][1] = qx_ldx(xg[n] + xn + 8);
        }
        xn += 64;
      }
    };
    // PF bit 32 (proj-codec F1w): split refill - the slot's weights are re-requested right after its decode (before the
    // escape patch and the MMAs), its x after the MMAs (they still read it): an escape patch no longer delays the W stream.
    const int4* wn2 = wq + (size_t)ST * sstr;
    int xn2 = ST * 64;
    auto loadw = [&](int slot) {
#pragma unroll
      for (int j = 0; j < RT; ++j)
#pragma unroll
        for (int l = 0; l < 3; ++l) w[slot][j][l] = qx_ldw(wn2 + j * 96 + l * 32);
      wn2 += sstr;
    };
    auto loadx = [&](int slot) {
      if constexpr (!XS && !(PF & 16)) {
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          xv[slot][n][0] = qx_ldx(xg[n] + xn2);
          xv[slot][n][1] = qx_ldx(xg[n] + xn2 + 8);
        }
      }
      xn2 += 64;
    };
    const int KUr = (diag & 2) ? 0 : KU;
    if (KUr) {
#pragma unroll
      for (int s = 0; s < ST; ++s) load(s);
    }
    uint32_t xrow[MT];
    const uint32_t xring = qx_smem(qx_dyn) + (uint32_t)(wk * XR * SM::BUF);
    const int XP = KU / PCH;
    const int gt = wr * 32 + lane;
    constexpr int PU = PCH * 8;
    auto issue_x = [&](int p) {
      if (p < XP) {
        const uint32_t dst = xring + (uint32_t)((p % XR) * SM::BUF);
        const __nv_bfloat16* src = x + (size_t)c0 * 64 + (size_t)p * PCH * 64;
        constexpr int NU = MT * 8 * PU, NJ = (NU + WR * 32 - 1) / (WR * 32);
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int u = gt + j * WR * 32;
          const int r = u / PU, cu = u % PU;
          if (r < m) qx_cp16(dst + r * SM::ROWB + ((XS == 3 ? (cu ^ (r & 1)) : cu) * 16), src + (size_t)r * K + cu * 8);
        }
      }
      qx_commit();
    };
#pragma unroll
    for (int n = 0; n < MT; ++n) xrow[n] = (uint32_t)(min(n * 8 + g, m - 1) * SM::ROWB + t * 32);
    uint32_t xsw[MT];  // XS 3: 16-B unit swizzle of the row (u0 at +sw, u1 at +16-sw)
#pragma unroll
    for (int n = 0; n < MT; ++n) xsw[n] = XS == 3 ? (uint32_t)((min(n * 8 + g, m - 1) & 1) * 16) : 0u;
    // XS 2: bulk row copies on mbarriers (lane r copies token row r); issued by one warp of the k-group
    auto issue_x2 = [&](int p) {
      if (p < XP) {
        const int b = p % XR;
        const uint32_t mb = qx_smem(&xfull[wk * XR + b]);
        if (lane == 0) qx_mb_expect(mb, (uint32_t)(m * PCH * 128));
        __syncwarp();
        const uint32_t dst = xring + (uint32_t)(b * SM::BUF);
        const __nv_bfloat16* src = x + (size_t)c0 * 64 + (size_t)p * PCH * 64;
        for (int r = lane; r < m; r += 32) qx_bulk_row(dst + r * SM::ROWB, src + (size_t)r * K, PCH * 128, mb);
      }
    };
    if constexpr (XS == 2) {
      if (tid == 0) {
        for (int i2 = 0; i2 < WK * XR; ++i2) {
          qx_mb_init(qx_smem(&xfull[i2]), 1);
          xcnt[i2] = 0;
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncthreads();
      if (KUr && wr == 0) {
        for (int p = 0; p < XR; ++p) issue_x2(p);
      }
    } else if (XS && KUr) {
#pragma unroll
      for (int p = 0; p < XR - 1; ++p) if (!(PF & 16)) issue_x(p);
    }
    qx_arrive_relaxed();  // phase 0: "I am running" (overlaps the main loop)

    uint32_t xbuf = xring;
#pragma unroll 1
    for (int i = 0; i < KUr; i += ST) {
#pragma unroll
      for (int s = 0; s < ST; ++s) {
        const int c = i + s;
        if ((KU_ANY_ST) && c >= KUr) break;  // ST need not divide KU (warp-uniform)
        if (XS && ((PCH % ST == 0) ? (s == 0 && (i % PCH) == 0) : ((c % PCH) == 0))) {
          const int p = c / PCH;
          if constexpr (XS == 2) {
            if (p > 0) {  // release part p - 1; the LAST warp of the group to release it refills its buffer
              const int b = (p - 1) % XR;
              __syncwarp();
              int old = 0;
              if (lane == 0) old = atomicAdd(&xcnt[wk * XR + b], 1);
              old = __shfl_sync(0xffffffffu, old, 0);
              if (old == WR - 1) {
                if (lane == 0) xcnt[wk * XR + b] = 0;
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                issue_x2(p - 1 + XR);
              }
            }
            qx_mb_wait(qx_smem(&xfull[wk * XR + p % XR]), (uint32_t)((p / XR) & 1));
          } else if constexpr (!(PF & 16)) {
            qx_wait<XR - 2 < 0 ? 0 : XR - 2>();
            qx_bar<WK, WR * 32>(wk);
            issue_x(p + XR - 1);
          }

          xbuf = xring + (uint32_t)((p % XR) * SM::BUF);
        }
        const uint32_t xoff = xbuf + (c % PCH) * 128;
        uint32_t A[RT][4][4];
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const uint32_t la[4] = {(uint32_t)w[s][j][0].x, (uint32_t)w[s][j][0].y, (uint32_t)w[s][j][0].z,
                                  (uint32_t)w[s][j][0].w};
          const uint32_t lb[4] = {(uint32_t)w[s][j][1].x, (uint32_t)w[s][j][1].y, (uint32_t)w[s][j][1].z,
                                  (uint32_t)w[s][j][1].w};
          const uint32_t pp[4] = {(uint32_t)w[s][j][2].x, (uint32_t)w[s][j][2].y, (uint32_t)w[s][j][2].z,
                                  (uint32_t)w[s][j][2].w};
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t ha = qx_hi(pp[q], e0k);
            const uint32_t hb = qx_hi(__funnelshift_l(pp[q], pp[q], 4), e0k);
            A[j][q][0] = qx_prmt(la[q], ha, 0x5140);
            A[j][q][1] = qx_prmt(la[q], ha, 0x7362);
            A[j][q][2] = qx_prmt(lb[q], hb, 0x5140);
            A[j][q][3] = qx_prmt(lb[q], hb, 0x7362);
          }
        }
        if constexpr ((PF & 32) != 0) {
          if (c + ST < KUr) loadw(s);
        }
        if constexpr ((PF & 256) != 0) {  // ---- escapes of chunk c, packed entries: one shfl, no field decode
          unsigned bal = __ballot_sync(0xffffffffu, (my_ep & 15u) == (uint32_t)c);
          while (bal) {
            const int src = __ffs(bal) - 1;
            bal &= bal - 1;
            const uint32_t v = __shfl_sync(0xffffffffu, my_ep, src);
            const int ri = lane == (int)((v >> 4) & 31u) ? (int)((v >> 9) & 63u) : -1;
            const uint32_t put = (v & 0x8000u) ? (v & 0xFFFF0000u) : (v >> 16);
            const uint32_t keep = (v & 0x8000u) ? 0x0000FFFFu : 0xFFFF0000u;
#pragma unroll
            for (int j = 0; j < RT; ++j)
#pragma unroll
              for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int rr = 0; rr < 4; ++rr)
                  A[j][qq][rr] = (ri == j * 16 + qq * 4 + rr) ? ((A[j][qq][rr] & keep) | put) : A[j][qq][rr];
          }
        } else
        {  // ---- escapes of chunk c: patch the exact bf16 bits into the owning lane's A register (usually none)
          unsigned bal = __ballot_sync(0xffffffffu, (my_esc.x & 255) == c);
          while (bal) {
            const int src = __ffs(bal) - 1;
            bal &= bal - 1;
            const int pk = __shfl_sync(0xffffffffu, my_esc.x, src);
            const uint32_t wb = (uint32_t)__shfl_sync(0xffffffffu, my_esc.y, src) & 0xFFFFu;
            const int jj = (pk >> 8) & 15, r = (pk >> 12) & 15, kk = (pk >> 16) & 63;
            const bool owner = (g == (r & 7)) && (t == (kk >> 4));
            const int qo = (kk >> 2) & 3, ro = ((kk >> 1) & 1) * 2 + (r >> 3);
            const uint32_t keep = (kk & 1) ? 0x0000FFFFu : 0xFFFF0000u;
            const uint32_t put = (kk & 1) ? (wb << 16) : wb;
#pragma unroll
            for (int j = 0; j < RT; ++j)
#pragma unroll
              for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int rr = 0; rr < 4; ++rr)
                  A[j][qq][rr] = (owner && j == jj && qq == qo && rr == ro) ? ((A[j][qq][rr] & keep) | put) : A[j][qq][rr];
          }
        }
        if constexpr (!(PF & 4) && !(PF & 32)) {
          if (c + ST < KUr) load(s);
        }
#pragma unroll
        for (int n = 0; n < MT; ++n) {
          uint4 u0 = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u), u1 = u0;
          if constexpr (!(PF & 16)) {
            u0 = XS ? qx_lds(xoff + xrow[n] + xsw[n]) : xv[XS ? 0 : s][n][0];
            u1 = XS ? qx_lds(xoff + xrow[n] + 16 - xsw[n]) : xv[XS ? 0 : s][n][1];
          }
          if constexpr ((PF & 8) != 0) {  // DIAG: no MMA; keep every loaded word alive with a cheap xor fold
            uint32_t f = u0.x ^ u0.y ^ u0.z ^ u0.w ^ u1.x ^ u1.y ^ u1.z ^ u1.w;
#pragma unroll
            for (int j = 0; j < RT; ++j)
#pragma unroll
              for (int l = 0; l < 3; ++l) f ^= (uint32_t)w[s][j][l].x ^ (uint32_t)w[s][j][l].y ^ (uint32_t)w[s][j][l].z ^ (uint32_t)w[s][j][l].w;
            acc[0][n][0] += __uint_as_float(f & 0x007fffffu);
            continue;
          }
#pragma unroll
          for (int j = 0; j < RT; ++j) {
            qx_mma(acc[j][n], A[j][0][0], A[j][0][1], A[j][0][2], A[j][0][3], u0.x, u0.y);
            qx_mma(acc[j][n], A[j][1][0], A[j][1][1], A[j][1][2], A[j][1][3], u0.z, u0.w);
            qx_mma(acc[j][n], A[j][2][0], A[j][2][1], A[j][2][2], A[j][2][3], u1.x, u1.y);
            qx_mma(acc[j][n], A[j][3][0], A[j][3][1], A[j][3][2], A[j][3][3], u1.z, u1.w);
          }
        }
        if constexpr ((PF & 32) != 0) {
          if (c + ST < KUr) loadx(s);
        }
        if constexpr ((PF & 4) != 0 && !(PF & 32)) {  // refill this slot first: the escape fix-up below is off the load path
          if (c + ST < KUr) load(s);
        }
      }
    }
    if constexpr (XS == 1 || XS == 3) qx_wait<0>();  // no cp.async may be in flight at exit
    qx_cwait();    // phase 0 complete: every CTA of the cluster is running -> its shared memory is addressable
    const int q = rank * WK + wk;
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      const int p = n * 4 + t;
      if (2 * p < m) {
        const int own = p % S, lp = p / S;
#pragma unroll
        for (int j = 0; j < RT; ++j) {
          const int rtile = wr * RT + j;
          const uint32_t la = qx_smem(&red[((q * PPO + lp) * RTW + rtile) * 8 + g]);
          qx_st4_cluster(qx_mapa(la, (uint32_t)own), make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]));
        }
      }
    }
  }
  qx_arrive_release();  // phase 1: my pushes are visible
  qx_cwait();
  // ------------------------------------------------------------------ owner: local fixed-order reduce
  for (int sl = tid; sl < NSLOT; sl += NW * 32) {
    const int gg = sl & 7, rest = sl >> 3, rtile = rest % RTW, lp = rest / RTW;
    const int p = lp * S + rank;
    if (p >= NP || 2 * p >= m) continue;
    float4 v = red[sl];
#pragma unroll 4
    for (int qq = 1; qq < S * WK; ++qq) {
      const float4 u = red[qq * NSLOT + sl];
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    const int row = by * ROWS + rtile * 16 + gg;
    const int tok = 2 * p;
    out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x);
    out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z);
    if (tok + 1 < m) {
      out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y);
      out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w);
    }
  }
}

#ifndef __CUDACC_RTC__
#define QX_T int MT, int RT, int WR, int WK, int S, int ST, int PF, int MINB, int XS, int PCH, int XR
#define QX_A MT, RT, WR, WK, S, ST, PF, MINB, XS, PCH, XR

template <QX_T>
static void qx_cfg(cudaLaunchConfig_t& lc, cudaLaunchAttribute* at, int N) {
  auto kern = qx_gemm<QX_A>;
  constexpr int ROWS = 16 * RT * WR;
  constexpr int DSM = QxSmem<MT, WK, XS, PCH, XR>::BYTES;
  static bool attr = false;
  if (!attr) {
    attr = true;
    if (S > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (DSM > 0) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, DSM);
  }
  lc.gridDim = dim3(S, N / ROWS, 1);
  lc.blockDim = dim3(WR * WK * 32, 1, 1);
  lc.dynamicSmemBytes = DSM;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  lc.attrs = at;
  lc.numAttrs = 1;
}

template <QX_T>
static int qx_launch_t(int64_t wp, int64_t x, int64_t out, int64_t tab, int m, int N, int K, int BL, float scale,
                       int diag, int64_t stream) {
  constexpr int ROWS = 16 * RT * WR;
  if (N % ROWS) return -2;
  const int C = K / 64;
  if (K % 64 || C % (S * WK)) return -3;
  const int KU = C / (S * WK);
  if (KU < ST) return -4;
  if (m < 1 || m > MT * 8) return -5;
  if (XS && (KU % PCH)) return -6;
  if (XS && XR < 2) return -7;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  qx_cfg<QX_A>(lc, at, N);
  lc.stream = (cudaStream_t)stream;
  cudaError_t e = cudaLaunchKernelEx(&lc, qx_gemm<QX_A>, reinterpret_cast<const int4*>(wp),
                                     reinterpret_cast<const __nv_bfloat16*>(x), reinterpret_cast<__nv_bfloat16*>(out),
                                     reinterpret_cast<const int2*>(tab), m, N, K, KU, BL, scale, diag);
  return e == cudaSuccess ? 0 : -1000 - (int)e;
}

// max co-resident clusters of this config on the current device (occupancy API, cluster-aware)
template <QX_T>
static int qx_occ_t(int N) {
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute at[1];
  qx_cfg<QX_A>(lc, at, N);
  int v = 0;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&v, qx_gemm<QX_A>, &lc);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return -1000 - (int)e;
  }
  return v;
}

template <QX_T>
static int qx_regs_t() {
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, qx_gemm<QX_A>) != cudaSuccess) return -10;
  return fa.numRegs * 1000 + (int)(fa.localSizeBytes < 999 ? fa.localSizeBytes : 999);
}
#endif
"""
_qx8u__qx8__HERE = os.path.dirname(os.path.abspath(__file__))
def _qx8u__qx8__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
def _qx8u__qx8_choose_e0(e):
 """E0 in 1..120 maximizing the count of exponents in the 16-wide window [2 E0, 2 E0 + 15]."""
 hist = torch.bincount(e.flatten(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 best, be = -1, 1
 for e0 in range(1, 121):
  v = int(cs[2 * e0 + 16] - cs[2 * e0])
  if v > best:
   best, be = v, e0
 return be
def _qx8u__qx8__i32(t):
 t = t.to(torch.int64) & 0xFFFFFFFF
 return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
def _qx8u__qx8__perm(a, NRB, C):
 """[N, K] (row = rb 16 + h 8 + g, k = c 64 + t 16 + s 4 + q 2 + e) -> [NRB, C, 32 (g 4 + t), 4 (s), 8 (q 4 + h 2 + e)]."""
 return a.reshape(NRB, 2, 8, C, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(NRB, C, 32, 4, 8)
def _qx8u__qx8__unperm(v, NRB, C):
 """inverse of _perm: [NRB, C, 32, 4, 8] -> [N, K]."""
 v = v.reshape(NRB, C, 8, 4, 4, 2, 2, 2)
 return v.permute(0, 6, 2, 1, 3, 4, 5, 7).reshape(NRB * 16, C * 64)
def _qx8u__qx8_encode(w):
 """W bf16 [N, K] -> dict(units int32 [NRB, C, 3, 32, 4], E0, escapes (row, k, original bf16 bits)).
    Exact-bits format: non-escape weights decode to their ORIGINAL bf16 bits (no prescale, output scale 1)."""
 assert w.dtype == torch.bfloat16 and w.dim() == 2
 N, K = w.shape
 assert N % 16 == 0 and K % 64 == 0
 NRB, C = N // 16, K // 64
 b = _qx8u__qx8__bits(w)
 s = (b >> 15) & 1
 e = (b >> 7) & 0xFF
 mant = b & 0x7F
 E0 = _qx8u__qx8_choose_e0(e)
 ok = (e >= 2 * E0) & (e <= 2 * E0 + 15)
 zero = torch.zeros_like(e)
 lo = _qx8u__qx8__perm(torch.where(ok, ((e & 1) << 7) | mant, zero), NRB, C)
 ch = _qx8u__qx8__perm(torch.where(ok, (e >> 1) - E0, zero), NRB, C)
 sg = _qx8u__qx8__perm(torch.where(ok, s, zero), NRB, C)
 del e, mant, zero
 la = lo[..., 0] | (lo[..., 1] << 8) | (lo[..., 2] << 16) | (lo[..., 3] << 24)
 lb = lo[..., 4] | (lo[..., 5] << 8) | (lo[..., 6] << 16) | (lo[..., 7] << 24)
 pb = [(sg[..., i] << 7) | ch[..., i] | (sg[..., 4 + i] << 3) | (ch[..., 4 + (i + 1) % 4] << 4) for i in range(4)]
 p = pb[0] | (pb[1] << 8) | (pb[2] << 16) | (pb[3] << 24)
 del lo, ch, sg, pb
 units = _qx8u__qx8__i32(torch.stack([la, lb, p], dim=2))
 rows, cols = torch.nonzero(~ok, as_tuple=True)
 ebits = b[rows, cols].contiguous()
 return {"units": units.contiguous(), "E0": E0, "e0k": E0 * 0x01010101, "scale": 1.0, "N": N, "K": K, "NRB": NRB,
  "C": C, "esc_r": rows, "esc_k": cols, "esc_bits": ebits}
def _qx8u__qx8_decode_units(units, NRB, C, E0):
 """torch mirror of the kernel decode: units [NRB, C, 3, 32, 4] -> bf16 bits int64 [N, K] (escapes: placeholder)."""
 q = units.to(torch.int64) & 0xFFFFFFFF
 la, lb, p = q[:, :, 0], q[:, :, 1], q[:, :, 2]
 e0k = E0 * 0x01010101
 ha = ((p & 0x87878787) + e0k) & 0xFFFFFFFF
 rot = ((p << 4) | (p >> 28)) & 0xFFFFFFFF
 hb = ((rot & 0x87878787) + e0k) & 0xFFFFFFFF
 byte = lambda v, i: (v >> (8 * i)) & 0xFF
 vals = [byte(la, j) | (byte(ha, j) << 8) for j in range(4)] + [byte(lb, j) | (byte(hb, j) << 8) for j in range(4)]
 return _qx8u__qx8__unperm(torch.stack(vals, dim=-1), NRB, C)
def _qx8u__qx8_check_lossless(enc, w):
 """S1: every weight is rebuilt bit-exactly: non-escapes by the decode, escapes by their patch bits; (ok, n_bad)."""
 d = _qx8u__qx8_decode_units(enc["units"], enc["NRB"], enc["C"], enc["E0"])
 b = _qx8u__qx8__bits(w).to(torch.int64)
 d[enc["esc_r"], enc["esc_k"]] = enc["esc_bits"].to(torch.int64)
 bad = int((d != b).sum())
 return bad == 0, bad
_qx8u__qx8_KEYS = ["MT", "RT", "WR", "WK", "S", "ST", "PF", "MINB", "XS", "PCH", "XR"]
def _qx8u__qx8_parse(cs):
 v = [int(t) for t in cs.split(".")]
 assert len(v) == len(_qx8u__qx8_KEYS), cs
 return dict(zip(_qx8u__qx8_KEYS, v))
def _qx8u__qx8_smem_bytes(c):
 NP = c["MT"] * 4
 PPO = (NP + c["S"] - 1) // c["S"]
 RTW = c["RT"] * c["WR"]
 nslot = PPO * RTW * 8
 st = c["S"] * c["WK"] * nslot * 16
 rowb = c["PCH"] * 128 if c["XS"] == 3 else (c["PCH"] * 64 + 8) * 2
 dyn = c["WK"] * c["XR"] * c["MT"] * 8 * rowb if c["XS"] else 0
 return st, dyn
def _qx8u__qx8_valid(cs, N, K):
 c = _qx8u__qx8_parse(cs)
 ROWS = 16 * c["RT"] * c["WR"]
 C = K // 64
 if N % ROWS or C % (c["S"] * c["WK"]):
  return False
 KU = C // (c["S"] * c["WK"])
 if KU < c["ST"]:
  return False
 if c["XS"] and (KU % c["PCH"] or c["XR"] < 2 or c["PCH"] & (c["PCH"] - 1)):
  return False
 st, dyn = _qx8u__qx8_smem_bytes(c)
 return st <= 47 * 1024 and c["S"] <= 16 and (st + dyn + 1024) * c["MINB"] <= 228 * 1024
def _qx8u__qx8__tmpl(c):
 return ", ".join(str(c[k]) for k in _qx8u__qx8_KEYS)
_qx8u__qx8__EXT = {}
def _qx8u__qx8_build(cfgs, parts=None):
 """compile every config (ninja builds the parts in parallel); returns (ext, {cfg: id})."""
 cfgs = sorted(set(cfgs))
 body = _qx8u__qx8_QX8_CU_SOURCE
 P = parts or max(1, min(len(cfgs), 8))
 groups = [list(range(i, len(cfgs), P)) for i in range(P)]
 sig = "int id, int64_t wp, int64_t x, int64_t out, int64_t tab, int m, int N, int K, int BL, double scale, int diag, int64_t stream"
 srcs = []
 for pi, ids in enumerate(groups):
  l1 = "\n".join(f"    case {i}: return qx_launch_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>(wp, x, out, tab, m, N, K, BL, (float)scale, diag, stream);"
   for i in ids)
  l2 = "\n".join(f"    case {i}: return qx_regs_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>();" for i in ids)
  l3 = "\n".join(f"    case {i}: return qx_occ_t<{_qx8u__qx8__tmpl(_qx8u__qx8_parse(cfgs[i]))}>(N);" for i in ids)
  srcs.append(body + f"""
int ws_launch_p{pi}({sig}) {{
  switch (id) {{
{l1}
    default: return -99;
  }}
}}
int ws_regs_p{pi}(int id) {{
  switch (id) {{
{l2}
    default: return -99;
  }}
}}
int ws_occ_p{pi}(int id, int N) {{
  switch (id) {{
{l3}
    default: return -99;
  }}
}}
""")
 decl = "\n".join(f"int ws_launch_p{pi}({sig});\nint ws_regs_p{pi}(int id);\nint ws_occ_p{pi}(int id, int N);" for pi in range(P))
 part_of = {i: pi for pi, ids in enumerate(groups) for i in ids}
 d1 = "\n".join(f"    case {i}: return ws_launch_p{part_of[i]}(id, wp, x, out, tab, m, N, K, BL, scale, diag, stream);" for i in range(len(cfgs)))
 d2 = "\n".join(f"    case {i}: return ws_regs_p{part_of[i]}(id);" for i in range(len(cfgs)))
 d3 = "\n".join(f"    case {i}: return ws_occ_p{part_of[i]}(id, N);" for i in range(len(cfgs)))
 cpp = f"""#include <torch/extension.h>
#include <stdint.h>
{decl}
int ws_launch({sig}) {{
  switch (id) {{
{d1}
    default: return -99;
  }}
}}
int ws_regs(int id) {{
  switch (id) {{
{d2}
    default: return -99;
  }}
}}
int ws_occ(int id, int N) {{
  switch (id) {{
{d3}
    default: return -99;
  }}
}}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {{
  mod.def("ws_launch", &ws_launch);
  mod.def("ws_regs", &ws_regs);
  mod.def("ws_occ", &ws_occ);
}}
"""
 major, minor = torch.cuda.get_device_capability()
 arch = f"{major}{minor}" + ("a" if major == 9 else "")
 key = "item31_qx8_" + hashlib.sha256(("\n".join(srcs) + cpp + arch).encode()).hexdigest()[:12]
 if key not in _qx8u__qx8__EXT:
  from torch.utils.cpp_extension import load
  import tempfile
  d = os.path.join(tempfile.gettempdir(), key)
  os.makedirs(d, exist_ok=True)
  files = []
  for name, txt in [("main.cpp", cpp)] + [(f"p{pi}.cu", s_) for pi, s_ in enumerate(srcs)]:
   fp = os.path.join(d, name)
   if not os.path.exists(fp) or open(fp).read() != txt:
    with open(fp, "w") as f:
     f.write(txt)
   files.append(fp)
  os.environ.setdefault("MAX_JOBS", str(max(4, min(32, os.cpu_count() or 4))))
  _qx8u__qx8__EXT[key] = load(key, files, extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
   extra_cflags=["-O2"], verbose=False)
 return _qx8u__qx8__EXT[key], {cs: i for i, cs in enumerate(cfgs)}
def _qx8u__qx8_stream_units(enc, c):
 """units [NRB, C, ...] -> step-major physical order for config c: unit (s, gw, j) at (s G + gw) RT + j."""
 NRB, C = enc["NRB"], enc["C"]
 RT, WR, WK, S = c["RT"], c["WR"], c["WK"], c["S"]
 RTW, NW = RT * WR, WR * WK
 GX = NRB // RTW
 KU = C // (S * WK)
 G = GX * S * NW
 dev = enc["units"].device
 gw = torch.arange(G, device=dev).view(G, 1, 1)
 s = torch.arange(KU, device=dev).view(1, KU, 1)
 j = torch.arange(RT, device=dev).view(1, 1, RT)
 cta, warp = gw // NW, gw % NW
 by, rank = cta // S, cta % S
 wr, wk = warp % WR, warp // WR
 rt = (by * WR + wr) * RT + j
 chunk = (rank * WK + wk) * KU + s
 phys = (s * G + gw) * RT + j
 src = (rt * C + chunk).expand(G, KU, RT).reshape(-1)
 flat = torch.empty(G * KU * RT, 384, dtype=torch.int32, device=dev)
 flat[phys.expand(G, KU, RT).reshape(-1)] = enc["units"].view(NRB * C, 384)[src]
 return flat.contiguous()
def _qx8u__qx8_esc_lists(enc, c):
 """per global warp gw: 32 int2 entries (local chunk | j << 8 | row-in-tile << 12 | kk << 16, wpre bits); padding
    entries have chunk 255 (never matches). Returns (tab int32 [G, 32, 2], max entries per warp)."""
 N, K, C = enc["N"], enc["K"], enc["C"]
 RT, WR, WK, S = c["RT"], c["WR"], c["WK"], c["S"]
 RTW, NW = RT * WR, WR * WK
 GX = (N // 16) // RTW
 KU = C // (S * WK)
 G = GX * S * NW
 dev = enc["units"].device if enc["units"] is not None else enc["esc_r"].device
 r, k, wp = enc["esc_r"].long(), enc["esc_k"].long(), enc["esc_bits"].to(torch.int32)
 rt, rr = r // 16, r % 16
 by, rtile = rt // RTW, rt % RTW
 wr, j = rtile // RT, rtile % RT
 ch, kk = k // 64, k % 64
 rank, wk, lc = ch // (WK * KU), (ch // KU) % WK, ch % KU
 gw = (by * S + rank) * NW + wk * WR + wr
 tab = torch.zeros(G, 32, 2, dtype=torch.int32, device=dev)
 tab[:, :, 0] = 255
 if r.numel() == 0:
  return tab.contiguous(), 0
 order = torch.argsort(gw * (C * 64 * 16) + lc * 64 * 16 + kk * 16 + rr)
 gw, lc, j, rr, kk, wp = gw[order], lc[order], j[order], rr[order], kk[order], wp[order]
 cnt = torch.bincount(gw, minlength=G)
 E = int(cnt.max())
 if E > 32:
  return None, E
 start = torch.zeros(G + 1, dtype=torch.long, device=dev)
 start[1:] = torch.cumsum(cnt, 0)
 slot = torch.arange(gw.numel(), device=dev) - start[gw]
 tab[gw, slot, 0] = (lc | (j << 8) | (rr << 12) | (kk << 16)).to(torch.int32)
 tab[gw, slot, 1] = wp.contiguous()
 return tab.contiguous(), E
def _qx8u__qx8_pack_tab(tab, c, C):
 """int2 entries (chunk | j << 8 | row << 12 | kk << 16, bits) -> one int32 per lane (kernel PF bit 256): chunk (4 b,
    padding 15) | owner lane << 4 | A-register index (j 16 + q 4 + reg) << 9 | half << 15 | bf16 bits << 16."""
 if C // (c["S"] * c["WK"]) > 15 or c["RT"] > 4:
  return None
 t = tab.long()
 x, y = t[..., 0] & 0xFFFFFFFF, t[..., 1] & 0xFFFF
 lc, j, r, kk = x & 255, (x >> 8) & 15, (x >> 12) & 15, (x >> 16) & 63
 ri = j * 16 + ((kk >> 2) & 3) * 4 + ((kk >> 1) & 1) * 2 + (r >> 3)
 pk = (lc & 15) | (((r & 7) * 4 + (kk >> 4)) << 4) | (ri << 9) | ((kk & 1) << 15) | (y << 16)
 pk = torch.where(lc == 255, torch.full_like(pk, 15), pk)
 return torch.where(pk >= 2 ** 31, pk - 2 ** 32, pk).to(torch.int32).contiguous()
class _qx8u__qx8_WSLayer:
 def __init__(self, w):
  self.N, self.K = w.shape
  self.enc = _qx8u__qx8_encode(w.contiguous())
  self.ok, self.nbad = _qx8u__qx8_check_lossless(self.enc, w)
  self.streams, self.tabs = {}, {}
 def plan(self, cs):
  c = _qx8u__qx8_parse(cs)
  key = (c["RT"], c["WR"], c["WK"], c["S"])
  if key not in self.streams:
   self.streams[key] = _qx8u__qx8_stream_units(self.enc, c)
  tkey = key + (("P",) if c["PF"] & 256 else ())
  if tkey not in self.tabs:
   self.tabs[tkey] = _qx8u__qx8_esc_lists(self.enc, c)
   if c["PF"] & 256 and self.tabs[tkey][0] is not None:
    self.tabs[tkey] = (_qx8u__qx8_pack_tab(self.tabs[tkey][0], c, self.enc["C"]), self.tabs[tkey][1])
  tab, E = self.tabs[tkey]
  if tab is None:
   return None
  return {"wp": self.streams[key], "tab": tab, "BL": self.enc["e0k"], "E": E}
 def drop_encoding(self):
  self.enc["units"] = None
def _qx8u__qx8_one_wave(ext, cid, cs, N):
 """True if every cluster of config cs is co-resident on this device (occupancy API): no second wave."""
 c = _qx8u__qx8_parse(cs)
 need = N // (16 * c["RT"] * c["WR"])
 have = ext.ws_occ(cid, N)
 return have >= need, have, need
def _qx8u__qx8_run(x, L, ext, cid, p, out=None, diag=0):
 m = x.shape[0]
 if out is None:
  out = torch.empty((m, L.N), device=x.device, dtype=torch.bfloat16)
 rc = ext.ws_launch(cid, p["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), p["tab"].data_ptr(), m, L.N, L.K,
  p["BL"], 1.0, diag, torch.cuda.current_stream().cuda_stream)
 if rc != 0:
  raise RuntimeError(f"ws launch rc {rc}")
 return out
_qx8u__qx8_NS = _types.SimpleNamespace(KEYS=_qx8u__qx8_KEYS, QX8_CU_SOURCE=_qx8u__qx8_QX8_CU_SOURCE, WSLayer=_qx8u__qx8_WSLayer, _EXT=_qx8u__qx8__EXT, _HERE=_qx8u__qx8__HERE, _bits=_qx8u__qx8__bits, _i32=_qx8u__qx8__i32, _perm=_qx8u__qx8__perm, _tmpl=_qx8u__qx8__tmpl, _unperm=_qx8u__qx8__unperm, build=_qx8u__qx8_build, check_lossless=_qx8u__qx8_check_lossless, choose_e0=_qx8u__qx8_choose_e0, decode_units=_qx8u__qx8_decode_units, encode=_qx8u__qx8_encode, esc_lists=_qx8u__qx8_esc_lists, one_wave=_qx8u__qx8_one_wave, parse=_qx8u__qx8_parse, run=_qx8u__qx8_run, smem_bytes=_qx8u__qx8_smem_bytes, stream_units=_qx8u__qx8_stream_units, valid=_qx8u__qx8_valid)
_qx8u__qx8l__HERE = os.path.dirname(os.path.abspath(__file__))
_qx8u__qx8l_DEFAULT_ROUTES = {"qkv_gate": [[32, 32, "4.1.4.1.8.4.4.3.1.4.2"]]}
def _qx8u__qx8l_identity_bad(L, ext, cid, p, mrows):
 """S2: x = scaled one-hot rows (mrows per launch, all K covered) -> out must equal W[:, k] * sc exactly."""
 w = L._w
 N, K = w.shape
 idx = torch.arange(mrows, device=w.device)
 sc = (2.0 ** ((idx % 5) - 2)).to(torch.bfloat16)
 bad = 0
 x = torch.zeros(mrows, K, dtype=torch.bfloat16, device=w.device)
 for k0 in range(0, K, mrows):
  x.zero_()
  kk = k0 + idx
  msk = kk < K
  x[idx[msk], kk[msk]] = sc[msk]
  out = _qx8u__qx8_NS.run(x, L, ext, cid, p)
  exp = (w[:, kk.clamp(max=K - 1)].t().float() * sc.float().view(-1, 1)).to(torch.bfloat16)
  bad += int((out.float() != exp.float())[msk].sum())
 return bad
def _qx8u__qx8l_extreme_bad(L, ext, cid, p, m):
 """S4 (root rule 08:31Z): one-hot x = +-BF16 max (and +-1) at k's that include escapes -> out must equal the exact
    single products rounded like the reference (inf where stock overflows): bit-exact."""
 w = L._w
 N, K = w.shape
 dev = w.device
 ks = [int(k) for k in L.enc["esc_k"][:6].tolist()] + [0, 1, 63, 64, K - 1, K // 2 + 5]
 bmax = torch.tensor(3.3895313892515355e38, dtype=torch.bfloat16)
 bad = 0
 for i0 in range(0, len(ks), max(1, m)):
  x = torch.zeros(m, K, dtype=torch.bfloat16, device=dev)
  for r, k in enumerate(ks[i0:i0 + m]):
   x[r, k] = (bmax if r % 2 == 0 else -bmax) if (r // 2) % 2 == 0 else (1.0 if r % 2 == 0 else -1.0)
  out = _qx8u__qx8_NS.run(x, L, ext, cid, p)
  ref = torch.zeros(m, N, dtype=torch.float32, device=dev)
  for r, k in enumerate(ks[i0:i0 + m]):
   ref[r] = x[r, k].float() * w[:, k].float()
  ref = ref.to(torch.bfloat16)
  bad += int((out.view(torch.int16) != ref.view(torch.int16)).sum())
 return bad
def _qx8u__qx8l_random_bad(L, ext, cid, p, m, seeds=(1, 2)):
 w = L._w
 bad = 0
 for sd in seeds:
  g = torch.Generator(device=w.device).manual_seed(sd)
  x = torch.randn(m, w.shape[1], generator=g, device=w.device).to(torch.bfloat16)
  if sd % 2 == 0:
   x[:, ::97] *= 64
  ref = x.float() @ w.float().t()
  out = _qx8u__qx8_NS.run(x, L, ext, cid, p).float()
  err = float((out - ref).norm() / ref.norm())
  if not (err < 2e-3) or not torch.isfinite(out).all():
   bad += 1
 return bad
def _qx8u__qx8l_prepare(weights, routes=None, layer="qkv_gate", build_cfgs=None, strict=True, s2=True, force=False, diag=0, allow_multi=False):
 """diag != 0: DIAGNOSTIC arm only (kernel diag bits: 1 no escape work, 2 no main loop) - outputs are wrong by design."""
 routes = _qx8u__qx8l_DEFAULT_ROUTES[layer] if routes is None else routes
 w = weights[layer].contiguous()
 N, K = w.shape
 cfgs = []
 for r in routes:
  for cs in (r[2] if isinstance(r[2], list) else [r[2]]):
   if not _qx8u__qx8_NS.valid(cs, N, K):
    raise RuntimeError(f"qx cfg {cs} invalid for {layer} {N}x{K}")
   cfgs.append(cs)
 ext, ids = _qx8u__qx8_NS.build(list(build_cfgs or []) + cfgs)
 picked = []
 for lo, hi, cl in routes:
  ch = None
  for cs in (cl if isinstance(cl, list) else [cl]):
   ok, have, need = _qx8u__qx8_NS.one_wave(ext, ids[cs], cs, N)
   print(f"qx {layer} m{lo}-{hi} cfg {cs}: clusters {have} / {need}", file=sys.stderr, flush=True)
   if ok or allow_multi:
    ch = cs
    break
  if ch is None:
   raise RuntimeError(f"qx {layer} m{lo}-{hi}: no one-wave config in {cl}")
  picked.append([lo, hi, ch])
 routes = picked
 L = _qx8u__qx8_NS.WSLayer(w)
 if not L.ok:
  raise RuntimeError(f"qx {layer}: lossless check failed ({L.nbad} bad)")
 L._w = w
 tab, info = {}, {}
 for lo, hi, cs in routes:
  c = _qx8u__qx8_NS.parse(cs)
  if hi > 8 * c["MT"] or lo < 1:
   raise RuntimeError(f"qx route {lo}-{hi} does not fit MT {c['MT']}")
  p = L.plan(cs)
  if p is None:
   msg = f"qx {layer} cfg {cs}: too many escapes per row group"
   if strict:
    raise RuntimeError(msg)
   print(msg, file=sys.stderr, flush=True)
   continue
  cid = ids[cs]
  nb = _qx8u__qx8l_identity_bad(L, ext, cid, p, hi) if s2 else 0
  rb = _qx8u__qx8l_random_bad(L, ext, cid, p, hi) + _qx8u__qx8l_random_bad(L, ext, cid, p, lo, seeds=(3,))
  rb += _qx8u__qx8l_extreme_bad(L, ext, cid, p, hi)
  info[(lo, hi, cs)] = {"s2_bad": nb, "rand_bad": rb, "E": p["E"], "regs": ext.ws_regs(cid)}
  if (nb or rb) and not force:
   msg = f"qx {layer} m{lo}-{hi} cfg {cs}: identity mismatches {nb}, random fails {rb}"
   if strict:
    raise RuntimeError(msg)
   print(msg, file=sys.stderr, flush=True)
   continue
  for m in range(lo, hi + 1):
   tab[m] = (cid, p)
 L._w = None
 L.drop_encoding()
 torch.cuda.synchronize()
 return {"L": L, "ext": ext, "tab": tab, "layer": layer, "info": info, "diag": int(diag)}
def _qx8u__qx8l_handles(state, layer, m):
 return layer == state["layer"] and m in state["tab"]
def _qx8u__qx8l_kernel_fn(data, state):
 x = data["x"]
 cid, p = state["tab"][x.shape[0]]
 if not x.is_contiguous() or x.data_ptr() % 16:
  x = x.contiguous().clone()
 return _qx8u__qx8_NS.run(x, state["L"], state["ext"], cid, p, diag=state["diag"])
_qx8u__qx8l_NS = _types.SimpleNamespace(DEFAULT_ROUTES=_qx8u__qx8l_DEFAULT_ROUTES, _HERE=_qx8u__qx8l__HERE, extreme_bad=_qx8u__qx8l_extreme_bad, handles=_qx8u__qx8l_handles, identity_bad=_qx8u__qx8l_identity_bad, kernel_fn=_qx8u__qx8l_kernel_fn, prepare=_qx8u__qx8l_prepare, random_bad=_qx8u__qx8l_random_bad)
def _qx8u_unit_prepare(weights, routes):
 st = {}
 by_layer = {}
 for layer, lo, hi, cs in routes:
  by_layer.setdefault(layer, []).append([int(lo), int(hi), cs])
 for layer, rs in by_layer.items():
  st[layer] = _qx8u__qx8l_NS.prepare(weights, routes=rs, layer=layer)
 return st
def _qx8u_unit_run(data, st, cfg):
 s = st.get(data["config"]["layer"])
 x = data["x"]
 if s is None or not _qx8u__qx8l_NS.handles(s, data["config"]["layer"], x.shape[0]):
  return None
 return _qx8u__qx8l_NS.kernel_fn(data, s)
_q3c_SMEM_MAX = 232448
@triton.jit
def _q3c__arrive_relaxed(dep):
 return tl.inline_asm_elementwise("barrier.cluster.arrive.relaxed.aligned;\n\tmov.u32 $0, $1;", "=r,r", [dep],
  dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c__wait(dep):
 return tl.inline_asm_elementwise("barrier.cluster.wait.aligned;\n\tmov.u32 $0, $1;", "=r,r", [dep],
  dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c__ld_local(local_off):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tld.shared.f32 $0, [a];\n\t}",
  "=f,r", [local_off], dtype=tl.float32, is_pure=False, pack=1)
@triton.jit
def _q3c__st_local(off, val):
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tst.shared.f32 [a], $2;\n\tmov.u32 $0, 0;\n\t}",
  "=r,r,f", [off, val], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c__mbar_init(mb_off, nbytes, dep):
 """thread 0: mbarrier.init(count 1) + arrive.expect_tx(nbytes) at smem offset mb_off; every thread: init fence."""
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 a, t;\n\t.reg .pred p;\n\tmov.u32 t, %tid.x;\n\tsetp.eq.u32 p, t, 0;\n\tmov.u32 a, global_smem;\n\t"
  "add.u32 a, a, $1;\n\t@p mbarrier.init.shared::cta.b64 [a], 1;\n\t"
  "@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [a], $2;\n\tfence.mbarrier_init.release.cluster;\n\tmov.u32 $0, $3;\n\t}",
  "=r,r,r,r", [mb_off, nbytes, dep], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c__push_v4(src_off, dst_off, mb_off, owner, me):
 """ld.shared.v4 16 B from my staging buffer -> owner window: local st.shared.v4, or st.async.v4 + complete_tx."""
 return tl.inline_asm_elementwise(
  "{\n\t.reg .u32 g, s, a, b, ra, rb, x, y, z, w;\n\t.reg .pred p;\n\tmov.u32 g, global_smem;\n\tadd.u32 s, g, $1;\n\t"
  "add.u32 a, g, $2;\n\tadd.u32 b, g, $3;\n\tld.shared.v4.b32 {x, y, z, w}, [s];\n\tsetp.eq.u32 p, $4, $5;\n\t"
  "@p st.shared.v4.b32 [a], {x, y, z, w};\n\t@!p mapa.shared::cluster.u32 ra, a, $4;\n\t"
  "@!p mapa.shared::cluster.u32 rb, b, $4;\n\t"
  "@!p st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [ra], {x, y, z, w}, [rb];\n\tmov.u32 $0, 0;\n\t}",
  "=r,r,r,r,r,r", [src_off, dst_off, mb_off, owner, me], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c__mbar_wait(mb_off, dep):
 # bounded: lazy %globaltimer deadline (first clock read after 257 failed try_waits, then every 256), trap after 2 s
 return tl.inline_asm_elementwise(
  '{\n\t.reg .u32 a, n;\n\t.reg .u64 t0, t1;\n\t.reg .pred p;\n\tmov.u32 a, global_smem;\n\tadd.u32 a, a, $1;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [a], 0;\n\t@p bra QWD;\n\tmov.u64 t0, 0;\n\tQWR:\n\tmov.u32 n, 256;\n\tQWW:\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [a], 0;\n\t@p bra QWD;\n\tsub.u32 n, n, 1;\n\tsetp.ne.u32 p, n, 0;\n\t@p bra QWW;\n\tmov.u64 t1, %globaltimer;\n\tsetp.eq.u64 p, t0, 0;\n\t@p mov.u64 t0, t1;\n\tsub.u64 t1, t1, t0;\n\tsetp.lt.u64 p, t1, 2000000000;\n\t@p bra QWR;\n\ttrap;\n\tQWD:\n\tmov.u32 $0, $2;\n\t}',
  "=r,r,r", [mb_off, dep], dtype=tl.int32, is_pure=False, pack=1)
@triton.jit
def _q3c_kernel(x_ptr, w_ptr, out_ptr, M, sxm, red_off,
 N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr,
 S: tl.constexpr, RPO: tl.constexpr, RP: tl.constexpr, EVICT: tl.constexpr):
 KI: tl.constexpr = K // BK
 pid = tl.program_id(0)
 rank = pid % S
 pid_n = pid // S
 myrows = tl.minimum(RPO, BN - rank * RPO)
 dmb = _q3c__mbar_init(red_off, (S - 1) * myrows * MP * 4, 0)
 dep0 = _q3c__arrive_relaxed(dmb)
 it0 = (rank * KI) // S
 it1 = ((rank + 1) * KI) // S
 rn = pid_n * BN + tl.arange(0, BN)
 rk = tl.arange(0, BK)
 rm = tl.arange(0, MP)
 mmask = rm < M
 acc = tl.zeros((BN, MP), dtype=tl.float32)
 for it in range(it0, it1):
  k0 = it * BK
  wp = w_ptr + it * (N * BK) + rn[:, None] * BK + rk[None, :]
  if EVICT:
   w = tl.load(wp, eviction_policy="evict_first")
  else:
   w = tl.load(wp)
  xt = tl.load(x_ptr + rm[None, :] * sxm + (k0 + rk)[:, None], mask=mmask[None, :], other=0.0)
  acc = tl.dot(w, xt, acc)
 rows = tl.arange(0, BN)
 cols = tl.arange(0, MP)
 WB: tl.constexpr = S * RPO * MP * 4
 stg = red_off + 16 + WB
 _q3c__st_local(stg + (cols[None, :] * BN + rows[:, None]) * 4, acc)
 tl.debug_barrier()
 NQ: tl.constexpr = BN * MP // 4
 q = tl.arange(0, NQ)
 mq = (q * 4) // BN
 nq = (q * 4) % BN
 own = nq // RPO
 dst = red_off + 16 + ((rank * MP + mq) * RPO + nq - own * RPO) * 4
 dep1 = _q3c__wait(dep0)
 _q3c__push_v4(stg + q * 16 + dep1 * 0, dst, red_off, own, rank)
 dep = _q3c__mbar_wait(red_off, 0)
 tl.debug_barrier()
 lr = tl.arange(0, RP)
 lrc = tl.minimum(lr, RPO - 1)
 tot = tl.zeros((MP, RP), dtype=tl.float32)
 for j in tl.static_range(S):
  lo = red_off + 16 + dep * 64 + ((j * MP + cols[:, None]) * RPO + lrc[None, :]) * 4
  tot += _q3c__ld_local(lo)
 trow = rank * RPO + lr
 on = pid_n * BN + trow
 tl.store(out_ptr + cols[:, None] * N + on[None, :], tot.to(tl.bfloat16),
  mask=mmask[:, None] & ((lr < RPO) & (trow < BN))[None, :])
def _q3c__pow2(v):
 return 1 << max(0, (int(v) - 1).bit_length())
def _q3c__mp(m):
 return 16 if m <= 16 else (32 if m <= 32 else 64)
class _q3c_Runner:
 """Per (cfg, m) compiled cluster launch (cluster dims (S,1,1)); replay-safe (no host state changes per call)."""
 def __init__(self, st, c, m, x):
  w = st["w"]
  n, k = w.shape
  bn, bk, S = c["BN"], c["BK"], c["S"]
  assert n % bn == 0 and k % bk == 0 and S >= 2
  self.n, self.tiles = n, n // bn
  mp = _q3c__mp(m)
  rpo = -(-(-(-bn // S)) // 4) * 4
  assert all(min(rpo, bn - r * rpo) > 0 for r in range(S)), "q3c: an owner without rows"
  self.kw = dict(N=n, K=k, BN=bn, BK=bk, MP=mp, S=S, RPO=rpo, RP=_q3c__pow2(rpo), EVICT=c.get("EVICT", 1))
  b = st["blk"].get(bk)
  if b is None:
   b = st["blk"][bk] = w.view(n, k // bk, bk).permute(1, 0, 2).contiguous()
  self.wsrc = b
  out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
  args = (x, self.wsrc, out, m, x.stride(0), 0)
  ck = _q3c_kernel.warmup(*args, grid=(self.tiles * S,), num_warps=c["num_warps"], num_stages=c["num_stages"],
   **self.kw)
  ck._init_handles()
  shared = int(ck.metadata.shared)
  self.red_off = (shared + 127) // 128 * 128
  dyn = self.red_off + 16 + S * rpo * mp * 4 + bn * mp * 4
  if dyn > _q3c_SMEM_MAX:
   raise RuntimeError(f"q3c smem {dyn}")
  self.max_clusters = int(triton.runtime.driver.active.utils.cuOccupancyMaxActiveClusters(ck.function, dyn, S))
  if self.max_clusters < 1:
   raise RuntimeError(f"q3c: a {S}-CTA cluster does not fit")
  ck.packed_metadata = (ck.metadata.num_warps, S, dyn)
  ck._run.num_ctas = S
  self.launch = ck[(self.tiles, 1, 1)]
  names = list(_q3c_kernel.arg_names)
  self.tail = tuple(self.kw[nm] for nm in names[len(args):])
 def __call__(self, x, out):
  self.launch(x, self.wsrc, out, x.shape[0], x.stride(0), self.red_off, *self.tail)
  return out
def _q3c_run(x, st, c):
 m = x.shape[0]
 key = (m, tuple(sorted(c.items())))
 r = st["run"].get(key)
 if r is None:
  r = st["run"][key] = _q3c_Runner(st, c, m, x)
 out = torch.empty((m, r.n), dtype=torch.bfloat16, device=x.device)
 return r(x, out)
def _q3c__check(st, c, m):
 w = st["w"]
 n, K = w.shape
 dev = w.device
 bad = 0
 I = torch.zeros(m, K, dtype=torch.bfloat16, device=dev)
 idx = torch.arange(m, device=dev)
 for k0 in range(0, K, m):
  I.zero_()
  kk = k0 + idx
  ok = kk < K
  I[idx[ok], kk[ok]] = 1.0
  o = _q3c_run(I, st, c)
  exp = w[:, kk.clamp(max=K - 1)].t()
  bad += int((o.view(torch.int16) != exp.contiguous().view(torch.int16))[ok].sum())
 for v in (2.0 ** -126, 2.0 ** -100, -3.3895313892515355e38, 2.0 ** 40):
  I.zero_()
  kk = (idx * 997 + 13) % K
  I[idx, kk] = v
  o = _q3c_run(I, st, c).float()
  exp = (w[:, kk].t().double() * v).float().to(torch.bfloat16).float()
  fin = torch.isfinite(exp)
  bad += int(((o != exp) & fin).sum())
 g = torch.Generator(device=dev).manual_seed(7)
 x = torch.randn(m, K, generator=g, device=dev).to(torch.bfloat16)
 ref = x.double() @ w.double().t()
 o1 = _q3c_run(x, st, c)
 err = float((o1.double() - ref).norm() / ref.norm())
 if not err < 1e-2:
  bad += 1000
 for _ in range(3):
  o2 = _q3c_run(x, st, c)
  bad += int((o2.view(torch.int16) != o1.view(torch.int16)).sum()) * 1000
 torch.cuda.synchronize()
 return bad, err
def _q3c_unit_prepare(weights, routes):
 st = {"w": weights["qkv_gate"].contiguous(), "blk": {}, "run": {}, "ok": {}, "info": []}
 for ly, lo, hi, c in routes:
  good = ly == "qkv_gate" and 2 <= lo <= hi <= 32
  for m in sorted({lo, hi}):
   if not good:
    break
   try:
    bad, err = _q3c__check(st, c, m)
   except Exception as e:
    bad, err = -1, repr(e)[:200]
   st["info"].append((m, bad, err))
   good = bad == 0
  if good:
   xw = torch.zeros(hi, st["w"].shape[1], dtype=torch.bfloat16, device=st["w"].device)
   for m in range(lo, hi + 1):
    _q3c_run(xw[:m], st, c)
  st["ok"][(ly, lo, hi)] = good
 torch.cuda.synchronize()
 return st
def _q3c_unit_run(data, st, cfg):
 x = data["x"]
 m = x.shape[0]
 if data["config"]["layer"] != "qkv_gate":
  return None
 for (ly, lo, hi), good in st["ok"].items():
  if lo <= m <= hi and good:
   if not x.is_contiguous():
    x = x.contiguous()
   return _q3c_run(x, st, cfg)
 return None
# item33-b-wsk-sync leaf v2 = b-wgmma-splitk v5/wsk.py (the H200 PROMOTE code: sqc 14.83/21.36, itj 14.50/21.11) + ONLY a
# correct, cheap "partials ready" synchronisation (cfg field 12 SYNC; default DEFAULT_SYNC = 3). Own item33 code.
#   SYNC 2 = per-thread fence.release.sync_restrict::shared::cta.cluster (SASS MEMBAR.ALL.CTA) + relaxed cluster barrier.
#   SYNC 3 = push: st.async of the foreign partial slices into the owner's receive buffer + mbarrier complete_tx; owner
#            waits on its own mbarrier (try_wait.acquire.cluster); no mid-kernel cluster barrier, no fence; relaxed end barrier.
#   SYNC 4 = 3 without the end-of-kernel barrier.   SYNC 0 = v5 as is (RACY; timing anchor only).
# Every SYNC mode gives bitwise identical outputs (summation order unchanged). v6/v7's producer/NC1/WLDG additions are NOT here.
# item33-b-wgmma-splitk: split-K wgmma GEMM (BF16 W as stock, FP32 accumulation) for qkv_gate / pooler / unpooler
# at m in (96, 256]. Own CUDA (sm_90a wgmma; sm_100a = mma.sync stand-in with the identical accumulator layout, for
# B200 correctness only). Design: CTA = 1 producer warpgroup (TMA W tile + x tile into a ST-deep mbarrier ring) +
# 2 consumer warpgroups (wgmma m64nNWk16, both operands from 128B-swizzled smem). K split S ways over S CTAs;
# partials reduced in FIXED order (src split 0..S-1) by a reduce-scatter through an L2 workspace: every CTA of a tile
# group owns 1/S of the tile (a j-range of the accumulator fragment), stores the other slices, one self-resetting
# generation counter per tile, then sums its slice in fixed order and stores BF16. Deterministic, no atomics on data,
# graph-safe (no host sync, no allocation in kernel_fn), single kernel node. Requires grid <= #SMs (co-residency).


_i33wkf_LAYERS = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
_i33wkf_CUDA_HEAD = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEVI __device__ __forceinline__
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WSK_WGMMA 1
#else
#define WSK_WGMMA 0
#endif
struct __align__(64) Tmap { unsigned long long v[16]; };

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void mb_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
DEVI void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mb_expect(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
DEVI void mb_wait(uint32_t a, uint32_t parity) {   // bounded: lazy %globaltimer deadline, trap after 2 s
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra KWD_%=;\nmov.u64 t0, 0;\nKWR_%=:\nmov.u32 n, 256;\nKWW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra KWD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra KWW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra KWR_%=;\ntrap;\nKWD_%=:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
DEVI void tma2d(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
DEVI void tma2d_mc(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "h"(mask) : "memory");
}
DEVI void tma2d_h(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "l"(pol) : "memory");
}
DEVI void tma2d_mc_h(uint32_t dst, const Tmap* tm, int c0, int c1, uint32_t mb, uint16_t mask, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(mb), "h"(mask), "l"(pol) : "memory");
}
DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb), "l"(pol) : "memory");
}
DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI uint64_t pol_evict_normal() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p)); return p; }
DEVI void cp16z(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
DEVI void cp_mbar_arrive_noinc(uint32_t mb) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(mb) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r;
}
DEVI void mb_arrive_cluster(uint32_t remote) {
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(remote) : "memory");   // no .release.cluster: that lowers to MEMBAR.ALL.GPU per arrive
}
DEVI float4 ld_dsmem4(uint32_t addr) {
  float4 v; asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
DEVI void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.relaxed;\nbarrier.cluster.wait.acquire;\n" ::: "memory");
}
// v8 (b-wsk-sync) primitives. ptxas 12.8 sm_90a lowering (checked with nvdisasm):
//   fence.acq_rel.cluster / barrier.cluster.arrive.release -> MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR (+ CCTL.IVALL)
//   fence.release.sync_restrict::shared::cta.cluster        -> MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S (no GPU-scope drain)
//   barrier.cluster.arrive.relaxed / wait.acquire            -> UCGABAR_ARV / UCGABAR_WAIT + CCTL.IVALL
//   st.async ... mbarrier::complete_tx                       -> STAS.128 (data movement carries the completion)
// Release of THIS CTA's shared::cta writes (the split-K partials) at cluster scope, without a GPU-scope membar.
DEVI void fence_rel_smem() { asm volatile("fence.release.sync_restrict::shared::cta.cluster;\n" ::: "memory"); }
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
// push 16 B of fp32 partial into a peer CTA's smem; completes 16 tx-bytes on the peer's mbarrier (both mapa'd)
DEVI void st_async4(uint32_t raddr, uint32_t rbar, float a, float b, float c, float d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%2, %3, %4, %5}, [%1];\n"
               :: "r"(raddr), "r"(rbar), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI void mb_wait_cl(uint32_t a, uint32_t parity) {   // acquire at cluster scope: the peers' st.async data is visible; bounded as mb_wait
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra KCD_%=;\nmov.u64 t0, 0;\nKCR_%=:\nmov.u32 n, 256;\nKCW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra KCD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra KCW_%=;\n"
               "mov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra KCR_%=;\ntrap;\nKCD_%=:\n}\n"
               :: "r"(a), "r"(parity) : "memory");
}
DEVI uint32_t ld_acquire(const unsigned int* p) {
  uint32_t v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI void bar_cons() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEVI void st_cg4(float4* p, float a, float b, float c, float d) {
  asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEVI float4 ld_cg4(const float4* p) {
  float4 v; asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
// K-major operand, 128B swizzle (TMA SWIZZLE_128B tile of R rows x 128 B, 1024-B aligned), SBO 1024 B, LBO 16 B
DEVI uint64_t gdesc(uint32_t saddr) {
  return ((uint64_t)((saddr & 0x3FFFF) >> 4)) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62);
}
DEVI void wg_fence() {
#if WSK_WGMMA
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
DEVI void wg_commit() {
#if WSK_WGMMA
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N> DEVI void wg_wait() {
#if WSK_WGMMA
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}
DEVI void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
DEVI void ldsm2(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
}
DEVI void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NW> DEVI void wg_mma(float* d, uint64_t da, uint64_t db);
"""
_i33wkf_CUDA_STANDIN = r"""
template <int NW> DEVI void stage_standin(float* acc, uint32_t sa, uint32_t sb, int lane, int q) {
  // sa: A tile (64 rows x 128 B, swizzled, 1024-aligned); sb: B tile (NW rows x 128 B)
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint32_t a[4];
    {
      const int r = 16 * q + (lane & 15);
      const int ch = (2 * kk + (lane >> 4)) ^ (r & 7);
      ldsm4(sa + r * 128 + ch * 16, a);
    }
#pragma unroll
    for (int j = 0; j < NW / 8; ++j) {
      uint32_t b[2];
      const int r = 8 * j + (lane & 7);
      const int ch = (2 * kk + ((lane >> 3) & 1)) ^ (r & 7);
      ldsm2(sb + r * 128 + ch * 16, b);
      mma16816(acc + 4 * j, a, b[0], b[1]);
    }
  }
}
"""
_i33wkf_CUDA_KERNEL = r"""
__host__ __device__ constexpr int wsk_owner(int j, int J, int S) {
  int d = 0;
  for (int e = 1; e < S; ++e) if ((e * J) / S <= j) d = e;
  return d;
}

// MODE bits: 1 = no MMA (stream + epilogue), 2 = no loads (MMA on garbage smem), 4 = no split-K reduction (each CTA
// stores its own partial as if S == 1: wrong for S > 1; timing only), 8 = skip output stores entirely.
// CN > 1: thread-block cluster of CN CTAs = CN consecutive N-tiles of the same (token tile, K split); each CTA TMA-loads
// 1/CN of the shared x tile and multicasts it to the whole cluster (x L2->SM traffic / CN); the empty barrier of each
// CTA collects the releases of all cluster consumers (8 warps x CN) before its producer overwrites the slot everywhere.
// WL: 0 = W tile by 2-D TMA tensor map; 1 = W pre-swizzled in prepare ([N/BM][K/64][BM rows][128 B], 128B-swizzle
// pattern baked in, lossless permutation) -> ONE contiguous 1-D bulk copy of KS x BM x 128 B per stage.
// KS: k64 blocks per ring stage (1 or 2); a split's odd tail is a half stage.
// RED: 0 = L2 workspace reduce-scatter (needs grid co-residency); 1 = cluster of the S K-split CTAs, partials in each
// CTA's own smem, owner reads its slice over DSMEM (ld.shared::cluster) in fixed order; no workspace, no counters.
// rot: rotate each N-tile group's k-stage order (spreads simultaneous x requests over the K range; order is a fixed
// function of the tile -> still deterministic).
template <int BM, int BN, int S, int ST, int CN, int WL, int KS, int RED, int MODE>
__global__ void __launch_bounds__(384, 1)
wsk_kernel(const __grid_constant__ Tmap tmW, const __grid_constant__ Tmap tmX, const unsigned char* __restrict__ wp,
           __nv_bfloat16* __restrict__ out, float4* __restrict__ ws, unsigned int* __restrict__ cnt, int m, int N, int NKB, int MT,
           int rot_on, int hint, const __nv_bfloat16* __restrict__ xg) {
  // WL >= 2: x tile through the LSU (cp.async 16 B, manual 128B XOR swizzle, rows >= m zero-filled) by producer warps
  // 1-3 (96 threads), completion via cp.async.mbarrier.arrive.noinc; TMA/bulk carries only W (WL & 1 = bulk W).
  constexpr bool XL = WL >= 2;
  constexpr int WLW = WL & 1;
  static_assert(!XL || CN == 1, "XL needs CN 1");
  static_assert(RED == 0 || CN == 1, "RED1 uses the cluster for the K split");
  constexpr bool DRED = (RED == 1) && (S > 1) && !(MODE & 4);
  // SYNC (MODE bits 11-13), DSMEM reduce only: 0 = relaxed cluster barrier (v5, RACY: timing anchor only);
  // 2 = every consumer thread fence.release.sync_restrict::shared::cta.cluster then relaxed arrive / acquire wait
  // (MEMBAR.ALL.CTA only); 3 = push: each CTA st.async's its foreign partial slices straight into the owner's receive
  // buffer (outside the ring), completion = mbarrier complete_tx (no mid-kernel cluster barrier, no fence); relaxed
  // end-of-kernel cluster barrier kept; 4 = 3 without the end-of-kernel barrier. (1 = v7 form is not offered here.)
  constexpr int SYNC = (MODE >> 11) & 7;
  static_assert(SYNC != 1 && SYNC <= 4, "SYNC");
  constexpr bool PUSH = DRED && SYNC >= 3;
  constexpr int NC = 2;
  constexpr int NW = (BM == 128) ? BN : BN / 2;   // consumer warpgroup tile: 64 W rows x NW tokens
  constexpr int J = NW / 8, NR = NW / 2;
  constexpr int WST = BM * 128, XST = BN * 128, SST = KS * (WST + XST);
  __shared__ __align__(8) unsigned long long rbar_s;   // PUSH: receive barrier (tx = all foreign partial bytes)
  static_assert(BM == 64 || BM == 128, "BM");
  static_assert(NW % 8 == 0 && NW <= 256, "NW");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * ST];
  const int tid = threadIdx.x, wg = tid >> 7;
  const int b = blockIdx.x;
  const int NT = N / BM;
  const int nt = RED ? (b / S) / MT : b % NT;
  const int mt = RED ? (b / S) % MT : (b / NT) % MT;
  const int s = RED ? b % S : b / (NT * MT);
  const int g = nt * MT + mt;
  const int kb0 = (s * NKB) / S, nk = ((s + 1) * NKB) / S - kb0;
  const int nst = (nk + KS - 1) / KS;
  const int rot = rot_on ? ((nt / CN) * nst) / (NT / CN) : 0;
  const uint32_t ring = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t fullb = smem_u32(&bars[0]), emptyb = smem_u32(&bars[ST]);
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; ++i) { mb_init(fullb + 8 * i, XL ? 97 : 1); mb_init(emptyb + 8 * i, 8 * CN); }
    if constexpr (PUSH) {
      const uint32_t rb = smem_u32(&rbar_s);
      mb_init(rb, 1);
      const int njs = ((s + 1) * J) / S - (s * J) / S;
      mb_expect(rb, (uint32_t)((S - 1) * njs * NC * 128 * 16));   // the single arrival + all expected bytes
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (CN > 1) cluster_sync_all();   // peers' barriers initialised before any multicast / remote arrive
  if constexpr (PUSH) cl_arrive();   // (CUTLASS pattern) arrive now, wait right before the first remote st.async
  const uint32_t crank = (CN > 1) ? cluster_rank() : 0;
  if (wg == 0) {
    // ---------------- producer
#if WSK_WGMMA
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
#endif
    if (tid == 0 && !(MODE & 2)) {
      int slot = 0; uint32_t ph = 0;
      const uint64_t pw = pol_evict_first(), px = pol_evict_normal();   // c17k: W streams through (evict_first), x default priority
      for (int it = 0; it < nst; ++it) {
        int si = it + rot; if (si >= nst) si -= nst;
        const int kbase = kb0 + si * KS, nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
        if (it >= ST) mb_wait(emptyb + 8 * slot, ph ^ 1);
        const uint32_t dst = ring + slot * SST, fb = fullb + 8 * slot;
        // KS == 2 tail (odd k64 count): the 2nd sub-block re-loads a valid W block and an x box that is entirely out of
        // bounds (k >= K -> TMA zero fill), so the consumer always issues 4 x KS wgmmas (no branch; W finite x 0 = 0).
        mb_expect(fb, KS * (XL ? WST : WST + XST));
        if constexpr (WLW == 0) {
#pragma unroll
          for (int u = 0; u < KS; ++u) {
            const int kw = (u < nkb) ? kbase + u : kbase;
            if (hint) tma2d_h(dst + u * WST, &tmW, kw * 64, nt * BM, fb, pw);
            else tma2d(dst + u * WST, &tmW, kw * 64, nt * BM, fb);
          }
        } else {
          if (nkb == KS) {
            if (hint) bulk_g2s_h(dst, wp + ((size_t)nt * NKB + kbase) * WST, KS * WST, fb, pw);
            else bulk_g2s(dst, wp + ((size_t)nt * NKB + kbase) * WST, KS * WST, fb);
          } else {
#pragma unroll
            for (int u = 0; u < KS; ++u) {
              if (hint) bulk_g2s_h(dst + u * WST, wp + ((size_t)nt * NKB + kbase) * WST, WST, fb, pw);
              else bulk_g2s(dst + u * WST, wp + ((size_t)nt * NKB + kbase) * WST, WST, fb);
            }
          }
        }
#pragma unroll
        for (int u = 0; u < KS; ++u) {
          if constexpr (!XL) {
            const int kx = (u < nkb) ? (kbase + u) : NKB;   // NKB*64 = K: fully out of bounds -> zeros
            const uint32_t xd = dst + KS * WST + u * XST;
            if constexpr (CN == 1) {
              if (hint) tma2d_h(xd, &tmX, kx * 64, mt * BN, fb, px);
              else tma2d(xd, &tmX, kx * 64, mt * BN, fb);
            } else {
              if (hint) tma2d_mc_h(xd + crank * (BN / CN) * 128, &tmX, kx * 64, mt * BN + crank * (BN / CN), fb,
                                   (uint16_t)((1u << CN) - 1), px);
              else tma2d_mc(xd + crank * (BN / CN) * 128, &tmX, kx * 64, mt * BN + crank * (BN / CN), fb,
                            (uint16_t)((1u << CN) - 1));
            }
          }
        }
        if (++slot == ST) { slot = 0; ph ^= 1; }
      }
    }
    if constexpr (XL) {
      if (tid >= 32 && !(MODE & 2)) {
        const int xt = tid - 32;
        const int K = NKB * 64;
        int slot = 0; uint32_t ph = 0;
        for (int it = 0; it < nst; ++it) {
          int si = it + rot; if (si >= nst) si -= nst;
          const int kbase = kb0 + si * KS, nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
          if (it >= ST) mb_wait(emptyb + 8 * slot, ph ^ 1);
          const uint32_t xb = ring + slot * SST + KS * WST;
#pragma unroll
          for (int u = 0; u < KS; ++u) {
            const bool kv = u < nkb;
            for (int i = xt; i < BN * 8; i += 96) {
              const int r = i >> 3, c = i & 7;
              const int tok = mt * BN + r;
              const bool ok = kv && tok < m;
              const __nv_bfloat16* src = ok ? xg + (size_t)tok * K + (kbase + u) * 64 + c * 8 : xg;
              cp16z(xb + u * XST + r * 128 + ((c ^ (r & 7)) << 4), src, ok ? 16 : 0);
            }
          }
          cp_mbar_arrive_noinc(fullb + 8 * slot);
          if (++slot == ST) { slot = 0; ph ^= 1; }
        }
      }
    }
    if constexpr (PUSH) cl_wait();
    else if constexpr (DRED) cluster_sync_all();   // matches the consumers' "partials ready" cluster barrier
  } else {
  // ---------------- consumers
#if WSK_WGMMA
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
#endif
  const int cw = wg - 1, t = tid - 128 * wg, q = t >> 5, lane = t & 31;
  const int ro = (BM == 128) ? 64 * cw : 0;
  const int co = (BM == 128) ? 0 : cw * NW;
  auto release = [&](uint32_t sl) {
    if constexpr (CN == 1) mb_arrive(emptyb + 8 * sl);
    else {
#pragma unroll
      for (int c = 0; c < CN; ++c) mb_arrive_cluster(mapa(emptyb + 8 * sl, c));
    }
  };
  float acc[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) { acc[i] = 0.f; asm volatile("" : "+f"(acc[i]) :: "memory"); }
  {
    int slot = 0; uint32_t ph = 0, pslot = 0;
    for (int it = 0; it < nst; ++it) {
      int si = it + rot; if (si >= nst) si -= nst;
      const int nkb = (KS == 1) ? 1 : min(KS, nk - si * KS);
      if (!(MODE & 2)) mb_wait(fullb + 8 * slot, ph);
      if constexpr (XL) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // cp.async (generic) -> wgmma (async)
      const uint32_t sa = ring + slot * SST + ro * 128, sb = ring + slot * SST + KS * WST + co * 128;
      if (!(MODE & 1)) {
#if WSK_WGMMA
        wg_fence();
#pragma unroll
        for (int u = 0; u < KS; ++u) {
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) wg_mma<NW>(acc, gdesc(sa + u * WST + kk * 32), gdesc(sb + u * XST + kk * 32));
        }
        wg_commit();
        wg_wait<1>();
#else
#pragma unroll
        for (int u = 0; u < KS; ++u) stage_standin<NW>(acc, sa + u * WST, sb + u * XST, lane, q);
#endif
      }
#if WSK_WGMMA
      if (!(MODE & 1)) { if (it > 0 && lane == 0) release(pslot); }
      else if (lane == 0) release(slot);
#else
      __syncwarp();
      if (lane == 0) release(slot);
#endif
      pslot = slot;
      if (++slot == ST) { slot = 0; ph ^= 1; }
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");   // pin: no acc read hoisted above the wait
  }
  // ---------------- epilogue
  // bf16 results go through a WG-private smem staging tile [NW tokens][64 rows (+8 pad)] (ring space, free once both
  // consumer WGs are past their mainloop = after a consumer barrier), then 16-B coalesced global stores per token row.
  constexpr int SP = 144;   // staging pitch (bytes) per token: 64 rows x 2 B + 16 pad (conflict-free fragment writes)
  const uint32_t stg = ring + cw * (NW * SP);
  const int gq = lane >> 2, tq = lane & 3;
  auto put4 = [&](int j, float x0, float x1, float x2, float x3) {
    const uint32_t a = stg + (8 * j + 2 * tq) * SP + (16 * q + gq) * 2;
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x0))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + SP), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x1))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + 16), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x2))) : "memory");
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(a + SP + 16), "h"(__bfloat16_as_ushort(__float2bfloat16_rn(x3))) : "memory");
  };
  auto flush_rows = [&](int tok0, int tok1) {   // WG-local: tokens [tok0, tok1) of this WG's tile -> global
    if (cw == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory"); else asm volatile("bar.sync 3, 128;\n" ::: "memory");
    if (MODE & 8) return;
    const int nch = (tok1 - tok0) * 8;
    for (int i = t; i < nch; i += 128) {
      const int tk = tok0 + (i >> 3), ch = i & 7;
      const int c = mt * BN + co + tk;
      uint4 v;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tk * SP + ch * 16));
      if (c < m) *reinterpret_cast<uint4*>(out + (size_t)c * N + nt * BM + ro + ch * 8) = v;
    }
  };
  if constexpr (S == 1 || (MODE & 4)) {
    bar_cons();
#pragma unroll
    for (int j = 0; j < J; ++j) {
      float v0, v1, v2, v3;   // asm-volatile copies: keeps the acc reads after the wgmma wait (else ptxas C7514)
      asm volatile("add.rn.f32 %0, %4, 0f80000000;\n add.rn.f32 %1, %5, 0f80000000;\n add.rn.f32 %2, %6, 0f80000000;\n add.rn.f32 %3, %7, 0f80000000;\n"
                   : "=f"(v0), "=f"(v1), "=f"(v2), "=f"(v3) : "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]));
      put4(j, v0, v1, v2, v3);
    }
    flush_rows(0, NW);
  } else if constexpr (PUSH) {
    // receive buffer (outside the ring: the owner may still be in its mainloop): [S-1 sources][NC][JS][128 thr][16 B]
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    const uint32_t recv = ring + ST * SST;
    const uint32_t rb = smem_u32(&rbar_s);
    cl_wait();   // every peer's receive barrier is initialised (arrived right after init)
#pragma unroll
    for (int j = 0; j < J; ++j) {
      const int e = wsk_owner(j, J, S);   // compile-time after unrolling
      if (e != s) {
        const int j0e = (e * J) / S, src = (s < e) ? s : s - 1;
        const uint32_t la = recv + (((src * NC + cw) * JS + (j - j0e)) * 128 + t) * 16;
        st_async4(mapa(la, e), mapa(rb, e), acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      }
    }
    mb_wait_cl(rb, 0);   // all (S-1) x nj x NC x 2 KB of foreign partials have landed
    bar_cons();          // both consumer WGs past their mainloop -> ring free for the bf16 staging tile
#pragma unroll
    for (int j = 0; j < J; ++j) {
      if (wsk_owner(j, J, S) == s) {
        float4 r;
#pragma unroll
        for (int e = 0; e < S; ++e) {   // FIXED order e = 0..S-1 (own registers at e == s): bitwise == v7
          float4 v;
          if (e == s) {
            asm volatile("add.rn.f32 %0, %4, 0f80000000;\n add.rn.f32 %1, %5, 0f80000000;\n add.rn.f32 %2, %6, 0f80000000;\n add.rn.f32 %3, %7, 0f80000000;\n"
                         : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]));
          } else {
            const int src = (e < s) ? e : e - 1;
            asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                         : "r"(recv + (((src * NC + cw) * JS + (j - j0)) * 128 + t) * 16) : "memory");
          }
          if (e == 0) r = v; else { r.x += v.x; r.y += v.y; r.z += v.z; r.w += v.w; }
        }
        put4(j, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * j0, 8 * (j0 + nj));
  } else if constexpr (DRED) {
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    constexpr int POFF = ((2 * NW * SP + 1023) / 1024) * 1024;
    const uint32_t part = ring + POFF + ((cw * J) * 128 + t) * 16;   // + j * 2048
    bar_cons();   // ring free
#pragma unroll
    for (int j = 0; j < J; ++j)
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(part + j * 2048),
                   "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    if constexpr (SYNC == 0) cluster_sync_all();          // v5: RACY (no release of the partial stores)
    else { fence_rel_smem(); cluster_sync_all(); }        // v8: per-thread shared::cta release fence (MEMBAR.ALL.CTA)
    float4 v[JS][S];
#pragma unroll
    for (int e = 0; e < S; ++e) {
      const uint32_t pe = (e == s) ? part : mapa(part, e);
#pragma unroll
      for (int jj = 0; jj < JS; ++jj) {
        if (jj < nj) v[jj][e] = ld_dsmem4(pe + (j0 + jj) * 2048);
        else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
      if (jj < nj) {
        float4 r = v[jj][0];
#pragma unroll
        for (int e = 1; e < S; ++e) { r.x += v[jj][e].x; r.y += v[jj][e].y; r.z += v[jj][e].z; r.w += v[jj][e].w; }
        put4(j0 + jj, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * j0, 8 * (j0 + nj));
  } else {
    float4* wsT = ws + (size_t)g * (S * 2 * J * 128);
    // reduce-scatter: store only the S-1 foreign slices (fragment-native float4, coalesced); the own slice is parked in
    // smem (runtime slice index -> no register-indexed accumulators); after the tile barrier the owner sums its slice
    // over e = 0..S-1 in FIXED order with all loads in flight.
    constexpr int JS = (J + S - 1) / S;
    const int j0 = (s * J) / S, nj = ((s + 1) * J) / S - j0;
    const uint32_t own = ring + 2 * NW * SP + cw * (JS * 2048) + t * 16;
    if (!(MODE & 16)) {
#pragma unroll
      for (int j = 0; j < J; ++j)
        if (wsk_owner(j, J, S) != s)
          st_cg4(wsT + ((s * 2 + cw) * J + j) * 128 + t, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    }
    bar_cons();   // both consumer WGs are past their mainloop -> ring smem is free
#pragma unroll
    for (int j = 0; j < J; ++j)
      if (wsk_owner(j, J, S) == s)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(own + (j - j0) * 2048),
                     "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]) : "memory");
    if (t == 0 && cw == 0 && !(MODE & 32)) {
      __threadfence();
      const unsigned int old = atomicAdd(cnt + g, 1u);
      const unsigned int target = old - old % S + S;
      uint32_t n = 0;
      uint64_t t0 = 0;
      while ((int)(ld_acquire(cnt + g) - target) < 0) {   // bounded: %globaltimer trap 2 s after the 1024th poll
        if ((++n & 1023u) == 0u) {
          uint64_t t;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
          if (n == 1024u) t0 = t;
          else if (t - t0 > 2000000000ull) __trap();
        }
      }
      __threadfence();
    }
    bar_cons();
    float4 v[JS][S];
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
#pragma unroll
      for (int e = 0; e < S; ++e) {
        if (jj < nj) {
          if (e == s) asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v[jj][e].x), "=f"(v[jj][e].y),
                                   "=f"(v[jj][e].z), "=f"(v[jj][e].w) : "r"(own + jj * 2048) : "memory");
          else if (!(MODE & 64)) v[jj][e] = ld_cg4(wsT + ((e * 2 + cw) * J + j0 + jj) * 128 + t);
          else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
        } else v[jj][e] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int jj = 0; jj < JS; ++jj) {
      if (jj < nj) {
        float4 r = v[jj][0];
#pragma unroll
        for (int e = 1; e < S; ++e) { r.x += v[jj][e].x; r.y += v[jj][e].y; r.z += v[jj][e].z; r.w += v[jj][e].w; }
        put4(j0 + jj, r.x, r.y, r.z, r.w);
      }
    }
    flush_rows(8 * ((s * J) / S), 8 * (((s + 1) * J) / S));
  }
  }   // consumers
  if constexpr (CN > 1 || (DRED && SYNC != 4)) cluster_sync_all();   // no CTA exits while peers may still touch its smem / barriers
}

"""
_i33wkf_CUDA_HOST = r"""
typedef CUresult (*PFN_tmapEncode)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static PFN_tmapEncode g_enc = nullptr;
static int make_tmap(Tmap* tm, const void* p, int rows, int K, int box_rows) {
  if (!g_enc) {
    void* fp = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess || !fp)
      return -10;
    g_enc = (PFN_tmapEncode)fp;
  }
  cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)rows};
  cuuint64_t gstr[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_enc(reinterpret_cast<CUtensorMap*>(tm), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(p), gdim, gstr,
                     box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS ? 0 : -11;
}

template <int BM, int BN, int S, int ST, int CN, int WL, int KS, int RED, int MODE>
static int launch_t(const void* w, const void* x, void* out, void* ws, void* cnt, int m, int N, int K, int rot, int hint, cudaStream_t st) {
  constexpr int SST = KS * (BM * 128 + BN * 128);
  constexpr int NW = (BM == 128) ? BN : BN / 2;
  constexpr int NEED = RED ? ((2 * NW * 144 + 1023) / 1024) * 1024 + (NW / 8) * 4096 : 0;
  constexpr bool PUSH = RED == 1 && S > 1 && !(MODE & 4) && ((MODE >> 11) & 7) >= 3;
  constexpr int RECV = PUSH ? (S - 1) * 2 * ((NW / 8 + S - 1) / S) * 2048 : 0;   // receive buffer after the ring
  static_assert(!PUSH || 2 * NW * 144 <= ST * SST, "push: bf16 staging must fit in the ring");
  const int smem = PUSH ? ST * SST + RECV + 1024 : (ST * SST > NEED ? ST * SST : NEED) + 1024;
  auto kern = wsk_kernel<BM, BN, S, ST, CN, WL, KS, RED, MODE>;
  static int attr = 0;
  const int MT = (m + BN - 1) / BN;
  const int grid = (N / BM) * MT * S;
  cudaLaunchConfig_t lc = {};
  cudaLaunchAttribute la[1];
  lc.gridDim = dim3(grid); lc.blockDim = dim3(384); lc.dynamicSmemBytes = smem; lc.stream = st;
  la[0].id = cudaLaunchAttributeClusterDimension;
  la[0].val.clusterDim.x = RED ? S : CN; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1;
  lc.attrs = la; lc.numAttrs = 1;
  if (!attr) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
      cudaGetLastError(); return -3;
    }
    if (S > 1 && !RED) {   // split-K barrier needs every CTA co-resident
      int ncl = 0;
      if (cudaOccupancyMaxActiveClusters(&ncl, kern, &lc) != cudaSuccess) { cudaGetLastError(); return -5; }
      if (ncl * CN < grid) return -6;
    }
    attr = 1;
  }
  Tmap tw, tx;
  int r = (WL & 1) ? 0 : make_tmap(&tw, w, N, K, BM); if (r) return r;
  if (WL & 1) memset(&tw, 0, sizeof(tw));
  if (WL < 2) { r = make_tmap(&tx, x, m, K, BN / CN); if (r) return r; } else memset(&tx, 0, sizeof(tx));
  if (cudaLaunchKernelEx(&lc, kern, tw, tx, (const unsigned char*)w, (__nv_bfloat16*)out, (float4*)ws, (unsigned int*)cnt, m, N, K / 64, MT, rot, hint, (const __nv_bfloat16*)x) != cudaSuccess) {
    cudaGetLastError(); return -7;
  }
  return grid;
}

int64_t wsk_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                   int64_t cfg, int64_t rot, int64_t hint, int64_t stream_) {
  cudaStream_t st = (cudaStream_t)stream_;
  const void* W = (const void*)w; const void* X = (const void*)x;
  void* O = (void*)out; void* WS = (void*)ws; void* C = (void*)cnt;
  switch (cfg) {
WSK_CASES
    default: return -1;
  }
}
int64_t wsk_last_error() { return (int64_t)cudaGetLastError(); }
"""
_i33wkf_CPP_SRC = r"""
#include <torch/extension.h>
int64_t wsk_launch(int64_t w, int64_t x, int64_t out, int64_t ws, int64_t cnt, int64_t m, int64_t N, int64_t K,
                   int64_t cfg, int64_t rot, int64_t hint, int64_t stream_);
int64_t wsk_last_error();
"""
def _i33wkf_wgmma_src(nw):
 nr = nw // 2
 regs = ",".join(f"%{i}" for i in range(nr))
 outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
 return (f"template <> DEVI void wg_mma<{nw}>(float* d, uint64_t da, uint64_t db) {{\n#if WSK_WGMMA\n"
  f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr + 2}, 0;\\nwgmma.mma_async.sync.aligned.m64n{nw}k16.f32.bf16.bf16 {{{regs}}}, %{nr}, %{nr + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
  f'    : {outs}\n    : "l"(da), "l"(db), "r"(1));\n#endif\n}}\n')
def _i33wkf_nw_of(BM, BN):
 return BN if BM == 128 else BN // 2
def _i33wkf_cuda_source(insts):
 """insts: list of (BM, BN, S, ST, CN, WL, KS, RED, MODE) -> full .cu source; cfg id = index in insts."""
 nws = sorted({_i33wkf_nw_of(*(i[1:3] if i[0] == "d" else i[:2])) for i in insts})
 src = _i33wkf_CUDA_HEAD + "".join(_i33wkf_wgmma_src(n) for n in nws) + _i33wkf_CUDA_STANDIN + _i33wkf_CUDA_KERNEL
 def _case(k, i):
  if i[0] == "d":
   return f"    case {k}: return launch_d<{','.join(map(str, i[1:]))}>(W, X, O, WS, C, (int)m, (int)N, (int)K, (int)rot, (int)hint, st);"
  return f"    case {k}: return launch_t<{','.join(map(str, i))}>(W, X, O, WS, C, (int)m, (int)N, (int)K, (int)rot, (int)hint, st);"
 cases = "\n".join(_case(k, i) for k, i in enumerate(insts))
 return src + _i33wkf_CUDA_HOST.replace("WSK_CASES", cases)
def _i33wkf_kernel_only_source(insts):
 """device code + explicit instantiations (for local NVRTC compile checks)."""
 nws = sorted({_i33wkf_nw_of(*(i[1:3] if i[0] == "d" else i[:2])) for i in insts})
 src = _i33wkf_CUDA_HEAD + "".join(_i33wkf_wgmma_src(n) for n in nws) + _i33wkf_CUDA_STANDIN + _i33wkf_CUDA_KERNEL
 for i in insts:
  if i[0] == "d":
   src += (f"template __global__ void wsd_kernel<{','.join(map(str, i[1:]))}>(const __grid_constant__ Tmap, const __grid_constant__ Tmap,"
    " const unsigned char*, __nv_bfloat16*, float4*, unsigned int*, int, int, int, int, int, int);\n")
   continue
  src += (f"template __global__ void wsk_kernel<{','.join(map(str, i))}>(const __grid_constant__ Tmap, const __grid_constant__ Tmap,"
   " const unsigned char*, __nv_bfloat16*, float4*, unsigned int*, int, int, int, int, int, int, const __nv_bfloat16*);\n")
 return src
_i33wkf_EXT = {}
def _i33wkf_build(insts, verbose=False):
 key = tuple(insts)
 if key in _i33wkf_EXT:
  return _i33wkf_EXT[key]
 from torch.utils.cpp_extension import load_inline
 cc = torch.cuda.get_device_capability()
 arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] in (9, 10) else "")
 src = _i33wkf_cuda_source(list(insts))
 h = hashlib.md5((src + arch).encode()).hexdigest()[:12]
 t0 = time.time()
 mod = load_inline(name=f"wsk_{h}", cpp_sources=_i33wkf_CPP_SRC, cuda_sources=src, functions=["wsk_launch", "wsk_last_error"],
  extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-std=c++17",
  "--ptxas-options=-v", "-diag-suppress=177,550"],
  verbose=verbose or bool(os.environ.get("WSK_VERBOSE")), no_implicit_headers=True)
 print(f"[wsk] build {len(insts)} insts arch {arch} {time.time() - t0:.1f}s", flush=True)
 _i33wkf_EXT[key] = mod
 return mod
_i33wkf_SMEM_MAX = 232448
def _i33wkf_smem_of(BM, BN, ST, KS=1):
 return ST * KS * (BM + BN) * 128 + 1024
def _i33wkf_default_st(BM, BN):
 return min(8, (_i33wkf_SMEM_MAX - 2048) // ((BM + BN) * 128))
_i33wkf_DEFAULT_SYNC = 4
_i33wkf_DEFAULT_CFG = {
 "qkv_gate": {128: (64, 128, 3, 8, 1, 1, 1, 1, 0)},
 "pooler": {128: (64, 128, 2, 8, 1, 1, 1, 1, 0)},
 }
def _i33wkf_preswizzle(W, BM):
 """lossless permutation: [N, K] -> [N/BM][K/64][BM][8 chunks of 16 B] with physical chunk p = logical p ^ (row & 7)
    (the TMA/wgmma 128B swizzle), so a (row block, k block) tile is one contiguous BM x 128 B run."""
 N, K = W.shape
 t = W.view(N // BM, BM, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(BM, device=W.device)
 idx = torch.arange(8, device=W.device)[None, :] ^ (r[:, None] & 7)
 out = t[:, :, r[:, None], idx, :].contiguous()
 return out
def _i33wkf_grid(N, BM, BN, S, m):
 return (N // BM) * ((m + BN - 1) // BN) * S
def _i33wkf_prepare(weights, CFG=None, MODE=0, MODES=None, check=True, nsm=None, **kw):
 """CFG: {layer: {m: [BM, BN, S, ST]}} (m = exact served m). MODE: diag bits used by kernel_fn (0 = real).
    MODES: extra diag modes compiled into the same extension (devbench: run(x, layer, st, mode=...))."""
 modes = sorted({int(MODE)} | {int(v) for v in (MODES or ())} | ({0} if check else set()))
 cfg = CFG if CFG is not None else _i33wkf_DEFAULT_CFG
 dev = None
 st = {"routes": {}, "W": {}, "Wp": {}, "MODE": MODE}
 insts = []
 for layer, mm in cfg.items():
  if layer not in weights:
   continue
  W = weights[layer]
  if W.dtype != torch.bfloat16:
   continue
  W = W.contiguous()
  dev = W.device
  N, K = W.shape
  assert (N, K) == _i33wkf_LAYERS[layer], (layer, W.shape)
  st["W"][layer] = W
  nsm_ = nsm or torch.cuda.get_device_properties(dev).multi_processor_count
  for m, c in mm.items():
   m = int(m)
   BM, BN, S, ST = [int(v) for v in c[:4]]
   CN = int(c[4]) if len(c) > 4 else 1
   WL = int(c[5]) if len(c) > 5 else 0
   KS = int(c[6]) if len(c) > 6 else 1
   RED = int(c[7]) if len(c) > 7 else 0
   ROT = int(c[8]) if len(c) > 8 else 0
   HINT = int(c[9]) if len(c) > 9 else 0
   STX = int(c[10]) if len(c) > 10 else 0
   NC = int(c[11]) if len(c) > 11 else 2
   SYNC = int(c[12]) if len(c) > 12 else _i33wkf_DEFAULT_SYNC
   assert NC == 2 and SYNC in (0, 2, 3, 4) and STX == 0, ("v2 leaf: NC 2, SYNC 0/2/3/4, no STX", c)
   if STX:
    assert KS == 1 and WL in (0, 1) and (RED == 1 or S == 1), ("decoupled rings: KS1, TMA/bulk W, DSMEM or S1", c)
   assert WL in (0, 1, 2, 3) and KS in (1, 2) and RED in (0, 1) and (RED == 0 or CN == 1) and (WL < 2 or CN == 1)
   assert CN in (1, 2, 4) and (N // BM) % CN == 0 and (BN // CN) % 8 == 0, ("CN", c)
   assert N % BM == 0 and BN % 8 == 0 and (BM == 128 or BN % 16 == 0) and BN <= 256
   assert (ST * BM + STX * BN) * 128 + 1024 <= _i33wkf_SMEM_MAX if STX else _i33wkf_smem_of(BM, BN, ST, KS) <= _i33wkf_SMEM_MAX, ("smem", c)
   NWc = BN if BM == 128 else BN // 2
   assert STX or 2 * NWc * 144 + 2 * ((NWc // 8 + S - 1) // S) * 2048 <= ST * KS * (BM + BN) * 128, ("epilogue smem", c)
   if RED == 1:
    assert ((2 * NWc * 144 + 1023) // 1024) * 1024 + (NWc // 8) * 4096 + 1024 <= _i33wkf_SMEM_MAX, ("dsmem smem", c)
   grid = _i33wkf_grid(N, BM, BN, S, m)
   if RED == 1 and SYNC >= 3 and S > 1:
    JSc = (NWc // 8 + S - 1) // S
    assert ST * KS * (BM + BN) * 128 + (S - 1) * 2 * JSc * 2048 + 1024 + 16 * ST + 64 <= _i33wkf_SMEM_MAX, ("push recv smem", c)
   if S > 1 and RED == 0 and grid > nsm_:
    raise RuntimeError(f"wsk: grid {grid} > {nsm_} SMs (co-resident split-K barrier) for {layer} m{m}")
   cfgs = {}
   for md in modes:
    inst = ("d", BM, BN, S, ST, STX, CN, WL, RED, md) if STX else (BM, BN, S, ST, CN, WL, KS, RED, md | (SYNC << 11))
    if inst not in insts:
     insts.append(inst)
    cfgs[md] = insts.index(inst)
   if (WL & 1) and (layer, BM) not in st["Wp"]:
    st["Wp"][(layer, BM)] = _i33wkf_preswizzle(W, BM)
   st["routes"][(layer, m)] = {"cfgs": cfgs, "inst": (BM, BN, S, ST, CN, WL, KS, RED), "N": N, "K": K, "rot": ROT, "hint": HINT, "stx": STX, "sync": SYNC,
    "wsrc": (layer, BM) if (WL & 1) else None}
 if not st["routes"]:
  raise RuntimeError("wsk: nothing to serve")
 st["insts"] = tuple(insts)
 st["mod"] = _i33wkf_build(st["insts"])
 wsz = 1
 for (layer, m), r in st["routes"].items():
  BM, BN, S, ST, CN, WL, KS, RED = r["inst"]
  NW = _i33wkf_nw_of(BM, BN)
  ntile = (r["N"] // BM) * ((m + BN - 1) // BN)
  wsz = max(wsz, ntile * S * 2 * (NW // 8) * 128 * 4)
  r["cnt"] = torch.zeros(ntile + 32, dtype=torch.int32, device=dev)
 st["ws"] = torch.zeros(wsz, dtype=torch.float32, device=dev)
 if check:
  g = torch.Generator(device=dev).manual_seed(4321)
  for (layer, m), r in st["routes"].items():
   W = st["W"][layer]
   K = r["K"]
   x = torch.randn((m, K), generator=g, device=dev).to(torch.bfloat16)
   x[1] = 0
   x[1, 77] = 2.0
   x[m - 1] = 0
   x[m - 1, K - 3] = -0.5
   o1 = _i33wkf_run(x, layer, st, mode=0)
   o2 = _i33wkf_run(x, layer, st, mode=0)
   torch.cuda.synchronize()
   ref = x.double() @ W.double().T
   fin = torch.isfinite(ref.float()) & torch.isfinite(o1.float())
   err = ((o1.double() - ref)[fin].norm() / ref[fin].norm().clamp_min(1e-300)).item()
   oh = torch.equal(o1[1], (2.0 * W[:, 77].float()).to(torch.bfloat16)) and \
    torch.equal(o1[m - 1], (-0.5 * W[:, K - 3].float()).to(torch.bfloat16))
   det = torch.equal(o1, o2)
   print(f"[wsk] check {layer} m{m} inst {r['inst']} rel {err:.2e} onehot {oh} det {det}", flush=True)
   if not (err < 2e-3 and oh and det):
    raise RuntimeError(f"wsk: self-check failed {layer} m{m}: rel {err} onehot {oh} det {det}")
 return st
def _i33wkf_run(x, layer, st, out=None, mode=None):
 m = x.shape[0]
 r = st["routes"][(layer, m)]
 cfg = r["cfgs"][st["MODE"] if mode is None else mode]
 if out is None:
  out = torch.empty((m, r["N"]), dtype=torch.bfloat16, device=x.device)
 wsrc = st["Wp"][r["wsrc"]] if r["wsrc"] is not None else st["W"][layer]
 g = st["mod"].wsk_launch(wsrc.data_ptr(), x.data_ptr(), out.data_ptr(), st["ws"].data_ptr(),
  r["cnt"].data_ptr(), m, r["N"], r["K"], cfg, r["rot"], r["hint"], torch.cuda.current_stream().cuda_stream)
 if g <= 0:
  raise RuntimeError(f"wsk: launch failed {g}")
 return out
def _i33wkf_kernel_fn(data, state):
 x = data["x"]
 layer = data["config"]["layer"]
 if (layer, x.shape[0]) not in state["routes"]:
  return None
 if not x.is_contiguous():
  x = x.contiguous()
 return _i33wkf_run(x, layer, state)
_i33wkf_UNIT_KW = {}
def _i33wkf_unit_prepare(weights, routes):
 """routes: [(layer, lo, hi, cfg)], cfg = {"CFG": {...}} or None."""
 cfg = {}
 for ly, lo, hi, c in routes:
  base = (c or {}).get("CFG", {}).get(ly) or _i33wkf_DEFAULT_CFG.get(ly, {})
  cfg.setdefault(ly, {})
  for mm in range(int(lo), int(hi) + 1):
   if mm in base or str(mm) in base:
    cfg[ly][mm] = base.get(mm, base.get(str(mm)))
 return _i33wkf_prepare(weights, CFG=cfg, **_i33wkf_UNIT_KW)
def _i33wkf_unit_run(data, st, cfg=None):
 return _i33wkf_kernel_fn(data, st)
import types as _types
import hashlib
import torch
_zpu__zp_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace {
struct ZP { const int4* w; const __nv_bfloat16* x; const int* esc; __nv_bfloat16* out; long long s_str, cta_str, warp_str; int m, N, K, rec; uint32_t lua, lub; long long* dbg; };
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ long long ctime() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ void cpa16(uint32_t d, const void* s, int n) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(s), "r"(n) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t p) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(p)); }
__device__ __forceinline__ void ldsm2(uint32_t& a, uint32_t& b, uint32_t p) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "r"(p)); }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void lds128(uint4& d, uint32_t p) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(d.x), "=r"(d.y), "=r"(d.z), "=r"(d.w) : "r"(p) : "memory"); }
__device__ __forceinline__ uint32_t wsel(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
template <int CNT> __device__ __forceinline__ void pair_sync(int id) { asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(CNT) : "memory"); }
__device__ __forceinline__ uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t r) { uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d; }
__device__ __forceinline__ void st_cl(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(a), "f"(v) : "memory"); }

template <int MT, int R, int WR, int WK, int PFW, int S, int XS>
struct Cfg {
  static constexpr int NW = WR * WK, NT = NW * 32, RB = WR * R * 16, MTOK = MT * 8, RBP = RB + 4;
  static constexpr int WST = R * 1536, XST = MTOK * 128;
  static constexpr int PFX = 2;
  // XS 0: per-warp stage = W + x; XS 1: W ring per warp + x ring per pair
  static constexpr int RING = XS ? (NW * PFW * WST + WK * PFX * XST) : (NW * PFW * (WST + XST));
  static constexpr int REDB = WK * MTOK * RBP * 4;
  static constexpr int BIG = RING > REDB ? RING : REDB;
  static constexpr int XCH = S > 1 ? 2 * (RB / 2) * MTOK * 4 : 0;   // mine + recv buffers
};

template <int MT, int R, int WR, int WK, int NSTEP, int PFW, int S, int XS, int DIAG>
__global__ void __launch_bounds__(WR * WK * 32, 1) zp_kernel(const ZP a) {
  using C = Cfg<MT, R, WR, WK, PFW, S, XS>;
  constexpr int NW = C::NW, NT = C::NT, RB = C::RB, MTOK = C::MTOK, RBP = C::RBP, WST = C::WST, XST = C::XST, PFX = C::PFX;
  constexpr int WKT = WK * S, NWT = NW * S, KK = WKT * NSTEP * 64, STG = XS ? WST : WST + XST;
  constexpr int DG = DIAG % 10, UC = (DIAG / 10) % 10;
  constexpr bool TM = (DIAG / 100) % 10 == 1;
  constexpr int EM = (DIAG / 1000) % 10;   // escape mode: 0 per-site OR (smwz), 3 per-step patch (one check per step)   // timestamps: dbg[(cta*NW+warp)*24 + ...]   // UC: main-loop unroll 0 = full, 1 = rolled, 2 = by 2
  constexpr bool NOX = DG == 1 || (DG >= 4 && DG <= 8), NOW = DG == 2 || (DG >= 4 && DG <= 8), NOMMA = DG == 3 || (DG >= 4 && DG <= 8);
  constexpr bool NE = DG == 9 || (DIAG / 10000) % 10 == 1 || EM == 5 || EM == 6;   // no in-loop escape handling
  constexpr bool NOLDSM = DG == 6 || DG == 8, NOLDS = DG == 7 || DG == 8;   // skeleton minus smem reads
  constexpr int NS = DG == 5 ? 0 : NSTEP;   // DIAG 5: no main loop at all (launch + esc list + epilogue)
  constexpr int ULC = UC == 0 ? NSTEP : UC;
  static_assert(PFW >= 2 && PFW <= NSTEP && NSTEP <= 16 && R <= 3, "cfg");
  static_assert(!XS || ((WR == 2 || WR == 4) && WK <= 15 && (MT * 2) % WR == 0), "XS needs WR 2/4");
  static_assert(S == 1 || S == 2, "S");
  extern __shared__ __align__(128) unsigned char smem[];
  float* red = (float*)smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wr = warp % WR, wk = warp / WR;
  const int rank = S > 1 ? (int)cl_rank() : 0;
  const int bx = S > 1 ? (int)(blockIdx.x / S) : (int)blockIdx.x, m = a.m;
  const int vw = rank * NW + warp, wkt = rank * WK + wk;
  const long long tg0 = TM ? gtime() : 0, tc0 = TM ? ctime() : 0;
  long long* dbp = a.dbg + ((size_t)blockIdx.x * NW + warp) * 24;
  if (S > 1) cl_arrive_relaxed();
  const uint32_t smem_s = (uint32_t)__cvta_generic_to_shared(smem);
  int* myel = (int*)(smem + C::BIG + C::XCH) + warp * a.rec;
  float* ebuf = (float*)(smem + C::BIG + C::XCH + NW * a.rec * 4) + warp * (a.rec - 4) * MTOK;
  const uint32_t ring_s = smem_s + warp * (PFW * STG);
  const uint32_t xring_s = XS ? smem_s + NW * PFW * WST + wk * (PFX * XST) : ring_s + WST;   // stage 0 of my x ring
  constexpr int XSTR = XS ? XST : STG;                                                   // x ring stage stride
  const int xr = lane >> 3, xc = lane & 7, ulim = (m - xr + 3) >> 2;
  const __nv_bfloat16* xsrc = a.x + (size_t)xr * KK + wkt * 64 + xc * 8;
  const __nv_bfloat16* xsrc0 = a.x + wkt * 64 + xc * 8;
  const uint32_t xd0 = xring_s + xr * 128 + ((xc ^ xr) << 4), xd1 = xring_s + xr * 128 + ((xc ^ (xr + 4)) << 4);
  const int4* wcur = a.w + (bx * a.cta_str + vw * a.warp_str) * 96 + lane;
  constexpr int UX = MTOK / 4, U0 = XS ? UX / WR : UX;     // x 16-B units per lane per stage (mine)
  auto issue_w = [&](int st) {
    if (NOW) return;
    const uint32_t so = (st % PFW) * STG;
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int q = 0; q < 3; ++q) cpa16(ring_s + so + (j * 3 + q) * 512 + lane * 16, wcur + j * 96 + q * 32, 16);
    wcur += a.s_str * 96;
  };
  auto issue_x = [&](int st) {
    if (NOX) return;
    const uint32_t so = (XS ? st % PFX : st % PFW) * XSTR;
#pragma unroll
    for (int uu = 0; uu < U0; ++uu) {
      const int u = XS ? wr * U0 + uu : uu;
      const bool ok = u < ulim;
      cpa16((u & 1 ? xd1 : xd0) + so + u * 512, (ok ? xsrc + (size_t)u * 4 * KK : xsrc0) + st * (WKT * 64), ok ? 16 : 0);
    }
  };
  {
    const uint32_t es = (uint32_t)__cvta_generic_to_shared(myel);
    for (int i = lane; i < a.rec / 4; i += 32) cpa16(es + i * 16, a.esc + ((size_t)bx * NWT + vw) * a.rec + i * 4, 16);
  }
  if (XS) {
    // groups: {esc, W0, x0}, {W1}, ..., {W(PFW-2)}; loop s: wait_group(PFW-2) ... see header
    issue_w(0); issue_x(0); asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
    for (int p = 1; p < PFW - 1; ++p) { issue_w(p); asm volatile("cp.async.commit_group;" ::: "memory"); }
  } else {
#pragma unroll
    for (int p = 0; p < PFW - 1; ++p) { issue_w(p); issue_x(p); asm volatile("cp.async.commit_group;" ::: "memory"); }
  }
  float acc[R][MT][4];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][t][e] = 0.f;
  const int lr = lane & 7, lm = lane >> 3, g8 = lane >> 2, t4 = lane & 3;
  const uint32_t lsm = xring_s + ((lm >> 1) * 8 + lr) * 128 + (((lm & 1) ^ lr) << 4);
  const uint32_t lsm2 = xring_s + ((MT - 1) * 8 + lr) * 128 + (((lm & 1) ^ lr) << 4);
  int ei = 0, ecnt = 0;
  uint32_t nxt = 0xFFFFFFFFu;
#pragma unroll ULC
  for (int s = 0; s < NS; ++s) {
    if (XS) {
      // pending (newest first): [W(s+PFW-2)] ... ; x(s) and W(s) must be complete:
      // groups issued after the one holding x(s): W(s+1..s+PFW-2) for s=0 (prologue), and for s>0 the W group
      // of iteration s-1 (= W(s+PFW-2)) plus ... -> exactly PFW-2 newer groups.
      asm volatile("cp.async.wait_group %0;" :: "n"(PFW - 2) : "memory");
      pair_sync<WR * 32>(1 + wk);
      if (s + 1 < NSTEP) issue_x(s + 1);
      asm volatile("cp.async.commit_group;" ::: "memory");
      if (s + PFW - 1 < NSTEP) issue_w(s + PFW - 1);
      asm volatile("cp.async.commit_group;" ::: "memory");
    } else {
      __syncwarp();
      if (s + PFW - 1 < NSTEP) { issue_w(s + PFW - 1); issue_x(s + PFW - 1); }
      asm volatile("cp.async.commit_group;" ::: "memory");
      asm volatile("cp.async.wait_group %0;" :: "n"(PFW - 1) : "memory");
      __syncwarp();
    }
    if (s == 0) { ecnt = myel[0]; nxt = ecnt > 0 ? (uint32_t)myel[4] : 0xFFFFFFFFu; }
    if (EM == 6) {
      // capture x[:, k_e] of this step's escapes from the resident x stage (one warp-uniform check per step)
      if (s == 0) ei = 0;
      while (ei < ecnt && (nxt >> 28) == (uint32_t)s) {
        if (lane < MTOK) {
          const uint32_t cd = nxt >> 16;
          const int ln = (cd >> 3) & 31, rg = (cd >> 1) & 3;
          const int k64 = ((cd >> 10) & 3) * 16 + (rg >> 1) * 8 + (ln & 3) * 2 + (cd & 1);
          const unsigned short xb = *(const unsigned short*)(smem + (xring_s - smem_s) + (XS ? s % PFX : s % PFW) * XSTR + lane * 128 + ((((k64 >> 3) ^ lane) & 7) << 4) + (k64 & 7) * 2);
          ebuf[ei * MTOK + lane] = __uint_as_float((uint32_t)xb << 16);
        }
        ++ei;
        nxt = ei < ecnt ? (uint32_t)myel[4 + ei] : 0xFFFFFFFFu;
      }
    }
    if (EM == 5 && s == NSTEP - 1 && lane < MTOK) {
      // escape x columns (L2-hot by now: this warp streamed them): E[e][n] = 4-B word holding x[n][k_e]
      const uint32_t eb = (uint32_t)__cvta_generic_to_shared(ebuf);
      for (int e = 0; e < ecnt; ++e) {
        const uint32_t en = (uint32_t)myel[4 + e], cd = en >> 16;
        const int ln = (cd >> 3) & 31, rg = (cd >> 1) & 3;
        const int k = (((int)(cd >> 12)) * WKT + wkt) * 64 + ((cd >> 10) & 3) * 16 + (rg >> 1) * 8 + (ln & 3) * 2;   // even k of the pair
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" :: "r"(eb + (e * MTOK + lane) * 4), "l"(a.x + (size_t)(lane < m ? lane : 0) * KK + k), "r"(lane < m ? 4 : 0) : "memory");
      }
    }
    if (TM && lane == 0) dbp[3 + s] = ctime() - tc0;
    const uint32_t ws_ = ring_s + (s % PFW) * STG;
    const uint32_t xo = (XS ? s % PFX : s % PFW) * XSTR;
    if constexpr (EM == 3) {
      uint32_t A[4][R][4];
#pragma unroll
      for (int j = 0; j < R; ++j) {
        uint4 c3[3];
#pragma unroll
        for (int q = 0; q < 3; ++q) {
          if (NOLDS) { const uint32_t v_ = (uint32_t)(lane * 0x01010101) ^ (uint32_t)(s * 77 + j * 3 + q) ^ a.lua; c3[q] = make_uint4(v_, v_ + 1, v_ + 2, v_ + 3); }
          else lds128(c3[q], ws_ + (j * 3 + q) * 512 + lane * 16);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t la = wsel(c3[0], i), lb = wsel(c3[1], i), p = wsel(c3[2], i), T = p & 0x77777777u;
          const uint32_t ha = __byte_perm(a.lua, a.lub, T) | (p & 0x80808080u), hb = __byte_perm(a.lua, a.lub, T >> 16) | ((p << 4) & 0x80808080u);
          A[i][j][0] = __byte_perm(la, ha, 0x5140); A[i][j][1] = __byte_perm(la, ha, 0x7362);
          A[i][j][2] = __byte_perm(lb, hb, 0x5140); A[i][j][3] = __byte_perm(lb, hb, 0x7362);
        }
      }
      // escapes of this step (entries sorted by step): owner lane ORs the ORIGINAL bf16 bits into its exact-0 half
      if (!NE) {
        while (ei < ecnt && (nxt >> 28) == (uint32_t)s) {
          if (lane == (int)((nxt >> 19) & 31u)) {
            const uint32_t v = (nxt & 0xFFFFu) << ((nxt >> 12) & 16u);
            const int idx = (int)((((nxt >> 26) & 3u) * R + ((nxt >> 24) & 3u)) * 4 + ((nxt >> 17) & 3u));
          if constexpr (R == 1) { switch (idx) { case 0: A[0][0][0] |= v; break; case 1: A[0][0][1] |= v; break; case 2: A[0][0][2] |= v; break; case 3: A[0][0][3] |= v; break; case 4: A[1][0][0] |= v; break; case 5: A[1][0][1] |= v; break; case 6: A[1][0][2] |= v; break; case 7: A[1][0][3] |= v; break; case 8: A[2][0][0] |= v; break; case 9: A[2][0][1] |= v; break; case 10: A[2][0][2] |= v; break; case 11: A[2][0][3] |= v; break; case 12: A[3][0][0] |= v; break; case 13: A[3][0][1] |= v; break; case 14: A[3][0][2] |= v; break; case 15: A[3][0][3] |= v; break; default: break; } }
          else if constexpr (R == 2) { switch (idx) { case 0: A[0][0][0] |= v; break; case 1: A[0][0][1] |= v; break; case 2: A[0][0][2] |= v; break; case 3: A[0][0][3] |= v; break; case 4: A[0][1][0] |= v; break; case 5: A[0][1][1] |= v; break; case 6: A[0][1][2] |= v; break; case 7: A[0][1][3] |= v; break; case 8: A[1][0][0] |= v; break; case 9: A[1][0][1] |= v; break; case 10: A[1][0][2] |= v; break; case 11: A[1][0][3] |= v; break; case 12: A[1][1][0] |= v; break; case 13: A[1][1][1] |= v; break; case 14: A[1][1][2] |= v; break; case 15: A[1][1][3] |= v; break; case 16: A[2][0][0] |= v; break; case 17: A[2][0][1] |= v; break; case 18: A[2][0][2] |= v; break; case 19: A[2][0][3] |= v; break; case 20: A[2][1][0] |= v; break; case 21: A[2][1][1] |= v; break; case 22: A[2][1][2] |= v; break; case 23: A[2][1][3] |= v; break; case 24: A[3][0][0] |= v; break; case 25: A[3][0][1] |= v; break; case 26: A[3][0][2] |= v; break; case 27: A[3][0][3] |= v; break; case 28: A[3][1][0] |= v; break; case 29: A[3][1][1] |= v; break; case 30: A[3][1][2] |= v; break; case 31: A[3][1][3] |= v; break; default: break; } }
          else if constexpr (R == 3) { switch (idx) { case 0: A[0][0][0] |= v; break; case 1: A[0][0][1] |= v; break; case 2: A[0][0][2] |= v; break; case 3: A[0][0][3] |= v; break; case 4: A[0][1][0] |= v; break; case 5: A[0][1][1] |= v; break; case 6: A[0][1][2] |= v; break; case 7: A[0][1][3] |= v; break; case 8: A[0][2][0] |= v; break; case 9: A[0][2][1] |= v; break; case 10: A[0][2][2] |= v; break; case 11: A[0][2][3] |= v; break; case 12: A[1][0][0] |= v; break; case 13: A[1][0][1] |= v; break; case 14: A[1][0][2] |= v; break; case 15: A[1][0][3] |= v; break; case 16: A[1][1][0] |= v; break; case 17: A[1][1][1] |= v; break; case 18: A[1][1][2] |= v; break; case 19: A[1][1][3] |= v; break; case 20: A[1][2][0] |= v; break; case 21: A[1][2][1] |= v; break; case 22: A[1][2][2] |= v; break; case 23: A[1][2][3] |= v; break; case 24: A[2][0][0] |= v; break; case 25: A[2][0][1] |= v; break; case 26: A[2][0][2] |= v; break; case 27: A[2][0][3] |= v; break; case 28: A[2][1][0] |= v; break; case 29: A[2][1][1] |= v; break; case 30: A[2][1][2] |= v; break; case 31: A[2][1][3] |= v; break; case 32: A[2][2][0] |= v; break; case 33: A[2][2][1] |= v; break; case 34: A[2][2][2] |= v; break; case 35: A[2][2][3] |= v; break; case 36: A[3][0][0] |= v; break; case 37: A[3][0][1] |= v; break; case 38: A[3][0][2] |= v; break; case 39: A[3][0][3] |= v; break; case 40: A[3][1][0] |= v; break; case 41: A[3][1][1] |= v; break; case 42: A[3][1][2] |= v; break; case 43: A[3][1][3] |= v; break; case 44: A[3][2][0] |= v; break; case 45: A[3][2][1] |= v; break; case 46: A[3][2][2] |= v; break; case 47: A[3][2][3] |= v; break; default: break; } }
          }
          ++ei;
          nxt = ei < ecnt ? (uint32_t)myel[4 + ei] : 0xFFFFFFFFu;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t b[MT][2];
        if (NOLDSM) {
#pragma unroll
          for (int t = 0; t < MT; ++t) { b[t][0] = a.lub ^ (uint32_t)(lane + t + i); b[t][1] = a.lua ^ (uint32_t)(s + t); }
        } else {
#pragma unroll
          for (int t = 0; t + 1 < MT; t += 2) ldsm4(b[t][0], b[t][1], b[t + 1][0], b[t + 1][1], (lsm ^ (i << 5)) + xo + t * 1024);
          if (MT & 1) ldsm2(b[MT - 1][0], b[MT - 1][1], (lsm2 ^ (i << 5)) + xo);
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
          if (!NOMMA) {
#pragma unroll
            for (int t = 0; t < MT; ++t) mma(acc[j][t], A[i][j][0], A[i][j][1], A[i][j][2], A[i][j][3], b[t][0], b[t][1]);
          } else {
            acc[j][0][0] += __uint_as_float((A[i][j][0] ^ A[i][j][1] ^ A[i][j][2] ^ A[i][j][3] ^ b[0][0] ^ b[MT - 1][1]) & 0x3F800000u);
          }
        }
      }
    } else {
    uint4 cur[R][3];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int q = 0; q < 3; ++q) {
        if (NOLDS) { const uint32_t v_ = (uint32_t)(lane * 0x01010101) ^ (uint32_t)(s * 77 + j * 3 + q) ^ a.lua; cur[j][q] = make_uint4(v_, v_ + 1, v_ + 2, v_ + 3); }
        else lds128(cur[j][q], ws_ + (j * 3 + q) * 512 + lane * 16);
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b[MT][2];
      if (NOLDSM) {
#pragma unroll
        for (int t = 0; t < MT; ++t) { b[t][0] = a.lub ^ (uint32_t)(lane + t + i); b[t][1] = a.lua ^ (uint32_t)(s + t); }
      } else {
#pragma unroll
      for (int t = 0; t + 1 < MT; t += 2) ldsm4(b[t][0], b[t][1], b[t + 1][0], b[t + 1][1], (lsm ^ (i << 5)) + xo + t * 1024);
      if (MT & 1) ldsm2(b[MT - 1][0], b[MT - 1][1], (lsm2 ^ (i << 5)) + xo);
      }
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const uint32_t la = wsel(cur[j][0], i), lb = wsel(cur[j][1], i), p = wsel(cur[j][2], i), T = p & 0x77777777u;
        const uint32_t ha = __byte_perm(a.lua, a.lub, T) | (p & 0x80808080u), hb = __byte_perm(a.lua, a.lub, T >> 16) | ((p << 4) & 0x80808080u);
        uint32_t a0 = __byte_perm(la, ha, 0x5140), a1 = __byte_perm(la, ha, 0x7362), a2 = __byte_perm(lb, hb, 0x5140), a3 = __byte_perm(lb, hb, 0x7362);
        while (!NE && (nxt >> 24) == (uint32_t)((s << 4) | (i << 2) | j)) {
          const uint32_t v = (nxt & 0xFFFFu) << ((nxt >> 12) & 16u), rg = (nxt >> 17) & 3u;
          if (lane == (int)((nxt >> 19) & 31u)) { a0 |= rg == 0 ? v : 0u; a1 |= rg == 1 ? v : 0u; a2 |= rg == 2 ? v : 0u; a3 |= rg == 3 ? v : 0u; }
          ++ei;
          nxt = ei < ecnt ? (uint32_t)myel[4 + ei] : 0xFFFFFFFFu;
        }
        if (!NOMMA) {
#pragma unroll
          for (int t = 0; t < MT; ++t) mma(acc[j][t], a0, a1, a2, a3, b[t][0], b[t][1]);
        } else {
          acc[j][0][0] += __uint_as_float((a0 ^ a1 ^ a2 ^ a3 ^ b[0][0] ^ b[MT - 1][1]) & 0x3F800000u);
        }
      }
    }
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  if (TM && lane == 0) dbp[20] = ctime() - tc0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      float* q = red + (wk * MTOK + t * 8 + 2 * t4) * RBP + (wr * R + j) * 16 + g8;
      q[0] = acc[j][t][0]; q[RBP] = acc[j][t][1]; q[8] = acc[j][t][2]; q[RBP + 8] = acc[j][t][3];
    }
  __syncthreads();
  if (EM == 5 || EM == 6) {
    // escapes: exact product x * w_orig added once, in list order, to this warp's own FP32 partial (red[wk][n][row])
    if (lane < MTOK && lane < m) {
      const uint32_t* E = (const uint32_t*)ebuf;
      for (int e = 0; e < ecnt; ++e) {
        const uint32_t en = (uint32_t)myel[4 + e], cd = en >> 16;
        const int ln = (cd >> 3) & 31, rg = (cd >> 1) & 3, hf = cd & 1, j = (cd >> 8) & 3;
        const int row = (wr * R + j) * 16 + (rg & 1) * 8 + (ln >> 2);
        const uint32_t xw = E[e * MTOK + lane];
        const float xv = EM == 6 ? __uint_as_float(xw) : __uint_as_float(hf ? (xw & 0xFFFF0000u) : (xw << 16));
        const float wv = __uint_as_float(en << 16);
        float* q = red + (wk * MTOK + lane) * RBP + row;
        *q = fmaf(xv, wv, *q);
      }
    }
    __syncthreads();
  }
  if (S == 1) {
    for (int e = tid; e < RB * MTOK; e += NT) {
      const int r = e % RB, n = e / RB;
      if (n < m) {
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < WK; ++w) sum += red[(w * MTOK + n) * RBP + r];
        a.out[(size_t)n * a.N + bx * RB + r] = __float2bfloat16_rn(sum);
      }
    }
  } else {
    constexpr int HB = RB / 2;
    float* mine = (float*)(smem + C::BIG);
    const uint32_t recv_l = smem_s + C::BIG + HB * MTOK * 4;
    const uint32_t recv_r = mapa(recv_l, (uint32_t)(rank ^ 1));
    cl_wait();   // partner CTA is running (its smem may be written)
    for (int e = tid; e < RB * MTOK; e += NT) {
      const int r = e % RB, n = e / RB;
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WK; ++w) sum += red[(w * MTOK + n) * RBP + r];
      const int ix = n * HB + (r % HB);
      if (r / HB == rank) mine[ix] = sum; else st_cl(recv_r + ix * 4, sum);
    }
    cl_arrive();
    cl_wait();
    const float* recv = (const float*)(smem + C::BIG + HB * MTOK * 4);
    for (int e = tid; e < HB * MTOK; e += NT) {
      const int rl = e % HB, n = e / HB;
      if (n < m) a.out[(size_t)n * a.N + bx * RB + rank * HB + rl] = __float2bfloat16_rn(mine[e] + recv[e]);
    }
  }
  if (TM && lane == 0) { dbp[21] = ctime() - tc0; dbp[0] = tg0; dbp[1] = gtime(); uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); dbp[2] = (long long)sm_; }
}
template <int MT, int R, int WR, int WK, int NSTEP, int PFW, int S, int XS, int DIAG>
int zpl(const ZP& a, int q) {
  using C = Cfg<MT, R, WR, WK, PFW, S, XS>;
  auto kf = zp_kernel<MT, R, WR, WK, NSTEP, PFW, S, XS, DIAG>;
  constexpr int EMq = (DIAG / 1000) % 10;
  const int smem = C::BIG + C::XCH + C::NW * a.rec * 4 + (EMq == 5 || EMq == 6 ? C::NW * (a.rec - 4) * C::MTOK * 4 : 0);
  if (q == 1) return smem;
  if (q == 2) return C::RB;
  if (q == 5 || q == 6) { cudaFuncAttributes f; cudaFuncGetAttributes(&f, kf); return q == 5 ? f.numRegs : (int)f.localSizeBytes; }
  static int mx = 0;
  if (smem > mx) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); mx = smem; }
  if (a.m > C::MTOK || a.m < 1 || a.K != WK * S * NSTEP * 64 || a.N % C::RB) return -97;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(S * (a.N / C::RB), 1, 1);
  cfg.blockDim = dim3(C::NT, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = S; at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_; cfg.numAttrs = S > 1 ? 1 : 0;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kf, a);
  if (e != cudaSuccess) return (int)e;
  return (int)cudaGetLastError();
}
}  // namespace
int zp_run(int64_t inst, torch::Tensor w, torch::Tensor x, torch::Tensor esc, torch::Tensor out, torch::Tensor dbg, int64_t s_str,
           int64_t cta_str, int64_t warp_str, int64_t rec, int64_t lua, int64_t lub, int64_t N, int64_t q) {
  ZP a{(const int4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (const int*)esc.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
       s_str, cta_str, warp_str, (int)x.size(0), (int)N, (int)x.size(1), (int)rec, (uint32_t)lua, (uint32_t)lub, (long long*)dbg.data_ptr()};
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
_zpu__zp_CPP_SRC = ("int zp_run(int64_t inst, torch::Tensor w, torch::Tensor x, torch::Tensor esc, torch::Tensor out, torch::Tensor dbg, int64_t s_str, "
 "int64_t cta_str, int64_t warp_str, int64_t rec, int64_t lua, int64_t lub, int64_t N, int64_t q);")
_zpu__zp_BASE = {
 "pw16": (4, 2, 1, 16, 8, 2, 1, 0),
 "uw16": (4, 2, 2, 8, 8, 2, 1, 0),
 "pw16m2": (2, 2, 1, 16, 8, 2, 1, 0),
 "uw16m2": (2, 2, 2, 8, 8, 2, 1, 0),
 "ux2": (4, 2, 2, 8, 8, 2, 1, 1),
 "ux3": (4, 2, 2, 8, 8, 3, 1, 1),
 "ux2m2": (2, 2, 2, 8, 8, 2, 1, 1),
 "ux3m2": (2, 2, 2, 8, 8, 3, 1, 1),
 "px2": (4, 2, 2, 8, 8, 2, 2, 1),
 "px3": (4, 2, 2, 8, 8, 3, 2, 1),
 "px2m2": (2, 2, 2, 8, 8, 2, 2, 1),
 "px3m2": (2, 2, 2, 8, 8, 3, 2, 1),
 "ps2": (4, 2, 2, 8, 8, 2, 2, 0),
 "uq2": (4, 2, 4, 4, 8, 2, 2, 1),
 "uq3": (4, 2, 4, 4, 8, 3, 2, 1),
 "uq2m2": (2, 2, 4, 4, 8, 2, 2, 1),
 "uq3m2": (2, 2, 4, 4, 8, 3, 2, 1),
 }
def _zpu__zp__mk_inst():
 INST = {}
 for _n, _c in _zpu__zp_BASE.items():
  INST[_n] = _c + (0,)
  for _d in (1, 2, 3, 4, 5, 6, 7, 8):
   INST[f"{_n}d{_d}"] = _c + (_d,)
 for _n in list(_zpu__zp_BASE):
  for _u in (0, 1):
   INST[f"{_n}{'r1' if _u else ''}t"] = _zpu__zp_BASE[_n] + (100 + 10 * _u,)
  INST[f"{_n}d4t"] = _zpu__zp_BASE[_n] + (104,)
 for _n, _c in list(_zpu__zp_BASE.items()):
  for _sfx, _v in (("e3", 3000), ("e3r1", 3010), ("e3t", 3100), ("e3d4", 3004), ("e3d9", 3009), ("e3r1t", 3110)):
   INST[f"{_n}{_sfx}"] = _c + (_v,)
  INST[f"{_n}d9"] = _c + (9,)
  INST[f"{_n}d4n"] = _c + (10004,)
  for _sfx, _v in (("e5", 5000), ("e5r1", 5010), ("e5t", 5100), ("e6", 6000), ("e6r1", 6010), ("e6t", 6100)):
   INST[f"{_n}{_sfx}"] = _c + (_v,)
 for _n, _c in _zpu__zp_BASE.items():
  for _u in (1, 2):
   INST[f"{_n}r{_u}"] = _c + (10 * _u,)
   for _d in (1, 2, 4):
    INST[f"{_n}r{_u}d{_d}"] = _c + (10 * _u + _d,)
 return INST
_zpu__zp_INST = _zpu__zp__mk_inst()
_zpu__zp_SMEM_CAP = 232448
_zpu__zp__EXT = {}
def _zpu__zp_build(names):
 ids = {n: i for i, n in enumerate(_zpu__zp_INST)}
 cases = "\n".join(f"    case {ids[n]}: return zpl<{', '.join(map(str, _zpu__zp_INST[n]))}>(a, (int)q);"
  for n in sorted(set(names), key=ids.get))
 src = _zpu__zp_CUDA_SRC.replace("@@CASES@@", cases)
 mj, mn = torch.cuda.get_device_capability()
 arch = f"{mj}{mn}" + ("a" if mj >= 9 else "")
 key = hashlib.sha256((src + arch).encode()).hexdigest()[:12]
 if key not in _zpu__zp__EXT:
  from torch.utils.cpp_extension import load_inline
  _zpu__zp__EXT[key] = load_inline(name=f"item31_zp_{key}", cpp_sources=_zpu__zp_CPP_SRC, cuda_sources=src, functions=["zp_run"],
   extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}"])
 return _zpu__zp__EXT[key]
def _zpu__zp_bits16(w):
 return w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
def _zpu__zp__i32(t):
 t = t & 0xFFFFFFFF
 return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).contiguous()
def _zpu__zp_pack(w, MT, R, WR, WK, NSTEP, S):
 """S12L exact-zero 12-bit units (smwz layout generalized to WKT = S*WK k-slices per row block) + escape lists."""
 N, K = w.shape
 RB, NW = WR * R * 16, WR * WK
 WKT, NWT = WK * S, NW * S
 if N % RB or K != WKT * NSTEP * 64:
  raise RuntimeError(f"zp: {N}x{K} does not fit")
 NB, NRB, C = N // RB, N // 16, K // 64
 b = _zpu__zp_bits16(w)
 e = (b >> 7) & 255
 hist = torch.bincount(e.flatten(), minlength=256).cpu()
 cs = torch.cat([torch.zeros(1, dtype=hist.dtype), torch.cumsum(hist, 0)])
 B = max(range(0, 240, 2), key=lambda B_: (int(cs[B_ + 16] - cs[B_ + 2]), -B_))
 c = e - B
 ok = (c >= 2) & (c <= 15)
 rows, cols = torch.nonzero(~ok, as_tuple=True)
 z = torch.zeros_like(c)
 def ro(a_):
  return a_.reshape(NRB, 2, 8, C, 4, 2, 4, 2).permute(0, 3, 2, 6, 4, 5, 1, 7).reshape(NRB, C, 32, 4, 8)
 lo = ro(torch.where(ok, ((c & 1) << 7) | (b & 127), z))
 cd = ro(torch.where(ok, c >> 1, z))
 sg = ro(torch.where(ok, (b >> 15) & 1, z))
 del e, c, z
 la = lo[..., 0] | lo[..., 1] << 8 | lo[..., 2] << 16 | lo[..., 3] << 24
 lb = lo[..., 4] | lo[..., 5] << 8 | lo[..., 6] << 16 | lo[..., 7] << 24
 p = sum((cd[..., i] << (4 * i)) | (cd[..., 4 + i] << (16 + 4 * i)) | (sg[..., i] << (8 * i + 7)) | (sg[..., 4 + i] << (8 * i + 3))
  for i in range(4))
 q = torch.stack([la, lb, p], dim=2)
 del lo, cd, sg, la, lb, p
 q = _zpu__zp__i32(q)
 wq = q.reshape(NB, WR, R, NSTEP, WKT, 384).permute(3, 0, 4, 1, 2, 5).contiguous().view(-1)
 strides = (NB * NWT * R, NWT * R, R)
 h0 = B // 2
 lut = [0] + [h0 + i for i in range(1, 8)]
 lua, lub = (lut[0] | lut[1] << 8 | lut[2] << 16 | lut[3] << 24), (lut[4] | lut[5] << 8 | lut[6] << 16 | lut[7] << 24)
 rl, cc = rows % RB, cols // 64
 wr_, j, r16, k64 = rl // (R * 16), (rl % (R * 16)) // 16, rl % 16, cols % 64
 kk = k64 % 16
 gw = (rows // RB) * NWT + (cc % WKT) * WR + wr_
 code = ((cc // WKT) << 12) | ((k64 // 16) << 10) | (j << 8) | (((r16 & 7) * 4 + (kk & 7) // 2) << 3) | \
  (((r16 >> 3) + 2 * (kk >> 3)) << 1) | (kk & 1)
 ent = (code << 16) | b[rows, cols]
 o = torch.argsort(gw * (1 << 32) + ent)
 gw, ent = gw[o], ent[o]
 G = NB * NWT
 cnt = torch.bincount(gw, minlength=G)
 rec = 4 + (max(4, int(cnt.max()) if rows.numel() else 0) + 3) // 4 * 4
 Rr = torch.zeros(G, rec, dtype=torch.int64, device=w.device)
 Rr[:, 0] = cnt
 if rows.numel():
  st = torch.zeros(G + 1, dtype=torch.long, device=w.device)
  st[1:] = torch.cumsum(cnt, 0)
  Rr[gw, 4 + torch.arange(rows.numel(), device=w.device) - st[gw]] = ent
 esc = _zpu__zp__i32(Rr).view(-1)
 return dict(wq=wq, esc=esc, strides=strides, rec=rec, lua=lua, lub=lub, B=B, nesc=int(rows.numel()),
  emax=int(cnt.max()) if rows.numel() else 0)
class _zpu__zp_ZPLayer:
 def __init__(self, ext, w, cfg):
  MT, R, WR, WK, NSTEP, PFW, S, XS, DIAG = _zpu__zp_INST[cfg]
  self.N, self.K = w.shape
  P = _zpu__zp_pack(w, MT, R, WR, WK, NSTEP, S)
  self.__dict__.update(P)
  self.cfg, self.MTOK, self.DIAG = cfg, MT * 8, DIAG
  self.inst, self.ext = list(_zpu__zp_INST).index(cfg), ext
  MTn, Rn, WRn, WKn = _zpu__zp_INST[cfg][:4]
  nct = S * (self.N // (WRn * Rn * 16))
  self.dbg = torch.zeros(nct * WRn * WKn * 24 if (DIAG // 100) % 10 == 1 else 1, dtype=torch.int64, device=w.device)
  zz = torch.empty(1, self.K, dtype=torch.bfloat16, device=w.device)
  a = (self.wq, zz, self.esc, zz, self.dbg, *self.strides, self.rec, self.lua, self.lub, self.N)
  self.smem, self.regs, self.lmem = (ext.zp_run(self.inst, *a, qq) for qq in (1, 5, 6))
  if self.smem < 0 or self.smem > _zpu__zp_SMEM_CAP or self.lmem:
   raise RuntimeError(f"zp {cfg}: smem {self.smem} lmem {self.lmem} regs {self.regs}")
 def info(self):
  return dict(cfg=self.cfg, B=self.B, nesc=self.nesc, emax=self.emax, rec=self.rec, smem=self.smem, regs=self.regs)
 def run(self, x, out=None):
  if out is None:
   out = torch.empty(x.shape[0], self.N, dtype=torch.bfloat16, device=x.device)
  r = self.ext.zp_run(self.inst, self.wq, x, self.esc, out, self.dbg, *self.strides, self.rec, self.lua, self.lub, self.N, 0)
  if r:
   raise RuntimeError(f"zp {self.cfg} launch {r}")
  return out
def _zpu__zp_guard(L, w, ms):
 """smwz guard: identity over every K column, one-hot extremes, spike pairs at escape columns, dense, determinism."""
 dev, (N, K) = w.device, w.shape
 wf = w.float()
 bm = float(torch.finfo(torch.bfloat16).max)
 g = torch.Generator(device=dev).manual_seed(7)
 e = ((_zpu__zp_bits16(w) >> 7) & 255) - L.B
 js = torch.unique(torch.cat([torch.nonzero(((e < 2) | (e > 15)).any(0)).flatten(),
  torch.randint(K, (64,), generator=g, device=dev)]))
 del e
 for m in ms:
  def same(X, E):
   Y = torch.empty_like(E)
   for s0 in range(0, X.shape[0], m):
    t = min(m, X.shape[0] - s0)
    xb = torch.zeros(m, K, dtype=torch.bfloat16, device=dev)
    xb[:t] = X[s0:s0 + t]
    Y[s0:s0 + t] = L.run(xb)[:t]
   return bool(((Y.view(torch.int16) == E.view(torch.int16)) | ((Y == 0) & (E == 0))).all())
  for c0 in range(0, K, 2048):
   cc = torch.arange(c0, min(K, c0 + 2048), device=dev)
   X = torch.zeros(cc.numel(), K, dtype=torch.bfloat16, device=dev)
   X[torch.arange(cc.numel(), device=dev), cc] = 1.0
   if not same(X, w[:, cc].t().contiguous()):
    return False, f"identity m{m} c0 {c0}"
  cols = torch.randint(K, (64,), generator=g, device=dev)
  for amp in (bm, -bm, 2.0 ** -126):
   X = torch.zeros(64, K, dtype=torch.bfloat16, device=dev)
   X[torch.arange(64, device=dev), cols] = amp
   if not same(X, (amp * wf[:, cols].t()).to(torch.bfloat16)):
    return False, f"onehot m{m} {amp}"
  for A in (bm, 2.0 ** 40):
   cs = (js + 4099) % K
   X = torch.zeros(js.numel(), K, dtype=torch.bfloat16, device=dev)
   r = torch.arange(js.numel(), device=dev)
   X[r, js] = A
   X[r, cs] = 1.0
   if not same(X, (A * wf[:, js].t() + wf[:, cs].t()).to(torch.bfloat16)):
    return False, f"spike m{m} {A}"
  x = torch.randn(m, K, generator=g, device=dev).to(torch.bfloat16)
  ref = x.double() @ w.double().t()
  o = L.run(x)
  rel = float((o.double() - ref).norm() / ref.norm())
  if not bool(torch.isfinite(o.float()).all()) or rel > 2e-3:
   return False, f"dense m{m} rel {rel}"
  if not all(torch.equal(o.view(torch.int16), L.run(x).view(torch.int16)) for _ in range(3)):
   return False, f"determinism m{m}"
 torch.cuda.synchronize()
 return True, "ok"
def _zpu__zp_unit_prepare(weights, routes):
 """routes: [(layer, lo, hi, cfg)]. Each (layer, cfg) packed + strict guard at every lo/hi m; failure -> dropped."""
 st = {"L": {}, "dropped": {}, "info": []}
 ext = _zpu__zp_build(sorted({r[3] for r in routes}))
 for layer, lo, hi, cfg in routes:
  if (layer, cfg) in st["L"] or (layer, cfg) in st["dropped"]:
   continue
  try:
   if _zpu__zp_INST[cfg][8] % 10 != 0 or (_zpu__zp_INST[cfg][8] // 100) % 10 == 1:
    raise RuntimeError("diag instance")
   w = weights[layer].contiguous()
   L = _zpu__zp_ZPLayer(ext, w, cfg)
   ms = sorted({m for ly, a_, b_, c in routes if ly == layer and c == cfg for m in (a_, b_)})
   ok, why = _zpu__zp_guard(L, w, ms)
   if not ok:
    raise RuntimeError(f"guard failed: {why}")
   st["L"][(layer, cfg)] = L
   st["info"].append(L.info())
  except Exception as e:
   st["dropped"][(layer, cfg)] = f"{type(e).__name__}: {e}"[:200]
 return st
def _zpu__zp_unit_run(data, st, cfg):
 x = data["x"]
 L = st["L"].get((data["config"]["layer"], cfg))
 m = x.shape[0]
 if L is None or m > L.MTOK or m < 1 or int(data["config"].get("n", L.N)) != L.N or x.shape[1] != L.K:
  return None
 return L.run(x if x.is_contiguous() else x.contiguous())
_zpu__zp_NS = _types.SimpleNamespace(BASE=_zpu__zp_BASE, CPP_SRC=_zpu__zp_CPP_SRC, CUDA_SRC=_zpu__zp_CUDA_SRC, INST=_zpu__zp_INST, SMEM_CAP=_zpu__zp_SMEM_CAP, ZPLayer=_zpu__zp_ZPLayer, _EXT=_zpu__zp__EXT, _i32=_zpu__zp__i32, _mk_inst=_zpu__zp__mk_inst, bits16=_zpu__zp_bits16, build=_zpu__zp_build, guard=_zpu__zp_guard, pack=_zpu__zp_pack, unit_prepare=_zpu__zp_unit_prepare, unit_run=_zpu__zp_unit_run)
def _zpu_unit_prepare(weights, routes):
 st = _zpu__zp_NS.unit_prepare(weights, routes)
 if not st["L"]:
  raise RuntimeError(f"zp: nothing prepared {st['dropped']}")
 return st
def _zpu_unit_run(data, st, cfg):
 return _zpu__zp_NS.unit_run(data, st, cfg)
_C6T13_ROUTES = [('_qx8u_', 'qkv_gate', 9, 16, ['2.1.1.4.4.2.292.5.0.1.2']), ('_m1x_', 'o', 1, 1, ['s16', 2, 8, 351]), ('_i33rs_', 'router', 8, 8, 'rs2'), ('_i33rs_', 'router', 9, 9, 'rs2'), ('_i33rs_', 'router', 16, 17, 'rs2'), ('_i33rs_', 'router', 32, 33, 'rs2'), ('_q3c_', 'qkv_gate', 18, 32, {'BN': 64, 'BK': 64, 'S': 3, 'num_warps': 4, 'num_stages': 8, 'LAYOUT': 1}), ('_qx8u_', 'qkv_gate', 17, 17, ['3.1.2.2.8.1.4.5.0.1.2']), ('_qx8u_', 'qkv_gate', 33, 33, ['5.1.4.1.8.2.4.3.1.2.2']), ('_olat_', 'o', 8, 8, [1, 1, 8, 1, 0, 1, 1]), ('_olat_', 'o', 16, 16, [1, 1, 8, 1, 0, 1, 2]), ('_i33wkf_', 'qkv_gate', 128, 128, {'CFG': {'qkv_gate': {'128': [64, 128, 3, 8, 1, 1, 1, 1, 0, 0, 0, 2, 4]}}}), ('_i33wkf_', 'qkv_gate', 136, 136, {'CFG': {'qkv_gate': {'136': [64, 144, 3, 7, 1, 1, 1, 1, 0, 0, 0, 2, 4]}}}), ('_zpu_', 'unpooler', 32, 32, 'ux2')]
_C6T13_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
_C6T13_PREP = {'_m1x_': _m1xo_unit_prepare, '_olat_': _olat_unit_prepare, '_i33rs_': _i33rs_unit_prepare, '_qx8u_': _qx8u_unit_prepare, '_q3c_': _q3c_unit_prepare, '_i33wkf_': _i33wkf_unit_prepare, '_zpu_': _zpu_unit_prepare}
_C6T13_RUN = {'_m1x_': _m1xo_unit_run, '_olat_': _olat_unit_run, '_i33rs_': _i33rs_unit_run, '_qx8u_': _qx8u_unit_run, '_q3c_': _q3c_unit_run, '_i33wkf_': _i33wkf_unit_run, '_zpu_': _zpu_unit_run}
def _c6t13_route(layer, m):
 for pre, ly, lo, hi, cfg in _C6T13_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C6T13_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C6T13_PREP.items():
  try:
   st["units"][pre] = prep(weights, [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C6T13_ROUTES if p == pre])
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 r = _c6t13_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _C6T13_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _C6T13_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c6t13_route(layer, m)
 return ("C6T13:" + r[0]) if r is not None else str(_C6T13_BASE_ROUTE(layer, m))
def gemm(state, layer, x, n=None):
 if "units" not in state or "base" not in state:
  return _C6T13_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C6T13_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
# ---- C17 layer (item31-hs-integ): strict router m3-8 unit _efm_ (c17d; replaces c17b's _efr_ from item31-hs-rtr).
#   ORIGINAL FP32 W bits, BF16 X; FP64 tensor-core mma.m8n8k4 (products exact in FP64, FP64 adds), split-K over a 4-CTA
#   cluster, fixed-order FP64 reduction (4 accumulators -> warps -> cluster ranks via DSMEM), one RN to FP32.
#   No codec, no float atomics, --ftz=false. Bitwise == _efr_ on real-distribution inputs (B200 izt). Inside the _pg_ guard.
_C17_BASE_PREPARE = prepare
_C17_BASE_KERNEL = kernel_fn
_C17_BASE_ROUTE = route
_C17_BASE_GEMM = gemm
import hashlib
import os
import tempfile
import time
import torch
from torch.utils.cpp_extension import load_inline
_efr__HX_CT = {'L': 'int64_t', 'i': 'int', 'd': 'double', 'f': 'float'}

def _efr__hx_binding(modname, funcs):
    out = ['#include <Python.h>', '#include <cstdint>']
    for fname, codes in funcs:
        out.append(f"int {fname}({', '.join((_efr__HX_CT[c] for c in codes))});")
    for fname, codes in funcs:
        decl = ' '.join((f'{_efr__HX_CT[c]} a{i};' for i, c in enumerate(codes)))
        refs = ', '.join((f'&a{i}' for i in range(len(codes))))
        call = ', '.join((f'a{i}' for i in range(len(codes))))
        out.append(f'''static PyObject* py_{fname}(PyObject*, PyObject* args) {{ {decl}\n  if (!PyArg_ParseTuple(args, "{codes}"{(', ' if codes else '')}{refs})) return NULL;\n  int r; Py_BEGIN_ALLOW_THREADS r = {fname}({call}); Py_END_ALLOW_THREADS\n  return PyLong_FromLong(r); }}''')
    out.append('static PyMethodDef hx_methods[] = {')
    out += [f'  {{"{f}", py_{f}, METH_VARARGS, ""}},' for f, _ in funcs]
    out.append('  {NULL, NULL, 0, NULL}};')
    out.append(f'static struct PyModuleDef hx_mod = {{PyModuleDef_HEAD_INIT, "{modname}", NULL, -1, hx_methods}};')
    out.append(f'PyMODINIT_FUNC PyInit_{modname}(void) {{ return PyModule_Create(&hx_mod); }}')
    return '\n'.join(out)

def _efr_hx_build(name_prefix, cuda_src, funcs, arch=None, extra_cuda_cflags=(), verbose=False, std='c++17'):
    if arch is None:
        cc = torch.cuda.get_device_capability()
        arch = f'sm_{cc[0]}{cc[1]}a' if cc[0] >= 9 else f'sm_{cc[0]}{cc[1]}'
    num = arch[3:]
    flags = ['-O3', f'-std={std}', f'-gencode=arch=compute_{num},code={arch}', '-diag-suppress=177,550']
    flags += list(extra_cuda_cflags)
    h = hashlib.md5((cuda_src + repr(funcs) + repr(flags)).encode()).hexdigest()[:10]
    name = f'{name_prefix}_{h}'
    kw = dict(name=name, cpp_sources=_efr__hx_binding(name, funcs), cuda_sources=cuda_src, functions=None, extra_cuda_cflags=flags, extra_cflags=['-O1'], no_implicit_headers=True, verbose=verbose)
    t0 = time.time()
    try:
        mod = load_inline(**kw)
    except (PermissionError, OSError):
        kw['build_directory'] = tempfile.mkdtemp(prefix='hx_')
        mod = load_inline(**kw)
    dt = time.time() - t0
    print(f'[hx_build] {name} {arch} build+load {dt:.1f} s', flush=True)
    return mod
_efr__STRICT_CUDA_SOURCE = '''// Exact FP32 router weights. No compression, skipped weights, float atomics, or FTZ.
// Full-K rows/CTA; W and packed original BF16 X issued first. FP32/FP64 local dot, FP64 fixed-order reduction.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#define DEV __device__ __forceinline__
DEV float4 ldw(const float4* p) {float4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p));return v;}
DEV uint2 ldx(const uint2* p) {uint2 v;asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}
DEV double addd(double a,double b){double d;asm("add.rn.f64 %0,%1,%2;":"=d"(d):"d"(a),"d"(b));return d;}
DEV double cvtd(float f){return (double)f;}
DEV double bitdouble(float f){
 const uint32_t b=__float_as_uint(f),e=b&0x7f800000u;
 if(e==0||e==0x7f800000u)return (double)f;
 const uint32_t hi=(((b&0x7fffffffu)>>3)+0x38000000u)|(b&0x80000000u);
 const uint32_t lo=b<<29;
 return __hiloint2double((int)hi,(int)lo);
}
DEV double shfl(double d,int o){return __shfl_xor_sync(0xffffffffu,d,o);}
template<int I>struct Ix{static constexpr int value=I;};
template<int I,int N,class F>DEV void sf(const F& f){if constexpr(I<N){f(Ix<I>{});sf<I+1,N>(f);}}

template<int NT,int R,int MM,int TM,int DP>
__global__ void __launch_bounds__(NT) exact_kernel(const float* __restrict__ W,const __nv_bfloat16* __restrict__ X,float* __restrict__ Y,int m) {
 constexpr int NW=NT/32,KW=8192/NW,NI=KW/128;
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,row0=blockIdx.x*R;
 __shared__ double red[NW][R*MM];
 float4 w[R][NI];uint2 x[MM][NI];
 sf<0,R>([&](auto ri){constexpr int r=decltype(ri)::value;sf<0,NI>([&](auto ii){constexpr int i=decltype(ii)::value;
  w[r][i]=ldw(reinterpret_cast<const float4*>(W+(size_t)(row0+r)*8192+warp*KW+i*128+lane*4));});});
 sf<0,MM>([&](auto mi){constexpr int t=decltype(mi)::value;sf<0,NI>([&](auto ii){constexpr int i=decltype(ii)::value;
  x[t][i]=make_uint2(0,0);if(t<m)x[t][i]=ldx(reinterpret_cast<const uint2*>(X+(size_t)t*8192+warp*KW+i*128+lane*4));});});
 asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory"); // pins all loads ahead of use; implicit 1-CTA cluster
 sf<0,(MM+TM-1)/TM>([&](auto bi){constexpr int b=decltype(bi)::value,TB=b*TM;
  using A=typename std::conditional<(DP!=0),double,float>::type;
  A a[R][TM];
  sf<0,R>([&](auto rr){constexpr int r=decltype(rr)::value;sf<0,TM>([&](auto tt){constexpr int t=decltype(tt)::value;a[r][t]=0;});});
  sf<0,NI>([&](auto ii){constexpr int i=decltype(ii)::value;
   sf<0,4>([&](auto qq){constexpr int q=decltype(qq)::value;
    sf<0,TM>([&](auto tt){constexpr int t=decltype(tt)::value;
     if constexpr(TB+t<MM){const uint2 v=x[TB+t][i];const uint32_t raw=(q<2)?v.x:v.y;
      const float xf=__uint_as_float((q&1)?(raw&0xffff0000u):(raw<<16));
      sf<0,R>([&](auto rr){constexpr int r=decltype(rr)::value;const float4 v=w[r][i];
       const float wf=q==0?v.x:q==1?v.y:q==2?v.z:v.w;
       if constexpr(DP==2)a[r][t]=__fma_rn(bitdouble(xf),bitdouble(wf),a[r][t]);
       else if constexpr(DP==1)a[r][t]=__fma_rn((double)xf,(double)wf,a[r][t]);
       else a[r][t]=__fmaf_rn(xf,wf,a[r][t]);
      });
     }
    });
   });
  });
  sf<0,R>([&](auto rr){constexpr int r=decltype(rr)::value;sf<0,TM>([&](auto tt){constexpr int t=decltype(tt)::value;
   if constexpr(TB+t<MM){double d=(double)a[r][t];
#pragma unroll
    for(int o=16;o>0;o>>=1)d=addd(d,shfl(d,o));
    if(lane==0)red[warp][r*MM+TB+t]=d;
   }
  });});
 });
 asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
 __syncthreads();
 for(int v=tid;v<R*MM;v+=NT){const int r=v/MM,t=v%MM;if(t<m){double d=red[0][v];
#pragma unroll
  for(int j=1;j<NW;j++)d=addd(d,red[j][v]);Y[(size_t)t*256+row0+r]=__double2float_rn(d);
 }}
}
template<int NT,int R,int MM,int TM,int DP>static int launch_t(int64_t w,int64_t x,int64_t y,int m,int64_t stream,int query){
 auto fn=exact_kernel<NT,R,MM,TM,DP>;
 if(query){cudaFuncAttributes a;cudaFuncGetAttributes(&a,fn);return a.numRegs*1000+(int)a.localSizeBytes;}
 fn<<<256/R,NT,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)y,m);
 return (int)cudaGetLastError();
}
#define EX_CASE(NT,R,MM,TM,DP) if(nt==NT&&r==R&&mm==MM&&tm==TM&&dp==DP)return launch_t<NT,R,MM,TM,DP>(w,x,y,m,stream,query);
int exact_launch(int64_t w,int64_t x,int64_t y,int m,int nt,int r,int mm,int tm,int dp,int64_t stream,int query){
 @@CASES@@
 return -99;
}
'''
import os
import torch
_efr__EXT = {}

def _efr_source(cases):
    s = _efr__STRICT_CUDA_SOURCE
    return s.replace('@@CASES@@', '\n'.join(('EX_CASE(%d,%d,%d,%d,%d)' % tuple(c) for c in cases)))

def _efr_build(cases):
    k = tuple(sorted(set(cases)))
    if k not in _efr__EXT:
        _efr__EXT[k] = _efr_hx_build('hsr_exact_fp32', _efr_source(k), [('exact_launch', 'LLLiiiiiiLi')], extra_cuda_cflags=['--ptxas-options=-v', '--ftz=false'])
    return _efr__EXT[k]

def _efr_prepare(weights, nts=(256, 512), r=2, force_dp=None, **kw):
    w = weights['router'] if isinstance(weights, dict) else weights
    assert w.dtype == torch.float32 and tuple(w.shape) == (256, 8192)
    w = w.contiguous()
    assert bool(torch.isfinite(w).all())
    cases = [(nt, r, mm, min(mm, 4), 1 if force_dp is None else int(force_dp)) for nt in nts for mm in (1, 2, 4, 8)]
    e = _efr_build(cases)
    st = {'w': w, 'e': e, 'nts': tuple(nts), 'r': r, 'dp': {}, 'info': {}}
    aw = w.abs()
    nz = aw[aw != 0]
    tiny = bool(nz.numel() and float(nz.min()) < 2.0 ** (-100))
    for nt in nts:
        nw = nt // 32
        ni = 8192 // nw // 128
        maxl1 = float(aw.view(256, nw, ni, 32, 4).sum((2, 4)).max())
        dp = 1 if force_dp is None else int(force_dp)
        st['dp'][nt] = dp
        st['info'][nt] = {'dp': dp, 'max_local_l1': maxl1, 'tiny_weight': tiny, 'attrs': {}}
        for mm in (1, 2, 4, 8):
            a = e.exact_launch(0, 0, 0, mm, nt, r, mm, min(mm, 4), dp, 0, 1)
            st['info'][nt]['attrs'][mm] = {'regs': a // 1000, 'local_bytes': a % 1000}
    return st

def _efr_run(x, st, nt=512, dp=None, out=None):
    m = x.shape[0]
    assert 1 <= m <= 8 and x.dtype == torch.bfloat16 and x.is_contiguous()
    mm = 1 << (m - 1).bit_length()
    r = st['r']
    d = st['dp'][nt] if dp is None else int(dp)
    if out is None:
        out = torch.empty(m, 256, dtype=torch.float32, device=x.device)
    rc = st['e'].exact_launch(st['w'].data_ptr(), x.data_ptr(), out.data_ptr(), m, nt, r, mm, min(mm, 4), d, torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f'exact router launch{rc},m{m},nt{nt},dp{d}')
    return out
_efr_UNIT_KW = {'nts': (512,), 'force_dp': 1}

def _efr_unit_prepare(weights, routes):
    st = _efr_prepare(weights, **_efr_UNIT_KW)
    st['routes'] = {}
    for ly, lo, hi, c in routes:
        if ly == 'router':
            for m in range(max(1, lo), min(8, hi) + 1):
                st['routes'][m] = int((c or {}).get('nt', 512))
    return st

def _efr_unit_run(data, st, cfg=None):
    x = data['x']
    m = x.shape[0]
    if data['config']['layer'] != 'router' or m not in st['routes']:
        return None
    return _efr_run(x, st, st['routes'][m])
import hashlib
import os
import tempfile
import time
from torch.utils.cpp_extension import load_inline
_efm__HX_CT = {'L': 'int64_t', 'i': 'int', 'd': 'double', 'f': 'float'}

def _efm__hx_binding(modname, funcs):
    out = ['#include <Python.h>', '#include <cstdint>']
    for fname, codes in funcs:
        out.append(f"int {fname}({', '.join((_efm__HX_CT[c] for c in codes))});")
    for fname, codes in funcs:
        decl = ' '.join((f'{_efm__HX_CT[c]} a{i};' for i, c in enumerate(codes)))
        refs = ', '.join((f'&a{i}' for i in range(len(codes))))
        call = ', '.join((f'a{i}' for i in range(len(codes))))
        out.append(f'''static PyObject* py_{fname}(PyObject*, PyObject* args) {{ {decl}\n  if (!PyArg_ParseTuple(args, "{codes}"{(', ' if codes else '')}{refs})) return NULL;\n  int r; Py_BEGIN_ALLOW_THREADS r = {fname}({call}); Py_END_ALLOW_THREADS\n  return PyLong_FromLong(r); }}''')
    out.append('static PyMethodDef hx_methods[] = {')
    out += [f'  {{"{f}", py_{f}, METH_VARARGS, ""}},' for f, _ in funcs]
    out.append('  {NULL, NULL, 0, NULL}};')
    out.append(f'static struct PyModuleDef hx_mod = {{PyModuleDef_HEAD_INIT, "{modname}", NULL, -1, hx_methods}};')
    out.append(f'PyMODINIT_FUNC PyInit_{modname}(void) {{ return PyModule_Create(&hx_mod); }}')
    return '\n'.join(out)

def _efm_hx_build(name_prefix, cuda_src, funcs, arch=None, extra_cuda_cflags=(), verbose=False, std='c++17'):
    if arch is None:
        cc = torch.cuda.get_device_capability()
        arch = f'sm_{cc[0]}{cc[1]}a' if cc[0] >= 9 else f'sm_{cc[0]}{cc[1]}'
    num = arch[3:]
    flags = ['-O3', f'-std={std}', f'-gencode=arch=compute_{num},code={arch}', '-diag-suppress=177,550']
    flags += list(extra_cuda_cflags)
    h = hashlib.md5((cuda_src + repr(funcs) + repr(flags)).encode()).hexdigest()[:10]
    name = f'{name_prefix}_{h}'
    kw = dict(name=name, cpp_sources=_efm__hx_binding(name, funcs), cuda_sources=cuda_src, functions=None, extra_cuda_cflags=flags, extra_cflags=['-O1'], no_implicit_headers=True, verbose=verbose)
    t0 = time.time()
    try:
        mod = load_inline(**kw)
    except (PermissionError, OSError):
        kw['build_directory'] = tempfile.mkdtemp(prefix='hx_')
        mod = load_inline(**kw)
    dt = time.time() - t0
    print(f'[hx_build] {name} {arch} build+load {dt:.1f} s', flush=True)
    return mod
_efm__CUDA_SOURCE = '''// efm (item31-hs-integ): strict router m1..8, split-K over a 4-CTA cluster. ORIGINAL FP32 W bits, BF16 X exact, FP64 FMA local dot,
// fixed-order FP64 reduction: in-warp butterfly reduce-scatter -> warps 0..NW-1 (smem) -> cluster ranks 0..S-1 (DSMEM
// to rank 0) -> one RN to FP32. No codec, no float atomics, no FTZ (DFMA has none; --ftz=false for FP32).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV float4 ldw(const float4* p) {float4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3},[%4];":"=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w):"l"(p));return v;}
DEV uint2 ldx(const uint2* p) {uint2 v;asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}
DEV double addd(double a,double b){double d;asm("add.rn.f64 %0,%1,%2;":"=d"(d):"d"(a),"d"(b));return d;}
DEV double shfl(double d,int o){return __shfl_xor_sync(0xffffffffu,d,o);}
DEV uint32_t cl_rank(){uint32_t r;asm volatile("mov.u32 %0, %%cluster_ctarank;":"=r"(r));return r;}
DEV uint32_t mapa0(const void* p){uint32_t s=(uint32_t)__cvta_generic_to_shared(p),d;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(d):"r"(s),"r"(0));return d;}
DEV void st_cl_f64(uint32_t a,double v){asm volatile("st.shared::cluster.f64 [%0], %1;"::"r"(a),"d"(v):"memory");}
template<int I>struct Ix{static constexpr int value=I;};
template<int I,int N,class F>DEV void sf(const F& f){if constexpr(I<N){f(Ix<I>{});sf<I+1,N>(f);}}

// efm: same split-K cluster, but the FP64 dot runs on the FP64 tensor core: mma.m8n8k4.f64 (A = 8 W rows x 4 k,
// B = 4 k x 8 tokens). Lane (g = lane>>2, j = lane&3) loads W[row0+g][k0+4j..+3] and X[g][k0+4j..+3]; mma q (0..3) uses
// element q of both -> the mma\'s k index j maps to k0+4j+q for A and B alike (a fixed permutation of the dot\'s terms).
// Products x*w are exact in FP64; additions are FP64. Four independent accumulators (one per q) + fixed-order combine.
DEV void dmma(double& d0,double& d1,double a,double b){
 asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};":"+d"(d0),"+d"(d1):"d"(a),"d"(b));}
template<int NT,int S>
__global__ void __cluster_dims__(S,1,1) __launch_bounds__(NT,1) efm_kernel(const float* __restrict__ W,const __nv_bfloat16* __restrict__ X,float* __restrict__ Y,int m) {
 constexpr int NW=NT/32,KS=8192/S,KW=KS/NW,NC=KW/16;
 static_assert(KW%16==0&&NC>=1,"tile");
 const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,j=lane&3;
 const int ks=(int)cl_rank(),row0=(blockIdx.x/S)*8;
 const int kb=ks*KS+warp*KW+4*j;
 __shared__ double red[NW][64];
 __shared__ double part[S][64];
 float4 w[NC];uint2 x[NC];
 const float* wp=W+(size_t)(row0+g)*8192+kb;
 const __nv_bfloat16* xp=X+(size_t)g*8192+kb;
 sf<0,NC>([&](auto cc){constexpr int c=decltype(cc)::value;w[c]=ldw(reinterpret_cast<const float4*>(wp+c*16));});
 sf<0,NC>([&](auto cc){constexpr int c=decltype(cc)::value;x[c]=make_uint2(0,0);if(g<m)x[c]=ldx(reinterpret_cast<const uint2*>(xp+c*16));});
 asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
 double acc[4][2];
 sf<0,4>([&](auto qq){constexpr int q=decltype(qq)::value;acc[q][0]=0.0;acc[q][1]=0.0;});
 sf<0,NC>([&](auto cc){constexpr int c=decltype(cc)::value;
  sf<0,4>([&](auto qq){constexpr int q=decltype(qq)::value;
   const float4 v=w[c];const double a=(double)(q==0?v.x:q==1?v.y:q==2?v.z:v.w);
   const uint32_t raw=(q<2)?x[c].x:x[c].y;
   const double b=(double)__uint_as_float((q&1)?(raw&0xffff0000u):(raw<<16));
   dmma(acc[q][0],acc[q][1],a,b);
  });
 });
 const double s0=addd(addd(acc[0][0],acc[1][0]),addd(acc[2][0],acc[3][0]));
 const double s1=addd(addd(acc[0][1],acc[1][1]),addd(acc[2][1],acc[3][1]));
 red[warp][g*8+2*j]=s0;red[warp][g*8+2*j+1]=s1;   // row g, tokens 2j, 2j+1
 __syncthreads();
 asm volatile("barrier.cluster.wait.aligned;":::"memory");
 for(int v=tid;v<64;v+=NT){double d=red[0][v];
#pragma unroll
  for(int q=1;q<NW;q++)d=addd(d,red[q][v]);
  st_cl_f64(mapa0(&part[ks][v]),d);
 }
 asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;":::"memory");
 if(ks==0){
  for(int v=tid;v<64;v+=NT){const int r=v>>3,t=v&7;if(t<m){double d=part[0][v];
#pragma unroll
   for(int c=1;c<S;c++)d=addd(d,part[c][v]);
   Y[(size_t)t*256+row0+r]=__double2float_rn(d);}}
 }
}
template<int NT,int S>static int launch_m(int64_t w,int64_t x,int64_t y,int m,int64_t stream,int query){
 auto fn=efm_kernel<NT,S>;
 if(query){cudaFuncAttributes a;cudaFuncGetAttributes(&a,fn);return a.numRegs*1000+(int)a.localSizeBytes;}
 fn<<<32*S,NT,0,(cudaStream_t)stream>>>((const float*)w,(const __nv_bfloat16*)x,(float*)y,m);
 return (int)cudaGetLastError();
}
#define EM_CASE(NT,S) if(nt==NT&&r==0&&s==S)return launch_m<NT,S>(w,x,y,m,stream,query);
int efk_launch(int64_t w,int64_t x,int64_t y,int m,int nt,int r,int s,int mm,int tm,int64_t stream,int query){
 @@CASES@@
 return -99;
}
'''
_efm__EXT = {}
def _efm_build(cases):
    k = tuple(sorted(set(tuple(c) for c in cases)))
    if k not in _efm__EXT:
        src = _efm__CUDA_SOURCE.replace('@@CASES@@', '\n '.join('EM_CASE(%d,%d)' % c for c in k))
        _efm__EXT[k] = _efm_hx_build('efm_router', src, [('efk_launch', 'LLLiiiiiiLi')], extra_cuda_cflags=['--ftz=false'])
    return _efm__EXT[k]
def _efm_run(x, st, nt, s):
    m = x.shape[0]
    out = torch.empty(m, 256, dtype=torch.float32, device=x.device)
    rc = st['e'].efk_launch(st['w'].data_ptr(), x.data_ptr(), out.data_ptr(), m, nt, 0, s, 0, 0, torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f'efm launch rc={rc} m={m} nt={nt} s={s}')
    return out
def _efm_unit_prepare(weights, routes):
    w = weights['router']
    assert w.dtype == torch.float32 and tuple(w.shape) == (256, 8192) and bool(torch.isfinite(w).all())
    w = w.contiguous()
    st = {'w': w, 'routes': {}}
    cases = set()
    for ly, lo, hi, c in routes:
        if ly == 'router':
            for m in range(max(1, lo), min(8, hi) + 1):
                st['routes'][m] = (int(c.get('nt', 512)), int(c.get('s', 4)))
                cases.add(st['routes'][m])
    st['e'] = _efm_build(sorted(cases))
    # self-check per routed m: FP64 reference, deterministic, finite (the _pg_ guard re-checks one-hot rows)
    g = torch.Generator(device=w.device).manual_seed(4711)
    for m, (nt, s) in sorted(st['routes'].items()):
        x = torch.randn(m, 8192, generator=g, device=w.device).to(torch.bfloat16)
        y0 = _efm_run(x, st, nt, s); y1 = _efm_run(x, st, nt, s)
        ref = x.double() @ w.double().t()
        err = float((y0.double() - ref).norm() / ref.norm())
        rn = float((ref.float().double() - ref).norm() / ref.norm().clamp_min(1e-300))  # error of RN_fp32(exact): subnormal W/outputs
        if not (torch.equal(y0.view(torch.int32), y1.view(torch.int32)) and bool(torch.isfinite(y0).all()) and err <= max(1e-7, 1.5 * rn)):
            raise RuntimeError(f'efm self-check failed m={m} err={err}')
    torch.cuda.synchronize()
    return st
def _efm_unit_run(data, st, cfg=None):
    x = data['x']
    m = x.shape[0]
    if data['config']['layer'] != 'router' or m not in st['routes'] or x.shape[1] != 8192:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    return _efm_run(x, st, *st['routes'][m])

# ---- C17 unit _rt1_ (item31-hs-rtr1): strict exact-FP32 router m1-2.  W = losslessly bit-permuted FP32 words
#   S = sign | (b&7)<<28 | (b>>3)&0x0FFFFFFF (restored bit-exact by _rt1_unpermute, asserted at prepare); kernel builds the FP64
#   operand w*2^-896 with 2 int ops (no cvt), x -> x*2^127 exactly; every product exact in FP64 ([2^-1051, 2^-513]); FP64 FMA,
#   one sequential k-order chain per thread, fixed-order warp/CTA reduce; *2^769 (exact) then one RN to FP32.  No float atomics,
#   no FTZ, no skipped work.  Falls back to _efr_ (same routes) if anything fails at prepare (non-finite W, build, self-check).
_rt1__SRC = '''
#include <cuda_runtime.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint4 ldw(const uint32_t* p){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));return v;}
DEV uint4 ldw_ef(const uint32_t* p,uint64_t pol){uint4 v;asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3},[%4],%5;":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p),"l"(pol));return v;}
DEV uint2 ldx(const uint32_t* p){uint2 v;asm volatile("ld.global.nc.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"l"(p));return v;}
DEV double f64add(double a,double b){double d;asm("add.rn.f64 %0,%1,%2;":"=d"(d):"d"(a),"d"(b));return d;}
DEV double f64mul(double a,double b){double d;asm("mul.rn.f64 %0,%1,%2;":"=d"(d):"d"(a),"d"(b));return d;}
DEV double f64fma(double a,double b,double c){double d;asm("fma.rn.f64 %0,%1,%2,%3;":"=d"(d):"d"(a),"d"(b),"d"(c));return d;}
DEV double cvtd(float f){double d;asm("cvt.f64.f32 %0,%1;":"=d"(d):"f"(f));return d;}
DEV double shfl(double d,int o){return __shfl_xor_sync(0xffffffffu,d,o);}
// MODE 0: W = plain FP32 bits, x and w by cvt.f64.f32 (F2F) -> exact values (reference arm, efr-like math).
// MODE 1: W = permuted word S = sign | low3<<28 | (b>>3)&0x0FFFFFFF ; w*2^-896 = hilo(S&0x8FFFFFFF, (S&0x70000000)<<1)
//         x (BF16 bits f in FP32 position): x*2^-896 = hilo(sign|(f>>3)&0x0FFFFFFF, 0), times 2^1023 -> x*2^127
//         product = x*w*2^-769 in [2^-1051, 2^-513] (exact); result * 2^512 * 2^257 then RN to FP32.
// MODE 2: W permuted (int decode), x by F2F then * 2^127.
template<int MODE> DEV double wdec(uint32_t s){
  if constexpr(MODE==0) return cvtd(__uint_as_float(s));
  else return __hiloint2double((int)(s&0x8FFFFFFFu),(int)((s&0x70000000u)<<1));
}
template<int MODE> DEV double xdec(uint32_t f){
  if constexpr(MODE==0) return cvtd(__uint_as_float(f));
  else if constexpr(MODE==2) return f64mul(cvtd(__uint_as_float(f)),0x1p127);
  else if constexpr(MODE==4) return f64mul(cvtd(__uint_as_float(f)),0x1p127);  // (low halves; high halves use xhi4)
  else return f64mul(__hiloint2double((int)((f&0x80000000u)|((f>>3)&0x0FFFFFFFu)),0),0x1p1023);
}
// high BF16 of a packed pair v -> x*2^127 with 2 int ops (arith shift keeps the sign at bit 31, mask clears 30..28 + low garbage)
DEV double xhi4(uint32_t v){return f64mul(__hiloint2double((int)(((int)v>>3)&(int)0x8FFFE000u),0),0x1p1023);}
template<int MODE> DEV float fin(double s){
  if constexpr(MODE==0) return __double2float_rn(s);
  else return __double2float_rn(f64mul(f64mul(s,0x1p512),0x1p257));
}
DEV uint32_t qsel(const uint4& v,int q){return q==0?v.x:q==1?v.y:q==2?v.z:v.w;}

// CL = CTAs per row group splitting K (1 or 2, cluster DSMEM push).  EF = L2 evict_first on W loads.
template<int NT,int R,int MM,int CL,int MODE,int EF,int TR>
DEV void body(const uint32_t* __restrict__ W,const uint32_t* __restrict__ X,float* __restrict__ Y,int m){
  constexpr int NW=NT/32,KC=8192/CL,NV=KC/(4*NT),NA=1;  // NA=1: one sequential k-order FMA chain per (row,token) per thread (adjacent exact cancellation stays exact, like _efr_)
  static_assert(NV*4*NT==KC,"tiling");
  __shared__ double red[NW][R*MM];
  __shared__ double rem[R*MM];
  const int tid=threadIdx.x,lane=tid&31,warp=tid>>5;
  const int rank=(CL==2)?(blockIdx.x&1):0;
  const int row0=(blockIdx.x/CL)*R;
  const int k0=rank*KC+tid*4;
  uint4 w[R][NV];uint2 x[MM][NV];
  uint64_t pol=0;
  if constexpr(EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pol));
#pragma unroll
  for(int r=0;r<R;r++){
#pragma unroll
    for(int i=0;i<NV;i++){const uint32_t* p=W+(size_t)(row0+r)*8192+k0+i*NT*4; w[r][i]=EF?ldw_ef(p,pol):ldw(p);}}
#pragma unroll
  for(int t=0;t<MM;t++){
#pragma unroll
    for(int i=0;i<NV;i++){x[t][i]=make_uint2(0,0);if(t<m)x[t][i]=ldx(X+((size_t)t*8192+k0+i*NT*4)/2);}}
  if constexpr(CL==1) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  else if(rank==0) asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
  double a[R][MM][NA];
#pragma unroll
  for(int r=0;r<R;r++)
#pragma unroll
    for(int t=0;t<MM;t++)
#pragma unroll
      for(int j=0;j<NA;j++)a[r][t][j]=0.0;
#pragma unroll
  for(int i=0;i<NV;i++){
#pragma unroll
    for(int t=0;t<MM;t++){
      double xd[4];
      xd[0]=xdec<MODE>(x[t][i].x<<16);xd[2]=xdec<MODE>(x[t][i].y<<16);
      if constexpr(MODE==4){xd[1]=xhi4(x[t][i].x);xd[3]=xhi4(x[t][i].y);}
      else{xd[1]=xdec<MODE>(x[t][i].x&0xffff0000u);xd[3]=xdec<MODE>(x[t][i].y&0xffff0000u);}
#pragma unroll
      for(int r=0;r<R;r++){
#pragma unroll
        for(int q=0;q<4;q++){a[r][t][q%NA]=f64fma(wdec<MODE>(qsel(w[r][i],q)),xd[q],a[r][t][q%NA]);}
      }
    }
  }
#pragma unroll
  for(int r=0;r<R;r++)
#pragma unroll
    for(int t=0;t<MM;t++){
      double d=a[r][t][0];
#pragma unroll
      for(int j=1;j<NA;j++)d=f64add(d,a[r][t][j]);
#pragma unroll
      for(int o=16;o>0;o>>=1)d=f64add(d,shfl(d,o));
      if(lane==0)red[warp][r*MM+t]=d;
    }
  if constexpr(CL==1) asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
  __syncthreads();
  if constexpr(CL==1&&TR==1){
    // fixed-order xor-tree over the NW warp partials inside warp 0 (NW is a power of two <= 32: no padding)
    if(warp==0){
#pragma unroll
      for(int v=0;v<R*MM;v++){double s=lane<NW?red[lane][v]:0.0;
#pragma unroll
        for(int o=NW/2;o>0;o>>=1)s=f64add(s,shfl(s,o));
        const int r=v/MM,t=v%MM;if(lane==0&&t<m)Y[(size_t)t*256+row0+r]=fin<MODE>(s);}
    }
  }else if constexpr(CL==1){
    for(int v=tid;v<R*MM;v+=NT){const int r=v/MM,t=v%MM;if(t<m){double s=red[0][v];
#pragma unroll
      for(int j=1;j<NW;j++)s=f64add(s,red[j][v]);
      Y[(size_t)t*256+row0+r]=fin<MODE>(s);}}
  }else{
    if(rank==1){
      for(int v=tid;v<R*MM;v+=NT){double s=red[0][v];
#pragma unroll
        for(int j=1;j<NW;j++)s=f64add(s,red[j][v]);
        uint32_t la=(uint32_t)__cvta_generic_to_shared(&rem[v]),ra;
        asm volatile("mapa.shared::cluster.u32 %0,%1,0;":"=r"(ra):"r"(la));
        asm volatile("st.shared::cluster.f64 [%0],%1;"::"r"(ra),"d"(s):"memory");}
      __syncwarp();
      asm volatile("barrier.cluster.arrive.release.aligned;":::"memory");
      asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
    }else{
      for(int v=tid;v<R*MM;v+=NT){double s=red[0][v];
#pragma unroll
        for(int j=1;j<NW;j++)s=f64add(s,red[j][v]);
        red[0][v]=s;}
      asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
      for(int v=tid;v<R*MM;v+=NT){const int r=v/MM,t=v%MM;if(t<m){
        Y[(size_t)t*256+row0+r]=fin<MODE>(f64add(red[0][v],rem[v]));}}
    }
  }
}
template<int NT,int R,int MM,int MODE,int EF,int TR>
__global__ void __launch_bounds__(NT) k1(const uint32_t* W,const uint32_t* X,float* Y,int m){body<NT,R,MM,1,MODE,EF,TR>(W,X,Y,m);}
template<int NT,int R,int MM,int MODE,int EF,int TR>
__global__ void __cluster_dims__(2,1,1) __launch_bounds__(NT) k2(const uint32_t* W,const uint32_t* X,float* Y,int m){body<NT,R,MM,2,MODE,EF,TR>(W,X,Y,m);}

template<int NT,int R,int MM,int CL,int MODE,int EF,int TR>
static int launch_t(int64_t w,int64_t x,int64_t y,int m,int64_t stream,int query){
  void (*fn)(const uint32_t*,const uint32_t*,float*,int);
  if constexpr(CL==1) fn=k1<NT,R,MM,MODE,EF,TR>; else fn=k2<NT,R,MM,MODE,EF,TR>;
  if(query){cudaFuncAttributes a;cudaFuncGetAttributes(&a,fn);return a.numRegs*1000+(int)a.localSizeBytes;}
  fn<<<256/R*CL,NT,0,(cudaStream_t)stream>>>((const uint32_t*)w,(const uint32_t*)x,(float*)y,m);
  return (int)cudaGetLastError();
}
#define RC(NT,R,MM,CL,MODE,EF,TR) if(nt==NT&&r==R&&mm==MM&&cl==CL&&mode==MODE&&ef==EF&&tr==TR)return launch_t<NT,R,MM,CL,MODE,EF,TR>(w,x,y,m,stream,query);
int rtr1_launch(int64_t w,int64_t x,int64_t y,int m,int nt,int r,int mm,int cl,int mode,int ef,int tr,int64_t stream,int query){
RC(512,2,2,1,2,0,0)
RC(1024,1,1,1,4,0,1)
  return -99;
}
'''
_rt1__EXT = {}
def _rt1_build():
    if 'e' not in _rt1__EXT:
        _rt1__EXT['e'] = _efr_hx_build('rt1_exact', _rt1__SRC, [('rtr1_launch', 'LLLiiiiiiiiLi')], extra_cuda_cflags=['--ftz=false'])
    return _rt1__EXT['e']
def _rt1_permute(w):
    b = w.contiguous().view(torch.int32)
    return ((b & -2 ** 31) | ((b & 7) << 28) | ((b >> 3) & 0x0FFFFFFF)).contiguous()
def _rt1_unpermute(s):
    return ((s & -2 ** 31) | ((s & 0x0FFFFFFF) << 3) | ((s >> 28) & 7)).view(torch.float32)
@triton.jit
def _rt1t_kernel(W, X, Y, m, BN: tl.constexpr, MB: tl.constexpr, K: tl.constexpr, EF: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    ks = tl.arange(0, K)
    if EF:
        s = tl.load(W + rows[:, None] * K + ks[None, :], eviction_policy='evict_first')
    else:
        s = tl.load(W + rows[:, None] * K + ks[None, :])
    hi = (s & -1879048193).to(tl.uint32, bitcast=True)
    lo = ((s & 0x70000000) << 1).to(tl.uint32, bitcast=True)
    wd = ((hi.to(tl.uint64) << 32) | lo.to(tl.uint64)).to(tl.float64, bitcast=True)
    for t in tl.static_range(MB):
        if t < m:
            xv = tl.load(X + t * K + ks).to(tl.float32).to(tl.float64) * tl.full([K], 1.7014118346046923e+38, tl.float64)
            acc = tl.sum(wd * xv[None, :], axis=1)
            r = (acc * tl.full([BN], 1.3407807929942597e+154, tl.float64)) * tl.full([BN], 2.3158417847463240e+77, tl.float64)
            tl.store(Y + t * 256 + rows, r.to(tl.float32))
def _rt1_launch(x, st, c, out):
    m = x.shape[0]
    if c[0] == 't':
        _rt1t_kernel[(256 // c[1],)](st['wp'], x, out, m, BN=c[1], MB=m, K=8192, EF=bool(c[3]), num_warps=c[2])
        return
    rc = st['e'].rtr1_launch(st['wp'].data_ptr(), x.data_ptr(), out.data_ptr(), m, *c, torch.cuda.current_stream().cuda_stream, 0)
    if rc:
        raise RuntimeError(f'rt1 launch {rc} m{m} {c}')
def _rt1_unit_prepare(weights, routes):
    w = weights['router']
    rm = {}
    for ly, lo, hi, c in routes:
        if ly == 'router':
            for m in range(max(1, lo), min(2, hi) + 1):
                rm[m] = tuple((c or {})['c'][str(m)] if isinstance((c or {}).get('c'), dict) else c['c'])
    try:
        assert w.dtype == torch.float32 and tuple(w.shape) == (256, 8192) and w.is_contiguous()
        assert bool(torch.isfinite(w).all())
        wp = _rt1_permute(w)
        assert torch.equal(_rt1_unpermute(wp).view(torch.int32), w.view(torch.int32))
        st = {'wp': wp, 'routes': rm, 'mode': 'rt1'}
        if any(c[0] != 't' for c in rm.values()):
            st['e'] = _rt1_build()
        g = torch.Generator(device=w.device).manual_seed(4242)
        wd = w.double()
        for m, c in rm.items():
            for it in range(2):
                x = torch.randn(m, 8192, generator=g, device=w.device).to(torch.bfloat16)
                if it:
                    x[:, ::7] = 0
                y = torch.empty(m, 256, dtype=torch.float32, device=w.device)
                _rt1_launch(x, st, c, y)
                ref = (x.double() @ wd.t())
                ok = float((y.view(torch.int32) == ref.float().view(torch.int32)).float().mean()) >= 0.99 and \
                    bool(((y.double() - ref).abs() <= ref.abs() * 2.0 ** -23 + 2.0 ** -149).all())
                if not ok:
                    raise RuntimeError(f'rt1 self-check m{m}')
        return st
    except Exception as e:
        st = _efr_unit_prepare(weights, [(ly, lo, hi, {'nt': 512}) for ly, lo, hi, c in routes])
        st['mode'] = 'efr'
        st['rt1_error'] = f'{type(e).__name__}: {e}'[:300]
        return st
def _rt1_unit_run(data, st, cfg=None):
    if st.get('mode') != 'rt1':
        return _efr_unit_run(data, st, cfg)
    x = data['x']
    m = x.shape[0]
    if data['config']['layer'] != 'router' or m not in st['routes'] or x.shape[1] != 8192:
        return None
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty(m, 256, dtype=torch.float32, device=x.device)
    _rt1_launch(x, st, st['routes'][m], out)
    return out
_C17_ROUTES = [('_rt1_', 'router', 2, 2, {'c': {'2': [512, 2, 2, 1, 2, 0, 0]}}), ('_efm_', 'router', 3, 3, {'nt': 256, 's': 8})]
_C17_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
_C17_PREP = {'_rt1_': _rt1_unit_prepare, '_efm_': _efm_unit_prepare}
_C17_RUN = {'_rt1_': _rt1_unit_run, '_efm_': _efm_unit_run}
def _c17_route(layer, m):
 for pre, ly, lo, hi, cfg in _C17_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _C17_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _C17_PREP.items():
  try:
   st["units"][pre] = prep(weights, [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _C17_ROUTES if p == pre])
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 return st
def kernel_fn(data, state):
 r = _c17_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _C17_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _C17_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _c17_route(layer, m)
 return ("C17:" + r[0]) if r is not None else str(_C17_BASE_ROUTE(layer, m))
def gemm(state, layer, x, n=None):
 if "units" not in state or "base" not in state:
  return _C17_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _C17_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
# ---- unit _dsg_ (proj-int harvest 2026-10-31, from the decode layer champion i14e, verbatim t8sg S12 GEMV renamed _t8sg_ -> _dsg_;
#   credit layer squad / proj-leap): lossless 12-bit W (fixed exponent window 108..123, per-thread XOR escape list <= 4, exact
#   original bits patched into the A registers before mma.sync), WK K-warps summed in fixed order (deterministic), M <= 32 (NT 1/2/4).
#   Standalone A/B (proj-int/ws/t_sw6_sweep.py, graph incl. 3.4 us): qkv m8 r1w1k8x2 11.36 vs C6 _wsu_ 12.19 us (x0.932).
def _dsg__bits(w):
 return w.contiguous().view(torch.int16).to(torch.int32)&65535
def _dsg__i32(t):
 t=t.to(torch.int64);t=torch.where(t>=2**31,t-2**32,t);return t.to(torch.int32).contiguous()
def _dsg__reord(a,NRB,C):
 return a.reshape(NRB,2,8,C,4,2,4,2).permute(0,3,2,4,6,5,1,7).reshape(NRB,C,32,4,8)
def _dsg_pack12(w):
 N,K=w.shape;assert w.dtype==torch.bfloat16 and N%16==0 and(K%64==0);NRB,C=(N//16,K//64);b=_dsg__bits(w);s=b>>15&1;e=b>>7&255;m=b&127;c=e-108;ok=(c>=0)&(c<=15);c=torch.where(ok,c,torch.zeros_like(c));s=torch.where(ok,s,torch.zeros_like(s));m=torch.where(ok,m,torch.zeros_like(m));low=_dsg__reord((c&1)<<7|m,NRB,C);ci=_dsg__reord(c>>1,NRB,C);s=_dsg__reord(s,NRB,C);del b,e,m,c;la=low[...,0]|low[...,1]<<8|low[...,2]<<16|low[...,3]<<24;lb=low[...,4]|low[...,5]<<8|low[...,6]<<16|low[...,7]<<24;pb=[s[...,i]<<7|ci[...,i]|s[...,4+i]<<3|ci[...,4+(i+1)%4]<<4 for i in range(4)];p=pb[0]|pb[1]<<8|pb[2]<<16|pb[3]<<24;rows,cols=torch.nonzero(~ok,as_tuple=True);return{'q':_dsg__i32(torch.stack([la,lb,p],dim=2)),'esc_r':rows,'esc_c':cols}
def _dsg_stream_pack(q,n_rows,GX,WK,WR,R,KU):
 return q[:n_rows//16].reshape(GX,WR,R,1,WK,KU,384).permute(5,3,0,4,1,2,6).contiguous().view(-1)
def _dsg_patch_table(enc,w,n,GX,WK,WR,R,KU,E=4):
 r,c=(enc['esc_r'],enc['esc_c']);sel=r<n;r,c=(r[sel],c[sel]);G=GX*WK*WR;dev=w.device;ev=torch.full((G*R*32*E,),-1,dtype=torch.int64,device=dev)
 if r.numel()==0:return _dsg__i32(ev)
 xor=(w[r,c].view(torch.int16).to(torch.int32)&65535^13824).to(torch.int64);rb,h,g=(r//16,r%16//8,r%8);ch,t,q,s,e=(c//64,c%64//16,c%16//8,c%8//2,c%2);reg=(q*2+h)*4+s;rr=rb//R;wk,u=(ch//KU,ch%KU);assert KU<=62;lst=(((rr//WR*WK+wk)*WR+rr%WR)*R+rb%R)*32+g*4+t;order=torch.argsort(lst*64+u);lst,u,reg,e,xor=(lst[order],u[order],reg[order],e[order],xor[order]);cnt=torch.bincount(lst,minlength=G*R*32);assert int(cnt.max())<=E,'t8sg: escape list overflow';pos=torch.arange(lst.numel(),device=dev)-(torch.cumsum(cnt,0)-cnt)[lst];ev[lst*E+pos]=u<<26|reg<<22|e<<21|xor;return _dsg__i32(ev)
@gluon.jit
def _dsg__prmt(a,b,SEL:gl.constexpr):
 if SEL==20800:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x5140;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 else:r=gl.inline_asm_elementwise('prmt.b32 $0, $1, $2, 0x7362;','=r,r,r',[a,b],dtype=gl.uint32,is_pure=True,pack=1)
 return r
_dsg__MMA='mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ';_dsg__ASM_MAIN=gl.constexpr('{ .reg .f32 t<4>;\n'+_dsg__MMA+'{t0,t1,t2,t3}, {$4,$8,$12,$16}, {$20,$24}, {$28,$29,$30,$31};\n'+_dsg__MMA+'{t0,t1,t2,t3}, {$5,$9,$13,$17}, {$21,$25}, {t0,t1,t2,t3};\n'+_dsg__MMA+'{t0,t1,t2,t3}, {$6,$10,$14,$18}, {$22,$26}, {t0,t1,t2,t3};\n'+_dsg__MMA+'{t0,t1,t2,t3}, {$7,$11,$15,$19}, {$23,$27}, {t0,t1,t2,t3};\n'+'mov.b32 $0, t0; mov.b32 $1, t1; mov.b32 $2, t2; mov.b32 $3, t3; }');_dsg__CON_MAIN=gl.constexpr('=f,=f,=f,=f,'+','.join(['r']*24)+',f,f,f,f');_dsg__LDNC=gl.constexpr('ld.global.nc.v4.b32 {$0,$1,$2,$3}, [$4];');_dsg__CON_LD=gl.constexpr('=r,=r,=r,=r,l,l,l,l')
@gluon.jit
def _dsg__ix4(n:gl.constexpr,d:gl.constexpr,S:gl.constexpr):
 v=gl.arange(0,n,layout=S)
 if d!=0:v=gl.expand_dims(v,0)
 if d!=1:v=gl.expand_dims(v,1)
 if d!=2:v=gl.expand_dims(v,2)
 if d!=3:v=gl.expand_dims(v,3)
 return v
@gluon.jit
def _dsg__ldx2(x_ptr,xoff,XLD:gl.constexpr):
 if XLD==1:p0=x_ptr+xoff;xa=gl.inline_asm_elementwise(_dsg__LDNC,_dsg__CON_LD,[p0],dtype=gl.int32,is_pure=True,pack=4);xb=gl.inline_asm_elementwise(_dsg__LDNC,_dsg__CON_LD,[p0+4],dtype=gl.int32,is_pure=True,pack=4)
 else:xa=gl.load(x_ptr+xoff);xb=gl.load(x_ptr+xoff+4)
 return(xa,xb)
_dsg__PATCH=gl.constexpr('{ .reg .pred p, q; .reg .b32 sq, ix, xr, sh;\n'+''.join((f'mov.b32 ${i}, ${i + 20};\n'for i in range(20)))+'SGPL:\n shr.u32 sq, $16, 26;\n setp.ne.u32 p, sq, $40;\n @p bra SGPD;\n shr.u32 ix, $16, 22; and.b32 ix, ix, 15;\n shr.u32 sh, $16, 17; and.b32 sh, sh, 16;\n and.b32 xr, $16, 0xFFFF; shl.b32 xr, xr, sh;\n'+''.join((f' setp.eq.u32 q, ix, {r}; @q xor.b32 ${r}, ${r}, xr;\n'for r in range(16)))+' mov.b32 $16, $17; mov.b32 $17, $18; mov.b32 $18, $19; mov.b32 $19, 0xFFFFFFFF;\n bra SGPL;\nSGPD:\n}');_dsg__CON_PATCH=gl.constexpr(','.join(['=r']*20)+','+','.join(['r']*24))
@gluon.jit
def _dsg__dec(la,lb,p):
 la=la.to(gl.uint32,bitcast=True);lb=lb.to(gl.uint32,bitcast=True);p=p.to(gl.uint32,bitcast=True);ha=(p&2273806215)+909522486;rot=p<<4|p>>28;hb=(rot&2273806215)+909522486;return(_dsg__prmt(la,ha,20800),_dsg__prmt(la,ha,29538),_dsg__prmt(lb,hb,20800),_dsg__prmt(lb,hb,29538))
@gluon.jit
def _dsg__step(saddr,dz):
 wt=gl.inline_asm_elementwise('cp.async.wait_group 1;\n\tmov.u32 $0, 0;','=r,r',[dz],dtype=gl.int32,is_pure=False,pack=1);la,lb,p=gl.inline_asm_elementwise('{ .reg .b32 a;\n add.u32 a, $12, $16;\n ld.shared.v4.b32 {$0,$1,$2,$3}, [a];\n ld.shared.v4.b32 {$4,$5,$6,$7}, [a+512];\n ld.shared.v4.b32 {$8,$9,$10,$11}, [a+1024]; }',','.join(['=r']*12)+','+','.join(['r']*8),[saddr,wt],dtype=(gl.int32,gl.int32,gl.int32),is_pure=False,pack=4);d0,d1,d2,d3=_dsg__dec(la,lb,p);return(d0,d1,d2,d3,(d0^d3).to(gl.int32,bitcast=True))
@gluon.jit
def _dsg__fma(d0,d1,d2,d3,ev,xa,xb,acc,u):
 d0,d1,d2,d3,ev=gl.inline_asm_elementwise(_dsg__PATCH,_dsg__CON_PATCH,[d0,d1,d2,d3,ev,u],dtype=(gl.uint32,gl.uint32,gl.uint32,gl.uint32,gl.uint32),is_pure=True,pack=4);acc=gl.inline_asm_elementwise(_dsg__ASM_MAIN,_dsg__CON_MAIN,[gl.expand_dims(d0,2),gl.expand_dims(d1,2),gl.expand_dims(d2,2),gl.expand_dims(d3,2),gl.expand_dims(xa.to(gl.uint32,bitcast=True),3),gl.expand_dims(xb.to(gl.uint32,bitcast=True),3),acc],dtype=gl.float32,is_pure=True,pack=4);return(acc,ev)
@gluon.jit
def _dsg__cpa3(dst,src,dep):
 return gl.inline_asm_elementwise('{ .reg .b32 d;\n and.b32 d, $12, 0;\n add.u32 d, d, $4;\n cp.async.cg.shared.global [d], [$8], 16;\n cp.async.cg.shared.global [d+512], [$8+512], 16;\n cp.async.cg.shared.global [d+1024], [$8+1024], 16;\n cp.async.commit_group;\n mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0; }','=r,=r,=r,=r,r,r,r,r,l,l,l,l,r,r,r,r',[dst,src,dep],dtype=gl.int32,is_pure=False,pack=4)
@gluon.jit
def _dsg__sc_C2_X2(x_ptr, wq_ptr, ev_ptr, out_ptr, scale, M, N, KW, SSTR, WK: gl.constexpr, WR: gl.constexpr, NT: gl.constexpr, R: gl.constexpr, KU: gl.constexpr, SMB: gl.constexpr, XLD: gl.constexpr, W0: gl.constexpr, W1: gl.constexpr, W2: gl.constexpr, W3: gl.constexpr, X0: gl.constexpr, X1: gl.constexpr, X2: gl.constexpr, X3: gl.constexpr, T0: gl.constexpr, T1: gl.constexpr, T2: gl.constexpr, T3: gl.constexpr, L5: gl.constexpr, LC: gl.constexpr):
 NWT: gl.constexpr = WK * WR * 32
 smem = gl.allocate_shared_memory(gl.int8, [SMB], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny = gl.allocate_shared_memory(gl.int32, [NWT], gl.SwizzledSharedLayout(1, 1, 1, order=[0]))
 tiny.store(gl.zeros([NWT], gl.int32, LC))
 pid_n = gl.program_id(0)
 GX = gl.num_programs(0)
 wkw = _dsg__ix4(WK, 0, W0)
 iw = _dsg__ix4(WR * 32, 1, W1)
 rw = _dsg__ix4(R, 2, W2)
 cw = _dsg__ix4(4, 3, W3)
 lanew = iw % 32
 wrw = iw // 32
 gw = (pid_n * WK + wkw) * WR + wrw
 woff = gw * (R * 384) + rw * 384 + lanew * 4 + cw
 sb = gl.inline_asm_elementwise('mov.u32 $0, global_smem;', '=r,r', [woff * 0], dtype=gl.int32, is_pure=False, pack=1)
 B1: gl.constexpr = WK * WR * R * 1536
 s0 = sb + ((wkw * WR + wrw) * R + rw) * 1536 + lanew * 16 + cw * 4
 s1 = s0 + B1
 wsrc = wq_ptr + woff
 wkx = _dsg__ix4(WK, 0, X0)
 ix = _dsg__ix4(WR * 32, 1, X1)
 ntx = _dsg__ix4(NT, 2, X2)
 cx = _dsg__ix4(4, 3, X3)
 lanex = ix % 32
 xmx = gl.minimum(ntx * 8 + lanex // 4, M - 1)
 xoff = xmx * KW + wkx * (KU * 32) + lanex % 4 * 8 + cx
 ev = gl.load(ev_ptr + ((gw * R + rw) * 32 + lanew) * 4 + cw).to(gl.uint32, bitcast=True)
 dz = woff * 0
 dz = _dsg__cpa3(s0, wsrc, dz)
 dz = _dsg__cpa3(s1, wsrc + SSTR, dz)
 xa0, xb0 = _dsg__ldx2(x_ptr, xoff, XLD)
 xa1, xb1 = _dsg__ldx2(x_ptr, xoff + 32, XLD)
 acc = gl.zeros([WK, WR * 32, NT, R, 4], gl.float32, layout=L5)
 for i in range(0, KU - 2, 2):
  d0, d1, d2, d3, dz = _dsg__step(s0, dz)
  xa_, xb_ = (xa0, xb0)
  dz = _dsg__cpa3(s0, wsrc + (i + 2) * SSTR, dz)
  xa0, xb0 = _dsg__ldx2(x_ptr, xoff + (i + 2) * 32, XLD)
  acc, ev = _dsg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + i)
  d0, d1, d2, d3, dz = _dsg__step(s1, dz)
  xa_, xb_ = (xa1, xb1)
  dz = _dsg__cpa3(s1, wsrc + (i + 3) * SSTR, dz)
  xa1, xb1 = _dsg__ldx2(x_ptr, xoff + (i + 3) * 32, XLD)
  acc, ev = _dsg__fma(d0, d1, d2, d3, ev, xa_, xb_, acc, cw * 0 + (i + 1))
 d0, d1, d2, d3, dz = _dsg__step(s0, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _dsg__fma(d0, d1, d2, d3, ev, xa0, xb0, acc, cw * 0 + (KU - 2))
 d0, d1, d2, d3, dz = _dsg__step(s1, dz)
 dz = gl.inline_asm_elementwise('cp.async.commit_group;\n\tmov.u32 $0, 0;', '=r,r', [dz], dtype=gl.int32, is_pure=False, pack=1)
 acc, ev = _dsg__fma(d0, d1, d2, d3, ev, xa1, xb1, acc, cw * 0 + (KU - 1))
 res = gl.sum(acc, axis=0)
 i4 = _dsg__ix4(WR * 32, 0, T0)
 nt4 = _dsg__ix4(NT, 1, T1)
 r4 = _dsg__ix4(R, 2, T2)
 c4 = _dsg__ix4(4, 3, T3)
 lane4 = i4 % 32
 row = (pid_n * (WR * R) + i4 // 32 * R + r4) * 16 + lane4 // 4 + 8 * (c4 // 2)
 mcol = nt4 * 8 + 2 * (lane4 % 4) + c4 % 2
 gl.store(out_ptr + mcol * N + row, (res * scale).to(gl.bfloat16), mask=(mcol < M) & (row < N))
 smem._keep_alive()
 tiny._keep_alive()
def _dsg__chain(L,rank,d):
 for dim in reversed(range(rank)):
  if dim!=d:L=gl.SliceLayout(dim,L)
 return L
_dsg__LAY={}
def _dsg_layouts(WK,WR,NT,R):
 key=(WK,WR,NT,R)
 if key not in _dsg__LAY:
  L5=gl.BlockedLayout(size_per_thread=[1,1,NT,R,4],threads_per_warp=[1,32,1,1,1],warps_per_cta=[WK,WR,1,1,1],order=[4,3,2,1,0]);d={'L5':L5,'LC':gl.BlockedLayout(size_per_thread=[1],threads_per_warp=[32],warps_per_cta=[WK*WR],order=[0])}
  for nm,P in(('W',gl.SliceLayout(2,L5)),('X',gl.SliceLayout(3,L5)),('T',gl.SliceLayout(0,L5))):
   for j in range(4):d[f'{nm}{j}']=_dsg__chain(P,4,j)
  _dsg__LAY[key]=d
 return _dsg__LAY[key]
class _dsg_Layer:
 def __init__(self,w,c):
  w=w.contiguous();self.N,self.K=w.shape;self.c=c;R,WR,WK=(c['R'],c['WR'],c['WK']);C=self.K//64;assert self.N%(16*R*WR)==0 and C%WK==0;self.GX,self.KU=(self.N//(16*R*WR),C//WK);assert self.KU>=2 and self.KU%2==0;self.SSTR=self.GX*WK*WR*R*384;enc=_dsg_pack12(w);self.ev=_dsg_patch_table(enc,w,self.N,self.GX,WK,WR,R,self.KU);self.wq=_dsg_stream_pack(enc['q'],self.N,self.GX,WK,WR,R,self.KU);del enc
 def __call__(self,x,out=None):
  M=x.shape[0];c=self.c;NT=1 if M<=8 else 2 if M<=16 else 4
  if out is None:out=torch.empty((M,self.N),device=x.device,dtype=torch.bfloat16)
  NW=c['WK']*c['WR'];SMB=2*NW*c['R']*1536;k=_dsg__sc_C2_X2[self.GX,](x.view(torch.int32),self.wq,self.ev,out,1.0,M,self.N,self.K//2,self.SSTR,WK=c['WK'],WR=c['WR'],NT=NT,R=c['R'],KU=self.KU,SMB=SMB,XLD=c['XLD'],**_dsg_layouts(c['WK'],c['WR'],NT,c['R']),num_warps=NW);asm=getattr(k,'asm',None)
  if asm is not None and 'llir'in asm and(id(k)not in _dsg__CHECKED):assert f'@global_smem, i32 {SMB})'in asm['llir']or f'@global_smem, i64 {SMB})'in asm['llir'],'t8sg: unexpected shared-memory layout';_dsg__CHECKED.add(id(k))
  return out
_dsg__CHECKED=set()

_DSG_CFG = {'r1w1k8x2': dict(R=1, WR=1, WK=8, XLD=2), 'r1w1k8x1': dict(R=1, WR=1, WK=8, XLD=1), 'r1w2k8x2': dict(R=1, WR=2, WK=8, XLD=2),
 'r1w1k4x1': dict(R=1, WR=1, WK=4, XLD=1), 'r1w1k16x1': dict(R=1, WR=1, WK=16, XLD=1)}
def _dsg_unit_prepare(weights, routes):
 st = {}
 for ly, lo, hi, nm in routes:
  n = 1024 if (ly == "unpooler" and hi <= 8) else weights[ly].shape[0]
  if (ly, n, nm) in st:
   continue
  w = weights[ly][:n].contiguous()
  L = _dsg_Layer(w, dict(_DSG_CFG[nm]))
  K = w.shape[1]
  eye = torch.eye(K, device=w.device, dtype=torch.bfloat16)
  bad = torch.zeros((), dtype=torch.int64, device=w.device)
  for k0 in range(0, K, 32):
   bad += (L(eye[k0:k0 + 32]).view(torch.int16) != w[:, k0:k0 + 32].t().contiguous().view(torch.int16)).sum()
  del eye
  if int(bad) != 0:
   raise RuntimeError(f"_dsg_ identity check failed {ly} {nm}: {int(bad)}")
  st[(ly, n, nm)] = L
 return st
def _dsg_unit_run(data, st, nm):
 x = data["x"]
 L = st.get((data["config"]["layer"], data["config"]["n"], nm))
 if L is None or x.shape[0] > 32 or x.dtype != torch.bfloat16:
  return None
 return L(x if x.is_contiguous() else x.contiguous())
# ---- unit _tcg_ (proj-tc r0, 2026-10-31): token-major warp-specialized TMA + SS-wgmma TN GEMM for m = 97..128.
#   CTA tile = 128 tokens (2 consumer warpgroups x m64, rows >= m zero-filled by TMA) x NT W rows (the shared wgmma B
#   operand; W pre-blocked [N/NT][K/64][NT][64] with the 128B swizzle baked in = a lossless permutation, one bulk copy
#   per ring stage). Split-K over a cluster of S CTAs: each CTA pushes the bf16 partials of the column slices it does
#   not own into the owner's smem (st.async + mbarrier complete_tx, no global workspace / counters), the owner sums
#   S terms in fixed order (deterministic) and writes bf16 via smem-staged 16 B stores.
#   cfg 'n<NT>s<ST>k<S>'. Routes (proj-tc A/B): qkv_gate m128 'n64s8k3', o m128 'n64s8k1'.
_tcg_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <utility>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
DEVI uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t sdesc(uint32_t a) { return ((uint64_t)((a & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
DEVI void mb_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
DEVI bool mb_try(uint32_t a, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  return ok != 0;
}
DEVI bool mb_try_cl(uint32_t a, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  return ok != 0;
}
DEVI void mb_wait_c(uint32_t a, uint32_t ph) { asm volatile("{\n.reg .pred p;\n.reg .u32 n;\nmov.u32 n, 0;\nMBW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra MBD_%=;\nadd.u32 n, n, 1;\nsetp.lt.u32 p, n, 268435456;\n@p bra MBW_%=;\ntrap;\nMBD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory"); }   // consumer full-ring wait (asm_trap; proj-int r1)
DEVI void mb_wait_p(uint32_t a, uint32_t ph) { while (!mb_try(a, ph)) { } }   // producer empty-ring wait: released only by the consumers, whose waits are bounded (trap aborts the grid) -> cannot hang
DEVI void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mb_expect(uint32_t a, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory"); }
DEVI void tma2d(uint32_t d, const CUtensorMap* m, int c0, int c1, uint32_t mb) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(d), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
DEVI void bulk_h(uint32_t d, const void* s, uint32_t n, uint32_t mb, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(d), "l"(s), "r"(n), "r"(mb), "l"(pol) : "memory");
}
DEVI uint32_t mapa(uint32_t a, uint32_t r) { uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(o) : "r"(a), "r"(r)); return o; }
DEVI void st_async2(uint32_t ra, uint32_t rb, uint32_t a, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%2, %3}, [%1];\n" :: "r"(ra), "r"(rb), "r"(a), "r"(b) : "memory");
}
DEVI void st_async4(uint32_t ra, uint32_t rb, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];\n" :: "r"(ra), "r"(rb), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI void bar_cons() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEVI void mb_wait_pt(uint32_t a, uint32_t ph) {   // TCG-T: producer empty-ring wait, %globaltimer deadline 2 s -> trap
  asm volatile("{\n.reg .pred p;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra PTD_%=;\nmov.u64 t0, %%globaltimer;\nPTW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra PTD_%=;\nmov.u64 t1, %%globaltimer;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra PTW_%=;\ntrap;\nPTD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI void mb_wait_clt(uint32_t a, uint32_t ph) {   // TCG-T: split-K receive wait (cluster scope), %globaltimer deadline 2 s -> trap
  asm volatile("{\n.reg .pred p;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra CTD_%=;\nmov.u64 t0, %%globaltimer;\nCTW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra CTD_%=;\nmov.u64 t1, %%globaltimer;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra CTW_%=;\ntrap;\nCTD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI void mb_wait_pg(uint32_t a, uint32_t ph) {   // TCG-G: producer empty-ring wait, LAZY deadline: clock first read after 256 failed polls, then every 256
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra PGD_%=;\nmov.u64 t0, 0;\nPGR_%=:\nmov.u32 n, 256;\nPGW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra PGD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra PGW_%=;\nmov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra PGR_%=;\ntrap;\nPGD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI void mb_wait_clg(uint32_t a, uint32_t ph) {   // TCG-G: split-K receive wait (cluster scope), LAZY deadline: clock first read after 256 failed polls, then every 256
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\n.reg .u64 t0, t1;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra CGD_%=;\nmov.u64 t0, 0;\nCGR_%=:\nmov.u32 n, 256;\nCGW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra CGD_%=;\nsub.u32 n, n, 1;\nsetp.ne.u32 p, n, 0;\n@p bra CGW_%=;\nmov.u64 t1, %%globaltimer;\nsetp.eq.u64 p, t0, 0;\n@p mov.u64 t0, t1;\nsub.u64 t1, t1, t0;\nsetp.lt.u64 p, t1, 2000000000;\n@p bra CGR_%=;\ntrap;\nCGD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI uint32_t pack2(float a, float b) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
DEVI float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
WGMMA_DEFS
template <int NT, int ST, int S, int DI>
__global__ void __launch_bounds__(384, 1) tcgk(const __grid_constant__ CUtensorMap tx, __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ wbk, int m, int N, int NKB, int NTL) {
  constexpr int XB = 128 * 128, WB = NT * 128, STG = XB + WB, J = NT / 8, JS = (J + S - 1) / S;
  constexpr bool PUSH = S > 1;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * ST];
  __shared__ __align__(8) unsigned long long rbar_s;
  const uint32_t ring = (su32(smem_raw) + 1023u) & ~1023u;
  const uint32_t fullb = su32(&bars[0]), emptyb = su32(&bars[ST]);
  const int tid = threadIdx.x, wg = tid >> 7, b = blockIdx.x;
  const int s = b % S, tl = b / S, nt = tl % NTL, mt = tl / NTL;
  const int kb0 = (s * NKB) / S, nk = ((s + 1) * NKB) / S - kb0;
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) { mb_init(fullb + 8 * i, 1); mb_init(emptyb + 8 * i, 8); }
    if constexpr (PUSH) {
      mb_init(su32(&rbar_s), 1);
      mb_expect(su32(&rbar_s), (uint32_t)((S - 1) * (((s + 1) * J) / S - (s * J) / S) * 256 * 8));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if constexpr (PUSH) asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory");
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&tx) : "memory");
      uint64_t pw; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      if constexpr ((DI & 32) != 0) {   // TCG-Q: running producer state (dp-proj-qkv-fix)
        uint32_t rb = ring, fb0 = fullb, eb0 = emptyb;
        asm volatile("" : "+r"(rb), "+r"(fb0), "+r"(eb0));
        const uint8_t* wsrc = wbk + ((size_t)nt * NKB + kb0) * WB;
        uint32_t dst = rb, fb = fb0, eb = eb0, ph = 0;
        int slot = 0, kx = kb0 * 64;
        const int my = mt * 128;
        for (int it = 0; it < nk; ++it) {
          if (it >= ST) {
            if constexpr ((DI & 128) != 0) mb_wait_pg(eb, ph ^ 1u); else if constexpr ((DI & 16) != 0) mb_wait_pt(eb, ph ^ 1u); else mb_wait_p(eb, ph ^ 1u);
          }
          mb_expect(fb, STG);
          if constexpr ((DI & 64) != 0) { tma2d(dst, &tx, kx, my, fb); bulk_h(dst + XB, wsrc, WB, fb, pw); }
          else { bulk_h(dst + XB, wsrc, WB, fb, pw); tma2d(dst, &tx, kx, my, fb); }
          wsrc += WB; kx += 64; dst += STG; fb += 8; eb += 8;
          if (++slot == ST) { slot = 0; ph ^= 1u; dst = rb; fb = fb0; eb = eb0; }
        }
      } else
      for (int it = 0; it < nk; ++it) {
        const int slot = it % ST, k = kb0 + it;
        if (it >= ST) {
          if constexpr ((DI & 128) != 0) mb_wait_pg(emptyb + 8 * slot, ((it / ST) - 1) & 1); else if constexpr ((DI & 16) != 0) mb_wait_pt(emptyb + 8 * slot, ((it / ST) - 1) & 1); else mb_wait_p(emptyb + 8 * slot, ((it / ST) - 1) & 1);
        }
        const uint32_t dst = ring + slot * STG, fb = fullb + 8 * slot;
        mb_expect(fb, STG);
        bulk_h(dst + XB, wbk + ((size_t)nt * NKB + k) * WB, WB, fb, pw);
        tma2d(dst, &tx, k * 64, mt * 128, fb);
      }
    }
    if constexpr (PUSH) asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1, t = tid - 128, lane = tid & 31, warp = (tid >> 5) & 3;
    float acc[NT / 2];
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) acc[i] = 0.f;
    if constexpr ((DI & 1) != 0) {   // TCG-D: running descriptors / barrier addresses (dp-proj-qkv-fix)
      uint32_t rb = ring, fb0 = fullb, eb0 = emptyb;
      if constexpr ((DI & 8) != 0) asm volatile("" : "+r"(rb), "+r"(fb0), "+r"(eb0));   // 'p': smem bases pinned (no per-k-block S2UR rebuild)
      const uint64_t dx0 = sdesc(rb + cw * 8192), dw0 = sdesc(rb + XB);
      uint32_t ph = 0, soff = 0, fb = fb0, eb = eb0, pe = eb0;
      int slot = 0;
      for (int it = 0; it < nk; ++it) {
        mb_wait_c(fb, ph);
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          if constexpr ((DI & 4) != 0)   // 'z': 32-bit add on the address word only (hi word = constant LBO/SBO/swizzle bits)
            wg_mma(acc, (0x40000040ull << 32) | (uint64_t)((uint32_t)dx0 + soff + 2 * kk), (0x40000040ull << 32) | (uint64_t)((uint32_t)dw0 + soff + 2 * kk), (it > 0 || kk > 0) ? 1 : 0);
          else
            wg_mma(acc, dx0 + (uint64_t)(soff + 2 * kk), dw0 + (uint64_t)(soff + 2 * kk), (it > 0 || kk > 0) ? 1 : 0);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (it > 0 && lane == 0) mb_arrive(pe);
        pe = eb; fb += 8; eb += 8; soff += (uint32_t)(STG >> 4);
        if (++slot == ST) { slot = 0; ph ^= 1u; fb = fb0; eb = eb0; soff = 0; }
      }
    } else
    for (int it = 0; it < nk; ++it) {
      const int slot = it % ST;
      mb_wait_c(fullb + 8 * slot, (it / ST) & 1);
      const uint32_t xa = ring + slot * STG + cw * 8192, wa = ring + slot * STG + XB;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wg_mma(acc, sdesc(xa + kk * 32), sdesc(wa + kk * 32), (it > 0 || kk > 0) ? 1 : 0);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (it > 0 && lane == 0) mb_arrive(emptyb + 8 * ((it - 1) % ST));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    const int g = lane >> 2, q = lane & 3, rl = warp * 16 + g;
    constexpr int SP = NT * 2 + 16;   // staging pitch: conflict-free fragment writes
    const uint32_t stg = ring + cw * (64 * SP);
    auto put = [&](int jj, float v0, float v1, float v2, float v3) {
      const uint32_t a = stg + rl * SP + (8 * jj + 2 * q) * 2;
      asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a), "r"(pack2(v0, v1)) : "memory");
      asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(a + 8 * SP), "r"(pack2(v2, v3)) : "memory");
    };
    auto flush = [&](int ja, int jb) {
      if (cw == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory"); else asm volatile("bar.sync 3, 128;\n" ::: "memory");
      const int w = jb - ja, nch = 64 * w;
      for (int i = t & 127; i < nch; i += 128) {
        const int r = i / w, ch = i - r * w, tok = mt * 128 + cw * 64 + r;
        uint4 v;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + r * SP + ch * 16));
        if (tok < m) *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * NT + 8 * (ja + ch)) = v;
      }
    };
    if constexpr (PUSH) {
      auto epi = [&](auto SSc) {
        constexpr int SS = decltype(SSc)::value;
        constexpr int ja = (SS * J) / S, jb = ((SS + 1) * J) / S, W = jb - ja;
        const uint32_t recv = ring + ST * STG, rb = su32(&rbar_s);
        asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");   // peers' receive barriers initialised
#pragma unroll
        for (int j = 0; j < J; ++j) {
          int e = 0;
#pragma unroll
          for (int ee = 1; ee < S; ++ee) if ((ee * J) / S <= j) e = ee;
          if (e != SS) {
            const int src = (SS < e) ? SS : SS - 1;
            if constexpr ((DI & 2) != 0) {
              const int jl = j - (e * J) / S, we = ((e + 1) * J) / S - (e * J) / S;
              if ((jl & 1) == 0 && jl + 1 < we) {   // pair (jl, jl+1) -> v4 at the pair slot (local layout [src][jl/2][t] x 16 B)
                const uint32_t la = recv + ((src * JS + jl) * 256 + 2 * t) * 8;
                st_async4(mapa(la, e), mapa(rb, e), pack2(acc[4 * j], acc[4 * j + 1]), pack2(acc[4 * j + 2], acc[4 * j + 3]),
                          pack2(acc[4 * j + 4], acc[4 * j + 5]), pack2(acc[4 * j + 6], acc[4 * j + 7]));
              } else if ((jl & 1) == 0) {   // odd tail column group of this owner: v2 at its own slot
                const uint32_t la = recv + ((src * JS + jl) * 256 + t) * 8;
                st_async2(mapa(la, e), mapa(rb, e), pack2(acc[4 * j], acc[4 * j + 1]), pack2(acc[4 * j + 2], acc[4 * j + 3]));
              }
            } else {
            const uint32_t la = recv + ((src * JS + (j - (e * J) / S)) * 256 + t) * 8;
            st_async2(mapa(la, e), mapa(rb, e), pack2(acc[4 * j], acc[4 * j + 1]), pack2(acc[4 * j + 2], acc[4 * j + 3]));
            }
          }
        }
        if constexpr ((DI & 128) != 0) mb_wait_clg(rb, 0); else if constexpr ((DI & 16) != 0) mb_wait_clt(rb, 0);   // TCG-T/G: deadline + trap (never a partial sum)
        else for (int n = 0; n < (1 << 24); ++n) if (mb_try_cl(rb, 0)) break;   // bounded
        bar_cons();   // both WGs past their mainloop: ring free for staging
#pragma unroll
        for (int jj = 0; jj < W; ++jj) {
          const int j = ja + jj;
          float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
          for (int sp = 0; sp < S; ++sp) {   // fixed order, own registers at sp == SS
            if (sp == SS) { v0 += acc[4 * j]; v1 += acc[4 * j + 1]; v2 += acc[4 * j + 2]; v3 += acc[4 * j + 3]; continue; }
            uint32_t la = recv + ((((sp < SS) ? sp : sp - 1) * JS + jj) * 256 + t) * 8;
            if constexpr ((DI & 2) != 0) {
              if (jj + 1 < W || (jj & 1) == 1) la = recv + ((((sp < SS) ? sp : sp - 1) * JS + (jj & ~1)) * 256 + 2 * t + (jj & 1)) * 8;
            }
            uint32_t a0, a1; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a0), "=r"(a1) : "r"(la) : "memory");
            v0 += bf_lo(a0); v1 += bf_hi(a0); v2 += bf_lo(a1); v3 += bf_hi(a1);
          }
          put(jj, v0, v1, v2, v3);
        }
        flush(ja, jb);
      };
      [&]<int... I>(std::integer_sequence<int, I...>) {
        ((s == I ? (epi(std::integral_constant<int, I>{}), 0) : 0), ...);
      }(std::make_integer_sequence<int, S>{});
    } else {
      bar_cons();
#pragma unroll
      for (int j = 0; j < J; ++j) put(j, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      flush(0, J);
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
template <int NT, int ST, int S, int DI>
static void launch_t(const CUtensorMap& tx, __nv_bfloat16* out, const uint8_t* wbk, int m, int N, int NKB, int NTL, int grid, cudaStream_t st) {
  constexpr int J = NT / 8, JS = (J + S - 1) / S;
  constexpr int SMEM = ST * (128 * 128 + NT * 128) + 1024 + (S > 1 ? (S - 1) * JS * 256 * 8 : 0);
  static_assert(SMEM <= 232448, "smem");
  auto kern = tcgk<NT, ST, S, DI>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = SMEM; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = S > 1 ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, tx, out, wbk, m, N, NKB, NTL);
}
void tcg(torch::Tensor x, torch::Tensor wbk, torch::Tensor out, int64_t NT, int64_t ST, int64_t S, int64_t DI) {
  const int m = x.size(0), K = x.size(1), N = out.size(1), NKB = K / 64, NTL = N / NT, grid = ((m + 127) / 128) * NTL * S;
  if (!g_enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_enc, cudaEnableDefault, &q);
    TORCH_CHECK(g_enc != nullptr, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap tx;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t str[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
  TORCH_CHECK(g_enc(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "tmap");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  __nv_bfloat16* o = (__nv_bfloat16*)out.data_ptr();
  const uint8_t* wb = (const uint8_t*)wbk.data_ptr();
#define TC(a, b, c, d) else if (NT == a && ST == b && S == c && DI == d) launch_t<a, b, c, d>(tx, o, wb, m, N, NKB, NTL, grid, st);
  if (0) {}
  TCG_INSTS
  else TORCH_CHECK(false, "tcg cfg");
}
"""
_tcg_mods = {}


def _tcg_parse(cfg):
    import re
    a, b, c, d = re.match(r"n(\d+)s(\d+)k(\d+)(d?v?z?p?t?q?x?g?)$", cfg).groups()
    return int(a), int(b), int(c), ("d" in d) + 2 * ("v" in d) + 4 * ("z" in d) + 8 * ("p" in d) + 16 * ("t" in d) + 32 * ("q" in d) + 64 * ("x" in d) + 128 * ("g" in d)


def _tcg_build(insts):
    key = tuple(sorted(set(insts)))
    if key not in _tcg_mods:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        wg = []
        for n in sorted({c[0] for c in key}):
            regs = ", ".join(f"%{i}" for i in range(n // 2))
            cons = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
            wg.append(f"template <int NT> DEVI std::enable_if_t<NT == {n}> wg_mma_t(float* d, uint64_t da, uint64_t db, int sc) {{\n"
                      f" asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n // 2 + 2}, 0;\\n\"\n"
                      f"  \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
                      f"  : {cons} : \"l\"(da), \"l\"(db), \"r\"(sc));\n}}\n")
        wg.append("#define wg_mma(d, da, db, sc) wg_mma_t<NT>(d, da, db, sc)\n")
        src = _tcg_CUDA.replace("WGMMA_DEFS", "#include <type_traits>\n" + "".join(wg)).replace(
            "TCG_INSTS", "\n  ".join("TC(%d, %d, %d, %d)" % c for c in key))
        _tcg_mods[key] = load_inline(name="tcg_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=
                                     "void tcg(torch::Tensor x, torch::Tensor wbk, torch::Tensor out, int64_t NT, int64_t ST, int64_t S, int64_t DI);",
                                     cuda_sources=src, functions=["tcg"], verbose=False,
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"])
    return _tcg_mods[key]


def _tcg_block_w(w, NT):
    """W [N, K] -> [N/NT, K/64, NT, 64]: lossless permutation, 16-B chunk c of row r stored at c ^ (r % 8) (128B swizzle)."""
    N, K = w.shape
    v = w.view(N // NT, NT, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
    idx = (torch.arange(8, device=w.device)[None, :] ^ (torch.arange(NT, device=w.device) % 8)[:, None])
    return torch.gather(v, 3, idx.view(1, 1, NT, 8, 1).expand(N // NT, K // 64, NT, 8, 8)).contiguous()


def _tcg_unit_prepare(weights, routes):
    """routes: [(layer, lo, hi, cfg)], 97 <= lo <= hi <= 128. Builds the kernels, blocks W per (layer, NT) and checks each
    (layer, cfg) at m = hi: rel err vs fp64 < 4e-3, one-hot rows bit-exact, deterministic; raises on failure."""
    mod = _tcg_build([_tcg_parse(r[3]) for r in routes])
    st = {"mod": mod, "w": {}}
    for ly, lo, hi, cfg in routes:
        assert 97 <= lo <= hi <= 128 and ly in ("qkv_gate", "o", "pooler", "unpooler"), (ly, lo, hi)
        NT, ST, S, DI = _tcg_parse(cfg)
        w = weights[ly]
        if (ly, NT) not in st["w"]:
            st["w"][(ly, NT)] = _tcg_block_w(w, NT)
        wb = st["w"][(ly, NT)]
        m, n, K = hi, w.shape[0], w.shape[1]
        g = torch.Generator(device=w.device).manual_seed(77 + m)
        x = torch.randn(m, K, generator=g, device=w.device).to(torch.bfloat16)
        rows = torch.arange(0, m, 5, device=w.device)
        cols = torch.randint(K, (len(rows),), generator=g, device=w.device)
        x[rows] = 0
        x[rows, cols] = 32.0
        out, o2 = (torch.empty(m, n, dtype=torch.bfloat16, device=w.device) for _ in range(2))
        mod.tcg(x, wb, out, NT, ST, S, DI)
        mod.tcg(x, wb, o2, NT, ST, S, DI)
        ref = x.double() @ w.double().t()
        rel = float((out.double() - ref).norm() / ref.norm())
        exact = bool((out[rows] == (32.0 * w[:, cols].t().float()).to(torch.bfloat16)).all())
        if not (bool(torch.isfinite(out).all()) and rel < 4e-3 and exact and bool((out == o2).all())):
            raise RuntimeError(f"_tcg_ self-check failed {ly} m{m} {cfg}: rel {rel:.2e} exact {exact}")
    torch.cuda.synchronize()
    return st


def _tcg_unit_run(data, st, cfg):
    x = data["x"]
    m, ly = x.shape[0], data["config"]["layer"]
    NT, ST, S, DI = _tcg_parse(cfg)
    wb = st["w"].get((ly, NT))
    if wb is None or m > 128 or m < 1 or x.dtype != torch.bfloat16:
        return None
    out = torch.empty(m, data["config"]["n"], dtype=torch.bfloat16, device=x.device)
    st["mod"].tcg(x if x.is_contiguous() else x.contiguous(), wb, out, NT, ST, S, DI)
    return out
# ---- unit _rm_ (proj-router r2): router (FP32 W, BF16 hi + lo pair, FP32 accumulation) at m = 97..128.
#   out[m, 256] = x @ (hi + lo)^T as split-K over S k-splits x 8 row tiles (32 output rows each) = 8 S CTAs, one token tile NT.
#   CTA: W rows = wgmma M (64 rows = 32 output rows x {hi, lo}: M-row 16w + 8h + i = output row 8w + i of plane h, so each
#   thread holds hi and lo of the same output; res = acc_h + acc_l), tokens = wgmma N; SS wgmma from 128B-swizzled smem.
#   Loads: warp 4 issues every k64 stage of the CTA's k-range at once (one-shot, one mbarrier per stage): W = one 8 KB bulk
#   copy per stage from a blocked, pre-swizzled copy of the [hi; lo] rows (lossless permutation made at prepare); x = TMA
#   tensor box, multicast to the 8 row-tile CTAs of the cluster (each CTA loads NT/8 token rows).
#   Split-K reduce: red.add.v4.f32 into out, which the CTAs zero themselves at start (1/(8 S) each + one in-call
#   counter, 0 before and after every call; the atomics wait for all 8 S arrivals; all CTAs are co-resident: checked at prepare with the occupancy API).
#   Every wait is bounded. Exact (FP32 RN of a*(hi+lo) on one-hot rows); summation order over k-splits not fixed (as rk).
import torch

_rm_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t sdesc(uint32_t a) {   // K-major, 128B swizzle, SBO 1024 B
  return ((uint64_t)((a & 0x3FFFF) >> 4)) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void mb_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(c) : "memory"); }
DEVI void mb_expect(uint32_t a, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory"); }
DEVI void mb_wait(uint32_t mb, uint32_t ph) {
  for (int it = 0; it < (1 << 22); ++it) {
    uint32_t ok;
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(mb), "r"(ph) : "memory");
    if (ok) break;
  }
}
DEVI void tma2d(uint32_t d, const CUtensorMap* m, int c0, int c1, uint32_t mb) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(d), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
DEVI void tma2d_mc(uint32_t d, const CUtensorMap* m, int c0, int c1, uint32_t mb, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(d), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(mb), "h"(mask) : "memory");
}
DEVI void bulk(uint32_t d, const void* src, uint32_t n, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(d), "l"(src), "r"(n), "r"(mb) : "memory");
}
WGMMA_DEFS
template <int NT, int NST, int MC>
__global__ void __launch_bounds__(160, 1) rm_kernel(const __grid_constant__ CUtensorMap tmx, const __grid_constant__ CUtensorMap tmo, const uint8_t* __restrict__ wpb,
    float* __restrict__ out, unsigned* __restrict__ cnt, int m, int S) {
  constexpr int XSTEP = NT * 128, WSTEP = 64 * 128, STEP = XSTEP + WSTEP, P = 36;
  extern __shared__ uint8_t smem_raw[];
  __shared__ __align__(8) uint64_t fullb[NST];
  const uint32_t sraw = smem_u32(smem_raw), sbase = (sraw + 1023u) & ~1023u;
  float* tr = reinterpret_cast<float*>(smem_raw + (sbase - sraw));
  const int tid = threadIdx.x, rt = blockIdx.x, s = blockIdx.y;
  const int kb0 = (s * 128) / S, nk = ((s + 1) * 128) / S - kb0;
  const int ncta = 8 * S, cta = s * 8 + rt;
  if (tid == 128) {
#pragma unroll
    for (int j = 0; j < NST; ++j) mb_init(smem_u32(&fullb[j]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (MC == 1) {   // every peer's mbarriers are initialised before any multicast lands
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  } else __syncthreads();
  float acc[NT / 2];
  if (tid >= 128) {   // aux warp: loads, then out zeroing + ticket + wait for all tickets
    const int lane = tid - 128;
    if (lane == 0) {
      for (int j = 0; j < nk; ++j) {
        const uint32_t fb = smem_u32(&fullb[j]), d = sbase + j * STEP;
        mb_expect(fb, STEP);
        if (MC == 1) tma2d_mc(d + rt * (NT / 8) * 128, &tmx, (kb0 + j) * 64, rt * (NT / 8), fb, (uint16_t)0xFF);
        else {
#pragma unroll
          for (int r = 0; r < NT / 16; ++r) tma2d(d + r * 2048, &tmx, (kb0 + j) * 64, 16 * r, fb);
        }
        bulk(d + XSTEP, wpb + ((size_t)rt * 128 + kb0 + j) * WSTEP, (uint32_t)WSTEP, fb);
      }
    }
    float4* o4 = reinterpret_cast<float4*>(out);
    const int n4 = m * 64, per = (n4 + ncta - 1) / ncta, b = cta * per, e = min(n4, b + per);
    for (int i = b + lane; i < e; i += 32) o4[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (MC == 2) asm volatile("fence.proxy.async.global;\n" ::: "memory");   // zero stores before the async-proxy reduce
    __syncwarp();
    if (lane == 0) {   // in-call counter (0 before and after every call): arrival +1, departure +(2^32 / ncta - 1)
      const unsigned G = (unsigned)ncta, sh = 32u - (31u - (unsigned)__clz(ncta)), low = (1u << sh) - 1u;
      if (G < 2u || (G & (G - 1u))) __trap();   // ncta = 8 S must be a power of 2 (checked at prepare)
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(cnt) : "memory");
      unsigned long long t0, t1;
      asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t0));
      for (;;) {   // v = (arrivals - departures) + departures * 2^sh; wait for ncta arrivals, trap after 2 s
        unsigned v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
        if ((v & low) + (v >> sh) >= G) break;
        asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t1));
        if (t1 - t0 > 2000000000ull) __trap();
      }
      asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;\n" :: "l"(cnt), "r"(low) : "memory");   // ncta departures: 2^32 = 0
    }
    __syncwarp();
  } else {            // consumer warpgroup
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) asm volatile("" : "=f"(acc[i]));   // first wgmma has scale-d 0 (no C7515 serialisation)
#pragma unroll 1
    for (int j = 0; j < nk; ++j) {
      mb_wait(smem_u32(&fullb[j]), 0u);
      const uint32_t xa = sbase + j * STEP, wa = xa + XSTEP;
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      wg_mma<NT>(acc, sdesc(wa), sdesc(xa), j > 0 ? 1 : 0);
      wg_mma<NT>(acc, sdesc(wa + 32), sdesc(xa + 32), 1);
      wg_mma<NT>(acc, sdesc(wa + 64), sdesc(xa + 64), 1);
      wg_mma<NT>(acc, sdesc(wa + 96), sdesc(xa + 96), 1);
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#pragma unroll
    for (int i = 0; i < NT / 2; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    asm volatile("bar.sync 1, 128;\n" ::: "memory");   // all wgmma smem reads done before the transpose overwrites stage 0
    const int warp = tid >> 5, lane = tid & 31, rl = 8 * warp + (lane >> 2);
    if (MC == 2) {   // [NT][32] tile, 16-B chunk c of row t at c ^ (t & 7) = the SWIZZLE_128B image of an out box {32, NT}
#pragma unroll
      for (int jn = 0; jn < NT / 8; ++jn) {
        const int t = 8 * jn + 2 * (lane & 3);
        tr[t * 32 + (((rl >> 2) ^ (t & 7)) << 2) + (rl & 3)] = acc[4 * jn] + acc[4 * jn + 2];
        tr[(t + 1) * 32 + (((rl >> 2) ^ ((t + 1) & 7)) << 2) + (rl & 3)] = acc[4 * jn + 1] + acc[4 * jn + 3];
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // smem tile visible to the TMA unit
    } else {
#pragma unroll
    for (int jn = 0; jn < NT / 8; ++jn) {
      const int t = 8 * jn + 2 * (lane & 3);
      tr[t * P + rl] = acc[4 * jn] + acc[4 * jn + 2];
      tr[(t + 1) * P + rl] = acc[4 * jn + 1] + acc[4 * jn + 3];
    }
    }
  }
  __syncthreads();    // transposed tile ready + out zeroed by every CTA
  if (MC == 2) {      // one TMA reduce-add of the whole partial tile (rows >= m are clipped by the tensor map)
    if (tid == 128) {
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                   :: "l"((uint64_t)&tmo), "r"(rt * 32), "r"(0), "r"(sbase) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");   // smem read before the CTA exits
    }
    return;
  }
  for (int e = tid; e < NT * 8; e += 160) {
    const int t = e >> 3, r0 = (e & 7) * 4;
    if (t < m) atomicAdd(reinterpret_cast<float4*>(out + (size_t)t * 256 + rt * 32 + r0), *reinterpret_cast<const float4*>(tr + t * P + r0));
  }
}
template <int NT, int NST, int MC>
static int launch(const CUtensorMap& tx, const CUtensorMap& to, const void* wpb, void* out, void* cnt, int m, int S, cudaStream_t st, int query) {
  auto kf = rm_kernel<NT, NST, MC>;
  const int smem = NST * (NT * 128 + 64 * 128) + 1024;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(8, S, 1);
  cfg.blockDim = dim3(160, 1, 1);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = MC == 1 ? 1 : 0;
  if (query) {        // number of CTAs that can be co-resident
    int n = -1;
    if (MC == 1) { cudaOccupancyMaxActiveClusters(&n, kf, &cfg); n *= 8; }
    else { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kf, 160, smem); int d = 0, sm = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, d); n *= sm; }
    return n;
  }
  return (int)cudaLaunchKernelEx(&cfg, kf, tx, to, (const uint8_t*)wpb, (float*)out, (unsigned*)cnt, m, S);
}
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
int64_t rm_call(int64_t ci, torch::Tensor x, torch::Tensor wpb, torch::Tensor out, torch::Tensor cnt, int64_t S, int64_t box, int64_t query, int64_t nto) {
  const int m = x.size(0);
  if (!g_enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_enc, cudaEnableDefault, &q);
    TORCH_CHECK(g_enc != nullptr, "rm: no cuTensorMapEncodeTiled");
  }
  CUtensorMap tx;
  cuuint64_t dims[2] = {8192, (cuuint64_t)m};
  cuuint64_t str[1] = {(cuuint64_t)x.stride(0) * 2};
  cuuint32_t bx[2] = {64, (cuuint32_t)box}, es[2] = {1, 1};
  TORCH_CHECK(g_enc(&tx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, str, bx, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "rm: tmap");
  CUtensorMap to;     // out [m, 256] fp32, box {32 cols, nto rows}, 128B swizzle (TMA reduce epilogue)
  cuuint64_t odims[2] = {256, (cuuint64_t)m};
  cuuint64_t ostr[1] = {1024};
  cuuint32_t obx[2] = {32, (cuuint32_t)nto};
  TORCH_CHECK(g_enc(&to, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, out.data_ptr(), odims, ostr, obx, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "rm: tmap out");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (ci) {
RM_CASES
  }
  return -1;
}
"""
_rm_mods = {}


def _rm_parse(cfg):
    """'n128s15m' -> (NT, S, MC): token tile NT, S k-splits, m = x multicast over the 8 row tiles (cluster of 8),
    t = TMA reduce-add epilogue (MC 2)"""
    import re
    a, b, c = re.match(r"n(\d+)s(\d+)([mt]?)$", cfg).groups()
    return int(a), int(b), {"": 0, "m": 1, "t": 2}[c]


def _rm_build(insts):
    """insts: (NT, NST, MC) -> (module, {inst: case id})"""
    key = tuple(sorted(set(insts)))
    if key not in _rm_mods:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        wg = ["template <int NT> DEVI void wg_mma(float* d, uint64_t da, uint64_t db, int sc);\n"]
        for n in sorted({c[0] for c in key}):
            regs = ",".join(f"%{i}" for i in range(n // 2))
            cons = ", ".join(f'"+f"(d[{i}])' for i in range(n // 2))
            wg.append(f"template <> DEVI void wg_mma<{n}>(float* d, uint64_t da, uint64_t db, int sc) {{\n"
                      f' asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{n // 2 + 2}, 0;\\n"\n'
                      f'  "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{n // 2}, %{n // 2 + 1}, p, 1, 1, 0, 0;\\n}}\\n"\n'
                      f'  : {cons} : "l"(da), "l"(db), "r"(sc));\n}}\n')
        cases = "\n".join(f"    case {i}: return launch<{c[0]}, {c[1]}, {c[2]}>(tx, to, wpb.data_ptr(), out.data_ptr(), cnt.data_ptr(), m, (int)S, st, (int)query);"
                          for i, c in enumerate(key))
        src = _rm_CUDA.replace("WGMMA_DEFS", "".join(wg)).replace("RM_CASES", cases)
        mod = load_inline(name="rm_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=
                          "int64_t rm_call(int64_t ci, torch::Tensor x, torch::Tensor wpb, torch::Tensor out, torch::Tensor cnt, int64_t S, int64_t box, int64_t query, int64_t nto);",
                          cuda_sources=src, functions=["rm_call"], verbose=False, extra_ldflags=["-lcuda"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"])
        _rm_mods[key] = (mod, {c: i for i, c in enumerate(key)})
    return _rm_mods[key]


def _rm_pack(w32):
    """FP32 [256, 8192] -> bf16 [8 rt][128 kb][64 rows][64 k]: row 16w + 8h + i of tile rt = plane h (hi, lo) of output row
    32 rt + 8w + i; 16-B chunk c of each row stored at c ^ (row % 8) (= the TMA 128B-swizzle smem image). Lossless."""
    w = w32.float().contiguous()
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    p = torch.stack([hi.view(8, 4, 8, 8192), lo.view(8, 4, 8, 8192)], dim=2).reshape(8, 64, 128, 8, 8)
    p = p.permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device).view(64, 1) & 7
    idx = (torch.arange(8, device=w.device).view(1, 8) ^ r).view(1, 1, 64, 8, 1).expand(8, 128, 64, 8, 8)
    return torch.gather(p, 3, idx).contiguous(), hi, lo


def _rm_call(st, x, cfg):
    NT, S, MC = _rm_parse(cfg)
    m = x.shape[0]
    out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
    mod, ids = st["mod"]
    e = mod.rm_call(ids[(NT, -(-128 // S), MC)], x, st["wpb"], out, st["cnt"][cfg], S, NT // 8 if MC == 1 else 16, 0, NT)
    if e != 0:
        raise RuntimeError(f"_rm_ launch error {e}")
    return out


def _rm_unit_prepare(weights, routes):
    """routes: [('router', lo, hi, cfg)] with 97 <= lo <= hi <= NT. Packs W, builds, checks co-residency of all 8 S CTAs
    and, at m = lo and hi: rel err vs fp64 x.(hi+lo) < 1e-5, one-hot rows bit-exact (amplitudes 1, -8, 2^-100, -2^100),
    a strided x view; raises on failure (the PI layer then serves the previous route)."""
    w32 = weights["router"]
    dev = w32.device
    wpb, hi, lo = _rm_pack(w32)
    insts = []
    for ly, lo_m, hi_m, cfg in routes:
        NT, S, MC = _rm_parse(cfg)
        assert ly == "router" and 97 <= lo_m <= hi_m <= NT <= 256 and NT % 128 == 0 and 8 <= S <= 16, (ly, lo_m, hi_m, cfg)
        assert S & (S - 1) == 0, "_rm_: the in-call counter needs 8 S CTAs = a power of 2"
        assert -(-128 // S) * (NT * 128 + 8192) + 1024 <= 227 * 1024, "smem"
        insts.append((NT, -(-128 // S), MC))
    mod, ids = _rm_build(insts)
    st = {"mod": (mod, ids), "wpb": wpb, "cnt": {}}
    whl = (hi.double() + lo.double())
    for ly, lo_m, hi_m, cfg in routes:
        NT, S, MC = _rm_parse(cfg)
        st["cnt"][cfg] = torch.zeros(32, dtype=torch.int32, device=dev)
        x0 = torch.zeros(lo_m, 8192, dtype=torch.bfloat16, device=dev)
        cap = mod.rm_call(ids[(NT, -(-128 // S), MC)], x0, wpb, torch.empty(lo_m, 256, device=dev), st["cnt"][cfg], S, 16, 1, NT)
        if cap < 8 * S:
            raise RuntimeError(f"_rm_ {cfg}: only {cap} co-resident CTAs < {8 * S}")
        g = torch.Generator(device=dev).manual_seed(4242)
        for m in sorted({lo_m, hi_m}):
            x = torch.randn(m, 8192, generator=g, device=dev).to(torch.bfloat16)
            y = _rm_call(st, x, cfg)
            ref = x.double() @ whl.t()
            rel = float((y.double() - ref).norm() / ref.norm())
            xs = torch.zeros(m, 8192 + 64, dtype=torch.bfloat16, device=dev)
            xs[:, :8192] = x
            rs = float((_rm_call(st, xs[:, :8192], cfg).double() - ref).norm() / ref.norm())
            cols = torch.randint(8192, (m,), generator=g, device=dev)
            nbad = 0
            for a in (1.0, -8.0, 2.0 ** -100, -(2.0 ** 100)):
                X = torch.zeros(m, 8192, dtype=torch.bfloat16, device=dev)
                X[torch.arange(m, device=dev), cols] = a
                Y = _rm_call(st, X, cfg)
                Eh = (a * (hi[:, cols].float() + lo[:, cols].float()).double()).t().float()
                Ew = (a * w32.double()[:, cols]).t().float()
                nbad += int((~((Y == Eh) | (Y == Ew))).sum())
            if not (bool(torch.isfinite(y).all()) and rel < 1e-5 and rs < 1e-5 and nbad == 0):
                raise RuntimeError(f"_rm_ self-check failed {cfg} m{m}: rel {rel:.2e} strided {rs:.2e} onehot bad {nbad}")
    torch.cuda.synchronize()
    return st


def _rm_unit_run(data, st, cfg):
    x = data["x"]
    m = x.shape[0]
    if data["config"]["layer"] != "router" or x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != 8192 or not 1 <= m <= _rm_parse(cfg)[0]:
        return None
    if x.stride(1) != 1 or (x.stride(0) * 2) % 16 or x.data_ptr() % 16:
        x = x.contiguous()
    return _rm_call(st, x, cfg)
# ---- _tcq_ (proj-codec r3, 2026-10-31; proj-tc r4: stmatrix staging + 16-B cluster-pair push, bitwise-identical outputs): RS-wgmma GEMM on ESCAPE-FREE lossless 12-bit weights ("S12Q") for 97 <= m <= 128.
#   proj-tc r3 extensions: KW 2 (two WGs on alternate k-blocks), CS < S (2-level split-K: cluster DSMEM push + L2 exchange between
#   cluster groups, bounded flag waits reset in-call), PDL pairs 'A/<rows>/B' (primary on W rows [0, rows), secondary on the rest,
#   launched with programmatic serialization onto the SMs the primary leaves free; pooler m128: 30 clusters of 4 + 12 CTAs).
#   proj-tc r8: cfg 'u<D>' (S 4, CS 2, NW 2, NT 128) = ONE-DIRECTIONAL 2-level split-K for tiles whose 4-CTA clusters do not fit
#   (pooler m128: 32 tiles x 4 = 128 CTAs, 30 clusters of 4 max): cluster pair A (quarters 0, 1) runs NKB/4 - D k-blocks per CTA,
#   pair B the rest (NKB/4 + D); A reduces in its pair (DSMEM push) and stores its bf16 pair sum of its 64 owned tokens to an L2
#   workspace + a release flag, ~2 D k-block times before B needs it; B's producer warp 1 polls that flag (bounded) during B's
#   mainloop, B reduces in its pair and adds A's sum while storing (fixed order: bf16(pair B) + bf16(pair A), rounded once more).
#   Nobody waits on B, so the L2 hand-off is off the critical path; deterministic; one-hot rows exact (one nonzero term).
#   Kernel = proj-tc's tcr (W rows = wgmma M, A operand decoded in REGISTERS per k16, tokens = n128 x tile by TMA, NW consumer
#   warpgroups x 64 rows, split-K over an S-CTA cluster with bf16 partials pushed into the owner's smem, fixed-order sum, every
#   mbarrier wait bounded) with proj-codec's S12Q code instead of escape lists:
#   every weight w = (-1)^s 2^(e-127) 1.m is stored as the S12 fields of c = E' & 15 (E' = e + d, d = 126 - e_max: exact power-of-2
#   rebias, |w| 2^d < 1): low byte (c & 1) << 7 | m, nibble s | c >> 1; the decode is hi = (p & 0x87) | K with an OR-constant byte
#   K = 8 (E' >> 4). K = 0x38 for the default window E' in [112, 127] (true exponents e_max - 14 .. e_max); the ~0.6 % of (thread,
#   k-block) units holding any weight outside it (or an exact zero, E' = 0) read their 8 K words from a per-CTA override record
#   (blob bulk-copied with stage 0, per-thread step mask + start index). So EVERY bf16 value with e >= 1 - d (and +-0) decodes
#   bit-exactly, with no escape list, no patch, no gather, no correction MMA and no branch; the A operands are the original bits
#   scaled by 2^d, the fp32 accumulators are scaled back by 2^-d (exact) before any bf16 partial is formed.
import torch as _tcq_torch

_tcq_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <utility>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define DEVI __device__ __forceinline__
__device__ int tcq_err;
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t sdesc(uint32_t saddr) { return ((uint64_t)((saddr & 0x3FFFF) >> 4)) | ((uint64_t)1 << 16) | ((uint64_t)64 << 32) | ((uint64_t)1 << 62); }
DEVI void mb_init(uint32_t a, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt) : "memory"); }
// bounded waits: ~4M try_wait rounds, then trap
DEVI void mb_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\nmov.u32 n, 0;\nTW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@p bra TD_%=;\n"
               "add.u32 n, n, 1;\nsetp.lt.u32 p, n, 4000000;\n@p bra TW_%=;\nred.global.or.b32 [tcq_err], 1;\nTD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI void mb_wait_cl(uint32_t a, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\n.reg .u32 n;\nmov.u32 n, 0;\nTW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@p bra TD_%=;\n"
               "add.u32 n, n, 1;\nsetp.lt.u32 p, n, 4000000;\n@p bra TW_%=;\nred.global.or.b32 [tcq_err], 1;\nTD_%=:\n}\n" :: "r"(a), "r"(ph) : "memory");
}
DEVI uint32_t mb_test(uint32_t a, uint32_t ph) {
  uint32_t r;
  asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r) : "r"(a), "r"(ph) : "memory");
  return r;
}
DEVI void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
DEVI void mb_expect(uint32_t a, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory"); }
DEVI void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t mb) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(mb) : "memory");
}
DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(mb) : "memory");
}
DEVI uint32_t mapa(uint32_t addr, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank)); return r; }
DEVI void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed;\n" ::: "memory"); }
DEVI void cl_wait() { asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory"); }
DEVI void st_async2(uint32_t raddr, uint32_t rbar, uint32_t a, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%2, %3}, [%1];\n"
               :: "r"(raddr), "r"(rbar), "r"(a), "r"(b) : "memory");
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEVI void st_async4(uint32_t raddr, uint32_t rbar, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%2, %3, %4, %5}, [%1];\n"
               :: "r"(raddr), "r"(rbar), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI void stm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEVI void stm2t(uint32_t a, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(a), "r"(r0), "r"(r1) : "memory");
}
template <int NW> DEVI void bar_cons() { asm volatile("bar.sync 1, %0;\n" :: "n"(128 * NW) : "memory"); }
DEVI uint32_t pack2(float a, float b) {
  return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a)) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(b)) << 16);
}
DEVI float bf_lo(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float bf_hi(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
WGR_DEFS
// S12 group (la, lb, p) + OR constants (ka, kb) -> 4 bf16x2 A-fragment registers
// QO 1 (proj-codec r7): exact OR form, window e 112..127 (K 0x38 shares no bit with c3); QO 0: TCQ_EXACT IADD form
template <int QO>
DEVI void dec12k(uint32_t la, uint32_t lb, uint32_t p, uint32_t* a, uint32_t ka, uint32_t kb) {
  uint32_t ha, hb;
  const uint32_t rot = __funnelshift_l(p, p, 4);
  if constexpr (QO == 1 || !TCQ_EXACT) {
    ha = (p & 0x87878787u) | ka;
    hb = (rot & 0x87878787u) | kb;
  } else {
    ha = (p & 0x87878787u) + ka;   // exact original bits: hi7 = c3 + K (no carry: K + 7 <= 127)
    hb = (rot & 0x87878787u) + kb;
  }
  a[0] = __byte_perm(la, ha, 0x5140); a[1] = __byte_perm(la, ha, 0x7362);
  a[2] = __byte_perm(lb, hb, 0x5140); a[3] = __byte_perm(lb, hb, 0x7362);
}
// QO 1: half-record cap per CTA = what the smem budget leaves next to the ring (<= 1024; w2s7k2n128: 574); mirror: _tcq_hrec()
template <int NW, int ST, int NT, int CS> constexpr int tcq_hrec() {
  constexpr int J = NT / 8, JS = (J + CS - 1) / CS, RECV = CS > 1 ? (CS - 1) * JS * 128 * NW * 8 : 0;
  constexpr int h = (232448 - 2048 - ST * (NT * 128 + NW * 6144) - RECV - 32 - 128 * NW * 16) / 16;
  return h < 1024 ? h : 1024;
}
template <int NW, int ST, int NT, int CS, int QO> constexpr int tcq_qbb() {
  return 32 + 128 * NW * 16 + (QO ? tcq_hrec<NW, ST, NT, CS>() * 16 : 128 * 32);
}
// QO 1: records are 16 B halves (K words 0-3 or 4-7), per-thread mask bit 2i + h for k-block i, first record index in 16-B units
// blob per CTA (QBB bytes): [0, 32) default K words | [32, 32 + 16 NCT) per thread {mask lo, mask hi, first record, 0} |
//   records (8 K words = 32 B each, per thread in step order)
// KW 2 (proj-tc): two consumer warpgroups on the SAME 64 W rows take alternate k-blocks (in-CTA split-K); WG1's fp32
//   accumulators are added to WG0's in smem (fixed order acc0 + acc1), WG0 runs the epilogue. NW must be 1.
// CS < S (proj-tc): 2-level split-K. S = K splits; clusters of CS CTAs reduce by DSMEM push (as before); the G = S / CS (= 2)
//   cluster groups of a tile then exchange halves of their owned chunks through an L2 workspace (fp32, one release flag per
//   (tile, rank, group), bounded acquire poll, reset by the reader in-call); sum = own + other (commutative -> deterministic).
// PD 1: primary of a PDL pair (launch_dependents at entry); PD 2: secondary (launched with programmatic serialization; its
//   producer thread waits for the primary's completion at the end, so the pair completes as one).
#ifndef TCQ_STAMP
#define TCQ_STAMP 0
#endif
__device__ unsigned long long g_tcq_st[2 * 256 * 8];
DEVI uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
#define STP(i) do { if (TCQ_STAMP) g_tcq_st[((PD == 2) ? 2048 : 0) + 8 * blockIdx.x + (i)] = gtime(); } while (0)
template <int NW, int ST, int S, int NT, int KW, int CS, int PD, int QO, int UD>
__global__ void __launch_bounds__(128 * (NW * KW + 1), 1) tcq_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wq,
    __nv_bfloat16* __restrict__ out, int m, int N, int K, int NKB, float oscale, const uint8_t* __restrict__ blob,
    float* __restrict__ gws, int* __restrict__ gfl, int qbb) {
  constexpr int R = 64 * NW;
  constexpr int XB = NT * 128;
  constexpr int WB = NW * 6144;
  constexpr int STG = XB + WB;
  constexpr int J = NT / 8;
  constexpr int NA = NT / 2;
  constexpr bool PUSH = CS > 1;
  constexpr int G = S / CS;
  static_assert(S % CS == 0 && G <= 3, "S = CS, 2 CS or 3 CS");
  constexpr bool V4 = (TCQ_EPI & 2) && CS == 2 && J % 4 == 0;   // 16-B push of chunk pairs (cluster pairs, even chunks per owner)
  constexpr bool UA = UD > 0;   // 'u<D>': one-directional 2-level split-K (see the header)
  constexpr bool UF = (UD >> 7) & 1;   // 'u<D>f': pair A hands over fp32 sums in fragment order (no staging; B adds before rounding)
  static_assert(!UA || (S == 4 && CS == 2 && NW == 2 && NT == 128 && KW == 1 && PD == 0 && QO == 0), "u cfg");
  constexpr bool STM = (TCQ_EPI & 1) && CS == 2 && (G == 1 || UA);      // stmatrix staging (measured on cluster-pair routes only)
  constexpr int JS = (J + CS - 1) / CS;
  constexpr int NCT = 128 * NW;
  constexpr int RECV = CS > 1 ? (CS - 1) * JS * 128 * NW * 8 : 0;
  constexpr int QBB = tcq_qbb<NW, ST, NT, CS, QO>();
  static_assert(KW == 1 || NW == 1, "KW2 needs NW1");
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  __shared__ __align__(8) unsigned long long bars[2 * ST];
  __shared__ __align__(8) unsigned long long rbar_s, qbar_s, lbar_s;
  const uint32_t ring = (smem_u32(smem_raw) + 1023u) & ~1023u;
  const uint32_t qb = ring + ST * STG + RECV;
  const uint32_t fullb = smem_u32(&bars[0]), emptyb = smem_u32(&bars[ST]);
  const int tid = threadIdx.x, wg = tid >> 7;
  const int b = blockIdx.x;
  const int s = b % S, nt = b / S;
  const int cr = s % CS;   // cluster rank
  if (tid == 0) STP(0);
  const int QA = NKB / 4 - (UD & 63), QB = (NKB - 2 * QA) / 2;   // UA: k-blocks per CTA of pair A (s 0, 1) / pair B (s 2, 3)
  const int kb0 = UA ? (s < 2 ? s * QA : 2 * QA + (s - 2) * QB) : (s * NKB) / S;
  const int nk = UA ? (s < 2 ? QA : QB) : ((s + 1) * NKB) / S - kb0;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < ST; ++i) { mb_init(fullb + 8 * i, 1); mb_init(emptyb + 8 * i, 4 * NW); }
    if constexpr (KW == 2) mb_init(smem_u32(&qbar_s), 1);
    if constexpr (UA) mb_init(smem_u32(&lbar_s), 1);
    if constexpr (PUSH) {
      const uint32_t rb = smem_u32(&rbar_s);
      mb_init(rb, 1);
      const int nj = ((cr + 1) * J) / CS - (cr * J) / CS;
      mb_expect(rb, (uint32_t)((CS - 1) * nj * NCT * 8));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (PD == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __syncthreads();
  if constexpr (PUSH) cl_arrive();
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&tx) : "memory");
      for (int it = 0; it < nk; ++it) {
        const int slot = it % ST;
        if (it >= ST) mb_wait(emptyb + 8 * slot, ((it / ST) - 1) & 1);
        const uint32_t dst = ring + slot * STG, fb = fullb + 8 * slot;
        const int k = kb0 + it;
        if (it == 0 && KW == 2) {   // KW2: blob on its own barrier (WG1 never waits on stage 0, whose barrier is recycled)
          mb_expect(smem_u32(&qbar_s), qbb); bulk_g2s(qb, blob + (size_t)b * qbb, qbb, smem_u32(&qbar_s)); mb_expect(fb, STG);
        } else if (it == 0) { mb_expect(fb, STG + qbb); bulk_g2s(qb, blob + (size_t)b * qbb, qbb, fb); }
        else mb_expect(fb, STG);
        bulk_g2s(dst + XB, wq + ((size_t)nt * NKB + k) * WB, WB, fb);
        tma2d(dst, &tx, k * 64, 0, fb);
      }
    }
    if constexpr (UA) {   // warp 1: pair A releases its flag once its consumers stored the bf16 pair sum; pair B polls it (bounded)
      if (tid >= 32 && tid < 64) {
        int* f = gfl + nt * 2 + (s & 1);
        if (s < 2) {
          asm volatile("bar.sync 3, %0;\n" :: "n"(NCT + 32) : "memory");
          if (tid == 32) {
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            asm volatile("st.release.gpu.global.b32 [%0], %1;\n" :: "l"(f), "r"(1) : "memory");
          }
        } else if (tid == 32) {
          uint32_t fv = 0, n = 0;
          uint64_t t0 = 0;
          do {   // bounded: %globaltimer trap 2 s after the 1024th poll (pair A never waits on anyone: only a broken launch gets there)
            asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(fv) : "l"(f) : "memory");
            if ((++n & 1023u) == 0u) {
              const uint64_t t = gtime();
              if (n == 1024u) t0 = t;
              else if (t - t0 > 2000000000ull) { atomicOr(&tcq_err, 4); __trap(); }
            }
          } while (fv == 0u);
          asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" :: "l"(f), "r"(0) : "memory");   // reset for the next call
          mb_arrive(smem_u32(&lbar_s));
        }
      }
    }
    if constexpr (PD == 2) { if (tid == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
    if constexpr (PUSH) cl_wait();
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1, t = tid - 128, lane = tid & 31, warp = (tid >> 5) & 3;
    const int ct = t & 127;
    const int kpar = KW == 2 ? cw : 0, wrow = KW == 2 ? 0 : cw, tq = KW == 2 ? ct : t;
    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.f;
    uint32_t a0[16], a1[16];
    auto ldw = [&](uint32_t sbase, uint32_t* w, uint32_t pr) {
      const uint32_t ws = sbase + XB + wrow * 6144 + ct * 48;
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %12, 0;\n@p ld.shared.v4.b32 {%0,%1,%2,%3}, [%13];\n"
                   "@p ld.shared.v4.b32 {%4,%5,%6,%7}, [%13+16];\n@p ld.shared.v4.b32 {%8,%9,%10,%11}, [%13+32];\n}\n"
                   : "+r"(w[0]), "+r"(w[1]), "+r"(w[2]), "+r"(w[3]), "+r"(w[4]), "+r"(w[5]), "+r"(w[6]), "+r"(w[7]),
                     "+r"(w[8]), "+r"(w[9]), "+r"(w[10]), "+r"(w[11]) : "r"(pr), "r"(ws) : "memory");
    };
    if constexpr (TCQ_DIET != 0 && KW == 1 && QO == 0) {
      // TCQ_DIET (proj-b1, 2026-11-02): the loop below with lean state; the same LDS, decode, wgmma sequence and fp32 order
      // (bitwise-identical outputs). The smem bases are pinned in registers once (opaque asm), so the per-k-block
      // S2UR SR_CgaCtaId + ~9-op address chain and the rebuild of this thread's W address disappear; slot / phase are running
      // counters and the x descriptor is a 32-bit add on a precomputed base.
      //   bit 32: k-blocks [0, 2 ST r) unrolled by 2 ST (slot / phase compile-time -> immediate offsets), then the generic loop;
      //   bit 64: the K-record mask is consumed by a running shift (k-blocks are visited in order).
      uint32_t rb = ring, fb = fullb;
      asm volatile("" : "+r"(rb), "+r"(fb));
      uint32_t wb = rb + XB + wrow * 6144 + ct * 48;        // this thread's W words in stage 0
      uint32_t qbp = rb + ST * STG + RECV;                   // K-word blob
      uint32_t xd0 = ((rb & 0x3FFFFu) >> 4) | (1u << 16);    // x descriptor (low word) of stage 0; stage s: + s * (STG >> 4)
      asm volatile("" : "+r"(wb), "+r"(qbp), "+r"(xd0));
      uint32_t w[12], kq[8];
#pragma unroll
      for (int i = 0; i < 12; ++i) w[i] = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) kq[i] = 0x38383838u;
      unsigned long long qmask = 0ull;
      uint32_t qoff = 0;   // this thread's next override record - qbp
      auto ldw2 = [&](uint32_t ws, uint32_t pr) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %12, 0;\n@p ld.shared.v4.b32 {%0,%1,%2,%3}, [%13];\n"
                     "@p ld.shared.v4.b32 {%4,%5,%6,%7}, [%13+16];\n@p ld.shared.v4.b32 {%8,%9,%10,%11}, [%13+32];\n}\n"
                     : "+r"(w[0]), "+r"(w[1]), "+r"(w[2]), "+r"(w[3]), "+r"(w[4]), "+r"(w[5]), "+r"(w[6]), "+r"(w[7]),
                       "+r"(w[8]), "+r"(w[9]), "+r"(w[10]), "+r"(w[11]) : "r"(pr), "r"(ws) : "memory");
      };
      auto ldk2 = [&](int i) {   // K words of k-block i (called in k-block order): this thread's next record if flagged
        uint32_t has;
        if constexpr ((TCQ_DIET & 64) != 0) { has = (uint32_t)qmask & 1u; qmask >>= 1; }
        else has = i < 64 ? ((uint32_t)(qmask >> (i & 63)) & 1u) : 0u;
        const uint32_t ad = qbp + has * qoff;
        qoff += has << 5;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\nld.shared.v4.b32 {%4,%5,%6,%7}, [%8+16];\n"
                     : "=r"(kq[0]), "=r"(kq[1]), "=r"(kq[2]), "=r"(kq[3]), "=r"(kq[4]), "=r"(kq[5]), "=r"(kq[6]), "=r"(kq[7]) : "r"(ad) : "memory");
      };
      if (nk > 0) {
        mb_wait(fb, 0);
        if (t == 0) { STP(1); if (TCQ_STAMP) g_tcq_st[((PD == 2) ? 2048 : 0) + 8 * blockIdx.x + 7] = clock64(); }
        ldw2(wb, 1u);
        uint32_t m0, m1, st0, z0;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(m0), "=r"(m1), "=r"(st0), "=r"(z0) : "r"(qbp + 32 + tq * 16) : "memory");
        qmask = ((unsigned long long)m1 << 32) | m0;
        qoff = 32 + NCT * 16 + st0 * 32;
        ldk2(0);
      }
      auto mma = [&](uint32_t* a, uint32_t xs) {
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          wgr<NT>(acc, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], (0x40000040ull << 32) | (uint64_t)(xs + 2 * kk));
        wg_commit();
      };
      auto dec = [&](uint32_t* a) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) dec12k<QO>(w[3 * kk], w[3 * kk + 1], w[3 * kk + 2], a + 4 * kk, kq[2 * kk], kq[2 * kk + 1]);
      };
      // step it (as the loop below): decode the words of k-block it, load the K words of it + 1, issue the 4 wgmma of it; then,
      // if k-block it + 1 has landed (non-blocking test), load its W words before waiting for group it-1 / releasing slot it-1,
      // else after.
      int s = 0, sn = 1;   // ring slot of k-block it / it + 1
      uint32_t pn = 0;     // full-barrier phase of k-block it + 1
      auto step = [&](int it, uint32_t* a) {
        dec(a);
        ldk2(it + 1);
        const bool more = it + 1 < nk;
        const uint32_t nfb = fb + 8 * sn, nws = wb + sn * STG;
        mma(a, xd0 + (uint32_t)s * (STG >> 4));
        const uint32_t rdy = more ? mb_test(nfb, pn) : 0u;
        ldw2(nws, rdy);
        wg_wait<1>();
        if (it >= 1 && lane == 0) mb_arrive(fb + 8 * ST + 8 * (s == 0 ? ST - 1 : s - 1));
        if (more && !rdy) { mb_wait(nfb, pn); ldw2(nws, 1u); }
        s = sn;
        if (++sn == ST) { sn = 0; pn ^= 1u; }
      };
      // the same step for k-block it = 2 ST r + j with compile-time j: slot j % ST, next slot / phase constant
      auto stepc = [&](auto J, int it, uint32_t* a) {
        constexpr int j = decltype(J)::value, sl = j % ST, sx = (j + 1) % ST, sp = (j + ST - 1) % ST;
        constexpr uint32_t px = ((j + 1) / ST) & 1;
        dec(a);
        ldk2(it + 1);
        const bool more = (j + 1 < 2 * ST) || (it + 1 < nk);
        mma(a, xd0 + (uint32_t)(sl * (STG >> 4)));
        const uint32_t rdy = more ? mb_test(fb + 8 * sx, px) : 0u;
        ldw2(wb + sx * STG, rdy);
        wg_wait<1>();
        if (it >= 1 && lane == 0) mb_arrive(fb + 8 * (ST + sp));
        if (more && !rdy) { mb_wait(fb + 8 * sx, px); ldw2(wb + sx * STG, 1u); }
      };
      int it = 0;
      if constexpr ((TCQ_DIET & 32) != 0) {
        for (; it + 2 * ST <= nk; it += 2 * ST)   // ends on slot 0 / phase 0 = the generic loop's initial state
          [&]<int... J>(std::integer_sequence<int, J...>) {
            (stepc(std::integral_constant<int, J>{}, it + J, (J & 1) ? a1 : a0), ...);
          }(std::make_integer_sequence<int, 2 * ST>{});
      }
      for (; it + 1 < nk; it += 2) { step(it, a0); step(it + 1, a1); }
      if (it < nk) step(it, a0);
    } else {
    int slot = kpar, ph = 0;
    uint32_t w[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) w[i] = 0;
    uint32_t kq[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) kq[i] = 0x38383838u;
    unsigned long long qmask = 0ull;
    uint32_t qptr = 0;
    auto ldk = [&](int i) {   // K words of k-block i: this thread's next override record if flagged, else the default block
      uint32_t ad, ad1;
      if constexpr (QO == 1) {   // two 16-B halves, each its own mask bit (2 i + h)
        const uint32_t hm = i < 32 ? ((uint32_t)(qmask >> (2 * (i & 31))) & 3u) : 0u;
        ad = (hm & 1u) ? qptr : qb;
        qptr += (hm & 1u) << 4;
        ad1 = (hm & 2u) ? qptr : qb + 16;
        qptr += (hm & 2u) << 3;
      } else {
        const uint32_t has = i < 64 ? ((uint32_t)(qmask >> (i & 63)) & 1u) : 0u;
        ad = has ? qptr : qb;
        ad1 = ad + 16;
        qptr += has << 5;
      }
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\nld.shared.v4.b32 {%4,%5,%6,%7}, [%9];\n"
                   : "=r"(kq[0]), "=r"(kq[1]), "=r"(kq[2]), "=r"(kq[3]), "=r"(kq[4]), "=r"(kq[5]), "=r"(kq[6]), "=r"(kq[7]) : "r"(ad), "r"(ad1) : "memory");
    };
    if (nk > kpar) {
      mb_wait(fullb + 8 * slot, 0);
      if (t == 0) { STP(1); if (TCQ_STAMP) g_tcq_st[((PD == 2) ? 2048 : 0) + 8 * blockIdx.x + 7] = clock64(); }
      ldw(ring + slot * STG, w, 1u);
      if constexpr (KW == 2) mb_wait(smem_u32(&qbar_s), 0);
      uint32_t m0, m1, st0, z0;
      asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(m0), "=r"(m1), "=r"(st0), "=r"(z0) : "r"(qb + 32 + tq * 16) : "memory");
      qmask = ((unsigned long long)m1 << 32) | m0;
      qptr = qb + 32 + NCT * 16 + (kpar ? z0 : st0) * (QO ? 16 : 32);   // KW2: odd-k records start at word 3
      ldk(kpar);
    }
    // step it: decode the W words of k-block it (loaded during step it-1), issue its 4 wgmma; then, if k-block it+1 has
    // already landed (non-blocking test), load its words before waiting for group it-1 / releasing slot it-1, else after.
    auto step = [&](int it, uint32_t* a) {
      const uint32_t xs = ring + slot * STG;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) dec12k<QO>(w[3 * kk], w[3 * kk + 1], w[3 * kk + 2], a + 4 * kk, kq[2 * kk], kq[2 * kk + 1]);
      ldk(it + KW);
      const int pslot = slot >= KW ? slot - KW : slot - KW + ST;
      int nslot = slot + KW, nph = ph;
      if (nslot >= ST) { nslot -= ST; nph ^= 1; }
      const uint32_t nxs = ring + nslot * STG, nfb = fullb + 8 * nslot;
      const bool more = it + KW < nk;
      const uint64_t d0 = sdesc(xs);
      wg_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgr<NT>(acc, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], d0 + 2 * kk);
      wg_commit();
      const uint32_t rdy = more ? mb_test(nfb, nph) : 0u;
      ldw(nxs, w, rdy);
      wg_wait<1>();
      if (it >= KW && lane == 0) mb_arrive(emptyb + 8 * pslot);
      if (more && !rdy) { mb_wait(nfb, nph); ldw(nxs, w, 1u); }
      slot = nslot; ph = nph;
    };
    int it = kpar;
    for (; it + KW < nk; it += 2 * KW) { step(it, a0); step(it + KW, a1); }
    if (it < nk) step(it, a0);
    }
    wg_wait<0>();
    if (t == 0) { STP(2); if (TCQ_STAMP) g_tcq_st[((PD == 2) ? 2048 : 0) + 8 * blockIdx.x + 7] = clock64() - g_tcq_st[((PD == 2) ? 2048 : 0) + 8 * blockIdx.x + 7]; }
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] *= oscale;   // exact 2^-d before any bf16 partial
    if constexpr (KW == 2) {   // in-CTA combine: WG1 -> smem [NA][128] fp32 above the staging area, WG0 adds (acc0 + acc1)
      asm volatile("bar.sync 2, 256;\n" ::: "memory");   // both WGs past the mainloop: every stage landed and was read
      const uint32_t xch = ring + ((NT * (R * 2 + 16) + 1023) & ~1023) + ct * 4;
      if (cw == 1) {
#pragma unroll
        for (int i = 0; i < NA; ++i) asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(xch + i * 512), "f"(acc[i]) : "memory");
      }
      asm volatile("bar.sync 2, 256;\n" ::: "memory");
      if (cw == 1) return;
#pragma unroll
      for (int i = 0; i < NA; ++i) { float v; asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(xch + i * 512) : "memory"); acc[i] += v; }
    }
#pragma unroll
    for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(acc[i]) :: "memory");
    const int g = lane >> 2, q = lane & 3;
    const int r0 = wrow * 64 + warp * 16 + g;
    constexpr int SP = R * 2 + 16;
    const uint32_t stg = ring;
    auto put = [&](int jl, float v0, float v1, float v2, float v3) {
      const uint32_t base = stg + (8 * jl + 2 * q) * SP + r0 * 2;
      const unsigned short h0 = __bfloat16_as_ushort(__float2bfloat16_rn(v0));
      const unsigned short h1 = __bfloat16_as_ushort(__float2bfloat16_rn(v1));
      const unsigned short h2 = __bfloat16_as_ushort(__float2bfloat16_rn(v2));
      const unsigned short h3 = __bfloat16_as_ushort(__float2bfloat16_rn(v3));
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(base), "h"(h0) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(base + SP), "h"(h1) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(base + 16), "h"(h2) : "memory");
      asm volatile("st.shared.u16 [%0], %1;\n" :: "r"(base + SP + 16), "h"(h3) : "memory");
    };
    // TCQ_EPI & 1: stmatrix.trans staging. Matrix (chunk jl, half h) = W rows wrow*64 + 16 warp + 8 h + 0..7 x tokens 8 jl + 0..7;
    //   stored transposed: smem row = token, 8 consecutive W rows (16 B). Lane L addresses row L & 7 of matrix L >> 3.
    const int mi = lane >> 3, mk = lane & 7;
    auto put2 = [&](int jl, const float* va, const float* vb) {
      const uint32_t a = stg + (8 * (jl + (mi >> 1)) + mk) * SP + (wrow * 64 + warp * 16 + 8 * (mi & 1)) * 2;
      stm4t(a, pack2(va[0], va[1]), pack2(va[2], va[3]), pack2(vb[0], vb[1]), pack2(vb[2], vb[3]));
    };
    auto put1 = [&](int jl, const float* va) {
      const uint32_t a = stg + (8 * jl + mk) * SP + (wrow * 64 + warp * 16 + 8 * (mi & 1)) * 2;
      stm2t(a, pack2(va[0], va[1]), pack2(va[2], va[3]));
    };
    auto flush = [&](int ja, int jb) {
      bar_cons<NW>();
      constexpr int CPT = R / 8;
      const int ntok = 8 * (jb - ja), nch = ntok * CPT;
      for (int i = t; i < nch; i += NCT) {
        const int tl = i / CPT, ch = i - tl * CPT;
        const int tok = 8 * ja + tl;
        uint4 v;
        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tl * SP + ch * 16));
        if (tok < m) *reinterpret_cast<uint4*>(out + (size_t)tok * N + nt * R + 8 * ch) = v;
      }
    };
    bar_cons<NW>();
    if (t == 0) STP(3);
    if constexpr (PUSH || G > 1) {   // CS = 1 with G > 1: no cluster level, L2 exchange only
      auto epi = [&](auto SSc) {
        constexpr int SA = decltype(SSc)::value, SS = SA % CS, CG = SA / CS;
        constexpr int ja = (SS * J) / CS, jb = ((SS + 1) * J) / CS, W = jb - ja;
        const uint32_t recv = ring + ST * STG, rb = smem_u32(&rbar_s);
        uint4 wv[4];
        float uL[W][4];
        if constexpr (CS > 1) {
        cl_wait();
#pragma unroll
        for (int j = 0; j < J; ++j) {
          int e = 0;
#pragma unroll
          for (int ee = 1; ee < CS; ++ee) if ((ee * J) / CS <= j) e = ee;
          if (e != SS) {
            const int src = (SS < e) ? SS : SS - 1;
            const int jl = j - (e * J) / CS;
            if constexpr (V4) {
              if (!(jl & 1)) {   // chunk pair (jl, jl + 1) of the same owner e (JS even, owners' ranges start even)
                const uint32_t la = recv + ((src * (JS / 2) + jl / 2) * NCT + t) * 16;
                st_async4(mapa(la, e), mapa(rb, e), pack2(acc[4 * j], acc[4 * j + 1]), pack2(acc[4 * j + 2], acc[4 * j + 3]),
                          pack2(acc[4 * j + 4], acc[4 * j + 5]), pack2(acc[4 * j + 6], acc[4 * j + 7]));
              }
            } else {
              const uint32_t la = recv + ((src * JS + jl) * NCT + t) * 8;
              st_async2(mapa(la, e), mapa(rb, e), pack2(acc[4 * j], acc[4 * j + 1]), pack2(acc[4 * j + 2], acc[4 * j + 3]));
            }
          }
        }
        if constexpr (UA && UF && CG == 1) {   // pair B ('f'): A's fp32 sums of my chunks, thread-fragment order
          mb_wait(smem_u32(&lbar_s), 0);
#pragma unroll
          for (int jj = 0; jj < W; ++jj)
            asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(uL[jj][0]), "=f"(uL[jj][1]), "=f"(uL[jj][2]), "=f"(uL[jj][3])
                         : "l"(gws + ((size_t)((nt * 2 + SS) * W + jj) * NCT + t) * 4) : "memory");
        }
        if constexpr (UA && !UF && CG == 1) {   // pair B: A's bf16 sum of my tokens (flag seen by warp 1), same layout as the flush below
          mb_wait(smem_u32(&lbar_s), 0);
          const __nv_bfloat16* wsb = reinterpret_cast<const __nv_bfloat16*>(gws);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int i = t + r * NCT, tl = i / (R / 8), ch = i - tl * (R / 8), tok = 8 * ja + tl;
            wv[r] = make_uint4(0u, 0u, 0u, 0u);
            if (tok < m) asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(wv[r].x), "=r"(wv[r].y), "=r"(wv[r].z), "=r"(wv[r].w)
                                      : "l"(wsb + (size_t)tok * N + nt * R + 8 * ch) : "memory");
          }
        }
        mb_wait_cl(rb, 0);
        if (t == 0) STP(4);
        }
        float vv[W][4];
        if constexpr (V4) {   // v4 layout: one 16-B load per (chunk pair, peer); same fixed sp order
#pragma unroll
          for (int jj = 0; jj < W; jj += 2) {
            const int j = ja + jj;
#pragma unroll
            for (int c = 0; c < 8; ++c) vv[jj + c / 4][c % 4] = 0.f;
#pragma unroll
            for (int sp = 0; sp < CS; ++sp) {
              if (sp == SS) {
#pragma unroll
                for (int c = 0; c < 8; ++c) vv[jj + c / 4][c % 4] += acc[4 * j + c];
                continue;
              }
              const int src = (sp < SS) ? sp : sp - 1;
              const uint32_t la = recv + ((src * (JS / 2) + jj / 2) * NCT + t) * 16;
              uint32_t u[4]; asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(u[0]), "=r"(u[1]), "=r"(u[2]), "=r"(u[3]) : "r"(la) : "memory");
#pragma unroll
              for (int c = 0; c < 4; ++c) { vv[jj + c / 2][2 * (c % 2)] += bf_lo(u[c]); vv[jj + c / 2][2 * (c % 2) + 1] += bf_hi(u[c]); }
            }
          }
        } else {
#pragma unroll
        for (int jj = 0; jj < W; ++jj) {
          const int j = ja + jj;
          float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
          for (int sp = 0; sp < CS; ++sp) {
            if (sp == SS) { v0 += acc[4 * j]; v1 += acc[4 * j + 1]; v2 += acc[4 * j + 2]; v3 += acc[4 * j + 3]; continue; }
            const int src = (sp < SS) ? sp : sp - 1;
            const uint32_t la = recv + ((src * JS + jj) * NCT + t) * 8;
            uint32_t u0, u1; asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(u0), "=r"(u1) : "r"(la) : "memory");
            v0 += bf_lo(u0); v1 += bf_hi(u0); v2 += bf_lo(u1); v3 += bf_hi(u1);
          }
          vv[jj][0] = v0; vv[jj][1] = v1; vv[jj][2] = v2; vv[jj][3] = v3;
        }
        }
        if constexpr (G == 1 || UA) {
          if constexpr (UA && UF && CG == 0) {   // pair A ('f'): fp32 sums of my chunks -> L2 in thread-fragment order, bar 3
#pragma unroll
            for (int jj = 0; jj < W; ++jj)
              asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(gws + ((size_t)((nt * 2 + SS) * W + jj) * NCT + t) * 4),
                           "f"(vv[jj][0]), "f"(vv[jj][1]), "f"(vv[jj][2]), "f"(vv[jj][3]) : "memory");
            asm volatile("bar.arrive 3, %0;\n" :: "n"(NCT + 32) : "memory");
          } else {
          if constexpr (UA && UF) {   // pair B ('f'): fixed order (pair B sum) + (pair A sum), one rounding
#pragma unroll
            for (int jj = 0; jj < W; ++jj)
#pragma unroll
              for (int c = 0; c < 4; ++c) vv[jj][c] += uL[jj][c];
          }
#pragma unroll
          if constexpr (STM) {
#pragma unroll
            for (int jj = 0; jj + 1 < W; jj += 2) put2(jj, vv[jj], vv[jj + 1]);
            if constexpr (W & 1) put1(W - 1, vv[W - 1]);
          } else {
#pragma unroll
            for (int jj = 0; jj < W; ++jj) put(jj, vv[jj][0], vv[jj][1], vv[jj][2], vv[jj][3]);
          }
          if (t == 0) STP(5);
          if constexpr (UA && !UF) {   // pair A -> L2 workspace + bar 3 (warp 1 releases the flag); pair B -> out with A's sum added
            static_assert(8 * W * (R / 8) == 4 * NCT, "u flush");
            bar_cons<NW>();
            __nv_bfloat16* dst = CG ? out : reinterpret_cast<__nv_bfloat16*>(gws);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
              const int i = t + r * NCT, tl = i / (R / 8), ch = i - tl * (R / 8), tok = 8 * ja + tl;
              uint4 v;
              asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(stg + tl * SP + ch * 16));
              if constexpr (CG == 1) {
                v.x = pack2(bf_lo(v.x) + bf_lo(wv[r].x), bf_hi(v.x) + bf_hi(wv[r].x)); v.y = pack2(bf_lo(v.y) + bf_lo(wv[r].y), bf_hi(v.y) + bf_hi(wv[r].y));
                v.z = pack2(bf_lo(v.z) + bf_lo(wv[r].z), bf_hi(v.z) + bf_hi(wv[r].z)); v.w = pack2(bf_lo(v.w) + bf_lo(wv[r].w), bf_hi(v.w) + bf_hi(wv[r].w));
              }
              if (tok < m) *reinterpret_cast<uint4*>(dst + (size_t)tok * N + nt * R + 8 * ch) = v;
            }
            if constexpr (CG == 0) asm volatile("bar.arrive 3, %0;\n" :: "n"(NCT + 32) : "memory");
          } else flush(ja, jb);
          if (t == 0) STP(6);
          }
        } else {   // cross-cluster level: group CG owns chunks [ja + o0, ja + o1) of this rank's range; blocks (tile, rank, dst, src)
          constexpr int o0 = (CG * W) / G, o1 = ((CG + 1) * W) / G, WM = (W + G - 1) / G;
          const size_t tr = (size_t)(nt * CS + SS) * G;
#pragma unroll
          for (int og = 0; og < G; ++og) {
            if (og == CG) continue;
            float* dst = gws + ((tr + og) * G + CG) * (NCT * WM * 4);
#pragma unroll
            for (int jj = (og * W) / G; jj < ((og + 1) * W) / G; ++jj)
              asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "l"(dst + ((size_t)(jj - (og * W) / G) * NCT + t) * 4),
                           "f"(vv[jj][0]), "f"(vv[jj][1]), "f"(vv[jj][2]), "f"(vv[jj][3]) : "memory");
          }
          bar_cons<NW>();
          if (t == 0) {
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
            for (int og = 0; og < G; ++og)
              if (og != CG) asm volatile("st.release.gpu.global.b32 [%0], %1;\n" :: "l"(gfl + (tr + og) * G + CG), "r"(1) : "memory");
#pragma unroll
            for (int og = 0; og < G; ++og) {
              if (og == CG) continue;
              int* f = gfl + (tr + CG) * G + og;
              uint32_t fv = 0, n = 0;
              uint64_t t0 = 0;
              do {   // bounded: %globaltimer trap 2 s after the 1024th poll (every CTA is co-resident: 1 CTA / SM, grid <= SMs)
                asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(fv) : "l"(f) : "memory");
                if ((++n & 1023u) == 0u) {
                  const uint64_t t = gtime();
                  if (n == 1024u) t0 = t;
                  else if (t - t0 > 2000000000ull) { atomicOr(&tcq_err, 4); __trap(); }
                }
              } while (fv == 0u);
              asm volatile("st.relaxed.gpu.global.b32 [%0], %1;\n" :: "l"(f), "r"(0) : "memory");   // reset for the next call
            }
          }
          bar_cons<NW>();
#pragma unroll
          for (int jj = o0; jj < o1; ++jj) {
            float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
#pragma unroll
            for (int sg = 0; sg < G; ++sg) {   // fixed group order
              if (sg == CG) { v0 += vv[jj][0]; v1 += vv[jj][1]; v2 += vv[jj][2]; v3 += vv[jj][3]; continue; }
              const float* src = gws + ((tr + CG) * G + sg) * (NCT * WM * 4) + ((size_t)(jj - o0) * NCT + t) * 4;
              float q0, q1, q2, q3;
              asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3) : "l"(src) : "memory");
              v0 += q0; v1 += q1; v2 += q2; v3 += q3;
            }
            put(jj - o0, v0, v1, v2, v3);
          }
          flush(ja + o0, ja + o1);
        }
      };
      [&]<int... I>(std::integer_sequence<int, I...>) {
        ((s == I ? (epi(std::integral_constant<int, I>{}), 0) : 0), ...);
      }(std::make_integer_sequence<int, S>{});
    } else {
      if constexpr (STM) {
#pragma unroll
        for (int j = 0; j + 1 < J; j += 2) put2(j, acc + 4 * j, acc + 4 * j + 4);
        if constexpr (J & 1) put1(J - 1, acc + 4 * (J - 1));
      } else {
#pragma unroll
        for (int j = 0; j < J; ++j) put(j, acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      }
      flush(0, J);
    }
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_enc = nullptr;
static CUtensorMap mkmap(const void* ptr, uint64_t rows, uint64_t cols, uint32_t brows) {
  if (!g_enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_enc, cudaEnableDefault, &q);
    TORCH_CHECK(g_enc != nullptr, "no cuTensorMapEncodeTiled");
  }
  CUtensorMap mp;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t str[1] = {cols * 2};
  cuuint32_t box[2] = {64, brows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_enc(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
  return mp;
}
template <int NW, int ST, int S, int NT, int KW, int CS, int PD, int QO, int UD>
static void launch_t(const CUtensorMap& tx, const uint8_t* wq, __nv_bfloat16* out, int m, int N, int K, int NKB, float osc,
                     const uint8_t* blob, float* gws, int* gfl, int rows, cudaStream_t st, int64_t blob_bytes) {
  constexpr int J = NT / 8, JS = (J + CS - 1) / CS;
  constexpr int RECV = CS > 1 ? (CS - 1) * JS * 128 * NW * 8 : 0;
  constexpr int QBB = tcq_qbb<NW, ST, NT, CS, QO>();
  constexpr int SMEM = ST * (NT * 128 + NW * 6144) + 1024 + RECV + QBB;
  static_assert(SMEM + 1024 <= 232448, "smem");
  static_assert(KW == 1 || ST * (NT * 128 + NW * 6144) >= ((NT * (64 * NW * 2 + 16) + 1023) & ~1023) + NT * 256, "KW2 xch");
  auto kern = tcq_kernel<NW, ST, S, NT, KW, CS, PD, QO, UD>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); init = true; }
  cudaLaunchConfig_t cfg = {};
  const int grid = (rows / (64 * NW)) * S;
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(128 * (NW * KW + 1)); cfg.dynamicSmemBytes = SMEM; cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (CS > 1) { at[na].id = cudaLaunchAttributeClusterDimension; at[na].val.clusterDim.x = CS; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1; ++na; }
  if (PD == 2) { at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[na].val.programmaticStreamSerializationAllowed = 1; ++na; }
  cfg.attrs = at; cfg.numAttrs = na;
  const int qbb = (int)(blob_bytes / grid);
  TORCH_CHECK(qbb >= 32 + 128 * NW * 16 && qbb <= QBB && qbb % 16 == 0 && (int64_t)qbb * grid == blob_bytes, "tcq blob size");
  cudaLaunchKernelEx(&cfg, kern, tx, wq, out, m, N, K, NKB, osc, blob, gws, gfl, qbb);
}
torch::Tensor tcq_st() {
  auto o = torch::empty({2 * 256 * 8}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(o.data_ptr(), g_tcq_st, sizeof(unsigned long long) * 2 * 256 * 8);
  return o;
}
void tcq(torch::Tensor x, torch::Tensor wq, torch::Tensor out, torch::Tensor blob, torch::Tensor gw, int64_t NW, int64_t ST, int64_t S, int64_t NT, int64_t KW, int64_t CS, int64_t PD, int64_t QO, int64_t UD, double osc, int64_t rows, int64_t col0) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);   // N = output row stride; rows = W rows of this launch at column col0
  const int NKB = K / 64;
  CUtensorMap tx = mkmap(x.data_ptr(), m, K, (uint32_t)NT);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const uint8_t* w = (const uint8_t*)wq.data_ptr();
  __nv_bfloat16* o = (__nv_bfloat16*)out.data_ptr() + col0;
  const uint8_t* bl = (const uint8_t*)blob.data_ptr();
  int* gfl = (int*)gw.data_ptr(); float* gws = (float*)gw.data_ptr() + 4096;   // flags [0, 4096) ints, then the fp32 workspace
#define TC(nw, stg, s, nt, kw, cs, pd, qo, ud) else if (NW == nw && ST == stg && S == s && NT == nt && KW == kw && CS == cs && PD == pd && QO == qo && UD == ud) launch_t<nw, stg, s, nt, kw, cs, pd, qo, ud>(tx, w, o, m, N, K, NKB, (float)osc, bl, gws, gfl, (int)rows, st, (int64_t)blob.numel());
  if (0) {}
  TCQ_INSTS
  else TORCH_CHECK(false, "tcq cfg not instantiated");
}
int64_t tcq_err_get() { int v = 0, z = 0; cudaMemcpyFromSymbol(&v, tcq_err, sizeof(int)); cudaMemcpyToSymbol(tcq_err, &z, sizeof(int)); return v; }
"""
_tcq_mods = {}
_tcq_STAMP = 0   # proj-tc r4: 1 = %globaltimer stamps into g_tcq_st (read with tcq_st(); research only)
_tcq_EPI = 3     # proj-tc r4: 1 = stmatrix.trans staging, 2 = 16-B split-K push for cluster pairs (bitwise-identical outputs)
_tcq_DIET = 65   # proj-b1 TCQ-DIET: lean consumer loop for KW 1 / QO 0 routes (bitwise-identical outputs; 0 = previous loop)
_tcq_EXACT = True   # True: decoded A operands = the ORIGINAL bf16 bits (hi = (p & 0x87) + K); False: OR decode on 2^d-rebiased values


def _tcq_parse(cfg):
    """'w<NW>s<ST>k<S>[n<NT>][x<KW>][c<CS>][p<PD>][o<QO>]' (NT = token tile 8/16/32/64/128, default 128; KW 2 = two WGs on alternate
    k-blocks; CS = cluster size, default S; CS = S/2 = 2-level split-K with an L2 exchange between the two cluster groups of a tile;
    QO 1 = exact OR decode with half records, proj-codec r7; u<D>[f] = one-directional 2-level split-K (proj-tc r8): pair A D k-blocks
    per CTA shorter than pair B, f = fp32 hand-over)."""
    import re
    a, b, c, d, e, f, g, h, u, uf = re.match(r"w(\d+)s(\d+)k(\d+)(?:n(\d+))?(?:x(\d+))?(?:c(\d+))?(?:p(\d+))?(?:o(\d+))?(?:u(\d+)(f)?)?$", cfg).groups()
    return int(a), int(b), int(c), int(d or 128), int(e or 1), int(f or c), int(g or 0), int(h or 0), int(u or 0) + (128 if uf else 0)


def _tcq_build(insts):
    key = (tuple(sorted(set(insts))), _tcq_EPI, _tcq_STAMP, _tcq_EXACT, _tcq_DIET)
    if key not in _tcq_mods:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        wgr = "#include <type_traits>\ntemplate <int NT> DEVI void wgr(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db);\n"
        for nt in sorted({c[3] for c in key[0]}):
            nr = nt // 2
            regs = ", ".join(f"%{i}" for i in range(nr))
            cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
            wgr += (f"template <> DEVI void wgr<{nt}>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {{\n"
                    f" asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nr+5}, 0;\\n\"\n"
                    f"  \"wgmma.mma_async.sync.aligned.m64n{nt}k16.f32.bf16.bf16 {{{regs}}}, {{%{nr}, %{nr+1}, %{nr+2}, %{nr+3}}}, %{nr+4}, p, 1, 1, 0;\\n}}\\n\"\n"
                    f"  : {cons} : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db), \"r\"(1));\n}}\n")
        src = ("#define TCQ_EXACT 1\n" if _tcq_EXACT else "#define TCQ_EXACT 0\n") + ("#define TCQ_STAMP %d\n#define TCQ_EPI %d\n#define TCQ_DIET %d\n" % (_tcq_STAMP, _tcq_EPI, _tcq_DIET)) + _tcq_CUDA
        src = src.replace("WGR_DEFS", wgr).replace("TCQ_INSTS", "\n  ".join("TC(%d, %d, %d, %d, %d, %d, %d, %d, %d)" % c for c in key[0]))
        _tcq_mods[key] = load_inline(name="tcq_" + hashlib.sha1(src.encode()).hexdigest()[:12], cpp_sources=
                                     "void tcq(torch::Tensor x, torch::Tensor wq, torch::Tensor out, torch::Tensor blob, torch::Tensor gw, int64_t NW, int64_t ST, int64_t S, int64_t NT, int64_t KW, int64_t CS, int64_t PD, int64_t QO, int64_t UD, double osc, int64_t rows, int64_t col0);\ntorch::Tensor tcq_st(); int64_t tcq_err_get();",
                                     cuda_sources=src, functions=["tcq", "tcq_st", "tcq_err_get"], verbose=False,
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"])
    return _tcq_mods[key]


def _tcq_gw(N, NW, S, NT, CS, dev, UD=0):
    """flags (4096 int32, zero; reset in-call by the readers) + fp32 exchange workspace of the 2-level split-K."""
    NTL, NCT, J = N // (64 * NW), 128 * NW, NT // 8
    G = S // CS
    nf = NTL * CS * G * G * NCT * ((J // CS + G - 1) // G) * 4 if G > 1 else 0
    if UD:   # 'u': pair A's bf16 sums, same layout as the output [128, N]; 'u..f': fp32 sums [tile][half][8 chunks][NCT][4]
        nf = 128 * N if UD & 128 else 64 * N
    assert NTL * CS * G * G < 4095
    return _tcq_torch.zeros(4096 + nf, dtype=_tcq_torch.int32, device=dev)


def _tcq_hrec(NW, ST, NT, CS):
    """QO 1 half-record cap per CTA (mirror of tcq_hrec<> in the kernel source: the smem left next to the ring, <= 1024)."""
    J = NT // 8
    JS = (J + CS - 1) // CS
    RECV = (CS - 1) * JS * 128 * NW * 8 if CS > 1 else 0
    return min(1024, (232448 - 2048 - ST * (NT * 128 + NW * 6144) - RECV - 32 - 128 * NW * 16) // 16)


def _tcq_pack_o(w, NW, S, KW=1, HREC=574):
    """QO 1 pack (proj-codec r7): exact OR form, window e 112..127, HALF records. Returns (wq, blob, 1.0) or None (nk > 32 or more than
    HREC flagged halves in a CTA)."""
    torch = _tcq_torch
    N, K = w.shape
    R, NCT = 64 * NW, 128 * NW
    if w.dtype != torch.bfloat16 or N % R or K % 64:
        return None
    NTL, KB = N // R, K // 64
    bnd = [(si * KB) // S for si in range(S + 1)]
    if max(bnd[i + 1] - bnd[i] for i in range(S)) > 32:
        return None
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    v = bits.view(NTL, NW, 4, 2, 8, KB, 4, 2, 4, 2).permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).reshape(-1, 8)
    s, e, mt = (v >> 15) & 1, (v >> 7) & 255, v & 127
    h = e >> 1
    inw = (h >= 56) & (h <= 63)
    ci = torch.where(inw, h - 56, torch.zeros_like(h))
    kbyte_ = torch.where(inw, torch.full_like(h, 56), h)
    low = ((e & 1) << 7) | mt
    DEF = 0x38383838
    la = low[:, 0] | (low[:, 1] << 8) | (low[:, 2] << 16) | (low[:, 3] << 24)
    lb = low[:, 4] | (low[:, 5] << 8) | (low[:, 6] << 16) | (low[:, 7] << 24)
    p = torch.zeros_like(la)
    for i in range(4):
        p |= ((s[:, i] << 7) | ci[:, i] | (s[:, 4 + i] << 3) | (ci[:, 4 + (i + 1) % 4] << 4)) << (8 * i)
    wq = torch.stack([la, lb, p], 1).to(torch.int32).contiguous().view(torch.uint8).reshape(-1)
    kb_ = kbyte_.to(torch.int64)
    ka = kb_[:, 0] | (kb_[:, 1] << 8) | (kb_[:, 2] << 16) | (kb_[:, 3] << 24)
    kbw = kb_[:, 4] | (kb_[:, 5] << 8) | (kb_[:, 6] << 16) | (kb_[:, 7] << 24)
    kw = torch.stack([ka, kbw], 1).view(NTL, KB, NCT, 2, 4)
    nt_i, kb_i, t_i, h_i = torch.nonzero((kw != DEF).any(-1), as_tuple=True)
    NC, QBW = NTL * S, (32 + NCT * 16 + HREC * 16) // 4
    eb = torch.zeros((NC, QBW), dtype=torch.int64)
    eb[:, 0:8] = DEF
    if nt_i.numel():
        kb_c, nt_c, t_c, h_c = kb_i.cpu(), nt_i.cpu(), t_i.cpu(), h_i.cpu()
        sidx = torch.bucketize(kb_c, torch.tensor(bnd[1:-1], dtype=torch.long), right=True) if S > 1 else torch.zeros_like(kb_c)
        it = kb_c - torch.tensor(bnd, dtype=torch.long)[sidx]
        cta = nt_c * S + sidx
        recs = kw[nt_i, kb_i, t_i, h_i].cpu()
        par = it % 2 if KW == 2 else torch.zeros_like(it)   # KW2: per thread, even-k records first, then odd-k
        order = torch.argsort(((cta * NCT + t_c) * 2 + par) * 64 + it * 2 + h_c, stable=True)
        cta, t_c, it, h_c, recs, par = cta[order], t_c[order], it[order], h_c[order], recs[order], par[order]
        cnt = torch.bincount(cta, minlength=NC)
        if int(cnt.max()) > HREC or int(it.max()) >= 32:
            return None
        cst = torch.zeros(NC + 1, dtype=torch.long)
        cst[1:] = torch.cumsum(cnt, 0)
        ridx = torch.arange(cta.numel()) - cst[cta]
        key = cta * NCT + t_c
        mask = torch.zeros(NC * NCT, dtype=torch.int64)
        mask.index_put_((key,), torch.ones_like(it) << (2 * it + h_c), accumulate=True)
        tc = torch.bincount(key, minlength=NC * NCT).view(NC, NCT)
        ev = torch.bincount(key[par == 0], minlength=NC * NCT).view(NC, NCT)
        mask = mask.view(NC, NCT)
        eb[:, 8:8 + 4 * NCT:4] = mask & 0xFFFFFFFF
        eb[:, 9:8 + 4 * NCT:4] = (mask >> 32) & 0xFFFFFFFF
        eb[:, 10:8 + 4 * NCT:4] = torch.cumsum(tc, 1) - tc
        if KW == 2:   # odd-k first record = even first + number of even-k records
            eb[:, 11:8 + 4 * NCT:4] = torch.cumsum(tc, 1) - tc + ev
        col = 8 + 4 * NCT + ridx[:, None] * 4 + torch.arange(4)[None, :]
        eb[cta[:, None].expand(-1, 4), col] = recs
        eb = eb[:, :(32 + NCT * 16 + int(cnt.max()) * 16) // 4]   # copy only the largest CTA's records (qbb = blob bytes / CTAs)
    else:
        eb = eb[:, :(32 + NCT * 16) // 4]
    eb = torch.where(eb >= 2 ** 31, eb - 2 ** 32, eb).to(torch.int32).to(w.device).contiguous().view(torch.uint8).reshape(-1)
    return wq, eb, 1.0


def _tcq_pack(w, NW, S, KW=1, UD=0):
    """Lossless S12Q pack of bf16 W [N, K] (see the header). Returns (wq uint8, blob uint8 [CTAs * QBB], oscale) or None if
    some weight is not encodable (denormal, |w| >= 1, or more than 128 override records in a CTA)."""
    torch = _tcq_torch
    N, K = w.shape
    R, NCT = 64 * NW, 128 * NW
    if w.dtype != torch.bfloat16 or N % R or K % 64:
        return None
    NTL, KB = N // R, K // 64
    bits = w.view(torch.int16).to(torch.int32) & 0xFFFF
    emax = int(((bits >> 7) & 255).max().item())
    v = bits.view(NTL, NW, 4, 2, 8, KB, 4, 2, 4, 2).permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).reshape(-1, 8)
    s, e, mt = (v >> 15) & 1, (v >> 7) & 255, v & 127
    if _tcq_EXACT:
        # exact bits: hi7 = e >> 1 = c3 + K; default K = kd (window e in [2 kd, 2 kd + 15] contains e_max); others: c3 = 0, K = e >> 1
        d = 0
        kd = max(0, (emax - 14) >> 1)
        h = e >> 1
        inw = (h >= kd) & (h <= kd + 7)
        ci = torch.where(inw, h - kd, torch.zeros_like(h))
        kbyte_ = torch.where(inw, torch.full_like(h, kd), h)
        low = ((e & 1) << 7) | mt
        DEF = kd * 0x01010101
    else:
        d = 126 - emax
        zero = (e == 0) & (mt == 0)
        E = torch.where(zero, torch.zeros_like(e), e + d)
        if d < 0 or not bool(((E >= 1) | zero).all()) or bool(((e == 0) & (mt != 0)).any()):
            return None
        c, u = E & 15, E >> 4
        low, ci = ((c & 1) << 7) | mt, c >> 1
        kbyte_ = u << 3
        DEF = 0x38383838
    la = low[:, 0] | (low[:, 1] << 8) | (low[:, 2] << 16) | (low[:, 3] << 24)
    lb = low[:, 4] | (low[:, 5] << 8) | (low[:, 6] << 16) | (low[:, 7] << 24)
    p = torch.zeros_like(la)
    for i in range(4):
        p |= ((s[:, i] << 7) | ci[:, i] | (s[:, 4 + i] << 3) | (ci[:, 4 + (i + 1) % 4] << 4)) << (8 * i)
    wq = torch.stack([la, lb, p], 1).to(torch.int32).contiguous().view(torch.uint8).reshape(-1)
    kb_ = kbyte_.to(torch.int64)
    ka = kb_[:, 0] | (kb_[:, 1] << 8) | (kb_[:, 2] << 16) | (kb_[:, 3] << 24)
    kbw = kb_[:, 4] | (kb_[:, 5] << 8) | (kb_[:, 6] << 16) | (kb_[:, 7] << 24)
    kw = torch.stack([ka, kbw], 1).view(NTL, KB, NCT, 8)
    nt_i, kb_i, t_i = torch.nonzero((kw != DEF).any(-1), as_tuple=True)
    bnd = [(si * KB) // S for si in range(S + 1)]
    if UD:   # 'u': pair A quarters QA = KB/4 - D blocks, pair B the rest
        QA = KB // 4 - (UD & 63)
        bnd = [0, QA, 2 * QA, 2 * QA + (KB - 2 * QA) // 2, KB]
    NC, QBW = NTL * S, (32 + NCT * 16 + 128 * 32) // 4
    eb = torch.zeros((NC, QBW), dtype=torch.int64)
    eb[:, 0:8] = DEF
    if nt_i.numel():
        kb_c, nt_c, t_c = kb_i.cpu(), nt_i.cpu(), t_i.cpu()
        sidx = torch.bucketize(kb_c, torch.tensor(bnd[1:-1], dtype=torch.long), right=True) if S > 1 else torch.zeros_like(kb_c)
        it = kb_c - torch.tensor(bnd, dtype=torch.long)[sidx]
        cta = nt_c * S + sidx
        recs = kw[nt_i, kb_i, t_i].cpu()
        par = it % 2 if KW == 2 else torch.zeros_like(it)   # KW2: per thread, even-k records first, then odd-k
        order = torch.argsort((cta * NCT + t_c) * 128 + par * 64 + it, stable=True)
        cta, t_c, it, recs = cta[order], t_c[order], it[order], recs[order]
        cnt = torch.bincount(cta, minlength=NC)
        if int(cnt.max()) > 128 or int(it.max()) >= 64:
            return None
        cst = torch.zeros(NC + 1, dtype=torch.long)
        cst[1:] = torch.cumsum(cnt, 0)
        ridx = torch.arange(cta.numel()) - cst[cta]
        key = cta * NCT + t_c
        mask = torch.zeros(NC * NCT, dtype=torch.int64)
        mask.index_put_((key,), torch.ones_like(it) << it, accumulate=True)
        tc = torch.bincount(key, minlength=NC * NCT).view(NC, NCT)
        mask = mask.view(NC, NCT)
        eb[:, 8:8 + 4 * NCT:4] = mask & 0xFFFFFFFF
        eb[:, 9:8 + 4 * NCT:4] = (mask >> 32) & 0xFFFFFFFF
        eb[:, 10:8 + 4 * NCT:4] = torch.cumsum(tc, 1) - tc
        if KW == 2:   # odd-k first record = even first + number of even-k records
            ev = ((mask & 0x5555555555555555).view(-1, 1) >> torch.arange(64).view(1, -1)) & 1
            eb[:, 11:8 + 4 * NCT:4] = torch.cumsum(tc, 1) - tc + ev.sum(1).view(NC, NCT)
        col = 8 + 4 * NCT + ridx[:, None] * 8 + torch.arange(8)[None, :]
        eb[cta[:, None].expand(-1, 8), col] = recs
    eb = torch.where(eb >= 2 ** 31, eb - 2 ** 32, eb).to(torch.int32).to(w.device).contiguous().view(torch.uint8).reshape(-1)
    return wq, eb, 2.0 ** (-d)


def _tcq_parts(cfg):
    """cfg = one launch 'w..' or a PDL pair 'A/<r>/B' (A = primary on W rows [0, r), B = secondary on rows [r, N), B launched with
    programmatic stream serialization right after A; A has p1, B p2: B runs on the SMs A leaves free and completes after A)."""
    if "/" in cfg:
        a, r, b = cfg.split("/")
        return [(0, int(r), a), (int(r), None, b)]
    return [(0, None, cfg)]


def _tcq_launch(st, x, out, parts):
    for (r0, r1, NW, ST, S, NT, KW, CS, PD, wq, blob, osc, gw, QO, UD) in parts:
        st["mod"].tcq(x, wq, out, blob, gw, NW, ST, S, NT, KW, CS, PD, QO, UD, osc, r1 - r0, r0)


def _tcq_unit_prepare(weights, routes):
    """routes: [(layer, lo, hi, cfg)], cfg 'w<NW>s<ST>k<S>[n<NT>][x<KW>][c<CS>][p<PD>]' or a pair 'A/<rows>/B', 1 <= lo <= hi <= NT.
    Packs W (S12Q), builds the kernels and checks each route at m = hi: rel err vs fp64 < 4e-3, one-hot rows (+-1, +-bf16 max,
    2^-126; random and out-of-window columns) bit-exact, deterministic, exchange flags back to 0; raises on failure (the PI layer
    then serves the previous route)."""
    torch = _tcq_torch
    mod = _tcq_build([_tcq_parse(c) for r in routes for (_, _, c) in _tcq_parts(r[3])])
    st = {"mod": mod, "r": {}}
    for ly, lo, hi, cfg in routes:
        assert ly in ("qkv_gate", "o", "pooler", "unpooler"), ly
        w = weights[ly]
        n = 1024 if (ly == "unpooler" and hi <= 8) else w.shape[0]
        w = w[:n].contiguous()
        parts = []
        for r0, r1, pc in _tcq_parts(cfg):
            r1 = n if r1 is None else r1
            NW, ST, S, NT, KW, CS, PD, QO, UD = _tcq_parse(pc)
            assert 1 <= lo <= hi <= NT and 0 <= r0 < r1 <= n, (ly, lo, hi, r0, r1)
            KB = w.shape[1] // 64
            assert not UD or (NW == 2 and NT == 128 and S == 4 and CS == 2 and KW == 1 and PD == 0 and QO == 0 and r0 == 0 and r1 == n
                              and KB % 4 == 0 and (UD & 63) < KB // 4 and KB // 4 + (UD & 63) <= 64), (ly, pc)
            pk = _tcq_pack_o(w[r0:r1].contiguous(), NW, S, KW, _tcq_hrec(NW, ST, NT, CS)) if QO else _tcq_pack(w[r0:r1].contiguous(), NW, S, KW, UD)
            if pk is None:
                raise RuntimeError(f"_tcq_ {ly}: weights not S12Q-encodable")
            parts.append((r0, r1, NW, ST, S, NT, KW, CS, PD, pk[0], pk[1], pk[2], _tcq_gw(r1 - r0, NW, S, NT, CS, w.device, UD), QO, UD))
        assert parts[0][0] == 0 and parts[-1][1] == n and all(parts[i][1] == parts[i + 1][0] for i in range(len(parts) - 1))
        st["r"][(ly, cfg)] = (n, parts)
        m, K = hi, w.shape[1]
        g = torch.Generator(device=w.device).manual_seed(77 + m)
        x = torch.randn(m, K, generator=g, device=w.device).to(torch.bfloat16)
        out, o2 = (torch.empty(m, n, dtype=torch.bfloat16, device=w.device) for _ in range(2))
        _tcq_launch(st, x, out, parts)
        _tcq_launch(st, x, o2, parts)
        ref = x.double() @ w.double().t()
        rel = float((out.double() - ref).norm() / ref.norm())
        e = (w.view(torch.int16).to(torch.int32) >> 7) & 255
        low = torch.nonzero((e < int(e.max()) - 14).any(0)).flatten()
        cols = torch.cat([torch.randint(K, (m,), generator=g, device=w.device), low[torch.randperm(low.numel(), device=w.device)[:m]]])
        amps = torch.tensor([1.0, -1.0, 3.3895313892515355e38, -3.3895313892515355e38, 2.0 ** -126], device=w.device)
        ok = bool(torch.isfinite(out).all()) and rel < 4e-3 and bool((out == o2).all())
        for c0 in range(0, cols.numel(), m):
            cc = cols[c0:c0 + m]
            r = torch.arange(cc.numel(), device=w.device)
            a = amps[(r + c0) % 5]
            xp = torch.zeros(m, K, dtype=torch.bfloat16, device=w.device)
            xp[r, cc] = a.to(torch.bfloat16)
            _tcq_launch(st, xp, out, parts)
            E = (a[:, None] * w.float()[:, cc].t()).to(torch.bfloat16)
            Y = out[:cc.numel()]
            ok = ok and bool(((Y.view(torch.int16) == E.view(torch.int16)) | ((Y == 0) & (E == 0))).all())
        ok = ok and all(bool((pp[12][:4096] == 0).all()) for pp in parts)
        if not ok:
            raise RuntimeError(f"_tcq_ self-check failed {ly} m{m} {cfg}: rel {rel:.2e}")
        torch.cuda.synchronize()
        if mod.tcq_err_get() != 0:
            raise RuntimeError(f"_tcq_ {ly} {cfg}: a bounded wait timed out in the self-check (unit dropped)")
    torch.cuda.synchronize()
    return st


def _tcq_unit_run(data, st, cfg):
    x = data["x"]
    m, ly = x.shape[0], data["config"]["layer"]
    ent = st["r"].get((ly, cfg))
    if ent is None or ent[0] != data["config"]["n"] or m < 1 or m > min(p[5] for p in ent[1]) or x.dtype != _tcq_torch.bfloat16:
        return None
    out = _tcq_torch.empty(m, ent[0], dtype=_tcq_torch.bfloat16, device=x.device)
    _tcq_launch(st, x if x.is_contiguous() else x.contiguous(), out, ent[1])
    return out
# ---- unit _q32_ (proj-int 2026-10-31 r2; v2 23:31Z adds the pooler, cluster pair; v3 proj-codec 2026-11-01 r4: S12Q escapes): qkv / pooler m18..32 on moe-d16's decode-layer U32 v2 machinery (t8sg S12 codec decoded into wgmma A
#   registers, B = x) applied to a COLUMN-PERMUTED W: k = 16s+8q+2t+e <-> 16t+8q+2s+e inside every 64-block, so the codec decodes into
#   STANDARD m64k16 A fragments and x comes straight from a TMA map (128B swizzle). Cluster of 3 CTAs per 64-row tile (K split 22/21/21
#   stages of 128 K, 108 CTAs), 4 WGs = (K chunk, stage parity), fixed-order DSMEM reduce -> deterministic. Lossless (pure permutation +
#   the _dsg_ S12 codec with exact XOR escapes, lists split by step parity). One-hot identity check vs the original W in prepare.
#   proj-int/r2/t_q32.py A/B (judge-style, okc-h200-2): qkv m32 10.08 vs q3c 10.59 us, m24 10.08 vs 10.50; pooler (cfg c2 = cluster
#   pair, K split 32/32) m32 14.30 vs smwz 14.62, m24 14.18 vs w5e 17.18 (r2/t_p32c.py).
#   v3 (proj-codec S12Q): no escape lists / XOR patch loop. The decode hi = (p & 0x87) + K takes its K bytes per (thread, step)
#   from smem: the CTA's default block (0x36 everywhere) or, for the few (thread, step) units holding an out-of-window weight, the
#   thread's next override record (8 K words; per-thread step mask + first-record index). An escape's slot stores its TRUE low byte
#   and sign with code 0, its K byte = its true e >> 1, so every decoded A operand is the original bf16 bit pattern; branch-free.
_q32_SRC = r"""#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <string.h>
__device__ int q32_err;
#ifndef UMODE
#define UMODE 0
#endif
#define CWS 12288
#define XCH 4096
#define CSSB (CWS+2*XCH)
#define URING 9
#define UHDR 1024
#define USMEM (UHDR+URING*CSSB)
#define QMAXB 24576
#define RCVO (USMEM+QMAXB)
#define QSM (RCVO+16384)
#define TXB (((UMODE&8)?0:CWS)+((UMODE&2)?0:2*XCH))
__device__ __forceinline__ uint32_t sa(const void*p){return (uint32_t)__cvta_generic_to_shared(p);}
__device__ __forceinline__ void bar_init(uint32_t b,int c){asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"::"r"(b),"r"(c):"memory");}
__device__ __forceinline__ void expect_tx(uint32_t b,uint32_t tx){asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"::"r"(b),"r"(tx):"memory");}
__device__ __forceinline__ void arrive(uint32_t b){asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"::"r"(b):"memory");}
__device__ __forceinline__ void bwait(uint32_t b,uint32_t par){for(int i=0;i<(1<<21);++i){uint32_t ok;asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(ok):"r"(b),"r"(par):"memory");if(ok)return;}atomicOr(&q32_err,1);}
__device__ __forceinline__ void bulk(uint32_t dst,const void*src,uint32_t n,uint32_t bar){asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"::"r"(dst),"l"(src),"r"(n),"r"(bar):"memory");}
__device__ __forceinline__ void bulkw(uint32_t dst,const void*src,uint32_t n,uint32_t bar){uint64_t pe;asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;":"=l"(pe));asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"::"r"(dst),"l"(src),"r"(n),"r"(bar),"l"(pe):"memory");}
__device__ __forceinline__ void lds4(uint32_t a,uint32_t*v){asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];":"=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]):"r"(a));}
__device__ __forceinline__ void wgm16(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
 " wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));}
__device__ __forceinline__ void wgm(float*d,uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,uint64_t desc){asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
 " wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]):"r"(a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc));}
__device__ __forceinline__ void tma2(uint32_t dst,const CUtensorMap*tm,int k,int r,uint32_t bar){asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"::"r"(dst),"l"((uint64_t)tm),"r"(k),"r"(r),"r"(bar):"memory");}
__device__ __forceinline__ void csync(){asm volatile("barrier.cluster.arrive.release.aligned;\n barrier.cluster.wait.acquire.aligned;":::"memory");}
__device__ __forceinline__ void fop(float*d){
#pragma unroll
 for(int a=0;a<16;++a)asm volatile("":"+f"(d[a])::"memory");}
__device__ __forceinline__ void cdec(uint32_t a,uint32_t*d,uint32_t ka){
 uint32_t la[4],lb[4],pp[4],kk[8];lds4(a,la);lds4(a+512,lb);lds4(a+1024,pp);lds4(ka,kk);lds4(ka+16,kk+4);
#pragma unroll
 for(int i=0;i<4;++i){const uint32_t ha=(pp[i]&0x87878787u)+kk[i],rt=__funnelshift_l(pp[i],pp[i],4),hb=(rt&0x87878787u)+kk[4+i];
  d[i]=__byte_perm(la[i],ha,0x5140);d[4+i]=__byte_perm(la[i],ha,0x7362);d[8+i]=__byte_perm(lb[i],hb,0x5140);d[12+i]=__byte_perm(lb[i],hb,0x7362);}}
// Q32c = Q32b templated on the cluster size: QCL 3 = qkv (K split 22/21/21), QCL 2 = pooler (32/32) | Q32b: escape lists split by step parity (ev2 [gx][wk][wr][u&1][lane][4]) | Q32: qkv m<=32. Cluster of 3 CTAs = one 64-row tile, K split 22/21/21 stages of 128 K; per CTA = U32 v2 (producer warp, 4 WGs = chunk c x
// stage parity, m64n32k16 RS-wgmma on the S12 codec of a column-permuted W, x by TMA 128B swizzle); WG partials summed in smem, ranks 1/2
// push 64x32 fp32 partials into rank 0 (DSMEM), rank 0 adds P0+P1+P2 in fixed order, bf16 out.
template<int QCL,int WKT,int KU,int NT=32> __global__ void __launch_bounds__(544,1) q32_gemm(const uint8_t*__restrict__ wq,const uint8_t*__restrict__ qb,const __grid_constant__ CUtensorMap xm,__nv_bfloat16*out,int M,int N,long long sstr,int qbs){
 extern __shared__ __align__(1024) uint8_t sm[];
 const uint32_t txb=((UMODE&8)?0u:(uint32_t)CWS)+((UMODE&2)?0u:(uint32_t)(2*NT*128));
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,tile=blockIdx.x/QCL,rank=blockIdx.x%QCL;const uint32_t bars=sa(sm),ring=sa(sm+UHDR);
 constexpr int NST=WKT*KU/2,GXB=WKT*3072;
 const int lo=(QCL==3&&NST==64)?(rank==0?0:(rank==1?22:43)):rank*(NST/QCL),ns=(QCL==3&&NST==64)?(rank==0?22:21):NST/QCL;
 constexpr bool OS=(QCL==1&&NST<=URING);
 if(tid==(OS?512:0)){for(int i=0;i<URING;++i){bar_init(bars+i*8,1);bar_init(bars+(URING+i)*8,256);}bar_init(bars+2*URING*8,1);bar_init(bars+(2*URING+1)*8,1);if(rank==0)expect_tx(bars+(2*URING+1)*8,(uint32_t)((QCL-1)*8192));asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
  asm volatile("prefetch.tensormap [%0];"::"l"((uint64_t)&xm):"memory");
  if(OS){expect_tx(bars+2*URING*8,(uint32_t)qbs);
#pragma unroll
   for(int j=0;j<NST;++j)expect_tx(bars+j*8,txb);
   bulk(sa(sm+USMEM),qb+(size_t)blockIdx.x*qbs,(uint32_t)qbs,bars+2*URING*8);
   const uint8_t*w0=wq+(size_t)(2*tile)*GXB;
#pragma unroll
   for(int j=0;j<NST;++j){const uint8_t*ws=w0+(size_t)(j%KU)*sstr+(j/KU)*6144;const uint32_t st=ring+j*CSSB;
    if(!(UMODE&8)){bulkw(st,ws,6144,bars+j*8);bulkw(st+6144,ws+GXB,6144,bars+j*8);}
    const int k0=(2*(j/KU))*(KU*64)+(j%KU)*64;if(!(UMODE&2)){tma2(st+CWS,&xm,k0,0,bars+j*8);tma2(st+CWS+XCH,&xm,k0+KU*64,0,bars+j*8);}}}}
 __syncthreads();
 if constexpr(QCL>1)asm volatile("barrier.cluster.arrive.relaxed.aligned;":::"memory");
 if(warp==16){
  if(!OS&&lane==0){
   expect_tx(bars+2*URING*8,(uint32_t)qbs);bulk(sa(sm+USMEM),qb+(size_t)blockIdx.x*qbs,(uint32_t)qbs,bars+2*URING*8);
   const uint8_t*w0=wq+(size_t)(2*tile)*GXB;
   for(int j=0;j<ns;++j){const int s=lo+j,slot=j%URING;const uint8_t*ws=w0+(size_t)(s%KU)*sstr+(s/KU)*6144;
    if(j>=URING)bwait(bars+(URING+slot)*8,((j/URING)&1)^1);
    const uint32_t st=ring+slot*CSSB;expect_tx(bars+slot*8,txb);
    if(!(UMODE&8)){bulkw(st,ws,6144,bars+slot*8);bulkw(st+6144,ws+GXB,6144,bars+slot*8);}
    const int k0=(2*(s/KU))*(KU*64)+(s%KU)*64;if(!(UMODE&2)){tma2(st+CWS,&xm,k0,0,bars+slot*8);tma2(st+CWS+XCH,&xm,k0+KU*64,0,bars+slot*8);}}}
  asm volatile("bar.sync 1, 544;":::"memory");
  if constexpr(QCL>1)asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
 }else{
  float acc[16];
#pragma unroll
  for(int a=0;a<16;++a)acc[a]=0.f;
  fop(acc);
  const int rb=warp&3,c=(warp>>2)&1,par=warp>>3,wg=warp>>2,gxl=rb>>1,wr=rb&1;uint32_t A[16];
  const uint32_t qs=sa(sm+USMEM);bwait(bars+2*URING*8,0);
  const uint32_t mq=*(const uint32_t*)(sm+USMEM+32+4*tid),qm=mq&0xFFFFu,qf=mq>>16;
  const uint32_t ao=(uint32_t)(gxl*4+wr)*1536+lane*16+c*3072,xo=CWS+c*XCH;
  const uint64_t dhi=((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);
#pragma unroll 1
  for(int j=par;j<ns;j+=2){
   const int slot=j%URING;bwait(bars+slot*8,(j/URING)&1);const uint32_t wa=ring+slot*CSSB,xa=wa+xo;
   const uint32_t jj=(uint32_t)j>>1,ka=((qm>>jj)&1u)?qs+2080u+32u*(qf+(uint32_t)__popc(qm&((1u<<jj)-1u))):qs;
   cdec(wa+ao,A,ka);
   fop(acc);
   asm volatile("wgmma.fence.sync.aligned;":::"memory");
   const uint64_t d0=dhi|(uint64_t)((xa&0x3FFFF)>>4);
#pragma unroll
   for(int i=0;i<4;++i)if(!(UMODE&1)){if(NT==16)wgm16(acc,A[i],A[4+i],A[8+i],A[12+i],d0+2*i);else wgm(acc,A[i],A[4+i],A[8+i],A[12+i],d0+2*i);}
   asm volatile("wgmma.commit_group.sync.aligned;":::"memory");
   asm volatile("wgmma.wait_group.sync.aligned 0;":::"memory");fop(acc);
   if(!OS)arrive(bars+(URING+slot)*8);}
  float*red=(float*)(sm+UHDR);float*rcv=(float*)(sm+RCVO);
  asm volatile("bar.sync 1, 544;":::"memory");
  if(wg){
#pragma unroll
   for(int a=0;a<16;++a)red[(wg-1)*2048+a*128+rb*32+lane]=acc[a];}
  asm volatile("bar.sync 2, 512;":::"memory");
  if(wg==0){
#pragma unroll
   for(int a=0;a<16;++a)acc[a]+=(red[a*128+rb*32+lane]+red[2048+a*128+rb*32+lane])+red[4096+a*128+rb*32+lane];}
  if constexpr(QCL>1)asm volatile("barrier.cluster.wait.acquire.aligned;":::"memory");
  if(wg==0&&rank){uint32_t ra,rbr;const uint32_t la=sa(rcv)+((rank-1)*2048+(rb*32+lane)*4)*4;asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(ra):"r"(la),"r"(0));
   asm volatile("mapa.shared::cluster.u32 %0, %1, %2;":"=r"(rbr):"r"(bars+(2*URING+1)*8),"r"(0));
#pragma unroll
   for(int a=0;a<16;a+=4)asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"::"r"(ra+(uint32_t)a*512),"f"(acc[a]),"f"(acc[a+1]),"f"(acc[a+2]),"f"(acc[a+3]),"r"(rbr):"memory");}
  if(rank==0&&wg==0&&QCL>1){const uint32_t rbb=bars+(2*URING+1)*8;uint32_t ok=0;for(int i=0;i<(1<<21)&&!ok;++i)asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n }\n":"=r"(ok):"r"(rbb):"memory");if(!ok)atomicOr(&q32_err,2);}
  if(rank==0){
   __nv_bfloat16*epi=(__nv_bfloat16*)(sm+UHDR+65536);
   if(wg==0){const int g=lane>>2,t=lane&3,th=rb*32+lane;
#pragma unroll
    for(int a=0;a<16;a+=4){const float4 r1=QCL>1?*(const float4*)(rcv+(a>>2)*512+th*4):make_float4(0.f,0.f,0.f,0.f),r2=QCL>2?*(const float4*)(rcv+2048+(a>>2)*512+th*4):make_float4(0.f,0.f,0.f,0.f);
     const float v1[4]={r1.x,r1.y,r1.z,r1.w},v2[4]={r2.x,r2.y,r2.z,r2.w};
#pragma unroll
     for(int q=0;q<4;++q){const int aa=a+q,nt=aa>>2,qq=aa&1,hh=(aa>>1)&1;const int tk=8*nt+2*t+qq,row=16*rb+g+8*hh;epi[tk*64+row]=__float2bfloat16_rn(QCL>2?(acc[aa]+v1[q])+v2[q]:(QCL>1?acc[aa]+v1[q]:acc[aa]));}}}
   asm volatile("bar.sync 2, 512;":::"memory");
   if(tid<256){const int tk=tid>>3,cc=tid&7;if(tk<M)*(uint4*)(out+(size_t)tk*N+tile*64+cc*8)=*(const uint4*)(epi+tk*64+cc*8);}}}}
typedef CUresult (*q32_enc_fn)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,const cuuint64_t*,const cuuint64_t*,const cuuint32_t*,const cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);
static q32_enc_fn q32_fn=nullptr;
int q32_setup(){
 cudaDriverEntryPointQueryResult q;void*p=nullptr;
 if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&p,12000,cudaEnableDefault,&q)!=cudaSuccess||q!=cudaDriverEntryPointSuccess||!p)return -1;
 q32_fn=(q32_enc_fn)p;int r=(int)cudaFuncSetAttribute(q32_gemm<3,4,32>,cudaFuncAttributeMaxDynamicSharedMemorySize,QSM);if(r)return r;r=(int)cudaFuncSetAttribute(q32_gemm<1,2,32>,cudaFuncAttributeMaxDynamicSharedMemorySize,QSM);if(r)return r;r=(int)cudaFuncSetAttribute(q32_gemm<1,2,8>,cudaFuncAttributeMaxDynamicSharedMemorySize,QSM);if(r)return r;r=(int)cudaFuncSetAttribute(q32_gemm<1,2,32,16>,cudaFuncAttributeMaxDynamicSharedMemorySize,QSM);if(r)return r;return (int)cudaFuncSetAttribute(q32_gemm<2,4,32>,cudaFuncAttributeMaxDynamicSharedMemorySize,QSM);}
int q32_run(int64_t wq,int64_t qb,int64_t x,int64_t out,int M,int N,int K,int64_t stream,int64_t sstr,int qcl,int qbs){
 if(!q32_fn||M<1||M>32||!((K==8192&&(qcl==2||qcl==3))||((K==4096||K==1024)&&qcl==1))||N%64||qbs<2080||qbs>QMAXB||(qbs&15))return -5;
 CUtensorMap tm;memset(&tm,0,sizeof(tm));
 cuuint64_t gd[2]={(cuuint64_t)K,(cuuint64_t)M};cuuint64_t gs[1]={(cuuint64_t)K*2};cuuint32_t bx[2]={64,(cuuint32_t)((qcl==1&&K==4096&&M<=16)?16:32)};cuuint32_t es[2]={1,1};
 if(q32_fn(&tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)x,gd,gs,bx,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS)return -7;
 cudaLaunchAttribute at[1];at[0].id=cudaLaunchAttributeClusterDimension;at[0].val.clusterDim.x=qcl;at[0].val.clusterDim.y=1;at[0].val.clusterDim.z=1;
 cudaLaunchConfig_t cfg={};cfg.gridDim=dim3(N/64*qcl);cfg.blockDim=dim3(544);cfg.dynamicSmemBytes=QSM;cfg.stream=(cudaStream_t)stream;cfg.attrs=at;cfg.numAttrs=1;
 if(qcl==1&&K==4096&&M<=16)q32_gemm<1,2,32,16><<<N/64,544,QSM,(cudaStream_t)stream>>>((const uint8_t*)wq,(const uint8_t*)qb,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,qbs);
 else if(qcl==1&&K==1024)q32_gemm<1,2,8><<<N/64,544,QSM,(cudaStream_t)stream>>>((const uint8_t*)wq,(const uint8_t*)qb,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,qbs);
 else if(qcl==1)q32_gemm<1,2,32><<<N/64,544,QSM,(cudaStream_t)stream>>>((const uint8_t*)wq,(const uint8_t*)qb,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,qbs);
 else if(qcl==3)cudaLaunchKernelEx(&cfg,q32_gemm<3,4,32>,(const uint8_t*)wq,(const uint8_t*)qb,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,qbs);
 else cudaLaunchKernelEx(&cfg,q32_gemm<2,4,32>,(const uint8_t*)wq,(const uint8_t*)qb,tm,(__nv_bfloat16*)out,M,N,(long long)sstr,qbs);return (int)cudaGetLastError();}
int q32_err_get(){int v=0,z=0;cudaMemcpyFromSymbol(&v,q32_err,sizeof(int));cudaMemcpyToSymbol(q32_err,&z,sizeof(int));return v;}
"""
_q32_MOD = [None]
def _q32_build():
    if _q32_MOD[0] is None:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}a"
        m = load_inline("q32v_" + hashlib.sha256(_q32_SRC.encode()).hexdigest()[:12],
                        "#include <pybind11/pybind11.h>\n#include <stdint.h>\nint q32_setup();\nint q32_run(int64_t,int64_t,int64_t,int64_t,int,int,int,int64_t,int64_t,int,int);\nint q32_err_get();\n",
                        cuda_sources=_q32_SRC, functions=["q32_setup", "q32_run", "q32_err_get"],
                        extra_cuda_cflags=["-O3", "-std=c++17", f"-gencode=arch=compute_{arch},code=sm_{arch}"], extra_ldflags=["-lcuda"],
                        no_implicit_headers=True, with_pytorch_error_handling=False)
        r = m.q32_setup()
        if r != 0:
            raise RuntimeError(f"_q32_ setup {r}")
        _q32_MOD[0] = m
    return _q32_MOD[0]
def _q32_colperm(w):
    n, k = w.shape
    return w.view(n, k // 64, 4, 2, 4, 2).permute(0, 1, 4, 3, 2, 5).contiguous().view(n, k)
def _q32_s12q(wq, ev, GX, sstr, qcl, KU=32, WK=4):
    """S12Q: turn the _dsg_ stream + XOR escape lists (u<<26 | reg<<22 | half<<21 | (bits ^ 0x3600)) into an escape-free stream
    (escape slot = its true low byte and sign, code 0) + per-CTA blobs [8 default K words | 512 thread words (step mask | first
    record << 16) | records of 8 K words]. Returns (wq', blob uint8, qbs)."""
    dev = wq.device
    nct = (GX // 2) * qcl
    e = ev.view(-1).to(torch.int64) & 0xFFFFFFFF
    idx = torch.nonzero(e != 0xFFFFFFFF, as_tuple=True)[0]
    e = e[idx]
    lst = idx // 4
    lane, g = lst % 32, lst // 32
    gx, wk, wr = g // (2 * WK), (g // 2) % WK, g % 2
    tile, gxl, p, c = gx // 2, gx % 2, wk // 2, wk % 2
    u, reg, h, t = e >> 26, (e >> 22) & 15, (e >> 21) & 1, (e & 0xFFFF) ^ 0x3600
    assert u.numel() == 0 or int(u.max()) < KU
    s = KU * p + u
    if qcl == 1:
        rank = torch.zeros_like(s)
        lo = rank
    elif qcl == 3:
        rank = (s >= 22).to(torch.int64) + (s >= 43).to(torch.int64)
        lo = torch.where(rank == 0, 0, torch.where(rank == 1, 22, 43))
    else:
        rank = s // KU
        lo = rank * KU
    j = s - lo
    tid = ((j & 1) * 8 + c * 4 + gxl * 2 + wr) * 32 + lane
    jj = j >> 1
    assert (jj < 16).all()
    cta = tile * qcl + rank
    i, b = reg & 3, 2 * ((reg >> 2) & 1) + h
    ao = (gxl * 4 + wr) * 1536 + lane * 16 + c * 3072
    ws = 2 * tile * (WK * 3072) + (s % KU) * sstr + (s // KU) * 6144
    def gaddr(off):
        return ws + off + torch.where(off >= 6144, WK * 3072 - 6144, 0)
    isb = reg >= 8
    lo_off = gaddr(ao + 4 * i + torch.where(isb, 512, 0)) + b          # byte offset of the low byte
    pp_off = gaddr(ao + 1024 + 4 * i)                                  # byte offset of the code word
    w8 = wq.view(torch.uint8).clone()
    assert (w8[lo_off] == 0).all(), "escape slot not empty"
    w8[lo_off] = (t & 0xFF).to(torch.uint8)
    w32 = w8.view(torch.int32)
    sg = (t >> 15) & 1
    sbit = torch.where(isb, 8 * b + 3, 8 * b + 7)                      # ha sign = bit 8b+7, hb sign = bit 8b+3 (rotl 4)
    pv = w32[pp_off // 4].to(torch.int64) & 0xFFFFFFFF
    cbits = torch.where(isb, (8 * b - 4) % 32, 8 * b)                  # code bits of the slot (must be 0)
    assert ((pv >> cbits) & 7 == 0).all(), "escape code not 0"
    # several escapes can share a code word: OR the sign bits per word
    one = torch.zeros(w32.numel(), dtype=torch.int64, device=dev)
    one.index_put_((pp_off // 4,), sg << sbit, accumulate=True)
    w32v = (w32.to(torch.int64) & 0xFFFFFFFF) | one
    w32 = torch.where(w32v >= 2 ** 31, w32v - 2 ** 32, w32v).to(torch.int32)
    # override records: one per (cta, tid, jj)
    key = (cta * 512 + tid) * 16 + jj
    uk, inv = torch.unique(key, sorted=True, return_inverse=True)
    nr = uk.numel()
    rec = torch.full((max(nr, 1), 32), 0x36, dtype=torch.int64, device=dev)
    rec[inv, torch.where(isb, 4 + i, i) * 4 + b] = (t >> 8) & 0x7F
    ucta, utid, ujj = uk // (512 * 16), (uk // 16) % 512, uk % 16
    ncta_rec = torch.bincount(ucta, minlength=nct)
    nrmax = int(ncta_rec.max()) if nr else 0
    qbs = (32 + 2048 + 32 * nrmax + 15) // 16 * 16
    if qbs > 24576:
        raise RuntimeError(f"_q32_ S12Q: {nrmax} override records in one CTA")
    blob = torch.zeros((nct, qbs), dtype=torch.uint8, device=dev)
    blob[:, :32] = 0x36
    cstart = torch.cumsum(ncta_rec, 0) - ncta_rec
    ridx = torch.arange(nr, device=dev) - cstart[ucta]                 # record index within its CTA (sorted by tid, jj)
    mask = torch.zeros((nct, 512), dtype=torch.int64, device=dev)
    mask.index_put_((ucta, utid), torch.ones_like(ujj) << ujj, accumulate=True)
    # first record of each thread = the smallest ridx among its records
    fmin = torch.full((nct * 512,), 1 << 20, dtype=torch.int64, device=dev)
    fmin.scatter_reduce_(0, ucta * 512 + utid, ridx, reduce="amin")
    first = torch.where(fmin.view(nct, 512) == (1 << 20), 0, fmin.view(nct, 512))
    tw = (mask & 0xFFFF) | (first << 16)
    blob[:, 32:2080] = torch.stack([(tw >> (8 * q)) & 0xFF for q in range(4)], -1).view(nct, 2048).to(torch.uint8)
    if nr:
        rb8 = rec[:nr].to(torch.uint8)
        pos = 2080 + 32 * ridx
        for q in range(32):
            blob[ucta, pos + q] = rb8[:, q]
    return w32.view(torch.uint8), blob.view(-1).contiguous(), qbs
def _q32_launch(L, x, out):
    return L["mod"].q32_run(L["wq"].data_ptr(), L["qb"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], L["n"], L["k"],
                            torch.cuda.current_stream().cuda_stream, L["sstr"], L["qcl"], L["qbs"])
def _q32_unit_prepare(weights, routes):
    """routes (layer, lo, hi, cfg): cfg 'c3' (qkv_gate: cluster of 3), 'c2' (pooler: cluster pair) or 'c1' (unpooler: no cluster,
    K 4096); 1 <= lo <= hi <= 32."""
    mod = _q32_build()
    st = {}
    for ly, lo, hi, cfg in routes:
        assert (ly, cfg) in (("qkv_gate", "c3"), ("pooler", "c2"), ("unpooler", "c1"), ("o", "c1")) and 1 <= lo <= hi <= 32, (ly, lo, hi, cfg)
        if ly in st:
            continue
        w = weights[ly]
        n = w.shape[0]
        assert tuple(w.shape) == {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096), "o": (8192, 1024)}[ly] and w.dtype == torch.bfloat16 and w.is_cuda
        K = w.shape[1]
        wp = _q32_colperm(w)
        WK = 2 if K in (4096, 1024) else 4
        L = _dsg_Layer(wp, dict(R=1, WR=2, WK=WK, XLD=2))
        del wp
        assert (L.c["R"], L.c["WR"], L.c["WK"], L.GX, L.KU, L.N, L.K) == (1, 2, WK, n // 32, 8 if K == 1024 else 32, n, K)
        qcl = {"c3": 3, "c2": 2, "c1": 1}[cfg]
        wq2, qb, qbs = _q32_s12q(L.wq, L.ev, L.GX, 4 * L.SSTR, qcl, L.KU, WK)
        S = {"mod": mod, "wq": wq2, "qb": qb, "qbs": qbs, "sstr": 4 * L.SSTR, "n": n, "k": K, "qcl": qcl}
        del L
        eye = torch.eye(K, dtype=torch.bfloat16, device=w.device)
        out = torch.empty((32, n), dtype=torch.bfloat16, device=w.device)
        bad = torch.zeros((), dtype=torch.int64, device=w.device)
        for k0 in range(0, K, 32):
            if _q32_launch(S, eye[k0:k0 + 32], out) != 0:
                raise RuntimeError("_q32_ launch failed")
            bad += (out.view(torch.int16) != w[:, k0:k0 + 32].t().contiguous().view(torch.int16)).sum()
        del eye
        if int(bad) != 0:
            raise RuntimeError(f"_q32_ identity check failed {ly}: {int(bad)}")
        torch.cuda.synchronize()
        if mod.q32_err_get() != 0:
            raise RuntimeError(f"_q32_ {ly}: a bounded wait timed out in the self-check (unit dropped)")
        st[ly] = S
    torch.cuda.synchronize()
    return st
def _q32_unit_run(data, st, cfg):
    x = data["x"]
    m = x.shape[0]
    L = st.get(data["config"]["layer"])
    if L is None or not 1 <= m <= 32 or x.dtype != torch.bfloat16 or data["config"]["n"] != L["n"] or x.shape[1] != L["k"]:
        return None
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.contiguous().clone()
    out = torch.empty((m, L["n"]), dtype=torch.bfloat16, device=x.device)
    if _q32_launch(L, x, out) != 0:
        return None
    return out
# ---- PI layer (proj-int integration head, 2026-10-31): per-(layer, m) units from the proj team, INSIDE the _pg_ guard (a unit that
#   fails the guard at some m is dropped there -> the previous route serves). Each unit: _PI_PREP[pre](weights, routes) -> unit
#   state, _PI_RUN[pre](data, unit_state, cfg) -> out (or None = fall through). Routes: (pre, layer, lo, hi, cfg); knob = the entry.
_PI_BASE_PREPARE, _PI_BASE_KERNEL, _PI_BASE_ROUTE, _PI_BASE_GEMM = prepare, kernel_fn, route, gemm
_PI_ROUTES = [('_q32_', 'unpooler', 16, 16, 'c1'), ('_q32_', 'o', 32, 32, 'c1'), ('_q32_', 'unpooler', 17, 32, 'c1'), ('_q32_', 'qkv_gate', 18, 32, 'c3'), ('_q32_', 'pooler', 18, 32, 'c2'), ('_tcq_', 'unpooler', 128, 128, 'w2s7k2n128'), ('_rm_', 'router', 97, 128, 'n128s16t'), ('_tcg_', 'qkv_gate', 128, 128, 'n64s8k3dvzg'), ('_dsg_', 'qkv_gate', 8, 8, 'r1w1k8x2'), ('_tcq_', 'pooler', 128, 128, 'w2s7k4n128c2u4')]
_PI_PREP = {'_dsg_': _dsg_unit_prepare, '_tcg_': _tcg_unit_prepare, '_rm_': _rm_unit_prepare, '_tcq_': _tcq_unit_prepare, '_q32_': _q32_unit_prepare}
_PI_RUN = {'_dsg_': _dsg_unit_run, '_tcg_': _tcg_unit_run, '_rm_': _rm_unit_run, '_tcq_': _tcq_unit_run, '_q32_': _q32_unit_run}
_PI_N = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
def _pi_route(layer, m):
 for pre, ly, lo, hi, cfg in _PI_ROUTES:
  if ly == layer and lo <= m <= hi:
   return pre, cfg
 return None
def prepare(weights):
 st = {"base": _PI_BASE_PREPARE(weights), "units": {}, "unit_errors": {}}
 for pre, prep in _PI_PREP.items():
  mine = [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in _PI_ROUTES if p == pre]
  if not mine:
   continue
  try:
   st["units"][pre] = prep(weights, mine)
  except Exception as e:
   st["unit_errors"][pre] = f"{type(e).__name__}: {e}"[:300]
 if st["unit_errors"]:
  print("[PI] unit_errors", st["unit_errors"], flush=True)
 return st
def kernel_fn(data, state):
 r = _pi_route(data["config"]["layer"], data["x"].shape[0])
 if r is not None and r[0] in state["units"]:
  out = _PI_RUN[r[0]](data, state["units"][r[0]], r[1])
  if out is not None:
   return out
 return _PI_BASE_KERNEL(data, state["base"])
def route(layer, m):
 r = _pi_route(layer, m)
 return ("PI:" + r[0]) if r is not None else str(_PI_BASE_ROUTE(layer, m))
def gemm(state, layer, x, n=None):
 if "units" not in state or "base" not in state:
  return _PI_BASE_GEMM(state, layer, x, n)
 m = x.shape[0]
 if n is None:
  n = 1024 if (layer == "unpooler" and m <= 8) else _PI_N[layer]
 return kernel_fn({"x": x, "config": {"m": m, "n": n, "k": x.shape[1], "layer": layer}}, state)
import torch.nn.functional as _pg_F
_PG_INNER_PREPARE = prepare
_PG_INNER_KERNEL = kernel_fn
_PG_INNER_ROUTE = route
_PG_BF16MAX = 3.3895313892515355e38
_PG_LAYERS = ("qkv_gate", "o", "pooler", "unpooler")
_PG_MS = tuple(range(1, 301))
_PG_STOCK = object()
_PG_WF = {}
def _pg_rows(w, seed):
 n, K = w.shape
 dev = w.device
 e = (w.view(torch.int16).to(torch.int32) >> 7) & 0xFF
 emin = e.min(0).values
 emax = e.max(0).values
 zc = torch.nonzero((w == 0).any(0)).flatten()[:32]
 g = torch.Generator(device="cpu").manual_seed(seed)
 rnd = torch.randperm(K, generator=g)[:64].to(dev)
 risk = torch.argsort(emin)[:96]
 cols = torch.unique(torch.cat([risk, torch.argsort(emax, descending=True)[:32], zc, rnd]))
 amps = torch.tensor([1.0, -1.0, _PG_BF16MAX, -_PG_BF16MAX, 2.0 ** -126], dtype=torch.float32, device=dev)
 C, A = cols.numel(), amps.numel()
 R1 = C * A
 sj = torch.unique(torch.cat([risk[:32], zc]))
 S = sj.numel()
 spk = torch.tensor([_PG_BF16MAX, 2.0 ** 40], dtype=torch.float32, device=dev)
 R2 = S * 2
 X = torch.zeros(R1 + R2, K, dtype=torch.bfloat16, device=dev)
 E = torch.empty(R1 + R2, n, dtype=torch.bfloat16, device=dev)
 wf = w.float()
 ci = cols.repeat_interleave(A)
 ai = amps.repeat(C)
 r = torch.arange(R1, device=dev)
 X[r, ci] = ai.to(torch.bfloat16)
 E[:R1] = (ai[:, None] * wf[:, ci].t()).to(torch.bfloat16)
 jj = sj.repeat_interleave(2)
 aa = spk.repeat(S)
 cc = rnd[torch.arange(R2, device=dev) % rnd.numel()]
 cc = torch.where(cc == jj, (cc + 1) % K, cc)
 r2 = torch.arange(R1, R1 + R2, device=dev)
 X[r2, jj] = aa.to(torch.bfloat16)
 X[r2, cc] = 1.0
 E[R1:] = ((aa[:, None] * wf[:, jj].t()) + wf[:, cc].t()).to(torch.bfloat16)
 return X, E
def _pg_check(layer, m, n, K, X, E, inner, D=None):
 R = X.shape[0]
 Y = torch.empty_like(E)
 for s in range(0, R, m):
  t = min(m, R - s)
  xb = torch.zeros(m, K, dtype=torch.bfloat16, device=X.device)
  xb[:t] = X[s:s + t]
  y = _PG_INNER_KERNEL({"x": xb, "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)
  if tuple(y.shape) != (m, n) or y.dtype != torch.bfloat16:
   return False
  Y[s:s + t] = y[:t]
 torch.cuda.synchronize()
 ok = (Y.view(torch.int16) == E.view(torch.int16)) | ((Y == 0) & (E == 0))
 if not bool(ok.all()):
  return False
 if m <= _PG_SWEEP_MAX_M and not _pg_sweep(layer, m, n, K, _PG_WF[(layer, n)], inner):
  return False
 return _pg_det(layer, m, n, K, D, inner) if D is not None else True
_PG_SWEEP_MAX_M = 33
def _pg_sweep(layer, m, n, K, wf, inner, A=_PG_BF16MAX):
 dev = wf.device
 badc = torch.zeros((), dtype=torch.int64, device=dev)
 for s in range(0, K, m):
  js = torch.arange(s, min(s + m, K), device=dev)
  cs = (js + 4099) % K
  t = js.numel()
  x = torch.zeros(m, K, dtype=torch.bfloat16, device=dev)
  r = torch.arange(t, device=dev)
  x[r, js] = A
  x[r, cs] = 1.0
  y = _PG_INNER_KERNEL({"x": x, "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)[:t]
  e = (A * wf[:, js].t() + wf[:, cs].t()).to(torch.bfloat16)
  badc += ((y.view(torch.int16) != e.view(torch.int16)) & ~((y == 0) & (e == 0))).sum()
 torch.cuda.synchronize()
 return int(badc) == 0
def _pg_det(layer, m, n, K, D, inner, reps=3):
 xs = D[:m].contiguous()
 outs = [_PG_INNER_KERNEL({"x": xs, "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner).clone()
  for _ in range(reps)]
 torch.cuda.synchronize()
 vt = torch.int32 if outs[0].dtype == torch.float32 else torch.int16
 return all(torch.equal(outs[0].view(vt), o.view(vt)) for o in outs[1:])
_PG_RAMPS = (1.0, -1.0, 2.0 ** -100, 2.0 ** 100)
_PG_RSUB = (2.0 ** -120, -(2.0 ** -126))
def _pg_router_stock(x, rs):
 if x.shape[0] <= 8:
  return _pg_F.linear(x.float(), rs["w"])
 acc = torch.mm(x, rs["hi_t"], out_dtype=torch.float32)
 acc += torch.mm(x, rs["lo_t"], out_dtype=torch.float32)
 return acc
def _pg_router_rows(Wr, seed):
 n, K = Wr.shape
 dev = Wr.device
 w = Wr.float()
 hi = w.to(torch.bfloat16).float()
 lo = (w - hi).to(torch.bfloat16).float()
 g = torch.Generator(device="cpu").manual_seed(seed)
 rnd = torch.randperm(K, generator=g)[:40].to(dev)
 amin = w.abs().min(0).values
 amax = w.abs().max(0).values
 cols = torch.unique(torch.cat([rnd, torch.argsort(amin)[:16], torch.argsort(amax, descending=True)[:8]]))
 amps = torch.tensor(_PG_RAMPS + _PG_RSUB, dtype=torch.float64, device=dev)
 C, A = cols.numel(), amps.numel()
 ci = cols.repeat_interleave(A)
 ai = amps.repeat(C)
 X = torch.zeros(C * A, K, dtype=torch.bfloat16, device=dev)
 X[torch.arange(C * A, device=dev), ci] = ai.to(torch.bfloat16)
 Ew = ai[:, None] * w.double()[:, ci].t()
 Eh = ai[:, None] * (hi.double() + lo.double())[:, ci].t()
 return X, Ew, Eh
def _pg_rcheck(m, Wr, RX, D, inner):
 n, K = Wr.shape
 X, Ew, Eh = RX
 R = X.shape[0]
 Y = torch.empty(R, n, dtype=torch.float32, device=X.device)
 for s in range(0, R, m):
  t = min(m, R - s)
  xb = torch.zeros(m, K, dtype=torch.bfloat16, device=X.device)
  xb[:t] = X[s:s + t]
  y = _PG_INNER_KERNEL({"x": xb, "config": {"layer": "router", "m": m, "n": n, "k": K}}, inner)
  if tuple(y.shape) != (m, n) or y.dtype != torch.float32:
   return False
  Y[s:s + t] = y[:t]
 xd = D[:m].contiguous()
 yd = _PG_INNER_KERNEL({"x": xd, "config": {"layer": "router", "m": m, "n": n, "k": K}}, inner)
 torch.cuda.synchronize()
 Yd = Y.double()
 ok = (Y == Ew.float()) | (Y == Eh.float())
 d = torch.minimum((Yd - Ew).abs(), (Yd - Eh).abs())
 tiny = torch.minimum(Ew.abs(), Eh.abs())
 ok_s = (d <= 2.0 ** -149) & (Ew.abs().maximum(Eh.abs()) < 2.0 ** -125) & ~((Y == 0) & (tiny >= 2.0 ** -148))
 if not bool((ok | ok_s).all()):
  return False
 ref = xd.double() @ Wr.double().t()
 if not bool(torch.isfinite(yd).all()) or float((yd.double() - ref).norm() / ref.norm()) > 2e-5:
  return False
 return _pg_det("router", m, n, K, D, inner)
def _pg_unit_paths(st, path=()):
 out = []
 if isinstance(st, dict):
  u = st.get("units")
  if isinstance(u, dict):
   out += [path + ("units", k) for k in u]
  for k, v in st.items():
   if k != "units" and isinstance(v, dict):
    out += _pg_unit_paths(v, path + (k,))
 return out
def _pg_without(st, paths):
 if not paths:
  return st
 st = dict(st)
 heads = {}
 for p in paths:
  heads.setdefault(p[0], []).append(p[1:])
 for k, rest in heads.items():
  if any(len(r) == 1 for r in rest):
   st[k] = {a: b for a, b in st[k].items() if (a,) not in [tuple(r) for r in rest]}
  else:
   st[k] = _pg_without(st[k], rest)
 return st
def prepare(weights):
 inner = _PG_INNER_PREPARE(weights)
 upaths = _pg_unit_paths(inner)
 special, errs, log = {}, {}, {}
 for layer in _PG_LAYERS:
  W = weights[layer]
  N, K = W.shape
  rows = {}
  gd = torch.Generator(device=W.device).manual_seed(4242 + K)
  D = torch.randn(max(_PG_MS), K, generator=gd, device=W.device).to(torch.bfloat16)
  for m in _PG_MS:
   n = 1024 if (layer == "unpooler" and m <= 8) else N
   if n not in rows:
    rows[n] = _pg_rows(W[:n].contiguous(), 31 + n)
    _PG_WF[(layer, n)] = W[:n].float()
   X, E = rows[n]
   try:
    good = _pg_check(layer, m, n, K, X, E, inner, D)
   except Exception as e:
    good = False
    errs[f"{layer}/{m}"] = f"{type(e).__name__}: {e}"[:200]
   if good:
    continue
   rs = str(_PG_INNER_ROUTE(layer, m))
   named = [p for p in upaths if p[-1] in rs]
   served, drop = None, []
   for p in named:
    drop.append(p)
    v = _pg_without(inner, drop)
    try:
     if _pg_check(layer, m, n, K, X, E, v, D):
      served = v
      break
    except Exception as e:
     errs[f"{layer}/{m}/-{p[-1]}"] = f"{type(e).__name__}: {e}"[:200]
   special[(layer, m)] = served if served is not None else _PG_STOCK
   log[f"{layer}/{m}"] = ("base-without:" + ",".join(p[-1] for p in drop)) if served is not None else "stock"
  del rows, D
  _PG_WF.clear()
 Wr = weights.get("router")
 rstock = None
 if Wr is not None:
  gd = torch.Generator(device=Wr.device).manual_seed(4242)
  D = torch.randn(max(_PG_MS), Wr.shape[1], generator=gd, device=Wr.device).to(torch.bfloat16)
  RX = _pg_router_rows(Wr, 977)
  bad = []
  for m in _PG_MS:
   try:
    good = _pg_rcheck(m, Wr, RX, D, inner)
   except Exception as e:
    good = False
    errs[f"router/{m}"] = f"{type(e).__name__}: {e}"[:200]
   if good:
    continue
   bad.append(m)
   rs = str(_PG_INNER_ROUTE("router", m))
   named = [p for p in upaths if p[-1] in rs]
   served, drop = None, []
   for p in named:
    drop.append(p)
    v = _pg_without(inner, drop)
    try:
     if _pg_rcheck(m, Wr, RX, D, v):
      served = v
      break
    except Exception as e:
     errs[f"router/{m}/-{p[-1]}"] = f"{type(e).__name__}: {e}"[:200]
   special[("router", m)] = served if served is not None else _PG_STOCK
   log[f"router/{m}"] = ("base-without:" + ",".join(p[-1] for p in drop)) if served is not None else "stock"
  if bad:
   log["router/failed"] = bad
  del D, RX
  hi = Wr.to(torch.bfloat16)
  lo = (Wr - hi.float()).to(torch.bfloat16)
  rstock = {"w": Wr.contiguous(), "hi_t": hi.t().contiguous(), "lo_t": lo.t().contiguous()}
 torch.cuda.synchronize()
 return {"pg_inner": inner, "pg_special": special, "pg_w": {ly: weights[ly] for ly in _PG_LAYERS}, "pg_rstock": rstock,
  "pg_errors": errs, "pg_log": log, "pg_stock_list": sorted(k for k, v in special.items() if v is _PG_STOCK)}
def kernel_fn(data, state):
 sp = state["pg_special"]
 if sp:
  v = sp.get((data["config"]["layer"], data["x"].shape[0]))
  if v is not None:
   if v is _PG_STOCK:
    if data["config"]["layer"] == "router":
     return _pg_router_stock(data["x"], state["pg_rstock"])
    return _pg_F.linear(data["x"], state["pg_w"][data["config"]["layer"]][: data["config"]["n"]])
   return _PG_INNER_KERNEL(data, v)
 return _PG_INNER_KERNEL(data, state["pg_inner"])
def route(layer, m):
 v = _PG_LAST_LOG.get(f"{layer}/{m}")
 return f"PG:{v}" if v is not None else _PG_INNER_ROUTE(layer, m)
_PG_LAST_LOG = {}
_PG_PREPARE_CORE = prepare
def _c6t12_prebuild():
 """item31: start the independent CUDA extension builds (load_inline/ninja) in parallel threads so a cold-cache
    prepare does not compile them one after another; each unit's own build call later finds the built module (same
    name; torch's build lock serializes duplicates). Failures here are ignored: the unit's own call rebuilds/raises."""
 import threading
 jobs = [lambda: _r24_ext(), lambda: _rqs__rq_ext(), lambda: _efm_build([(256, 8)]), lambda: _rt1_build(),
  lambda: _smwz_build(sorted({r[4] for r in _C6T9_ROUTES if r[0] == "_smwz_"})),
  lambda: _m1x_build(),
  lambda: _ol_build(sorted({_ol_full(tuple(r[4]), 8192, 1024) for r in _C6T13_ROUTES if r[0] == "_olat_"})),
  lambda: _i33rs_ext()]
 def run(f):
  try:
   f()
  except Exception:
   pass
 th = [threading.Thread(target=run, args=(f,), daemon=True) for f in jobs]
 for t in th:
  t.start()
 return th
def prepare(weights):
 th = _c6t12_prebuild() if torch.cuda.is_available() else []
 st = _PG_PREPARE_CORE(weights)
 for t in th:
  t.join()
 _PG_LAST_LOG.clear()
 _PG_LAST_LOG.update(st["pg_log"])
 return st

# ---- HP layer (item31-hs-prep): cold-prepare time cut, NO change to any kernel, route or guard decision.
#   (1) every remaining nvcc/ninja extension build of a routed unit starts at prepare() entry in a parallel thread
#       (same build function, same arguments as the unit's own call -> the unit later finds the built module;
#       torch's build lock serialises duplicates; failures here are ignored, the unit's own call rebuilds/raises).
#   (2) the _pg_ lossless guard runs the SAME probe rows, the SAME zero-padded m-row batches and the SAME bitwise
#       comparisons, but feeds row-slices of one zero-padded probe matrix (no per-batch alloc/scatter) and compares
#       once per (layer, m) instead of per batch. Coverage is unchanged (identical inputs to every kernel call).
_HP_BASE_PREBUILD = _c6t12_prebuild


def _hp_unit_routes(table, pre):
    return [(ly, lo, hi, cfg) for p, ly, lo, hi, cfg in table if p == pre]


def _hp_by_layer_cfgs(routes, flatten):
    by = {}
    for ly, lo, hi, cs in routes:
        by.setdefault(ly, []).append(cs)
    out = []
    for ly, css in by.items():
        cf = []
        for cs in css:
            cf += (list(cs) if (flatten and isinstance(cs, list)) else [cs])
        out.append(cf)
    return out


def _hp_su16():
    insts = []
    for ly, lo, hi, inst in _hp_unit_routes(_C6_ROUTES, "_su16_"):
        inst = tuple(int(v) for v in inst)
        if inst not in insts:
            insts.append(inst)
    if insts:
        _su16__u12_NS.build(insts)




def _hp_qx8u():
    for cfgs in _hp_by_layer_cfgs(_hp_unit_routes(_C6T13_ROUTES, "_qx8u_"), True):
        _qx8u__qx8_NS.build(list(cfgs))


def _hp_zpu():
    rs = _hp_unit_routes(_C6T13_ROUTES, "_zpu_")
    if rs:
        _zpu__zp_build(sorted({r[3] for r in rs}))


def _hp_i33wkf():
    """the inst tuple list _i33wkf_prepare(weights, CFG=cfg, **_i33wkf_UNIT_KW) builds (MODE 0, check -> modes [0])"""
    rs = _hp_unit_routes(_C6T13_ROUTES, "_i33wkf_")
    if not rs or _i33wkf_UNIT_KW:
        return
    cfg = {}
    for ly, lo, hi, c in rs:
        base = (c or {}).get("CFG", {}).get(ly) or _i33wkf_DEFAULT_CFG.get(ly, {})
        cfg.setdefault(ly, {})
        for mm in range(int(lo), int(hi) + 1):
            if mm in base or str(mm) in base:
                cfg[ly][mm] = base.get(mm, base.get(str(mm)))
    insts = []
    for layer, mm in cfg.items():
        if layer not in _i33wkf_LAYERS:
            continue
        for m, c in mm.items():
            BM, BN, S, ST = [int(v) for v in c[:4]]
            CN = int(c[4]) if len(c) > 4 else 1
            WL = int(c[5]) if len(c) > 5 else 0
            KS = int(c[6]) if len(c) > 6 else 1
            RED = int(c[7]) if len(c) > 7 else 0
            STX = int(c[10]) if len(c) > 10 else 0
            SYNC = int(c[12]) if len(c) > 12 else _i33wkf_DEFAULT_SYNC
            if STX:
                return
            inst = (BM, BN, S, ST, CN, WL, KS, RED, 0 | (SYNC << 11))
            if inst not in insts:
                insts.append(inst)
    if insts:
        _i33wkf_build(tuple(insts))


def _c6t12_prebuild():
    th = _HP_BASE_PREBUILD()
    import threading

    def run(f):
        try:
            f()
        except Exception:
            pass
    more = [threading.Thread(target=run, args=(f,), daemon=True) for f in (_hp_zpu, _hp_su16, _hp_qx8u, _hp_i33wkf)]
    for t in more:
        t.start()
    return list(th) + more


_HP_PAD = {}


def _hp_padded(X):
    """X zero-padded by max(_PG_MS) rows (cached per probe matrix): Xp[s:s+m] == the guard's zero-padded m-row batch"""
    k = id(X)
    v = _HP_PAD.get(k)
    if v is None or v[0] is not X:
        v = (X, torch.cat([X, torch.zeros(max(_PG_MS), X.shape[1], dtype=X.dtype, device=X.device)]).contiguous())
        _HP_PAD[k] = v
    return v[1]


def _pg_check(layer, m, n, K, X, E, inner, D=None):
    R = X.shape[0]
    Xp = _hp_padded(X)
    Y = torch.empty_like(E)
    for s in range(0, R, m):
        t = min(m, R - s)
        y = _PG_INNER_KERNEL({"x": Xp[s:s + m], "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)
        if tuple(y.shape) != (m, n) or y.dtype != torch.bfloat16:
            return False
        Y[s:s + t] = y[:t]
    torch.cuda.synchronize()
    ok = (Y.view(torch.int16) == E.view(torch.int16)) | ((Y == 0) & (E == 0))
    if not bool(ok.all()):
        return False
    if m <= _PG_SWEEP_MAX_M and not _pg_sweep(layer, m, n, K, _PG_WF[(layer, n)], inner):
        return False
    return _pg_det(layer, m, n, K, D, inner) if D is not None else True


_HP_SWEEP = {}


def _hp_sweep_mats(layer, n, K, wf, A):
    """row j of XS: A at column j, 1.0 at column (j + 4099) % K (rows K.. are zero padding); ES row j = the expected
    BF16 output row, computed elementwise exactly as the per-batch expression (A * wf[:, j] + wf[:, cs]).to(bf16)"""
    key = (layer, n, K, A)
    v = _HP_SWEEP.get(key)
    if v is not None and v[0] is wf:
        return v[1], v[2]
    for k2 in [k2 for k2 in _HP_SWEEP if k2[0] != layer]:
        del _HP_SWEEP[k2]
    dev = wf.device
    js = torch.arange(K, device=dev)
    cs = (js + 4099) % K
    XS = torch.zeros(K + max(_PG_MS), K, dtype=torch.bfloat16, device=dev)
    XS[js, js] = A
    XS[js, cs] = 1.0
    ES = (A * wf.t() + wf[:, cs].t()).to(torch.bfloat16)
    _HP_SWEEP[key] = (wf, XS, ES)
    return XS, ES


def _pg_sweep(layer, m, n, K, wf, inner, A=_PG_BF16MAX):
    XS, ES = _hp_sweep_mats(layer, n, K, wf, A)
    Y = torch.empty(K, n, dtype=torch.bfloat16, device=wf.device)
    for s in range(0, K, m):
        t = min(m, K - s)
        y = _PG_INNER_KERNEL({"x": XS[s:s + m], "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)[:t]
        if tuple(y.shape) != (t, n) or y.dtype != torch.bfloat16:
            return False
        Y[s:s + t] = y
    torch.cuda.synchronize()
    badc = ((Y.view(torch.int16) != ES.view(torch.int16)) & ~((Y == 0) & (ES == 0))).sum()
    return int(badc) == 0


_HP_CORE0 = _PG_PREPARE_CORE


def _PG_PREPARE_CORE(weights):
    try:
        return _HP_CORE0(weights)
    finally:
        _HP_PAD.clear()
        _HP_SWEEP.clear()


# (3) segz (C6T5 m=1 unit): its per-layer extension key depends on the weight codec (escape capacity), so the
#     prebuild re-derives each layer's SegLayer cfg exactly as _segz_prepare does (cheap GPU encode in this thread)
#     and builds the per-layer modules in parallel; _segz_unit_prepare later finds them (same fn, same uniq list).
def _hp_segz_uniqs(weights):
    import inspect
    sig = inspect.signature(_segz_prepare).parameters
    dflt = {k: v.default for k, v in sig.items() if v.default is not inspect.Parameter.empty}
    out, seen = [], set()
    for ly, lo, hi, kw in _hp_unit_routes(_C6T5_ROUTES, "_segz_"):
        if not (lo == 1 and hi == 1) or ly in seen or ly not in weights or ly == "router":
            continue
        seen.add(ly)
        a = dict(dflt)
        a.update({k: v for k, v in kw.items() if k != "layers"})
        o = {k: a[k] for k in ("fmt", "NWARP", "NPAIR", "NA", "XO", "SP", "ecap_mult", "MINB", "PERM", "SEG", "VPC")}
        o.update((a.get("per_layer") or {}).get(ly, {}))
        if o["fmt"] in ("11x", "12x", "11y", "12y", "12c", "12p", "12q"):
            continue
        w = weights[ly][:_segz__ROWS.get(ly, weights[ly].shape[0])].contiguous()
        L = _segz_SegLayer(w, **o)
        uniq = list(_segz_PREBUILT)
        if L.cfg not in uniq:
            uniq.append(L.cfg)
        del L, w
        if uniq not in out:
            out.append(uniq)
    return out


def _hp_segz_start(weights):
    import threading
    th = []

    def run():
        try:
            dev = weights["qkv_gate"].device
            if dev.type == "cuda" and dev.index is not None:
                torch.cuda.set_device(dev)
            uq = _hp_segz_uniqs(weights)
            torch.cuda.synchronize()
            sub = [threading.Thread(target=lambda u=u: _hp_try(lambda: _segz_build(u)), daemon=True) for u in uq]
            for t in sub:
                t.start()
            for t in sub:
                t.join()
        except Exception:
            pass
    t = threading.Thread(target=run, daemon=True)
    t.start()
    th.append(t)
    return th


def _hp_try(f):
    try:
        f()
    except Exception:
        pass


_HP_CORE1 = _PG_PREPARE_CORE


def _PG_PREPARE_CORE(weights):
    th = _hp_segz_start(weights) if torch.cuda.is_available() else []
    try:
        return _HP_CORE1(weights)
    finally:
        for t in th:
            t.join()


# (4) lean host side for the three slowest extension TUs (zp, u12, smwz: ~33 s each, mostly torch/extension.h parsed by
#     nvcc's device + host passes). The .cu keeps EVERY kernel / launcher line verbatim; only its two torch includes are
#     replaced by a tiny POD shim (torch::Tensor -> {ptr, size0, size1}; at::cuda::getCurrentCUDAStream() -> the caller's
#     current stream) and the exported entry is renamed <fn>_hp. The torch-facing <fn>(torch::Tensor ...) moves to the
#     cpp source (compiled by g++ in parallel), passes data_ptr()/size(0)/size(1) and the current stream. Python API,
#     kernels, launch configs and outputs are unchanged.
import re as _hp_re

_HP_T = ("struct HPT { void* p; int64_t s0, s1; void* data_ptr() const { return p; } "
         "template <class T> T* data_ptr() const { return (T*)p; } int64_t size(int i) const { return i == 0 ? s0 : s1; } };\n")


def _hp_lean(cuda_src, cpp_decl, fname):
    inc_t, inc_a = "#include <torch/extension.h>\n", "#include <ATen/cuda/CUDAContext.h>\n"
    if cuda_src.count(inc_t) != 1 or cuda_src.count(inc_a) != 1 or cuda_src.count(f"int {fname}(") != 1:
        raise ValueError(fname)
    m = _hp_re.match(r"\s*int " + fname + r"\((.*)\);\s*$", cpp_decl, _hp_re.S)
    if m is None:
        raise ValueError(fname)
    hp, args = [], []
    for p in [q.strip() for q in m.group(1).split(",")]:
        typ, nm = p.rsplit(" ", 1)
        if typ == "torch::Tensor":
            hp.append(f"HPT {nm}")
            args.append(f"hpt_({nm})")
        elif typ in ("int64_t", "int", "double", "bool"):
            hp.append(p)
            args.append(nm)
        else:
            raise ValueError((fname, p))
    pre = ("#include <cuda_runtime.h>\n#include <cuda.h>\n#include <cstdint>\n#include <cstring>\n#include <cstdio>\n#include <algorithm>\n"
           + _HP_T + "namespace torch { using Tensor = HPT; }\nstatic cudaStream_t hp_stream_v = 0;\n"
           "namespace at { namespace cuda { static inline cudaStream_t getCurrentCUDAStream() { return hp_stream_v; } } }\n"
           f'extern "C" void {fname}_hp_stream(void* s) {{ hp_stream_v = (cudaStream_t)s; }}\n')
    src = cuda_src.replace(inc_t, pre, 1).replace(inc_a, "", 1).replace(f"int {fname}(", f"int {fname}_hp(", 1)
    cpp = ("#include <c10/cuda/CUDAStream.h>\n" + _HP_T +
           "static inline HPT hpt_(const torch::Tensor& t) { return HPT{t.data_ptr(), t.dim() > 0 ? t.size(0) : 0, t.dim() > 1 ? t.size(1) : 0}; }\n"
           f'extern "C" void {fname}_hp_stream(void* s);\n'
           f"int {fname}_hp({', '.join(hp)});\n"
           f"int {fname}({m.group(1)}) {{ {fname}_hp_stream((void*)c10::cuda::getCurrentCUDAStream().stream()); "
           f"return {fname}_hp({', '.join(args)}); }}\n")
    return src, cpp


try:
    _HP_L = {}
    _HP_L["zp"] = _hp_lean(_zpu__zp_CUDA_SRC, _zpu__zp_CPP_SRC, "zp_run")
    _HP_L["u12"] = _hp_lean(_su16__u12_CUDA_SRC, _su16__u12_CPP_SRC, "u12_run")
    _HP_L["smwz"] = _hp_lean(_smwz_CUDA, _smwz_CPP, "smwz_run")
    _zpu__zp_CUDA_SRC, _zpu__zp_CPP_SRC = _HP_L["zp"]
    _su16__u12_CUDA_SRC, _su16__u12_CPP_SRC = _HP_L["u12"]
    _smwz_CUDA, _smwz_CPP = _HP_L["smwz"]
except Exception as _hp_e:  # leave every source untouched
    _HP_L = {"error": repr(_hp_e)}

# ---- PGO layer (item31-hs-integ4, 2026-10-29): the _pg_ prepare-time guard under OFFICIAL_RULES (root 17:50Z).
#   A (layer, m) route is demoted (base-without / stock, as before) ONLY on BLOCKING classes:
#   (a) lossless / D-011: one-hot +-1 rows at the risk / zero / random columns bit-exact (BF16: == w; router: == w or the
#       allowed hi+lo pair), 2^40-spike + 1.0 pairs bit-exact (escape / cancellation class: x*w_orig exact, no placeholder),
#       and for m <= 33 the full every-column 2^40-spike + 1.0 sweep bit-exact;
#   (b) official tolerance (TASK.md / checks.compare): finite, relative L2 vs FP64 <= tol/2 (BF16 1e-2, router 1e-4), every
#       row <= 5x, on randn and outlier (1% of channels x30) inputs.
#   WARN-only (logged in state["pg_warn"], never demoting): BF16-max / 2^-126 / 2^+-100 / subnormal one-hot rows,
#   BF16-max spike pairs, the BF16-max column sweep, replay determinism. Checked at the scored + nearby m only.
_PGO_WARN_MS = (1, 8, 9, 16, 17, 32, 33, 128, 136, 256, 264)
_PGO_A40 = 2.0 ** 40
_PGO_WARN = {}
_PGO_PROD = [None]
_PGO_CACHE = {}
_PGO_INNER0 = _PG_INNER_PREPARE


def _PG_INNER_PREPARE(weights):
    st = _PGO_INNER0(weights)
    _PGO_PROD[0] = st
    return st


def _pgo_rowcls(X, router=False):
    k = ("cls", id(X))
    v = _PGO_CACHE.get(k)
    if v is None or v[0] is not X:
        a = X.float().abs().amax(1)
        nz = (X != 0).sum(1)
        blk = ((nz == 1) & (a == 1.0)) if router else (((nz == 1) & (a == 1.0)) | ((nz == 2) & (a == _PGO_A40)))
        v = (X, blk)
        _PGO_CACHE[k] = v
    return v[1]


def _pgo_inputs(D, wd, layer):
    """(D, D with 1% of channels x30) and their FP64 references (cached per probe matrix / weight slice)"""
    k = ("ref", id(D), id(wd))
    v = _PGO_CACHE.get(k)
    if v is None or v[0] is not D or v[1] is not wd:
        for kk in [kk for kk in _PGO_CACHE if kk[0] == "ref"]:
            del _PGO_CACHE[kk]
        K = D.shape[1]
        g = torch.Generator(device="cpu").manual_seed(K + 77)
        idx = torch.randperm(K, generator=g)[: max(1, K // 100)].to(D.device)
        D2 = D.clone()
        D2[:, idx] = (D2[:, idx].float() * 30).to(D.dtype)
        Wt = wd.t()
        v = (D, wd, [(D, D.double() @ Wt), (D2, D2.double() @ Wt)])
        _PGO_CACHE[k] = v
    return v[2]


def _pgo_tol_ok(y, ref, tol):
    if not bool(torch.isfinite(y).all()):
        return False
    yd = y.double()
    d = yd - ref
    if float(d.norm() / ref.norm().clamp_min(1e-300)) > tol:
        return False
    rr = ref.norm(dim=-1)
    fl = (0.1 * rr.mean()).clamp_min(1e-300)
    return bool((d.norm(dim=-1) / torch.maximum(rr, fl)).max() <= 5.0 * tol)


def _pgo_official(layer, m, n, K, D, inner, tol):
    wd = _PGO_CACHE.get(("wd", layer, n))
    if wd is None:
        wd = _PG_WF[(layer, n)].double() if layer != "router" else None
        _PGO_CACHE[("wd", layer, n)] = wd
    for xin, ref in _pgo_inputs(D, wd, layer):
        y = _PG_INNER_KERNEL({"x": xin[:m].contiguous(), "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)
        if not _pgo_tol_ok(y, ref[:m], tol):
            return False
    return True


def _pgo_warn(layer, m, names):
    if names:
        _PGO_WARN[f"{layer}/{m}"] = names


def _pg_check(layer, m, n, K, X, E, inner, D=None):
    R = X.shape[0]
    Xp = _hp_padded(X)
    Y = torch.empty_like(E)
    for s in range(0, R, m):
        t = min(m, R - s)
        y = _PG_INNER_KERNEL({"x": Xp[s:s + m], "config": {"layer": layer, "m": m, "n": n, "k": K}}, inner)
        if tuple(y.shape) != (m, n) or y.dtype != torch.bfloat16:
            return False
        Y[s:s + t] = y[:t]
    torch.cuda.synchronize()
    bad = ((Y.view(torch.int16) != E.view(torch.int16)) & ~((Y == 0) & (E == 0))).any(1)
    blk = _pgo_rowcls(X)
    if bool((bad & blk).any()):
        return False
    wf = _PG_WF[(layer, n)]
    if m <= _PG_SWEEP_MAX_M and not _pg_sweep(layer, m, n, K, wf, inner, A=_PGO_A40):
        return False
    if D is not None and not _pgo_official(layer, m, n, K, D, inner, 0.5e-2):
        return False
    if inner is _PGO_PROD[0] and m in _PGO_WARN_MS:
        w = []
        if bool((bad & ~blk).any()):
            w.append("onehot_extreme_rows(bf16max/2^-126/bf16max-spike):%d" % int((bad & ~blk).sum()))
        if m <= _PG_SWEEP_MAX_M and not _pg_sweep(layer, m, n, K, wf, inner):
            w.append("bf16max_sweep")
        if D is not None and not _pg_det(layer, m, n, K, D, inner):
            w.append("nondeterministic")
        _pgo_warn(layer, m, w)
    return True


def _pg_rcheck(m, Wr, RX, D, inner):
    n, K = Wr.shape
    X, Ew, Eh = RX
    R = X.shape[0]
    Xp = _hp_padded(X)
    Y = torch.empty(R, n, dtype=torch.float32, device=X.device)
    for s in range(0, R, m):
        t = min(m, R - s)
        y = _PG_INNER_KERNEL({"x": Xp[s:s + m], "config": {"layer": "router", "m": m, "n": n, "k": K}}, inner)
        if tuple(y.shape) != (m, n) or y.dtype != torch.float32:
            return False
        Y[s:s + t] = y[:t]
    torch.cuda.synchronize()
    Yd = Y.double()
    ok = (Y == Ew.float()) | (Y == Eh.float())
    d = torch.minimum((Yd - Ew).abs(), (Yd - Eh).abs())
    tiny = torch.minimum(Ew.abs(), Eh.abs())
    ok_s = (d <= 2.0 ** -149) & (Ew.abs().maximum(Eh.abs()) < 2.0 ** -125) & ~((Y == 0) & (tiny >= 2.0 ** -148))
    bad = ~(ok | ok_s).all(1)
    blk = _pgo_rowcls(X, router=True)
    if bool((bad & blk).any()):
        return False
    wd = _PGO_CACHE.get(("wd", "router", n))
    if wd is None or wd[0] is not Wr:
        wd = (Wr, Wr.double())
        _PGO_CACHE[("wd", "router", n)] = wd
    for xin, ref in _pgo_inputs(D, wd[1], "router"):
        y = _PG_INNER_KERNEL({"x": xin[:m].contiguous(), "config": {"layer": "router", "m": m, "n": n, "k": K}}, inner)
        if not _pgo_tol_ok(y, ref[:m], 0.5e-4):
            return False
    if inner is _PGO_PROD[0] and m in _PGO_WARN_MS:
        w = []
        if bool((bad & ~blk).any()):
            w.append("onehot_extreme_rows(2^+-100/subnormal):%d" % int((bad & ~blk).sum()))
        if not _pg_det("router", m, n, K, D, inner):
            w.append("nondeterministic")
        _pgo_warn("router", m, w)
    return True


_PGO_CORE0 = _PG_PREPARE_CORE


def _PG_PREPARE_CORE(weights):
    _PGO_WARN.clear()
    try:
        st = _PGO_CORE0(weights)
    finally:
        _PGO_CACHE.clear()
        _PGO_PROD[0] = None
    st["pg_warn"] = dict(_PGO_WARN)
    return st
# calib-nonce: best-r1
