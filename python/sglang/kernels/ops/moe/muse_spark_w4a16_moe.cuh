// Fused NVFP4 W4A16 routed experts for Muse Spark on Hopper (SM90), compiled with NVRTC by
// muse_spark_w4a16_moe.py. One persistent launch per call: routing, gate/up GEMM + SwiGLU, down GEMM,
// the post-expert RMSNorm and the top-k weighted sum. Weights stay NVFP4 (E2M1 codes losslessly
// reordered into MMA-fragment order, the E4M3 block scales permuted) and are dequantized to BF16 in
// registers; every MMA accumulates in FP32.
//
// Adapted from the okc-kernels muse_moe_w4a16 kernel (Open Kernel Challenge 2026, milestone 11),
// licensed under the Apache License, Version 2.0. This copy keeps only the single-weight-layout
// configuration: the extra weight copies of the original (6/5-bit scale re-encodings, combined stage
// blocks, the one-token kernels' slice-major copies) are removed, and the 6-bit-scale epilogue
// factor is gated on 6-bit scales being in use.
//
// MOE_FAST_SCALES is defined by the launcher when every E4M3 block scale is zero or a positive normal.

#define MOE_IL_M 2
#define MOE_IL_K 53248
#define SU_EP
#define SU_EPN 1
#define SU_EPPM 2
#define MOE_FT_PARM 1
#define MOE_FT_CFG 4
#define MOE_HELP_ED
#define MOE_HELP_KM 2
#define MOE_WPMIX 1
#define MOE_W0_RA_M 2
#define MOE_W0_ET_M 2
#define MOE_E2_KSXNT2 2
#define MOE_LATE9 1500
#define MOE_LATE9_CFG 1
#define MOE_END_RO
#define MOE_CGS_ROK 514
#define MOE_E2_SPLF
#define MOE_E2_KSXNT1 4
#define MOE_SPLW (KW>1?0.75f:1.0f)
#define MOE_GATHER_MIN0 (MW<8?9:5)
#define MOE_L2_CLD 3
// v2305 (WP-IT2): bs17-32 / (8,8,1) item-end staging (MOE_NO_WPIT2: off)
#define MOE_IT2_XS
// v2107 (WP-IT): the (8,8,1) item transition (MOE_NO_WPIT: off)
#define MOE_IT_XS

// v969 (WP-RT): startup switches of the one-k-warp kernels (MOE_NO_WPRT: off)
// v944 (WP-WG): the bs65-128 (8,4,1) kernel's wgmma items through MOE_WGSN (MOE_NO_WPWG: off)
#define MOE_WGSN_NT 4
// v764 (WP-N): moe1t slot hand-offs on named barriers (MOE_NO_WPN1T: off)
// v748 (WP-N): named-barrier slot release + lean elected-lane producer loop for the one-k-warp kernels of bs33-512
// (MOE_NO_WPN: off)
// v730: WP-W FSW baked in (MOE_NO_FSW: off)
// v655 (WP-K): wpq.md levers #4 (MOE_KRED: split pieces add into one fp32 row per pair) and #5 (MOE_XDIR + MOE_XREL:
// the first item's x rows straight from x, the gather's gpu release on the signaler warp; MOE_GATHER_MIN0 5: no
// warm-up stage in the (8, 4, 1) kernels) baked in; MOE_NO_WPK turns all four off
#define MOE_KSX8 4
#define MOE_SPLW8 0.6f
// v610 (planner integration): WP-L MOE_GCP + MOE_GCP_NT 8 baked in (bs256 +0.3%)
#define MOE_GCP
#define MOE_GCP_NT 8

// v499 (WP-1C) = v497 with MOE1_DSEL baked in (escape switch MOE1_NO_DSEL); MOE1_EFL / MOE1_TRS stay off
//   (wp1c_run8/9: DSEL +0.4..+1.2% bs1 over v496's control copies, 4 measurements; EFL no gain)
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
// v365 (WP-S merge) = WP-E's v475 (BF16-only) with MOE_S6O + MOE_S6X baked in, plus WP-S's v363 items baked in:
//   MOE_WPS_SEPI  barrier-free item epilogue on warps 10-11 for the bs <= 8 and bs 9-16 configs (consumers release
//                 the last slot at once, stage their accumulators -- MOE_S6O's x64 already applied at the item end --
//                 in dedicated buffers and arrive on an mbarrier; warps 10-11 do the rest of the epilogue)
//   MOE_WPS_WBLK  those configs' stage weights + scales (the S6O-packed bytes) as one block per (expert, item, stage)
//   MOE_WPS_ESUS / MOE_WPS_SSUS  200 ns suspend hints for the epilogue warps' and the signaler's waits
// (switches off: MOE_NO_S6O, MOE_NO_S6X, MOE_NO_WPS_SEPI, MOE_NO_WPS_WBLK, MOE_NO_WPS_SUS)
#define MOE_WPS_ESUS 200
#define MOE_WPS_SSUS 200
// v475 = v472 with v601's rule (no MOE_F16 / MOE_F16_NT4: BF16 operands, FP32 accumulation everywhere); MOE_S6O +
// MOE_S6X then give 6-bit scales with the BF16 S6O decode to every main-kernel config, BF16 wgmma tiles included
// v470 (WP-E, energy and bytes at bs128/256) = v200 + switches, all off by default:
//   MOE_CLK   per CTA, consumer thread 0's (globaltimer, clock64) at its start, at up to 13 item starts
//             and at its end, in ctr[40000 + 32 cta ..] (the in-kernel SM clock; timing only)
//   MOE_ZPAD  padded token columns of the one-k-warp configs' tensor tiles read exact zeros: the
//             mma.sync B fragments of the last group's padding lanes come from a zeroed 1 KB past the
//             ring, and the wgmma tiles' padding rows of the gathered x and the intermediate are
//             written as zeros (data-dependent tensor power under the power cap)
// v169 = v166 with the measured gains of 2026-10-25 on by default: routing ids and global scales
// loaded before the first barriers (MOE_HOIST), post-norm weights in shared memory for the
// one-group configs (MOE_NW1S), two counter sets chosen by a parity word instead of the end
// arrival and reset (MOE_PAR), producer warpgroup at 72 registers (MOE_PREG).
#define MOE_PREG 72
// v171: + MOE_YLOC (one-token kernel: contiguous unit blocks per CTA, down partials summed per
// CTA in shared memory and added into yacc once per expert: ~3x fewer global atomics)
// v172: + MOE_W13F (one-token kernel: each unit's gate/up stage stored contiguous, a lossless
// repack in prepare(): 2 copies per stage instead of 8) and 128 one-token CTAs (every CTA then has
// exactly one unit per local expert: 128 units per expert)
// v177: + MOE_F16 (the 64-token config's wgmma tiles on FP16 operands and FP16 accumulators: the
// same NVFP4 codes re-laid for an FP16 decode in prepare(); activations BF16-valued, held as FP16)
// (v601 rule: BF16 wherever SGLang uses BF16) MOE_F16 stays undefined
// v200: the 16-token config's post-norm weights in the 16 KB gap before the ring (MOE_NW1GAP: bs16 +0.8-1.0%)
// (MOE_BOT1 measured -1.7% at bs16 on judge-matched routings: off)
// v198: bs 9-16 on 16-token tiles (4, 2, 1) with the fast combine (MOE_SSQ_KW2); MOE_DEADACC (the token groups
// above an item's count dead through its stage loop) and MOE_STAGE_NTL (the epilogue stages only the item's groups)
// v196: the early start on the bs 8-16 config with the two counter sets kept and 2 early stages
// (judge-matched routings: bs16 +0.8..1.0%, bs8 flat)
#define MOE_EARLY_NS 2
// v195: MOE_NO_PAR (A/B switch) and MOE_EARLY_PAR (the two counter sets with the early start)
// v194: the early start's scale copies sized by SRG (6-bit scales), so MOE_EARLY_ALL can run the bs 8-16 config
// v192: + MOE_F16_NT4 (the 32-token config's wgmma tiles on FP16 operands and accumulators too) and bs 17-32
// on the 32-token config (8, 4, 1) instead of (8, 2, 1): judge-matched routings, bs32 +1.1..1.5%, bs128 +0..0.2%
// (v601 rule: BF16 wherever SGLang uses BF16) MOE_F16_NT4 stays undefined
// the main kernel streams weights with plain bulk copies unless MOE_TMAP_MAIN (tensor maps)
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#define MOE_IT_BSV false
#define MOE_IT_BSTV false
#define MOE_IT_BFV false
#define MOE_IT_XSV true
#define MOE_IT_XSBV false
#define MOE_IT_XSF_M 3
#define MOE_CGS_DZ_M 0
#define MOE_CGS_DZF 0
// (MOE_CGS_DZ, WP-CGS) the kernels whose item paths zero their own accumulator groups (used inside moe_body, after ITX)
#define CDZK ((((MOE_CGS_DZ_M) & 1) && ITX) || (((MOE_CGS_DZ_M) & 2) && IT2X))
#define MOE_IT2_BSV false
#define MOE_IT2_BSTV false
#define MOE_IT2_BFV false
#define MOE_IT2_XSV true
#define MOE_IT2_XSBV false
#define MOE_IT2_S6EV true
// (WP-IT2) the bs17-32 kernel (8,4,1) MW 1 (used inside moe_body)
#define IT2K (AEPI && KW == 1 && NT == 4 && MW == 1)
// (MOE_IT2_XS) its items of <= 8 tokens stage past the slot's first 8 activation rows
#define IT2X (IT2K && MOE_IT2_XSV && !MOE_XB0V && HASWG && WGMIN == 3 && MOE_WPA_BUFB > 0)
#define IT2XOFF (WB + SB + 8 * XP)
// (MOE_IT_S6E) the x64 of MOE_S6O applied by the epilogue warps (the (8,8,1) TMP kernels; used inside moe_body)
#define ITE (S6 && MOE_S6OV && (ITK || (MOE_IT2_S6EV && IT2K)) && !MOE_XB0V && MW <= 8 && MOE_WPA_BUFB > 0)
// (WP-W0) consumer item-end trims; kernel class bits: 1 (4,1,1) SEPI, 2 (4,2,1) SEPI, 4 (8,4,1) MW1, 8 (8,8,1) MW<=8
#define W0KB (SEPIC ? (NT == 1 ? 1 : 2) : (IT2K ? 4 : ((ITK && MW == 4) ? 8 : ((ITK && MW == 8) ? 16 : 0))))
#undef MOE_W0_S6E_M
#define MOE_W0_S6E_M 0
#define W0SEK (SEPIC && S6 && MOE_S6OV && ((MOE_W0_S6E_M) & W0KB))  // (MOE_W0_S6E: x64 by the SEPI epilogue warps)
#undef MOE_W0_SA_M
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#define W0SA(site) (((MOE_W0_SA_M) & W0KB) && ((MOE_W0_SA_S) & (site)))
#define W0ETK ((MOE_W0_ET_M) & W0KB)
#define MOE_W0_ETF 0
#define MOE_W0_RW 0
#define W0TS(k, q) do { } while (0)
#define W0TSV(k, q, v) do { } while (0)
#define MOE_W0_RAV ((MOE_W0_RA_M) & W0KB)
#define W0SXK false
#undef MOE_W0_CS_M
#define MOE_W0_CS_M 0
#define W0CSK (AEPI && !SEPIC && ((MOE_W0_CS_M) & W0KB))  // (MOE_W0_CS: no per-item aq_slot store)
#define MOE_W0_CSK 0
#undef MOE_W0_QM_M
#define MOE_W0_QM_M 0
#define MOE_W0_QMF 0
#define W0QMK (AEPI && !SEPIC && ((MOE_W0_QM_M) & W0KB))
#undef MOE_W0_HP_M
#define MOE_W0_HP_M 0
#define MOE_W0_HPF 0
#define MOE_W0_HPP 0
#define MOE_W0_HPP2 MOE_W0_HPP  // (the bs9-16 kernel's position)
#define W0HPPOS (W0KB == 2 ? (MOE_W0_HPP2) : (MOE_W0_HPP))
#define W0RHK false
#define MOE_W0_RHW 0
#undef MOE_W0_EB_M
#define MOE_W0_EB_M 0
#define MOE_W0_EBF 0
#define MOE_W0_EBP 0
#define W0EBK (SEPIC && ((MOE_W0_EB_M) & W0KB))
#define W0EBT() do { if constexpr (W0EBK) { const u32 eba = smem_addr(&aq_full[2 + q_epi % SEPN]), ebp = ((q_epi / SEPN) & 1) ^ 1;                        w0eb = ((MOE_W0_EBF) & 1) ? mbar_test(eba, ebp) : mbar_try(eba, ebp); } } while (0)
#define MOE_W0_HPK 0  // (codegen-form knobs: 1 the flag laundered after the test, 2 the flag cleared before the head's wait, 4 a u32 flag)
#define W0HPK ((MOE_W0_HP_M) & W0KB)
#define W0HPT() do { if constexpr (W0HPK) { w0hp = ((MOE_W0_HPF) & 1) ? mbar_test(smem_addr(&bars[it % NS]), (it / NS) & 1) : mbar_try(smem_addr(&bars[it % NS]), (it / NS) & 1);                                             if constexpr (((MOE_W0_HPK) & 1) != 0) { u32 hpt = w0hp ? 1u : 0u; asm volatile("" : "+r"(hpt)); w0hp = hpt; } } } while (0)
#define MOE_W0_CSW 2  // (who re-presets the queue entries after a warm-up stage: 1 consumer tid 0, 2 the producer; 0 nobody: codegen probe only)
#define W0CSR (ST1 % NS)                                  // (every item's stage count mod NS)
#define W0CSV(i, w) (((w) + W0CSR - 1 + (i) * W0CSR + 2 * NS) % NS)  // (queue entry i's slot; w = warm-up stages)
#define W0CSSK false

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
#define MOE_SUSPEND 1000000
DEVI bool mbar_try_s(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");
  return ok != 0;
}
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
// for the producer and signaler warps, which share schedulers with consumer warps
DEVI void mbar_sleep(u32 bar, u32 parity) {
  while (!mbar_try_s(bar, parity)) {}
}
template <int HINT> DEVI void mbar_sleep_h(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(bar), "r"(parity), "n"(HINT) : "memory");
}
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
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
#define MOE_ACQ_CLOSE4(ptr) (void)ld_acquire(ptr)
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI u32 gtimer() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t)); return t; }
#define FTS(k) do {} while (0)
// (WP-FAST) this config's bit of MOE_FT_CFG (macros, not constexpr locals: unused locals re-schedule other kernels)
#define FTKB (RW == 4 ? (NT == 1 ? 1 : (NT == 2 ? 2 : 0)) : ((RW == 8 && NT == 4 && MW == 1) ? 4 : 0))
#define FTON (((MOE_FT_CFG) & FTKB) != 0)
#define FT_GSDV FTON
#define FT_INITV false
#define FT_PARV ((((MOE_FT_PARM) & FTKB) != 0) && PARV)
#define MOE_FT_PARDM 0
#define FT_PARDV ((((MOE_FT_PARDM) & FTKB) != 0) && PARV && !EARLY && !FT_PARV)
#define FT_E4V false
// (SU SU_EP) the early-start producer's first item + first SU_EPN stages right after the init barrier (see t3/SU)
#define SU_EPM 3
#define SUEPV ((((SU_EPM) & FTKB) != 0) && EARLY && WBLKC)
#define SUEPPV (SUEPV && (((SU_EPPM) & FTKB) != 0))
#define MOE_TR(half, code, item)
// consumer item events carry the token groups and phase (MOE_TRN) for dev/trace_ntl.py
#define MOE_TRI(item) (item)
// (MOE_WPN_NBAR) hardware named barriers for the ring's empty slots
#define MOE_WPN_NBID 4
DEVI void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <bool B, class T, class F> struct wpn_cond { using type = T; };
template <class T, class F> struct wpn_cond<false, T, F> { using type = F; };
#define MOE_WPN_L4V false
#define MOE_WPN_L3MV false
DEVI bool elect_one() {  // (MOE_WPN_LEAN3) one lane of a converged warp
  u32 p;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(p));
  return p != 0;
}
DEVI u32 ctimer() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)(t >> 4); }
#define E2C(k) do {} while (0)
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
// (v719) bytes past the ring for the epilogue warps' copy (the host's _smem_bytes adds the same); FP32 rows of RB + 4
#define MOE_WPA_BUFB ((AEPI && KW == 1 && RW == 8 && !F16R && !F16MSV) ? (NT == 4 ? (MW == 1 ? 16384 : (MW == 2 ? 15360 : (MW <= 4 ? 13312 : 0))) : ((NT == 8 && MW <= 8) ? 13312 : 0)) : 0)
#define MOE_F32T ((MOE_WPA_BUFB - 16) / ((RB + 4) * 4))  // (the last 16 bytes hold the bulk copy's mbarrier)
#define MOE_WPA_EB 15  // (named barrier of the two epilogue warps)
#define MOE_WET(k) do { } while (0)
#define MOE_WPA_GSCR (64 * 1040)  // (v980 MOE_WPA_TMG: bytes of global scratch per CTA)
#define MOE_TMGW mbar_sleep  // (v982: reload waits suspend)
#define MOE_TMGV (MW >= 4)  // (the bs 65-512 kernels: the bs32 one keeps v719's code)
#define MOE_CGS_TMK 0
#define TMKB(b) (IT2K && (((MOE_CGS_TMK) >> (b)) & 1))  // (WP-CGS knobs of the bs17-32 kernel's TMG code)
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
// 16 and 64, read from constant memory so the multiplies stay multiplies (IMAD, FMA pipe)
__constant__ u32 c_shl[2] = {16u, 64u};
__constant__ u32 c_rot[2] = {1u << 10, 1u << 14};
__constant__ u32 c_roth[2] = {1u << 10, 1u << 14};  // (a separate copy: kept apart, the two multiplies do not fuse into one IMAD.WIDE)
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
  // 8 codes from 7 ALU ops and 2 multiplies. The masked bits of the rotations by 4 and 6 never wrap,
  // so those two are left shifts: multiplies by 16 and 64 on the FMA pipe, beside the ALU.
  u32 o0 = q & M_BF;
  u32 o1 = (q * c_shl[0]) & M_BF;
  u32 o2 = rotl(q, 10) & M_BF;
  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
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
  u32 d;
  if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  return d;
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
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
                 "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
                 "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
                 "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
                 "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
                 "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]),
                 "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]),
                 "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]),
                 "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// (MOE_F16T, timing: FP16 inputs and FP16 accumulators, d[n8 group][row g / g + 8] as f16x2)
#define MOE_SCH scale_of_t
#define MOE_DQF dequant
#define MOE_DQK dequant
template <int K> DEVI u32 scale_of_t(u32 w) { return scale_of<K, false>(w); }
template <int NT> DEVI void wgh_n24(u32 (&d)[NT][2], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n32(u32 (&d)[NT][2], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n40(u32 (&d)[NT][2], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n48(u32 (&d)[NT][2], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n56(u32 (&d)[NT][2], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n64(u32 (&d)[NT][2], const u32* a, u64 desc) {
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
DEVI u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// MOE_F16S: the _POSS layout, every part a plain shift: 6 ALU ops and 4 multiplies (q >> 3 as the
// high word of q * 2^29), one ALU op fewer than _POSH's rotation
__constant__ u32 c_h29 = 1u << 29;
DEVI void dec16(u32 q, u32& o0, u32& o1, u32& o2, u32& o3) {
  const u32 q4 = q * c_h16[0], q64 = q * c_h16[1], q512 = q * c_h16[2];
  const u32 r13 = rotl(q, 13);
  o0 = (q & 0x8C008C00u) | (q4 & 0x02000200u);
  o1 = (r13 & 0x0A000A00u) | (q4 & 0x84008400u);
  o2 = q64 & 0x8E008E00u;
  o3 = q512 & 0x8E008E00u;
}
DEVI void dequant_h(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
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
  u32 d;
  if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
template <int H> DEVI void dequant_hs(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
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
  const u32 o0 = q & M_BF;
  const u32 o1 = (q * c_shl[0]) & M_BF;
  const u32 o2 = rotl(q, 10) & M_BF;
  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2s<0>(o0, R); a1 = bmul2s<1>(o1, R); a2 = bmul2s<0>(o2, R); a3 = bmul2s<1>(o3, R);
}
DEVI void dequant_ho(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
  u32 o0, o1, o2, o3;
  dec16(q, o0, o1, o2, o3);
  a0 = hmul2s<0>(o0, R); a1 = hmul2s<1>(o1, R); a2 = hmul2s<0>(o2, R); a3 = hmul2s<1>(o3, R);
}
#define MOE_S6OV false
DEVI void dequant_o4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_o(q, R, a0, a1, a2, a3); }
DEVI void dequant_ho4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_ho(q, R, a0, a1, a2, a3); }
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
#define MOE_WGSM_WAIT 1
// the wgmmas of steps U..T (one group)
template <int NT, int NTL, int U, int T1>
DEVI void wgs_issue1(float (&acc)[NT][4], u32 (&A)[16][2][4], int r, u32 xaddr, int T) {
  if constexpr (U <= T1) {
    const u64 d = wg_desc(xaddr + (U >> 2) * T * 128) + 2 * (U & 3);
    wgs_mma<NT, NTL>(acc, A[U][r], d);
    wgs_issue1<NT, NTL, U + 1, T1>(acc, A, r, xaddr, T);
  }
}
template <int NT, int NTL, int U, int T1>
DEVI void wgs_issue(float (&acc)[2][NT][4], u32 (&A)[16][2][4], u32 xaddr, int T) {
  if constexpr (U <= T1) {
    const u64 d = wg_desc(xaddr + (U >> 2) * T * 128) + 2 * (U & 3);
    wgs_mma<NT, NTL>(acc[0], A[U][0], d);
    wgs_mma<NT, NTL>(acc[1], A[U][1], d);
    wgs_issue<NT, NTL, U + 1, T1>(acc, A, xaddr, T);
  }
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
#define MOE_WGSMM 0x8888
#define MOE_WGSMM8 MOE_WGSMM
template <int NT, int NTL, bool S6V = false, bool SPL = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                           u32 xaddr, int T) {
  constexpr bool S5 = false;
  if constexpr (SPL) { stage_compute_wgs<NT, NTL, S6V, (NT >= 8 ? MOE_WGSMM8 : MOE_WGSMM)>(acc, wbase, sclb, xaddr, T); return; }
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
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#define MOE_WGDJ (d0 + 2 * jj)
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
    sg0 = (kk & 1) ? MOE_SCH<2>(sw0) : MOE_SCH<0>(sw0);
    sg80 = (kk & 1) ? MOE_SCH<3>(sw0) : MOE_SCH<1>(sw0);
    sg1 = (kk & 1) ? MOE_SCH<2>(sw1) : MOE_SCH<0>(sw1);
    sg81 = (kk & 1) ? MOE_SCH<3>(sw1) : MOE_SCH<1>(sw1);
    }
    u32 (&Ab)[2][4][4] = A[kk & 1];
#define MOE_DJ (d0 + 2 * jj)
    MOE_DQKO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
    MOE_DQKO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
    MOE_DQKO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
    MOE_DQKO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
    MOE_DQKO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
    MOE_DQKO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
    MOE_DQKO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
    MOE_DQKO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
    wg_fence();
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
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
    sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
    sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
    sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
    sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
    }
    u32 A[2][4][4];
#define MOE_DQB(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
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
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}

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
template <int ORD, int DORD, int SCL, int WLD, int XLD, int MO, int SPL, int DEF, int NT, int NTL>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                   const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  constexpr bool S5 = false;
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

#define MOE_DS41 100000002
#define MOE_DS42 100000012
#define MOE_DS81 100000002
#define MOE_DS82 100000012
#define MOE_DS42M1 100000012
#define MOE_DS41M1 0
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
  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; rb = j / KS2; ks = j - rb * KS2; }
  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; rb = j / KSX; ks = j - rb * KSX; }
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

// Register split after the role dispatch: the launch gives 168 per thread (384 threads), so the
// producer warpgroup's release must cover the consumers' increase: 128 (168 - PREG) >= 256 (CREG - 168).
#define MOE_CREG 216
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#define MOE_WGMIN 3  // (judge lab, v141: 3 +0.8% at bs256 over 5)
// MOE_NO_COMPUTE: consumers wait for and release every stage without decoding it (timing of the
// data movement alone; the outputs are garbage)
#define MOE_XB0V false
#define MOE_NOC false
// RW row-warps x KW k-warps = 8 consumer warps, each owning 2 row groups (32 rows) and 256 k of
// every stage. A stage: RB = 32*RW rows x KW*256 k of weights (32 KB) + scales (4 KB) + up to
// 8*NT activation rows.
// (SU SU_EPF 1) the early-start producer's prologue (see moe_body's SU_EP block) as a separate function: its code is
// out of the routing warps' fall-through path and its registers do not move the kernel's allocation
template <int NRB1_, int ST1_, int STAGE_, int WBY0_, int WBY_, int WBS_, int XOFF_, int XP_, int XB_, int XST_, int SUE_>
__device__ __noinline__ void su_epf(int4 hv0, int4 hv1, int M, int lstart, int item, unsigned char* info, u32 st0, u32 b0,
                                    u32 eisb, const unsigned char* wb, const u16* x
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
  if (item < NRB1_ * __popc(act)) {
    const int tile = item / NRB1_, rb = item - tile * NRB1_;
    const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
    const int e = __ffs(own) - 1;
    const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);
    const int n = __popc(bme);
    const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));
    const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
    const u64 polw = policy_evict_first(), polx = policy_evict_last();
    const unsigned char* src = wb + (size_t)(e * NRB1_ + rb) * ST1_ * WBS_;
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
    }
  }
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(eisb);
  }
}
// (v831 MOE_WP32_FST) warp 8, right after the routing bitmaps: the CTA's first item's first ns stages (records, expected
// bytes, weights + scales, x rows) when that item's tile has at most cmax tokens (an mma.sync / XDIR tile). A separate
// function: its registers do not move the kernel's allocation (inlined, the consumer stage loops were re-scheduled).
__device__ __noinline__ void wp32_fst(const u32* bm, const u32* w13, const unsigned char* s13, const u16* x, int M,
                                      unsigned char* info, u32 st0, u32 b0, int item, int nrb1, int ns, int stage,
                                      int wb, int sb, int srg, int rgs, int xp, int cmax, int dry
                                      ) {
  const int lane = threadIdx.x & 31;
#define WP32_ST(k) do {} while (0)
  if (!dry) WP32_ST(0);
  const bool live = dry == 0;
  const u32 bml = bm[lane];
  constexpr int st_lo = 0;
  const int c = __popc(bml);  // (MW 1: one bitmap word per expert; tiles of <= 32 tokens: one tile per expert)
  const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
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
  if (live && (mx < 0 || (mx >> 5) > cmax)) return;
  const int e0 = 31 - (mx & 31);
  const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
  const int n = __popc(bme);
  const int r = (live && lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;  // this token's tile row
  const u32 xbytes = n * 512;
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
      mbar_arrive_tx(full, wb + sb + xbytes);
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 512 * 2048, rgs * 2048, full, polw);
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, rgs * srg, full, polw);
    }
    if (st == 0 && live) WP32_ST(2);
    __syncwarp();
    if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
    if (st == 0 && live) WP32_ST(3);
  }
  __syncwarp();
  if (live) WP32_ST(4);
#undef WP32_ST
}

template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
  constexpr int KW = 8 / RW;
  constexpr bool WG4 = true;   // wgmma for the 32-token config's 3-4 group tiles
#define MOE_WARM_ALL 0
  // instruction-cache warm-up stage before the first item, where the gather leaves the consumers
  // idle long enough (bs 8-32 measured 2-2.6% slower with it)
  constexpr bool WARM = NT >= MOE_GATHER_MIN0 || MOE_WARM_ALL;
  // epilogue straight from the accumulators (no staging) for the 16-token-tile config (bs 17-32):
  // +0.7% there; the 32/64-token configs measured 1.4-4% slower with it
  constexpr bool DEPI = KW == 1 && NT <= 2;
  // Asynchronous epilogue (the 64-token config): the consumers stage an item's accumulators and
  // hand the slot to warps 10-11, which store the outputs, free the slot and post the signal while
  // the consumers go on to the next item.
  constexpr bool WSC = false;
#define MOE_AEPI_NT 4  // (judge lab, v146: bs128 +0.5-0.8%)
#define MOE_AEPI_KW2 0
  constexpr bool AEPI = (KW == 1 || (KW == 2 && MOE_AEPI_KW2)) && NT >= MOE_AEPI_NT && !DEPI;
  constexpr bool ITK = AEPI && KW == 1 && NT == 8;  // (WP-IT: the (8,8,1) 64-token kernels)
  constexpr bool FSWC = AEPI;  // (MOE_WPW_FSW: the asynchronous epilogue's short SwiGLU)
#define MOE_GATHER_MIN 4
  constexpr bool XW = false;
  constexpr int RB = 32 * RW;
  constexpr int RGS = RB / 16;
  constexpr int KST = 256 * KW;
  constexpr int T = 8 * NT;
  constexpr int XP = KST * 2 + 16;
  constexpr int WB = RGS * 2048 * KW;
  // Tiles with at least WGMIN 8-token groups run on wgmma (needs every warp on the same k, KW = 1);
  // their activations are 128B-swizzled K-major; smaller tiles keep mma.sync and row-major rows.
#define MOE_WGMIN4 3
  constexpr int WGMIN = (KW == 1 && NT >= 8) ? MOE_WGMIN : ((KW == 1 && NT == 4 && WG4) ? MOE_WGMIN4 : 99);
  constexpr bool HASWG = WGMIN < 99;
#define MOE_WGS_MW 4  // (v941: the MOE_WGSM / MOE_WGSN paths only in the kernels with MW >= this: bs 65-512)
  constexpr bool WGSPL = false;
  constexpr bool F16V = false;
  constexpr int WGPU = 1;
  constexpr bool F16R = false;
  constexpr bool F16MSV = false;
  constexpr bool S6 = false;
  constexpr int SRG = S6 ? 192 : 256;  // scale bytes per row group (6-bit: a pair's lanes hold 12 bytes each)
  constexpr int SB = RGS * SRG * KW;
  constexpr bool ZPV = false;
  // mma.sync covers at most 4 token groups per call: larger tiles must take the wgmma path
  static_assert(!HASWG || (WGMIN >= 2 && WGMIN <= 5), "token groups 5..8 need wgmma");
  constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP;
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
#define MOE_KSX1 4
#define MOE_WP32_DEPN (512 / RB)
  // (2 ways for the 64-token config: +1% at bs256 over 4; 4 elsewhere)
#define MOE_KSX2 MOE_KSX1
  // k split of the last wave's down items: per config (MOE_KSX2: the 16-token config; MOE_KSXK2:
  // the two-k-warp configs, 0 = none beyond KS2)
  // (v800 MOE_E2_KSXNT1 / NT2: the two-k-warp configs' k split per config, 8-token (bs 2-8) / 16-token (bs 9-16) tiles)
  constexpr int KSXK2C = KW != 2 ? 0 : (NT == 1 ? MOE_E2_KSXNT1 : MOE_E2_KSXNT2);
  constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : (NT <= 2 ? MOE_KSX2 : MOE_KSX1)) : (KSXK2C > KS2 ? KSXK2C : KS2);
  constexpr int KSM = KSX > KS2 ? KSX : KS2;  // partial buffers
  // (v693 MOE_WZ_KSXR mask: which roles compile the k-split path -- 1 producer, 2 consumer stage count, 4 epilogue
  // warps, 8 combine, 16 GCP zeroing; the others use KS2. For code-presence bisection with no split items only.)
#define MOE_WZ_KSXR 31
#define MOE_KSXP (((MOE_WZ_KSXR) & 1) ? KSX : KS2)
#define MOE_KSXC (((MOE_WZ_KSXR) >> 1) & 1 ? KSX : KS2)
#define MOE_KSXE (((MOE_WZ_KSXR) >> 2) & 1 ? KSX : KS2)
#define MOE_KSXM (((MOE_WZ_KSXR) >> 3) & 1 ? KSX : KS2)
  // KW = 1 configs (many tiles): a token is combined once its own tiles are done; otherwise after
  // the whole queue (one counter)
  constexpr bool TILEDONE = KW <= 2;
  constexpr bool HSPLC = false;
  // (bisection switches: the producer's, consumers' and completion counts' parts)
  constexpr bool HSPLP = HSPLC;
  constexpr bool HSPLQ = HSPLC;
  constexpr bool HSPLW = HSPLC;
  // single-group tiles (small batches): full-k down items leave sums of squares for a fast combine
#define MOE_SSQ_NT 1
  // (v191: also the two-k-warp configs' 16-token tiles, (4, 2, 1): their direct epilogue is off, so they can)
  constexpr bool SSQ = (NT <= MOE_SSQ_NT || (KW == 2 && NT <= 2)) && KS2 == 1;

  constexpr bool WBLKC = false;
#define MOE_WPS_SEPI_MASK 3
  constexpr bool SEPIC = KW == 2 && RW == 4 && NT <= 2 && MW == 1 && !HSPLC && !AEPI && SSQ && !MOE_XB0V && ((MOE_WPS_SEPI_MASK >> (NT - 1)) & 1);
  // (MOE_WPN_NBAR) slot releases on named barriers: the asynchronous-epilogue one-k-warp configs only
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4 && !(NT == 4 && MW == 1))
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= MOE_GATHER_MIN && !XW && !HSPLP && !MOE_XB0V && !(NT == 4 && MW == 1 && !MOE_WPN_L3MV))
#undef LEAN3C
#define LEAN3C (LEANC && WSC && (NBC || (MOE_WPN_L3MV && NT == 4 && MW == 1))) // (MOE_WPN_LEAN3: needs NBAR and the combined blocks)
#define MOE_L2_CLMW 4
#define MOE_L2_CLMIN 8
#undef MOE_L2_CLDV
#define MOE_L2_CLDV (KW == 1 && NT >= 4 && MW >= MOE_L2_CLMW && LEAN3C && !MOE_PNEXT && MOE_PD == 0)  // (WP-L2: late claim)
  // (MOE_WPS_SEPI buffers: NT 1, two past the ring and NW1S, rows of RB + 4 floats, record after the staging;
  // NT 2, one in the gap before the ring, rows of RB floats, record 256 bytes below the gap)
  constexpr int SEPN = NT == 1 ? 2 : 1;
  constexpr int SEPSP = NT == 1 ? RB + 4 : RB;
  constexpr int SEPB = NT == 1 ? (KW * T * (RB + 4) * 4 + 48 + 127) / 128 * 128 : 0;
  constexpr int SEPR = NT == 1 ? KW * T * (RB + 4) * 4 : -256;
  constexpr int NSIG = 4;
  extern __shared__ __align__(128) unsigned char smem[];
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
  u64* aq_full = reinterpret_cast<u64*>(smem + 704);            // [NS] staged item ready for the epilogue warps
  int* aq_slot = reinterpret_cast<int*>(smem + 736);            // [NS] its ring slot (-1: the end)
  u64* xq = aq_full;                                            // [NS] (MOE_XW) slot handed to warp 10
  u32* bm = reinterpret_cast<u32*>(smem + 1024);                // [32][MW] token bitmaps per expert
  int* wpre = reinterpret_cast<int*>(bm + 32 * MW);             // [32][MW] exclusive popcount prefix
  int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);        // [MAXT] (expert, first pair, tokens, -)
  u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);         // [MAXP]
  signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);  // [MAXP] local expert of (t, slot)
  constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;
  // (and the ring past an 8 KB gap in the two-k-warp configs: v83's layout exactly)
  constexpr int RPAD = (KW - 1) * RW * 1024 * NT;
  unsigned char* stages = smem + (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int M = P.M;
  // (WP-HELP) switches of the (8,8,1) MW 4 / 8 kernels (MOE_HELP_KM); macros: an unused constexpr flips moe_4_2_1_4_1 on line A
#define HKMV (RW == 8 && NT == 8 && ((MW == 4 && ((MOE_HELP_KM) & 1)) || (MW == 8 && ((MOE_HELP_KM) & 2))))
  if (tid == 0) MOE_TR(0, 0, 0);
  if (tid == 0) FTS(0);
  if (tid == 0) E2C(0);
  unsigned char* zbase = stages + NS * STAGE;  // (MOE_ZPAD: 1 KB of zeros)
  if constexpr (ZPV) { if (tid < 64) reinterpret_cast<uint4*>(zbase)[tid] = make_uint4(0u, 0u, 0u, 0u); }
#define PRB(k) do {} while (0)

  // ------------------------------ routing (every CTA) ------------------------------
  constexpr bool EARLY = (NT == 1 || (NT == 2 && KW == 2)) && MW == 1;  // (v198: also the 16-token bs 9-16 config)
  // MOE_PAR: two counter sets, the call's set chosen by a parity word. Every CTA zeroes a slice of
  // the other set (the previous call's, done) at start, and the last CTA to start flips the parity
  // for the next call; no CTA waits on an arrival or resets anything at the end.
  constexpr bool PARV = true;  // (v195: also with the early start: the producer and signaler take the set after rtd)
#define MOE_PAR_OFF 65536  // (trace builds move it past the trace words: 262144)
  constexpr int PAR_OFF = MOE_PAR_OFF, PAR_WORD = MOE_PAR_OFF + 16384;
  int par_r = 0;
  int ft_paro = 0;  // (WP-FAST MOE_FT_PARDM) this CTA's start count, from the routing's atomic
  if (PARV && tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
#define MOE_E2_KRSV (SEPIC && KSX > KS2 && PARV)
#define MOE_E2_KRS_NORV false
#define MOE_E2_KRS_NOEV false
  int ypar_r = 0;
  if (MOE_E2_KRSV && tid == 0) ypar_r = __ldcg(P.ctr + PAR_WORD + 1);  // (v891: the (4,1,1) kernel's own buffer parity)
  int* CB = P.ctr;  // this call's counters
  // The routing ids (this thread's first token) and the global scales are loaded before the
  // barriers below, so the two cold HBM round trips overlap; the scales reach shared memory after
  // the bitmaps (first read in an epilogue, microseconds later).
  int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
  {
    const int t = (SUEPV && warp == 8) ? lane : warp * 32 + lane;
    if (t < M && (warp < 8 || !EARLY || (SUEPV && warp == 8))) { hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
  }
  // (WP-FAST MOE_FT_GSD) the raw scale here, its x 256 at the store after the bitmaps (nothing waits for the load before)
  const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (FT_GSDV ? 1.f : 256.f) : 0.f;
  for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
  if (tid == ((KW == 1 || FT_INITV || SUEPV) ? 352 : 0)) {  // (v969: warp 11, no global loads in flight before the init fence; WP-FAST MOE_FT_INIT: also KW 2)
    for (int s = 0; s < NS; ++s) {
      mbar_init(smem_addr(&bars[s]), 1);
      mbar_init(smem_addr(&bars[NS + s]), 8);
    }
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
    if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) mbar_init(smem_addr(stages + NS * STAGE + (ZPV ? 1024 : 0) + MOE_WPA_BUFB - 16), 1);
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
  if constexpr (SUEPV && !SUEPPV) {
    if (warp == 8) {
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
        for (int st = 0; st < SUE; ++st) {
          const u32 full = sbars0 + st * 8;
          if (lane == 0) {
            int4* fi = reinterpret_cast<int4*>(&info[st]);
            fi[0] = make_int4(sitem, 1, tile, rb);
            fi[1] = make_int4(0, st, st == ST1 - 1, n);
            fi[2] = make_int4(p0, e, 0, 0);
            mbar_arrive_tx(full, WB + SB + n * KST * 2);
            bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
          }
          __syncwarp();
          if (r >= 0)
            bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
        }
      }
      __syncwarp();
      if (lane == 0) { mbar_arrive(smem_addr(eis)); FTS(29); }
    }
  }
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
      int4 v0 = hv0, v1 = hv1;
      if (t0 != warp * 32) { v0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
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
#pragma unroll
    for (int e = 0; e < 32; ++e) {
      const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
      if (lane == e) mine = b;
    }
    bm[lane * MW + (t0 >> 5)] = mine;
  }
  if (tid < 64) gsm[tid] = FT_GSDV ? hgs * 256.f : hgs;
  if (PARV && tid == 0) scal[14] = par_r;
  if (MOE_E2_KRSV && tid == 0) scal[11] = ypar_r;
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
    if (FT_PARDV && warp == 9 && lane == 0) ft_paro = atomicAdd(CB + 6, 1);  // (MOE_FT_PARDM: consumed by the signaler)
    if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {  // (v891: the last CTA to start flips the (4,1,1) buffer parity)
      if (!FT_PARV && (EARLY ? tid == 33 : (warp == 9 && lane == 1))) {
        if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);
      }
    }
  }
  if (tid == 0) MOE_TR(0, 10, 0);
  if (tid == 0) FTS(33);
#define MOE_FSTV (NT >= MOE_GATHER_MIN && KW == 1 && NT == 4 && MW == 1 && !NBC && !EARLY)
#define MOE_FSTDV false
  if constexpr (MOE_FSTV && !MOE_FSTDV) {
    static_assert(!MOE_FSTV || (KST == 256 && sizeof(StageInfo) == 48 && ST1 > NS), "wp32_fst: one-k-warp stages, 48-byte records");
    if (warp == 8) {
      asm volatile("bar.arrive 2, 384;" ::: "memory");  // (v832: the tables barrier, without waiting for it)
      if (lane == 0) MOE_TR(1, 40, 0);
      if (lane == 0) FTS(25);
      wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
               (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32,
               0
               );
      if (lane == 0) MOE_TR(1, 41, 0);
      if (lane == 0) FTS(29);
    }
  }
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
    if constexpr (NT > 1 && !EARLY) {  // (the early start's producer derives its first item from index-order tiles)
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
#define MOE_WPMIX_K 5
#define MOE_WPMIX_HT 16
#define MOE_WPMIX_NT 8
#define MOE_WPMIX_MW 8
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
    }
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
    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), MOE_E2_KRSV ? o + k * T + scal[11] * MAXP : 0);
    int tot_t = nt, tot_p = c;
    for (int s = 16; s > 0; s >>= 1) {
      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
    }
    __syncwarp();
    if (lane == 0) {
      // about MOE_SPLW waves of down items, taken from the last (smallest) tiles, split KSX ways
      // (v691 MOE_SPLW8 f: the 64-token config's split amount in waves of down items; other configs keep MOE_SPLW)
      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : MOE_SPLW) * gridDim.x / (NRB2 * KS2))) : 0;
      const int tsplit = tot_t - nspl;
      scal[0] = tot_t;
      scal[1] = NRB1 * tot_t;
      scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
      scal[3] = tot_p;
      scal[4] = tsplit;
      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;  // first pair with KSX partials
      if (MOE_E2_KRSV && !MOE_E2_KRS_NORV && blockIdx.x == 0) {  // (v891: this call's split rows, zeroed by the next (4,1,1) call)
        P.ctr[PAR_WORD + 2 + 2 * scal[11]] = scal[5];
        P.ctr[PAR_WORD + 3 + 2 * scal[11]] = tot_p;
      }
    }
  }
  if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory"); } else  // (v832: warp 8 arrived)
  if constexpr (EARLY) consumer_sync(); else __syncthreads();
  if (tid == 0) mbar_arrive(smem_addr(rtd));  // the producer reads the tables after this
  }
  if (tid == 0) MOE_TR(0, 11, 0);
  if (tid == 0) FTS(3);
  constexpr bool GATHER = NT >= MOE_GATHER_MIN;  // gate/up activations gathered tile-major first
#define MOE_XDIR_MW 16
  // (v651 MOE_XDIR) the first item's rows straight from x: a macro, not a new constexpr local (locals alone
  // re-schedule other configs' kernels)
#define MOE_XDIRV (GATHER && KW == 1 && NT == 4 && MW <= MOE_XDIR_MW)
#define MOE_XRELV (GATHER && KW == 1 && NT == 4)
#define MOE_RT_WRELV (MOE_XRELV && MW > 1)  // (v969: the XREL kernels except bs17-32's, whose first copies are wp32_fst's)
  // (v652 MOE_KRED) macros, not new constexpr locals (locals alone re-schedule other configs' kernels)
#define MOE_KREDV (AEPI && !SSQ && !SEPIC && KW == 1 && KS2 == 1 && KSX > KS2 && GATHER && !GOFF)  // (the zeroing: the consumers' gather, or GCP's warps 9-11; v656)
#define MOE_KSMC (MOE_KREDV ? 1 : KSM)
  // The rest of routing (pair list, gather) runs on the consumer warps: the producer warpgroup
  // leaves now, so the first item's weights stream meanwhile; rdy releases the activation copies.
  constexpr bool GOFF = false;
  // v300 MOE_GCP: warps 9-11 gather (cp.async of the CTA's activation rows into the x regions of ring slots
  // 1..NS-1, which no copy writes before every CTA's gather is released; then convert and store from shared
  // memory with a few registers each), so the consumers start the cold warm-up stage right after the pair list
  constexpr bool GCP = GATHER && !GOFF && NT >= MOE_GCP_NT;
      // (the gather as a function of the thread, the thread count and rows per batch: the consumer
  // warps or, with MOE_GOFF, warps 9-11 while the consumers run the warm-up stage)
  if (warp < 8) {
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
    if constexpr (GOFF || GCP) {
      if (tid == 0) mbar_arrive(smem_addr(plr));  // (warps 9-11 gather; the consumers go on to the warm-up stage)
    } else if constexpr (GATHER) {
      if (MOE_XDIRV && tid == 0) mbar_arrive(smem_addr(plr));  // (v651: the pair list for the producer's direct first-item rows)
      if constexpr (MOE_KREDV) {
        // (v652) this CTA's slice of the split pairs' accumulator rows (ypart slice 0, pairs psplit .. P) zeroed; the
        // gather's barrier and release below order it before every piece's adds
        const int nz = (scal[3] - scal[5]) * 1024;
        const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;  // (v693: 32-bit)
        float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
        for (int i = zb + tid; i < ze; i += 256) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      // This CTA's share of the pairs: their activation rows, gathered into the gate/up GEMM's
      // stage-major layout [tile][stage][T rows][XP bytes]; then count this CTA done.
      const int np_all = scal[3];
      const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;  // (v693: 32-bit, no division call)
      const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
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
      if (!MOE_XRELV && tid == 0) red_release_add(CB + 3, 1);  // (MOE_XREL: the signaler releases it after rdy)
    }
    if (tid == 0) mbar_arrive(smem_addr(rdy));
  }
  int ntiles = 0, n1 = 0, total = 0, tsplit = 0, psplit = 0;
  if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp == 8) { if (lane == 0) mbar_sleep(smem_addr(rtd), 0); __syncwarp(); if (lane == 0) MOE_TR(1, 42, 0); } }  // (v832)
  if (warp < 8 || !EARLY) { ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5]; }
  int* head = CB;
  int* done2 = CB + 1;
  int* cnt1 = CB + 8;
  int* cnt2 = CB + 8192;  // per tile: down items done

  // Registers move from the producer warpgroup (warps 8-11: producer, signaler, two idle) to the
  // two consumer warpgroups. The consumer code is reachable only after the increase.
  if (warp >= 8) {
    if constexpr (SUEPPV) {
      if (warp == 8) {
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
          for (int st = 0; st < SUE; ++st) {
            const u32 full = sbars0 + st * 8;
            if (lane == 0) {
              int4* fi = reinterpret_cast<int4*>(&info[st]);
              fi[0] = make_int4(sitem, 1, tile, rb);
              fi[1] = make_int4(0, st, st == ST1 - 1, n);
              fi[2] = make_int4(p0, e, 0, 0);
              mbar_arrive_tx(full, WB + SB + n * KST * 2);
              bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
            }
            __syncwarp();
            if (r >= 0)
              bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
          }
        }
        __syncwarp();
        if (lane == 0) { mbar_arrive(smem_addr(eis)); FTS(29); }
      }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");
    if (lane == 0) FTS(20 + warp - 8);
    {  // (WP-COLD MOE_LATE9 = ns: warps 9-11 spin before their roles, so their cold role code is fetched after the
       // routing / producer start; MOE_LATE9_CFG = config mask as MOE_WCC_CFG)
      constexpr int L9B = RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8));
      if ((MOE_LATE9_CFG & L9B) && warp >= 9) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < (MOE_LATE9)) {} }
    }
    if (warp == 8 && lane == 0) MOE_TR(1, 43, 0);
    if constexpr (GCP) {
      if (warp >= 9) {
        // This CTA's share of the pairs' activation rows: cp.async (16 B per thread and chunk, no registers held)
        // into the x regions of slots 1..NS-1 (RPS rows of 8 KB each), then per row the stage-major layout
        // (wgmma tiles: swizzled K-major FP16) stored from shared memory; then the CTA counts itself gathered.
        constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
        static_assert(CAP >= 1, "MOE_GCP: no room for a gathered row in the ring's x regions");
        const int gt = tid - 288;
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
#define WZG(k) do {} while (0)
        WZG(0);
        const int np_all = scal[3];
        const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;  // (v691: no 64-bit division call)
        const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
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
        if constexpr (MOE_KREDV && (((MOE_WZ_KSXR) >> 4) & 1)) {
          // (v656) this CTA's slice of the split pairs' accumulator rows zeroed, ordered before the release below
          const int nz = (scal[3] - scal[5]) * 1024;
          const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
          float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
          for (int i = zb + gt; i < ze; i += 96) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          group_sync(3, 96);
        }
        // the scratch's generic reads before the async-proxy copies that later fill these slots
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (gt == 0) {
          PRB(8); red_release_add(CB + 3, 1);
          WZG(3);
        }
      }
    }
    if (warp >= 10) {
      if constexpr (AEPI || SEPIC) {
        // ------------------------------ epilogue warps ------------------------------
        const int et = tid - 320;
        // The staged epilogue's stores, thread t0 of nthr: SwiGLU into the intermediate (gate/up
        // items) or y / its fp32 partials (down items), from the item's staged accumulators.
        int e2yp = 0;  // (v891: the (4,1,1) buffer parity, read after the routing)
        auto epi_stores = [&](const StageInfo& f, const float* stg, int t0, int nthr) {
          constexpr int SP = SEPIC ? SEPSP : RB + 4;
          const int ntl = (f.n + 7) >> 3;
              const int nn = f.n;
              if (f.phase == 1) {
                // gate rows 16 j + 0..7 and up rows 16 j + 8..15 of the item give intermediate 8 j + 0..7
                const float gsc = gsm[f.e] * (W0SEK ? 64.f : 1.f);  // (MOE_W0_S6E: MOE_S6O's x64 here)
                const float gke = -1.4426950408889634f * gsc;  // (exp(-g gsc) = 2^(g gke))
                const float gs2 = gsc * gsc;
                auto swiglu2 = [&](int tok, int row) -> u32 {  // rows row, row + 1 (gate) and +8 (up)
                  float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
                  constexpr int K2A = (FSWC && KW == 1) ? 1 : 0;  // (FSW, one k-warp: loaded below instead)
#pragma unroll
                  for (int k2 = K2A; k2 < KW; ++k2) {
                    const float* r = stg + (k2 * T + tok) * SP + row;
                    const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
                    g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
                  }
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
                  g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
                  return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
                };
                if (HASWG && ntl >= WGMIN) {
                  // the down GEMM runs this tile on wgmma: per 64-k chunk and token, 8 swizzled 16-byte
                  // groups; group pc holds positions 8 lc .. 8 lc + 7 (lc = pc ^ token % 8), i.e. k pairs
                  // 16 e + 4 (lc / 2) + 2 (lc % 2) + {0, 1}
                  u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
                  const int nr = ZPV ? (nn + 7) & ~7 : nn;  // (MOE_ZPAD: the padding tokens' rows as zeros)
                  // (o = t0 + k nthr: pc fixed, the (chunk, token) pair stepped by nthr / 8 <= nr tokens)
                  const int pc = t0 & 7, rst = nthr >> 3;
                  int c64l = (t0 >> 3) / nr, tok = (t0 >> 3) - ((t0 >> 3) / nr) * nr;
                  for (; c64l < RB / 128; tok += rst, c64l += tok >= nr ? 1 : 0, tok -= tok >= nr ? nr : 0) {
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
                      if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NOEV)  // (v891) the piece adds into the pair's one row of ykz[ypar]
                        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(P.ypart + ((size_t)e2yp * MAXP + f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                      else
                      *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                    }
                    if (full_k) {
                      const float4 w = NT == 2 ? __ldg(reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4))  // (v915)
                                               : *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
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
                  else if (MOE_KREDV)  // (v652) added into the pair's one accumulator row
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                  else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                }
        }
              }
        };
        if constexpr (SEPIC) {
          if constexpr (EARLY && KSX > KS2) {
            // (v657 / v800) with the early start warps 8-11 skip the routing: a k-split build needs the split tile here
            // (KSX == KS2 builds never read it: every down item is full k)
            if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
            __syncwarp();
            tsplit = scal[4];
          }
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
          unsigned char* sepi0 = NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384;
          for (int qe = 0;; ++qe) {
            const int b = qe % SEPN;
            const unsigned char* sb = sepi0 + b * SEPB;
            mbar_sleep_h<MOE_WPS_ESUS>(smem_addr(&aq_full[b]), (qe / SEPN) & 1);
            const StageInfo f = W0RHK ? reinterpret_cast<const StageInfo*>(stages - 1024)[qe & 3] : *reinterpret_cast<const StageInfo*>(sb + SEPR);
            const int j = qe % NSIG;
            if (f.item >= 0) {
              epi_stores(f, reinterpret_cast<const float*>(sb), et, 64);
              __syncwarp();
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
        u32 tmc_ph = 0u;  // (v719: the bulk copy mbarrier's phase)
        for (int qe = 0;; ++qe) {
          mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
          const int sl = aq_slot[qe % NS];
          const int j = q_sig % NSIG;
          if (sl >= 0) {
            const StageInfo f = info[sl];
            if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) {
              // (v719) the first nb tokens by the bulk copy past the ring, the rest straight from the slot meanwhile
              unsigned char* const wbuf = stages + NS * STAGE + (ZPV ? 1024 : 0);
              constexpr int SP = RB + 4;
              const float* const stg = reinterpret_cast<const float*>(stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0) + (IT2X && f.n <= 8 ? IT2XOFF : 0));
              // gate/up epilogue (FSW math, as epi_stores) of tokens [tlo, thi) from FP32 rows at src
              auto wpa_g1 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
                const int nn = f.n, ntl = (nn + 7) >> 3;
                if constexpr (HKMV) {
                  // (WP-HELP MOE_HELP_ED) the same elements per thread and the same math, strength-reduced
                  const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f);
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
                const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f);  // (MOE_IT_S6E: MOE_S6O's x64 here)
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
                const float gsc = gsm[32 + f.e] * (ITE ? 64.f : 1.f);  // (MOE_IT_S6E: MOE_S6O's x64 here)
                const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
                float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
                const int te = min(thi, f.n);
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
                    float* yr = MOE_KREDV ? P.ypart + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et : yb + (size_t)tlo * 4096 + 4 * et;
                    for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
                      float4 v = *reinterpret_cast<const float4*>(s);
                      v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                      if (false) {}
                      else if (MOE_KREDV)
                        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(yr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                      else *reinterpret_cast<float4*>(yr) = v;
                    }
                  }
                  return;
                }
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
                  else if (MOE_KREDV)
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                  else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                }
              };
              int nn = f.n;
              if constexpr (TMKB(2)) asm volatile("" : "+r"(nn));
              const int nb = min(nn, (int)(MOE_F32T));
              const u32 bytes = (u32)(nb * (SP * 4));
              const u32 cb = smem_addr(wbuf + MOE_WPA_BUFB - 16);
              group_sync(MOE_WPA_EB, 64);  // (both epilogue warps are done reading the previous copy)
              constexpr bool itgc = false;
              [[maybe_unused]] float* gscr = reinterpret_cast<float*>(const_cast<u32*>(P.w2h)) + (size_t)blockIdx.x * (MOE_WPA_GSCR / 4);
              if constexpr (TMKB(4)) asm volatile("" : "+l"(gscr));
              constexpr int eld = 0;
              if (et == eld && !itgc) {
                mbar_arrive_tx(cb, bytes);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_addr(wbuf)), "r"(smem_addr(stg)), "r"(bytes), "r"(cb) : "memory");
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
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);  // (MOE_WPN_NBAR: the 2 epilogue warps + the producer)
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);  // (two warps: the slot's 8 arrivals)
              MOE_WET(3);
              const float* cpy = reinterpret_cast<const float*>(wbuf);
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
              {
              if (f.phase == 1) wpa_g1(f, cpy, 0, nb);
              else wpa_g2(f, cpy, 0, nb);
              }
              if constexpr (MOE_TMGV && !TMKB(0))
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
            } else
            {
            epi_stores(f, reinterpret_cast<const float*>(stages + (MOE_XB0V ? 0 : sl) * STAGE), et, 64);
            MOE_WET(2);
            __syncwarp();
            if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);  // (MOE_WPN_NBAR: the 2 epilogue warps + the producer)
            else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);  // (two warps: the slot's 8 arrivals)
            MOE_WET(3);
            }
            MOE_WET(4);
            if (et == 0) {
              mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
              sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
            }
          } else if (et == 0) {
            mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
            sinfo[j] = make_int2(-1, 0);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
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
            if (lane == 0) mbar_sleep(smem_addr(&xq[s2]), (it2 / NS) & 1);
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
  if (warp == 8) {
    // ------------------------------ producer ------------------------------
    if constexpr (MOE_FSTV && MOE_FSTDV) {  // (v834 MOE_WP32_FSTD: after the warpgroup's setmaxnreg.dec)
        wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
                 (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32, 0
                 );
    }
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
    int it = 0;
    int item = 0;
    bool gathered = false, routed = false;
    int gtile = -1;  // MOE_TGATH: the gate/up tile last known gathered
    // The first wave is static (CTA b takes item b); the queue hands out items from gridDim on.
    item = blockIdx.x;
    int early = 0;
    if (lane == 0) FTS(24);
    if (lane == 0) MOE_TR(1, 44, 0);
    int nb_le = -1000;  // (MOE_WPN_NBAR with LEAN) the stage index of the last item-ending stage
    u32 nb_held = 0;  // (MOE_WPN_NBAR) bit s: the stage last issued into slot s ends its item (the epilogue warps release it)
    if constexpr (EARLY && !GATHER && !HASWG && !SUEPV) {
      // bs 1 config: this warp works out its first item from the token ids
      // itself (same per-expert counts, index-order tiles and offsets as the routing) and issues
      // its first stages while warps 0-7 are still routing.
      u32 em = 0;
      if (lane < M) {
        const int4 v0 = reinterpret_cast<const int4*>(P.ids)[lane * 2], v1 = reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];
        const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int e = ev[j] - P.local_start;
          em |= (unsigned)e < 32u ? 1u << e : 0u;
        }
      }
      u32 mybm = 0;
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
            mbar_arrive_tx(full, WB + SB + n * KST * 2);
          }
          __syncwarp();
          if constexpr (WBLKC) {
            if (lane == 0) bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, pol_w);
          } else
          if (lane < KW * 2) {
            const int kw = lane >> 1;
            const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;
            if (lane & 1) bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * SRG, essrc + blk * SRG, RGS * SRG, full, pol_w);
            else bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);
          }
          if (r >= 0 && r < n)
            bulk_g2s(stage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, pol_x);
        }
      }
    }
    if constexpr (EARLY && !SUEPV) {  // the consumers start computing only now: their compute starved this issue
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(eis));
      if (!FT_E4V && lane == 0) FTS(29);
    }
    if constexpr (EARLY) {
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      if (lane == 0) FTS(30);
      ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5];
      if constexpr (SUEPV) {  // (SU_EP: the prologue issued the first SUE stages when the first item is a gate/up item)
        constexpr int SUE = (NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN);
        early = item < n1 ? SUE : 0;
      }
      if constexpr (PARV) {  // (v195: this call's counter set, chosen during the routing)
        CB = P.ctr + scal[14] * PAR_OFF;
        head = CB; done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
      }
    }
#define MOE_PD 0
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
#define MOE_PNEXT 0
    // MOE_PNEXT: the next item is decoded during this one (before a mid-item slot wait, where the
    // producer is ahead anyway), so an item boundary costs a few instructions
    int pn_item = -1, pn_pack = 0;  // (phase - 1 | tile << 1 | rb << 11 | ks << 18 | kss << 24)
    for (;;) {
      if (item >= total) {
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, (LEANC ? it - NS == nb_le : (nb_held >> s) & 1) ? 96 : 288);
        }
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
      // The next item, claimed ahead so its latency hides behind this item. Inline PTX: a plain
      // atomicAdd here is warp-aggregated by the compiler, whose shuffle of the result made the
      // producer wait for the round trip before issuing this item's stages.
#define MOE_L2_CLAIM() asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
                   : "=r"(next) : "r"(lane), "l"(head) : "memory")
      if constexpr (!MOE_L2_CLDV) {
      if constexpr (KW == 2) {  // (v1111: (4,*,1) kernels; a bounded inc is not warp-aggregated by ptxas)
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
                     : "=r"(next) : "r"(lane), "l"(head) : "memory");
      } else
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
                   : "=r"(next) : "r"(lane), "l"(head) : "memory");
      }
      int phase, tile, rb, ks, kss;
      int hh = 0;  // MOE_HSPL: 0 whole item, 1 / 2 the low / high 64-row half
      if (MOE_PNEXT && pn_item == item) {
        phase = (pn_pack & 1) + 1; tile = (pn_pack >> 1) & 1023; rb = (pn_pack >> 11) & 127; ks = (pn_pack >> 18) & 63; kss = pn_pack >> 24;
      } else if constexpr (MOE_KSXP == KS2) {
        int idx;
        decode_item(item, ntiles, NRB1, NRB2 * KS2, phase, tile, idx);
        if (phase == 1) { rb = idx; ks = 0; kss = 1; } else { rb = idx / KS2; ks = idx - rb * KS2; kss = KS2; }
      } else {
        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, phase, tile, rb, ks, kss);
      }
      const int nst = phase == 1 ? ST1 : (HSPLP && hh ? 4 : (kss == MOE_KSXP ? 16 / (KW * MOE_KSXP) : 16 / (KW * KS2)));
      // (WP-L2) late claim: stage ccl of this item claims the next one (<= 0: here, as before); one register, 1 << 20 once claimed
      int ccl = MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
      if constexpr (MOE_L2_CLDV) { if (ccl <= 0) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
      const int4 tl = tiles[tile];
      const int e = tl.x, p0 = tl.y, n = tl.z;
      const int nrg_tot = phase == 1 ? 512 : 256;
      const bool f16t = F16R && HASWG && (F16MSV || (n + 7) / 8 >= WGMIN);  // (FP16 tile: the _POSH words)
      const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(
          phase == 1 ? (f16t ? P.w13h : P.w13) + (size_t)e * (8192 * 512) : (f16t ? P.w2h : P.w2) + (size_t)e * (4096 * 512));
      const unsigned char* ssrc = phase == 1 ? P.s13 + (size_t)e * (8192 * SRG) : P.s2 + (size_t)e * (4096 * SRG);
      const int kc_item = phase == 1 ? 0 : ks * (kss == MOE_KSXP ? 16 / MOE_KSXP : 16 / KS2);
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
      // (v651) the CTA's first item (the static first wave: item == blockIdx.x), a gate/up item of an mma.sync tile:
      // its rows from x after the pair list, no wait for the all-CTA gather
      const bool xdir = MOE_XDIRV && item == (int)blockIdx.x && phase == 1 && !(HASWG && (n + 7) / 8 >= WGMIN);
      if (xdir) {
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
      }
      if constexpr (LEANC) lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
      int st_first = 0;
      if (MOE_FSTV && MOE_XDIRV && item == (int)blockIdx.x && phase == 1) {  // (v836: issued by wp32_fst)
        if (xdir) { st_first = NS; it += NS; csrc += NS * cstep; }
      }
      for (int st = st_first; st < nst; ++st, ++it) {
        if constexpr (MOE_L2_CLDV) { if (st >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
        u32 nb_was = 0;  // (MOE_WPN_NBAR) the slot's previous stage ended its item
        if constexpr (NBC && LEANC) {
          static_assert(!LEANC || (ST1 >= NS && 16 / (KW * MOE_KSXP) >= NS && 16 / (KW * KS2) >= NS), "LEAN: items of >= NS stages");
          nb_was = it - NS == nb_le;
          if (st == nst - 1) nb_le = it;
        } else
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
        if constexpr (LEAN3C) {
          // (MOE_WPN_LEAN3) the item's remaining stages, every copy from one elected lane
          const u32 lrest3 = ((1u << (nst - st)) - 1u) << kc0;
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
              const int l4e = MOE_L2_CLDV && ccl < nst - 1 ? ccl : nst - 1;  // (WP-L2: the sub-loop stops at the claim stage)
              if ((MOE_WPN_L4V || NT >= 8) && stl >= NS && stl < l4e) {
                for (;;) {
                  asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sl) : "memory");
                  if (elect_one()) {
                    mbar_arrive_tx(fl, ltx3);
                    const u32 sd = stage0 + sl * STAGE;
                    bulk_g2s(sd, wq, WB + SB, fl, pol_w);
                    if (wgl) {
#pragma unroll
                      for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
                    } else {
                      bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
                    }
                  }
                  __syncwarp();
                  wq += wqs; xq += xqs;
                  ++it; ++stl;
                  if (++sl == NS) sl = 0;
                  fl = bars0 + sl * 8;
                  if (stl == l4e) break;
                }
                nb_was = 0;   // (stage it - NS is this item's)
                nb_le = it;   // (the stage below ends the item)
              }
              if constexpr (MOE_L2_CLDV) { if (stl >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
              if constexpr (NBC) { if (it >= NS) nb_sync(MOE_WPN_NBID + sl, nb_was ? 96 : 288); }
              else { if (lane == 0) mbar_sleep(bars0 + (NS + sl) * 8, ph3 ^ 1); __syncwarp(); }
              if (elect_one()) {
                if (stl == 0 || stl == nst - 1) {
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
        } else if constexpr (LEANC) {
          if ((lrdy >> kc0) & 1) {  // (KW 1: one k chunk per stage; gate/up once gathered, down once the chunk is ready)
            if constexpr (NBC) {
              if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
            }
            if (lane == 0) {
              if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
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
            continue;
          }
        }
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
        }
        if (lane == 0) {
          if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          if (MOE_RT_WRELV && it == 0) mbar_sleep(smem_addr(eis), 0);  // (v969: first copy after this CTA's gather release)
          {
          int4* fi = reinterpret_cast<int4*>(&info[s]);
          fi[0] = make_int4(item, phase, tile, rb);
          fi[1] = make_int4(ks, st, st == nst - 1, n);
          fi[2] = make_int4(p0, e, hh, 0);
          }
          const bool wgt = HASWG && (n + 7) / 8 >= WGMIN;
          mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
        }
        __syncwarp();
        if constexpr (WSC) {
          static_assert(!WSC || (WB == 32768 && (SB == 4096 || SB == 3072) && RGS == 16), "combined stage blocks: 16 row groups, one k chunk");
          if (lane == 0)
            bulk_g2s(stage0 + s * STAGE, (phase == 1 ? (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc13h : P.wc13) + ((size_t)(e * 16 + kc0) * 32 + rb) * (WB + SB)
                                                     : (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc2h : P.wc2) + ((size_t)(e * 16 + kc0) * 16 + rb) * (WB + SB)), WB + SB, full, pol_w);
          if constexpr (LEANC) csrc += cstep;
        } else {
        if constexpr (WBLKC) {
          if (lane == 0)
            bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + kc0 / KW) * (WB + SB)
                                                     : P.wb2 + ((size_t)(e * NRB2 + rb) * ST2 + kc0 / KW) * (WB + SB)), WB + SB, full, pol_w);
        } else
        if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
        csrc += cstep;
        }
        if (phase == 2) {
          // chunks of the intermediate this stage reads: known ready (rmask) or polled
          u32 need = ((1u << (HSPLP && hh ? 4 : KW)) - 1u) << kc0;
          if ((rmask & need) != need) {
            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
            rmask = __ballot_sync(0xffffffffu, ok);
            if constexpr (LEANC) lrdy = rmask;
            if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (lane == 0 && (rmask & need) != need) {
            MOE_TR(1, 6, item);
            for (int kw = 0; kw < (HSPLP && hh ? 4 : KW); ++kw)
              while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < MOE_WP32_DEPN) {}
            MOE_TR(1, 7, item);
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
        }
        if (xdir) {
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
        } else
        if (phase == 2 || GATHER) {
          bool xdef = false;
          if (phase == 1 && !gathered) {
            if (lane == 0) {
              MOE_TR(1, 25, item);
              while (ld_acquire(CB + 3) < (int)gridDim.x) {}
              asm volatile("fence.proxy.async.global;" ::: "memory");
              PRB(9);
              MOE_TR(1, 26, item);
            }
            __syncwarp();
            gathered = true;
            if constexpr (LEANC) lrdy = 0xffffffffu;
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
        if constexpr (XW) {  // (the slot's record is written and its expected bytes posted)
          if (lane == 0) mbar_arrive(smem_addr(&xq[s]));
        }
      }
      if constexpr (MOE_L2_CLDV) { if (ccl < (1 << 20)) MOE_L2_CLAIM(); }
      item = MOE_PNEXT ? pn_item : (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
    }
    return;
  }

  if (warp == 9) {
    // ------------------------------ signaler ------------------------------
    // Publishes finished items (gate/up: per tile; down: total) once their outputs are stored,
    // off the consumers' critical path.
    if constexpr (EARLY && PARV) {  // (v195: the counter set, known after the routing tables)
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      CB = P.ctr + scal[14] * PAR_OFF;
      done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
    }
    if constexpr (MOE_XRELV) {  // (v654) this CTA's gather, ordered by the consumers' barrier and rdy, released here
      if (lane == 0) { mbar_sleep(smem_addr(rdy), 0); red_release_add(CB + 3, 1);
        if (MOE_RT_WRELV) mbar_arrive(smem_addr(eis));  // (v969: the producer's first copies may go now)
        FTS(36);
      }
    }
    if constexpr (FT_PARDV) {
      if (lane == 0 && ft_paro == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]);
    }
    if constexpr (FT_PARV) {
      // (WP-FAST MOE_FT_PAR) this CTA's start counted and the last CTA's parity flips, here instead of in the routing
      // (the routing barrier waited for these atomics' round trip); scal[14] / scal[11] were set during the routing
      if (lane == 0) { if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]); FTS(34); }
      if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {
        if (lane == 1) { if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]); }
      }
    }
    if (lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        // The release is cumulative: the consumers' stores, seen through the CTA-scope barrier
        // above, are visible to whoever acquires the counter.
        // (MOE_HSPL: a whole down item counts 2 on its tile, a half 1)
        red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), HSPLW && TILEDONE && si.x >= 2 ? (si.x == 3 ? 1 : 2) : 1);
      }
      E2C(10);
    }
    return;
  }
  return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");
  if (tid == 0) FTS(5);
  if (tid == 0) MOE_TR(0, 15, 0);
  if constexpr (EARLY) mbar_wait(smem_addr(eis), 0);
  if (tid == 0) FTS(6);

  // ------------------------------ consumers ------------------------------
  const int kw = warp % KW, rw = warp / KW;
  int q_item = 0, q_epi = 0;
  int q_em = 0;  // (MOE_W0_QM: q_epi % NS)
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
#define MOE_WOFF ((kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
#define MOE_S5BR(K)
#define MOE_S5DS(K)
#define MOE_S5WG(K)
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
  // (single-group configs: the post-norm weights in shared memory past the ring, copied while the
  // first stage is on its way; the down epilogue reads them there instead of from L2. The first
  // epilogue's consumer barrier orders these stores before its reads.)
  constexpr bool NW1G = SSQ && NT == 2 && KW == 2 && 2 * RPAD >= 16384 && !SEPIC;  // (the 16-token config: the gap before the ring)
  if constexpr ((SSQ && NT == 1) || NW1G) {  // (v191: the room past the ring exists for the one-group configs only)
    float4* nw1s4 = reinterpret_cast<float4*>(NW1G ? stages - 16384 : stages + NS * STAGE);
    for (int i = tid; i < 1024; i += 256) nw1s4[i] = reinterpret_cast<const float4*>(P.nw1)[i];
  }
  if (tid == 0) FTS(7);
  int it = 0;
  bool w0eb = false;  // (MOE_W0_EB: this item's staging buffer already seen free)
  typename wpn_cond<((MOE_W0_HPK) & 4) != 0, u32, bool>::type w0hp = 0;  // (MOE_W0_HP: the next item's first-stage barrier already seen complete)
#define MOE_WTR0(st)
#define MOE_WTR1(st)
  // (IL, t3/IL/mk_il1.py) per-path consumer item loop of the (8,8,1) MW 4 / 8 kernels (see the patch's docstring)
#define ILK (S6 && MOE_S6OV && ITX && !MOE_XB0V && NBC && !F16V && !CDZK && !W0CSK && !W0QMK && !SEPIC && ((((MOE_IL_M) >> (MW / 8)) & 1) != 0))
#define ILB(b) ((((MOE_IL_K) >> (b)) & 1) != 0)
  if constexpr (ILK) {
    static_assert(!ILK || (KW == 1 && NT == 8 && AEPI && HASWG && WGMIN == 3 && !WGSPL && MOE_WPA_BUFB > 0 && ITE), "IL: the (8,8,1) MW 4 / 8 kernels");
#define IL_WOFF MOE_WOFF
#define IL_SOFF MOE_SOFF
#define IL_XOFF MOE_XOFF
    int s = 0, qm = 0;
    u32 ph = 0;
    StageInfo f;
    constexpr u32 il_t = 0;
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
  for (;;) {
    int s, ntl;
    u32 ph;
    StageInfo f;
    // Stage info read and dispatched once per item, except for KW = 1 with a k split, where the
    // per-stage loop measures faster.
    // Stage info read and dispatched once per item (every config)
    if constexpr (true) {
    s = it % NS;
    ph = (it / NS) & 1;
    if constexpr (W0HPK && ((MOE_W0_HPK) & 2) != 0) {
      const bool hp0 = w0hp; w0hp = 0;
      if (!hp0) mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
    } else {
    if (!(W0HPK && w0hp)) mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
    if constexpr (W0HPK) w0hp = 0;
    }
    W0TS(5, q_epi);
    if constexpr (MOE_W0_EBP == 1) W0EBT();
    f = info[s];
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
    ntl = (f.n + 7) >> 3;
    // (MOE_ZPAD: this lane's token in the item's last group is padding)
    const bool zpl = ZPV && g >= f.n - 8 * (ntl - 1);
    if (tid == 0) MOE_TR(0, 1, MOE_TRI(f.item));
    const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
#define MOE_T(x)
    // All of the item's stages with the token-group count fixed at compile time: the stage info
    // is read and dispatched once per item. K = NTL for mma.sync, 100 + NTL for wgmma. The
    // item's last slot stays held for the epilogue's staging.
// Multi-group tiles: the loop waits at its top, so the (fully unrolled) stage body is emitted once
// (the bottom-tested form below is inverted by the compiler, which duplicates the body). Single-
// group tiles keep the bottom-tested form, which measures faster there.
#define MOE_WGXV false
#define MOE_BOT1V false
#define MOE_WGSNV true
#define MOE_WGSN_M 0x8888
#define MOE_WGSN_PRE 0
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
    if (HASWG && ntl >= WGMIN) {
      if constexpr (HASWG) {
        switch (ntl) {
          case 2: if constexpr (WGMIN <= 2) { CDZ_CASE(102) MOE_RUN_ITEM(102) } break;  // (no code for paths WGMIN rules out)
          case 3:
            if constexpr (WGMIN <= 3) { CDZ_CASE(103) MOE_RUN_ITEM(103) } break;
          case 4: if constexpr (WGMIN <= 4) { CDZ_CASE(104) MOE_RUN_ITEM(104) } break;
          case 5: if constexpr (NT >= 5) { CDZ_CASE(105) MOE_RUN_ITEM(105) } break;
          case 6: if constexpr (NT >= 6) { CDZ_CASE(106) MOE_RUN_ITEM(106) } break;
          case 7: if constexpr (NT >= 7) { CDZ_CASE(107) MOE_RUN_ITEM(107) } break;
          default: if constexpr (NT >= 8) { CDZ_CASE(108) MOE_RUN_ITEM(108) } break;
        }
      }
    } else {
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
    if constexpr (S6 && MOE_S6OV && !ITE && !W0SEK && !W0SXK) {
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
    } else {
    s = it % NS;
    ph = (it / NS) & 1;
    mbar_wait(smem_addr(&bars[s]), ph);
    f = info[s];
    if (f.item < 0) {
      post_signal(-1, 0, 0);
      break;
    }
    if (tid == 0 && f.st == 0) MOE_TR(0, 1, f.item);
    ntl = (f.n + 7) >> 3;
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
    if (lane == 0 && !f.last) mbar_arrive(smem_addr(&bars[NS + s]));
    ++it;
    if (!f.last) continue;
    }

    // ------------------------------ item epilogue ------------------------------
    // The item's last stage slot stays held. Each warp stages its fp32 accumulators there
    // (token-major, one copy per k-warp); then all 256 consumer threads sum the k-warps, apply
    // SwiGLU or the global scale and write 16-byte coalesced stores, and the slot is released.
    if (tid == 0) MOE_TR(0, 2, MOE_TRI(f.item));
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
      W0TS(3, q_epi);
      __syncwarp();
      if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&aq_full[b]));
      W0TS(4, q_epi);
      if constexpr (W0HPPOS == 2) W0HPT();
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
          if (NT == 1 || b < ntl)  // (the item's token groups only: the epilogue reads its nn tokens)
#pragma unroll
          for (int c = 0; c < 4; ++c)
            stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
      if constexpr (AEPI) {
        W0TS(2, q_epi);
        if constexpr (W0HPPOS == 0) W0HPT();
        // (v719) the staging writes, read by the epilogue's bulk copy (async proxy)
        if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V && !(ITK && MOE_IT_BFV) && !(IT2K && MOE_IT2_BFV)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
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
        if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
        if (lane == 0) mbar_arrive(w0_sa<W0SA(4)>(&aq_full[W0QMK ? q_em : q_epi % NS]));
        W0TS(4, q_epi);
        if constexpr (W0HPPOS == 2) W0HPT();
        ++q_epi;
        if constexpr (W0QMK) {
          if constexpr (((MOE_W0_QMF) & 1) != 0) q_em = q_em == NS - 1 ? 0 : q_em + 1;
          else { ++q_em; if (q_em == NS) q_em = 0; }
        }
      } else {
      consumer_sync();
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
              const float4 w = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : NW1G ? reinterpret_cast<const float*>(stages - 16384) : P.nw1) + f.rb * RB + 4 * r4);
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
      }
    }
    if constexpr (!AEPI) {
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));  // staging read: the slot is free
    }
    }
    if constexpr (!AEPI) post_signal(f.phase, f.tile, f.rb);
    if constexpr (CDZK) {  // (MOE_CGS_DZ: the next item's path zeroes its own groups; the rest opaque)
      if constexpr (!((MOE_CGS_DZF) & (1 | 8))) cdz_undef<0, NT>(acc);
    } else
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    if (tid == 0) MOE_TR(0, 3, MOE_TRI(f.item));
  }

  // ------------------------------ combine ------------------------------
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
    if (tid == 0) {
      while (ld_acquire(done2) < total - n1) {}
    }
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
        fast = fast && (tl >= tsplit ? MOE_KSXM : KS2) == 1;
      }
    }
    return fast;
  };
  // Combine work is claimed from a counter (tokens here; units below), so the CTAs that finish
  // their items first take it and each token is combined as soon as its tiles are done, instead
  // of waiting for a fixed CTA that may itself be among the last to finish.
  constexpr bool DYN = !SSQ;
  auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {
    if constexpr (!DYN) { prev = prev < 0 ? static_first : prev + static_step; return prev; }
    if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
    consumer_sync();
    const int v = scal[8];
    consumer_sync();
    return v;
  };
#define MOE_END_RO_MW 1
#define MOE_END_ROV (KW == 1 && !SSQ && DYN && KS2 == 1 && MW <= MOE_END_RO_MW)  // (v1200 MOE_END_RO)
#define MOE_E2_SPLFV (KSX > KS2)  // (v800: split tokens stay on the fast units)
  int tprev = -1;
  if constexpr (!(SSQ && MOE_E2_SPLFV)) {  // (v800 MOE_E2_SPLF: the slow token body stays dead in the fast-unit configs)
  float4 w4s[4];  // (v752 MOE_E2_SHFL: this thread's post-norm weights, the same for every token)
#pragma unroll
  for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
  // (v911) codegen knobs of the one-k-warp token combine (semantically neutral; chosen per kernel so that its stage
  // loops stay identical to v894's: ptxas re-schedules the loop on unrelated changes after it)
#define MOE_E2_KN1 0
#define MOE_E2_KN4 0
#define MOE_E2_KN8 0
#define MOE_KN (KW != 1 || SSQ ? 0 : MW == 1 ? (MOE_E2_KN1) : MW == 4 ? (MOE_E2_KN4) : MW == 8 ? (MOE_E2_KN8) : 0)
#define MOE_KNB(b) ((((MOE_KN) >> (b)) & 1) != 0)
  int* cbl = CB;
  if constexpr (MOE_KNB(1)) asm volatile("" : "+l"(cbl));
  int* const cnt2l = cbl + 8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
  // (v752 MOE_E2_ECL) the next claim's atomic is issued once this token's tiles are seen and read after its stores
  // (one barrier), so its round trip hides behind the token's loads and the CTA exits right after its last store
  int ci = SSQ ? blockIdx.x : claim(MOE_CBL + 4, blockIdx.x, gridDim.x, tprev);
  for (int epar = 0; ci < M; epar ^= 1) {
    const int t = ci;
    if constexpr (SSQ) { if (token_fast(t)) { ci += (int)gridDim.x; continue; } }
    int plist[8];
    float wl[8];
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
    if (TILEDONE && !MOE_END_ROV && warp == 0 && tlq >= 0) {  // (one polling lane per pair)
      const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
      while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
      (void)ld_acquire(&MOE_CNT2L[tlq]);
    }
    if constexpr (TILEDONE && !MOE_END_ROV) consumer_sync();
    int enxt = M;
    if (!SSQ && DYN && !MOE_END_ROV && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
    float accv[16];
    if constexpr (!(MOE_END_ROV && ((MOE_CGS_ROK) & 256)))
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    // (full-k one-k-warp configs, BF16 rows: two pairs per barrier beats pair by pair)
    if constexpr (MOE_END_ROV) {
      // (v1200 MOE_END_RO, ported by WP-CGS) ready-order rounds: warp 0 polls the token's pending tiles (one lane per
      // pair, relaxed spin until at least one is done, then an acquire per done lane) and publishes their mask; after
      // one CTA barrier the CTA reduces those pairs two per round (as the CG = 2 rounds) and polls the rest again.
      // MOE_END_ROK / MOE_CGS_ROK: semantically neutral codegen knobs (dev/wpcgs_mk2600.py).
#define MOE_END_ROK 0
      static_assert(!MOE_END_ROV || (KW == 1 && KS2 == 1), "MOE_END_RO: one-k-warp full-k configs");
      if constexpr (((MOE_CGS_ROK) & 256) != 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) accv[k] = 0.f;
      }
      u32 left = (1u << np) - 1u;
      int rnd = 0;
      if (np == 0 && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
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
          do {
            rm = __ballot_sync(0xffffffffu, mine && ld_relaxed(pa) >= want);
          } while (rm == 0u && (((MOE_CGS_ROK) & 512) == 0 || left != 0u));  // (512: np may be 0 in the bottom-tested form)
          if (((MOE_END_ROK) & 4) ? (rm & mbit) != 0u : ((rm >> lnr) & 1u) != 0u) (void)ld_acquire(pa);
          if (lane == 0) scal[15] = (int)rm;
        }
        consumer_sync();
        u32 rmask = (u32)scal[15];
        if constexpr ((MOE_CGS_ROK) & 16) asm volatile("" : "+r"(rmask));
        left &= ~rmask;
        if (left == 0u && (((MOE_CGS_ROK) & 512) == 0 || rmask != 0u) && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);  // (once every tile of the token is seen)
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
    if constexpr (KW > 1 || KS2 == 1) {
    // Pairs in groups of CG: their loads fly together and one barrier reduces all their sums of
    // squares (rbuf [2][4][8], alternating groups).
    constexpr int CG = (KSM > 2 || KW == 1) ? 2 : 4;
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
      float v[CG][16];
      float ss[CG];
      int tidn = tid;
      if constexpr (MOE_KNB(6)) asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidn));
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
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
          const float4 w = w4s[k];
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
      consumer_sync();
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
          const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
          float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
          if constexpr (MOE_KNB(0)) asm volatile("" : "+f"(r));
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
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n = (tid + 256 * k) * 4;
      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
      *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
    }
    if constexpr (SSQ || !DYN) {
      ci += (int)gridDim.x;
    } else {
      if (tid == 0) scal[12 + epar] = enxt;
      consumer_sync();
      ci = scal[12 + epar];
    }
  }
  }
  if constexpr (SSQ) {
  // Fast tokens: an elementwise pass in (token, 1024-column) units spread over every CTA. Each
  // warp sums a pair's 64 slot sums itself, so no barrier is needed beyond the tiles' polls.
  // (v752 MOE_E2_SSQW) per-slot arrays (no runtime-indexed plist / wl: no local memory), warp 0 polls the token's
  // tiles (lane sl: slot sl; relaxed spin, then one acquire), one barrier, every load issued before its first use,
  // the 8 slots' sum-of-squares reductions interleaved (same values, same FP32 order as v730)
  int uprev = -1;
  for (int u = claim(CB + 5, blockIdx.x, gridDim.x, uprev); u < M * 4; u = claim(CB + 5, blockIdx.x, gridDim.x, uprev)) {
    const int t = u >> 2, c = u & 3;
    if constexpr (!MOE_E2_SPLFV) { if (!token_fast(t)) continue; }
    int pp[8];
    float ww[8];
    int tl_l = -1;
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
        // (v892: the split pair's row in ykz[ypar]: tiles[].w = the tile's first pair + ypar * MAXP, set by the routing)
        if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = tiles[ftile[e] + pr / T].w + pr % T; wv = P.topk_w[t * 8 + lane]; }
        }
        const u32 vm = __ballot_sync(0xffffffffu, ok);
        ns = __popc(vm);
        const int src = lane < ns ? (int)__fns(vm, 0, lane + 1) : 0;
        spl_p = __shfl_sync(0xffffffffu, pv, src);
        spl_w = __shfl_sync(0xffffffffu, wv, src);
#pragma unroll
        for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>(P.nw1 + k * 1024 + tid * 4);
      }
    if (TILEDONE && warp == 0 && tl_l >= 0) {  // (one polling lane per slot and CTA)
      const int want = NRB2 * (tl_l >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
      while (ld_relaxed(&cnt2[tl_l]) < want) {}
      MOE_ACQ_CLOSE4(&cnt2[tl_l]);
    }
    if constexpr (TILEDONE) consumer_sync();
    const int n = c * 1024 + tid * 4;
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
    uint2 yv[8];
    float sv[8], sv2[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      yv[sl] = make_uint2(0u, 0u);
      sv[sl] = 0.f;
      sv2[sl] = 0.f;
      if (pp[sl] >= 0) {
        yv[sl] = __ldcg(reinterpret_cast<const uint2*>(P.yh + (size_t)pp[sl] * 4096 + n));
        sv[sl] = __ldcg(P.ssq + (size_t)pp[sl] * 64 + lane);
        sv2[sl] = __ldcg(P.ssq + (size_t)pp[sl] * 64 + 32 + lane);
      }
    }
    const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) sv[sl] += sv2[sl];
#pragma unroll
    for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) sv[sl] += __shfl_xor_sync(0xffffffffu, sv[sl], s2);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      if (pp[sl] >= 0) {
        const float r = rsqrtf(sv[sl] * (1.f / 4096.f) + 1e-8f) * ww[sl];
        a.x += r * (u2f(yv[sl].x << 16) * w.x); a.y += r * (u2f(yv[sl].x & 0xFFFF0000u) * w.y);
        a.z += r * (u2f(yv[sl].y << 16) * w.z); a.w += r * (u2f(yv[sl].y & 0xFFFF0000u) * w.w);
      }
    }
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
            const float4 y = bf_round4(ya[k]), z = bf_round4(yb[k]);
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
      }
    }
    const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);
    const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
  }
  }
  }
  if (tid == 0) MOE_TR(0, 9, 0);
  if (tid == 0) E2C(5);
  if (tid == 0) PRB(5);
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
    if (tid < 6) P.ctr[tid] = 0;  // queue head, down items done, CTAs done, gathered, combine claims
  }
  }
  if (tid == 0) PRB(4);
  if (tid == 0) E2C(6);
}

// Per-token sum of the route-sorted path (one local route per row): y [routes, 4096] BF16 rows, each a route's
// weighted, normalized expert output; pos [tokens, 8] the row of each (token, slot) route, -1 for routes of other
// GPUs. Sums in FP32 in slot order and rounds once, as the fused combine; one CTA of 256 threads per token.
extern "C" __global__ void __launch_bounds__(256) moe_sum_routes(const u16* __restrict__ y, const int* __restrict__ pos,
                                                                 u16* __restrict__ out) {
  const int t = blockIdx.x, c = threadIdx.x * 16;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  for (int j = 0; j < 8; ++j) {
    const int r = pos[t * 8 + j];
    if (r < 0) continue;
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)r * 4096 + c);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = src[h];
      const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[h * 8 + 2 * i] += __uint_as_float(w[i] << 16);
        acc[h * 8 + 2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u);
      }
    }
  }
  u32 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = (u32)f2bf(acc[2 * i]) | ((u32)f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// ---- BF16 dequantization of one expert's repacked weights (the large-batch cuBLAS path) ----
DEVI float e4m3_value(u32 b) {
  const u32 e = (b >> 3) & 15u, m = b & 7u;
  const float v = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
  return (b & 128u) ? -v : v;
}

// One thread per 4 words. Word w = ((((kc * RG + rg) * 4 + kk) * 8 + g) * 4 + tig) * 4 + jj holds rows rg * 16 + g and
// rg * 16 + 8 + g of the repacked matrix at k = kc * 256 + kk * 64 + tig * 16 + jj * 4 + (0..3), so a thread's words
// (jj = 0..3) are 16 consecutive k of two rows under one block scale each. RG = 1 << log2_row_groups.
// The codes of A-register o (pairsel * 2 + rowhalf) sit, after a rotation, at the (sign, exponent low bits, mantissa
// top bit) of a BF16 pair: as FP32 that is the E2M1 value times 2^-126 (E = 0 is a denormal), so two exact products
// give code * block scale, which BF16 holds exactly: the checkpoint weight without its global scale.
DEVI u32 dequant_code_pair(u32 w, int o) {
  constexpr u32 kMask = 0x81C081C0u;
  if (o == 0) return w & kMask;
  if (o == 1) return __funnelshift_l(w, w, 4) & kMask;
  if (o == 2) return __funnelshift_l(w, w, 10) & kMask;
  return (__funnelshift_l(w, w, 6) & 0x80C080C0u) | (__funnelshift_l(w, w, 14) & 0x01000100u);
}

DEVI u32 dequant_scale_pair(u32 pair, float scale) {
  constexpr float kTwo126 = 8.507059173023462e37f;
  const float lo = __uint_as_float(pair << 16) * kTwo126 * scale;
  const float hi = __uint_as_float(pair & 0xffff0000u) * kTwo126 * scale;
  return __byte_perm(__float_as_uint(lo), __float_as_uint(hi), 0x7632);
}

// A block takes two 16-row x 256-k chunks: each thread decodes 4 words into shared memory, then the block writes the
// chunks' rows out 16 bytes per thread, contiguous across the warp.
extern "C" __global__ void __launch_bounds__(256) moe_dequant_bf16(const u32* __restrict__ words,
                                                                   const unsigned char* __restrict__ scales,
                                                                   u16* __restrict__ out, int log2_row_groups, int gate_up) {
  constexpr int kRowPitch = 256 + 8;  // BF16 per staged row, padded against bank conflicts
  __shared__ __align__(16) u16 tile[2][16][kRowPitch];
  const int q = blockIdx.x * 256 + threadIdx.x;
  const int tig = q & 3, g = (q >> 2) & 7, kk = (q >> 5) & 3, chunk = q >> 7;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(words) + q);
  const u32 wd[4] = {wv.x, wv.y, wv.z, wv.w};
  const int sbase = (((chunk * 8 + g) * 4 + tig) * 4 + kk) * 2;
#pragma unroll
  for (int rh = 0; rh < 2; ++rh) {
    const float scale = e4m3_value(__ldg(scales + sbase + rh));
    u32 packed[8];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int ps = 0; ps < 2; ++ps) packed[jj * 2 + ps] = dequant_scale_pair(dequant_code_pair(wd[jj], ps * 2 + rh), scale);
    }
    uint4* dst = reinterpret_cast<uint4*>(&tile[threadIdx.x >> 7][rh * 8 + g][kk * 64 + tig * 16]);
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int idx = i * 256 + threadIdx.x, c = idx >> 9, r = (idx >> 5) & 15, col = (idx & 31) * 8;
    const int ch = blockIdx.x * 2 + c;
    const int rg = ch & ((1 << log2_row_groups) - 1), kc = ch >> log2_row_groups;
    const int row = gate_up ? ((r >> 3) ? 4096 + 8 * rg + (r & 7) : 8 * rg + (r & 7)) : rg * 16 + r;
    *reinterpret_cast<uint4*>(out + (size_t)row * 4096 + kc * 256 + col) = *reinterpret_cast<const uint4*>(&tile[c][r][col]);
  }
}

// inter[t] = silu(gs * h[t, :4096]) * (gs * h[t, 4096:]) in FP32, rounded once to BF16. Grid (tokens, 2), 256 threads.
extern "C" __global__ void __launch_bounds__(256) moe_swiglu_scaled(const u16* __restrict__ h, const float* __restrict__ gs,
                                                                    u16* __restrict__ inter) {
  const size_t t = blockIdx.x;
  const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
  const float s = __ldg(gs);
  const uint4 gv = *reinterpret_cast<const uint4*>(h + t * 8192 + c);
  const uint4 uv = *reinterpret_cast<const uint4*>(h + t * 8192 + 4096 + c);
  const u32 g4[4] = {gv.x, gv.y, gv.z, gv.w}, u4[4] = {uv.x, uv.y, uv.z, uv.w};
  u32 o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float g0 = __uint_as_float(g4[i] << 16) * s, g1 = __uint_as_float(g4[i] & 0xffff0000u) * s;
    const float u0 = __uint_as_float(u4[i] << 16) * s, u1 = __uint_as_float(u4[i] & 0xffff0000u) * s;
    o[i] = (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
  }
  *reinterpret_cast<uint4*>(inter + t * 4096 + c) = make_uint4(o[0], o[1], o[2], o[3]);
}

// out[t] = sum over token t's local routes r (pos[t * 8 + j] >= 0) of: y[r] as is for r < num_finished (the fused
// kernel's rows, already normalized and weighted), else topk_w[t * 8 + j] * RMSNorm(gs_row[r] * norm_w * y[r]).
extern "C" __global__ void __launch_bounds__(256) moe_norm_sum_routes(const u16* __restrict__ y, const int* __restrict__ pos,
                                                                      const float* __restrict__ topk_w,
                                                                      const float* __restrict__ gs_row,
                                                                      const float* __restrict__ norm_w, u16* __restrict__ out,
                                                                      int num_finished) {
  __shared__ float red[8];
  const int t = blockIdx.x, c = threadIdx.x * 16, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float acc[16], nw[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f, nw[i] = __ldg(norm_w + c + i);
  for (int j = 0; j < 8; ++j) {
    const int r = pos[t * 8 + j];
    if (r < 0) continue;
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)r * 4096 + c);
    float v[16];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint4 p = src[q];
      const u32 w4[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[q * 8 + 2 * i] = __uint_as_float(w4[i] << 16);
        v[q * 8 + 2 * i + 1] = __uint_as_float(w4[i] & 0xffff0000u);
      }
    }
    if (r < num_finished) {
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += v[i];
      continue;
    }
    const float s = gs_row[r];
    float ssq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      v[i] *= s * nw[i];
      ssq += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
    __syncthreads();
    if (lane == 0) red[warp] = ssq;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += red[k];
    const float f = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * topk_w[t * 8 + j];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += v[i] * f;
  }
  u32 o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = (u32)f2bf(acc[2 * i]) | ((u32)f2bf(acc[2 * i + 1]) << 16);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c);
  dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
  dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

#define MOE_CLU_8 __cluster_dims__(1, 1, 1)  // (v719: 1-CTA clusters, for the bulk smem -> smem copy)
#define MOE_CLU_4
#define MOE_CLU_2
#define INST(RW, NT, KS2, NS, MW)                                                                   \
  extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \
    moe_body<RW, NT, KS2, NS, MW>(p);                                                               \
  }
