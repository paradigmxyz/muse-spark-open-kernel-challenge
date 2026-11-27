"""Fused NVFP4 x BF16 (W4A16) routed-expert kernels for Muse Spark on SM90, CUDA sources compiled at runtime.

prepare() repacks the experts once into one stage-major bank: FP4 codes and E4M3 scales are only permuted (lossless,
precision unchanged), so each lane's MMA fragment is one 16-byte load and its scales one 8-byte load. forward() picks a
kernel by token count M (<= 32 local experts):
  vm    M <= 15          one persistent launch (_VM_SRC; a second build for M <= 4)
  vb    16 <= M <= 2048  one persistent launch (_VB_SRC; second and third builds for M > 384, M > 1024)
  M > 2048 runs moe_prefill (moe_layer); a layer it does not cover runs vb on 2048-token slices.
All launches are CUDA-graph safe; scratch buffers are self-cleaning (zero at entry and exit of every call)."""

import os

import torch
from torch.utils.cpp_extension import load_inline


H = 4096
I = 4096
TOP_K = 8
POST_NORM_EPS = 1e-8

_DIR = os.path.dirname(os.path.abspath(__file__))  # sm90_ptx.cuh
_CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]


def _repack_codes(w, gated):
    """w uint8 [R, K/2] (low nibble = even k) -> int32 [RT, K/64, 32 lanes, 4 words] (bit layout: see dequant)."""
    R, KB = w.shape
    K = KB * 2
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(R, K).to(torch.int64)
    if gated:  # tile rt: rows 0-7 gate rows 8rt.., rows 8-15 up rows I+8rt..
        codes = codes.view(2, R // 16, 8, K).permute(1, 0, 2, 3)
    else:
        codes = codes.view(R // 16, 2, 8, K)
    RT = R // 16
    # [rt, h, gid, G, q, s, jhi, jlo] -> [rt, G, gid, q, s, h, jhi, jlo]
    c = codes.reshape(RT, 2, 8, K // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 1, 6, 7).contiguous()
    word = torch.zeros(c.shape[:-3], dtype=torch.int64, device=w.device)

    def src(k, t):  # source bit of target bit t for output register k (see dequant: d8 layout)
        if k == 0:
            return t
        if k == 1:
            return (t - 10) % 32
        if k == 2:
            return (t - 13) % 32
        cs = [t - a for a in (2, 7, 12) if (t - a) in (0, 1, 3, 4, 16, 17, 19, 20)]
        assert len(cs) == 1
        return cs[0]
    for h in range(2):
        for jhi in range(2):
            P = h + 2 * jhi
            for jlo in range(2):
                cc = c[..., h, jhi, jlo]
                hb = 16 * jlo
                for i in range(3):
                    word |= ((cc >> i) & 1) << src(P, 6 + i + hb)
                word |= ((cc >> 3) & 1) << src(P, 15 + hb)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.view(RT, K // 64, 32, 4).contiguous()


def _norm_scales(sf):
    """e4m3 bytes [R, K/16] -> (uint8 c [R, K/16], sign bool [R, K/16]). For s != 0 and not NaN:
    bf16(|s| * 2^119) == (c << 4) + 0x7600 bit-exactly (c = normalized exponent+10 << 3 | 3-bit mantissa, never 0)."""
    b = sf.view(torch.uint8).to(torch.int32)
    sign = (b >> 7) & 1
    E = (b >> 3) & 0xF
    M = b & 7
    # normal: 2^(E-7) * 1.M ; subnormal (E == 0): M * 2^-9 = 1.f * 2^(p - 9), p = floor(log2 M)
    p = torch.where(M >= 4, 2, torch.where(M >= 2, 1, 0))
    Ms = torch.where(M >= 4, (M - 4) * 2, torch.where(M >= 2, (M - 2) * 4, 0))
    Ep = torch.where(E > 0, E - 7, p - 9) + 10
    Mp = torch.where(E > 0, M, Ms)
    c = (Ep << 3) | Mp
    return c.to(torch.uint8), sign.bool()


def _scales_norm_ok(sf):
    b = sf.view(torch.uint8)
    zero = ((b & 0x7F) == 0).any().item()
    nan = ((b & 0x7F) == 0x7F).any().item()
    return not (zero or nan)


def _check_norm_table():
    """all 256 e4m3 bytes (minus zero/NaN): the kernel's (c << 4) + 0x7600 must equal bf16(|s| * 2^119)."""
    b = torch.arange(256, dtype=torch.uint8)
    keep = ((b & 0x7F) != 0) & ((b & 0x7F) != 0x7F)
    sf = b.view(torch.float8_e4m3fn)
    c, sign = _norm_scales(sf.view(1, -1))
    got = ((c.to(torch.int32) << 4) + 0x7600).to(torch.int16).view(torch.bfloat16).float().view(-1)
    want = (sf.float().abs() * 2.0 ** 119).to(torch.bfloat16).float()
    assert torch.equal(got[keep], want[keep]), "normalized scale table mismatch"
    assert torch.equal(sign.view(-1), (b >> 7).bool()), "sign mismatch"


def _repack_scales(sf, gated):
    """sf e4m3 [R, K/16] -> uint8 [RT, K/256, 32 lanes, 4 gg, 2 h]."""
    R, KG16 = sf.shape
    K = KG16 * 16
    s, _ = _norm_scales(sf)
    if gated:
        s = s.view(2, R // 16, 8, KG16).permute(1, 0, 2, 3)
    else:
        s = s.view(R // 16, 2, 8, KG16)
    RT = R // 16
    # group index = 16*G4 + 4*gg + q ; [rt, h, gid, G4, gg, q] -> [rt, G4, gid, q, gg, h]
    s = s.reshape(RT, 2, 8, K // 256, 4, 4).permute(0, 3, 2, 5, 4, 1).contiguous()
    return s.view(RT, K // 256, 32, 8)


def _fold_sign(w, sf):
    """flip the sign of every weight whose group scale is negative (|s| is stored): lossless, products unchanged."""
    _, sign = _norm_scales(sf)
    m = sign.to(torch.uint8).repeat_interleave(8, dim=1) * 0x88  # 16 codes = 8 bytes per group
    return w ^ m


# ---------------------------------------------------------------------------------------------------------------------
# vb: one persistent kernel for _VB_MINM <= M <= 384 (<= 32 local experts). RS-wgmma consumer warpgroups fed by a weight
# TMA producer and an x TMA producer, x pre-gathered into the wgmma B layout, SwiGLU written straight into phase B's B
# layout, stream-K over stages, per-K-block gemm1 -> gemm2 readiness flags.
# Per call, every CTA (one per SM): routing in smem -> x gather (this CTA's share of all jobs' rows) -> phase A stages
# (W13, 256 rows x 256 K each) -> phase B stages (W2) -> per-token finalize (sum of squares recomputed from y, fixed order).
# Job = (local expert, <= 64 consecutive routes of it). Unit = (job, 256-row block) = 16 stages. Warpgroup q of a CTA owns
# rows 64q..64q+63 of every unit; warp w of it = one 16-row tile of the gemm kernels' repack (same codes, same dequant).
# Deterministic: no floating-point atomics; split units are summed by their finisher in CTA order.
# Scratch: vb_flags (int32, self-cleaning: zero at entry and exit of every call; the last CTA to exit zeroes the cross-CTA
# counters after every other CTA has passed its last read; a split unit's counter is reset by its finisher).
def _vb_wgmma_src():
    out = []
    for n in range(1, 9):
        regs = ", ".join("%%%d" % i for i in range(4 * n))
        a = ", ".join("%%%d" % i for i in range(4 * n + 1, 4 * n + 5))
        cons = ", ".join('"+f"(d[%d][%d])' % (i // 4, i % 4) for i in range(4 * n))
        body = ""
        for nm, sd in (("mma0", 0), ("mma", 1)):
            asm = "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, %d, 1, 1, 0;" % (8 * n, regs, a, 4 * n, sd)
            body += ('  static __device__ __forceinline__ void %s(float (&d)[8][4], const uint32_t* a, uint64_t desc) {\n'
                     '    asm volatile("%s" : %s : "l"(desc), "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]));\n  }\n'
                     % (nm, asm, cons))
        out.append("template <> struct WG<%d> {\n%s};\n" % (n, body))
    return "template <int NTT> struct WG;\n" + "".join(out)


_VB_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "sm90_ptx.cuh"
namespace vb {
constexpr int NWG = 4, NCW = 16, NT = NCW * 32, NTL = NT + 128;  // 4 consumer WGs + weight / x producer warps (+2 idle)
#ifndef VB_MMAX
#define VB_MMAX 384
#define VB_NX 3
#endif
// VB_GPOS (the 2048 build): each CTA's route -> row list in global scratch (gpos) instead of shared memory
#if VB_GPOS
#define VB_POS(i) gpos[(size_t)blockIdx.x * EMAX + (i)]
#define VB_GP_ARG , short* gpos
#define VB_GP_PASS , p.gpos
#else
#define VB_POS(i) S.pos[i]
#define VB_GP_ARG
#define VB_GP_PASS
#endif
constexpr int NS = 3, NX = VB_NX, NTM = 8;            // NTM: n-tiles of the largest job
constexpr int SB = 36864, XS = 32768, FT = 64;                  // weight stage, x slot (64 tokens x 256 K), job tokens
constexpr int MMAX = VB_MMAX, EMAX = MMAX * 8, JMAX = EMAX / 64 + 32 > 128 ? EMAX / 64 + 32 : 128, KR = (EMAX / NCW + 31) / 32;
constexpr int SPA = 512, SPB = 256;                             // stages per job: 32 units x 16 (A), 16 x 16 (B)
constexpr int F_XR = 0, F_DA = JMAX, F_DB = F_DA + JMAX * 16, F_FX = F_DB + JMAX, F_EX = F_FX + 2 * JMAX * 32 * 4;
constexpr int F_ZERO = F_FX;  // fix counters: [phase][unit][wg] (A units <= JMAX * 32)                                    // [0, F_ZERO) zeroed by the last CTA; F_FX.. by finishers
constexpr int FIXW = NTM * 512;                                 // floats per (CTA slot, WG): [nt 8][128 thr][4]
constexpr int XRU = 8;  // F_XR counts gathered 1 KB units: 8 per padded row of a job (8-row block x 64-K group)

struct P {
  const unsigned char* wA; const unsigned char* wB; const unsigned char* sA; const unsigned char* sB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
  int lsb;  // bank / gs index base (0 for a local bank)
  const __nv_bfloat16* x; const int* ids; const float* tw;
  __nv_bfloat16* xA; __nv_bfloat16* xB; float* y; float* fix; float* ssp;  // ssp: [route row][256 tiles] y^2 partials
  __nv_bfloat16* out; int* flags;
  int M, ls, nl; float eps;
#if VB_GPOS
  short* gpos;
#endif
};
struct Sm {
  uint64_t wf[NS], we[NS], xf[NX], xe[NX], gd, hf[NWG], he[NWG];  // hf, he, hq, hn, ab, abB, bpj, bkey, bperm: unused (smem layout)
  int hq[NWG], hn[NWG];
  int rq[NWG][64], rc[NWG];
  int ab[136], abB[136], bpj[8], bkey[8][16];
  signed char bperm[8][16];
  uint64_t bpr;  // rq / rc: per-WG release queue (thread 0 appends, a helper lane drains), rc = count | 0x10000 at end
  int wc[NCW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], jrow[JMAX + 1], ex0[33], jf0[33];
  uint32_t cp[2][JMAX + 1];
  int nJ, last, rg[4], sb0, dseg, lsg[4];
  short ent[EMAX];
#if !VB_GPOS
  short pos[EMAX];
#endif
  float fr[NWG][4][8];
  int fi[NWG];  // claimed finalize item per WG
};
extern __shared__ __align__(1024) unsigned char vbsm[];

__device__ __forceinline__ void red_rel(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void mb_init(uint64_t* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(b)), "r"(n)); }
__device__ __forceinline__ void mb_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(b)) : "memory"); }
__device__ __forceinline__ void bulk(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void cpw(unsigned char* dst, const void* src, uint32_t bytes, uint64_t* bar) {  // no expect_tx
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(su32(dst)), "l"(src), "r"(bytes), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
// a stage from the bank: tile t's 4 kgroups (2 KB, stride K/64 x 512 B = 32 KB) and its 256 B of scales
// (stride K/256 x 256 B = 4 KB); smem order = _vb_stages (codes tile-major, then scales tile-major)
__device__ __forceinline__ void bulk_stage(unsigned char* dst, const unsigned char* cb, const unsigned char* sb, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(SB) : "memory");
  cpw(dst, cb, 32768, bar);
  cpw(dst + 32768, sb, 4096, bar);
}
__device__ __forceinline__ void stp_f32(float* a, float v, bool pr) {  // predicated store (no branch region)
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %2, 0;\n @q st.global.L2::cache_hint.b32 [%0], %1, %3;\n}\n" :: "l"(a), "f"(v), "r"((int)pr), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_bf16x2(void* a, float lo, float hi) {  // packed (lo, hi) bf16x2, same L2 policy as stp_f32
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "r"(*reinterpret_cast<const uint32_t*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void ldpz4(float4& v, const float* a, unsigned on) {  // predicated zero-fill ld.cg
  asm volatile("{ .reg .pred q; setp.ne.b32 q, %5, 0; mov.f32 %0, 0f00000000; mov.f32 %1, 0f00000000; mov.f32 %2, 0f00000000; mov.f32 %3, 0f00000000; @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4]; }"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a), "r"(on) : "memory");
}
// weight stage 0 is issued ~300 ns after the CTA starts, so the weight burst does not delay the latency-bound x gather
__device__ __noinline__ void w0_delay() {
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (t - t0 < 300ull);
}
// K-major, no-swizzle B descriptor: core matrices of 8 rows x 16 B; K-adjacent ones 128 B apart, 8-row groups 4096 B apart
__device__ __forceinline__ uint64_t xdesc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
// lossless d8 code bits, the scale half selected in PRMT. Each 8-weight word: 5 LOP3 + 2 SHF + 1 IMAD + 4 HMUL2. PRMT + LEA
// for its scale pair are shared across the four words of one K64 group.
__device__ __forceinline__ void dq(uint32_t w, uint32_t sw, uint32_t* a, int HI) {
  const uint32_t sg = __byte_perm(sw, 0, HI ? 0x4342 : 0x4140) * 16u + 0x76007600u;
  const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
  const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__WGMMA_STRUCTS__
// stage cost by n-tiles (stream-K weights): phase A, phase B
// relative stage durations measured per n-tile count (1..4; 5..8 extrapolated linearly)
__device__ __forceinline__ uint32_t scost(int pb, int cnt) {
  const int nt = (cnt + 7) >> 3;
  constexpr unsigned long long TA = 0xABA09A8F7F736E64ull, TB = 0xCEBFB0A192837364ull;  // bytes nt-1: A 100 110 115 127 143 154 160 171 / B 100 115 131 146 161 176 191 206
  return (uint32_t)(((pb ? TB : TA) >> (8 * (nt - 1))) & 255ull);
}
// byte offset of (token n, real k) inside one job's x/inter block (npad rows): [stage 16][n8][kk 32][8 rows][8 bf16]
// with the K permutation of the code repack (word i of lane t covers k = 16 t + 4 i + 0..3 inside each 64-K group)
__device__ __forceinline__ uint32_t xoff(int npad, int n, int k) {
  const int st = k >> 8, cc = k & 255, G = cc >> 6, r = cc & 63, t = r >> 4, rem = r & 15;
  const int i = rem >> 2, half = (rem >> 1) & 1, e = rem & 1;
  const int kk = 2 * (4 * G + i) + half, v = 2 * t + e;
  return (uint32_t)st * npad * 512u + (uint32_t)((((n >> 3) * 32 + kk) * 8 + (n & 7)) * 16 + v * 2);
}
__device__ __forceinline__ int stage_at(const Sm& S, int pb, uint32_t x) {
  if (S.nJ == 0) return 0;  // no local route: empty plan
  const uint32_t* cp = S.cp[pb];
  int lo = 0, hi = S.nJ;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (cp[mid] <= x) lo = mid; else hi = mid; }
  return lo * (pb ? SPB : SPA) + (int)((x - cp[lo]) / scost(pb, S.jC[lo]));
}
__device__ __forceinline__ int split_pt(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (0 && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ __forceinline__ int ord_at(int g0, int g1, int sp, int i) { return (i < g1 - sp) ? sp + i : g0 + (i - (g1 - sp)); }
__device__ __forceinline__ void st_rel_cta(int* a, int v) { asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(a)), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acq_cta(const int* a) { int v; asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(v) : "r"(su32(a)) : "memory"); return v; }
// thread 0 of a WG (after the WG barrier) appends the flag to its WG's queue; no wait, no loop in the consumer path
// (a spin loop there made ptxas spill the stage counter inside the wgmma loop). Queue full (> 64 releases): inline release.
__device__ __forceinline__ void relx(const P& p, Sm& S, int idx, int wg) {
  if (S.lsg[wg]) { red_rel(p.flags + idx, 1); return; }  // last segment: release now (nothing left to overlap)
  const int n = S.rc[wg];
  if (n < 64) { S.rq[wg][n] = idx; st_rel_cta(&S.rc[wg], n + 1); return; }
  red_rel(p.flags + idx, 1);
}
// slot release: lane 0 of each consumer warp (count NCW)
// (called only right after a warp-aligned wgmma instruction: every lane of the warp has passed its consuming point; a
// __syncwarp here would make ptxas serialize the wgmmas, C7513)
__device__ __forceinline__ void slot_free(uint64_t* b) {
  if ((threadIdx.x & 31) == 0) mb_arrive(b);
}
// ---- one segment (stages [s0, s1) of unit u of job j) for this warpgroup; NTT n-tiles
template <int NTT, bool PB>
__device__ __forceinline__ void seg(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int j, int ub, int s0,
                                    int s1, int& seq) {
  const int c = blockIdx.x, G = gridDim.x;  // special registers (not kept live across the stage loop)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  const int g = lane >> 2, t4 = lane & 3;
  float d[NTM][4];  // first written by a scale-d = 0 wgmma (the peeled first stage); only d[0..NTT) live
  constexpr int PD = 2;
  // four pair buffers, two pairs per commit. Decode/fence/issue remains pairwise; wait-1 retires each group
  // before its buffers are reused.
  constexpr int GP = 2;
  uint32_t af[GP * PD][2][4];
  int xprev = -1;
  const uint32_t xr0 = su32(xring);
  // Keep the complete descriptor as one 64-bit asm operand. Reconstructing it
  // from a low word plus an immediate in every MMA caused repeated SASS UMOVs.
  const uint64_t xd0 = xdesc(xr0);
  const unsigned char* wb0 = wring + (wg * 4 + wp) * 2048 + lane * 16;
  const unsigned char* sc0 = wring + 32768 + (wg * 4 + wp) * 256 + lane * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = (unsigned)seq % NS, xs = (unsigned)seq % NX;
    mb_wait(S.wf + ws, ((unsigned)seq / NS) & 1u);
    const unsigned char* wb = wb0 + ws * SB;
    const uint2 sc = *reinterpret_cast<const uint2*>(sc0 + ws * SB);
    uint64_t xd = xd0 + (uint32_t)(xs * (XS >> 4));  // slot s: + s * XS >> 4 (no carry: smem < 256 KB)
    uint4 cwn = *reinterpret_cast<const uint4*>(wb);
#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {  // one K64 group (four K16 MMAs, half a commit group), next group prefetched
      const uint4 cw = cwn;
      if (kg < 3) cwn = *reinterpret_cast<const uint4*>(wb + (kg + 1) * 512);
      const uint32_t sw = (kg < 2) ? sc.x : sc.y;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int gi = 2 * kg + h;
        dq(h ? cw.z : cw.x, sw, af[gi % (GP * PD)][0], kg & 1);
        dq(h ? cw.w : cw.y, sw, af[gi % (GP * PD)][1], kg & 1);
        if (gi == 0) mb_wait(S.xf + xs, ((unsigned)seq / NX) & 1u);  // x is first consumed by the following WGMMA
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int s = 2 * gi + jj;
          if (FIRST && s == 0) WG<NTT>::mma0(d, af[0][0], xd);
          else WG<NTT>::mma(d, af[gi % (GP * PD)][jj], xd + (uint32_t)(16 * s));
        }
        if (gi == 7) slot_free(S.we + ws);  // after this group's wgmma issue
        // Commit after two pairs (four MMAs); keep the newest group pending.
        // The retired group's two pair buffers can now be reused.
        if ((gi + 1) % GP == 0) { wg_commit(); wg_wait<PD - 1>(); }
        if (gi == GP - 1 && !FIRST) {  // gi=1: the first new four-MMA group
          // has committed and wait-1 retired the previous stage's last group.
          // The peeled first stage has no previous x slot; every steady stage does.
          slot_free(S.xe + xprev);
          xprev = -1;
        }
      }
    }
    xprev = xs;
    ++seq;
  };
  const int seqe = seq + (s1 - s0);  // the stage counter drives the loop (one live register instead of two)
  stage(std::true_type{});
#pragma unroll 1
  while (seq < seqe) stage(std::false_type{});
  wg_wait<0>();
  slot_free(S.xe + xprev);
  const int u = j * (PB ? 16 : 32) + ub;
  const int bar = 2 + wg;
  if (s0 > 0 || s1 < 16) {
    // finisher: the share holding stage 0, at the end of its CTA's range. Partials are summed in
    // ascending CTA order after the finisher's own (deterministic for any number of shares).
    if (s0 > 0) {  // not the finisher: store this share's partial sums (plain stores) and count it
      float* fb = p.fix + ((size_t)((PB ? G : 0) + c) * 4 + wg) * FIXW + wt * 4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]);
      asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
      if (wt == 0) relx(p, S, F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg, wg);
      return;
    }
    // vb_run enforces 1 <= G <= 256. With at least one job, tot/G >= the
    // largest stage cost (SPB=256, SPA=512), so every CTA range is nonempty.
    // stage_at(x) < end iff x < cost(end). Thus the last contributing CTA is
    // ceil(cost(end)*G/tot)-1. The mirrored rule uses cost(start+1).
    // JMAX=128 bounds edge*G below 2^32 in either phase.
    int nsh;
    {
      const uint32_t edge = S.cp[PB][j] + (uint32_t)((ub + 1) * 16) * scost(PB, S.jC[j]);
      const uint32_t tot = S.cp[PB][S.nJ];
      nsh = (int)((edge * (uint32_t)G - 1u) / tot) - c;
    }
    if (wt == 0) { while (ld_acq(p.flags + F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg) < nsh) { } }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    const int k0 = c + 1;
    for (int k = k0; k < k0 + nsh; ++k) {
      const float* fb = p.fix + ((size_t)((PB ? G : 0) + k) * 4 + wg) * FIXW + wt * 4;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const float4 v = ldcgf4(fb + nt * 512);
        d[nt][0] += v.x; d[nt][1] += v.y; d[nt][2] += v.z; d[nt][3] += v.w;
      }
    }
    if (wt == 0) p.flags[F_FX + ((PB ? JMAX * 32 : 0) + u) * 4 + wg] = 0;  // self-cleaning: only this WG reads it
  }
  // ---- epilogue of a whole unit: warp wp of WG wg = tile rt (16 rows) of the expert
  const int cnt = S.jC[j], e = p.lsb + S.jE[j], rt = ub * 16 + wg * 4 + wp;
  if (!PB) {
    const int npad = ((cnt + 7) >> 3) << 3, col = rt * 8 + g;
    const float gsc = __ldg(p.gsA + e) * 128.0f;
    unsigned char* xb = reinterpret_cast<unsigned char*>(p.xB) + (size_t)S.jrow[j] * 8192;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {  // lane pairs (g, g ^ 1) = adjacent K: one 4-B bf16x2 store per lane per n-tile
      float vv[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = d[nt][h] * gsc, up = d[nt][2 + h] * gsc;
        vv[h] = __fdividef(gt, 1.f + __expf(-gt)) * up;
      }
      const bool od = (g & 1) != 0;
      const float rcv = __shfl_xor_sync(0xffffffffu, od ? vv[0] : vv[1], 4);   // partner lane ^ 4 = g ^ 1, same t4
      const float lo = od ? rcv : vv[0], hi = od ? vv[1] : rcv;
      stk_bf16x2(xb + xoff(npad, nt * 8 + 2 * t4 + (od ? 1 : 0), col & ~1), lo, hi);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    if (wt == 0) relx(p, S, F_DA + j * 16 + (ub >> 1), wg);
  } else {
    const int js = S.jS[j], n0 = rt * 16 + g;
    const float gsc = __ldg(p.gsB + e) * 128.0f;
    const float w0 = (__bfloat162float(p.pnw[n0])) * gsc, w8 = (__bfloat162float(p.pnw[n0 + 8])) * gsc;
    // all products, then the 3 shuffle rounds over every (n-tile, h) at once (fixed order), then predicated stores
    float yv[NTT][2][2], sv[NTT][2];
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        yv[nt][h][0] = d[nt][h] * w0; yv[nt][h][1] = d[nt][2 + h] * w8;
        sv[nt][h] = yv[nt][h][0] * yv[nt][h][0] + yv[nt][h][1] * yv[nt][h][1];
      }
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1)
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) sv[nt][h] += __shfl_xor_sync(0xffffffffu, sv[nt][h], o);
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int n = nt * 8 + 2 * t4 + h;
        const bool ok = n < cnt;
        float* yr = p.y + (size_t)(js + n) * 4096 + n0;
        stp_f32(yr, yv[nt][h][0], ok);
        stp_f32(yr + 8, yv[nt][h][1], ok);
        stp_f32(p.ssp + (size_t)(js + n) * 256 + rt, sv[nt][h], ok && g == 0);
      }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    if (wt == 0) relx(p, S, F_DB + j, wg);
  }
}

// 4 x 4 word transpose among lanes {rr + 8 t}: lane t gets word t of every t'' (out[k] = in_k[t])
__device__ __forceinline__ uint32_t sel4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, int k) {
  return (k & 2) ? ((k & 1) ? a3 : a2) : ((k & 1) ? a1 : a0);
}
__device__ __forceinline__ uint4 tr4(uint4 v, int t) {
  const uint32_t m0 = sel4(v.x, v.y, v.z, v.w, t);
  const uint32_t m1 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 1), 8);
  const uint32_t m2 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 2), 16);
  const uint32_t m3 = __shfl_xor_sync(0xffffffffu, sel4(v.x, v.y, v.z, v.w, t ^ 3), 24);
  return make_uint4(sel4(m0, m1, m2, m3, t), sel4(m0, m1, m2, m3, t ^ 1), sel4(m0, m1, m2, m3, t ^ 2), sel4(m0, m1, m2, m3, t ^ 3));
}
// x gather: units [u0, u1) of this CTA (unit u = 8-row block u >> 6 of the padded row space, 64-K group u & 63), warp-strided;
// each warp loads 8 rows x 128 B coalesced and stores whole 512 B lines of xA (K-permuted wgmma B layout); pad rows are zeros
template <int UB>
__device__ __forceinline__ void gather_units(const P& p, const Sm& S, int warp, int lane, int u0, int u1, int nJ) {
  const int rr = lane & 7, t = lane >> 3;
#pragma unroll 1
  for (int ub = u0 + warp; ub < u1; ub += UB * NCW) {
    uint4 v[UB][2];
    uint32_t dof[UB];
#pragma unroll
    for (int k = 0; k < UB; ++k) {
      const int u = ub + k * NCW;
      v[k][0] = make_uint4(0u, 0u, 0u, 0u); v[k][1] = v[k][0]; dof[k] = 0u;
      if (u < u1) {  // warp-uniform
        const int G6 = u & 63, q8 = (u >> 6) * 8;
        int j = 0, hi = nJ;  // last job with jrow[j] <= q8 (jobs are 8-row aligned: the whole block is in job j)
        while (hi - j > 1) { const int mid = (j + hi) >> 1; if (S.jrow[mid] <= q8) j = mid; else hi = mid; }
        const int r = q8 + rr - S.jrow[j], cnt = S.jC[j], np = ((cnt + 7) >> 3) << 3;
        dof[k] = (uint32_t)S.jrow[j] * 8192u + (uint32_t)(G6 >> 2) * (uint32_t)np * 512u
                 + (uint32_t)((((r >> 3) * 32 + 8 * (G6 & 3) + t) * 8 + rr) * 16);
        if (r < cnt) {
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * 4096 + G6 * 64 + 16 * t);
          v[k][0] = __ldcg(src); v[k][1] = __ldcg(src + 1);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < UB; ++k) {
      if (ub + k * NCW < u1) {  // warp-uniform (shuffles inside)
        const uint4 o0 = tr4(v[k][0], t), o1 = tr4(v[k][1], t);
        unsigned char* d = reinterpret_cast<unsigned char*>(p.xA) + dof[k];
        *reinterpret_cast<uint4*>(d) = o0;          // kk = 8 G + t
        *reinterpret_cast<uint4*>(d + 512) = o1;    // kk = 8 G + 4 + t
      }
    }
  }
}
template <bool PB>
__device__ __forceinline__ void phase(const P& p, Sm& S, unsigned char* wring, unsigned char* xring, int& seq) {
  const int g0 = S.rg[2 * PB], g1 = S.rg[2 * PB + 1];
  const int ul = PB ? 4 : 5;
  const int sp = split_pt(PB, g0, g1);
#pragma unroll 1
  for (int i = 0; i < g1 - g0;) {
    const int gs = ord_at(g0, g1, sp, i), ge = (i < g1 - sp) ? g1 : sp;
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int j = u >> ul, ub = u & ((1 << ul) - 1);
    if ((threadIdx.x & 127) == 0) S.lsg[threadIdx.x >> 7] = (i + (s1 - s0) >= g1 - g0);  // this WG's last segment of the phase
    switch ((S.jC[j] + 7) >> 3) {  // every n-tile variant inlined: ptxas serializes all wgmmas if any pipeline lacks registers (C7512)
      case 1: seg<1, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 2: seg<2, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 3: seg<3, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 4: seg<4, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 5: seg<5, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 6: seg<6, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      case 7: seg<7, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
      default: seg<8, PB>(p, S, wring, xring, j, ub, s0, s1, seq); break;
    }
    i += s1 - s0;
  }
}

// finalize: item = (token, 1024-column quarter) or (token, half) when quarters outnumber the warpgroups; every item is
// claimed when the warpgroup is free (the next claim is prefetched during the current one). One warp per route sums that
// route's 256 y^2 tile partials (fixed order, deterministic); the globally last claim (every warpgroup has passed its last
// flag read) zeroes the cross-CTA counters, so the kernel needs no exit chain. noinline: kept out of the main loop's code.
__device__ __noinline__ void vb_fin(int* flags, const float* tw, const float* ssp, const float* y, __nv_bfloat16* out, int M, float eps, int G, int tid VB_GP_ARG) {
  Sm& S = *reinterpret_cast<Sm*>(vbsm);
  const int lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wt = tid & 127, wl = warp & 3, bar = 2 + wg;
  int ncl = -1;  // prefetched next claim (thread wt == 0)
  const int qsh = (M * 4 > NWG * G) ? 1 : 2;  // log2 items per token
  const int nit = M << qsh;
  for (;;) {
    if (wt == 0) S.fi[wg] = ncl >= 0 ? ncl : atomicAdd(flags + F_EX + 1, 1);
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");  // S.fi visible
    const int item = S.fi[wg];
    if (item >= nit) {
      if (item == nit + NWG * G - 1) {  // globally last claim: every warpgroup passed its last flag read
        if (wt == 0) asm volatile("fence.acq_rel.gpu;" ::: "memory");
        asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
        for (int i = wt; i < F_ZERO; i += 128) flags[i] = 0;
        if (wt == 0) { flags[F_EX] = 0; flags[F_EX + 1] = 0; }
      }
      break;
    }
    const int t = item >> qsh, qq = (item & ((1 << qsh) - 1)) << (2 - qsh);  // first quarter of the item
    const int myr = lane < 8 ? (int)VB_POS(t * 8 + lane) : -1;  // route slots before the poll
    const float mytw = lane < 8 ? __ldg(tw + t * 8 + lane) : 0.f;
    if (wt < 8) {
      const int r = VB_POS(t * 8 + wt);
      if (r >= 0) {
        int e = 0;
        while (S.ex0[e + 1] <= r) ++e;
        int jj = S.jf0[e];
        while (jj + 1 < S.jf0[e + 1] && S.jS[jj + 1] <= r) ++jj;
        while (ld_acq(flags + F_DB + jj) < 64) { }
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
    const unsigned vmk = __ballot_sync(0xffffffffu, myr >= 0);  // lanes >= 8 hold -1
    const int nv = __popc(vmk);
    int rk[8];
    float wk[8];
    {
      unsigned mm = vmk;
#pragma unroll
      for (int k = 0; k < 8; ++k) {  // k-th valid slot in ascending slot order
        const int sk = mm ? __ffs(mm) - 1 : 0;
        mm &= mm - 1u;
        rk[k] = __shfl_sync(0xffffffffu, myr, sk);
        wk[k] = __shfl_sync(0xffffffffu, mytw, sk);
      }
    }
    const int c0 = qq * 1024 + wt * 8;
    float4 ya[4], yb[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { const unsigned on = k < nv; const float* yr = y + (size_t)(k < nv ? rk[k] : 0) * 4096 + c0; ldpz4(ya[k], yr, on); ldpz4(yb[k], yr + 4, on); }
    if (wt == 0) ncl = atomicAdd(flags + F_EX + 1, 1);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {  // warp wl sums routes wl and wl + 4
      const int k = wl + 4 * pass, r = k < nv ? rk[k] : 0;
      float4 a, b; ldpz4(a, ssp + (size_t)r * 256 + lane * 4, k < nv); ldpz4(b, ssp + (size_t)r * 256 + 128 + lane * 4, k < nv);
      float ss = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) S.fr[wg][0][k] = ss;
    }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");
#pragma unroll 1
    for (int cq = c0; cq < c0 + (1024 << (2 - qsh)); cq += 1024) {  // one quarter, or two (half item)
      if (cq != c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { const unsigned on = k < nv ? 1u : 0u; const float* yr = y + (size_t)(k < nv ? rk[k] : 0) * 4096 + cq; ldpz4(ya[k], yr, on); ldpz4(yb[k], yr + 4, on); }
      }
      float o8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        if (k < nv) {
          const float sc = wk[k] * rsqrtf(S.fr[wg][0][k] * (1.f / 4096.f) + eps);
          float4 a, b;
          if (k < 4) { a = ya[k]; b = yb[k]; } else { const float* yr = y + (size_t)rk[k] * 4096 + cq; a = ldcgf4(yr); b = ldcgf4(yr + 4); }
          o8[0] += sc * a.x; o8[1] += sc * a.y; o8[2] += sc * a.z; o8[3] += sc * a.w;
          o8[4] += sc * b.x; o8[5] += sc * b.y; o8[6] += sc * b.z; o8[7] += sc * b.w;
        }
      }
      uint4 res;
      __nv_bfloat16* rb = reinterpret_cast<__nv_bfloat16*>(&res);
#pragma unroll
      for (int i = 0; i < 8; ++i) rb[i] = __float2bfloat16_rn(o8[i]);
      *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + cq) = res;
    }
    asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory");  // S.fr reuse (and every thread read S.fi before the next claim)
  }
}

__global__ void __launch_bounds__(NTL, 1) vb_kernel(P p) {
  Sm& S = *reinterpret_cast<Sm*>(vbsm);
#if VB_GPOS
  short* const gpos = p.gpos;
#endif
  unsigned char* wring = vbsm + ((sizeof(Sm) + 1023) / 1024) * 1024;
  unsigned char* xring = wring + NS * SB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, c = blockIdx.x;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) { mb_init(S.wf + k, 1); mb_init(S.we + k, NCW); }
    for (int k = 0; k < NX; ++k) { mb_init(S.xf + k, 1); mb_init(S.xe + k, NCW); }
    mb_init(&S.gd, 1);
    S.dseg = 0;
    mb_init(&S.bpr, 1);
    for (int k = 0; k < NWG; ++k) { mb_init(&S.hf[k], 128); mb_init(&S.he[k], 1); S.hn[k] = 0; S.rc[k] = 0; }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int li = c * NTL + tid; li < p.M * 64; li += G * NTL)  // every x row into L2 (the gather reads them right after routing)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // ---- routing (identical in every CTA): consumer warp w owns routes [w * CH, w * CH + CH), counts per expert
  const int E = p.M * 8;
  const int CH = ((E + NCW - 1) / NCW + 31) / 32 * 32;  // routes per warp (<= 32 KR)
  int er[KR];
  unsigned pmk[KR];  // pass-1 match masks, reused by the compaction
#pragma unroll
  for (int k = 0; k < KR; ++k) { er[k] = -1; pmk[k] = 0u; }
  if (warp < NCW) {
    S.wc[warp][lane] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < KR; ++k) {  // every id load issued before the first use (one DRAM round trip)
      const int r = warp * CH + 32 * k + lane;
      if (32 * k < CH && r < E && r < (warp + 1) * CH) er[k] = __ldcg(p.ids + r);
    }
#pragma unroll
    for (int k = 0; k < KR; ++k) {
      const int r = warp * CH + 32 * k + lane;
      if (32 * k < CH) {
        if (r < E && r < (warp + 1) * CH) { const int e = er[k] - p.ls; er[k] = (e >= 0 && e < p.nl) ? e : -1; } else er[k] = -1;
        const unsigned pe = __match_any_sync(0xffffffffu, er[k]);
        pmk[k] = pe;
        if (er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][er[k]] += __popc(pe);
        __syncwarp();
      }
    }
  }
  __syncthreads();
  if (warp == 0) {
    int wv[NCW], cn = 0;
#pragma unroll
    for (int w = 0; w < NCW; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
    const int nj = (cn + FT - 1) / FT;
    int ic = cn, ij = nj;
#pragma unroll
    for (int dd = 1; dd < 32; dd <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ic, dd), b = __shfl_up_sync(0xffffffffu, ij, dd);
      if (lane >= dd) { ic += a; ij += b; }
    }
    const int o = ic - cn, jb = ij - nj;
    S.ex0[lane] = o; S.jf0[lane] = jb;
    int ob = o;
#pragma unroll
    for (int w = 0; w < NCW; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }
    for (int q = 0; q < nj; ++q) {  // balanced split of a hot expert into nj jobs of <= FT tokens
      const int a0 = cn * q / nj, a1 = cn * (q + 1) / nj;
      S.jE[jb + q] = lane; S.jS[jb + q] = o + a0; S.jC[jb + q] = a1 - a0;
    }
    if (lane == 31) { S.nJ = ij; S.ex0[32] = ic; S.jf0[32] = ij; }
    __syncwarp();
    const int nJ = __shfl_sync(0xffffffffu, ij, 31);
    // padded row base of every job in xA / xB and the stream-K cost prefixes (warp scans over jobs)
    int carry = 0;
    uint32_t ca = 0, cb = 0;
    for (int j0 = 0; j0 < nJ; j0 += 32) {
      const int jj = j0 + lane;
      const int cntj = jj < nJ ? S.jC[jj] : 0;
      int v = jj < nJ ? ((cntj + 7) >> 3) << 3 : 0;
      uint32_t va = jj < nJ ? scost(0, cntj) * SPA : 0u, vbb = jj < nJ ? scost(1, cntj) * SPB : 0u;
      int iv = v; uint32_t ia = va, ib = vbb;
#pragma unroll
      for (int dd = 1; dd < 32; dd <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, iv, dd);
        const uint32_t b = __shfl_up_sync(0xffffffffu, ia, dd), b2 = __shfl_up_sync(0xffffffffu, ib, dd);
        if (lane >= dd) { iv += a; ia += b; ib += b2; }
      }
      if (jj < nJ) { S.jrow[jj] = carry + iv - v; S.cp[0][jj] = ca + ia - va; S.cp[1][jj] = cb + ib - vbb; }
      carry += __shfl_sync(0xffffffffu, iv, 31); ca += __shfl_sync(0xffffffffu, ia, 31); cb += __shfl_sync(0xffffffffu, ib, 31);
    }
    if (lane == 0) { S.jrow[nJ] = carry; S.cp[0][nJ] = ca; S.cp[1][nJ] = cb; }
  }
  __syncthreads();
  if (warp < NCW) {  // compact rows: expert order, route order within an expert (deterministic)
#pragma unroll
    for (int k = 0; k < KR; ++k) {
      const int r = warp * CH + 32 * k + lane;
      if (32 * k < CH) {
        const unsigned pe = pmk[k];
        if (er[k] >= 0) {
          const int row = S.wc[warp][er[k]] + __popc(pe & ((1u << lane) - 1u));
          VB_POS(r) = (short)row; S.ent[row] = (short)r;
        } else if (r < E && r < (warp + 1) * CH) {
          VB_POS(r) = -1;
        }
        __syncwarp();
        if (er[k] >= 0 && lane == __ffs(pe) - 1) S.wc[warp][er[k]] += __popc(pe);
        __syncwarp();
      }
    }
  }
  // ranges = range_of's (same integers: tot * cc < 2^32), one boundary per lane; the weight producer starts streaming without
  // waiting for the compaction; the x producer (bar 6) and the consumers (bar 7, also orders their compaction) wait for S.rg
  if (warp == NCW) {
    if (lane < 4) {
      const int pb = lane >> 1, cc = c + (lane & 1), n = S.nJ * (pb ? SPB : SPA);
      const uint32_t tot = S.cp[pb][S.nJ];
      S.rg[lane] = cc == 0 ? 0 : (cc == G ? n : stage_at(S, pb, (tot * (uint32_t)cc) / (uint32_t)G));
    }
    __syncwarp();
    if (lane < 2 && S.rg[2 * lane + 1] < S.rg[2 * lane]) S.rg[2 * lane + 1] = S.rg[2 * lane];
    __syncwarp();
    asm volatile("bar.arrive 6, 64;" ::: "memory");
    asm volatile("bar.arrive 7, %0;" :: "n"(NT + 32) : "memory");
  } else if (warp == NCW + 1) {
    asm volatile("bar.sync 6, 64;" ::: "memory");
  } else if (warp < NCW) {  // consumers; not the idle warps
    asm volatile("bar.sync 7, %0;" :: "n"(NT + 32) : "memory");
  }
  __syncthreads();
  const int nJ = S.nJ;
  if (warp >= NCW) {
  // 512*112 + 128*32 = 640*96 = 61440 registers; the CTA barrier above precedes every role's redistribution.
  asm volatile("setmaxnreg.dec.sync.aligned.u32 32;" ::: "memory");
  if (warp == NCW) {
    if (lane == 0) {
      w0_delay();
      int n = 0;
      for (int pb = 0; pb < 2; ++pb) {
        const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
        const int sp = split_pt(pb, g0, g1);
        for (int i = 0; i < g1 - g0; ++i, ++n) {
          const int gs = ord_at(g0, g1, sp, i), ws = n % NS, j = gs / spj;
          if (n >= NS) mb_wait(S.we + ws, (uint32_t)(((n / NS) & 1) ^ 1));
          if (n == 1) mb_wait(&S.gd, 0u);  // first stage at once, the rest after this CTA's gather (gather loads not queued behind the whole weight burst)
          const size_t blk = (size_t)(p.lsb + S.jE[j]) * spj + ((gs - j * spj) & ~15) + (gs & 15);
          bulk_stage(wring + ws * SB, (pb ? p.wB : p.wA) + blk * 32768, (pb ? p.sB : p.sA) + blk * 4096, S.wf + ws);
        }
      }
    }
  } else if (warp == NCW + 1) {  // ---- x producer (whole warp): phase-B readiness of the next 16 stages
    // polled by 16 lanes in one round trip (ballot), so a per-stage acquire never sits in front of each bulk copy;
    // lane 0 issues the copies
    int n = 0;
    for (int pb = 0; pb < 2; ++pb) {
      const int g0 = S.rg[2 * pb], g1 = S.rg[2 * pb + 1], spj = pb ? SPB : SPA;
      const unsigned char* base = reinterpret_cast<const unsigned char*>(pb ? p.xB : p.xA);
      int curj = -1, rdy = 0;
      const int sp = split_pt(pb, g0, g1);
      for (int i = 0; i < g1 - g0; ++i, ++n) {
        const int gs = ord_at(g0, g1, sp, i), xs = n % NX, j = gs / spj;
        const int st = gs & 15;
        const int npad = ((S.jC[j] + 7) >> 3) << 3;
        if (!pb && j != curj) {
          curj = j;
          if (lane == 0) {
            while (ld_acq(p.flags + F_XR + j) < npad * XRU) { }
            asm volatile("fence.proxy.async.global;" ::: "memory");  // xA rows of job j (all written before its count)
          }
        }
        if (pb && i >= rdy) {
          for (;;) {
            const int ii = i + lane;
            bool ok = false;
            if (lane < 16 && ii < g1 - g0) {
              const int gs2 = ord_at(g0, g1, sp, ii), j2 = gs2 / spj;
              const int st2 = gs2 & 15;
              ok = ld_acq(p.flags + F_DA + j2 * 16 + st2) >= 8;
            }
            const unsigned m = __ballot_sync(0xffffffffu, ok) & 0xFFFFu;
            const int r = __ffs(~m) - 1;  // consecutive ready stages from i (16 if all)
            if (r > 0) { rdy = i + r; break; }
            __nanosleep(64);
          }
          __syncwarp();
          if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");  // xB of the stages just found ready
        }
        if (lane == 0) {
          if (n >= NX) mb_wait(S.xe + xs, (uint32_t)(((n / NX) & 1) ^ 1));
          bulk(xring + xs * XS, base + (size_t)S.jrow[j] * 8192 + (size_t)st * npad * 512, (uint32_t)npad * 512u, S.xf + xs);
        }
        __syncwarp();
      }
    }
  } else if (warp == NCW + 2) {  // release helpers on their own (otherwise idle) warp
    if (lane >= 1 && lane <= NWG) {  // release helper: drain this WG's queue in order
      const int wg = lane - 1;
      for (int n = 0;;) {
        const int v = ld_acq_cta(&S.rc[wg]), cnt = v & 0xFFFF;
        for (; n < cnt; ++n) red_rel(p.flags + S.rq[wg][n], 1);
        if (v & 0x10000) break;
        __nanosleep(64);
      }
    }
  }
  __syncwarp();  // .aligned: the divergent producer lanes (TMA lane, helper lanes) reconverge first
  asm volatile("setmaxnreg.inc.sync.aligned.u32 96;" ::: "memory");
  } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;" ::: "memory");
  {
    // ---- x gather: this CTA's share of all jobs' padded rows -> xA (K-permuted wgmma B layout); pad rows are zeros
    {
      const int R = S.jrow[nJ];
      const int q0 = (int)((uint32_t)(R * 8) * (uint32_t)c / (uint32_t)G), q1 = (int)((uint32_t)(R * 8) * (uint32_t)(c + 1) / (uint32_t)G);  // units (R * 8 * G < 2^32)
      gather_units<2>(p, S, warp, lane, q0, q1, nJ);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");
      if (tid == 0) {  // count this CTA's rows per job (release covers every consumer thread's stores via the barrier)
        int jj = 0;
        for (int q = q0; q < q1;) {  // units, XRU per row
          while (S.jrow[jj + 1] * XRU <= q) ++jj;
          const int e2 = min(q1, S.jrow[jj + 1] * XRU);
          red_rel(p.flags + F_XR + jj, e2 - q);
          q = e2;
        }
        mb_arrive(&S.gd);
      }
    }
    int seq = 0;
    phase<false>(p, S, wring, xring, seq);
    if (tid == 0) S.sb0 = seq;
    phase<true>(p, S, wring, xring, seq);
    if ((tid & 127) == 0) st_rel_cta(&S.rc[warp >> 2], S.rc[warp >> 2] | 0x10000);
  }
  __syncwarp();
  asm volatile("setmaxnreg.dec.sync.aligned.u32 96;" ::: "memory");
  }
  // ---- finalize (consumer warps; the others exit): see vb_fin
  if (warp < NCW) vb_fin(p.flags, p.tw, p.ssp, p.y, p.out, p.M, p.eps, G, tid VB_GP_PASS);
}
}  // namespace vb

static size_t vb_smem() { return ((sizeof(vb::Sm) + 1023) / 1024) * 1024 + (size_t)vb::NS * vb::SB + (size_t)vb::NX * vb::XS; }

void vb_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor sA, torch::Tensor sB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor xA, torch::Tensor xB, torch::Tensor y, torch::Tensor fix,
            torch::Tensor ssp, torch::Tensor out, torch::Tensor flags, int64_t ls, int64_t lsb, int64_t nl, double eps, int64_t grid,
            torch::Tensor gpos) {
  TORCH_CHECK(grid >= 1 && grid <= 256, "vb_run requires 1 <= grid <= 256");
  TORCH_CHECK((uint64_t)grid * vb::JMAX * 206 * 512 < (1ull << 32), "vb_run: grid too large for this build's stream-K cost range");
  vb::P p;
  p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
  p.sA = (const unsigned char*)sA.data_ptr(); p.sB = (const unsigned char*)sB.data_ptr();
  p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.xA = (__nv_bfloat16*)xA.data_ptr(); p.xB = (__nv_bfloat16*)xB.data_ptr(); p.y = y.data_ptr<float>(); p.fix = fix.data_ptr<float>(); p.ssp = ssp.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.flags = flags.data_ptr<int>();
  p.M = (int)x.size(0); p.ls = (int)ls; p.lsb = (int)lsb; p.nl = (int)nl; p.eps = (float)eps;
#if VB_GPOS
  TORCH_CHECK(gpos.numel() >= grid * vb::EMAX, "vb_run: gpos scratch");
  p.gpos = (short*)gpos.data_ptr();
#endif
  static bool attr = false;
  const size_t sm = vb_smem();
  if (!attr) { cudaFuncSetAttribute(vb::vb_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); attr = true; }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  vb::vb_kernel<<<(int)grid, vb::NTL, sm, st>>>(p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  PY_DEF(vb_run);
}
""".replace("__WGMMA_STRUCTS__", _vb_wgmma_src())
_VB_MINM = 16   # smallest M on the persistent verify path
_VB_MAXM = 2048  # largest; builds by M: <= 384, <= 1024 (route lists in smem, two x slots), <= 2048 (row list in global)
_VB_BUILDS = ([], ["-DVB_MMAX=1024", "-DVB_NX=2"], ["-DVB_MMAX=2048", "-DVB_NX=2", "-DVB_GPOS=1"])
_vb_exts = {}


def _vb_get_ext(big=0):
    if big not in _vb_exts:
        _vb_exts[big] = load_inline(
            name="muse_moe_vb" + "l" * big, cpp_sources="", cuda_sources=_VB_SRC,
            extra_cuda_cflags=_CFLAGS + _VB_BUILDS[big], extra_include_paths=[_DIR], verbose=False)
    return _vb_exts[big]


def _forward_vb(data, state, x, ids, tw, M, ls, nl):
    big = (M > 384) + (M > 1024)
    ext = _vb_get_ext(big)
    dev = x.device
    nr = M * TOP_K
    rows = nr + 8 * (32 + nr // 64)  # padded rows of all jobs (<= 7 per job, <= 32 + nr / 64 jobs), upper bound
    xA = torch.empty((rows, H), dtype=torch.bfloat16, device=dev)
    xB = torch.empty((rows, I), dtype=torch.bfloat16, device=dev)
    y = torch.empty((nr, H), dtype=torch.float32, device=dev)
    fix = torch.empty((2 * state["vb_grid"] * 4 * 8 * 512,), dtype=torch.float32, device=dev)
    ssp = torch.empty((nr, 256), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    gpos = torch.empty((state["vb_grid"] * _VB_MAXM * TOP_K if big == 2 else 1,), dtype=torch.int16, device=dev)
    ext.vb_run(state["cA"], state["cB"], state["tA"], state["tB"], state["gs13"], state["gs2"], state["pnw"], x, ids, tw, xA, xB, y, fix, ssp, out,
               state["vb_flags"], ls, state.get("bank_base", ls), nl, POST_NORM_EPS, state["vb_grid"], gpos)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# vm: one persistent kernel for M <= _VM_MAXM (<= 32 local experts): 36 KB full-K units, all warps K-split on one unit, x in
# registers, routing per CTA, cross-phase prefetch, the finalize recomputes each route's sum of squares.
# Per call: every CTA (one per SM) routes in smem -> phase A units (job, 16-row gate/up block) -> phase B units (job,
# 16-row block of W2) -> per-token finalize. Jobs = (local expert, <= 8 consecutive routes of it), expert order.
# Main build: no flags. Its finalize waits on the data: y rows and the per-(route, B unit) sum-of-squares partials (4
# copies, one per finalize segment) live in per-device buffers whose every word is the 0xFFFFFFFF sentinel between calls;
# each finalize item spins until its words hold no sentinel, then re-poisons them (each word is read by one item only).
_VM_SRC = r"""
#include <cuda.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "sm90_ptx.cuh"
#include <type_traits>
// VM_TINY (0 / 1) selects the M <= 4 build: job-interleaved unit order, per-slot unit barriers, the first job's x loaded
// before routing, compute-warp epilogues for the CTA's last two phase-B units and a grid-barrier tail.
namespace vm {
constexpr int NW = 8, NT = NW * 32, KPW = 64 / NW, NTL = NT + 32, NRB = 4;
constexpr int JT = 8, RW = 4;  // job tokens, partial floats per lane
constexpr int NS = 3;
constexpr int UC = 32768, USC = 4096, UB = UC + USC;  // one unit: 16 rows x 4096 K codes (64 kgroups x 32 lanes x 16 B) + scales
constexpr int RBA = 512, RBB = 256;                   // 16-row blocks per expert: W13 (gate/up interleaved by 8), W2
constexpr int MAXR = 256, MAXJ = 64;                  // routes (M <= 32), jobs (<= 32 experts + 256 / 8)
// main build: phase A -> B hand-off through a persistent inter buffer whose every bf16 half is the 0xFFFF sentinel between
// calls (TG; B polls its x slice until no sentinel is left, the finalize re-poisons the rows); M == 8 runs vm_kernel<8>
#define VM_TG (!VM_TINY)
constexpr int FL_A = 0;  // tiny build: doneA[j]

struct P {
  const unsigned char* wA; const unsigned char* wB; const unsigned char* sA; const unsigned char* sB; const float* gsA; const float* gsB; const __nv_bfloat16* pnw;
  int lsb;  // bank / gs index base (0 for a local bank)
  const CUtensorMap* tm;  // [codes A, scales A, codes B, scales B] (global memory)
  const __nv_bfloat16* x; const int* ids; const float* tw;
  __nv_bfloat16* inter; float* y; __nv_bfloat16* out; int* flags; int* ctr;
  int M, ls, nl; float eps; int zero;
};
struct Sm {
  uint64_t full[NS], rf[4], re[4];
  alignas(16) float red[NRB][NW][32][RW];  // (16-B aligned for any NS: float4 partials)
  int wc[NW][32];
  int off[33], jf[33];
  int jE[MAXJ], jS[MAXJ], jC[MAXJ];
  short ent[MAXR], pos[MAXR];
  float fr[NW][8];
  int rdy[MAXJ];
  int nJ, last, pre;
  unsigned ec[NS];
  int gen;  // this launch's generation (read at entry; bumped only by the barrier's last arriver)
};
extern __shared__ __align__(128) unsigned char vsm[];

__device__ __forceinline__ uint4 ldcg4(const void* p) {
  uint4 r; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory"); return r;
}
__device__ __forceinline__ void tmap3v(unsigned char* dst, const CUtensorMap* m, int c1, int c2, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(su32(dst)), "l"((uint64_t)m), "r"(0), "r"(c1), "r"(c2), "r"(su32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
// tile t (global tile index) = 16 stage slices of 2 KB codes + 16 x 256 B scales, in K order
__device__ __forceinline__ void issue_t(unsigned char* dst, const CUtensorMap* mc, const CUtensorMap* ms, size_t t, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(UB) : "memory");
  tmap3v(dst, mc, (int)(t & 15), (int)(t & ~(size_t)15), bar);
  tmap3v(dst + 32768, ms, (int)(t & 15), (int)(t & ~(size_t)15), bar);
}
__device__ __forceinline__ void stk_bf16(void* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void stk_inter(void* a, __nv_bfloat16 v) {  // TG: relaxed gpu-scope store (polled by other CTAs)
#if VM_TG
  asm volatile("st.relaxed.gpu.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
#else
  stk_bf16(a, v);
#endif
}
// nonzero iff some bf16 half of w is 0xFFFF (exact: a borrow into the high half needs a low half == 0xFFFF)
__device__ __forceinline__ uint32_t tgbad(uint32_t w) { return (~w - 0x00010001u) & w & 0x80008000u; }
__device__ __forceinline__ uint32_t tgbad4(uint4 v) { return tgbad(v.x) | tgbad(v.y) | tgbad(v.z) | tgbad(v.w); }
__device__ __forceinline__ void stk_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;" :: "l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void relfence() {
  __threadfence();
}

// same code bit layout and normalized scale bytes as the gemm kernels: 7 INT + 2 IMAD per 8 codes
__device__ __forceinline__ void dq(uint32_t w, __nv_bfloat162 lo, __nv_bfloat162 hi, uint32_t* a) {
  const uint32_t Pm = 0x81C081C0u;
  a[0] = hm2(w & Pm, lo);
  a[1] = hm2(__funnelshift_l(w, w, 10) & Pm, hi);
  a[2] = hm2(__funnelshift_l(w, w, 13) & Pm, lo);
  a[3] = hm2(((w & 0x001B001Bu) * 0x1084u) & Pm, hi);
}
__device__ __forceinline__ void mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one unit's MMAs for this warp: 16 rows x its 512-K slice x (1 or 2) n8 tiles; o[0..3] tile 0, o[4..7] tile 1
__device__ __forceinline__ void unit_mma(const unsigned char* wsl, int warp, int lane, const uint4 (&xr)[2 * KPW], float* o) {
  uint2 scv[(KPW + 3) / 4];
#pragma unroll
  for (int i = 0; i < (KPW + 3) / 4; ++i)
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(scv[i].x), "=r"(scv[i].y)
                 : "r"(su32(wsl + UC + ((((warp * KPW) >> 2) + i) * 32 + lane) * 8)) : "memory");
  float acc[4][4], ac1[2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int i = 0; i < 2; ++i) ac1[i][0] = ac1[i][1] = ac1[i][2] = ac1[i][3] = 0.f;
#pragma unroll
  for (int k = 0; k < KPW; ++k) {
    const int G = warp * KPW + k;  // kgroup (64 K) of the unit
    const uint4 w = *reinterpret_cast<const uint4*>(wsl + (G * 32 + lane) * 16);
    const uint2 sc = scv[k >> 2];
    uint32_t sw = ((k & 3) < 2) ? sc.x : sc.y;
    sw >>= 16 * (k & 1);
    const uint32_t sg = __byte_perm(sw, 0, 0x4140) * 16u + 0x76007600u;
    const __nv_bfloat162 S2 = *reinterpret_cast<const __nv_bfloat162*>(&sg);
    const __nv_bfloat162 lo = __low2bfloat162(S2), hi = __high2bfloat162(S2);
    uint32_t a[4][4];
    dq(w.x, lo, hi, a[0]); dq(w.y, lo, hi, a[1]); dq(w.z, lo, hi, a[2]); dq(w.w, lo, hi, a[3]);
    mma(acc[0], a[0], xr[2 * k].x, xr[2 * k].y);
    mma(acc[1], a[1], xr[2 * k].z, xr[2 * k].w);
    mma(acc[2], a[2], xr[2 * k + 1].x, xr[2 * k + 1].y);
    mma(acc[3], a[3], xr[2 * k + 1].z, xr[2 * k + 1].w);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = acc[0][i] + acc[1][i] + acc[2][i] + acc[3][i];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[4 + i] = ac1[0][i] + ac1[1][i];
}
// one unit's epilogue (one warp): sum the 8 warp partials, then SwiGLU -> inter (phase A) or (1 + w)-scaled y (phase B).
// rel != nullptr: arrive on it once the partials are read (the buffer is free again)
template<int FIXED_M>
__device__ __forceinline__ void epi_unit(const P& p, const Sm& S, int bb, bool PB, int j, int rb, int lane, uint64_t* rel,
                                         bool pre = false, float pgs = 0.f, float pw0 = 0.f, float pw8 = 0.f) {
  const int g = lane >> 2, qd = lane & 3;
  const int cnt = FIXED_M == 1 ? 1 : S.jC[j], js = S.jS[j], e = p.lsb + S.jE[j];
  const int ntl = cnt > 8 ? 2 : 1;
  float4 sm[RW / 4];
#pragma unroll
  for (int t = 0; t < RW / 4; ++t) {
    sm[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t < ntl) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4 * t]);
        sm[t].x += v.x; sm[t].y += v.y; sm[t].z += v.z; sm[t].w += v.w;
      }
    }
  }
  if (rel != nullptr) {
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(rel)) : "memory");
  }
  if (!PB) {
    const float gsc = __ldg(p.gsA + e) * 128.0f;
#pragma unroll
    for (int t = 0; t < RW / 4; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 8 * t + 2 * qd + h;
        if (tk < cnt) {
          const float gt = (h ? sm[t].y : sm[t].x) * gsc, up = (h ? sm[t].w : sm[t].z) * gsc;
          stk_inter(p.inter + (size_t)(js + tk) * 4096 + rb * 8 + g, __float2bfloat16_rn(__fdividef(gt, 1.f + __expf(-gt)) * up));
        }
      }
  } else {
    const int n0 = rb * 16 + g;
    const float gsc = (pre ? pgs : __ldg(p.gsB + e)) * 128.0f;
    const float w0 = pre ? pw0 : __bfloat162float(p.pnw[n0]), w8 = pre ? pw8 : __bfloat162float(p.pnw[n0 + 8]);
#pragma unroll
    for (int t = 0; t < RW / 4; ++t)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 8 * t + 2 * qd + h;
        if (tk < cnt) {
          stk_f32(p.y + (size_t)(js + tk) * 4096 + n0, (h ? sm[t].y : sm[t].x) * gsc * w0);
          stk_f32(p.y + (size_t)(js + tk) * 4096 + n0 + 8, (h ? sm[t].w : sm[t].z) * gsc * w8);
        }
        {
          const float a0 = (h ? sm[t].y : sm[t].x) * gsc * w0, a1 = (h ? sm[t].w : sm[t].z) * gsc * w8;
          float sq = a0 * a0 + a1 * a1;
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if VM_TINY
          if (g == 0 && tk < cnt) atomicAdd(reinterpret_cast<float*>(p.ctr + 4 + (S.gen & 1) * MAXR) + js + tk, sq);
#else
          if (g < 4 && tk < cnt) stk_f32(reinterpret_cast<float*>(p.ctr) + ((size_t)(g * MAXR + js + tk) * RBB + rb), sq);
#endif
        }
      }
  }
}

template<int FIXED_M>
__global__ void __launch_bounds__(NTL, 1) vm_kernel(P p) {
  if constexpr (FIXED_M > 0) p.M = FIXED_M;
  Sm& S = *reinterpret_cast<Sm*>(vsm);
  unsigned char* ring = vsm + ((sizeof(Sm) + 127) / 128) * 128;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = FIXED_M > 0 ? 132 : (int)gridDim.x, c = blockIdx.x;
  if (warp == NW) {  // M <= 8 -> every touched local expert is exactly one job, in expert order, so the
    // CTA's first phase-A units follow from the touched-expert mask alone; issue them before routing
    const int E8 = p.M * 8;
    const int ev0 = lane < E8 ? __ldg(p.ids + lane) : -1, ev1 = lane + 32 < E8 ? __ldg(p.ids + lane + 32) : -1;
    if (lane == 0) {
      for (int k = 0; k < NS; ++k) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.full + k)));
      for (int k = 0; k < 4; ++k) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.rf + k)));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(su32(S.re + k)));
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    uint32_t m = 0;
    { const int e = ev0 - p.ls; if (lane < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
    { const int e = ev1 - p.ls; if (lane + 32 < E8 && e >= 0 && e < p.nl) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    if (lane == 0) {
      const int NA1 = __popc(m) * RBA;
      const int v0 = (int)((long long)NA1 * c / G), v1 = (int)((long long)NA1 * (c + 1) / G);
      const int n = p.M <= JT ? min(2, min(NS, VM_TINY ? (c < NA1 ? (NA1 - 1 - c) / G + 1 : 0) : v1 - v0)) : 0;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      for (int i = 0; i < n; ++i) {
        const int v = VM_TINY ? c + i * G : v0 + i, e = (int)__fns(m, 0, (v >> 9) + 1);
        { const size_t t = (size_t)(p.lsb + e) * RBA + (v & 511); issue_t(ring + i * UB, p.tm + 0, p.tm + 1, t, S.full + i); }
      }
      S.pre = n > 0 ? n : 0;
    }
    if constexpr (FIXED_M == 1) {
      // The helper already has the expert mask. Compact to one row per expert
      // while the compute warps fetch x; duplicate routes keep separate weights.
      const int row = __popc(m & ((1u << lane) - 1u));
      S.off[lane] = row; S.jf[lane] = row;
      if (m & (1u << lane)) {
        S.jE[row] = lane; S.jS[row] = row; S.jC[row] = 1; S.ent[row] = 0;
      }
      if (lane == 0) { const int n = __popc(m); S.nJ = n; S.off[32] = n; S.jf[32] = n; }
      if (lane < 8) {
        const int e = ev0 - p.ls;
        S.pos[lane] = e >= 0 && e < p.nl ? __popc(m & ((1u << e) - 1u)) : -1;
      }
    }
  }
  uint4 xr[2 * KPW];
  int x0j = -1;
#if VM_TINY
  int x0e0 = -1, x0e1 = -1;  // ids[lane], ids[lane + 32] (reused by routing: warps 0 / 1 hold routes 0..63)
  if constexpr (FIXED_M == 1) {
    if (warp < NW) {
      if (lane < 4) {
        const uint4* xs = reinterpret_cast<const uint4*>(p.x + warp * (64 * KPW) + 16 * lane);
#pragma unroll
        for (int k = 0; k < KPW; ++k) { xr[2 * k] = __ldg(xs + k * 8); xr[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
      }
      x0j = 0;
    }
  } else if (warp < NW && p.M <= JT) {  // generic multi-token routing
    const int E8 = p.M * 8, gq = lane >> 2, tq = lane & 3;
    const int e0v = lane < E8 ? __ldcg(p.ids + lane) - p.ls : -1, e1v = lane + 32 < E8 ? __ldcg(p.ids + lane + 32) - p.ls : -1;
    x0e0 = e0v; x0e1 = e1v;
    const bool l0 = e0v >= 0 && e0v < p.nl, l1 = e1v >= 0 && e1v < p.nl;
    const uint32_t m = __reduce_or_sync(0xffffffffu, (l0 ? 1u << e0v : 0u) | (l1 ? 1u << e1v : 0u));
    const int NA1 = __popc(m) * RBA;
    if (c < NA1) {  // this CTA's first unit is unit c of job 0
      const int jx = 0, ex = (int)__fns(m, 0, jx + 1);
      const uint32_t bm0 = __ballot_sync(0xffffffffu, l0 && e0v == ex), bm1 = __ballot_sync(0xffffffffu, l1 && e1v == ex);
      const int c0 = __popc(bm0), cnt = FIXED_M == 1 ? 1 : c0 + __popc(bm1);
      if (gq < cnt) {
        const int r = gq < c0 ? (int)__fns(bm0, 0, gq + 1) : 32 + (int)__fns(bm1, 0, gq - c0 + 1);
        const uint4* xs = reinterpret_cast<const uint4*>(p.x + (size_t)(r >> 3) * 4096 + warp * (64 * KPW) + 16 * tq);
#pragma unroll
        for (int k = 0; k < KPW; ++k) { xr[2 * k] = __ldg(xs + k * 8); xr[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < 2 * KPW; ++k) xr[k] = make_uint4(0u, 0u, 0u, 0u);
      }
      x0j = jx;
    }
  }
#endif
  // ---- routing (identical in every CTA): route r = t * 8 + s, warp r >> 5 counts its 32 routes per expert
  const int E = p.M * 8;
  constexpr int ROUTE_WARPS = FIXED_M > 0 ? (FIXED_M * 8 + 31) / 32 : NW;
  int er = -1, rkw = 0;
  unsigned peers = 0;
  if constexpr (FIXED_M != 1) {
  if (warp < ROUTE_WARPS) {
    const int r = tid;
#if VM_TINY
    if (r < E) {
      const int e = (p.M <= JT && warp < 2) ? (warp == 0 ? x0e0 : x0e1) : __ldcg(p.ids + r) - p.ls;
      er = (e >= 0 && e < p.nl) ? e : -1;
    }
#else
    if (r < E) { const int e = __ldcg(p.ids + r) - p.ls; er = (e >= 0 && e < p.nl) ? e : -1; }
#endif
    peers = __match_any_sync(0xffffffffu, er);
    rkw = __popc(peers & ((1u << lane) - 1u));
    S.wc[warp][lane] = 0;
    __syncwarp();
    if (er >= 0 && rkw == 0) S.wc[warp][er] = __popc(peers);
  }
  for (int li = c * NT + tid; li < p.M * 64; li += G * NT)  // x rows into L2 (128 B lines), read by every job's first unit
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  __syncthreads();
  if (warp == 0) {
    int wv[ROUTE_WARPS], cn = 0;
#pragma unroll
    for (int w = 0; w < ROUTE_WARPS; ++w) { wv[w] = S.wc[w][lane]; cn += wv[w]; }
    if constexpr (FIXED_M == 1) cn = cn > 0 ? 1 : 0;
    const int nj = (cn + JT - 1) / JT;
    int ic = cn, ij = nj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, ic, d), b = __shfl_up_sync(0xffffffffu, ij, d);
      if (lane >= d) { ic += a; ij += b; }
    }
    const int o = ic - cn, jb = ij - nj;
    S.off[lane] = o; S.jf[lane] = jb;
    int ob = o;
#pragma unroll
    for (int w = 0; w < ROUTE_WARPS; ++w) { S.wc[w][lane] = ob; ob += wv[w]; }  // per-warp row base
    for (int q = 0; q < nj; ++q) { S.jE[jb + q] = lane; S.jS[jb + q] = o + JT * q; S.jC[jb + q] = min(JT, cn - JT * q); }
    if (lane == 31) { S.nJ = ij; S.off[32] = ic; S.jf[32] = ij; }
  }
  }
  __syncthreads();
  const int nJ = S.nJ;
  const int NA = nJ * RBA, NB = nJ * RBB;
  const int a0 = (int)((long long)NA * c / G), a1 = (int)((long long)NA * (c + 1) / G);
  const int b0 = (int)((long long)NB * c / G), b1 = (int)((long long)NB * (c + 1) / G);
#if VM_TINY
  // every CTA works through every job in job order: job j's A units finish ~(j+1)/nJ into phase A, so the CTA's first B
  // units (job 0) never wait; job j's B units come after all earlier jobs' B units
  const int nA = c < NA ? (NA - 1 - c) / G + 1 : 0, NBC = c < NB ? (NB - 1 - c) / G + 1 : 0, nTot = nA + NBC;
  auto cle = [&](int x) -> int { return x > c ? (x - c - 1) / G + 1 : 0; };  // this CTA's units with list index < x
#define VA(q) (c + (q) * G)
#define VB(q) (c + ((q) - nA) * G)
#else
  const int nA = a1 - a0, NBC = b1 - b0, nTot = nA + NBC;
#define VA(q) (a0 + (q))
#define VB(q) (b0 + (q) - nA)
#endif
  auto issue_q = [&](unsigned char* dst, int q, uint64_t* bar) {  // codes + scales of one tile
    if (q < nA) { const int v = VA(q), j = v >> 9; const size_t t = (size_t)(p.lsb + S.jE[j]) * RBA + (v & 511); issue_t(dst, p.tm + 0, p.tm + 1, t, bar); return; }
    const int v = VB(q), j = v >> 8; const size_t t = (size_t)(p.lsb + S.jE[j]) * RBB + (v & 255); issue_t(dst, p.tm + 2, p.tm + 3, t, bar);
  };
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) S.ec[k] = 0u;
    for (int k = 0; k < (VM_TG ? 0 : MAXJ); ++k) S.rdy[k] = 0;  // TG never reads the shared doneA readiness
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (VM_TINY) for (int q = S.pre; q < NS && q < nTot; ++q) issue_q(ring + q * UB, q, S.full + q);
  }
  if constexpr (FIXED_M != 1) {
  if (warp < ROUTE_WARPS && er >= 0) {  // compact rows: expert order, route order within an expert (deterministic)
    const int row = S.wc[warp][er] + (FIXED_M == 1 ? 0 : rkw);
    S.pos[tid] = (short)row;
    if (FIXED_M != 1 || rkw == 0) S.ent[row] = (short)tid;
  } else if (warp < ROUTE_WARPS && tid < E) {
    S.pos[tid] = -1;
  }
  __syncthreads();
  }
  const int g = lane >> 2, qd = lane & 3;
  if (warp == NW) {  // ---- helper warp: unit epilogues in order, phase releases
#if VM_TINY
    {  // launch generation (only the helper's B epilogues use it before the end; its load latency hides behind phase A)
      int gq = 0;
      if (lane == 0) gq = __ldcg(p.ctr);
      gq = __shfl_sync(0xffffffffu, gq, 0);
      if (lane == 0) S.gen = gq;
      __syncwarp();
    }
#endif
    const int Nh = nTot - (VM_TINY ? min(2, NBC) : 0);  // tiny: the last units' epilogues run on compute warps
#pragma unroll 1
    for (int q = 0; q < Nh; ++q) {
      const bool PB = q >= nA;
      const int v = PB ? VB(q) : VA(q);
      const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
      const int bb = q % NRB;
      mb_wait(S.rf + bb, (uint32_t)((q / NRB) & 1));
      epi_unit<FIXED_M>(p, S, bb, PB, j, rb, lane, S.re + bb);
      if (!PB) {
#if VM_TINY
        if (q == nA - 1 || (VA(q + 1) >> 9) != j) {  // this CTA's last A unit of job j: release the job's units
          relfence();
          __syncwarp();
          if (lane == 0) atomicAdd(p.flags + FL_A + j, cle(min(NA, (j + 1) * RBA)) - cle(j * RBA));
        }
#endif
      }
    }
  } else {
  // ---- phases A and B over one unit sequence q (B's units prefill the ring during A's tail)
  int curj = x0j, curph = x0j >= 0 ? 0 : -1;  // X0: the first job's x is already in xr
  auto loadx = [&](bool pb, int jx, uint4 (&dst)[2 * KPW]) {  // tokens >= cnt are zeros
    const int cnt = FIXED_M == 1 ? 1 : S.jC[jx];
    if (g < cnt) {
      const int rr = S.jS[jx] + g;
      const __nv_bfloat16* row = pb ? p.inter + (size_t)rr * 4096 : p.x + (size_t)(S.ent[rr] >> 3) * 4096;
      const uint4* xs = reinterpret_cast<const uint4*>(row + warp * (64 * KPW) + 16 * qd);
      if (pb) {
#pragma unroll
        for (int k = 0; k < KPW; ++k) { dst[2 * k] = ldcg4(xs + k * 8); dst[2 * k + 1] = ldcg4(xs + k * 8 + 1); }
      } else {
#pragma unroll
        for (int k = 0; k < KPW; ++k) { dst[2 * k] = __ldg(xs + k * 8); dst[2 * k + 1] = __ldg(xs + k * 8 + 1); }
      }
    } else {
#pragma unroll
      for (int k = 0; k < 2 * KPW; ++k) dst[k] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
#if VM_TINY
  float lgs = 0.f, lw0 = 0.f, lw8 = 0.f;
  const int qwl = nTot - min(2, NBC);  // first unit whose epilogue stays on a compute warp
#endif
  const unsigned char* wsl = nullptr;
  auto body = [&](auto pbc, const int q) {  // one unit; phase compile-time
    constexpr bool PB = decltype(pbc)::value;
    const int v = PB ? VB(q) : VA(q);
    const int j = PB ? (v >> 8) : (v >> 9), rb = PB ? (v & 255) : (v & 511);
    if (j != curj || (int)PB != curph) {
      const int prevph = curph, prevj = curj;
      curj = j; curph = PB;
      if (VM_TINY && !PB && p.M == 1 && prevph == 0 && (FIXED_M == 1 || S.jC[j] == S.jC[prevj])) {
        // M == 1: a job's phase-A x rows are all token 0's row, so a job with the same row count has the same xr: no reload
      } else
      {
      if (PB && !VM_TG) {
        if (lane == 0) {
          int r_;
          asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];" : "=r"(r_) : "r"(su32(&S.rdy[j])) : "memory");
          if (!r_) {
            while (ld_acq(p.flags + FL_A + j) < RBA) { __nanosleep(64); }
            asm volatile("st.release.cta.shared::cta.b32 [%0], %1;" :: "r"(su32(&S.rdy[j])), "r"(1) : "memory");
          }
        }
        __syncwarp();
      }
#if VM_TG
      if (PB) {  // the x slice is ready when no half is the sentinel: reload only the words that still hold it
        const int cntx = FIXED_M == 1 ? 1 : S.jC[j];
        loadx(true, j, xr);
        if (g < cntx) {
          const uint4* xs0 = reinterpret_cast<const uint4*>(p.inter + (size_t)(S.jS[j] + g) * 4096 + warp * (64 * KPW) + 16 * qd);
          for (;;) {
            uint32_t bm = 0u;
#pragma unroll
            for (int k = 0; k < 2 * KPW; ++k) bm |= (tgbad4(xr[k]) != 0u) ? (1u << k) : 0u;
            if (!bm) break;
            __nanosleep(32);
#pragma unroll
            for (int k = 0; k < 2 * KPW; ++k) if ((bm >> k) & 1u) xr[k] = ldcg4(xs0 + (k >> 1) * 8 + (k & 1));
          }
        }
        __syncwarp();
      } else
#endif
      loadx(PB, j, xr);
#if !VM_TINY
      if (q == 0 && tid == 0) {  // deferred ring fill: after this warp's x loads are in the memory queue
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (int k = S.pre; k < NS && k < nTot; ++k) issue_q(ring + k * UB, k, S.full + k);
      }
#endif
      }
    }
#if VM_TINY
    if (warp < 2 && PB && q == nTot - 1 - warp) {  // this warp's own last-unit epilogue: constants now
      const int n0l = rb * 16 + g;
      lgs = __ldg(p.gsB + p.lsb + S.jE[j]);
      lw0 = __bfloat162float(p.pnw[n0l]); lw8 = __bfloat162float(p.pnw[n0l + 8]);
    }
#endif
    const int sl = q % NS;
    mb_wait(S.full + sl, (uint32_t)((q / NS) & 1));
    wsl = ring + sl * UB;
    float o8[8];
    unit_mma(wsl, warp, lane, xr, o8);
    const int bq = q % NRB;
    if (!VM_TINY || q >= NRB) mb_wait(S.re + bq, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has read this buffer's previous unit (a fresh barrier passes at once)
    *reinterpret_cast<float4*>(&S.red[bq][warp][lane][0]) = make_float4(o8[0], o8[1], o8[2], o8[3]);
#if VM_TINY
    {
      const int iw = 3;  // issuing warp of this unit
      bool sy = warp == iw;
      sy = sy || (q >= qwl && warp < 2);  // the epilogue warps read every warp's partials of their unit
      if (sy) asm volatile("barrier.sync %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
      else asm volatile("barrier.arrive %0, %1;" :: "r"(1 + sl), "n"(NT) : "memory");
      if (warp == iw && lane == 0) {
        if (q + NS < nTot) {
          issue_q(ring + sl * UB, q + NS, S.full + sl);
        }
        if (q < qwl)
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");
      }
    }
#else
    asm volatile("bar.sync 1, %0;" :: "n"(NT) : "memory");  // slot sl consumed by every compute warp; partials written
    if (tid == 1 * 32) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(S.rf + bq)) : "memory");  // helper first, then the refill
      if (q + NS < nTot) {
        issue_q(ring + sl * UB, q + NS, S.full + sl);  // (slot only read by LDS: WAR ordered by bar.sync)
      }
    }
#endif
  };
#pragma unroll 1
  for (int q = 0; q < nA; ++q) body(std::false_type{}, q);
#pragma unroll 1
  for (int q = nA; q < nTot; ++q) body(std::true_type{}, q);
#if VM_TINY
  if (warp < 2 && warp < NBC) {  // the CTA's last B units: epilogues here, not behind the helper's queue
    const int q = nTot - 1 - warp, v = VB(q);
    epi_unit<FIXED_M>(p, S, q % NRB, true, v >> 8, v & 255, lane, nullptr, true, lgs, lw0, lw8);
  }
#endif
  }  // compute warps
  constexpr int FSEG = 4096 / (NT * 4);  // column segments per token (thread = 4 columns)
  // the CTA's first finalize item's routing positions and route weights are inputs: load them now
  const bool hasp = c < p.M * FSEG;
  const int tkp = hasp ? c / FSEG : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = qvp[s] >= 0 ? __ldg(p.tw + tkp * 8 + s) : 0.f;
  }
  __syncthreads();
  // ---- column finalize: item = (token, NT*4 columns), every CTA; ss[row]: tiny build from the B epilogues' atomics
#if VM_TINY
  if (tid == 0) {  // grid barrier: every CTA's B epilogues (helper + compute warps, ordered by the CTA sync above) are stored
    int* bc = p.ctr + 1 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == G - 1) atomicAdd(p.ctr, 1);  // next generation (no CTA of this launch reads p.ctr again)
    while (ld_acq(bc) < G) { }
  }
  __syncthreads();
  if (c == 0) {  // phase A / B are over everywhere: nobody reads doneA again in this launch; next launch's bc / ss copy
    for (int i = tid; i < 64; i += NTL) p.flags[FL_A + i] = 0;
    const int gn = (S.gen + 1) & 1;
    if (tid == 0) p.ctr[1 + gn] = 0;
    for (int i = tid; i < MAXR; i += NTL) p.ctr[4 + gn * MAXR + i] = 0;
  }
  const float* ssv = reinterpret_cast<const float*>(p.ctr + 4 + (S.gen & 1) * MAXR);
#endif
#pragma unroll
  for (int it = c; it < p.M * FSEG; it += G) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + (tid & (NT - 1)) * 4;
    int qv[8];
    float wv[8];
    if (it == c) {
#pragma unroll
      for (int s = 0; s < 8; ++s) { qv[s] = qvp[s]; wv[s] = wvp[s]; }
    } else
    {
#pragma unroll
      for (int s = 0; s < 8; ++s) { qv[s] = S.pos[tk * 8 + s]; wv[s] = qv[s] >= 0 ? __ldg(p.tw + tk * 8 + s) : 0.f; }
    }
    float sv[8];
    float4 yv[8];
#if VM_TINY
#pragma unroll
    for (int s = 0; s < 8; ++s) {  // all loads first
      sv[s] = qv[s] >= 0 ? __ldcg(ssv + qv[s]) : 0.f;
      yv[s] = qv[s] >= 0 ? ldcgf4(p.y + (size_t)qv[s] * 4096 + col) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#else
    // one wait: every compute thread loads its y words and (warp w = route w of token tk) its RBB / 32 of the route's unit
    // partials (this segment's copy), then re-polls only the words still holding the sentinel; fixed-order sum; re-poison
    if (warp < 8) {
      const int rw = S.pos[tk * 8 + warp];
      float* pp = reinterpret_cast<float*>(p.ctr) + ((size_t)((it % FSEG) * MAXR + (rw >= 0 ? rw : 0)) * RBB + lane);
      float v[RBB / 32];
#pragma unroll
      for (int s = 0; s < 8; ++s) yv[s] = qv[s] >= 0 ? ldcgf4(p.y + (size_t)qv[s] * 4096 + col) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < RBB / 32; ++i) v[i] = rw >= 0 ? __ldcg(pp + 32 * i) : 0.f;
      for (;;) {
        uint32_t bv = 0u, by = 0u;
#pragma unroll
        for (int i = 0; i < RBB / 32; ++i) bv |= (__float_as_uint(v[i]) == 0xFFFFFFFFu) ? (1u << i) : 0u;
#pragma unroll
        for (int s = 0; s < 8; ++s)
          by |= ((__float_as_uint(yv[s].x) == 0xFFFFFFFFu) | (__float_as_uint(yv[s].y) == 0xFFFFFFFFu) |
                 (__float_as_uint(yv[s].z) == 0xFFFFFFFFu) | (__float_as_uint(yv[s].w) == 0xFFFFFFFFu)) ? (1u << s) : 0u;
        if (!__any_sync(0xffffffffu, (bv | by) != 0u)) break;
#pragma unroll
        for (int i = 0; i < RBB / 32; ++i) if ((bv >> i) & 1u) v[i] = __ldcg(pp + 32 * i);
#pragma unroll
        for (int s = 0; s < 8; ++s) if ((by >> s) & 1u) yv[s] = ldcgf4(p.y + (size_t)qv[s] * 4096 + col);
      }
      float sacc = 0.f;
      if (rw >= 0) {
#pragma unroll
        for (int i = 0; i < RBB / 32; ++i) { sacc += v[i]; pp[32 * i] = __uint_as_float(0xFFFFFFFFu); }
      }
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, d);
      if (lane == 0) S.fr[0][warp] = sacc;
#pragma unroll
      for (int s = 0; s < 8; ++s)  // y words: each read by this item only
        if (qv[s] >= 0) *reinterpret_cast<uint4*>(p.y + (size_t)qv[s] * 4096 + col) = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    } else {
#pragma unroll
      for (int s = 0; s < 8; ++s) yv[s] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < 8; ++s) sv[s] = qv[s] >= 0 ? S.fr[0][s] : 0.f;
#endif
#if VM_TG
    if (tid < NT) {  // every B unit of these routes' jobs is done: re-poison the inter rows for the next call
#pragma unroll
      for (int s = 0; s < 8; ++s)
        if (qv[s] >= 0) *reinterpret_cast<uint2*>(p.inter + (size_t)qv[s] * 4096 + col) = make_uint2(0xFFFFFFFFu, 0xFFFFFFFFu);
    }
#endif
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qv[s] >= 0) {
        const float r = wv[s] * rsqrtf(sv[s] * (1.f / 4096.f) + p.eps);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    if (tid < NT) {
      __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
      uint2 o;
      o.x = *reinterpret_cast<uint32_t*>(&o0);
      o.y = *reinterpret_cast<uint32_t*>(&o1);
      *reinterpret_cast<uint2*>(p.out + (size_t)tk * 4096 + col) = o;
    }
    if (!VM_TINY && it + G < p.M * FSEG) __syncthreads();  // S.fr reuse by this CTA's next item
  }
}
}  // namespace vm

static size_t vm_smem() { return ((sizeof(vm::Sm) + 127) / 128) * 128 + (size_t)vm::NS * vm::UB; }

typedef CUresult (*sb4_encode_fn_t)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                    const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// TMA maps over the stage-major bank: dim0 = one slice (256 x int64 = 2 KB codes, or 256 B scales), dim1 = tile within the
// unit (16), dim2 = global stage index (E x RT); box {256, 1, 16} = one tile's 16 stages in K order
torch::Tensor vm_maps(torch::Tensor cA, torch::Tensor sA, torch::Tensor cB, torch::Tensor sB) {
  static sb4_encode_fn_t fn = nullptr;
  if (!fn) {
    void* q = nullptr; cudaDriverEntryPointQueryResult r;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &q, cudaEnableDefault, &r);
    TORCH_CHECK(q != nullptr, "cuTensorMapEncodeTiled unavailable");
    fn = (sb4_encode_fn_t)q;
  }
  CUtensorMap m[4];
  torch::Tensor src[4] = {cA, sA, cB, sB};
  for (int i = 0; i < 4; ++i) {
    const bool sc = i & 1;
    const int64_t bytes = src[i].numel() * src[i].element_size(), slice = sc ? 256 : 2048;
    cuuint64_t gdim[3] = {256ull, 16ull, (cuuint64_t)(bytes / slice / 16)};
    cuuint64_t gstr[2] = {(cuuint64_t)slice, (cuuint64_t)slice * 16};
    cuuint32_t box[3] = {256u, 1u, 16u};
    cuuint32_t estr[3] = {1u, 1u, 1u};
    CUresult r = fn(&m[i], sc ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_INT64, 3, src[i].data_ptr(), gdim, gstr, box,
                    estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  }
  auto out = torch::empty({4 * (int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8).device(cA.device()));
  cudaMemcpy(out.data_ptr(), m, sizeof(m), cudaMemcpyHostToDevice);
  return out;
}

void vm_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor sA, torch::Tensor sB, torch::Tensor tm, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor pnw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor tw, torch::Tensor inter, torch::Tensor y, torch::Tensor out, torch::Tensor flags,
            torch::Tensor ctr, int64_t ls, int64_t lsb, int64_t nl, double eps, int64_t grid) {
  vm::P p;
  p.wA = (const unsigned char*)wA.data_ptr(); p.wB = (const unsigned char*)wB.data_ptr();
  p.sA = (const unsigned char*)sA.data_ptr(); p.sB = (const unsigned char*)sB.data_ptr();
  p.tm = (const CUtensorMap*)tm.data_ptr();
  p.gsA = gsA.data_ptr<float>(); p.gsB = gsB.data_ptr<float>(); p.pnw = (const __nv_bfloat16*)pnw.data_ptr();
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = tw.data_ptr<float>();
  p.inter = (__nv_bfloat16*)inter.data_ptr(); p.y = y.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.flags = flags.data_ptr<int>();
  p.ctr = ctr.data_ptr<int>();
  p.M = (int)x.size(0); p.zero = 0; p.ls = (int)ls; p.lsb = (int)lsb; p.nl = (int)nl; p.eps = (float)eps;
  static bool attr = false;
  const size_t sm = vm_smem();
  if (!attr) {
    cudaFuncSetAttribute(vm::vm_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaFuncSetAttribute(vm::vm_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if !VM_TINY
    cudaFuncSetAttribute(vm::vm_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (p.M == 1 && grid == 132) vm::vm_kernel<1><<<(int)grid, vm::NTL, sm, st>>>(p);
#if !VM_TINY
  else if (p.M == 8 && grid == 132) vm::vm_kernel<8><<<(int)grid, vm::NTL, sm, st>>>(p);
#endif
  else vm::vm_kernel<0><<<(int)grid, vm::NTL, sm, st>>>(p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  PY_DEF(vm_run);
  PY_DEF(vm_maps);
}
"""
_VM_MAXM = 15  # largest M on the persistent path (kernel supports <= 32)
_VM_TMAXM = 4   # M <= _VM_TMAXM runs the VM_TINY build
_vm_exts = {}


def _vm_get_ext(tiny=None):
    if tiny is None:  # prepare(): build every module used at run time
        import threading
        th = threading.Thread(target=_vm_get_ext, args=(True,))
        th.start()
        r = _vm_get_ext(False)
        th.join()
        assert True in _vm_exts
        return r
    if tiny not in _vm_exts:
        _vm_exts[tiny] = load_inline(
            name="muse_moe_vm_tiny" if tiny else "muse_moe_vm",
            cpp_sources="", cuda_sources=_VM_SRC,
            extra_cuda_cflags=_CFLAGS + ["-DVM_TINY=%d" % int(tiny)], extra_include_paths=[_DIR], verbose=False)
    return _vm_exts[tiny]


def _forward_vm(data, state, x, ids, tw, M, ls, nl):
    ext = _vm_get_ext(M <= _VM_TMAXM)
    dev = x.device
    nr = M * TOP_K
    big = M > _VM_TMAXM
    inter = state["vm_inter"][:nr] if big else torch.empty((nr, I), dtype=torch.bfloat16, device=dev)
    y = state["vm_y"][:nr] if big else torch.empty((nr, H), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ext.vm_run(state["cA"], state["cB"], state["tA"], state["tB"], state["vm_tm"], state["gs13"], state["gs2"], state["pnw"], x, ids, tw, inter, y, out,
               state["vm_flags"], state["vm_ssp"] if big else state["vm_ctr"], ls, state.get("bank_base", ls), nl, POST_NORM_EPS, state["vm_grid"])
    return out


_VM_INTER = {}


def _vm_inter_buf(dev):
    """The main vm build's sentinel buffers, one set per device shared by every layer (vm calls are stream-ordered): A -> B
    hand-off rows (bf16), y rows (fp32) and 4 x 256 x 256 ss partials (fp32); every word is all-ones at entry and exit of
    each call (each call re-poisons what it wrote); they never carry data between calls."""
    if dev not in _VM_INTER:  # 256 route rows (M <= 32): 2 + 4 + 1 MB
        _VM_INTER[dev] = [torch.full((n,), -1, dtype=torch.int32, device=dev) for n in (256 * I // 2, 256 * H, 4 * 256 * 256)]
    return _VM_INTER[dev]


def prepare(weights):
    dev = weights["w13"].device
    if not (_scales_norm_ok(weights["w13_sf"]) and _scales_norm_ok(weights["w2_sf"])):
        raise RuntimeError("moe_layer: normalized-scale paths unavailable for this layer (zero/NaN block scales)")
    _check_norm_table()
    import threading
    _vm_thr = threading.Thread(target=_vm_get_ext)
    _vm_thr.start()
    _vb_thr = [threading.Thread(target=_vb_get_ext, args=(b,)) for b in range(3)]
    for t in _vb_thr:
        t.start()
    w13p, s13p, w2p, s2p = [], [], [], []
    for e in range(weights["w13"].shape[0]):
        w13 = _fold_sign(weights["w13"][e], weights["w13_sf"][e])
        w2 = _fold_sign(weights["w2"][e], weights["w2_sf"][e])
        w13p.append(_repack_codes(w13, True))
        s13p.append(_repack_scales(weights["w13_sf"][e], True))
        w2p.append(_repack_codes(w2, False))
        s2p.append(_repack_scales(weights["w2_sf"][e], False))
    st = {
        "w13": torch.stack(w13p).contiguous(), "s13": torch.stack(s13p).contiguous(),
        "w2": torch.stack(w2p).contiguous(), "s2": torch.stack(s2p).contiguous(),
        "gs13": weights["w13_gs"].float().contiguous(),
        "gs2": weights["w2_gs"].float().contiguous(),
        "pnw": (weights["post_norm_gain"] if "post_norm_gain" in weights else (1.0 + weights["post_norm_w"].float()).to(torch.bfloat16)).contiguous(),
    }
    del w13p, s13p, w2p, s2p
    _vm_thr.join()
    st["vmA"] = True  # vm reads the stage-major bank by TMA
    # self-cleaning scratch: doneA[64] | doneB[64] | exit counter | ss[256] (fp32 bits); all zero at every call's entry
    # and exit (the last CTA to exit re-zeroes them), never carries data between calls.
    st["vm_flags"] = torch.zeros(512, dtype=torch.int32, device=dev)
    st["vm_ctr"] = torch.zeros(4 + 2 * 256, dtype=torch.int32, device=dev)  # gen | bc[2] | ss[2][256] (persistent, no outputs)
    st["vm_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["vm_inter"], st["vm_y"], st["vm_ssp"] = _vm_inter_buf(dev)
    st["vm_inter"] = st["vm_inter"].view(torch.bfloat16).view(256, I)
    st["vm_y"] = st["vm_y"].view(torch.float32).view(256, H)
    for t in _vb_thr:
        t.join()
    st["vbA"] = True  # vb reads the stage-major bank
    # self-cleaning scratch: per-job x-ready / per-(job, K-stage) A-done / per-job B-done counters, per-(unit, WG) split-unit
    # counters and the exit counter; all zero at every call's entry and exit (the last CTA to exit zeroes the per-job ones,
    # each split unit's finisher resets its own), never carries data.
    st["vb_flags"] = torch.zeros(81920, dtype=torch.int32, device=dev)
    st["vb_grid"] = torch.cuda.get_device_properties(dev).multi_processor_count
    def _stg(c, sc):  # base [E, RT, ...] -> stage-major [E, RT/16, 16 st, 16 t, slice]
        E, RT = c.shape[0], c.shape[1]
        cc = c.reshape(E, RT // 16, 16, 16, 2048 // 4).permute(0, 1, 3, 2, 4).contiguous()
        ss = sc.reshape(E, RT // 16, 16, 16, 256).permute(0, 1, 3, 2, 4).contiguous()
        return cc, ss
    st['cA'], st['tA'] = _stg(st['w13'], st['s13'])
    st['cB'], st['tB'] = _stg(st['w2'], st['s2'])
    st['vm_tm'] = _vm_get_ext().vm_maps(st['cA'], st['tA'], st['cB'], st['tB'])
    st['w13'], st['s13'], st['w2'], st['s2'] = st['cA'], st['tA'], st['cB'], st['tB']  # one bank for every path
    torch.cuda.synchronize()
    return st


def forward(data, state):
    cfg = data["config"]
    ls, nl = int(cfg["local_start"]), int(cfg["local_count"])
    assert 0 <= ls and 1 <= nl <= 256 and state.get("bank_base", ls) + nl <= state["gs13"].shape[0]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert M < 65536  # token-tile start is packed in 16 bits
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    if "vbA" in state and _VB_MINM <= M <= _VB_MAXM and nl <= 32:
        return _forward_vb(data, state, x, ids, tw, M, ls, nl)
    if "vmA" in state and M <= _VM_MAXM and nl <= 32:
        return _forward_vm(data, state, x, ids, tw, M, ls, nl)
    # vm (M <= _VM_MAXM) and vb (_VB_MINM.._VB_MAXM) cover every M <= _VB_MAXM at <= 32 local experts; a larger M (only when
    # moe_layer's prefill kernel does not cover the layer) runs on _VB_MAXM-token slices: tokens are independent
    assert "vbA" in state and nl <= 32 and _VM_MAXM + 1 >= _VB_MINM, "moe_layer: no kernel for M=%d, nl=%d" % (M, nl)
    return torch.cat([forward(dict(data, hidden_states=x[i:i + _VB_MAXM], topk_ids=ids[i:i + _VB_MAXM],
                                   topk_weights=tw[i:i + _VB_MAXM]), state) for i in range(0, M, _VB_MAXM)])
