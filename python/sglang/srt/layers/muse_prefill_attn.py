"""Muse Spark prefill (EXTEND) attention on FA3's FP8 KV cache (page 1, TP8 rank: 16 q heads, 2 KV heads, d 64): a warp-specialized wgmma kernel with FA3's numerics, split count and fixed-order merge. Port of ZhimaoL's fmha7 as carried in keell0renz's muse_prefill_layer.py (Apache-2.0)."""

import logging
import math
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)
ENABLED = envs.SGLANG_OPT_MUSE_PREFILL_LOOP_ATTN.get()
_used = False


def _wgmma(name, shape, nd):
    d = ", ".join(f'"+f"(d[{i}])' for i in range(nd)) + "".join(f', "+r"(a[{i}])' for i in range(4))
    ab = "{%s}, %%%d" % (", ".join(f"%{nd + i}" for i in range(4)), nd + 4)
    regs = ", ".join(f"%{i}" for i in range(nd))
    return (f"template <int ACC> DINL void {name}(float* d, unsigned* a, unsigned long long db) {{\n"
            f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nd + 5}, 0;\\n"\n'
            f'"wgmma.mma_async.sync.aligned.{shape}.f32.e4m3.e4m3 {{{regs}}}, {ab}, p, 1, 1;\\n}}\\n"\n' f': {d} : "l"(db), "n"(ACC));\n}}\n')


_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#define DINL __device__ __forceinline__
#define M_INIT (-30000.0f)
namespace okc {
constexpr int SB = 128 * 128, SBS = SB + 1024, NST = 8, SMEM = NST * SBS + 128;
constexpr float EOFF = 8.0f;
#define LCP_SS(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define LCP_SL(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
DINL void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }
DINL void mbar_init(unsigned bar, unsigned count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DINL void mbar_arrive(unsigned bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory"); }
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(unsigned sd, const void* gsrc, unsigned bytes, unsigned bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void mbar_wait_sleep(unsigned bar, unsigned phase) {
asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase), "r"(0x989680) : "memory");
}
DINL unsigned mbar_test(unsigned bar, unsigned phase) {
unsigned r;
asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
return r;
}
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+r"(b[i]));
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
for (int i = 0; i < N; i++) asm volatile("" : "+f"(b[i]));
}
DINL unsigned long long desc_lo(unsigned lo) { return (unsigned long long)lo | (8ull << 32); }
DINL unsigned long long desc_lo_s(unsigned lo) { return (unsigned long long)lo | (64ull << 32); }
DINL int pi_lane(int lam) { return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16); }
//WGMMA
DINL unsigned p2(const float (&s)[64], int j, int r) {
unsigned short v;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(v) : "f"(s[4 * j + 2 * r + 1]), "f"(s[4 * j + 2 * r]));
return v;
}
DINL void cvt_p(const float (&s)[64], unsigned (&pk)[16]) {
#pragma unroll
for (int js = 0; js < 4; js++) {
pk[4 * js] = p2(s, 4 * js, 0) | (p2(s, 4 * js + 1, 0) << 16);
pk[4 * js + 1] = p2(s, 4 * js, 1) | (p2(s, 4 * js + 1, 1) << 16);
pk[4 * js + 2] = p2(s, 4 * js + 2, 0) | (p2(s, 4 * js + 3, 0) << 16);
pk[4 * js + 3] = p2(s, 4 * js + 2, 1) | (p2(s, 4 * js + 3, 1) << 16);
}
}
template <int LO, int HI> DINL void mask_edge(float (&s)[64], int dl, int dh) {
#pragma unroll
for (int j = 0; j < 16; j++)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int c = 8 * j + (i & 1) - (i >> 1);
if ((LO && c < dl) || (HI && c > dh)) s[4 * j + i] = -INFINITY;
}
}
template <int WIN>
DINL int softmax(float (&s)[64], float (&m)[2], float (&l)[2], float (&al)[2], float (&nm)[2], float qk2f, int diag, int j0,
int lim, int t, int lowm, int lo0) {
if constexpr (WIN) {
const int dl = lo0 - j0 - 2 * t, dh = lim - j0 - 2 * t;
if (lowm && diag) mask_edge<1, 1>(s, dl, dh);
else if (lowm) mask_edge<1, 0>(s, dl, dh);
else if (diag) mask_edge<0, 1>(s, dl, dh);
} else if (diag) {
#pragma unroll
for (int j = 0; j < 16; j++)
#pragma unroll
for (int i = 0; i < 4; i++)
if (j0 + 8 * j + 2 * t + (i & 1) > lim + (i >> 1)) s[4 * j + i] = -INFINITY;
}
float a[8], c[8];
#pragma unroll
for (int j = 0; j < 8; j++) {
a[j] = fmaxf(fmaxf(s[8 * j], s[8 * j + 1]), fmaxf(s[8 * j + 4], s[8 * j + 5]));
c[j] = fmaxf(fmaxf(s[8 * j + 2], s[8 * j + 3]), fmaxf(s[8 * j + 6], s[8 * j + 7]));
}
#pragma unroll
for (int st = 4; st > 0; st >>= 1)
#pragma unroll
for (int j = 0; j < 8; j++) if (j < st) { a[j] = fmaxf(a[j], a[j + st]); c[j] = fmaxf(c[j], c[j + st]); }
al[0] = 1.0f; al[1] = 1.0f;
const int resc = !__all_sync(0xFFFFFFFFu, (a[0] * qk2f <= m[0]) & (c[0] * qk2f <= m[1]));
if (resc) {
float r0 = a[0], r1 = c[0];
r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
const float mn0 = fmaxf(m[0], r0 * qk2f), mn1 = fmaxf(m[1], r1 * qk2f);
al[0] = exp2f(m[0] - mn0);
al[1] = exp2f(m[1] - mn1);
m[0] = mn0; m[1] = mn1;
nm[0] = EOFF - mn0; nm[1] = EOFF - mn1;
}
float ls[2] = {0.f, 0.f};
#pragma unroll
for (int j = 0; j < 16; j++)
#pragma unroll
for (int r = 0; r < 2; r++) {
float& x = s[4 * j + 2 * r];
float& y = s[4 * j + 2 * r + 1];
x = exp2f(fmaf(x, qk2f, nm[r]));
y = exp2f(fmaf(y, qk2f, nm[r]));
ls[r] += x + y;
}
l[0] = fmaf(l[0], al[0], ls[0]);
l[1] = fmaf(l[1], al[1], ls[1]);
return resc;
}
DINL void issue_qk(float (&s)[64], unsigned (&qf)[8], unsigned dlo) {
wgmma_fence();
wgmma_qk<0>(s, qf, desc_lo(dlo));
wgmma_qk<1>(s, qf + 4, desc_lo(dlo + 256));
wgmma_commit();
}
DINL void issue_pv(float (&acc)[32], unsigned (&pk)[16], unsigned dlo) {
fence_fbank(acc);
fence_ubank(pk);
wgmma_fence();
#pragma unroll
for (int js = 0; js < 4; js++) wgmma_pv<1>(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
wgmma_commit();
}
template <int WIN>
DINL void block7(int kt, unsigned (&pk)[16], float (&acc)[32], float (&l)[2], float (&m)[2], float (&nm)[2], unsigned (&qf)[8],
unsigned mb, unsigned dqk, unsigned dpv, int klast, int dgt, int lim, int t, int win, float qk2f, unsigned& rdy) {
float s[64], al[2];
const unsigned sl = (unsigned)kt & (NST - 1), slp = (unsigned)(kt - 1) & (NST - 1);
if (!rdy) mbar_wait(mb + sl * 8, ((unsigned)kt / NST) & 1);
issue_qk(s, qf, dqk + LCP_SL(sl));
issue_pv(acc, pk, dpv + LCP_SL(slp));
rdy = mbar_test(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8, ((unsigned)(kt + 1) / NST) & 1);
wgmma_wait<1>();
fence_fbank(s);
const int j0 = (klast - kt) << 7;
const int resc = softmax<WIN>(s, m, l, al, nm, qk2f, j0 + 127 > dgt, j0, lim, t, WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
wgmma_wait<0>();
fence_fbank(acc);
fence_ubank(pk);
mbar_arrive(mb + NST * 8 + slp * 8);
if (resc)
#pragma unroll
for (int j = 0; j < 8; j++) {
acc[4 * j] *= al[0]; acc[4 * j + 1] *= al[0];
acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
}
cvt_p(s, pk);
fence_ubank(pk);
}
DINL void load_q(unsigned (&qf)[8], const unsigned char* __restrict__ q, int q0, int tok0, int L, int kvh, int h, int t) {
#pragma unroll
for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
const int tok = tok0 + rr;
const unsigned char* qp = q + ((size_t)(q0 + tok) * 16 + kvh * 8 + h) * 64 + sl2 * 32 + 4 * t;
qf[4 * sl2 + rr] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
}
}
struct Job { int kvh, qs, kb0, kb1, half, z, e; };
template <int QB> DINL Job job_of(int u, int J, int tailE, int ctx, int L, int capblks, int win) {
Job j;
const int job = u < J ? u : u - tailE;
j.half = job >= J - tailE; j.z = u >= J; j.e = job - (J - tailE);
j.kvh = job & 1; j.qs = ((J >> 1) - 1 - (job >> 1)) * QB;
const int NTF = min(capblks, (min(ctx + j.qs + QB, ctx + L) + 127) >> 7), KLO = max(0, ctx + j.qs - (win - 1)) >> 7;
const int per = j.half ? (NTF - KLO + 1) >> 1 : NTF - KLO;
j.kb0 = min(KLO + j.z * per, NTF); j.kb1 = min(j.kb0 + per, NTF);
return j;
}
template <int QB> DINL Job next_job(int& u, int U, int J, int tailE, int ctx, int L, int capblks, int win) {
Job j = job_of<QB>(u < U ? u : 0, J, tailE, ctx, L, capblks, win);
while (u < U && j.qs >= L) { u += gridDim.x; if (u < U) j = job_of<QB>(u, J, tailE, ctx, L, capblks, win); }
return j;
}
template <int NC>
__global__ void __launch_bounds__(128 * (NC + 1), 1) fmha7p(const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
__nv_bfloat16* __restrict__ out, float* __restrict__ po, float2* __restrict__ pml, const int* __restrict__ lens,
const int* __restrict__ cuq, float qk2f, int capblks, int win, int U, int tailE) {
constexpr int QB = 8 * NC;
const int tid = threadIdx.x;
const int J = U - tailE, q0 = cuq[0], L = cuq[1] - q0, ctx = lens[0] - L;
extern __shared__ __align__(1024) char smem[];
const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem), mb = sbase + NST * SBS;
if (tid < NST) { mbar_init(mb + tid * 8, 1); mbar_init(mb + NST * 8 + tid * 8, 128 * NC); }
__syncthreads();
const int wg = tid >> 7;
if (wg == 0) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
if (tid == 0) {
int g = 0;
for (int u = blockIdx.x; u < U; u += gridDim.x) {
const Job jb = job_of<QB>(u, J, tailE, ctx, L, capblks, win);
if (jb.qs >= L) continue;
const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)jb.kvh * capblks + jb.kb0) * SB;
const int NT = jb.kb1 - jb.kb0;
for (int kt = 0; kt < NT; kt++, g++) {
const int ps = g % NST, pr = g / NST;
if (pr > 0) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
mbar_expect_tx(mb + ps * 8, SB);
bulk_g2s(sbase + LCP_SS(ps), src + (size_t)(NT - 1 - kt) * SB, SB, mb + ps * 8);
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0), wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
const int lane = tid & 31, t = lane & 3, h = lane >> 2;
const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16), dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);
int u = blockIdx.x, g = 0;
unsigned qf[8];
{
const Job j1 = next_job<QB>(u, U, J, tailE, ctx, L, capblks, win);
if (u < U) load_q(qf, q, q0, j1.qs + 8 * cw + 2 * wiw, L, j1.kvh, h, t);
}
while (u < U) {
const Job jb = job_of<QB>(u, J, tailE, ctx, L, capblks, win);
const int kvh = jb.kvh, qs = jb.qs, NT = jb.kb1 - jb.kb0, tok0 = qs + 8 * cw + 2 * wiw;
float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, nm[2] = {EOFF - M_INIT, EOFF - M_INIT}, al[2];
float acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
unsigned pk[16];
const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0), dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
unsigned rdy = 0;
int un = u + gridDim.x;
if (NT > 0) {
{
float s[64];
const unsigned sl0 = (unsigned)g & (NST - 1);
mbar_wait(mb + sl0 * 8, ((unsigned)g / NST) & 1);
issue_qk(s, qf, dqk + LCP_SL(sl0));
wgmma_wait<0>();
fence_fbank(s);
const int j0 = (jb.kb1 - 1) << 7;
softmax<1>(s, m, l, al, nm, qk2f, j0 + 127 > dgt, j0, lim, t, j0 < dgt + 7 - (win - 1), lim - (win - 1));
cvt_p(s, pk);
}
for (int kt = g + 1; kt < g + NT; kt++)
block7<1>(kt, pk, acc, l, m, nm, qf, mb, dqk, dpv, jb.kb1 - 1 + g, dgt, lim, t, win, qk2f, rdy);
const unsigned sll = (unsigned)(g + NT - 1) & (NST - 1);
issue_pv(acc, pk, dpv + LCP_SL(sll));
const Job jn = next_job<QB>(un, U, J, tailE, ctx, L, capblks, win);
if (un < U) load_q(qf, q, q0, jn.qs + 8 * cw + 2 * wiw, L, jn.kvh, h, t);
wgmma_wait<0>();
fence_fbank(acc);
mbar_arrive(mb + NST * 8 + sll * 8);
g += NT;
} else {
const Job jn = next_job<QB>(un, U, J, tailE, ctx, L, capblks, win);
if (un < U) load_q(qf, q, q0, jn.qs + 8 * cw + 2 * wiw, L, jn.kvh, h, t);
}
const Job je = job_of<QB>(u, J, tailE, ctx, L, capblks, win);
#pragma unroll
for (int r = 0; r < 2; r++) { l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1); l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2); }
const float inv0 = 1.f / fmaxf(l[0], 1e-37f), inv1 = 1.f / fmaxf(l[1], 1e-37f);
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
const int tok = tok0 + rr;
if (tok >= L) continue;
const float inv = rr ? inv1 : inv0;
if (!je.half) {
__nv_bfloat16* op = out + ((size_t)(q0 + tok) * 16 + je.kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
for (int j = 0; j < 8; j++) {
__nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
*reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
}
} else {
const size_t row = ((size_t)(je.z * tailE + je.e) * QB + tok - je.qs) * 8 + h;
float* op = po + row * 64 + 2 * t;
#pragma unroll
for (int j = 0; j < 8; j++) *reinterpret_cast<float2*>(op + 8 * j) = make_float2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
}
}
u = un;
}
}
template <int WIN, int SPLIT, int NC, int TAIL>
__global__ void __launch_bounds__(128 * (NC + 1), 1) fmha7(const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
__nv_bfloat16* __restrict__ out, float* __restrict__ po, float2* __restrict__ pml, const int* __restrict__ lens,
const int* __restrict__ cuq, float qk2f, int T, int capblks, int win, int tailE) {
constexpr int QB = 8 * NC;
const int tid = threadIdx.x;
const int J = (int)gridDim.x - tailE, job = TAIL ? ((int)blockIdx.x < J ? (int)blockIdx.x : (int)blockIdx.x - tailE) : 0;
const int th = TAIL && job >= J - tailE, tz = TAIL && (int)blockIdx.x >= J;
const int b = TAIL ? 0 : blockIdx.y >> 1, kvh = TAIL ? job & 1 : blockIdx.y & 1;
const int q0 = cuq[b], L = cuq[b + 1] - q0;
const int qs = TAIL ? ((J >> 1) - 1 - (job >> 1)) * QB : (gridDim.x - 1 - blockIdx.x) * QB;
if (qs >= L) return;
const int len = lens[b], ctx = len - L;
const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
int kb0 = KLO, kb1 = NTF;
if (SPLIT || th) {
const int nz = TAIL ? 2 : gridDim.z, z = TAIL ? tz : blockIdx.z;
const int per = (NTF - KLO + nz - 1) / nz;
kb0 = min(KLO + z * per, NTF);
kb1 = min(kb0 + per, NTF);
}
const int NT = kb1 - kb0;
const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;
extern __shared__ __align__(1024) char smem[];
const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem), mb = sbase + NST * SBS;
if (tid < NST) { mbar_init(mb + tid * 8, 1); mbar_init(mb + NST * 8 + tid * 8, 128 * NC); }
__syncthreads();
if (tid < 128) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
if (tid == 0)
for (int kt = 0; kt < NT; kt++) {
const int ps = kt % NST, pr = kt / NST;
if (pr > 0) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
mbar_expect_tx(mb + ps * 8, SB);
bulk_g2s(sbase + LCP_SS(ps), src + (size_t)(NT - 1 - kt) * SB, SB, mb + ps * 8);
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory");
const int cw = __shfl_sync(0xFFFFFFFFu, (tid >> 7) - 1, 0), wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
const int lane = tid & 31, t = lane & 3, h = lane >> 2;
const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16), dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);
unsigned qf[8], pk[16];
const int tok0 = qs + 8 * cw + 2 * wiw;
load_q(qf, q, q0, tok0, L, kvh, h, t);
float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, nm[2] = {EOFF - M_INIT, EOFF - M_INIT}, acc[32];
#pragma unroll
for (int i = 0; i < 32; i++) acc[i] = 0.f;
const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0), dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
unsigned rdy = 0;
if (NT > 0) {
{
float s[64], al[2];
mbar_wait(mb, 0);
issue_qk(s, qf, dqk);
wgmma_wait<0>();
fence_fbank(s);
const int j0 = (kb1 - 1) << 7;
softmax<WIN>(s, m, l, al, nm, qk2f, j0 + 127 > dgt, j0, lim, t, WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
cvt_p(s, pk);
}
for (int kt = 1; kt < NT; kt++) block7<WIN>(kt, pk, acc, l, m, nm, qf, mb, dqk, dpv, kb1 - 1, dgt, lim, t, win, qk2f, rdy);
issue_pv(acc, pk, dpv + LCP_SL((unsigned)(NT - 1) & (NST - 1)));
wgmma_wait<0>();
fence_fbank(acc);
}
#pragma unroll
for (int r = 0; r < 2; r++) {
l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 1);
l[r] += __shfl_xor_sync(0xFFFFFFFFu, l[r], 2);
}
#pragma unroll
for (int rr = 0; rr < 2; rr++) {
const int tok = tok0 + rr;
if (tok >= L) continue;
const float inv = 1.f / fmaxf(l[rr], 1e-37f);
if (!SPLIT && !th) {
__nv_bfloat16* op = out + ((size_t)(q0 + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
for (int j = 0; j < 8; j++) {
__nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
*reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
}
} else {
const size_t row = TAIL ? ((size_t)(tz * tailE + job - (J - tailE)) * QB + tok - qs) * 8 + h : ((size_t)blockIdx.z * T + q0 + tok) * 16 + kvh * 8 + h;
#pragma unroll
for (int j = 0; j < 8; j++)
*reinterpret_cast<float2*>(po + row * 64 + 2 * t + 8 * j) = make_float2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
}
}
}
DINL void combine_row(const float* __restrict__ po, const float2* __restrict__ pml, __nv_bfloat16* __restrict__ op, int rows, int row, int S, int c) {
float M = M_INIT;
for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, wsum = 0.f;
for (int s = 0; s < S; s++) {
const float2 ml = pml[(size_t)s * rows + row];
const float w = ml.y * exp2f(ml.x - M);
wsum += w;
const float4* v = reinterpret_cast<const float4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
const float4 v0 = v[0], v1 = v[1];
a[0] += w * v0.x; a[1] += w * v0.y; a[2] += w * v0.z; a[3] += w * v0.w;
a[4] += w * v1.x; a[5] += w * v1.y; a[6] += w * v1.z; a[7] += w * v1.w;
}
const float inv = 1.0f / fmaxf(wsum, 1e-37f);
unsigned o[4];
#pragma unroll
for (int i = 0; i < 4; i++) {
__nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * inv, a[2 * i + 1] * inv);
o[i] = *reinterpret_cast<unsigned*>(&b2);
}
*reinterpret_cast<uint4*>(op + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}
__global__ void __launch_bounds__(256) combine(const float* __restrict__ po, const float2* __restrict__ pml, __nv_bfloat16* __restrict__ out, int rows, int S) {
const int gid = blockIdx.x * 256 + threadIdx.x, row = gid >> 3;
if (row < rows) combine_row(po, pml, out + (size_t)row * 64, rows, row, S, gid & 7);
}
template <int QB>
__global__ void __launch_bounds__(256) tail_combine(const float* __restrict__ po, const float2* __restrict__ pml, __nv_bfloat16* __restrict__ out,
const int* __restrict__ cuq, int J, int tailE) {
const int gid = blockIdx.x * 256 + threadIdx.x, row = gid >> 3, rows = tailE * QB * 8;
if (row >= rows) return;
const int job = J - tailE + row / (QB * 8), tok = ((J >> 1) - 1 - (job >> 1)) * QB + (row >> 3) % QB;
if (tok >= cuq[1] - cuq[0]) return;
combine_row(po, pml, out + ((size_t)(cuq[0] + tok) * 16 + (job & 1) * 8 + (row & 7)) * 64, rows, row, 2, gid & 7);
}
__global__ void __launch_bounds__(256) gather_kp(const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
unsigned char* __restrict__ kvt, const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ cuq,
int* __restrict__ lens_out, int pt_stride, int capblks, int win) {
__shared__ __align__(16) unsigned char sv[128 * 68];
const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1, blk = blockIdx.x, tid = threadIdx.x, len = lens[b];
const int kst = win > 0 ? max(len - (cuq[b + 1] - cuq[b]) - (win - 1), 0) : 0;
if (lens_out && blk == 0 && kvh == 0 && tid == 0) lens_out[b] = len - kst;
if (kst + (blk << 7) >= len) return;
unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;
long rowb[2];
bool val[2];
#pragma unroll
for (int i = 0; i < 2; i++) {
const int pos = kst + (blk << 7) + ((i * 256 + tid) >> 2);
val[i] = pos < len;
rowb[i] = val[i] ? pt[(size_t)b * pt_stride + pos] : 0;
}
#pragma unroll
for (int i = 0; i < 2; i++) {
const int c = i * 256 + tid, key = c >> 2, kc4 = c & 3;
const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
*reinterpret_cast<uint4*>(tile + kc4 * (128 * 16) + key * 16) = kw;
unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
}
__syncthreads();
#pragma unroll
for (int i = 0; i < 2; i++) {
const int c = i * 256 + tid, kcv = c >> 6, d = c & 63;
unsigned w[4];
#pragma unroll
for (int ww = 0; ww < 4; ww++) {
unsigned r = 0;
#pragma unroll
for (int bb = 0; bb < 4; bb++) {
const int lam = kcv * 16 + ww * 4 + bb;
r |= (unsigned)sv[((lam & ~31) | pi_lane(lam & 31)) * 68 + d] << (8 * bb);
}
w[ww] = r;
}
*reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16) = make_uint4(w[0], w[1], w[2], w[3]);
}
}
template <int WIN, int SPLIT, int TAIL> static void launch(dim3 grid, cudaStream_t st, torch::Tensor* t, float sl, int T, int C, int w, int E) {
static const cudaError_t e = cudaFuncSetAttribute(fmha7<WIN, SPLIT, 3, TAIL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
C10_CUDA_CHECK(e);
fmha7<WIN, SPLIT, 3, TAIL><<<grid, 512, SMEM, st>>>((const unsigned char*)t[0].data_ptr(), (const unsigned char*)t[1].data_ptr(),
(__nv_bfloat16*)t[2].data_ptr(), (float*)t[3].data_ptr(), (float2*)t[4].data_ptr(), t[5].data_ptr<int>(), t[6].data_ptr<int>(),
sl, T, C, WIN ? w : 0, E);
}
}
void fmha(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens,
torch::Tensor cuq, double sl, int64_t capblks, int64_t S, int64_t win, int64_t tailE, int64_t maxq) {
using namespace okc;
auto st = at::cuda::getCurrentCUDAStream();
torch::Tensor t[7] = {q, kvt, out, po, pml, lens, cuq};
const int T = (int)q.size(0), C = (int)capblks, w = (int)win, E = (int)tailE;
const dim3 grid(((int)maxq + 23) / 24, lens.size(0) * 2, S), g1(2 * grid.x + E);
auto pp = (float*)po.data_ptr();
auto mp = (float2*)pml.data_ptr();
auto op = (__nv_bfloat16*)out.data_ptr();
const int nsm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount, U = 2 * (int)grid.x + E;
if (w && lens.size(0) == 1 && S <= 1 && U > nsm) {
static const cudaError_t e = cudaFuncSetAttribute(fmha7p<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
C10_CUDA_CHECK(e);
fmha7p<3><<<nsm, 512, SMEM, st>>>((const unsigned char*)q.data_ptr(), (const unsigned char*)kvt.data_ptr(), op, pp, mp, lens.data_ptr<int>(),
cuq.data_ptr<int>(), (float)sl, C, w, U, E);
if (E > 0) tail_combine<24><<<(E * 24 * 64 + 255) / 256, 256, 0, st>>>(pp, mp, op, cuq.data_ptr<int>(), U - E, E);
} else if (E > 0) {
(w ? launch<1, 0, 1> : launch<0, 0, 1>)(g1, st, t, sl, T, C, w, E);
tail_combine<24><<<(E * 24 * 64 + 255) / 256, 256, 0, st>>>(pp, mp, op, cuq.data_ptr<int>(), 2 * grid.x, E);
} else if (S <= 1) {
(w ? launch<1, 0, 0> : launch<0, 0, 0>)(grid, st, t, sl, T, C, w, 0);
} else {
(w ? launch<1, 1, 0> : launch<0, 1, 0>)(grid, st, t, sl, T, C, w, 0);
combine<<<(T * 16 * 8 + 255) / 256, 256, 0, st>>>(pp, mp, op, T * 16, (int)S);
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table, torch::Tensor lens,
torch::Tensor cuq, torch::Tensor lens_out, int64_t capblks, int64_t win) {
TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && k_cache.size(-1) * k_cache.size(-2) == 128);
okc::gather_kp<<<dim3((unsigned)capblks, (unsigned)(lens.size(0) * 2)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
reinterpret_cast<const unsigned char*>(k_cache.data_ptr()), reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
reinterpret_cast<unsigned char*>(kvt.data_ptr()), page_table.data_ptr<int>(), lens.data_ptr<int>(), cuq.data_ptr<int>(),
win > 0 ? lens_out.data_ptr<int>() : nullptr, (int)page_table.stride(0), (int)capblks, (int)win);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""".replace("//WGMMA", _wgmma("wgmma_qk", "m64n128k32", 64) + _wgmma("wgmma_pv", "m64n64k32", 32))
_CPP = ("void fmha(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml, torch::Tensor lens, "
    "torch::Tensor cuq, double sl, int64_t capblks, int64_t S, int64_t win, int64_t tailE, int64_t maxq);\n"
    "void gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table, torch::Tensor lens, "
    "torch::Tensor cuq, torch::Tensor lens_out, int64_t capblks, int64_t win);")
MIN_TOKENS = 512
SLIDE_MIN_TOKENS = 8192
_mod = None


def _module():
    global _mod
    if _mod is None:
        from sglang.srt.layers.okc_moe import _load_locked

        _mod = _load_locked("muse_prefill_attn", _CPP, _CUDA, ["fmha", "gather"], ["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"])
    return _mod


def warm() -> None:
    global ENABLED
    if ENABLED and _mod is None:
        try:
            if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
                ENABLED = False
            else:
                _module()
                logger.info("muse_prefill_attn: kernel built")
        except Exception:
            logger.exception("muse_prefill_attn build failed; prefill attention stays on FA3")
            ENABLED = False


def supported(q, k_cache, v_cache, out=None, max_seqlen_q=None) -> bool:
    m = max_seqlen_q if isinstance(max_seqlen_q, int) else q.shape[0]
    ok = (m >= MIN_TOKENS and q.numel() == q.shape[0] * 1024 and q.dtype == k_cache.dtype == v_cache.dtype == torch.float8_e4m3fn
        and k_cache.shape[1:] == v_cache.shape[1:] == (1, 2, 64) and k_cache.is_contiguous() and v_cache.is_contiguous()
        and (out is None or (out.dtype == torch.bfloat16 and out.is_contiguous())))
    if ok:
        warm()
    return ok and ENABLED


def _split(T: int, B: int, ntf: int, nsm: int) -> int:
    units = -(-(-(-T // B)) // 24) * 2 * B
    if units >= 0.8 * nsm or ntf <= 4:
        return 1
    eff = [units * s / nsm / math.ceil(units * s / nsm) for s in range(1, min(nsm, ntf, 128) + 1)]
    return next(s for s, e in enumerate(eff, 1) if e >= 0.85 * max(eff))


def _tail(T: int, B: int, split: int, nsm: int) -> int:
    jobs = 2 * -(-T // 24)
    e = jobs % nsm
    return e if B == 1 and split == 1 and jobs > nsm and 0 < e <= nsm // 2 else 0


def forward(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor,
    cache_seqlens: torch.Tensor, cu_seqlens_q: torch.Tensor, softmax_scale: float, window_size: tuple,
    out: Optional[torch.Tensor] = None, max_seqlen_q: Optional[int] = None, **_,
) -> torch.Tensor:
    T, B, dev = q.shape[0], cache_seqlens.shape[0], q.device
    M = max_seqlen_q if B > 1 and isinstance(max_seqlen_q, int) and 0 < max_seqlen_q <= T else T
    win = window_size[0] + 1 if window_size[0] >= 0 else 0
    capblks = (((min(win - 1 + T, page_table.shape[1]) if win else page_table.shape[1]) + 255) & ~255) // 128
    kvt = torch.empty((B * 2 * capblks, 128 * 128), dtype=torch.uint8, device=dev)
    lens = torch.empty_like(cache_seqlens) if win else cache_seqlens
    mod = _module()
    global _used
    if not _used:
        _used = True
        logger.info("muse_prefill_attn: first call (%d rows, %d requests, window %d)", T, B, win)
    mod.gather(k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt, page_table, cache_seqlens, cu_seqlens_q, lens, capblks, win)
    ntf = min(capblks, (win + 23) // 128 + 2) if win else -(-page_table.shape[1] // 128)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    R = max_seqlen_q if B == 1 and 0 < (max_seqlen_q or 0) <= T else T
    split = _split(R, B, ntf, nsm)
    tail = _tail(R, B, split, nsm)
    rows = T * 16 if split > 1 else tail * 24 * 8
    if out is None:
        out = torch.empty((T, 16, 64), dtype=torch.bfloat16, device=dev)
    po = torch.empty((max(split, 2), rows, 64), dtype=torch.float32, device=dev) if rows else out
    pml = torch.empty((max(split, 2), rows, 2), dtype=torch.float32, device=dev) if rows else out
    mod.fmha(q.view(torch.uint8), kvt, out, po, pml, lens, cu_seqlens_q, softmax_scale * math.log2(math.e), capblks, split, win, tail, M)
    return out
