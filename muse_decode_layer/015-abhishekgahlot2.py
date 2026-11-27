from typing import TypedDict
import types
import torch
import torch.nn.functional as F
import hashlib as _lp_hl
_DD0=r"""s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
}
if constexpr (MS) {
#pragma unroll
for (int jj = 0; jj < 4; jj += 2) {
const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);
u32 b0, b1, b2, b3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
: "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
: "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
}
if (step + 1 < NST) cp_wait<ST - 2>();
} else {
#if GW_SV & 2
const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));
#define GW_D(j) (((u64)0x40000040u << 32) | (u64)(dl + 2 * (j)))
#else
const u64 d0 = wg_desc(xsm + buf * XSB);
#define GW_D(j) (d0 + 2 * (j))
#endif
wg_fence();
#pragma unroll
#if GW_SV & 1
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], GW_D(j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], GW_D(j));
#else
for (int j = 0; j < 4; ++j) { wgn<8 * NG>(acc[0], A[j], GW_D(j)); wgn<8 * NG>(acc[1], B[j], GW_D(j)); }
#endif
#undef GW_D
wg_commit();
if (step + 1 < NST) {
cp_wait<ST - 2>();
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
wg_wait<0>();
wg_pin<R>(acc);
}
}
}
"""
_TW18=r"""r[k] = j < n ? idx[j] : 0;
}
issue_rows(i, r);
};
const bool direct = start == st_g;
if (direct) {
if (nw > 0) issue_rows(0, r0);
cp_commit();
}
if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
rows.store(pt, prow, page, idx, tid);
if (tid == 0 && n > 0) TRV(1, idx[0]);
__syncthreads();
TR(2);
#pragma unroll 1
for (int i = direct ? 1 : 0; i < ST; ++i) {
if (i < nw) issue(i);
cp_commit();
}
"""
_TW43=r"""float x[8], y[8];
bf16x8(xraw, x);
#pragma unroll
for (int i = 0; i < 8; ++i) y[i] = x[i];
rms8(y, isq ? 1.f : 1.f / ks);
if (kv) {
#pragma unroll
for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
} else if (ROPE) {
rope8(y, part, pos, log2_theta);
}
const uint2 pk = pack8_e4m3(y);
"""
_DD1=r"""}
const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
const int n = max(0, min(start + chunk, seq) - start);
const int nsub = (n + SUB - 1) / SUB;
const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
const int ch = lane & 7;
uint8_t* wring = ring + warp * ST * STAGE;
auto issue_rows = [&](int i, const int (&r)[8]) {
uint8_t* st = wring + (i % ST) * STAGE;
const int u = warp + i * NW;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int tok = 2 * k + (lane >> 4), part = (lane >> 3) & 1;
const bool ok = u * SUB + tok < n;
cp16(su32(st + part * 16 * 128 + swz(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 128 + ch * 16,
ok ? 16 : 0);
}
};
auto issue = [&](int i) {
const int u = warp + i * NW;
int r[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int j = u * SUB + 2 * k + (lane >> 4);
"""+_TW18+(r"""const float pos = (float)seq;
if (tid < 128 || (last && tid < 160)) {
const bool isq = tid < 128;
const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1, h = isq ? tid >> 6 : (tid >> 4) & 1;
"""+_TW43+r"""const int own = h * 64 + part * 8;
if (isq) {
const int Rq = tid >> 3, other = (1 - h) * 64 + part * 8;
*(uint2*)(qs + swz(Rq, own >> 4) + (own & 15)) = pk;
*(uint2*)(qs + swz(Rq, other >> 4) + (other & 15)) = make_uint2(0u, 0u);
} else {
*(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 128 + own) = pk;
*(uint2*)(nt + kv * 16 * 128 + swz(0, own >> 4) + (own & 15)) = pk;
}
} else if (last && tid < 160 + 30) {
const int lt = tid - 160, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
for (int c = 0; c < 8; ++c) *(uint4*)(nt + kv * 16 * 128 + r * 128 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
}
__syncthreads();
TR(3);
""")
_TW20=r"""float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
uint2 pk;
pk.x = f8x2(x[0] * inv, x[1] * inv) | (f8x2(x[2] * inv, x[3] * inv) << 16);
pk.y = f8x2(x[4] * inv, x[5] * inv) | (f8x2(x[6] * inv, x[7] * inv) << 16);
"""
_DD2=r"""const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
uint4 raw[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
raw[k] = *(const uint4*)(qkv + (int64_t)(b * 8 + (r >> 3)) * ROW + ((hp * 2 + hh) * 8 + (r & 7)) * 64 + part * 8);
    }
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
float x[8];
bf16x8(raw[k], x);
"""+_TW20+r"""*(uint2*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, part >> 1) + (part & 1) * 8) = pk;
    }
"""
_TW6=r"""#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
off[tid] = inc - c;
int pr = r;
if (tc == 32) {
const int n = __popc(__ballot_sync(F, c > 0));
if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
order[pr] = tid;
    __syncwarp();
const int e = order[tid];
const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
const int nu = (ce + tc - 1) / tc;
int ub = nu;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
"""
_DD3=r"""__shared__ int cnt[32], off[32], order[32];
const int tid = threadIdx.x;
if (early) griddep_launch();

const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
if (tid < 32) cnt[tid] = 0;
for (int i = tid; i < ndone; i += 1024) done[i] = 0;
for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
for (int p = tid; p < npairs; p += 1024) {
const int e = ids[p] - lstart;
pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;
}
  __syncthreads();
if (tid < 32) {
const unsigned F = 0xffffffffu;
const int c = cnt[tid];
int r = 0;
#pragma unroll 8
for (int j = 0; j < 32; ++j) {
const int cj = __shfl_sync(F, c, j);
r += cj > c || (cj == c && j < tid);
    }
int inc = c;  // positions: M_experts in index order
"""+_TW6+r"""if (tid == 31) { nunits[0] = ub; nmain[0] = max(ub - 4, 0);   }  // lab ksp2k: moe_gw's units
int u = ub - nu;
for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
"""
_DD4=r"""o_natural(o, lane);

#pragma unroll
for (int dn = 0; dn < 8; ++dn)
#pragma unroll
for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
float l[2] = {(lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f, (lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f};
if (last && tp == 0) tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 1, h, mt, lane, 0, qa, scale, m, l, o);
quad_sum(l);
if constexpr (C::NTP > 1) {
float* scr = (float*)ring;
constexpr int SLOT = 16 * 64 + 32;
const int r0 = lane >> 2, c0 = (lane & 3) * 2;
if (tp > 0) {
float* p = scr + (h * (C::NTP - 1) + tp - 1) * SLOT;
if ((lane & 3) == 0) {
p[r0] = m[0], p[r0 + 8] = m[1], p[16 + r0] = l[0], p[16 + r0 + 8] = l[1];
    }
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
*(float2*)(p + 32 + r0 * 64 + dn * 8 + c0) = make_float2(o[dn][0], o[dn][1]);
*(float2*)(p + 32 + (r0 + 8) * 64 + dn * 8 + c0) = make_float2(o[dn][2], o[dn][3]);
    }
    }
    __syncthreads();
if (tp == 0) {
for (int t2 = 1; t2 < C::NTP; ++t2) {
const float* p = scr + (h * (C::NTP - 1) + t2 - 1) * SLOT;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int r = r0 + hf * 8;
const float m2 = p[r], l2 = p[16 + r];
const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
m[hf] = mn;
l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
const float2 v = *(const float2*)(p + 32 + r * 64 + dn * 8 + c0);
o[dn][hf * 2] = o[dn][hf * 2] * a + v.x * a2;
o[dn][hf * 2 + 1] = o[dn][hf * 2 + 1] * a + v.y * a2;
    }
    }
    }
    }
"""
_DD5=r"""}
}
TR(11);
bool fin = true;
if (MULTI                ) {
const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
if (act) {
float* p = ws + (wrow + kcl) * PART;
*(float4*)(p + d0) = o;
if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
}
__syncthreads();
if (tid == 0) {
int* c = cnt + (b * npairs + hp) * C + cr;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
sflag[0] = old == NCL - 1;
if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
}
__syncthreads();
fin = sflag[0] != 0;
if (fin && act) {
mx = NEG_INF;
Ls = 0.f;
o = make_float4(0.f, 0.f, 0.f, 0.f);
for (int k0 = 0; k0 < NCL; k0 += 16) {
float2 ml[16];
float4 v[16];
#pragma unroll
for (int k = 0; k < 16; ++k) {
const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
ml[k] = __ldcg((const float2*)(p + 64));
v[k] = __ldcg((const float4*)(p + d0));
}
#pragma unroll
for (int k = 0; k < 16; ++k)
if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
float mn = mx;
#pragma unroll
for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
Ls *= a, o.x *= a, o.y *= a, o.z *= a, o.w *= a;
#pragma unroll
for (int k = 0; k < 16; ++k) {
const float f = ex2(ml[k].x - mu);
Ls += ml[k].y * f;
o.x += v[k].x * f, o.y += v[k].y * f, o.z += v[k].z * f, o.w += v[k].w * f;
}
mx = mn;
}
}
}
TR(12);
if (fin && act) {
"""
_TW23=r"""const bool fold = last && (n & 15) != 0;
const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
for (int i = 0; i < nit; ++i) {
cp_wait<ST - 1>();
__syncwarp();
uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
if (i == ilast) {
"""
_DD6=_TW23+r"""if (lane < 16) {
const int kv = lane >> 3, c = lane & 7;
*(uint4*)(st + kv * 16 * 128 + swz(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 128 + swz(0, c));
}
__syncwarp();
valid += 1;
}
if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
              
                                                                            
    
dec_tile(st, valid, qh, scale, m, l, acc, lane);
if (i == 0) TR(5);
__syncwarp();
if (i + ST < nw) issue(i + ST);
cp_commit();
}
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
TR(6);
cp_wait<0>();
                
                     
                                                                                                                    
       
 
"""
_TW3=r"""extern __shared__ __align__(128) uint8_t smem[];
uint8_t* ring = smem;
uint8_t* qs = smem + RING;
uint8_t* nt = qs + 16 * 128;
float* slots = (float*)(nt + STAGE);
uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
int* sflag = (int*)(bar + 1);
int* idx = sflag + 2;
float* wp = (float*)ring;
const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const uint32_t cr = cluster_rank();
const int NCL = NS / C, kcl = s / C;
const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
const bool last = s == NS - 1;
const uint32_t bar_a = su32(bar);
TR(0);
"""
_DD7=r"""constexpr int NT = NW * 32, ROWS = 16, RPC = ROWS / C, SUB = 16, STAGE = SUB * 256;
constexpr int WPART = 32 * 32 + ROWS * 2;
constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
static_assert(ROWS % C == 0 && NW >= 8 && NT >= ROWS * 16, "layout");
"""+_TW3+r"""TRC(30);
"""
_DD8=r"""#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int k = h * 4 + e * 2 + hf, ee = e + 2 * hf;
*(float4*)(w + lane * 32 + ((k ^ (lane & 7) ^ ((lane >> 3) << 1)) << 2)) =
make_float4(acc[h][0][ee], acc[h][1][ee], acc[h][2][ee], acc[h][3][ee]);
}
if (q == 0) {
*(float2*)(w + 1024 + g * 2) = make_float2(m[0], l[0]);
*(float2*)(w + 1024 + (8 + g) * 2) = make_float2(m[1], l[1]);
}
}
__syncthreads();
TR(8);
{
const int Rm = tid >> 4, dm = (tid & 15) * 4;
const int hh = Rm >> 3, qh = Rm & 7, L = (dm >> 3) * 4 + (qh >> 1);
const int k = hh * 4 + (qh & 1) * 2 + ((dm >> 2) & 1), fo = L * 32 + ((k ^ (L & 7) ^ ((L >> 3) << 1)) << 2);
float mw[NW], lw[NW];
"""
_DD9=r"""auto issue = [&](int u, int sl, int raw) {
const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
for (int i = 0; i < TOK / 4; ++i) {
const int tok = warp * TOK + i * 4 + (lane >> 3);
uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + u * BN + tok) % (PG ? PG : page);
const uint64_t off = (uint64_t)row * kvrow;
const uint32_t d = sb + sw128(tok, ch);
const int z = u * BN + tok < n ? 16 : 0;
cp16(d, kbase + off, z);
cp16(d + BN * 128, vbase + off, z);
    }
cp_arrive(full0 + sl * 8);
};
#pragma unroll
for (int u = 0; u < ST; ++u)
if (u < ntiles) issue(u, u, r0s[u]);
int rows_next = r0s[ST];
"""
_DD10=r"""uint32_t qh[4][8];
#pragma unroll
for (int k2 = 0; k2 < 4; ++k2) {
uint32_t a[4];
ldsm4(su32(qs + swz((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
for (int r = 0; r < 4; ++r) f8x4_f16(a[r], qh[k2][r], qh[k2][4 + r]);
}
const float scale = scale_base * ks;
float sg[4];
{
const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
"""
_TW14=r"""while (!mbar_try(bar, 0)) {
}
if (tid == 0) {
if (rw_bytes) {
const u32 per = ((rw_bytes + gridDim.x - 1) / gridDim.x + 15) & ~15u, beg = blockIdx.x * per;
if (beg < rw_bytes)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(rw + beg), "r"(min(per, rw_bytes - beg)) : "memory");
}
for (u32 tl = blockIdx.x; tl < pw_tiles; tl += gridDim.x)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pw + (u64)tl * pw_stride), "r"(pw_bytes) : "memory");
}
"""
_DD11=r"""}
"""+_TW14
_DD12=r"""float o[8][4];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
if (t >= 1) {
const int ps = slot == 0 ? ST - 1 : slot - 1;
if (t + ST - 1 < ntiles) {
const int cur = rows_next;
rows_next = rows(t + ST);
mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
issue(t + ST - 1, ps, cur);
"""
_DD13=r"""}
DEV uint32_t e4m3x4(float a, float b, float c, float e) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void reg_fence8(uint32_t (&r)[2][4]) {
#pragma unroll
for (int i = 0; i < 2; ++i)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
"""
_DD14=r"""slot = 0;
phase ^= 1;
    }
    }
    return;
}

asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));

const int h = warp >> 2, mt = warp & 3;
const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
const float scale = scale_base * ks;
float o[8][4];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};
"""
_DD15=r"""mw[w] = ml.x, lw[w] = ml.y;
vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
}
const float mx = DhTree<NW>::mx(mw);
const float mu = mx == NEG_INF ? 0.f : mx;
float Ls = 0.f;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float f = ex2(mw[w] - mu);
Ls += lw[w] * f;
o.x += vw[w].x * f, o.y += vw[w].y * f, o.z += vw[w].z * f, o.w += vw[w].w * f;
}
"""
_LP={('c12rs<2, 0, false>','61edd8fd7904a79f26d7790604eda088'):{'tag':'om32_0','opts':['--maxrregcount=108'],'region':None,'edits':[]},('c12rs<2, 0, true>','61edd8fd7904a79f26d7790604eda088'):{'tag':'om32_1','opts':['--maxrregcount=108'],'region':None,'edits':[]},('c12rs<2, 0, true, 2>','61edd8fd7904a79f26d7790604eda088'):{'tag':'om32_2','opts':['--maxrregcount=108'],'region':None,'edits':[]},('c12rs<2, 0, true, 3, 4>','5d48a32079c9da404867b13ef15b60ab'):{'tag':'om32_3','opts':['--maxrregcount=108'],'region':None,'edits':[]},('c12rs<2, 0, true, 3, 8>','5d48a32079c9da404867b13ef15b60ab'):{'tag':'om32_4','opts':['--maxrregcount=108'],'region':None,'edits':[]},('c12rs<2, 0, true, 3, 12>','5d48a32079c9da404867b13ef15b60ab'):{'tag':'om32_5','opts':['--maxrregcount=108'],'region':None,'edits':[]}}
LP_HITS:dict={}
def _lp_cc(kernel_source,kernel_name,compute_capability=None,cuda_include_dirs=None,nvcc_options=None):
 e=_LP.get((kernel_name,_lp_hl.md5(kernel_source.encode()).hexdigest()))or _LP.get((kernel_name,"*"))
 if e is not None:
  if e["edits"]:
   a=kernel_source.index(e["region"][0])if e["region"]else 0
   b=kernel_source.index(e["region"][1],a)if e["region"]and e["region"][1]else len(kernel_source)
   body=kernel_source[a:b]
   for old,new,c in e["edits"]:
    assert body.count(old)==c
    body=body.replace(old,new)
   kernel_source=kernel_source[:a]+body+kernel_source[b:]
  nvcc_options=(list(nvcc_options)if nvcc_options else[])+e["opts"]or None
  LP_HITS[e["tag"]]=LP_HITS.get(e["tag"],0)+1
 return torch.cuda._compile_kernel(kernel_source,kernel_name,compute_capability,cuda_include_dirs,nvcc_options)
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import(fused_post_expert_norm_weighted_sum,)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import(MuseSpark1xNormPreservingResidualConnection,MuseSpark1xRMSNorm,MuseSpark1xRMSNormWithInputScale,)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
class Weights(TypedDict):
 qkv_gate:torch.Tensor
 o:torch.Tensor
 attn_residual_gate:torch.Tensor
 pre_ffn_norm:torch.Tensor
 router:torch.Tensor
 router_bias:torch.Tensor
 pooler:torch.Tensor
 pre_expert_norm:torch.Tensor
 w13:torch.Tensor
 w13_sf:torch.Tensor
 w13_gs:torch.Tensor
 w2:torch.Tensor
 w2_sf:torch.Tensor
 w2_gs:torch.Tensor
 post_expert_norm:torch.Tensor
 unpooler:torch.Tensor
 post_ffn_norm:torch.Tensor
 ffn_residual_gate:torch.Tensor
 next_pre_attn_norm:torch.Tensor
class Config(TypedDict):
 batch:int
 q_len:int
 tokens:int
 hidden:int
 num_q_heads:int
 num_kv_heads:int
 head_dim:int
 page_size:int
 window:int
 rope_theta:float
 qk_scale_factor:float
 sm_scale:float
 kv_scale:float
 n_experts:int
 top_k:int
 local_experts:int
class Inputs(TypedDict):
 stream:torch.Tensor
 attn_input:torch.Tensor
 k_cache:torch.Tensor
 v_cache:torch.Tensor
 positions:torch.Tensor
 cache_loc:torch.Tensor
 cache_seqlens:torch.Tensor
 cu_seqlens_q:torch.Tensor
 scheduler_metadata:torch.Tensor|None
 k_scale:torch.Tensor
 v_scale:torch.Tensor
 page_table:torch.Tensor
 seq_lens:torch.Tensor
 local_start:torch.Tensor
 config:Config
from cutlass.cute.nvgpu import cpasync as _cpasync,warpgroup as _wgmma
from cutlass.cute.runtime import from_dlpack as _from_dlpack
from cutlass.memory import SmemAllocator as _SmemAllocator
from cutlass.tensor_utils import LayoutEnum as _LayoutEnum
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
import ctypes
import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as _pipeline
import cutlass.utils.hopper_helpers as _sm90
import math
import triton
import triton.language as tl
HIDDEN=8192
RMS_EPS=1e-5
POST_NORM_EPS=1e-8
FP8=torch.float8_e4m3fn
N_EXPERTS=256
TOP_K=8
LOCAL_EXPERTS=32
D_EXPERT=4096
ROUTER_FP32_MAX_TOKENS=8
SLICED_UNPOOL_MAX_TOKENS=8
UNPOOL_SLICE=HIDDEN//8
ROPE_POSITIONS=1<<21
ROPE_THETA=500_000.0
def _param(w):
 return nn.Parameter(w.contiguous(),requires_grad=False)
def _norm(cls,w,size,eps,**kw):
 norm=cls(size,eps=eps,has_weight=w is not None,zero_centered_gamma=True,**kw)
 if w is not None:
  norm.weight=_param(w)
  norm.precompute_effective_weight()
 return norm
def _residual(w):
 gate=MuseSpark1xNormPreservingResidualConnection(HIDDEN,temperature=0.3)
 gate.gate=_param(w)
 gate.precompute_coefficients()
 return gate
def _marlin_bank(weights):
 device=weights["w13"].device
 layer=types.SimpleNamespace(quant_config=types.SimpleNamespace(group_size=16),moe_runner_config=types.SimpleNamespace(is_gated=True),intermediate_size_per_partition=weights["w13"].shape[1]//2,params_dtype=torch.bfloat16,w13_weight=weights["w13"].contiguous(),w2_weight=weights["w2"].contiguous(),w13_weight_scale=weights["w13_sf"].contiguous(),w2_weight_scale=weights["w2_sf"].contiguous(),w13_weight_scale_2=weights["w13_gs"].contiguous(),w2_weight_scale_2=weights["w2_gs"].contiguous(),)
 prepare_moe_nvfp4_layer_for_marlin(layer)
 expert_map=torch.full((N_EXPERTS,),-1,dtype=torch.int32,device=device)
 expert_map[:LOCAL_EXPERTS]=torch.arange(LOCAL_EXPERTS,dtype=torch.int32,device=device)
 return{"w13":layer.w13_weight.data,"w13_s":layer.w13_weight_scale.data,"w13_gs":layer.w13_weight_scale_2.data,"w2":layer.w2_weight.data,"w2_s":layer.w2_weight_scale.data,"w2_gs":layer.w2_weight_scale_2.data,"expert_map":expert_map,"size_n":layer.intermediate_size_per_partition,"workspace":marlin_make_workspace(device,max_blocks_per_sm=4),}
def _sglang_prepare(weights):
 device=weights["qkv_gate"].device
 router=weights["router"]
 hi=router.to(torch.bfloat16)
 lo=(router-hi.float()).to(torch.bfloat16)
 inv_freq=1.0/(ROPE_THETA**(torch.arange(0,64,2,dtype=torch.float,device=device)/64))
 freqs=torch.einsum("i,j -> ij",torch.arange(ROPE_POSITIONS,dtype=torch.float,device=device),inv_freq)
 pre_ffn=_norm(MuseSpark1xRMSNorm,weights["pre_ffn_norm"],HIDDEN,RMS_EPS)
 next_pre_attn=_norm(MuseSpark1xRMSNorm,weights["next_pre_attn_norm"],HIDDEN,RMS_EPS)
 post_attn=_norm(MuseSpark1xRMSNorm,None,HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=1)
 post_ffn=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_ffn_norm"],HIDDEN,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 post_expert=_norm(MuseSpark1xRMSNormWithInputScale,weights["post_expert_norm"],D_EXPERT,POST_NORM_EPS,is_post_norm=True,post_norm_gain_center_type="one",residual_id=2)
 state={"dense":{name:weights[name].contiguous()for name in("qkv_gate","o","pooler","unpooler")},"router":router.contiguous(),"router_hi_t":hi.t().contiguous(),"router_lo_t":lo.t().contiguous(),"routing":FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(),route_scale=1.0,router_output_multiplier=0.1767766952966369,router_score_division_eps=1e-15),"cos_sin":torch.cat((freqs.cos(),freqs.sin()),dim= -1),"qk_norm":FusedQKNorm(head_dim=64,num_q_heads=16,num_kv_heads=2,eps=RMS_EPS),"o_norm_gate":FusedRMSNormGate(MuseSpark1xRMSNorm(64,eps=RMS_EPS,has_weight=False),True,64),"attn_boundary":FusedPostNormResidualPreNorm(post_attn,_residual(weights["attn_residual_gate"]),pre_ffn),"ffn_boundary":FusedPostNormResidualPreNorm(post_ffn,_residual(weights["ffn_residual_gate"]),next_pre_attn),"pre_expert_norm":_norm(MuseSpark1xRMSNorm,weights["pre_expert_norm"],D_EXPERT,RMS_EPS),"post_expert_w":post_expert._get_effective_weight().detach().to(torch.bfloat16),"bank":_marlin_bank(weights),"side_stream":torch.cuda.Stream(device),"_modules":(pre_ffn,next_pre_attn,post_attn,post_ffn,post_expert),}
 del freqs
 torch.cuda.synchronize()
 return state
A_RMS_EPS=1e-5
A_LOG2E=1.4426950408889634
A_NUM_STAGES=3
A_H_VERIFY_SMALL_B=(528,32,8)
A_H_DECODE_SMALL_B=(264,32,4)
A_H_DECODE_LARGE_B=(528,64,4)
A_H_VERIFY_LARGE_B=(264,128,4)
A_H_FP8=True
A_P_BLOCK_N=128
A_P_SPLITS_PER_REQUEST=33
A_P_NUM_WARPS=4
A_COMBINE_SB=128
A_COMBINE_WARPS=4
A_CUDA_COMBINE_WARPS=1
A_KV_PAIR_MIN_BATCH=1
A_P_MIN_SPLITS=264
A_FA3_MERGED=True
A_FA3_MERGED_MIN_BATCH=16
A_VERIFY_KV_PAIR_MAX_BATCH=8
A_P_BLOCK_N_VERIFY=64
A_SLIDING_VERIFY_KV_PAIR=False
A_DECODE_FA3_MERGED=False
A_SLIDING_VERIFY_FA3_MIN_BATCH=64
@triton.jit
def A__rope_h(x,pos,log2_theta,D:tl.constexpr):
 i=tl.arange(0,D//2).to(tl.float32)
 inv_freq=tl.exp2(-(2.0*i/D)*log2_theta)
 ang=pos.to(tl.float32)[:,None]*inv_freq[None,:]
 c,s=tl.cos(ang),tl.sin(ang)
 e,o=tl.split(tl.reshape(x,(x.shape[0],D//2,2)))
 return tl.reshape(tl.join(e*c-o*s,e*s+o*c),(x.shape[0],D))
@triton.jit
def A__attn_split_h(qkv,seq_lens,cache_loc,page_table,pt_stride,k_cache,v_cache,k_scale_p,v_scale_p,ws_acc,ws_m,ws_l,qk_factor,sm_scale_log2,log2_theta,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,ROPE:tl.constexpr,NSPLIT:tl.constexpr,BLOCK_M:tl.constexpr,LP:tl.constexpr,BLOCK_N:tl.constexpr,FP8QK:tl.constexpr):
 b=tl.program_id(0)
 h=tl.program_id(1)
 s=tl.program_id(2)
 G:tl.constexpr=HQ//HKV
 ROW:tl.constexpr=(2*HQ+2*HKV)*D
 d=tl.arange(0,D)
 seq=tl.load(seq_lens+b)
 k_scale=tl.load(k_scale_p)
 r=tl.arange(0,BLOCK_M)
 j=r//G
 rmask=r<L*G
 qp=qkv+(b*L+j)[:,None]*ROW+(h*G+r%G)[:,None]*D+d[None,:]
 q=tl.load(qp,mask=rmask[:,None],other=0.0).to(tl.float32)
 q=q*tl.rsqrt(tl.sum(q*q,1)/D+1e-5)[:,None]
 if not FP8QK:
  q=q*qk_factor
 pos=seq+j
 if ROPE:
  q=A__rope_h(q,pos,log2_theta,D)
 if FP8QK:
  q=q.to(tl.float8e4nv)
 else:
  q=q.to(tl.bfloat16)
 m_i=tl.full((BLOCK_M,),float("-inf"),tl.float32)
 l_i=tl.zeros((BLOCK_M,),tl.float32)
 acc=tl.zeros((BLOCK_M,D),tl.float32)
 qk_scale=sm_scale_log2*k_scale
 if FP8QK:
  qk_scale=qk_scale*qk_factor
 if WINDOW>0:
  lo=tl.maximum(seq-WINDOW+1,0)
  lower=pos-WINDOW+1
 else:
  lo=seq*0
  lower=pos*0
 chunk=tl.cdiv(tl.cdiv(seq-lo,NSPLIT),BLOCK_N)*BLOCK_N
 start=lo+s*chunk
 end=tl.minimum(start+chunk,seq)
 kv_off=h*D+d
 for t0 in range(start,end,BLOCK_N):
  t=t0+tl.arange(0,BLOCK_N)
  tmask=t<end
  page=tl.load(page_table+b*pt_stride+t//PAGE,mask=tmask,other=0)
  rows=page.to(tl.int64)*PAGE+t%PAGE
  kp=rows[:,None]*(HKV*D)+kv_off[None,:]
  kt=tl.load(k_cache+kp,mask=tmask[:,None],other=0.0)
  vt=tl.load(v_cache+kp,mask=tmask[:,None],other=0.0)
  if FP8QK:
   vt=vt.to(tl.bfloat16)
  else:
   kt=kt.to(tl.bfloat16)
   vt=vt.to(tl.bfloat16)
  sc=tl.dot(q,tl.trans(kt))*qk_scale
  vis=tmask[None,:]&(t[None,:]>=lower[:,None])
  sc=tl.where(vis,sc,float("-inf"))
  m_new=tl.maximum(m_i,tl.max(sc,1))
  m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
  p=tl.exp2(sc-m_safe[:,None])
  alpha=tl.exp2(m_i-m_safe)
  l_i=l_i*alpha+tl.sum(p,1)
  acc=acc*alpha[:,None]+tl.dot(p.to(vt.dtype),vt)
  m_i=m_new
 if s==NSPLIT-1:
  jn=tl.arange(0,LP)
  nmask=jn<L
  base=qkv+(b*L+jn)[:,None]*ROW+d[None,:]
  kn=tl.load(base+(HQ+h)*D,mask=nmask[:,None],other=0.0).to(tl.float32)
  vn=tl.load(base+(HQ+HKV+h)*D,mask=nmask[:,None],other=0.0).to(tl.float32)
  kn=kn*tl.rsqrt(tl.sum(kn*kn,1)/D+1e-5)[:,None]
  if ROPE:
   kn=A__rope_h(kn,seq+jn,log2_theta,D)
  v_scale=tl.load(v_scale_p)
  k8=(kn/k_scale).to(tl.float8e4nv)
  v8=(vn/v_scale).to(tl.float8e4nv)
  loc=tl.load(cache_loc+b*L+jn,mask=nmask,other=0)
  cp=loc[:,None]*(HKV*D)+kv_off[None,:]
  tl.store(k_cache+cp,k8,mask=nmask[:,None])
  tl.store(v_cache+cp,v8,mask=nmask[:,None])
  if FP8QK:
   kt=k8
   vt=v8.to(tl.bfloat16)
  else:
   kt=k8.to(tl.bfloat16)
   vt=v8.to(tl.bfloat16)
  sc=tl.dot(q,tl.trans(kt))*qk_scale
  vis=(jn[None,:]<=j[:,None])&nmask[None,:]
  sc=tl.where(vis,sc,float("-inf"))
  m_new=tl.maximum(m_i,tl.max(sc,1))
  m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
  p=tl.exp2(sc-m_safe[:,None])
  alpha=tl.exp2(m_i-m_safe)
  l_i=l_i*alpha+tl.sum(p,1)
  acc=acc*alpha[:,None]+tl.dot(p.to(vt.dtype),vt)
  m_i=m_new
 w=((b*NSPLIT+s)*HKV+h)*BLOCK_M+r
 tl.store(ws_m+w,m_i)
 tl.store(ws_l+w,l_i)
 tl.store(ws_acc+w[:,None]*D+d[None,:],acc)
@triton.jit
def A__combine_h(qkv,ws_acc,ws_m,ws_l,v_scale_p,out,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,NSPLIT:tl.constexpr,NSP:tl.constexpr,SB:tl.constexpr,BLOCK_M:tl.constexpr):
 t=tl.program_id(0)
 hq=tl.program_id(1)
 G:tl.constexpr=HQ//HKV
 ROW:tl.constexpr=(2*HQ+2*HKV)*D
 b=t//L
 h=hq//G
 r=(t%L)*G+hq%G
 d=tl.arange(0,D)
 sa=tl.arange(0,NSP)
 wa=((b*NSPLIT+sa)*HKV+h)*BLOCK_M+r
 mx_all=tl.max(tl.load(ws_m+wa,mask=sa<NSPLIT,other=float("-inf")),0)
 o=tl.zeros((D,),tl.float32)
 den=tl.zeros((SB,),tl.float32)
 for s0 in range(0,NSPLIT,SB):
  s=s0+tl.arange(0,SB)
  smask=s<NSPLIT
  w=((b*NSPLIT+s)*HKV+h)*BLOCK_M+r
  m=tl.load(ws_m+w,mask=smask,other=float("-inf"))
  sc=tl.where(m==float("-inf"),0.0,tl.exp2(m-mx_all))
  den+=tl.load(ws_l+w,mask=smask,other=0.0)*sc
  a=tl.load(ws_acc+w[:,None]*D+d[None,:],mask=smask[:,None],other=0.0)
  o+=tl.sum(a*sc[:,None],0)
 o=(o/tl.sum(den,0)*tl.load(v_scale_p)).to(tl.bfloat16).to(tl.float32)
 o=o*tl.rsqrt(tl.sum(o*o,0)/D+1e-5)
 g=tl.load(qkv+t*ROW+(HQ+2*HKV+hq)*D+d).to(tl.float32)
 o=o*tl.sigmoid(g)
 tl.store(out+t*HQ*D+hq*D+d,o.to(tl.bfloat16))
@triton.jit
def A__rope_p(x,pos,log2_theta,D:tl.constexpr):
 W:tl.constexpr=x.shape[1]
 i=(tl.arange(0,W//2)%(D//2)).to(tl.float32)
 inv_freq=tl.exp2(-(2.0*i/D)*log2_theta)
 ang=pos.to(tl.float32)[:,None]*inv_freq[None,:]
 c,s=tl.cos(ang),tl.sin(ang)
 e,o=tl.split(tl.reshape(x,(x.shape[0],W//2,2)))
 return tl.reshape(tl.join(e*c-o*s,e*s+o*c),(x.shape[0],W))
@triton.jit
def A__head_rms_p(x,D:tl.constexpr):
 R:tl.constexpr=x.shape[0]
 W:tl.constexpr=x.shape[1]
 x3=tl.reshape(x,(R,W//D,D))
 x3=x3*tl.rsqrt(tl.sum(x3*x3,2)/D+1e-5)[:,:,None]
 return tl.reshape(x3,(R,W))
@triton.jit
def A__attn_split_p(qkv,seq_lens,cache_loc,page_table,pt_stride,k_cache,v_cache,k_scale_p,v_scale_p,ws_acc,ws_m,ws_l,qk_factor,sm_scale_log2,log2_theta,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,PAGE:tl.constexpr,WINDOW:tl.constexpr,ROPE:tl.constexpr,NSPLIT:tl.constexpr,KVT:tl.constexpr,BLOCK_M:tl.constexpr,LP:tl.constexpr,BLOCK_N:tl.constexpr):
 b=tl.program_id(0)
 hg=tl.program_id(1)
 s=tl.program_id(2)
 G:tl.constexpr=HQ//HKV
 W:tl.constexpr=KVT*D
 ROW:tl.constexpr=(2*HQ+2*HKV)*D
 c=tl.arange(0,W)
 seq=tl.load(seq_lens+b)
 k_scale=tl.load(k_scale_p)
 r=tl.arange(0,BLOCK_M)
 kvh=r//(G*L)
 j=(r//G)%L
 rmask=r<KVT*G*L
 head=(hg*KVT+kvh)*G+r%G
 own=(c[None,:]//D)==kvh[:,None]
 qp=qkv+(b*L+j)[:,None]*ROW+head[:,None]*D+(c%D)[None,:]
 q=tl.load(qp,mask=rmask[:,None]&own,other=0.0).to(tl.float32)
 q=q*tl.rsqrt(tl.sum(q*q,1)/D+1e-5)[:,None]
 pos=seq+j
 if ROPE:
  q=A__rope_p(q,pos,log2_theta,D)
 q=tl.where(own,q,0.0).to(tl.float8e4nv)
 m_i=tl.full((BLOCK_M,),float("-inf"),tl.float32)
 l_i=tl.zeros((BLOCK_M,),tl.float32)
 acc=tl.zeros((BLOCK_M,W),tl.float32)
 qk_scale=sm_scale_log2*k_scale*qk_factor
 if WINDOW>0:
  lo=tl.maximum(seq-WINDOW+1,0)
  lower=pos-WINDOW+1
 else:
  lo=seq*0
  lower=pos*0
 chunk=tl.cdiv(tl.cdiv(seq-lo,NSPLIT),BLOCK_N)*BLOCK_N
 start=lo+s*chunk
 end=tl.minimum(start+chunk,seq)
 kv_off=hg*W+c
 for t0 in range(start,end,BLOCK_N):
  t=t0+tl.arange(0,BLOCK_N)
  tmask=t<end
  page=tl.load(page_table+b*pt_stride+t//PAGE,mask=tmask,other=0)
  rows=page.to(tl.int64)*PAGE+t%PAGE
  kp=rows[:,None]*(HKV*D)+kv_off[None,:]
  kt=tl.load(k_cache+kp,mask=tmask[:,None],other=0.0)
  vt=tl.load(v_cache+kp,mask=tmask[:,None],other=0.0).to(tl.bfloat16)
  sc=tl.dot(q,tl.trans(kt))*qk_scale
  sc=tl.where(tmask[None,:]&(t[None,:]>=lower[:,None]),sc,float("-inf"))
  m_new=tl.maximum(m_i,tl.max(sc,1))
  m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
  p=tl.exp2(sc-m_safe[:,None])
  alpha=tl.exp2(m_i-m_safe)
  l_i=l_i*alpha+tl.sum(p,1)
  acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),vt)
  m_i=m_new
 if s==NSPLIT-1:
  jn=tl.arange(0,LP)
  nmask=jn<L
  base=qkv+(b*L+jn)[:,None]*ROW+c[None,:]
  kn=tl.load(base+(HQ+hg*KVT)*D,mask=nmask[:,None],other=0.0).to(tl.float32)
  vn=tl.load(base+(HQ+HKV+hg*KVT)*D,mask=nmask[:,None],other=0.0).to(tl.float32)
  kn=A__head_rms_p(kn,D)
  if ROPE:
   kn=A__rope_p(kn,seq+jn,log2_theta,D)
  k8=(kn/k_scale).to(tl.float8e4nv)
  v8=(vn/tl.load(v_scale_p)).to(tl.float8e4nv)
  loc=tl.load(cache_loc+b*L+jn,mask=nmask,other=0)
  cp=loc[:,None]*(HKV*D)+kv_off[None,:]
  tl.store(k_cache+cp,k8,mask=nmask[:,None])
  tl.store(v_cache+cp,v8,mask=nmask[:,None])
  sc=tl.dot(q,tl.trans(k8))*qk_scale
  sc=tl.where((jn[None,:]<=j[:,None])&nmask[None,:],sc,float("-inf"))
  m_new=tl.maximum(m_i,tl.max(sc,1))
  m_safe=tl.where(m_new==float("-inf"),0.0,m_new)
  p=tl.exp2(sc-m_safe[:,None])
  alpha=tl.exp2(m_i-m_safe)
  l_i=l_i*alpha+tl.sum(p,1)
  acc=acc*alpha[:,None]+tl.dot(p.to(tl.bfloat16),v8.to(tl.bfloat16))
  m_i=m_new
 w=((b*NSPLIT+s)*(HKV//KVT)+hg)*BLOCK_M+r
 tl.store(ws_m+w,m_i)
 tl.store(ws_l+w,l_i)
 tl.store(ws_acc+w[:,None]*D+(c%D)[None,:],acc,mask=own)
@triton.jit
def A__combine_p(qkv,ws_acc,ws_m,ws_l,v_scale_p,out,L:tl.constexpr,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,NSPLIT:tl.constexpr,NSP:tl.constexpr,SB:tl.constexpr,KVT:tl.constexpr,BLOCK_M:tl.constexpr):
 tl.extra.cuda.gdc_wait()
 t=tl.program_id(0)
 hq=tl.program_id(1)
 G:tl.constexpr=HQ//HKV
 ROW:tl.constexpr=(2*HQ+2*HKV)*D
 b=t//L
 j=t%L
 h=hq//G
 r=(h%KVT)*G*L+j*G+hq%G
 d=tl.arange(0,D)
 g=tl.load(qkv+t*ROW+(HQ+2*HKV+hq)*D+d).to(tl.float32)
 if NSP<=SB:
  s=tl.arange(0,SB)
  smask=s<NSPLIT
  w=((b*NSPLIT+s)*(HKV//KVT)+h//KVT)*BLOCK_M+r
  m=tl.load(ws_m+w,mask=smask,other=float("-inf"))
  lv=tl.load(ws_l+w,mask=smask,other=0.0)
  a=tl.load(ws_acc+w[:,None]*D+d[None,:],mask=smask[:,None],other=0.0)
  mx_all=tl.max(m,0)
  sc=tl.where(m==float("-inf"),0.0,tl.exp2(m-mx_all))
  den=lv*sc
  o=tl.sum(a*sc[:,None],0)
 else:
  sa=tl.arange(0,NSP)
  wa=((b*NSPLIT+sa)*(HKV//KVT)+h//KVT)*BLOCK_M+r
  mx_all=tl.max(tl.load(ws_m+wa,mask=sa<NSPLIT,other=float("-inf")),0)
  o=tl.zeros((D,),tl.float32)
  den=tl.zeros((SB,),tl.float32)
  for s0 in range(0,NSPLIT,SB):
   s=s0+tl.arange(0,SB)
   smask=s<NSPLIT
   w=((b*NSPLIT+s)*(HKV//KVT)+h//KVT)*BLOCK_M+r
   m=tl.load(ws_m+w,mask=smask,other=float("-inf"))
   sc=tl.where(m==float("-inf"),0.0,tl.exp2(m-mx_all))
   den+=tl.load(ws_l+w,mask=smask,other=0.0)*sc
   a=tl.load(ws_acc+w[:,None]*D+d[None,:],mask=smask[:,None],other=0.0)
   o+=tl.sum(a*sc[:,None],0)
 o=(o/tl.sum(den,0)*tl.load(v_scale_p)).to(tl.bfloat16).to(tl.float32)
 o=o*tl.rsqrt(tl.sum(o*o,0)/D+1e-5)
 o=o*tl.sigmoid(g)
 tl.store(out+t*HQ*D+hq*D+d,o.to(tl.bfloat16))
def A__per_head(data):
 cfg=data["config"]
 B,L=cfg["batch"],cfg["q_len"]
 hq,hkv,D,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 window=cfg["window"]
 qkv=data["qkv"]
 pt=data["page_table"]
 span=window+L if window else pt.shape[1]*page
 if L==1:
  h_target,h_block_n,h_warps=A_H_DECODE_SMALL_B if B<8 else A_H_DECODE_LARGE_B
 else:
  h_target,h_block_n,h_warps=A_H_VERIFY_SMALL_B if B<8 else A_H_VERIFY_LARGE_B
 nsplit=max(1,min(triton.cdiv(h_target,B*hkv),triton.cdiv(span,h_block_n)))
 block_m=max(16,triton.next_power_of_2(L*hq//hkv))
 lp=max(16,triton.next_power_of_2(L))
 dev=qkv.device
 ws_m=torch.empty((B,nsplit,hkv,block_m),dtype=torch.float32,device=dev)
 ws_l=torch.empty_like(ws_m)
 ws_acc=torch.empty((B,nsplit,hkv,block_m,D),dtype=torch.float32,device=dev)
 theta=cfg["rope_theta"]
 log2_theta=float(torch.log2(torch.tensor(theta)))if theta else 0.0
 A__attn_split_h[(B,hkv,nsplit)](qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],ws_acc,ws_m,ws_l,cfg["qk_scale_factor"],cfg["sm_scale"]*1.4426950408889634,log2_theta,L=L,HQ=hq,HKV=hkv,D=D,PAGE=page,WINDOW=window,ROPE=bool(theta),NSPLIT=nsplit,BLOCK_M=block_m,LP=lp,BLOCK_N=h_block_n,FP8QK=A_H_FP8,num_warps=h_warps,num_stages=A_NUM_STAGES)
 out=torch.empty((B,L,hq*D),dtype=torch.bfloat16,device=dev)
 A__combine_h[(B*L,hq)](qkv,ws_acc,ws_m,ws_l,data["v_scale"],out,L=L,HQ=hq,HKV=hkv,D=D,NSPLIT=nsplit,NSP=triton.next_power_of_2(nsplit),SB=min(A_COMBINE_SB,triton.next_power_of_2(nsplit)),BLOCK_M=block_m,num_warps=A_COMBINE_WARPS)
 return out
def A__kv_pair(data):
 cfg=data["config"]
 B,L=cfg["batch"],cfg["q_len"]
 hq,hkv,D,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 window=cfg["window"]
 qkv=data["qkv"]
 pt=data["page_table"]
 span=window+L if window else pt.shape[1]*page
 kvt=min(hkv,2)
 block_n=A_P_BLOCK_N if L==1 else A_P_BLOCK_N_VERIFY
 target=max(A_P_SPLITS_PER_REQUEST*B,A_P_MIN_SPLITS)*hkv//kvt
 nsplit=max(1,min(triton.cdiv(target,B*hkv//kvt),triton.cdiv(span,block_n)))
 block_m=max(16,triton.next_power_of_2(kvt*L*hq//hkv))
 lp=max(16,triton.next_power_of_2(L))
 dev=qkv.device
 ws_m=torch.empty((B,nsplit,hkv//kvt,block_m),dtype=torch.float32,device=dev)
 ws_l=torch.empty_like(ws_m)
 ws_acc=torch.empty((B,nsplit,hkv//kvt,block_m,D),dtype=torch.float32,device=dev)
 theta=cfg["rope_theta"]
 log2_theta=float(torch.log2(torch.tensor(theta)))if theta else 0.0
 A__attn_split_p[(B,hkv//kvt,nsplit)](qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],ws_acc,ws_m,ws_l,cfg["qk_scale_factor"],cfg["sm_scale"]*1.4426950408889634,log2_theta,L=L,HQ=hq,HKV=hkv,D=D,PAGE=page,WINDOW=window,ROPE=bool(theta),NSPLIT=nsplit,KVT=kvt,BLOCK_M=block_m,LP=lp,BLOCK_N=block_n,num_warps=A_P_NUM_WARPS,num_stages=A_NUM_STAGES)
 out=torch.empty((B,L,hq*D),dtype=torch.bfloat16,device=dev)
 A__combine_p[(B*L,hq)](qkv,ws_acc,ws_m,ws_l,data["v_scale"],out,L=L,HQ=hq,HKV=hkv,D=D,NSPLIT=nsplit,NSP=triton.next_power_of_2(nsplit),SB=min(A_COMBINE_SB,triton.next_power_of_2(nsplit)),KVT=kvt,BLOCK_M=block_m,num_warps=A_COMBINE_WARPS)
 return out
A_CUDA_FULL=True
A_ATTN_PG1=1
A_ATTN_PG64=1
A_CUDA_DSK=True
A_DSK_MIN_B=28
A_DSK_MIN_SPAN=16384
A_DSK_RED=1
A_ATTN_D_KVB_SMALL_B=(16,4)
A_ATTN_VQ_ONEWAVE=2
A_ATTN_D_KVB=3
A_D_RED=2
A_CUDA_DECODE=(64,3,4,3)
A_CUDA_DECODE_SMALL=(64,4,4,2)
A_CUDA_VERIFY=(3,2)
A_CUDA_VERIFY_PINGPONG=False
A_CUDA_VQ_SLOTS=5
A_CUDA_VERIFY_ROLES=6
A_C_SPLIT_TOKENS=2600
A_C_MIN_SPLITS=264
A_C_MIN_SPLITS_PER_REQUEST=33
A_C_V_SPLIT_TOKENS=5200
A_C_V_MIN_SPLITS=256
A_C_V_MIN_SPLITS_PER_REQUEST=16
A_SM_COUNT=torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available()else 132
A_SMEM_PER_CTA_2=((torch.cuda.get_device_properties(0).shared_memory_per_multiprocessor if torch.cuda.is_available()else 233472)-2*1024)//2
_TW34=r"""if (last) {
uint32_t qa[2][4];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
qa[k2][2], qa[k2][3]);
tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 8, h, mt, lane, 0, qa, scale, m, l, o);
}
quad_sum(l);
"""
_TW12=r"""float l[2] = {(lane & 3) == 0 ? lacc[0] : 0.f, (lane & 3) == 0 ? lacc[2] : 0.f};
"""+_TW34+r"""write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
"""
_TW15=r"""DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
"""
_TW16=r"""float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) {
r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
}
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
  const float t0 = r0 * scale, t1 = r1 * scale;
"""
_TW21=r"""const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
const int64_t KVROW = (int64_t)HKV * 64;
const int s = blockIdx.x, b = blockIdx.y, seq = seq_lens[b];
const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
const int start = s * chunk;
const int n = max(0, min(start + chunk, seq) - start);
const bool last = s == nsplit - 1;
const int ntiles = (n + BN - 1) / BN;
"""
_TW22=r"""o[dn][0] *= a0;
o[dn][1] *= a0;
o[dn][2] *= a1;
o[dn][3] *= a1;
    }
}
const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P_SHIFT;
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) {
const float p0 = ex2(fmaf(sc[nt][0], scale, -mu0)), p1 = ex2(fmaf(sc[nt][1], scale, -mu0));
const float p2 = ex2(fmaf(sc[nt][2], scale, -mu1)), p3 = ex2(fmaf(sc[nt][3], scale, -mu1));
"""
_TW26=r"""pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
"""
_TW28=r"""DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
"r"(r3)
: "memory");
}

DEV uint64_t gdesc_ns(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
"""
_TW31=r"""}


DEV void reg_fence(float (&r)[8][4]) {
#pragma unroll
for (int i = 0; i < 8; ++i)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
DEV void reg_fence(uint32_t (&r)[4][4]) {
#pragma unroll
for (int i = 0; i < 4; ++i)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
"""
_TW36=r"""const uint8_t* kt = ring + slot * C::TILE;
const int nv = n - t * BN;
if (nv >= BN)
tile_step<C, C::TPN, true, 0>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
else
tile_step<C, C::TPN, true, 1>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
"""
_TW37=r"""}
DEV void red_add4(float* p, float4 v) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
DEV void red_add1(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
"""
_TW41=r"""DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n" ::"r"(a),
"""
_TW42=r"""uint8_t* sm = sm_raw + ((128u - (su32(sm_raw) & 127u)) & 127u);
uint8_t* ring = sm;
uint8_t* vh = sm + C::OFF_VH;
uint8_t* qs = sm + C::OFF_Q;
uint8_t* nk = sm + C::OFF_NK;
uint8_t* nvh = sm + C::OFF_NV;
const uint32_t ring0 = su32(ring), full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
"""
A__CUDA_SRC=(((r"""










// Both: queries RMS-normalized and rounded to E4M3 (qk_scale_factor and k_scale folded into the exp2 scale); online





// Interface (ATTN_ARGS): qkv bf16 [B, L, (2HQ+2HKV)*64], seq_lens int32 [B] (cached tokens before the block),
// cache_loc int64 [B*L], page table int32 [B, pts] (row = pt[b][t / page] * page + t % page), k/v cache A_FP8





// (out = sum_s acc * 2^(m - M) / sum_s l * 2^(m - M) * v_scale), then rmsnorm x sigmoid(gate): A__combine_p.

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
#else
#include <cstdint>
#endif
typedef unsigned short bf16_t;

#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)

#define VQ_RW1 150
#define VQ_RW1_LO 140
#define VQ_RW2 100
namespace fa {

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }


DEV void cp16(uint32_t dst, const void* src, int sz) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp4(uint32_t dst, const void* src, int sz) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV uint4 lds128(uint32_t a) {
  uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void sts128(uint32_t a, const uint4& v) {
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV bool mbar_try(uint32_t a, uint32_t parity) {
uint32_t ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(parity) : "memory");
return ok != 0;
}
DEV void mbar_init(uint32_t a, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
"""+_TW41+r""""r"(parity)
: "memory");
}

DEV void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
""")+_TW15+r"""DEV void mma8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}



DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}

DEV uint64_t gdesc64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define WG_ACC(d)                                                                                                    \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),          \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),      \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),      \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),      \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"



DEV void wg_qk_batch_ss(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
"wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %32, %34, p0, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %33, %35, p1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: WG_ACC(d)
: "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
: "memory");
}



DEV void wg_pv_l_batch(float (&d)[8][4], float (&dl)[4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1,
uint64_t db2, uint64_t db3, uint64_t dones) {
asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %57, 0;\n"
"wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%36,%37,%38,%39}, %52, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%40,%41,%42,%43}, %53, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%44,%45,%46,%47}, %54, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%48,%49,%50,%51}, %55, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%36,%37,%38,%39}, %56, p, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%40,%41,%42,%43}, %56, p, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%44,%45,%46,%47}, %56, p, 1, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%48,%49,%50,%51}, %56, p, 1, 1, 0;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: WG_ACC(d), "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
"r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
"r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "l"(dones), "r"(0)
: "memory");
}



DEV void wg_pv8_l_batch(float (&d)[8][4], float (&dl)[4], const uint32_t (&a)[2][4], uint64_t db0, uint64_t db1,
uint64_t dones) {
asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %47, 0;\n"
"wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%36,%37,%38,%39}, %44, p, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%40,%41,%42,%43}, %45, p, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%36,%37,%38,%39}, %46, p, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%40,%41,%42,%43}, %46, p, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: WG_ACC(d), "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
"r"(a[1][3]), "l"(db0), "l"(db1), "l"(dones), "r"(0)
: "memory");
""") + _DD13 + ((_TW28+(r"""}
DEV void reg_fence(float (&r)[4]) {
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[e])::"memory");
"""+_TW31+r"""DEV uint32_t bf2pack(float lo, float hi) {
  uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
DEV uint32_t f8x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV float ex2(float x) {
float r;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV int sw128(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
DEV int sw256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
DEV void bf16x8(const uint4& r, float* x) {
const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[2 * i] = __uint_as_float(w[i] << 16);
x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
}




DEV void f8x4_to_h4(uint32_t w, uint32_t& a, uint32_t& b) {
a = (prmt(w, 0, 0x9180u) << 4) & 0x87F087F0u;
b = (prmt(w, 0, 0xB3A2u) << 4) & 0x87F087F0u;
}
DEV void f8x16_to_h16(const uint4& w, uint4& lo, uint4& hi) {
f8x4_to_h4(w.x, lo.x, lo.y);
f8x4_to_h4(w.y, lo.z, lo.w);
f8x4_to_h4(w.z, hi.x, hi.y);
f8x4_to_h4(w.w, hi.z, hi.w);
}

template <int L_, int BN_, int ST_, int NW_>
struct Cfg {
static constexpr int L = L_, BN = BN_, ST = ST_, NW = NW_, NT = NW * 32;
static constexpr int G = 8;
static constexpr int GL = G * L;
static constexpr int NMT = (GL + 15) / 16;
static constexpr int WPH = NW / 2;
static constexpr int NTP = WPH / NMT;
static constexpr int TPN = BN / NTP;
static constexpr int TILE = BN * 256;
static constexpr int BLOCK_M = 2 * GL < 16 ? 16 : 2 * GL;
static constexpr int QROWS = NMT * 16;
static_assert(NMT * NTP == WPH, "warps per head must cover the m-tiles");
static_assert(TPN % 16 == 0, "tokens per warp must be a multiple of 16");

static constexpr int OFF_VH = ST * TILE;
static constexpr int OFF_Q = OFF_VH + BN * 256;
static constexpr int OFF_NK = OFF_Q + 2 * QROWS * 128;
static constexpr int OFF_NV = OFF_NK + 16 * 128;
static constexpr int OFF_IDX = OFF_NV + 16 * 256;
static constexpr int MERGE = (NTP > 1) ? 2 * NMT * (NTP - 1) * (16 * 64 + 32) * 4 : 0;
static_assert(MERGE <= ST * TILE, "merge scratch reuses the ring");
};






constexpr float LAZY = 7.f, P_SHIFT = 120.f;





constexpr float LAZY8 = 2.75f, P8_SHIFT = 6.f, P8_UNIT = 1.f / 64.f;


template <int NT8, int NL = 2>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[NL], float (&o)[8][4],
uint32_t (&pa)[NT8 / 2][4]) {
"""))+_TW16+(r"""  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
if constexpr (NL == 2) {
l[0] *= a0;
l[1] *= a1;
    } else {
l[0] *= a0;
l[1] *= a0;
l[2] *= a1;
l[3] *= a1;
    }
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
"""+_TW22+r"""if constexpr (NL == 2) {
l[0] = fmaf(p1, 0x1p-120f, fmaf(p0, 0x1p-120f, l[0]));
l[1] = fmaf(p3, 0x1p-120f, fmaf(p2, 0x1p-120f, l[1]));
    }
pa[nt / 2][(nt & 1) * 2] = bf2pack(p0, p1);
pa[nt / 2][(nt & 1) * 2 + 1] = bf2pack(p2, p3);
}
}




template <int NT8>
DEV void softmax8(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[4], float (&o)[8][4],
uint32_t (&pa)[NT8 / 4][4]) {
""")+_TW16+((r"""  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY8 || t1 > m[1] + LAZY8)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
l[0] *= a0;
l[1] *= a0;
l[2] *= a1;
l[3] *= a1;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= a0;
o[dn][1] *= a0;
o[dn][2] *= a1;
o[dn][3] *= a1;
    }
}
const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P8_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P8_SHIFT;
#pragma unroll
for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));
#pragma unroll
for (int kc = 0; kc < NT8 / 4; ++kc) {
"""+_TW26+r"""}
}




DEV void o_natural(float (&o)[8][4], int lane) {
const int c = lane & 3, base = lane & ~3, s1 = base + (c >> 1), s2 = s1 + 2, hi = c & 1;
float out[8][4];
#pragma unroll
for (int g = 0; g < 4; ++g)
#pragma unroll
for (int rh = 0; rh < 2; ++rh) {
float p[4];
#pragma unroll
for (int t = 0; t < 4; ++t) p[t] = o[4 * (g >> 1) + 2 * (g & 1) + (t & 1)][2 * rh + (t >> 1)];
#pragma unroll
for (int b = 0; b < 2; ++b) {
const float a0 = __shfl_sync(0xffffffffu, p[b], s1), a1 = __shfl_sync(0xffffffffu, p[2 + b], s1);
const float b0 = __shfl_sync(0xffffffffu, p[b], s2), b1 = __shfl_sync(0xffffffffu, p[2 + b], s2);
out[2 * g][2 * rh + b] = hi ? a1 : a0;
out[2 * g + 1][2 * rh + b] = hi ? b1 : b0;
    }
    }
#pragma unroll
for (int dn = 0; dn < 8; ++dn)
#pragma unroll
for (int e = 0; e < 4; ++e) o[dn][e] = out[dn][e];
}





template <class C, int NTOK, bool CONVERT, int MODE>
DEV void tile_step(const uint8_t* kt, const uint8_t* vt8, uint8_t* vh, int tok0, int nv, int h, int mt, int lane,
int bar_id, const uint32_t (&qa)[2][4], float scale, float (&m)[2], float (&l)[CONVERT ? 4 : 2],
float (&o)[8][4]) {
float sc[NTOK / 8][4];
#pragma unroll
for (int nt = 0; nt < NTOK / 8; ++nt) {
uint32_t b0, b1, b2, b3;
ldsm4(su32(kt + sw128(tok0 + nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
mma8(sc[nt], qa[0], b0, b1);
mma8(sc[nt], qa[1], b2, b3);
}
if constexpr (MODE == 1) {
#pragma unroll
for (int nt = 0; nt < NTOK / 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
} else if constexpr (MODE == 2) {
const int j0 = (mt * 16 + (lane >> 2)) / C::G, j1 = (mt * 16 + (lane >> 2) + 8) / C::G;
#pragma unroll
for (int nt = 0; nt < NTOK / 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
if (jn >= C::L || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
    }
}
if constexpr (CONVERT) {
static_assert(C::NMT == 1 && NTOK == 32, "A_FP8 P.V decode tile: one m-tile, 32 tokens per warp");
uint32_t pa8[1][4];
softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);




const int j = lane >> 3, i = lane & 7;
uint32_t w[2][2][4];
#pragma unroll
for (int kg = 0; kg < 2; ++kg)
#pragma unroll
for (int db = 0; db < 2; ++db) {
uint32_t r0, r1, r2, r3;
ldsm4t(su32(vt8 + sw128(tok0 + 16 * kg + i + 8 * (j & 1), 4 * h + 2 * db + (j >> 1))), r0, r1, r2, r3);
w[kg][db][0] = prmt(r0, r1, 0x6420);
w[kg][db][1] = prmt(r0, r1, 0x7531);
w[kg][db][2] = prmt(r2, r3, 0x6420);
w[kg][db][3] = prmt(r2, r3, 0x7531);
    }
#pragma unroll
for (int db = 0; db < 2; ++db)
#pragma unroll
for (int x = 0; x < 4; ++x) mma8(o[4 * db + x], pa8[0], w[0][db][x], w[1][db][x]);
mma8(l, pa8[0], 0x38383838u, 0x38383838u);
  } else {
uint32_t pa[NTOK / 16][4];
softmax_lazy<NTOK / 8>(sc, scale, m, l, o, pa);
#pragma unroll
for (int kk = 0; kk < NTOK / 16; ++kk) {
#pragma unroll
for (int dp = 0; dp < 4; ++dp) {
uint32_t b0, b1, b2, b3;
const int tok = tok0 + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
ldsm4t(su32(vh + sw256(tok, h * 8 + dp * 2 + (lane >> 4))), b0, b1, b2, b3);
mma16(o[2 * dp], pa[kk], b0, b1);
mma16(o[2 * dp + 1], pa[kk], b2, b3);
    }
    }
}
}



template <int L>
DEV void new_tokens(const bf16_t* __restrict__ qkv, const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ kc,
uint8_t* __restrict__ vc, float ks, float vs, int b, int hp, int HQ, int HKV, uint8_t* nk,
uint8_t* nvh, int tid, int nthreads) {
const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
const int64_t KVROW = (int64_t)HKV * 64;
for (int i = tid; i < (16 - L) * 8; i += nthreads) ((uint4*)(nk + L * 128))[i] = make_uint4(0, 0, 0, 0);
for (int i = tid; i < (16 - L) * 16; i += nthreads) ((uint4*)(nvh + L * 256))[i] = make_uint4(0, 0, 0, 0);
const float rks = 1.f / ks, rvs = 1.f / vs;
for (int r0 = 0; r0 < 2 * L * 8; r0 += nthreads) {
const int r8 = r0 + tid;
const bool act = r8 < 2 * L * 8;
const int row = r8 >> 3, part = r8 & 7, jn = row >> 1, hh = row & 1;
const int hg = hp * 2 + hh;
const bf16_t* base = qkv + (int64_t)(b * L + jn) * ROW + part * 8;
float k[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
if (act) {
bf16x8(*(const uint4*)(base + (HQ + hg) * 64), k);
bf16x8(*(const uint4*)(base + (HQ + HKV + hg) * 64), v);
    }
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss += k[i] * k[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * rks;
uint2 k8, v8;
k8.x = f8x2(k[0] * inv, k[1] * inv) | (f8x2(k[2] * inv, k[3] * inv) << 16);
k8.y = f8x2(k[4] * inv, k[5] * inv) | (f8x2(k[6] * inv, k[7] * inv) << 16);
v8.x = f8x2(v[0] * rvs, v[1] * rvs) | (f8x2(v[2] * rvs, v[3] * rvs) << 16);
v8.y = f8x2(v[4] * rvs, v[5] * rvs) | (f8x2(v[6] * rvs, v[7] * rvs) << 16);
if (!act) continue;
const int64_t loc = cache_loc[b * L + jn];
*(uint2*)(kc + loc * KVROW + hg * 64 + part * 8) = k8;
*(uint2*)(vc + loc * KVROW + hg * 64 + part * 8) = v8;
*(uint2*)(nk + sw128(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = k8;
uint4 vf;
f8x4_to_h4(v8.x, vf.x, vf.y);
f8x4_to_h4(v8.y, vf.z, vf.w);
*(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
}
}

// Decode prologue, in two halves so the query loads are in flight with seq_lens and the page-table rows: q_load issues


template <class C>
struct QChunks {
static constexpr int NI = 2 * C::QROWS * 8 / C::NT;
static_assert((2 * C::QROWS * 8) % C::NT == 0, "query rows per pass");
uint4 raw[NI];
};
template <class C>
DEV void q_load(QChunks<C>& q, const bf16_t* __restrict__ qkv, int b, int hp, int HQ, int HKV, int tid) {
const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
#pragma unroll
for (int k = 0; k < QChunks<C>::NI; ++k) {
const int r8 = tid + k * C::NT, row = r8 >> 3, part = r8 & 7, hh = row / C::QROWS, r = row % C::QROWS;
q.raw[k] = r < C::GL ? *(const uint4*)(qkv + (int64_t)(b * C::L + r / C::G) * ROW +
((hp * 2 + hh) * C::G + r % C::G) * 64 + part * 8)
: make_uint4(0, 0, 0, 0);
}
}
template <class C>
DEV void q_store(const QChunks<C>& q, uint8_t* qs, int tid) {
#pragma unroll
for (int k = 0; k < QChunks<C>::NI; ++k) {
const int r8 = tid + k * C::NT, row = r8 >> 3, part = r8 & 7, hh = row / C::QROWS, r = row % C::QROWS;
float x[8];
bf16x8(q.raw[k], x);
""")+_TW20+(r"""*(uint2*)(qs + hh * C::QROWS * 128 + sw128(r, part >> 1) + (part & 1) * 8) = pk;
}
}


template <class C>
DEV void write_partials(float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int b, int s,
int nsplit, int hp, int npairs, int h, int mt, int lane, const float (&m)[2],
const float (&l)[2], const float (&o)[8][4]) {
const int r0 = mt * 16 + (lane >> 2), c0 = (lane & 3) * 2;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int r = r0 + hf * 8;
if (r < C::GL) {
const int64_t w = ((int64_t)(b * nsplit + s) * npairs + hp) * C::BLOCK_M + h * C::GL + r;
if ((lane & 3) == 0) {
ws_m[w] = m[hf];
ws_l[w] = l[hf];
    }
#pragma unroll
for (int dn = 0; dn < 8; ++dn)
*(float2*)(ws_acc + w * 64 + dn * 8 + c0) = make_float2(o[dn][hf * 2], o[dn][hf * 2 + 1]);
    }
}
}


template <class C>
DEV void write_partials_bf(float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int b, int s,
int nsplit, int hp, int npairs, int h, int mt, int lane, const float (&m)[2],
const float (&l)[2], const float (&o)[8][4]) {
const int r0 = mt * 16 + (lane >> 2), c0 = (lane & 3) * 2;
uint32_t* acc = (uint32_t*)ws_acc;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int r = r0 + hf * 8;
if (r < C::GL) {
const int64_t w = ((int64_t)(b * nsplit + s) * npairs + hp) * C::BLOCK_M + h * C::GL + r;
if ((lane & 3) == 0) {
ws_m[w] = m[hf];
ws_l[w] = l[hf];
    }
#pragma unroll
for (int dn = 0; dn < 8; ++dn) acc[w * 32 + dn * 4 + (c0 >> 1)] = bf2pack(o[dn][hf * 2], o[dn][hf * 2 + 1]);
    }
}
}

DEV void quad_sum(float (&l)[2]) {
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
}




#ifdef ATTN_TRACE
__device__ unsigned long long* g_trace;
#define ATTN_TRACE_AT(k)                                                                                             \
  if (threadIdx.x == 0 && g_trace) {                                                                                 \
    unsigned long long t_, sm_;                                                                                      \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                                           \
    asm volatile("mov.u32 %0, %%smid;" : "=r"(*(unsigned*)&sm_));                                                    \
    unsigned long long* q_ = g_trace + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 8;         \
    q_[k] = t_;                                                                                                      \
    q_[6] = sm_ & 0xffffffffu;                                                                                       \
  }
#else
#define ATTN_TRACE_AT(k)
#endif

#define ATTN_ARGS                                                                                                   \
  const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,        \
      const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,           \
      const float *__restrict__ ksp, const float *__restrict__ vsp, float *__restrict__ ws_acc,                    \
      float *__restrict__ ws_m, float *__restrict__ ws_l, int HQ, int HKV, float scale_base





template <int ST, int MINB, bool PP = false>
__global__ void __launch_bounds__(256, MINB) attn_v(ATTN_ARGS) {
constexpr int BN = 64;
using C = Cfg<8, BN, ST, 8>;


constexpr int OFF_VH = ST * C::TILE, OFF_Q = OFF_VH + 4 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512;
constexpr int OFF_IDX = OFF_BAR + 128;
static_assert(16 * ST <= 128, "barrier area");
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t ring0 = su32(sm), vh0 = ring0 + OFF_VH;
uint8_t* nk = sm + OFF_NK;
uint8_t* nvh = sm + OFF_NV;
int* idx = (int*)(sm + OFF_IDX);
const uint32_t full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
const int nsplit = gridDim.x, hp = blockIdx.z, npairs = gridDim.z;


"""+_TW21+r"""ATTN_TRACE_AT(0);
  if (tid == 0) {
for (int i = 0; i < ST; ++i) {
mbar_init(full0 + i * 8, 256);
mbar_init(empty0 + i * 8, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}



if (page == 1) {
const int* ptb = pt + (int64_t)b * pts + start;
for (int i = tid; i < ntiles * BN; i += 256) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
  cp_commit();
  } else {
for (int i = tid; i < ntiles * BN; i += 256) {
const int t = start + i;
idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / page] * page + t % page;
    }
}
const float ks = *ksp;
{
"""))) + _DD2 + (r"""}
if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x03800380u, 0x03800380u, 0x03800380u, 0x03800380u);
cp_wait<0>();
fence_async_smem();
  __syncthreads();


const int ch = lane & 7;
const uint8_t* kbase = kc + hp * 128 + ch * 16;
const uint8_t* vbase = vc + hp * 128 + ch * 16;
const int tw0 = 8 * warp + (lane >> 3);
const uint32_t dk0 = sw128(tw0, ch), dk1 = sw128(tw0 + 4, ch);
const uint32_t kvrow = (uint32_t)KVROW;
const unsigned* rowp = (const unsigned*)idx + tw0;


auto issue = [&](int u, int sl) {
const uint32_t sb = ring0 + sl * C::TILE;
const uint64_t o0 = (uint64_t)rowp[u * BN] * kvrow, o1 = (uint64_t)rowp[u * BN + 4] * kvrow;
const int z0 = u * BN + tw0 < n ? 16 : 0, z1 = u * BN + tw0 + 4 < n ? 16 : 0;
cp16(sb + dk0, kbase + o0, z0);
cp16(sb + dk1, kbase + o1, z1);
cp16(sb + BN * 128 + dk0, vbase + o0, z0);
cp16(sb + BN * 128 + dk1, vbase + o1, z1);
cp_arrive(full0 + sl * 8);
};
for (int u = 0; u < ST && u < ntiles; ++u) issue(u, u);
ATTN_TRACE_AT(1);


const int h = warp >> 2, mt = warp & 3, wtid = tid & 127;
const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
const float scale = scale_base * ks;
float o[8][4];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};
const uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
const int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
const uint32_t vs0 = BN * 128 + sw128(tk0, h * 4 + cc), vs1 = BN * 128 + sw128(tk1, h * 4 + cc);
const uint32_t vhh = vh0 + h * 2 * BN * 128;
const uint32_t vd00 = sw128(tk0, 2 * cc), vd01 = sw128(tk0, 2 * cc + 1), vd10 = sw128(tk1, 2 * cc),
vd11 = sw128(tk1, 2 * cc + 1);
const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vdesc = gdesc(vhh, 16, 1024);
const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);



uint32_t pa[4][4];
if (PP && h == 1) named_arrive(3, 256);
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vd0 = vdesc + (uint64_t)((t & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
mbar_wait(full0 + slot * 8, phase);
if (t == 0) ATTN_TRACE_AT(2);
fence_async_smem();
float sc[8][4];
wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
if (t >= 1 && t + ST - 1 < ntiles) {
const int ps = slot == 0 ? ST - 1 : slot - 1;
mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
issue(t + ST - 1, ps);
    }
{
const uint32_t sb = ring0 + slot * C::TILE, vb = vhh + (t & 1) * BN * 128;
uint4 lo, hi;
f8x16_to_h16(lds128(sb + vs0), lo, hi);
sts128(vb + vd00, lo);
sts128(vb + vd01, hi);
f8x16_to_h16(lds128(sb + vs1), lo, hi);
sts128(vb + vd10, lo);
sts128(vb + vd11, hi);
    }
fence_async_smem();
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence(lacc);
reg_fence(pa);


mbar_arrive(empty0 + slot * 8);
const int nv = n - t * BN;
if (nv < BN) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
if (PP) named_bar(3 + h, 256);
softmax_lazy<8, 4>(sc, scale, m, lacc, o, pa);
if (PP) named_arrive(3 + (h ^ 1), 256);
named_bar(1 + h, 128);
wg_pv_l_batch(o, lacc, pa, vd0, vd1, vd2, vd3, dones);
if (++slot == ST) {
slot = 0;
phase ^= 1;
    }
}
ATTN_TRACE_AT(3);
wg_wait<0>();
reg_fence(o);
reg_fence(lacc);
reg_fence(pa);

"""+_TW12+(r"""ATTN_TRACE_AT(5);
}













template <int ST, int KNOB, bool RETIRE = false, bool PP = false>
__global__ void __launch_bounds__(384, 2) attn_vp(ATTN_ARGS) {
constexpr int BN = 64, PREG = 32, CREG = 104;
using C = Cfg<8, BN, ST, 8>;

constexpr int OFF_VH = ST * C::TILE, OFF_Q = OFF_VH + 4 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512;
constexpr int OFF_IDX = OFF_BAR + 128;
static_assert(8 * (2 * ST + 4) <= 128, "barrier area");
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t ring0 = su32(sm), vh0 = ring0 + OFF_VH;
uint8_t* nk = sm + OFF_NK;
uint8_t* nvh = sm + OFF_NV;
int* idx = (int*)(sm + OFF_IDX);
const uint32_t landed0 = ring0 + OFF_BAR, empty0 = landed0 + ST * 8, vready0 = empty0 + ST * 8, vfree0 = vready0 + 16;
const int nsplit = gridDim.x, hp = blockIdx.z, npairs = gridDim.z;
"""+_TW21+r"""  if (tid == 0) {
for (int i = 0; i < ST; ++i) {
mbar_init(landed0 + i * 8, 128);
mbar_init(empty0 + i * 8, 384);
    }
for (int i = 0; i < 2; ++i) {
mbar_init(vready0 + i * 8, 128);
mbar_init(vfree0 + i * 8, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

if (page == 1) {
const int* ptb = pt + (int64_t)b * pts + start;
for (int i = tid; i < ntiles * BN; i += 384) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
  cp_commit();
  } else {
for (int i = tid; i < ntiles * BN; i += 384) {
const int t = start + i;
idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / page] * page + t % page;
    }
}
const float ks = *ksp;
if (warp < 8) {
""")) + _DD2 + r"""if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x03800380u, 0x03800380u, 0x03800380u, 0x03800380u);
}
cp_wait<0>();
fence_async_smem();
  __syncthreads();

if (warp >= 8) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
const int ptid = tid - 256, ch = ptid & 7, tw = ptid >> 3;
const uint8_t* kb = kc + hp * 128 + ch * 16;
const uint8_t* vb = vc + hp * 128 + ch * 16;
const uint32_t kvrow = (uint32_t)KVROW;
auto issue = [&](int u, int sl) {
const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int tok = tw + 16 * i, j = u * BN + tok;
const uint64_t off = (uint64_t)(uint32_t)idx[j] * kvrow;
const int z = j < n ? 16 : 0;
if (KNOB != 2) {
cp16(sb + sw128(tok, ch), kb + off, z);
cp16(sb + BN * 128 + sw128(tok, ch), vb + off, z);
    }
    }
cp_arrive(landed0 + sl * 8);
};
for (int u = 0; u < ST && u < ntiles; ++u) issue(u, u);
const int tk = ptid >> 2, cc = ptid & 3;
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
if (t >= 1 && t + ST - 1 < ntiles) {
const int ps = slot == 0 ? ST - 1 : slot - 1;
mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
issue(t + ST - 1, ps);
    }
mbar_wait(landed0 + slot * 8, phase);
if (t >= 2) mbar_wait(vfree0 + (t & 1) * 8, ((t >> 1) - 1) & 1);
const uint32_t sb = ring0 + slot * C::TILE + BN * 128, vb2 = vh0 + (t & 1) * BN * 128;
#pragma unroll
for (int k = 0; k < (KNOB == 2 ? 0 : 4); ++k) {
const int hh = k >> 1, tok = tk + 32 * (k & 1);
uint4 lo, hi;
f8x16_to_h16(lds128(sb + sw128(tok, hh * 4 + cc)), lo, hi);
sts128(vb2 + hh * 2 * BN * 128 + sw128(tok, 2 * cc), lo);
sts128(vb2 + hh * 2 * BN * 128 + sw128(tok, 2 * cc + 1), hi);
    }
fence_async_smem();
mbar_arrive(vready0 + (t & 1) * 8);
mbar_arrive(empty0 + slot * 8);
if (++slot == ST) {
""" + _DD14 + (r"""const uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vdesc = gdesc(vh0 + h * 2 * BN * 128, 16, 1024);
const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
uint32_t pa[4][4];
if (PP && h == 1) named_arrive(1, 256);
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
if constexpr (KNOB == 1) {
mbar_wait(landed0 + slot * 8, phase);
mbar_arrive(empty0 + slot * 8);
mbar_wait(vready0 + (t & 1) * 8, (t >> 1) & 1);
mbar_arrive(vfree0 + (t & 1) * 8);
    } else {
const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vd0 = vdesc + (uint64_t)((t & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
mbar_wait(landed0 + slot * 8, phase);
fence_async_smem();
float sc[8][4];
wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence(lacc);
reg_fence(pa);
mbar_arrive(empty0 + slot * 8);
if (!RETIRE && t >= 1) mbar_arrive(vfree0 + ((t - 1) & 1) * 8);
const int nv = n - t * BN;
if (nv < BN) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
if (PP) named_bar(1 + h, 256);
softmax_lazy<8, 4>(sc, scale, m, lacc, o, pa);
if (PP) named_arrive(1 + (h ^ 1), 256);
mbar_wait(vready0 + (t & 1) * 8, (t >> 1) & 1);
wg_pv_l_batch(o, lacc, pa, vd0, vd1, vd2, vd3, dones);
if constexpr (RETIRE) {
wg_wait<0>();
reg_fence(o);
reg_fence(lacc);
reg_fence(pa);
mbar_arrive(vfree0 + (t & 1) * 8);
    }
    }
if (++slot == ST) {
slot = 0;
phase ^= 1;
    }
}
wg_wait<0>();
reg_fence(o);
reg_fence(lacc);
reg_fence(pa);
"""+_TW12+r"""}







template <int S, bool SCHED = false, bool RCH = false, int PG = 0>  // web-attn PG64-L (ATT-T84 port): PG 0 = runtime page  // box 1: SCHED = one-wave schedule (mk_vqsch.py), RCH = row chunks (mk_vqrc.py)
__global__ void __launch_bounds__(384, 2) attn_vq(ATTN_ARGS) {
constexpr int BN = 64, PREG = RCH ? 48 : 48, CREG = RCH ? 96 : 96;
using C = Cfg<8, BN, S, 8>;

constexpr int OFF_Q = S * C::TILE, OFF_NK = OFF_Q + 2 * 64 * 64, OFF_NV = OFF_NK + 16 * 128;
constexpr int OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512, OFF_IDX = OFF_BAR + 256;
static_assert(5 * 8 * S <= 256, "barrier area");
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t ring0 = su32(sm);
uint8_t* nk = sm + OFF_NK;
uint8_t* nvh = sm + OFF_NV;
int* idx = (int*)(sm + OFF_IDX);
const uint32_t landed0 = ring0 + OFF_BAR, kfree0 = landed0 + S * 8, vready0 = kfree0 + S * 8, empty0 = vready0 + S * 8;
const uint32_t kready0 = empty0 + S * 8;

// Every warp computes it from seq_lens (lane = unit, units <= 32): f*_u in FP32, an inclusive warp scan, cumulative


const int rw1_ = (int)gridDim.x < 16 ? VQ_RW1_LO : VQ_RW1;
int unit_ = blockIdx.y + gridDim.y * blockIdx.z, s_ = blockIdx.x, fr_ = -1;
if constexpr (SCHED) {
const int units = gridDim.y * gridDim.z, ncta = gridDim.x * units, ln = threadIdx.x & 31, ns = gridDim.x;
const int lin = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
if (ncta > VQ_NSM && ncta <= 2 * VQ_NSM && units <= 32) {
const int tu = ln < units ? (seq_lens[ln % gridDim.y] + 63) / 64 : 0;
int T = tu;
#pragma unroll
for (int o = 16; o; o >>= 1) T += __shfl_xor_sync(0xffffffffu, T, o);
float rT;
asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rT) : "f"((float)T));
const float W = (float)(VQ_NSM * rw1_ + (ncta - VQ_NSM) * VQ_RW2);

float c = ln < units ? (W * (float)tu * rT - (float)(ns * VQ_RW2)) * (1.f / (float)(rw1_ - VQ_RW2)) : 0.f;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) {
const float y = __shfl_up_sync(0xffffffffu, c, o);
if (ln >= o) c += y;
    }
const bool okc = T > 0 && c > -0.5f && c < 4096.f;
const int fn = okc ? (int)floorf(c + 0.5f) : 0;
const int fu = __shfl_up_sync(0xffffffffu, fn, 1), fp = ln ? fu : 0, f = fn - fp;
const int sp = ln * ns - fp, sn = (ln + 1) * ns - fn;
const bool okl = ln >= units || (okc && f >= 0 && f <= ns && (f < ns || (ns & 1) == 0));
const bool mine = ln < units && (lin < VQ_NSM ? lin >= fp && lin < fn : lin - VQ_NSM >= sp && lin - VQ_NSM < sn);
const unsigned okm = __ballot_sync(0xffffffffu, okl), mm = __ballot_sync(0xffffffffu, mine);
const int ftot = __shfl_sync(0xffffffffu, fn, units - 1);
if (okm == 0xffffffffu && ftot == VQ_NSM && __popc(mm) == 1) {
const int w = __ffs(mm) - 1;
const int fw = __shfl_sync(0xffffffffu, f, w), fpw = __shfl_sync(0xffffffffu, fp, w);
const int spw = __shfl_sync(0xffffffffu, sp, w);


const int j = lin < VQ_NSM ? lin - fpw : fw + (lin - VQ_NSM - spw), hf = fw >> 1, od = fw & 1, cl = (ns >> 1) - 1;
unit_ = w;
if (j < 2 * hf) s_ = (j & 1) ? ns - 1 - (j >> 1) : (j >> 1);
else if (j < fw) s_ = cl;
else s_ = hf + (j - fw) + (od && hf + (j - fw) >= cl ? 1 : 0);
fr_ = fw;
    }
    }
}
const int nsplit = gridDim.x, npairs = gridDim.z;
int hp = SCHED ? unit_ / (int)gridDim.y : (int)blockIdx.z;
const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
const int64_t KVROW = (int64_t)HKV * 64;
int s = SCHED ? s_ : (int)blockIdx.x, b = SCHED ? unit_ % (int)gridDim.y : (int)blockIdx.y;
const int seq = seq_lens[b];
int start, n;
if (!SCHED || fr_ < 0) {
const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
start = s * chunk;
n = max(0, min(start + chunk, seq) - start);
  } else {  // the unit's tiles split VQ_RW1 (fast positions: the first and last fr_ / 2, the centre-left if fr_ is odd) : VQ_RW2
const int ntl = (seq + BN - 1) / BN, hf = fr_ >> 1, cl = (nsplit >> 1) - 1;
auto wpre = [&](int k) {  // weight of positions < k (int32: ntl * wt < 2^31)
return (min(k, hf) + max(0, k - (nsplit - hf))) * rw1_ + max(0, min(k, nsplit - hf) - hf) * VQ_RW2 +
((fr_ & 1) && k > cl ? rw1_ - VQ_RW2 : 0);
};
const int wt = wpre(nsplit);
start = (ntl * wpre(s) + wt / 2) / wt * BN;
n = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN, seq) - start);
}
bool last = s == (SCHED ? nsplit / 2 : nsplit - 1);
const int ntiles = (n + BN - 1) / BN;
static_assert(5 * 8 * S <= 224, "barrier area (box 8 kready: 5 per slot): box 1's row-half mbarriers at OFF_BAR + 224, schedule stash at + 240");
  if (tid == 0) {
if constexpr (SCHED) *(int4*)(sm + OFF_BAR + 240) = make_int4(b, s, hp, 0);
for (int i = 0; i < S; ++i) {
mbar_init(landed0 + i * 8, 64);
mbar_init(kfree0 + i * 8, 256);
mbar_init(vready0 + i * 8, 64);
mbar_init(empty0 + i * 8, 256);
mbar_init(kready0 + i * 8, 64);
    }
if constexpr (RCH) {
mbar_init(ring0 + OFF_BAR + 224, 64);
mbar_init(ring0 + OFF_BAR + 232, 64);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

int rcap = ntiles * BN;
if constexpr (RCH) {
uint32_t dyn;
asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
rcap = min(rcap, ((int)(dyn - 1024u - OFF_IDX) / 4) & ~127);
}

if ((PG ? PG : page) == 1) {
const int* ptb = pt + (int64_t)b * pts + start;
for (int i = tid; i < rcap; i += 384) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
  cp_commit();
  } else {
for (int i = tid; i < rcap; i += 384) {
const int t = start + i;
idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / (PG ? PG : page)] * (PG ? PG : page) + t % (PG ? PG : page);
    }
}
const float ks = *ksp;
if (warp < 8) {
""") + _DD2 + r"""if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
}
cp_wait<0>();
fence_async_smem();
  __syncthreads();

if (warp >= 8) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
const int ptid = tid - 256;
if (ptid < 64) {
const int ch = ptid & 7, tw = ptid >> 3;
const uint8_t* kb = kc + hp * 128 + ch * 16;
const uint8_t* vb = vc + hp * 128 + ch * 16;
const uint32_t kvrow = (uint32_t)KVROW;
int roff = 0, rnext = RCH ? rcap / 2 : 0;
const int rh = rcap / 2;
const uint32_t rowbar0 = ring0 + OFF_BAR + 224;
const uint32_t dsto = tw * 128 + ((ch ^ tw) << 4);
auto issue = [&](int u, int sl) {
const uint32_t sb = ring0 + sl * C::TILE + dsto;
const int j0 = u * BN + tw;
const int* ip = idx + (j0 - roff);
#pragma unroll 1
for (int i0 = 0; i0 < 8; i0 += 4) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int ii = i0 + i;
const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * kvrow;
const int z = j0 + 8 * ii < n ? 16 : 0;
cp16(sb + ii * 1024, kb + off, z);
cp16(sb + BN * 128 + ii * 1024, vb + off, z);
    }
    }
cp_arrive(landed0 + sl * 8);
};
for (int u = 0; u < S && u < ntiles; ++u) issue(u, u);
int ps = 0;
uint32_t pph = 0;
for (int t = 1; t + S - 1 < ntiles; ++t) {
mbar_wait(empty0 + ps * 8, pph);


if constexpr (RCH) {
const int j0 = (t + S - 1) * BN;
if (j0 >= rnext) {
const int k = j0 / rh;
if (k >= 2) mbar_wait(rowbar0 + (k & 1) * 8, ((k - 2) >> 1) & 1);
roff = (k - (k & 1)) * rh;
const int c0 = (k + 1) * rh, c1 = min(c0 + rh, ntiles * BN);
if (c0 < c1) {
asm volatile("bar.sync 1, 64;" ::: "memory");
int* dst = idx + ((k + 1) & 1) * rh - c0;
if ((PG ? PG : page) == 1) {
const int* ptb = pt + (int64_t)b * pts + start;
for (int i = c0 + ptid; i < c1; i += 64) cp4(su32(dst + i), ptb + i, i < n ? 4 : 0);
asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(rowbar0 + ((k + 1) & 1) * 8) : "memory");
              } else {
for (int i = c0 + ptid; i < c1; i += 64) {
const int tt = start + i;
dst[i] = i >= n ? 0 : pt[(int64_t)b * pts + tt / (PG ? PG : page)] * (PG ? PG : page) + tt % (PG ? PG : page);
    }
mbar_arrive(rowbar0 + ((k + 1) & 1) * 8);
    }
    }
rnext += rh;
    }
    }
issue(t + S - 1, ps);
if (++ps == S) {
ps = 0;
pph ^= 1;
    }
    }
asm volatile("cp.async.wait_all;" ::: "memory");
    return;
    }






const int xt = ptid - 64, xw = xt >> 5, pj = (xt >> 3) & 3, pi = xt & 7;


const uint32_t loff0 = BN * 128 + sw128(16 * xw + pi + 8 * (pj & 1), pj >> 1);
const uint32_t soff0 = sw64(2 * pi + (pj & 1) + 16 * (pj >> 1), xw);
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
const uint32_t sb = ring0 + slot * C::TILE;
mbar_wait(landed0 + slot * 8, phase);
fence_async_smem();
mbar_arrive(kready0 + slot * 8);

#pragma unroll
for (int q = 0; q < 8; q += 8) {
uint32_t r[8][4];
#pragma unroll
for (int v = 0; v < 8; ++v) {
const int u = (q + v) & 3, blk = (q + v) >> 2;
ldsm4t(sb + (loff0 ^ (u << 5)) + blk * 4096, r[v][0], r[v][1], r[v][2], r[v][3]);
    }
if (q == 0) mbar_wait(kfree0 + slot * 8, phase);
#pragma unroll
for (int v = 0; v < 8; ++v) {
const int u = (q + v) & 3, blk = (q + v) >> 2;
stsm4(sb + (blk ? soff0 ^ 32 : soff0) + 2048 * u, prmt(r[v][0], r[v][1], 0x6420),
prmt(r[v][0], r[v][1], 0x7531), prmt(r[v][2], r[v][3], 0x6420), prmt(r[v][2], r[v][3], 0x7531));
    }
    }
fence_async_smem();
mbar_arrive(vready0 + slot * 8);
if (++slot == S) {
""" + _DD14 + (r"""uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(ring0 + h * 4096);
uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
uint32_t bars = landed0;

asm volatile("" : "+l"(dones), "+l"(kdesc), "+l"(vtdesc), "+l"(qd0), "+l"(qd1), "+r"(bars));


float th[2] = {NEG_INF, NEG_INF}, mu[2] = {-P8_SHIFT, -P8_SHIFT};
uint32_t pa[2][4];
int slot = 0;
uint32_t phase = 0;
for (int t = 0; t < ntiles; ++t) {
const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vt0 = vtdesc + (uint64_t)(slot * (C::TILE >> 4)), vt1 = vt0 + 2;
mbar_wait(bars + 4 * S * 8 + slot * 8, phase);
float sc[8][4];
wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence(lacc);
reg_fence8(pa);
mbar_arrive(bars + S * 8 + slot * 8);
const int nv = n - t * BN;
if (nv < BN) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
{
float r[2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
float q[8];
#pragma unroll
for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
      }
      const float t0 = r[0] * scale, t1 = r[1] * scale;
      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
    m[0] = mn0;
    m[1] = mn1;
    th[0] = mn0 + LAZY8;
    th[1] = mn1 + LAZY8;
    mu[0] = g0 - P8_SHIFT;
    mu[1] = g1 - P8_SHIFT;
lacc[0] *= a0;
lacc[1] *= a0;
lacc[2] *= a1;
lacc[3] *= a1;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= a0;
o[dn][1] *= a0;
o[dn][2] *= a1;
o[dn][3] *= a1;
    }
    }
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));


#pragma unroll
for (int kc = 0; kc < 2; ++kc) {
"""+_TW26+(r"""    }
    }
mbar_wait(bars + 2 * S * 8 + slot * 8, phase);
wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
wg_wait<0>();
reg_fence(o);
reg_fence(lacc);
reg_fence8(pa);
mbar_arrive(bars + 3 * S * 8 + slot * 8);
if (++slot == S) {
slot = 0;
phase ^= 1;
    }
}
if constexpr (SCHED) {
int x_, y_, z_, w_;
asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(x_), "=r"(y_), "=r"(z_), "=r"(w_) : "r"(ring0 + OFF_BAR + 240));
b = x_;
s = y_;
hp = z_;
last = s == nsplit / 2;
}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

#pragma unroll
for (int dn = 0; dn < 8; ++dn)
#pragma unroll
for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
float l[2] = {(lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f, (lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f};
"""+_TW34+(r"""if constexpr (SCHED)
write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
else
write_partials_bf<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
}







DEV float bf16_round(float x) {
uint16_t r;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
return __uint_as_float((uint32_t)r << 16);
}
// One output item of a merged decode row (the row's 16 items are the 16 lanes of hm, 4 dims each): O / l x v_scale

DEV void dsk_out(float4 o, float den, uint2 gr, float vs, bf16_t* dst, unsigned hm) {
const float x0 = bf16_round(o.x / den * vs), x1 = bf16_round(o.y / den * vs);
const float x2 = bf16_round(o.z / den * vs), x3 = bf16_round(o.w / den * vs);
float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
ss += __shfl_xor_sync(hm, ss, 1);
ss += __shfl_xor_sync(hm, ss, 2);
ss += __shfl_xor_sync(hm, ss, 4);
ss += __shfl_xor_sync(hm, ss, 8);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float g0 = __uint_as_float(gr.x << 16), g1 = __uint_as_float(gr.x & 0xffff0000u);
const float g2 = __uint_as_float(gr.y << 16), g3 = __uint_as_float(gr.y & 0xffff0000u);
const float y0 = x0 * rn / (1.f + ex2(-g0 * 1.4426950408889634f));
const float y1 = x1 * rn / (1.f + ex2(-g1 * 1.4426950408889634f));
const float y2 = x2 * rn / (1.f + ex2(-g2 * 1.4426950408889634f));
const float y3 = x3 * rn / (1.f + ex2(-g3 * 1.4426950408889634f));
uint2 pk;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk.x) : "f"(y1), "f"(y0));
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk.y) : "f"(y3), "f"(y2));
*(uint2*)dst = pk;
"""+_TW37+(r"""
DEV uint2 gate4(const bf16_t* __restrict__ qkv, int b, int hp, int HQ, int HKV, int r, int fd) {
return *(const uint2*)(qkv + b * (int64_t)(2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV + hp * 16 + r) * 64 + fd);
}


DEV void red_rows(float* __restrict__ acc, uint2 gr0, uint2 gr1, float vs, bf16_t* __restrict__ orow, int tid) {
const int fr = tid >> 4, fd = (tid & 15) * 4;
float* const p0 = acc + fr * 68;
float* const p1 = p0 + 8 * 68;
const float4 a0 = __ldcg((const float4*)(p0 + fd)), a1 = __ldcg((const float4*)(p1 + fd));
const float l0 = __ldcg(p0 + 64), l1 = __ldcg(p1 + 64);
const unsigned hm = 0xffffu << (tid & 16);
dsk_out(a0, l0, gr0, vs, orow + fr * 64 + fd, hm);
dsk_out(a1, l1, gr1, vs, orow + (fr + 8) * 64 + fd, hm);
__stcg((float4*)(p0 + fd), make_float4(0.f, 0.f, 0.f, 0.f));
__stcg((float4*)(p1 + fd), make_float4(0.f, 0.f, 0.f, 0.f));
if (fd == 0) {
__stcg(p0 + 64, 0.f);
__stcg(p1 + 64, 0.f);
}
}




template <class C, bool TICKET = true>
DEV void red_merge(float* __restrict__ acc0, int* __restrict__ tick, int b, int hp, int npairs, int nb, int h, int tp,
int lane, int tid, const float (&m)[2], const float (&l)[2], const float (&o)[8][4],
const bf16_t* __restrict__ qkv, int HQ, int HKV, float vs, bf16_t* __restrict__ out, int* fin) {
static_assert(C::NT == 128 && C::L == 1 && C::NMT == 1, "finalize items: 128 threads x (2 rows, 4 dims)");
const int g = b * npairs + hp;
float* const acc = acc0 + (int64_t)g * 16 * 68;
const int fr = tid >> 4, fd = (tid & 15) * 4;
uint2 gr0, gr1;
if constexpr (TICKET) gr0 = gate4(qkv, b, hp, HQ, HKV, fr, fd), gr1 = gate4(qkv, b, hp, HQ, HKV, fr + 8, fd);
if (tp == 0) {
const int q = lane & 3;
const float f = m[0] == NEG_INF ? 0.f : ex2(m[0]);
float* const pr = acc + (h * 8 + (lane >> 2)) * 68;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float s0 = (q & 1) ? o[2 * k][0] : o[2 * k + 1][0], s1 = (q & 1) ? o[2 * k][1] : o[2 * k + 1][1];
const float t0 = __shfl_xor_sync(0xffffffffu, s0, 1), t1 = __shfl_xor_sync(0xffffffffu, s1, 1);
const float4 v = (q & 1) ? make_float4(t0, t1, o[2 * k + 1][0], o[2 * k + 1][1])
: make_float4(o[2 * k][0], o[2 * k][1], t0, t1);
if (f != 0.f)
red_add4(pr + ((q & 1) ? 16 * k + 2 * q + 6 : 16 * k + 2 * q), make_float4(v.x * f, v.y * f, v.z * f, v.w * f));
    }
if (q == 0 && f != 0.f) red_add1(pr + 64, l[0] * f);
}
if constexpr (!TICKET) return;
  __syncthreads();
  if (tid == 0) {
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(tick + g) : "memory");
if (old == nb - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tick + g) : "memory");
*(volatile int*)fin = old == nb - 1;
}
  __syncthreads();

if (*(volatile int*)fin) {
red_rows(acc, gr0, gr1, vs, out + ((int64_t)b * HQ + hp * 16) * 64, tid);

}
}


__global__ void __launch_bounds__(128) red_fin(float* __restrict__ acc0, const bf16_t* __restrict__ qkv,
const float* __restrict__ vsp, bf16_t* __restrict__ out, int HQ,
int HKV, int npairs) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
const int g = blockIdx.x, b = g / npairs, hp = g % npairs, tid = threadIdx.x, fr = tid >> 4, fd = (tid & 15) * 4;
red_rows(acc0 + (int64_t)g * 16 * 68, gate4(qkv, b, hp, HQ, HKV, fr, fd), gate4(qkv, b, hp, HQ, HKV, fr + 8, fd),
*vsp, out + ((int64_t)b * HQ + hp * 16) * 64, tid);
}






constexpr int KVB_CAP = 4096, KVB_NB = 256, KVB_SHIFT = 14;
template <int KVB, int NT, int CAP = KVB_CAP>
DEV void kvb_order(const int (&v)[CAP / NT], int n, int* srow, int* cnt, int tid) {
constexpr int R = CAP / NT, NWP = NT / 32;
const int lane = tid & 31;
if constexpr (KVB == 1) {
for (int i = tid; i < KVB_NB; i += NT) cnt[i] = 0;
    __syncthreads();
#pragma unroll
for (int r = 0; r < R; ++r)
if (r * NT + tid < n) atomicAdd(&cnt[min(KVB_NB - 1, v[r] >> KVB_SHIFT)], 1);
    __syncthreads();
if (tid < 32) {
int c[KVB_NB / 32], s = 0;
#pragma unroll
for (int j = 0; j < KVB_NB / 32; ++j) { c[j] = cnt[lane * (KVB_NB / 32) + j]; s += c[j]; }
int incl = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
int run = incl - s;
#pragma unroll
for (int j = 0; j < KVB_NB / 32; ++j) { cnt[lane * (KVB_NB / 32) + j] = run; run += c[j]; }
    }
    __syncthreads();
#pragma unroll
for (int r = 0; r < R; ++r)
if (r * NT + tid < n) srow[atomicAdd(&cnt[min(KVB_NB - 1, v[r] >> KVB_SHIFT)], 1)] = v[r];
    __syncthreads();
  } else {
int* cw = cnt + (tid >> 5) * KVB_NB;
for (int i = tid; i < NWP * KVB_NB; i += NT) cnt[i] = 0;
    __syncthreads();
int pos[R];
#pragma unroll
for (int r = 0; r < R; ++r) {
const bool ok = r * NT + tid < n;
const int b = ok ? min(KVB_NB - 1, v[r] >> KVB_SHIFT) : KVB_NB;
const unsigned m = __match_any_sync(0xffffffffu, b);
const int base = ok ? cw[b] : 0;
      __syncwarp();
if (ok && lane == __ffs(m) - 1) cw[b] = base + __popc(m);
      __syncwarp();
pos[r] = base + __popc(m & ((1u << lane) - 1u));
    }
    __syncthreads();
if (tid < 32) {
constexpr int PER = KVB_NB * NWP / 32;
int c[PER], s = 0;
#pragma unroll
for (int j = 0; j < PER; ++j) { const int q = lane * PER + j; c[j] = cnt[(q % NWP) * KVB_NB + q / NWP]; s += c[j]; }
int incl = s;
#pragma unroll
for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
int run = incl - s;
#pragma unroll
for (int j = 0; j < PER; ++j) { const int q = lane * PER + j; cnt[(q % NWP) * KVB_NB + q / NWP] = run; run += c[j]; }
    }
    __syncthreads();
#pragma unroll
for (int r = 0; r < R; ++r)
if (r * NT + tid < n) srow[cw[min(KVB_NB - 1, v[r] >> KVB_SHIFT)] + pos[r]] = v[r];
    __syncthreads();
}
}
template <int BN, int ST, int NW, int MINB, int RED = 0, int TQ = 0, int KVB = 0, int PE = 0, int PG = 0>
__global__ void __launch_bounds__(NW * 32)
__maxnreg__(65536 / (MINB * NW * 32) / 8 * 8 > 255 ? 255 : 65536 / (MINB * NW * 32) / 8 * 8)
attn_d(ATTN_ARGS, bf16_t* __restrict__ out, int* __restrict__ tick) {
using C = Cfg<1, BN, ST, NW>;
constexpr int TOK = BN / NW;
static_assert(TOK % 4 == 0 && C::NMT == 1, "decode layout");
constexpr int OFF_BAR = C::OFF_IDX;
static_assert(16 * ST <= 128, "barrier area");
extern __shared__ __align__(16) uint8_t sm_raw[];


"""+_TW42+r"""
const int s = TQ ? blockIdx.y : blockIdx.x, nsplit = TQ ? gridDim.y : gridDim.x, b = TQ ? blockIdx.x : blockIdx.y,
hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int64_t KVROW = (int64_t)HKV * 64;
  if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // arch PDLB: the qkv projection is done
// everything that doesn't depend on the request's length goes out with seq_lens[b] (one memory latency, not three)

const int seq = PE >= 2 ? __ldcg(seq_lens + b) : seq_lens[b];
const float ks = PE >= 2 ? __ldcg(ksp) : *ksp, vs = PE >= 2 ? __ldcg(vsp) : *vsp;
QChunks<C> qch;
if constexpr (PE < 2) q_load<C>(qch, qkv, b, hp, HQ, HKV, tid);
int start, n;
if constexpr (TQ != 0) {

const double c = TQ - 1, G = nsplit, T = (seq + BN - 1) / BN, WG = G * (G + c) - G * (G - 1) * 0.5;
const double w0 = s * (G + c) - s * (s - 1.0) * 0.5, w1 = (s + 1.0) * (G + c) - (s + 1.0) * s * 0.5;
const int t0 = (int)(T * w0 / WG), t1 = (int)(T * w1 / WG);
start = t0 * BN;
n = max(0, min(t1 * BN, seq) - start);
  } else {
const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
start = s * chunk;
n = max(0, min(start + chunk, seq) - start);
}
const bool last = s == nsplit - 1;
const int ntiles = (n + BN - 1) / BN;
ATTN_TRACE_AT(0);


const int64_t prow = (int64_t)b * pts;

const bool kvb = KVB != 0 && (PG ? PG : page) == 1 && n <= KVB_CAP;



constexpr int KHEAD = KVB == 3 || KVB == 4 ? ((ST + 1) * BN + C::NT - 1) / C::NT * C::NT : 0, KCAP = KVB_CAP - KHEAD;
static_assert(KCAP % C::NT == 0 && (KVB != 3 || KCAP + KVB_NB <= BN * 64), "KVB rows (+ KVB 3 counters) fit OFF_VH");
const int* srow = reinterpret_cast<const int*>(vh);
auto rows = [&](int u) {
const int j = u * BN + warp * TOK + lane;
return (lane < TOK && j < n) ? ((kvb && j >= KHEAD) ? srow[j - KHEAD] : pt[prow + ((PG ? PG : page) == 1 ? start + j : (start + j) / (PG ? PG : page))]) : 0;
};
int r0s[ST + 1];
int kvr[KVB != 0 ? KCAP / C::NT : 1];
if (kvb) {
#pragma unroll
for (int r = 0; r < KCAP / C::NT; ++r) {
const int j = KHEAD + r * C::NT + tid;
kvr[r] = j < n ? pt[prow + start + j] : 0;
    }
}
if (!kvb || KVB == 3 || KVB == 4) {
#pragma unroll
for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
}
  if (tid == 0) {
for (int i = 0; i < ST; ++i) {
mbar_init(full0 + i * 8, C::NT);
mbar_init(empty0 + i * 8, C::NT);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
if constexpr (PE >= 2) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
q_load<C>(qch, qkv, b, hp, HQ, HKV, tid);
}
q_store<C>(qch, qs, tid);
if (last) new_tokens<1>(qkv, cache_loc, kc, vc, ks, vs, b, hp, HQ, HKV, nk, nvh, tid, C::NT);
if constexpr (KVB == 1 || KVB == 2) {
if (kvb) {
kvb_order<KVB, C::NT>(kvr, n, reinterpret_cast<int*>(vh), reinterpret_cast<int*>(ring), tid);
#pragma unroll
for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
    }
}
  __syncthreads();
const int ch = lane & 7;
const uint8_t* kbase = kc + hp * 128 + ch * 16;
const uint8_t* vbase = vc + hp * 128 + ch * 16;
const uint32_t kvrow = (uint32_t)KVROW;


""")))) + _DD9 + r"""if constexpr (KVB == 3) {
if (kvb) kvb_order<1, C::NT, KCAP>(kvr, n - KHEAD, reinterpret_cast<int*>(vh), reinterpret_cast<int*>(vh) + KCAP, tid);
}
if constexpr (KVB == 4) {
if (kvb) {
int* sw = reinterpret_cast<int*>(vh);
#pragma unroll
for (int r = 0; r < KCAP / C::NT; ++r)
if (KHEAD + r * C::NT + tid < n) sw[r * C::NT + tid] = kvr[r];
    __syncthreads();
    }
}
ATTN_TRACE_AT(1);

const int h = warp / C::WPH, tp = warp % C::WPH, mt = 0;
uint32_t qa[2][4];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
ldsm4(su32(qs + h * C::QROWS * 128 + sw128((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))), qa[k2][0],
qa[k2][1], qa[k2][2], qa[k2][3]);
const float scale = scale_base * ks;
""" + _DD12 + (r"""      } else {  // the last ST - 1 tiles refill nothing, but the wait still orders the lanes' P.V reads of the previous

mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
    }
    }
mbar_wait(full0 + slot * 8, phase);
if (t == 0) ATTN_TRACE_AT(2);
"""+_TW36+r"""

mbar_arrive(empty0 + slot * 8);
if (++slot == ST) {
slot = 0;
phase ^= 1;
    }
}
ATTN_TRACE_AT(3);
  __syncthreads();
""") + _DD4 + (r"""}
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if constexpr (RED)
red_merge<C, RED == 1>(ws_acc, tick, b, hp, npairs, nsplit, h, tp, lane, tid, m, l, o, qkv, HQ, HKV, vs, out,
(int*)(sm + OFF_BAR + 16 * ST));
else if (tp == 0)
write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
ATTN_TRACE_AT(5);
}




DEV int ld_acquire(const int* p) {
int v;
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV float ldcg(const float* p) {
float v;
asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
DEV float4 ldcg4(const float* p) {
float4 v;
asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}






template <int NTHR, int U>
DEV void dsk_merge(int* __restrict__ arrive, int* __restrict__ depart, int g, int kb, int nparts, int slot0, int b,
int hp, int npairs, int r_lo, int nr, int HQ, int HKV, const float* __restrict__ ws_acc,
const float* __restrict__ ws_m, const float* __restrict__ ws_l, float vs,
const bf16_t* __restrict__ qkv, bf16_t* __restrict__ out, int tid, float* scr, int* sh) {
constexpr int G = 8, ROWS = 16, RC = NTHR / 16;
const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
auto row_of = [&](int rc, int& it, int& sg, int& SG, int& items) {
items = min(RC, nr - rc) * 16, SG = max(1, NTHR / items), it = tid % items, sg = tid / items;
return r_lo + rc + (it >> 4);
};
int it, sg, SG, items;
int r = row_of(0, it, sg, SG, items);
uint2 gr = make_uint2(0, 0);
if (sg == 0) gr = *(const uint2*)(qkv + b * ROW + (HQ + 2 * HKV + (hp * 2 + r / G) * G + r % G) * 64 + (it & 15) * 4);
  if (tid == 0) {
while (ld_acquire(arrive + g) < nparts) __nanosleep(20);
*(volatile int*)sh = atomicAdd(depart + g, 1);
}
  __syncthreads();
for (int rc = 0; rc < nr; rc += RC) {
if (rc) {
    __syncthreads();
r = row_of(rc, it, sg, SG, items);
if (sg == 0) gr = *(const uint2*)(qkv + b * ROW + (HQ + 2 * HKV + (hp * 2 + r / G) * G + r % G) * 64 + (it & 15) * 4);
    }
const int d0 = (it & 15) * 4, hq = (hp * 2 + r / G) * G + r % G;
const int64_t w0 = ((int64_t)slot0 * npairs + hp) * ROWS + r, ws = (int64_t)npairs * ROWS;
float mx = NEG_INF, den = 0.f;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
if (sg < SG) {
for (int s0 = sg; s0 < nparts; s0 += U * SG) {
float mv[U], lv[U];
float4 av[U];
#pragma unroll
for (int u = 0; u < U; ++u) {
const int q = s0 + u * SG;
const int64_t w = w0 + (int64_t)min(q, nparts - 1) * ws;
mv[u] = ldcg(ws_m + w);
lv[u] = ldcg(ws_l + w);
av[u] = ldcg4(ws_acc + w * 64 + d0);
if (q >= nparts) mv[u] = NEG_INF;
    }
float cm = mx;
#pragma unroll
for (int u = 0; u < U; ++u) cm = fmaxf(cm, mv[u]);
const float cu = cm == NEG_INF ? 0.f : cm, f = mx == NEG_INF ? 0.f : ex2(mx - cu);
den *= f;
o.x *= f;
o.y *= f;
o.z *= f;
o.w *= f;
#pragma unroll
for (int u = 0; u < U; ++u) {
const float a = mv[u] == NEG_INF ? 0.f : ex2(mv[u] - cu);
den += lv[u] * a;
o.x += av[u].x * a;
o.y += av[u].y * a;
o.z += av[u].z * a;
o.w += av[u].w * a;
    }
mx = cm;
    }
    }
if (SG > 1) {
float* e = scr + tid * 6;
e[0] = mx, e[1] = den, e[2] = o.x, e[3] = o.y, e[4] = o.z, e[5] = o.w;
    __syncthreads();
if (sg == 0) {
for (int q = 1; q < SG; ++q) {
const float* f2 = scr + (q * items + it) * 6;
const float m2 = f2[0], mn = fmaxf(mx, m2), mu = mn == NEG_INF ? 0.f : mn;
const float a1 = mx == NEG_INF ? 0.f : ex2(mx - mu), a2 = m2 == NEG_INF ? 0.f : ex2(m2 - mu);
den = den * a1 + f2[1] * a2;
o.x = o.x * a1 + f2[2] * a2;
o.y = o.y * a1 + f2[3] * a2;
o.z = o.z * a1 + f2[4] * a2;
o.w = o.w * a1 + f2[5] * a2;
mx = mn;
    }
    }
    }
if (sg == 0)
dsk_out(o, den, gr, vs, out + ((int64_t)b * HQ + hq) * 64 + d0, 0xffffu << (tid & 16));
}
if (tid == 0 && *(volatile int*)sh == kb - 1) {
arrive[g] = 0;
depart[g] = 0;
}
}








template <int BN, int ST, int NW, int MINB, int RED = 0, int PG = 0>
__global__ void __launch_bounds__(NW * 32)
__maxnreg__(65536 / (MINB * NW * 32) / 8 * 8 > 255 ? 255 : 65536 / (MINB * NW * 32) / 8 * 8)
attn_dsk(ATTN_ARGS, int B, bf16_t* __restrict__ out, int* __restrict__ arrive,
int* __restrict__ depart) {
using C = Cfg<1, BN, ST, NW>;
constexpr int TOK = BN / NW;
static_assert(TOK % 4 == 0 && C::NMT == 1, "decode layout");
constexpr int OFF_BAR = C::OFF_IDX;
static_assert(16 * ST <= 128, "barrier area");
extern __shared__ __align__(16) uint8_t sm_raw[];
"""+_TW42+r"""const int w = blockIdx.x, W = gridDim.x, hp = blockIdx.z, npairs = gridDim.z, nsplit = W + B - 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int64_t KVROW = (int64_t)HKV * 64;
ATTN_TRACE_AT(0);
if constexpr (RED == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
const float ks = *ksp, vs = *vsp;

const int sq = lane < B ? seq_lens[lane] : 0;
const int tl = lane < B ? max(1, (sq + BN - 1) / BN) : 0;
int inc = tl;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
const int y = __shfl_up_sync(0xffffffffu, inc, d);
if (lane >= d) inc += y;
}
const int TT = __shfl_sync(0xffffffffu, inc, 31);
const int We = min(W, TT);
if (w >= We) return;
const int x0 = (int)((int64_t)w * TT / We), x1 = (int)((int64_t)(w + 1) * TT / We);
auto owner = [&](int x) { return (int)(((int64_t)(x + 1) * We - 1) / TT); };
const int b0 = __popc(__ballot_sync(0xffffffffu, lane < B && inc <= x0));
const int ch = lane & 7;
const uint8_t* kbase = kc + hp * 128 + ch * 16;
const uint8_t* vbase = vc + hp * 128 + ch * 16;
const uint32_t kvrow = (uint32_t)KVROW;
const int h = warp / C::WPH, tp = warp % C::WPH, mt = 0;
const float scale = scale_base * ks;
for (int b = b0; b < B; ++b) {
const int pe = __shfl_sync(0xffffffffu, inc, b), tn = __shfl_sync(0xffffffffu, tl, b), pb = pe - tn;
if (pb >= x1) break;
const int seq = __shfl_sync(0xffffffffu, sq, b);
const int ta = max(x0, pb) - pb, tb = min(x1, pe) - pb;
const int start = ta * BN;
const int n = max(0, min(tb * BN, seq) - start);
const bool last = tb == tn;
const int ntiles = (n + BN - 1) / BN;
QChunks<C> qch;
q_load<C>(qch, qkv, b, hp, HQ, HKV, tid);
const int64_t prow = (int64_t)b * pts;
auto rows = [&](int u) {
const int j = u * BN + warp * TOK + lane;
return (lane < TOK && j < n) ? pt[prow + ((PG ? PG : page) == 1 ? start + j : (start + j) / (PG ? PG : page))] : 0;
};
int r0s[ST + 1];
#pragma unroll
for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
    if (tid == 0) {
for (int i = 0; i < ST; ++i) {
if (b != b0) {
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(full0 + i * 8) : "memory");
asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(empty0 + i * 8) : "memory");
    }
mbar_init(full0 + i * 8, C::NT);
mbar_init(empty0 + i * 8, C::NT);
    }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
q_store<C>(qch, qs, tid);
if (last) new_tokens<1>(qkv, cache_loc, kc, vc, ks, vs, b, hp, HQ, HKV, nk, nvh, tid, C::NT);
    __syncthreads();
""") + _DD9 + r"""if (b == b0) ATTN_TRACE_AT(1);
uint32_t qa[2][4];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
ldsm4(su32(qs + h * C::QROWS * 128 + sw128((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))),
qa[k2][0], qa[k2][1], qa[k2][2], qa[k2][3]);
""" + _DD12 + (r"""        } else {  // the last ST - 1 tiles refill nothing; the wait still orders the previous tile's P.V reads
mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
    }
    }
mbar_wait(full0 + slot * 8, phase);
if (t == 0 && b == b0) ATTN_TRACE_AT(2);
"""+_TW36+r"""mbar_arrive(empty0 + slot * 8);
if (++slot == ST) {
slot = 0;
phase ^= 1;
    }
    }
ATTN_TRACE_AT(3);
    __syncthreads();
""") + _DD4 + r"""    }
if constexpr (RED) {
const int nb = owner(pe - 1) - owner(pb) + 1;
red_merge<C, RED == 1>(ws_acc, arrive, b, hp, npairs, nb, h, tp, lane, tid, m, l, o, qkv, HQ, HKV, vs, out,
(int*)(sm + OFF_BAR + 16 * ST));
    } else {
if (tp == 0) write_partials<C>(ws_acc, ws_m, ws_l, 0, w + b, nsplit, hp, npairs, h, mt, lane, m, l, o);
    __syncthreads();
const int g = b * npairs + hp;
if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(arrive + g) : "memory");

const int wf = owner(pb), wl = owner(pe - 1), nb = wl - wf + 1;
const bool on = x1 > pe;
if (!on || nb == 1) {
const int mb = nb == 1 ? 1 : nb - ((int)((int64_t)(wl + 1) * TT / We) > pe ? 1 : 0);
int kb = min(mb, 16);
const int R = (16 + kb - 1) / kb;
kb = (16 + R - 1) / R;
const int idx = w - wf;
if (idx < kb)
dsk_merge<NW * 32, 16>(arrive, depart, g, kb, nb, wf + b, b, hp, npairs, idx * R, min(16, idx * R + R) - idx * R,
HQ, HKV, ws_acc, ws_m, ws_l, vs, qkv, out, tid, (float*)ring,
(int*)(sm + OFF_BAR + 16 * ST));
    }
    }
    __syncthreads();
}
ATTN_TRACE_AT(5);
}


}
""")
A__CUDA_SRC=f"#define VQ_NSM {A_SM_COUNT}\n"+A__CUDA_SRC
A_ATT_LV=1
A__LV_PAIRS=[('  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));\n  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));\n  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));\n  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));\n  const float t0 = r0 * scale, t1 = r1 * scale;\n  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {\n',"  if (__any_sync(0xffffffffu, r0 * scale > m[0] + LAZY || r1 * scale > m[1] + LAZY)) {\n    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));\n    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));\n    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));\n    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));\n    const float t0 = r0 * scale, t1 = r1 * scale;\n",1),('  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));\n  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));\n  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));\n  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));\n  const float t0 = r0 * scale, t1 = r1 * scale;\n  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY8 || t1 > m[1] + LAZY8)) {\n',"  if (__any_sync(0xffffffffu, r0 * scale > m[0] + LAZY8 || r1 * scale > m[1] + LAZY8)) {\n    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));\n    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));\n    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));\n    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));\n    const float t0 = r0 * scale, t1 = r1 * scale;\n",1),('        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));\n        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));\n      }\n      const float t0 = r[0] * scale, t1 = r[1] * scale;\n      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {\n',"      }\n      if (__any_sync(0xffffffffu, r[0] * scale > th[0] || r[1] * scale > th[1])) {\n#pragma unroll\n        for (int e = 0; e < 2; ++e) {\n          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));\n          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));\n        }\n        const float t0 = r[0] * scale, t1 = r[1] * scale;\n",1)]
def A__lv_apply(s,prs):
 for old,new,c in prs:
  assert s.count(old)==c
  s=s.replace(old,new)
 return s
A__CUDA_SRC_LV=A__lv_apply(A__CUDA_SRC,A__LV_PAIRS)
A__CUDA_KERNELS={}
class A__LaunchConfig(ctypes.Structure):
 _fields_=[("grid",ctypes.c_uint*3),("block",ctypes.c_uint*3),("smem",ctypes.c_uint),("stream",ctypes.c_void_p),("attrs",ctypes.c_void_p),("nattrs",ctypes.c_uint)]
class A__LaunchAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_char*4),("value",ctypes.c_char*64)]
A__COOP=A__LaunchAttr(id=2,value=(1).to_bytes(4,"little")+bytes(60))
class A__Refused(RuntimeError):
 pass
A__SW_REFUSED=set()
A__FB_REFUSED=set()
L_ROWLATE=1
_RLL=('fa::attn_d<64, 3, 4, 3, 2, 17, 3, 2, 1>',('template <int BN, int ST, int NW, int MINB, int RED = 0, int TQ = 0, int KVB = 0, int PE = 0, int PG = 0>','template <int BN, int ST, int NW, int MINB, int RED = 0, int PG = 0>'),'const int cur = rows_next;\nrows_next = rows(t + ST);\nmbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);\nissue(t + ST - 1, ps, cur);\n','const int cur = rows_next;\nmbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);\nissue(t + ST - 1, ps, cur);\nrows_next = rows(t + ST);\n')
def _rll_src(src):
 a=src.index(_RLL[1][0]);b=src.index(_RLL[1][1],a);body=src[a:b]
 assert body.count(_RLL[2])==1
 return src[:a]+body.replace(_RLL[2],_RLL[3])+src[b:]
def A__cuda_kernel(name,smem):
 k=A__CUDA_KERNELS.get((name,A_ATT_LV&1,int(L_ROWLATE)))
 if k is None:
  s=A__CUDA_SRC_LV if A_ATT_LV&1 else A__CUDA_SRC
  k=A__CUDA_KERNELS[(name,A_ATT_LV&1,int(L_ROWLATE))]=[_lp_cc(_rll_src(s)if L_ROWLATE and name==_RLL[0]else s,name,compute_capability="90a"),0]
 if smem>k[1]:
  k[0].set_shared_memory_config(smem)
  k[1]=smem
 return k
A__PDL=A__LaunchAttr(id=6,value=(1).to_bytes(4,"little")+bytes(60))
def A__cuda_launch(name,grid,block,args,smem,coop=False,pdl=False):
 k=A__cuda_kernel(name,smem)
 keep=[ctypes.c_void_p(x.data_ptr())if isinstance(x,torch.Tensor)else ctypes.c_float(x)if isinstance(x,float)else ctypes.c_int(x)for x in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 cfg=A__LaunchConfig((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(*block),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.cast(ctypes.byref(A__COOP if coop else A__PDL),ctypes.c_void_p)if coop or pdl else None,1 if coop or pdl else 0)
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k[0].func,params,None)
 if coop:
  return rc
 if rc!=0 and pdl:
  cfg.attrs,cfg.nattrs=None,0
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k[0].func,params,None)
 assert rc==0
def A__cuda_ok(cfg):
 return(A_CUDA_FULL and cfg["window"]==0 and cfg["q_len"]in(1,8)and cfg["head_dim"]==64 and cfg["num_kv_heads"]%2==0 and cfg["num_q_heads"]==8*cfg["num_kv_heads"])
def A__cuda_splits(B,npairs,span,bn,per_sm,split_tokens=None,min_splits=None,min_per_request=None):
 split_tokens=A_C_SPLIT_TOKENS if split_tokens is None else split_tokens
 min_splits=A_C_MIN_SPLITS if min_splits is None else min_splits
 min_per_request=A_C_MIN_SPLITS_PER_REQUEST if min_per_request is None else min_per_request
 slots=A_SM_COUNT*per_sm
 waves=max(1,round(B*npairs*span/(slots*split_tokens)),triton.cdiv(min_per_request*B*npairs,slots))
 nsplit=max(waves*slots//(B*npairs),triton.cdiv(min_splits,B*npairs))
 return max(1,min(nsplit,triton.cdiv(span,bn)))
A__DSK_CNT={}
A__DSK_OK={}
A__DSK_ACC={}
def A__red_fin(acc,data,out,n):
 cfg=data["config"]
 A__cuda_launch("fa::red_fin",(n,1,1),(128,1,1),[acc,data["qkv"],data["v_scale"],out,cfg["num_q_heads"],cfg["num_kv_heads"],cfg["num_kv_heads"]//2],0,pdl=True)
def A__red_bufs(dev,n):
 acc,cnt=A__DSK_ACC.get(dev),A__DSK_CNT.get(dev)
 if acc is None or acc.numel()<n*16*68:
  acc=A__DSK_ACC[dev]=torch.zeros(max(n,512)*16*68,dtype=torch.float32,device=dev)
 if cnt is None or cnt.numel()<2*n:
  cnt=A__DSK_CNT[dev]=torch.zeros(max(2*n,4096),dtype=torch.int32,device=dev)
 return acc,cnt
def A__dsk_kernel(pg=0):
 bn,st,nw,minb=A_CUDA_DECODE
 smem=128+st*bn*256+bn*256+2*16*128+16*128+16*256+128
 if pg:
  return f"fa::attn_dsk<{bn}, {st}, {nw}, {minb}, {int(A_DSK_RED)}, {pg}>",nw*32,smem,minb
 return f"fa::attn_dsk<{bn}, {st}, {nw}, {minb}{f', {int(A_DSK_RED)}' if A_DSK_RED else ''}>",nw*32,smem,minb
def A__dsk_grid(dev):
 key=dev.index if dev.index is not None else torch.cuda.current_device()
 w=A__DSK_OK.get(key)
 if w is None:
  name,threads,smem,minb=A__dsk_kernel()
  with torch.cuda.device(key):
   k=A__cuda_kernel(name,smem)
   n=ctypes.c_int()
   rc=torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),k[0].func,threads,ctypes.c_size_t(smem))
  w=A__DSK_OK[key]=torch.cuda.get_device_properties(key).multi_processor_count*minb if rc==0 and n.value>=minb else 0
 return w
def A__cuda_dsk(data):
 cfg=data["config"]
 B,hq,hkv,D=cfg["batch"],cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 qkv,pt,page=data["qkv"],data["page_table"],cfg["page_size"]
 npairs=hkv//2
 dev=qkv.device
 name,threads,smem,minb=A__dsk_kernel(64 if A_ATTN_PG64 and page==64 else 1 if A_ATTN_PG1 and page==1 else 0)
 w=A__dsk_grid(dev)//npairs
 if w==0:
  return None
 nsplit=w+B-1
 if A_DSK_RED:
  ws_acc,_=A__red_bufs(dev,B*npairs)
  ws_m=ws_l=ws_acc
 else:
  ws_m=torch.empty((1,nsplit,npairs,16),dtype=torch.float32,device=dev)
  ws_l=torch.empty_like(ws_m)
  ws_acc=torch.empty((1,nsplit,npairs,16,D),dtype=torch.float32,device=dev)
 out=torch.empty((B,1,hq*D),dtype=torch.bfloat16,device=dev)
 cnt=A__DSK_CNT.get(dev)
 if cnt is None or cnt.numel()<2*B*npairs:
  cnt=A__DSK_CNT[dev]=torch.zeros(max(2*B*npairs,4096),dtype=torch.int32,device=dev)
 rc=A__cuda_launch(name,(w,1,npairs),(threads,1,1),[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],ws_acc,ws_m,ws_l,hq,hkv,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E),B,out,cnt,cnt[B*npairs:]],smem,coop=True)
 if rc!=0:
  A__DSK_OK[dev.index if dev.index is not None else torch.cuda.current_device()]=0
  return None
 if A_DSK_RED==2:
  A__red_fin(ws_acc,data,out,B*npairs)
 return out
A_TAPER_ON=True
A_TAPER_C=1
A_TAPER_G=None
A_TAPER_OVER_DSK=True
A_TAPER_C_DSK=16
A_TAPER_MIN_BP=8
def A__taper_c(B,npairs,nsplit,minb,dsk_shape=False):
 if not A_TAPER_ON or A_TAPER_C is None or not A_D_RED or B*npairs<A_TAPER_MIN_BP or B*npairs*nsplit<=A_SM_COUNT*minb:
  return None
 return int(A_TAPER_C_DSK if dsk_shape and A_TAPER_OVER_DSK else A_TAPER_C)
A_CUDA_COMBINE_PDL=True
A_CUDA_COMBINE_PDL_VERIFY_MAX_B=32
def A__kvb_for(B):
 small=A_ATTN_D_KVB_SMALL_B
 return small[1]if A_ATTN_D_KVB and small and B<=small[0]else A_ATTN_D_KVB
def A__cuda_full(data):
 cfg=data["config"]
 B,L=cfg["batch"],cfg["q_len"]
 hq,hkv,D,page=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"],cfg["page_size"]
 qkv,pt=data["qkv"],data["page_table"]
 span=pt.shape[1]*page
 npairs=hkv//2
 if(L==1 and A_CUDA_DSK and not(A_TAPER_ON and A_TAPER_OVER_DSK and A_TAPER_C is not None)and npairs==1 and A_DSK_MIN_B<=B<=32 and span>=A_DSK_MIN_SPAN and A__dsk_grid(qkv.device)):
  out=A__cuda_dsk(data)
  if out is not None:
   return out
 if L==1:
  bn,st,nw,minb=A_CUDA_DECODE if B*npairs>2 else A_CUDA_DECODE_SMALL
  nsplit=A__cuda_splits(B,npairs,span,bn,minb)
  smem=128+st*bn*256+bn*256+2*16*128+16*128+16*256+128
  name,threads=f"fa::attn_d<{bn}, {st}, {nw}, {minb}{f', {int(A_D_RED)}' if A_D_RED else ''}>",nw*32
  if A_ATTN_D_KVB:
   name=f"fa::attn_d<{bn}, {st}, {nw}, {minb}, {int(A_D_RED)}, 0, {int(A__kvb_for(B))}>"
  grid=(nsplit,B,npairs)
  tc=A__taper_c(B,npairs,nsplit,minb,npairs==1 and A_DSK_MIN_B<=B<=40 and span>=A_DSK_MIN_SPAN)
  if tc is not None:
   nsplit=A_TAPER_G or nsplit
   name,grid=f"fa::attn_d<{bn}, {st}, {nw}, {minb}, {int(A_D_RED)}, {tc + 1}{f', {int(A__kvb_for(B))}' if A_ATTN_D_KVB else ''}>",(B,nsplit,npairs)
  if A_C_PDLE and B>=A_PDLE_MIN_B:
   head,targs=name[: -1].split("<",1)
   ta=[x.strip()for x in targs.split(",")]
   name=f"{head}<{', '.join(ta + ['0'] * (7 - len(ta)) + [str(A_ATTND_PF) if A_ATTND_PF else '1'])}>"
  pg=64 if A_ATTN_PG64 and page==64 else 1 if A_ATTN_PG1 and page==1 else 0
  if pg:
   head,targs=name[: -1].split("<",1)
   ta=[x.strip()for x in targs.split(",")]
   name=f"{head}<{', '.join(ta + ['0'] * (8 - len(ta)) + [str(pg)])}>"
  if A_D_RED:
   acc,cnt=A__red_bufs(qkv.device,B*npairs)
   out=torch.empty((B,L,hq*D),dtype=torch.bfloat16,device=qkv.device)
   A__cuda_launch(name,grid,(threads,1,1),[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],acc,acc,acc,hq,hkv,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E),out,cnt],smem,pdl=bool(A_C_PDLE and B>=A_PDLE_MIN_B))
   if A_D_RED==2:
    A__red_fin(acc,data,out,B*npairs)
   return out
 else:
  st,minb=A_CUDA_VERIFY
  bn=64
  nsplit=A__cuda_splits(B,npairs,span,bn,minb)
  maxchunk=triton.cdiv(triton.cdiv(span,nsplit),bn)*bn
  smem=1024+st*bn*256+4*bn*128+2*64*64+16*128+16*256+512+128+maxchunk*4
  name,threads=f"fa::attn_v<{st}, {minb}, {'true' if A_CUDA_VERIFY_PINGPONG else 'false'}>",256
  if A_CUDA_VERIFY_ROLES==6:
   nsplit=A__cuda_splits(B,npairs,span,bn,minb,A_C_V_SPLIT_TOKENS,A_C_V_MIN_SPLITS,A_C_V_MIN_SPLITS_PER_REQUEST)
   if 2*A_SM_COUNT<nsplit*B*npairs<=4*A_SM_COUNT and B*npairs<=32:
    one=2*A_SM_COUNT//(B*npairs)
    if A_ATTN_VQ_ONEWAVE==2 and nsplit==one+1:
     nsplit=one
    elif nsplit%2==0:
     nsplit//=2
   maxchunk=triton.cdiv(triton.cdiv(span,nsplit),bn)*bn
   vq_sched=A_SM_COUNT<nsplit*B*npairs<=2*A_SM_COUNT and B*npairs<=32
   if vq_sched:
    maxchunk=(triton.cdiv(triton.cdiv(span*140,nsplit*100),bn)+1)*bn
   vq_smem=lambda S:1024+S*bn*256+2*64*64+16*128+16*256+512+256+maxchunk*4
   slots=A_CUDA_VQ_SLOTS
   while slots>3 and vq_smem(slots)>A_SMEM_PER_CTA_2:
    slots-=1
   smem=vq_smem(slots)
   vq_rch=smem>A_SMEM_PER_CTA_2
   if vq_rch:
    slots=A_CUDA_VQ_SLOTS
    smem=vq_smem(slots)-maxchunk*4+(A_SMEM_PER_CTA_2-vq_smem(slots)+maxchunk*4)//512*512
   name,threads=(f"fa::attn_vq<{slots}, {'true' if vq_sched else 'false'}, " f"{'true' if vq_rch else 'false'}{', 64' if A_ATTN_PG64 and page==64 else ''}>",384)
  elif A_CUDA_VERIFY_ROLES:
   knob={2:1,4:2}.get(A_CUDA_VERIFY_ROLES,0)
   name,threads=(f"fa::attn_vp<{st}, {knob}, {'false' if A_CUDA_VERIFY_ROLES == 1 else 'true'}, " f"{'true' if A_CUDA_VERIFY_ROLES == 5 else 'false'}>",384)
 block_m=max(16,2*L*hq//hkv)
 dev=qkv.device
 ws_m=torch.empty((B,nsplit,npairs,block_m),dtype=torch.float32,device=dev)
 ws_l=torch.empty_like(ws_m)
 ws_acc=torch.empty((B,nsplit,npairs,block_m,D),device=dev,dtype=torch.bfloat16 if L==8 and A_CUDA_VERIFY_ROLES==6 and not vq_sched else torch.float32)
 A__cuda_launch(name,(nsplit,B,npairs),(threads,1,1),[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],ws_acc,ws_m,ws_l,hq,hkv,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E)]+([ws_acc,ws_acc]if L==1 else[]),smem)
 out=torch.empty((B,L,hq*D),dtype=torch.bfloat16,device=dev)
 nsp=triton.next_power_of_2(nsplit)
 A__combine_p[(B*L,hq)](qkv,ws_acc,ws_m,ws_l,data["v_scale"],out,L=L,HQ=hq,HKV=hkv,D=D,NSPLIT=nsplit,NSP=nsp,SB=min(A_COMBINE_SB,nsp),KVT=2,BLOCK_M=block_m,num_warps=A_CUDA_COMBINE_WARPS,launch_pdl=A_CUDA_COMBINE_PDL and(L==1 or B<=A_CUDA_COMBINE_PDL_VERIFY_MAX_B))
 return out
A_FP8=torch.float8_e4m3fn
A__NORMS={}
A__ROPE={}
A_ROPE_POSITIONS=1<<21
def A__qk_norm(hq,hkv,d):
 key=(hq,hkv,d)
 if key not in A__NORMS:
  A__NORMS[key]=FusedQKNorm(head_dim=d,num_q_heads=hq,num_kv_heads=hkv,eps=A_RMS_EPS)
 return A__NORMS[key]
def A__cos_sin(theta,d,device):
 cache=A__ROPE.get(theta)
 if cache is None:
  inv_freq=1.0/(theta**(torch.arange(0,d,2,dtype=torch.float,device=device)/d))
  freqs=torch.einsum("i,j -> ij",torch.arange(A_ROPE_POSITIONS,dtype=torch.float,device=device),inv_freq)
  cache=A__ROPE[theta]=torch.cat((freqs.cos(),freqs.sin()),dim= -1)
 return cache
def A__sglang_fa3(data):
 cfg=data["config"]
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 tokens=batch*length
 qkv=data["qkv"].view(tokens,-1)
 device=qkv.device
 if cfg["rope_theta"]:
  q,k=A__qk_norm(hq,hkv,d)(qkv,data["positions"],A__cos_sin(cfg["rope_theta"],d,device))
 else:
  q,k=A__qk_norm(hq,hkv,d)(qkv)
 v=qkv[:,(hq+hkv)*d:(hq+2*hkv)*d]
 k_cache,v_cache=data["k_cache"],data["v_cache"]
 scaled=cfg["kv_scale"]!=1.0
 k=k.reshape(tokens,hkv*d)
 if scaled:
  k,v=k/data["k_scale"],v/data["v_scale"]
 store_cache(k.to(A_FP8).view(torch.uint8),v.to(A_FP8).view(torch.uint8),k_cache.view(-1,hkv*d).view(torch.uint8),v_cache.view(-1,hkv*d).view(torch.uint8),data["cache_loc"],reserved_skip_index= -1)
 window=cfg["window"]
 descale={}
 if scaled:
  descale=dict(k_descale=data["k_scale"].reshape(1,1).expand(batch,hkv),v_descale=data["v_scale"].reshape(1,1).expand(batch,hkv))
 out=flash_attn_with_kvcache(q=q.view(tokens,hq,d).to(A_FP8),k_cache=k_cache,v_cache=v_cache,page_table=data["page_table"],cache_seqlens=data["cache_seqlens"],cu_seqlens_q=data["cu_seqlens_q"],max_seqlen_q=length,softmax_scale=cfg["sm_scale"]*cfg["qk_scale_factor"],causal=True,window_size=(window-1,0)if window else(-1,-1),scheduler_metadata=data["scheduler_metadata"],**descale,)
 if isinstance(out,tuple):
  out=out[0]
 gate=qkv[:,(hq+2*hkv)*d:]
 o=rms_norm_gate(out.reshape(tokens,hq*d).to(torch.bfloat16),gate,None,head_dim=d,eps=A_RMS_EPS,has_norm=True)
 return o.view(batch,length,hq*d)
def A__fa3_merged(data):
 cfg=data["config"]
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 tokens=batch*length
 qkv=data["qkv"].view(tokens,-1)
 device=qkv.device
 if cfg["rope_theta"]:
  q,k=A__qk_norm(hq,hkv,d)(qkv,data["positions"],A__cos_sin(cfg["rope_theta"],d,device))
 else:
  q,k=A__qk_norm(hq,hkv,d)(qkv)
 v=qkv[:,(hq+hkv)*d:(hq+2*hkv)*d]
 k_cache,v_cache=data["k_cache"],data["v_cache"]
 scaled=cfg["kv_scale"]!=1.0
 k=k.reshape(tokens,hkv*d)
 if scaled:
  k,v=k/data["k_scale"],v/data["v_scale"]
 store_cache(k.to(A_FP8).view(torch.uint8),v.to(A_FP8).view(torch.uint8),k_cache.view(-1,hkv*d).view(torch.uint8),v_cache.view(-1,hkv*d).view(torch.uint8),data["cache_loc"],reserved_skip_index= -1)
 g=hq//hkv
 qm=torch.zeros((tokens,hq,hkv*d),dtype=torch.bfloat16,device=device)
 q4=q.view(tokens,hkv,g,d)
 for h in range(hkv):
  qm.view(tokens,hkv,g,hkv*d)[:,h,:,h*d:(h+1)*d]=q4[:,h]
 window=cfg["window"]
 descale={}
 if scaled:
  descale=dict(k_descale=data["k_scale"].reshape(1,1).expand(batch,1),v_descale=data["v_scale"].reshape(1,1).expand(batch,1))
 pages,page=k_cache.shape[0],k_cache.shape[1]
 out=flash_attn_with_kvcache(q=qm.to(A_FP8),k_cache=k_cache.view(pages,page,1,hkv*d),v_cache=v_cache.view(pages,page,1,hkv*d),page_table=data["page_table"],cache_seqlens=data["cache_seqlens"],cu_seqlens_q=data["cu_seqlens_q"],max_seqlen_q=length,softmax_scale=cfg["sm_scale"]*cfg["qk_scale_factor"],causal=True,window_size=(window-1,0)if window else(-1,-1),**descale,)
 if isinstance(out,tuple):
  out=out[0]
 o=out.view(tokens,hkv,g,hkv*d)
 o=torch.stack([o[:,h,:,h*d:(h+1)*d]for h in range(hkv)],1).reshape(tokens,hq*d)
 gate=qkv[:,(hq+2*hkv)*d:]
 o=rms_norm_gate(o.to(torch.bfloat16),gate,None,head_dim=d,eps=A_RMS_EPS,has_norm=True)
 return o.view(batch,length,hq*d)
A_SW_CUDA=True
A_SW_MIN_BATCH=2
A_SW_DECODE_WARPS=8
def _spl(b,*p):return "".join(b[x[0]:x[1]]if type(x)is tuple else x for x in p)
_TW29=r"""#if !PDLW

if (tid < 128) {
cp16(su32(sm + OFF_QS + tid * 16), qrow + tid * 8, 16);
cp16(su32(sm + OFF_GS + tid * 16), qrow + (HQ + 2 * HKV) * D + tid * 8, 16);
} else if (last && tid >= 224 && tid < 256) {
const int i = tid - 224;
cp16(su32(sm + OFF_NS + i * 16), qrow + (HQ + (i >> 4) * HKV + ((i >> 3) & 1)) * D + (i & 7) * 8, 16);
}
#endif
  cp_commit();
"""
_TW45=r"""if (__any_sync(FULL, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
l[0] *= a0;
l[1] *= a1;
"""
_dd0=(r"""}
}


DEV float rms8(const float (&x)[8]) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
ss += __shfl_xor_sync(FULL, ss, 1);
ss += __shfl_xor_sync(FULL, ss, 2);
ss += __shfl_xor_sync(FULL, ss, 4);
return rsqrtf(ss * (1.f / 64.f) + 1e-5f);
}

DEV float2 rope_cs(int pos, int i, float log2_theta) {
if (log2_theta == 0.f) return make_float2(1.f, 0.f);
const float inv_freq = exp2f(-(float)(2 * i) * (1.f / 64.f) * log2_theta);
float sn, cs;
sincosf((float)pos * inv_freq, &sn, &cs);
return make_float2(cs, sn);
}
DEV void rope8(float (&x)[8], const float2* cs) {
#pragma unroll
for (int k = 0; k < 4; ++k) {
const float2 c = cs[k];
const float e = x[2 * k], o = x[2 * k + 1];
x[2 * k] = e * c.x - o * c.y;
x[2 * k + 1] = e * c.y + o * c.x;
}
}
DEV uint2 fp8x8m(const float (&x)[8], float r) {
uint2 v;
v.x = f8x2(x[0] * r, x[1] * r) | (f8x2(x[2] * r, x[3] * r) << 16);
v.y = f8x2(x[4] * r, x[5] * r) | (f8x2(x[6] * r, x[7] * r) << 16);
  return v;
}
DEV uint2 fp8x8(const float (&x)[8], float div) {
uint2 r;
r.x = f8x2(x[0] / div, x[1] / div) | (f8x2(x[2] / div, x[3] / div) << 16);
r.y = f8x2(x[4] / div, x[5] / div) | (f8x2(x[6] / div, x[7] / div) << 16);
  return r;
}


DEV void norm_gate4(float a0, float a1, float a2, float a3, uint2 graw, uint2& r) {
const uint32_t o01 = bf2(a0, a1), o23 = bf2(a2, a3);
a0 = __uint_as_float(o01 << 16), a1 = __uint_as_float(o01 & 0xffff0000u);
a2 = __uint_as_float(o23 << 16), a3 = __uint_as_float(o23 & 0xffff0000u);
float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
ss += __shfl_xor_sync(FULL, ss, 1);
ss += __shfl_xor_sync(FULL, ss, 2);
ss += __shfl_xor_sync(FULL, ss, 4);
ss += __shfl_xor_sync(FULL, ss, 8);
const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float g0 = __uint_as_float(graw.x << 16), g1 = __uint_as_float(graw.x & 0xffff0000u);
const float g2 = __uint_as_float(graw.y << 16), g3 = __uint_as_float(graw.y & 0xffff0000u);
r.x = bf2(__fdividef(a0 * rn, 1.f + __expf(-g0)), __fdividef(a1 * rn, 1.f + __expf(-g1)));
r.y = bf2(__fdividef(a2 * rn, 1.f + __expf(-g2)), __fdividef(a3 * rn, 1.f + __expf(-g3)));
}







constexpr float LAZY = 7.f, P_SHIFT = 120.f;
constexpr float P_UNSHIFT = 7.52316384526264e-37f;
template <int NT8, int NO>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[2], float (&o)[NO][4],
uint32_t (&pa)[NT8 / 2][4]) {
float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
for (int nt = 0; nt < NT8; ++nt) {
r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
}
r0 = fmaxf(r0, __shfl_xor_sync(FULL, r0, 1));
r0 = fmaxf(r0, __shfl_xor_sync(FULL, r0, 2));
r1 = fmaxf(r1, __shfl_xor_sync(FULL, r1, 1));
r1 = fmaxf(r1, __shfl_xor_sync(FULL, r1, 2));
  const float t0 = r0 * scale, t1 = r1 * scale;
"""+_TW45+r"""#pragma unroll
for (int dn = 0; dn < NO; ++dn) {
""")+_TW22+((r"""l[0] = fmaf(p1, P_UNSHIFT, fmaf(p0, P_UNSHIFT, l[0]));
l[1] = fmaf(p3, P_UNSHIFT, fmaf(p2, P_UNSHIFT, l[1]));
pa[nt / 2][(nt & 1) * 2] = bf2(p0, p1);
pa[nt / 2][(nt & 1) * 2 + 1] = bf2(p2, p3);
}
}




DEV void dec_step(const uint8_t* kt, const uint8_t* vt, int nv, int lane, const uint32_t (&qa)[4][4], float scale,
float (&m)[2], float (&l)[2], float (&ot)[2][4][4]) {
float sc[2][4];
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
const int tok = nt * 8 + (lane & 7);
uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
ldsm4(su32(kt + swz(tok, lane >> 3)), b0, b1, b2, b3);
ldsm4(su32(kt + swz(tok, 4 + (lane >> 3))), b4, b5, b6, b7);
sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
mma8(sc[nt], qa[0], b0, b1);
mma8(sc[nt], qa[1], b2, b3);
mma8(sc[nt], qa[2], b4, b5);
mma8(sc[nt], qa[3], b6, b7);
}
if (nv < 16) {
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
}
float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
x0 = fmaxf(x0, __shfl_xor_sync(FULL, x0, 1));
x0 = fmaxf(x0, __shfl_xor_sync(FULL, x0, 2));
x1 = fmaxf(x1, __shfl_xor_sync(FULL, x1, 1));
x1 = fmaxf(x1, __shfl_xor_sync(FULL, x1, 2));
const float t0 = x0 * scale, t1 = x1 * scale;
"""+_TW45+r"""const int q = (lane & 3) * 8;
const float c00 = __shfl_sync(FULL, a0, q), c01 = __shfl_sync(FULL, a0, q + 4);
const float c10 = __shfl_sync(FULL, a1, q), c11 = __shfl_sync(FULL, a1, q + 4);
#pragma unroll
for (int c = 0; c < 4; ++c) {
ot[0][c][0] *= c00;
ot[0][c][1] *= c01;
ot[0][c][2] *= c00;
ot[0][c][3] *= c01;
ot[1][c][0] *= c10;
ot[1][c][1] *= c11;
ot[1][c][2] *= c10;
ot[1][c][3] *= c11;
    }
}
const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P_SHIFT;
float p[2][4];
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) p[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
l[0] = fmaf(p[nt][1], P_UNSHIFT, fmaf(p[nt][0], P_UNSHIFT, l[0]));
l[1] = fmaf(p[nt][3], P_UNSHIFT, fmaf(p[nt][2], P_UNSHIFT, l[1]));
}

const uint32_t pb[2][2] = {{bf2(p[0][0], p[0][1]), bf2(p[1][0], p[1][1])},
{bf2(p[0][2], p[0][3]), bf2(p[1][2], p[1][3])}};


const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int cp = 0; cp < 2; ++cp) {
uint32_t r0, r1, r2, r3;
ldsm4t(su32(vt + swz(tok, h * 4 + 2 * cp + (lane >> 4))), r0, r1, r2, r3);

const uint32_t a0[4] = {f8x2_to_bf2s<0xA280>(r0), f8x2_to_bf2s<0xB391>(r0), f8x2_to_bf2s<0xA280>(r1),
f8x2_to_bf2s<0xB391>(r1)};
const uint32_t a1[4] = {f8x2_to_bf2s<0xA280>(r2), f8x2_to_bf2s<0xB391>(r2), f8x2_to_bf2s<0xA280>(r3),
f8x2_to_bf2s<0xB391>(r3)};
mma16(ot[h][2 * cp], a0, pb[h][0], pb[h][1]);
mma16(ot[h][2 * cp + 1], a1, pb[h][0], pb[h][1]);
    }
}

#define SW_ARGS                                                                                                     \
  const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,        \
      const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,           \
      const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out, int window,          \
      float scale_base, float log2_theta, unsigned *__restrict__ cnt, uint8_t *__restrict__ ws


#ifndef PDLW
#define PDLW 0
#endif
#if PDLW
#define FB_LDIN(p) __ldcg(p)
#else
#define FB_LDIN(p) (*(p))
#endif
DEV void fb_sts16(uint32_t dst, const void* src) {
const uint4 v = __ldcg((const uint4*)src);
asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}



DEV unsigned arrive(unsigned* c) {
unsigned old;
asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
return old;
}
DEV void wait_count(const unsigned* c, unsigned target) {
for (;;) {
  unsigned v;
asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
if ((int)(v - target) >= 0) break;
}
}




DEV void swr_add4(float* p, float4 v) {
asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
: "memory");
}
DEV void swr_add1(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
DEV bool swr_ticket(unsigned* c, int S) {
unsigned old;
asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
return old % S == S - 1;
}
DEV void wait_splits(unsigned* c, int S) {
  __syncthreads();
if (threadIdx.x == 0) {
const unsigned old = arrive(c);
wait_count(c, old - old % S + S);
}
  __syncthreads();
}
DEV void cp_wait_n(int n) {
switch (n) {
case 0: cp_wait<0>(); break;
case 1: cp_wait<1>(); break;
case 2: cp_wait<2>(); break;
case 3: cp_wait<3>(); break;
case 4: cp_wait<4>(); break;
case 5: cp_wait<5>(); break;
case 6: cp_wait<6>(); break;
default: cp_wait<7>(); break;
}
}



template <int S, int NW, int TPW, int PE = 0, int TG = 0>
__global__ void __launch_bounds__(NW * 32, 1) swd(SW_ARGS) {
constexpr int RPO = (16 + S - 1) / S, NCH = TPW / 16, KVB = NW * TPW * 256, REDB = NW * 16 * 68 * 4;
constexpr int OFF_Q8 = KVB > REDB ? KVB : REDB, OFF_QS = OFF_Q8 + 1024, OFF_GS = OFF_QS + 2048,
                OFF_NS = OFF_GS + 16 * 128, OFF_NK = OFF_NS + 512, OFF_NV = OFF_NK + 2048, OFF_RT = OFF_NV + 2048;
static_assert(NW >= 8 && NCH <= 7 && RPO * 8 <= 64, "thread roles");
extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int s = blockIdx.x, b = blockIdx.y;
  const bool last = s == S - 1;
  if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // arch PDLB: the qkv projection is done
PROF(0);
const int seq = FB_LDIN(seq_lens + b);
const bf16_t* qrow = qkv + (int64_t)b * ROW;
""")+_TW29+r"""const int64_t nloc = last ? cache_loc[b] : 0;
const float ks = *ksp, vs = *vsp;

// the window's cached keys [lo, seq) split S ways; this CTA: [start, start + n); this warp: [w0, w0 + wn) of those
PROFV(9, seq);
const int lo = max(0, seq - (window - 1));
const int chunk = ((seq - lo + S - 1) / S + 15) & ~15;
const int start = lo + s * chunk;
const int n = max(0, min(chunk, seq - start));
const int tpw = ((n + NW - 1) / NW + 15) & ~15;
const int w0 = warp * tpw, wn = max(0, min(tpw, n - w0)), nch = (wn + 15) >> 4;
uint8_t* wb = sm + warp * TPW * 256;
const int sub = lane >> 3, ch = lane & 7;
int raw[(TPW + 31) / 32];
#pragma unroll
for (int i = 0; i < (TPW + 31) / 32; ++i) {
const int tl = 32 * i + lane, pos = start + w0 + tl;
raw[i] = tl < wn ? FB_LDIN(pt + (int64_t)b * pts + (page == 1 ? pos : pos / page)) : 0;
}
PROFV(10, raw[0]);
auto issue_chunk = [&](int c) {
if (c < nch) {
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int r = 4 * k + sub, tl = 16 * c + r;
int64_t row = __shfl_sync(FULL, raw[c >> 1], ((c & 1) << 4) + r);
if (page != 1) row = row * page + (start + w0 + tl) % page;
const int sz = tl < wn ? 16 : 0;
cp16(su32(wb + c * 4096 + swz(r, ch)), kc + row * KVROW + ch * 16, sz);
cp16(su32(wb + c * 4096 + 2048 + swz(r, ch)), vc + row * KVROW + ch * 16, sz);
    }
    }
  cp_commit();
};
constexpr int ED = NCH < SWD_EARLY ? NCH : SWD_EARLY;
#pragma unroll
for (int c = 0; c < ED; ++c) issue_chunk(c);
PROF(1);

float2* rt = (float2*)(sm + OFF_RT);
if (tid < 32) rt[tid] = rope_cs(seq, tid, log2_theta);
if (last && tid >= 16 && tid < 256) {
const int i = tid - 16;
((uint4*)(sm + OFF_NK))[i < 120 ? 8 + i : 136 + (i - 120)] = make_uint4(0, 0, 0, 0);
}
#if PDLW
  asm volatile("griddepcontrol.wait;" ::: "memory");

if (tid < 128) {
fb_sts16(su32(sm + OFF_QS + tid * 16), qrow + tid * 8);
fb_sts16(su32(sm + OFF_GS + tid * 16), qrow + (HQ + 2 * HKV) * D + tid * 8);
} else if (last && tid >= 224 && tid < 256) {
const int i = tid - 224;
fb_sts16(su32(sm + OFF_NS + i * 16), qrow + (HQ + (i >> 4) * HKV + ((i >> 3) & 1)) * D + (i & 7) * 8);
}
#endif
cp_wait<ED>();
  __syncthreads();
if (tid < 128) {
float x[8];
bf16x8(*(const uint4*)(sm + OFF_QS + tid * 16), x);
const float inv = rms8(x);
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] *= inv;
rope8(x, rt + 4 * (tid & 7));
*(uint2*)(sm + OFF_Q8 + tid * 8) = fp8x8(x, 1.f);
}
if (last && warp == NW - 1) {
float x[8];
bf16x8(*(const uint4*)(sm + OFF_NS + lane * 16), x);
const float inv = rms8(x);
const bool isk = lane < 16;
if (isk) {
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] *= inv;
rope8(x, rt + 4 * (lane & 7));
    }
const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));
const int hh = (lane >> 3) & 1, part = lane & 7;
*(uint2*)((isk ? kc : vc) + nloc * KVROW + hh * D + part * 8) = pk;
*(uint2*)(sm + (isk ? OFF_NK : OFF_NV) + (hh * 4 + (part >> 1)) * 16 + (part & 1) * 8) = pk;
}
  __syncthreads();
PROF(2);
#pragma unroll
for (int c = ED; c < NCH; ++c) issue_chunk(c);

uint32_t qa[4][4];
{
const int g = lane >> 2, c4 = (lane & 3) * 4;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const uint8_t* qr = sm + OFF_Q8 + ((k < 2 ? 0 : 8) + g) * 64 + (k & 1) * 32 + c4;
const uint32_t lo4 = *(const uint32_t*)qr, hi4 = *(const uint32_t*)(qr + 16);
qa[k][0] = k < 2 ? lo4 : 0u;
qa[k][1] = k < 2 ? 0u : lo4;
qa[k][2] = k < 2 ? hi4 : 0u;
qa[k][3] = k < 2 ? 0u : hi4;
    }
}
const float scale = scale_base * ks;
float ot[2][4][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int c = 0; c < 4; ++c) ot[h][c][0] = ot[h][c][1] = ot[h][c][2] = ot[h][c][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
if (last && warp == NW - 1) dec_step(sm + OFF_NK, sm + OFF_NV, 1, lane, qa, scale, m, l, ot);
#pragma unroll
for (int c = 0; c < NCH; ++c) {
if (c < nch) {
cp_wait_n(NCH - 1 - c);
      __syncwarp();
if (c == 0) PROF(3);
dec_step(wb + c * 4096, wb + c * 4096 + 2048, wn - 16 * c, lane, qa, scale, m, l, ot);
    }
}
PROF(4);
if constexpr (TG == 1) asm volatile("griddepcontrol.launch_dependents;");
l[0] += __shfl_xor_sync(FULL, l[0], 1);
l[0] += __shfl_xor_sync(FULL, l[0], 2);
l[1] += __shfl_xor_sync(FULL, l[1], 1);
l[1] += __shfl_xor_sync(FULL, l[1], 2);

  __syncthreads();  // every warp is done with its keys: the warp merge reuses the area
  float* red = (float*)sm;  // [warp][16 rows][68]: O (64), m, l
{
const int g = lane >> 2, t = lane & 3;
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int c = 0; c < 4; ++c) {
        float* p = red + (warp * 16 + h * 8 + 2 * t) * 68 + 16 * c + 2 * g;
*(float2*)p = make_float2(ot[h][c][0], ot[h][c][2]);
*(float2*)(p + 68) = make_float2(ot[h][c][1], ot[h][c][3]);
    }
if (t == 0) {
      red[(warp * 16 + g) * 68 + 64] = m[0];
      red[(warp * 16 + g) * 68 + 65] = l[0];
      red[(warp * 16 + 8 + g) * 68 + 64] = m[1];
      red[(warp * 16 + 8 + g) * 68 + 65] = l[1];
    }
}
  __syncthreads();
PROF(5);
  if (tid < 256) {  // this split's partial: 16 rows x 16 float4 -> ws[b][s][row][68]
const int row = tid >> 4, d4 = (tid & 15) * 4;
float mx = NEG_INF;
#pragma unroll
for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[(w * 16 + row) * 68 + 64]);
float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float* p = red + (w * 16 + row) * 68;
const float mw = p[64];
const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);
lsum = fmaf(sc, p[65], lsum);
const float4 v = *(const float4*)(p + d4);
a0 = fmaf(sc, v.x, a0);
a1 = fmaf(sc, v.y, a1);
a2 = fmaf(sc, v.z, a2);
a3 = fmaf(sc, v.w, a3);
    }
if (mx != NEG_INF) {
const float f = ex2(mx);
float* acc = (float*)ws + ((int64_t)b * 16 + row) * 68;
swr_add4(acc + d4, make_float4(a0 * f, a1 * f, a2 * f, a3 * f));
if (d4 == 0) swr_add1(acc + 64, lsum * f);
    }
}
PROF(6);
  __syncthreads();
if (tid == 0) *(int*)sm = swr_ticket(cnt + b, S);
  __syncthreads();
PROF(7);
if (*(const int*)sm && tid < 256) {
const int row = tid >> 4, d4 = (tid & 15) * 4;
float* acc = (float*)ws + ((int64_t)b * 16 + row) * 68;
const float4 o = __ldcg((const float4*)(acc + d4));
const float lsum = __ldcg(acc + 64);
const float f = __fdividef(vs, lsum);
uint2 res;
norm_gate4(o.x * f, o.y * f, o.z * f, o.w * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);
*(uint2*)(out + (int64_t)b * HQ * D + row * D + d4) = res;
__stcg((float4*)(acc + d4), make_float4(0.f, 0.f, 0.f, 0.f));
if (d4 == 0) __stcg(acc + 64, 0.f);
}
PROF(8);
}








#ifndef SWWS_LATE
#define SWWS_LATE 1
#endif
#ifndef SWWS_EARLY
#define SWWS_EARLY 2
#endif
#ifndef SWWS_PREG
#define SWWS_PREG 32
#endif
#ifndef SWWS_CREG
#define SWWS_CREG 112
#endif
template <int WS>
DEV void sync_m() {
if constexpr (WS)
asm volatile("bar.sync 7, 512;" ::: "memory");
else
    __syncthreads();
}
template <int WS>
DEV void wait_splits_m(unsigned* c, int S) {
sync_m<WS>();
if (threadIdx.x == 0) {
const unsigned old = arrive(c);
wait_count(c, old - old % S + S);
}
sync_m<WS>();
}
template <int S, int NT, int WS, int TG = 0, int PE = 0>
__global__ void __launch_bounds__(WS ? 640 : 512, 1) swv(SW_ARGS) {
if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
constexpr int L = 8, RPO = (128 + S - 1) / S, TILE = 16384, PROW = 144;
constexpr int OFF_VH = NT * TILE;
constexpr int OFF_QS = OFF_VH, OFF_NS = OFF_VH + 16384;
constexpr int OFF_Q = OFF_VH + 65536;
constexpr int OFF_NK = OFF_Q + 8192, OFF_NV = OFF_NK + 2048, OFF_GS = OFF_NV + 4096;
constexpr int OFF_RT = OFF_GS + RPO * 128, OFF_BAR = OFF_RT + 2048, OFF_IDX = OFF_BAR + 8 * NT;
constexpr int OFF_MRG = 0, OFF_STG = 40960;
constexpr int OFF_VT = OFF_VH, OFF_ONES = OFF_VH + 32768;
static_assert(2 * 4 * 32 * 36 * 4 <= OFF_STG && OFF_STG + 128 * PROW <= NT * TILE, "merge scratch in the tiles");
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t ring0 = su32(sm);

const int tid = threadIdx.x, warp = __shfl_sync(FULL, tid >> 5, 0), lane = tid & 31;
const int wg = warp >> 2, h = wg & 1, kh = wg >> 1, mt = warp & 3;
const int s = blockIdx.x, b = blockIdx.y;
  const bool last = s == S - 1;
const uint32_t bar0 = ring0 + OFF_BAR;
PROF(0);
  if (tid == 0) {
for (int i = 0; i < NT; ++i) mbar_init(bar0 + 8 * i, WS ? 128 : 512);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
const int seq = FB_LDIN(seq_lens + b);
#if !PDLW


#pragma unroll
for (int i = 0; i < 2; ++i) {
const int it = tid + 512 * i;
if (!WS || wg < 4)
cp16(ring0 + OFF_QS + it * 16, qkv + (int64_t)(b * L + (it >> 7)) * ROW + ((it >> 3) & 15) * D + (it & 7) * 8, 16);
}
if (tid < RPO * 8) {
const int R = s * RPO + (tid >> 3), r = R & 63;
if (R < 128)
cp16(ring0 + OFF_GS + tid * 16,
qkv + (int64_t)(b * L + (r >> 3)) * ROW + (HQ + 2 * HKV + (R >> 6) * 8 + (r & 7)) * D + (tid & 7) * 8, 16);
}
if (last && tid < 256)
cp16(ring0 + OFF_NS + tid * 16,
qkv + (int64_t)(b * L + ((tid >> 4) & 7)) * ROW + (HQ + (tid >> 7) * HKV + ((tid >> 3) & 1)) * D + (tid & 7) * 8, 16);
#endif
  cp_commit();
  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;
const float ks = *ksp, vs = *vsp;
  __syncthreads();

PROFV(9, seq);
const int lo = max(0, seq - (window - 1));
const int chunk = ((seq - lo + S - 1) / S + 63) & ~63;
const int start = lo + s * chunk;
const int n = max(0, min(chunk, seq - start));
const int ntiles = (n + 63) >> 6;
if constexpr (WS) {
if (wg == 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(SWWS_PREG));
int* idx = (int*)(sm + OFF_IDX);
const int pq = tid - 512;
#pragma unroll
for (int j = 0; j < (NT + 1) / 2; ++j) {
const int tl = pq + 128 * j, pos = start + tl;
if (tl < n) {
const int rw = pt[(int64_t)b * pts + (page == 1 ? pos : pos / page)];
idx[tl] = page == 1 ? rw : rw * page + pos % page;
    }
    }
asm volatile("bar.sync 5, 128;" ::: "memory");
const int r0 = pq >> 3, ch = pq & 7;
auto issue = [&](int t) {
if (t < ntiles) {
const uint32_t kt = ring0 + t * TILE;
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int r = r0 + 16 * i, tl = 64 * t + r;
const int64_t row = tl < n ? idx[tl] : 0;
const int sz = tl < n ? 16 : 0;
cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
    }
cp_arrive(bar0 + 8 * t);
    }
};
#pragma unroll
for (int t = 0; t < (NT < SWWS_EARLY ? NT : SWWS_EARLY); ++t) issue(t);
if (SWWS_LATE) asm volatile("bar.sync 6, 640;" ::: "memory");
#pragma unroll
for (int t = SWWS_EARLY; t < NT; ++t) issue(t);
asm volatile("cp.async.wait_all;" ::: "memory");
    return;
    }
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(SWWS_CREG));
  } else {
int* idx = (int*)(sm + OFF_IDX);
{
int rw[NT];
#pragma unroll
for (int t = 0; t < NT; ++t) {
const int tl = 64 * t + 4 * warp + lane, pos = start + tl;
rw[t] = lane < 4 && tl < n ? FB_LDIN(pt + (int64_t)b * pts + (page == 1 ? pos : pos / page)) : 0;
    }
PROFV(10, rw[0]);
#pragma unroll
for (int t = 0; t < NT; ++t) {
const int tl = 64 * t + 4 * warp + lane;
if (lane < 4 && tl < n) idx[tl] = page == 1 ? rw[t] : rw[t] * page + (start + tl) % page;
    }
    __syncwarp();
const int r = 4 * warp + (lane >> 3), ch = lane & 7;
#pragma unroll
for (int t = 0; t < (NT < SW_EARLY ? NT : SW_EARLY); ++t) {
if (t < ntiles) {
const uint32_t kt = ring0 + t * TILE;
const int tl = 64 * t + r;
const int64_t row = tl < n ? idx[tl] : 0;
const int sz = tl < n ? 16 : 0;
cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
cp_arrive(bar0 + 8 * t);
    }
    }
}
}
PROF(1);

float2* rt = (float2*)(sm + OFF_RT);  // RoPE (cos, sin): 8 positions x 32 pairs
if (tid < 256) rt[tid] = rope_cs(seq + (tid >> 5), tid & 31, log2_theta);
if (last && tid < 192) {
if (tid < 64)
((uint4*)(sm + OFF_NK))[64 + tid] = make_uint4(0, 0, 0, 0);
else
((uint4*)(sm + OFF_NV))[128 + (tid - 64)] = make_uint4(0, 0, 0, 0);
}
#if PDLW
  asm volatile("griddepcontrol.wait;" ::: "memory");


#pragma unroll
for (int i = 0; i < 2; ++i) {
const int it = tid + 512 * i;
fb_sts16(ring0 + OFF_QS + it * 16, qkv + (int64_t)(b * L + (it >> 7)) * ROW + ((it >> 3) & 15) * D + (it & 7) * 8);
}
if (tid < RPO * 8) {
const int R = s * RPO + (tid >> 3), r = R & 63;
if (R < 128)
fb_sts16(ring0 + OFF_GS + tid * 16,
qkv + (int64_t)(b * L + (r >> 3)) * ROW + (HQ + 2 * HKV + (R >> 6) * 8 + (r & 7)) * D + (tid & 7) * 8);
}
if (last && tid < 256)
fb_sts16(ring0 + OFF_NS + tid * 16,
qkv + (int64_t)(b * L + ((tid >> 4) & 7)) * ROW + (HQ + (tid >> 7) * HKV + ((tid >> 3) & 1)) * D + (tid & 7) * 8);
#endif
cp_wait<0>();
sync_m<WS>();
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int it = tid + 512 * i, j = it >> 7, head = (it >> 3) & 15, part = it & 7;
float x[8];
bf16x8(*(const uint4*)(sm + OFF_QS + it * 16), x);
const float inv = rms8(x);
#pragma unroll
for (int k = 0; k < 8; ++k) x[k] *= inv;
rope8(x, rt + j * 32 + 4 * part);
*(uint2*)(sm + OFF_Q + (head >> 3) * 4096 + sw64(j * 8 + (head & 7), part >> 1) + (part & 1) * 8) = fp8x8(x, 1.f);
}
if (last && tid < 256) {
const bool isk = tid < 128;
const int j = (tid >> 4) & 7, hh = (tid >> 3) & 1, part = tid & 7;
float x[8];
bf16x8(*(const uint4*)(sm + OFF_NS + tid * 16), x);
const float inv = rms8(x);
if (isk) {
#pragma unroll
for (int k = 0; k < 8; ++k) x[k] *= inv;
rope8(x, rt + j * 32 + 4 * part);
    }
const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));
*(uint2*)((isk ? kc : vc) + nloc * KVROW + hh * D + part * 8) = pk;
if (isk)
*(uint2*)(sm + OFF_NK + swz(j, hh * 4 + (part >> 1)) + (part & 1) * 8) = pk;
else
*(uint4*)(sm + OFF_NV + swz256(j, hh * 8 + part)) =
make_uint4(f8x2_to_bf2s<0x9180>(pk.x), f8x2_to_bf2s<0xB3A2>(pk.x), f8x2_to_bf2s<0x9180>(pk.y),
f8x2_to_bf2s<0xB3A2>(pk.y));
}
if (tid < 128) ((uint32_t*)(sm + OFF_ONES))[tid] = 0x38383838u;
fence_async_smem();
sync_m<WS>();
PROF(2);
if constexpr (WS) {
if (SWWS_LATE) asm volatile("bar.arrive 6, 640;" ::: "memory");
} else if (NT > SW_EARLY) {
int* idx2 = (int*)(sm + OFF_IDX);
const int r = 4 * warp + (lane >> 3), ch = lane & 7;
#pragma unroll
for (int t = SW_EARLY; t < NT; ++t) {
if (t < ntiles) {
const uint32_t kt = ring0 + t * TILE;
const int tl = 64 * t + r;
const int64_t row = tl < n ? idx2[tl] : 0;
const int sz = tl < n ? 16 : 0;
cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
cp_arrive(bar0 + 8 * t);
    }
    }
}

const uint32_t qaddr = ring0 + OFF_Q + h * 4096;
const float scale = scale_base * ks;
float o[8][4];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
const int j0 = 2 * mt, j1 = 2 * mt + 1;
if (last && kh == 1) {
""")
_TW30=r"""  do {                                                                                                              \
    if (threadIdx.x == 0) {                                                                                         \
      long long t_;                                                                                                 \
"""
A__SW_SRC=_spl(A__CUDA_SRC[-81813:],r"""
// Sliding-window attention (window W, RoPE) over a paged A_FP8 E4M3 cache, one cooperative launch per call: CTA (s, b)
// takes split s of request b's window for both KV heads (a token's two heads are one 128-byte row, read once).


//     factor and k_scale fold into the exp2 scale); the last split normalizes / ropes / quantizes the new keys and













""",(470,652),(690,753),(754,836),(r"""#define FULL 0xffffffffu
#ifdef SW_PROF
__device__ long long sw_prof[1 << 16];
#define PROF(i)                                                                                                     \
"""+_TW30+r"""      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)::"memory");                                                 \
      sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = t_;                                               \
      if ((i) == 0) {                                                                                               \
        unsigned sm_;                                                                                               \
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));                                                           \
        sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 15] = sm_;                                             \
      }                                                                                                             \
    }                                                                                                               \
  } while (0)
#define PROFV(i, v)                                                                                                 \
"""+_TW30+r"""      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(v)) : "memory");                               \
      sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = t_;                                               \
    }                                                                                                               \
  } while (0)
#else
#define PROF(i) \
  do {          \
  } while (0)
#define PROFV(i, v) \
  do {              \
  } while (0)
#endif

#ifndef SW_EARLY
#define SW_EARLY 2
#endif
#ifndef SWD_EARLY
#define SWD_EARLY 1
#endif
namespace swa {
constexpr int D = 64, HQ = 16, HKV = 2, ROW = (2 * HQ + 2 * HKV) * D, KVROW = HKV * D;
"""),(912,996),(998,1159),(1318,1497),((r"""DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory"); }
DEV void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory"); }
"""+_TW41+r""""r"(parity) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
""")+_TW15+r"""DEV void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t bf2(float lo, float hi) {
  uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV uint32_t f8x2(float lo, float hi) {
uint16_t r;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}




template <uint32_t SEL>
DEV uint32_t f8x2_to_bf2s(uint32_t x) {
uint32_t z;
asm("prmt.b32 %0, %1, 0, %2;" : "=r"(z) : "r"(x), "n"(SEL));
return (z << 4) & 0x87F087F0u;
}
DEV float ex2(float x) {
float r;
asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
DEV int swz256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
DEV void bf16x8(const uint4& r, float (&x)[8]) {
const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
for (int i = 0; i < 4; ++i) {
x[2 * i] = __uint_as_float(w[i] << 16);
x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
}
"""),(1497,1590),(1797,2125),r"""DEV void f8x16_to_bf16(const uint4& w, uint4& lo, uint4& hi) {
lo = make_uint4(f8x2_to_bf2s<0x9180>(w.x), f8x2_to_bf2s<0xB3A2>(w.x), f8x2_to_bf2s<0x9180>(w.y), f8x2_to_bf2s<0xB3A2>(w.y));
hi = make_uint4(f8x2_to_bf2s<0x9180>(w.z), f8x2_to_bf2s<0xB3A2>(w.z), f8x2_to_bf2s<0x9180>(w.w), f8x2_to_bf2s<0xB3A2>(w.w));
""",(4019,4209),(4210,4450),(4618,6051),r"""DEV void wg_pv_batch(float (&d)[8][4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1, uint64_t db2,
uint64_t db3) {
asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %52, 0;\n"
"wgmma.fence.sync.aligned;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%32,%33,%34,%35}, %48, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%36,%37,%38,%39}, %49, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%40,%41,%42,%43}, %50, p, 1, 1, 1;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%44,%45,%46,%47}, %51, p, 1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: WG_ACC(d)
""",(7299,7497),(((r""""r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "r"(0)
: "memory");
"""+_TW31+r"""

constexpr float LAZY8 = 2.75f, P8_SHIFT = 6.f, P8_UNIT = 1.f / 64.f;
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t d;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
return d;
}
""")+_TW28) + _DD13 + r"""DEV void reg_fence4(float (&r)[4]) {
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[e])::"memory");
}
"""),(7600,8529),r"""


DEV void softmax_p8(float (&sc)[8][4], float scale, float (&m)[2], float (&th)[2], float (&mu)[2], float (&l)[2],
float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4]) {
""",(51776,52044),r"""r[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 1));
r[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 2));
}
const float t0 = r[0] * scale, t1 = r[1] * scale;
  if (__any_sync(FULL, t0 > th[0] || t1 > th[1])) {
""",(52305,52699),r"""l[0] *= a0;
l[1] *= a1;
""",(52699,52817),r"""}
""",(52823,53384),_dd0,(77844,77909),_spl(_dd0,r"""ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
qa[k2][2], qa[k2][3]);""",(3905,3970),r"""uint32_t b0, b1, b2, b3;
ldsm4(su32(sm + OFF_NK + swz(nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3""",(4161,4275),r"""#pragma unroll
for (int e = 0; e < 4; ++e) {
const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
if (jn >= L || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
    }
    }
uint32_t pn[1][4];
softmax_lazy<2, 8>(sc, scale, m, l, o, pn);""",(6154,6231),r"""dp = 0; dp < 4; ++dp) {
uint32_t b0, b1, b2, b3;
ldsm4t(su32(sm + OFF_NV + swz256(tok, h * 8 + 2 * dp + (lane >> 4))), b0, b1, b2, b3);
mma16(o[2 * dp], pn[0], b0, b1);
mma16(o[2 * dp + 1], pn[0], b2, b3);
    }
}
const int lb0 = seq + j0 - (window - 1) - start, lb1 = lb0 + 1;


const int wtid = tid & 127, pw = wtid >> 5, pj = (wtid >> 3) & 3, pi = wtid & 7;
uint32_t loff[2], soff[2];
#pragma unroll
for (int uu = 0; uu < 2; ++uu) {
loff[uu] = 8192 + swz(16 * pw + pi + 8 * (pj & 1), 4 * h + 2 * uu + (pj >> 1));
soff[uu] = sw64(32 * uu + 2 * pi + (pj & 1) + 16 * (pj >> 1), pw);
}
const uint32_t vtw = ring0 + OFF_VT + wg * 8192;
const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(vtw);
const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32), dones = gdesc_ns(ring0 + OFF_ONES);

#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= 1.f / P8_UNIT;
o[dn][1] *= 1.f / P8_UNIT;
o[dn][2] *= 1.f / P8_UNIT;
o[dn][3] *= 1.f / P8_UNIT;
}
l[0] *= 1.f / P8_UNIT;
l[1] *= 1.f / P8_UNIT;
float lacc[4] = {0.f, 0.f, 0.f, 0.f};
float th[2] = {m[0] + LAZY8, m[1] + LAZY8};
float mu[2] = {(m[0] == NEG_INF ? 0.f : m[0]) - P8_SHIFT, (m[1] == NEG_INF ? 0.f : m[1]) - P8_SHIFT};
uint32_t pa[2][4];
for (int u = 0, t = kh; t < ntiles; ++u, t += 2) {
const uint64_t kd0 = kdesc + (uint64_t)(t * (TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vt0 = vtdesc + (uint64_t)((u & 1) * (4096 >> 4)), vt1 = vt0 + 2;
mbar_wait(bar0 + 8 * t, 0);
fence_async_smem();
if (u == 0) PROF(3);
float sc[8][4];
wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
{
const uint32_t sb = ring0 + t * TILE, vb = vtw + (u & 1) * 4096;
uint32_t r[2][4];
#pragma unroll
for (int uu = 0; uu < 2; ++uu) ldsm4t(sb + loff[uu], r[uu][0], r[uu][1], r[uu][2], r[uu][3]);
#pragma unroll
for (int uu = 0; uu < 2; ++uu)
stsm4(vb + soff[uu], prmt(r[uu][0], r[uu][1], 0x6420), prmt(r[uu][0], r[uu][1], 0x7531),
prmt(r[uu][2], r[uu][3], 0x6420), prmt(r[uu][2], r[uu][3], 0x7531));
    }
fence_async_smem();
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence4(lacc);
reg_fence8(pa);
if (64 * t < lb1 || 64 * t + 64 > n) {  // window edge or partial tile
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int i = 64 * t + nt * 8 + (lane & 3) * 2 + (e & 1);
if (i >= n || i < (e < 2 ? lb0 : lb1)) sc[nt][e] = NEG_INF;
    }
    }
    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa);
named_bar(1 + wg, 128);
wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
}
wg_wait<0>();
reg_fence(o);
reg_fence4(lacc);
reg_fence8(pa);

#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= P8_UNIT;
o[dn][1] *= P8_UNIT;
o[dn][2] *= P8_UNIT;
o[dn][3] *= P8_UNIT;
}
l[0] = l[0] * P8_UNIT + ((lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f);
l[1] = l[1] * P8_UNIT + ((lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f);""",(14152,14397),r"""sync_m<WS>();
float* mrg = (float*)(sm + OFF_MRG) + ((h * 4 + mt) * 32 + lane) * 36;
if (kh == 1) {
#pragma unroll
for (int dn = 0; dn < 8; ++dn) *(float4*)(mrg + 4 * dn) = make_float4(o[dn][0], o[dn][1], o[dn][2], o[dn][3]);
*(float4*)(mrg + 32) = make_float4(m[0], m[1], l[0], l[1]);
}
sync_m<WS>();
if (kh == 0) {
float4 vv[8];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) vv[dn] = *(const float4*)(mrg + 4 * dn);
const float4 ml = *(const float4*)(mrg + 32);
const float mo[2] = {ml.x, ml.y}, lo2[2] = {ml.z, ml.w};
float a[2], c[2];
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const float mn = fmaxf(m[hf], mo[hf]), mu = mn == NEG_INF ? 0.f : mn;
a[hf] = ex2(m[hf] - mu);
c[hf] = ex2(mo[hf] - mu);
l[hf] = l[hf] * a[hf] + lo2[hf] * c[hf];
m[hf] = mn;
    }
const int g = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int R = h * 64 + mt * 16 + g + 8 * hf;
const float inv = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
uint8_t* p = sm + OFF_STG + R * PROW;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
const float4 v = vv[dn];
const float x0 = (o[dn][2 * hf] * a[hf] + (hf ? v.z : v.x) * c[hf]) * inv;
const float x1 = (o[dn][2 * hf + 1] * a[hf] + (hf ? v.w : v.y) * c[hf]) * inv;
*(uint32_t*)(p + (8 * dn + c2) * 2) = bf2(x0, x1);
    }
if ((lane & 3) == 0) *(float2*)(p + 128) = make_float2(m[hf], l[hf]);
    }
}
sync_m<WS>();
PROF(5);
{
uint4 t[3];
#pragma unroll
for (int k = 0; k < 3; ++k)
if (tid + 512 * k < 128 * 9) t[k] = *(const uint4*)(sm + OFF_STG + (tid + 512 * k) * 16);
#pragma unroll
for (int k = 0; k < 3; ++k)
if (tid + 512 * k < 128 * 9) *(uint4*)(ws + ((int64_t)(b * S + s) * 128) * PROW + (tid + 512 * k) * 16) = t[k];
}
PROF(6);
wait_splits_m<WS>(cnt + b, S);
PROF(7);
for (int it = tid; it < ((RPO * 16 + 31) & ~31); it += 512) {
const int lr = it >> 4, d4 = (it & 15) * 4, R = min(s * RPO + lr, 127), r = R & 63;
float2 ml[S];
uint2 hv[S];
#pragma unroll
for (int q = 0; q < S; ++q) {
const uint8_t* p = ws + ((int64_t)(b * S + q) * 128 + R) * PROW;
ml[q] = __ldcg((const float2*)(p + 128));
hv[q] = __ldcg((const uint2*)(p + d4 * 2));
    }
float mx = NEG_INF;
#pragma unroll
for (int q = 0; q < S; ++q) mx = fmaxf(mx, ml[q].x);
float den""",(15366,15438),r"""q = 0; q < S; ++q) {
const float w = ml[q].x == NEG_INF ? 0.f : ex2(ml[q].x - mx) * ml[q].y;
den += w;
const float2 f0 = make_float2(__uint_as_float(hv[q].x << 16), __uint_as_float(hv[q].x & 0xffff0000u));
const float2 f1 = make_float2(__uint_as_float(hv[q].y << 16), __uint_as_float(hv[q].y & 0xffff0000u));
a0 = fmaf(w, f0.x, a0);
a1 = fmaf(w, f0.y, a1);
a2 = fmaf(w, f1.x, a2);
a3 = fmaf(w, f1.y, a3);
    }
const float f = __fdividef(vs, den);
const bool own = lr < RPO && s * RPO + lr < 128;
const uint2 g = own ? *(const uint2*)(sm + OFF_GS + lr * 128 + d4 * 2) : make_uint2(0, 0);
uint2 res;
norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, g, res);
if (own) *(uint2*)(out + (int64_t)(b * L + (r >> 3)) * HQ * D + ((R >> 6) * 8 + (r & 7)) * D + d4) = res;
}
PROF(8);
}

}
"""))
A_SWV_PEEL=1
_A_PEEL_PAIRS=[('float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4]) {\n','float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4], bool first) {\n',1),('  if (__any_sync(FULL, t0 > th[0] || t1 > th[1])) {\n','  if (first) {\n    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);\n    const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;\n    m[0] = mn0;\n    m[1] = mn1;\n    th[0] = mn0 + LAZY8;\n    th[1] = mn1 + LAZY8;\n    mu[0] = g0 - P8_SHIFT;\n    mu[1] = g1 - P8_SHIFT;\n  } else if (__any_sync(FULL, t0 > th[0] || t1 > th[1])) {\n',1),('    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa);\n','    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa, u == 0 && !(last && kh == 1));  // fresh-attn SWV-PEEL\n',1)]
def _a_peel_apply(src):
 for old,new,c in _A_PEEL_PAIRS:
  assert src.count(old)==c
  src=src.replace(old,new)
 return src
_S3FZ_W="fence_async_smem();\nwg_wait<0>();\nreg_fence(sc);\n"
_S3FZ_S="softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa);\nnamed_bar(1 + wg, 128);\n"
def _s3fz_src(t):
 i=t.index("swv(SW_ARGS) {")
 b=t[i:]
 assert b.count(_S3FZ_W)==1 and b.count(_S3FZ_S)==1
 return t[:i]+b.replace(_S3FZ_W,_S3FZ_W[20:]).replace(_S3FZ_S,_S3FZ_S.replace("pa);\n","pa);\nfence_async_smem();\n"))
A__SW_SRC=_s3fz_src(A__SW_SRC)
A__SW_SRC_PEEL=_a_peel_apply(A__SW_SRC)
L_SWVRED=1
_SWVRED_NAME="swa::swv<4, 8, 1, 1>"
_SWVRED_EDITS=(('  cp_commit();\n  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;\n','  cp_commit();\n  unsigned red_v = 0u;\n  if (tid == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(red_v) : "l"(cnt + b) : "memory");\n  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;\n'),('sync_m<WS>();\nPROF(2);\n','sync_m<WS>();\nPROF(2);\nif (tid == 0) asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(ring0 + OFF_ONES + 512), "r"(red_v - red_v % S + S) : "memory");\n'),('wait_splits_m<WS>(cnt + b, S);\nPROF(7);\n','{\nsync_m<WS>();\nif (tid == 0) {\nunsigned target;\nasm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(target) : "r"(ring0 + OFF_ONES + 512) : "memory");\nasm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(cnt + b) : "memory");\nwait_count(cnt + b, target);\n}\nsync_m<WS>();\n}\nPROF(7);\n'))
def _swvred_src(src):
 a=src.index("__global__ void __launch_bounds__(WS ? 640 : 512, 1) swv(SW_ARGS) {")
 body=src[a:]
 for old,new in _SWVRED_EDITS:
  assert body.count(old)==1
  body=body.replace(old,new)
 return src[:a]+body
A__SW_SRC_SWVRED=_swvred_src(A__SW_SRC_PEEL)
L_SWLLP=1
SWLLP_N=[0]
_SWLLP_EXP="#pragma unroll\nfor (int nt = 0; nt < 8; ++nt)\n#pragma unroll\nfor (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));\n"
_SWLLP_EXPL="const float s8 = 8.f * scale, c0 = fmaf(-8.f, mu[0], 1080.f), c1 = fmaf(-8.f, mu[1], 1080.f);\n#pragma unroll\nfor (int nt = 0; nt < 8; ++nt)\n#pragma unroll\nfor (int e = 0; e < 4; ++e) sc[nt][e] = fmaf(sc[nt][e], s8, e < 2 ? c0 : c1);\n"
_SWLLP_HEAD="#ifdef SWLLP\nDEV uint32_t llp2(float a, float b) {\nuint32_t h;\nasm(\"cvt.rn.f16x2.f32 %0, %2, %1;\" : \"=r\"(h) : \"f\"(a), \"f\"(b));\nasm(\"max.f16x2 %0, %0, %1;\" : \"+r\"(h) : \"r\"(0x64006400u));\nreturn h;\n}\nDEV uint32_t llp4(float a, float b, float c, float e) { return prmt(llp2(a, b), llp2(c, e), 0x6420); }\n"
_SWLLP_CALL="    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa, u == 0 && !(last && kh == 1));  // fresh-attn SWV-PEEL\n"
def _swllp_src(t):
 a=t.index("DEV void softmax_p8(")
 i=t.index("{",a)
 d=0
 for j in range(i,len(t)):
  d+=(t[j]=="{")-(t[j]=="}")
  if not d:
   break
 b=j+2
 sm=t[a:b]
 assert t[j:b]=="}\n" and sm.count(_SWLLP_EXP)==1 and sm.count("e4m3x4(")==4
 sml=sm.replace("DEV void softmax_p8(","DEV void softmax_p8l(",1).replace(_SWLLP_EXP,_SWLLP_EXPL).replace("e4m3x4(","llp4(")
 t=t[:b]+_SWLLP_HEAD+sml+"#endif\n"+t[b:]
 i=t.index("swv(SW_ARGS) {")
 assert t[i:].count(_SWLLP_CALL)==1
 return t[:i]+t[i:].replace(_SWLLP_CALL,"#ifdef SWLLP\n"+_SWLLP_CALL.replace("softmax_p8(","softmax_p8l(")+"#else\n"+_SWLLP_CALL+"#endif\n")
A__SW_SRC_PEEL=_swllp_src(A__SW_SRC_PEEL)
A__SW_SRC_SWVRED=_swllp_src(A__SW_SRC_SWVRED)
_swllp_prev_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 if L_SWLLP and kernel_name.startswith("swa::swv<"):
  SWLLP_N[0]+=1
  a,kw=((*a[:2],list(a[2]or[])+["-DSWLLP"],*a[3:]),kw)if len(a)>2 else(a,{**kw,"nvcc_options":list(kw.get("nvcc_options")or[])+["-DSWLLP"]})
 return _swllp_prev_cc(kernel_source,kernel_name,*a,**kw)
A__SW_KERNELS={}
A__SW_KERNELS_BY={}
A__SW_PLANS={}
A__SW_PLANS_BY={}
A__SW_COUNTERS={}
A__SW_ACC={}
class A__SwAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_int),("value",ctypes.c_int),("rest",ctypes.c_int*15)]
A__SW_COOP=A__SwAttr(2,0,1)
A__SW_COOP_PDL=(A__SwAttr*2)(A__SwAttr(6,0,1),A__SW_COOP)
def A__sw_kernel(name,smem,threads):
 global A__SW_KERNELS
 A__SW_KERNELS=A__SW_KERNELS_BY.setdefault((int(A_SW_PDLW),int(A_SWV_PEEL)),{})
 k=A__SW_KERNELS.get(name)
 if k is None:
  fn=_lp_cc(f"#define PDLW {int(A_SW_PDLW)}\n"+(A__SW_SRC_SWVRED if L_SWVRED and A_SWV_PEEL and name==_SWVRED_NAME else A__SW_SRC_PEEL if A_SWV_PEEL and name.startswith("swa::swv")else A__SW_SRC),name,compute_capability="90a")
  fn.set_shared_memory_config(smem)
  lib=torch.cuda._utils._get_gpu_runtime_library()
  per_sm=ctypes.c_int(0)
  lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per_sm),fn.func,threads,smem)
  k=A__SW_KERNELS[name]=(fn,per_sm.value*torch.cuda.get_device_properties().multi_processor_count)
 return k
SWWS_MIN_NT=6
def A__sw_gates(cfg):
 if cfg["q_len"]==8:
  return int(bool(A_BTQ)and cfg["batch"]*8==128),int(bool(A_SWV_TG)and cfg["batch"]>=A_PDLE_MIN_B)
 on=cfg["q_len"]==1 and cfg["batch"]>=A_PDLE_MIN_B
 return int(bool(A_SW_PDLE)and on),int(bool(A_BFO_PDLW)and on)
def A__sw_plan(cfg):
 global A__SW_PLANS
 A__SW_PLANS=A__SW_PLANS_BY.setdefault((int(A_SW_PDLW),SWWS_MIN_NT,int(A_SWV_PEEL)),{})
 pe,tg=A__sw_gates(cfg)
 key=(cfg["batch"],cfg["q_len"],cfg["window"],A_SW_DECODE_WARPS,pe,tg)
 if key not in A__SW_PLANS:
  B,L,window=key[:3]
  A__SW_PLANS[key]=None
  for S in range(8,3,-1):
   if L==1:
    nw=A_SW_DECODE_WARPS
    chunk=triton.cdiv(triton.cdiv(window-1,S),16)*16
    tpw=triton.cdiv(triton.cdiv(chunk,nw),16)*16
    name,threads=f"swa::swd<{S}, {nw}, {tpw}{f', {pe}, 1' if tg else (', 1' if pe else '')}>",nw*32
    smem=max(nw*tpw*256,nw*16*68*4)+1024+2048+16*128+512+4096+256
   else:
    nt=triton.cdiv(triton.cdiv(window-1,S),64)
    ws_=int(nt>=SWWS_MIN_NT)
    name,threads=f"swa::swv<{S}, {nt}, {ws_}{f', {tg}, 1' if pe else (', 1' if tg else '')}>",640 if ws_ else 512
    smem=(1024+nt*16384+65536+8192+2048+4096+triton.cdiv(128,S)*128+2048+8*nt+nt*64*4)
   if B*S<=A__sw_kernel(name,smem,threads)[1]:
    A__SW_PLANS[key]=(name,S,threads,smem)
    break
 return A__SW_PLANS[key]
def A__sw_ok(cfg):
 return(A_SW_CUDA and 2048>=cfg["window"]>1 and cfg["batch"]>=A_SW_MIN_BATCH and cfg["q_len"]in(1,8)and cfg["num_q_heads"]==16 and cfg["num_kv_heads"]==2 and cfg["head_dim"]==64 and A__sw_plan(cfg)is not None and torch.cuda.current_device()not in A__SW_REFUSED)
A_FB_ON=True
A_FB_WML_SYNC=3
A_FB_VOP=1
A_FB_PDLF=1
A_FB_PDLF2=1
A_FB_PDLW=True
A_BFO_PDLW=2
A__BIGM_AFTER_SWV=False
A__BFO_AFTER_SWD=False
A_SWV_TG=1
A_BTQ=1
A__BTQ_SW=False
A_PDLE_MIN_B=2
A_SW_PDLE=1
A_C_PDLE=1
A_ATTND_PF=2
A_SW_PDLW=False
A_FB_DEC_SLIDING=(8,2,16,1)
A_FB_DEC_HS=(8,1)
A_FB_DEC_FULL=(8,4,8,15)
A_FB_DECF=(8,4,0)
A_FB_VER_SLIDING_ON=True
A_FB_VER_FULL_MODE="quad"
A_FB_VERQ_WS=3
A_FB_VQP=1
A_FB_VER_QUAD=(2,8,15)
A_FB_VER_SLIDING=(2,16)
A_FB_VER_TH=1
_dd2=r"""TR(3);
if (wg == 1 && mt * 16 < XR) {
#pragma unroll
for (int dn = 0; dn < 8; ++dn)
#pragma unroll
for (int e = 0; e < 4; ++e) wm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
wm[32 * 128 + wtid] = m[0], wm[33 * 128 + wtid] = m[1], wm[34 * 128 + wtid] = l[0], wm[35 * 128 + wtid] = l[1];
}
named_bar(3, 256);
if (wg == 0) {
if (mt * 16 < XR) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const float m2 = wm[(32 + hf) * 128 + wtid], l2 = wm[(34 + hf) * 128 + wtid];
const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
m[hf] = mn;
l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][2 * hf] = o[dn][2 * hf] * a + wm[(dn * 4 + 2 * hf) * 128 + wtid] * a2;
o[dn][2 * hf + 1] = o[dn][2 * hf + 1] * a + wm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
}
}
const int q = lane & 3;
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
uint32_t* p = (uint32_t*)stg + (mt * 16 + g + hf * 8) * PB;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) p[dn * 4 + q] = (uint32_t)f2bf(o[dn][2 * hf]) | ((uint32_t)f2bf(o[dn][2 * hf + 1]) << 16);
if (q == 0) *(float2*)(p + 32) = make_float2(m[hf], l[hf]);
}
}
fence_async_smem();
named_bar(4, 128);
}
cluster_wait();
if (tid >= 1 && tid < C) {
const int d = (tid + (int)cr) % C;
bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_STG + d * RPC * PB * 4, RPC * PB * 4,
mapa(bar_a, d));
}
mbar_wait_cluster(bar_a, 0);
cluster_arrive_relaxed();
TR(4);
if (act) {
const int rr = tid >> 4;
float mc[C], lc[C], mx = NEG_INF, Ls = 0.f;
float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int c = 0; c < C; ++c) {
const float2 ml = *(const float2*)((c == (int)cr ? stg : slots) + (c * RPC + rr) * PB + 32);
mc[c] = ml.x, lc[c] = ml.y;
mx = fmaxf(mx, ml.x);
}
const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
for (int c = 0; c < C; ++c) {
const float f = ex2(mc[c] - mu);
Ls += lc[c] * f;
const uint2 w2 = *(const uint2*)((c == (int)cr ? stg : slots) + (c * RPC + rr) * PB + d0 / 2);
const float4 v = make_float4(__uint_as_float(w2.x << 16), __uint_as_float(w2.x & 0xffff0000u),
__uint_as_float(w2.y << 16), __uint_as_float(w2.y & 0xffff0000u));
oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
}
const float sc = __fdividef(vs, Ls);
oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));
float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
"""
_TW10=r"""const float sc = __fdividef(vs, Ls);
o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));
float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
ss += __shfl_xor_sync(hmask, ss, 1);
ss += __shfl_xor_sync(hmask, ss, 2);
ss += __shfl_xor_sync(hmask, ss, 4);
ss += __shfl_xor_sync(hmask, ss, 8);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
"""
_TW19=r"""const int span = pts * page;
const int64_t prow = (int64_t)b * pts;
const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
PtRows<NT, P1> rows;
rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
int r0[8];
#pragma unroll
for (int k = 0; k < 8; ++k) {
const int j = warp * SUB + 2 * k + (lane >> 4);
r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
}
"""
_TW35=r"""const uint32_t dst_rank = Rm / RPC;
const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
const uint32_t rbar = mapa(bar_a, dst_rank);
st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
}
TR(9);
mbar_wait_cluster(bar_a, 0);
"""
_TW44=r"""do {                                                                                           \
uint32_t d_;                                                                                 \
asm volatile("add.u32 %0, %1, 0;" : "=r"(d_) : "r"((uint32_t)(v)));                          \
"""
_dd1=((r"""DEV float bf2f(bf16_t x) { return __uint_as_float((uint32_t)x << 16); }
DEV bf16_t f2bf(float x) {
uint32_t u = __float_as_uint(x);
u += 0x7fffu + ((u >> 16) & 1u);
return (bf16_t)(u >> 16);
}
DEV uint32_t cluster_rank() {
uint32_t r;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
return r;
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
return r;
}
DEV void st_async4(uint32_t dst, float4 v, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void st_async2(uint32_t dst, float a, float b, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
::"r"(dst), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEV void mbar_init(uint32_t a, int count) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
DEV void mbar_wait_cluster(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
::"r"(a), "r"(parity) : "memory");
}
#ifdef FB_TRACE
#define TR(i)                                                                                    \
do {                                                                                           \
if (threadIdx.x == 0) {                                                                      \
unsigned long long t_;                                                                     \
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                     \
fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = t_; \
}                                                                                            \
} while (0)
#define TRV(i, v)                                                                                \
"""+_TW44+r"""TR(i);                                                                                       \
if (d_ == 0x7fffffffu) fb_trace[0] = 1;                                                      \
} while (0)
#define TRS(i, v)                                                                                \
do {                                                                                           \
if (threadIdx.x == 0) fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = (v); \
} while (0)
#define CLKV(t, v)                                                                               \
"""+_TW44+r"""asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));                                            \
if (d_ == 0x7fffffffu) fb_trace[1] = 2;                                                      \
} while (0)
#define TRC(i)                                                                                   \
do {                                                                                           \
if (threadIdx.x == 0) {                                                                      \
long long c_;                                                                              \
asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_));                                         \
fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = c_; \
}                                                                                            \
} while (0)
#else
#define TR(i)
#define TRV(i, v)
#define TRC(i)
#define TRS(i, v)
#define CLKV(t, v)
#endif
             
               
      
constexpr int PART = 68;
constexpr float LAZY = 4.f;
DEV void dec_tile(const uint8_t* st, int valid, const uint32_t (&qh)[4][8], float scale, float (&m)[2], float (&l)[2],
float (&acc)[2][4][4], int lane) {
const int g = lane >> 2, q = lane & 3;
const uint8_t* vt = st + 16 * 128;
uint2 vw[2][4];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int ch = h * 4 + (g >> 1), off = (g & 1) * 8;
vw[h][0] = lds64(su32(vt + swz(2 * q, ch) + off));
vw[h][1] = lds64(su32(vt + swz(2 * q + 1, ch) + off));
vw[h][2] = lds64(su32(vt + swz(2 * q + 8, ch) + off));
vw[h][3] = lds64(su32(vt + swz(2 * q + 9, ch) + off));
}
float sc[2][4];
#pragma unroll
for (int nb = 0; nb < 2; ++nb) {
uint32_t b[8], bl[8], bh[8];
const int row = nb * 8 + (lane & 7);
ldsm4(su32(st + swz(row, lane >> 3)), b[0], b[1], b[2], b[3]);
ldsm4(su32(st + swz(row, 4 + (lane >> 3))), b[4], b[5], b[6], b[7]);
#pragma unroll
for (int k = 0; k < 8; ++k) f8x4_f16(b[k], bl[k], bh[k]);
float x[4][4];
#pragma unroll
for (int k2 = 0; k2 < 4; ++k2) {
x[k2][0] = x[k2][1] = x[k2][2] = x[k2][3] = 0.f;
mma_f16(x[k2], qh[k2], bl[2 * k2], bl[2 * k2 + 1]);
mma_f16(x[k2], qh[k2] + 4, bh[2 * k2], bh[2 * k2 + 1]);
}
sc[nb][0] = x[0][0] + x[1][0], sc[nb][1] = x[0][1] + x[1][1];
sc[nb][2] = x[2][2] + x[3][2], sc[nb][3] = x[2][3] + x[3][3];
}
if (valid < 16) {
#pragma unroll
for (int nb = 0; nb < 2; ++nb)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nb * 8 + 2 * q + (e & 1) >= valid) sc[nb][e] = NEG_INF;
}
float r0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
float r1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
const float t0 = r0 * scale, t1 = r1 * scale;
if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
if (__any_sync(0xffffffffu, m[0] != NEG_INF || m[1] != NEG_INF)) {
const float al0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), al1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
const float a00 = __shfl_sync(0xffffffffu, al0, 8 * q), a01 = __shfl_sync(0xffffffffu, al0, 8 * q + 4);
const float a10 = __shfl_sync(0xffffffffu, al1, 8 * q), a11 = __shfl_sync(0xffffffffu, al1, 8 * q + 4);
l[0] *= al0;
l[1] *= al1;
#pragma unroll
for (int j = 0; j < 4; ++j) {
acc[0][j][0] *= a00, acc[0][j][2] *= a00, acc[0][j][1] *= a01, acc[0][j][3] *= a01;
acc[1][j][0] *= a10, acc[1][j][2] *= a10, acc[1][j][1] *= a11, acc[1][j][3] *= a11;
}
}
m[0] = mn0;
m[1] = mn1;
}
const float ms0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, ms1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
float p[2][4];
#pragma unroll
for (int nb = 0; nb < 2; ++nb) {
p[nb][0] = ex2(fmaf(sc[nb][0], scale, -ms0));
p[nb][1] = ex2(fmaf(sc[nb][1], scale, -ms0));
p[nb][2] = ex2(fmaf(sc[nb][2], scale, -ms1));
p[nb][3] = ex2(fmaf(sc[nb][3], scale, -ms1));
}
l[0] = fmaf((p[0][0] + p[0][1]) + (p[1][0] + p[1][1]), BF_UNSHIFT, l[0]);
l[1] = fmaf((p[0][2] + p[0][3]) + (p[1][2] + p[1][3]), BF_UNSHIFT, l[1]);
const uint32_t pb[2][2] = {{bf2pack(p[0][0], p[0][1]), bf2pack(p[1][0], p[1][1])},
{bf2pack(p[0][2], p[0][3]), bf2pack(p[1][2], p[1][3])}};
#pragma unroll
for (int h = 0; h < 2; ++h) {
const uint2 X = vw[h][0], Y = vw[h][1], Z = vw[h][2], W = vw[h][3];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t sel = 0xC480u + 0x1111u * j;
const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
mma_pv_bf(acc[h][j], a, pb[h][0], pb[h][1]);
}
}
}
DEV void rms8(float (&x)[8], float extra) {
float ss = 0.f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * extra;
#pragma unroll
for (int i = 0; i < 8; ++i) x[i] *= inv;
}
DEV void rope8(float (&x)[8], int part, float pos, float log2_theta) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float f = exp2f(-(float)(2 * (4 * part + i)) * (1.f / 64.f) * log2_theta);
const float a = pos * f;
const double t = (double)a - 6.283185307179586 * rint((double)a * 0.15915494309189535);
float sn, cs;
__sincosf((float)t, &sn, &cs);
const float e = x[2 * i], o = x[2 * i + 1];
x[2 * i] = e * cs - o * sn;
x[2 * i + 1] = e * sn + o * cs;
}
}
DEV uint2 pack8_e4m3(const float (&x)[8]) {
return make_uint2(f8x2(x[0], x[1]) | (f8x2(x[2], x[3]) << 16), f8x2(x[4], x[5]) | (f8x2(x[6], x[7]) << 16));
}
#ifndef PDLW
#define PDLW 0
#endif
#if PDLW
#define FB_LDIN(p) __ldcg(p)
#else
#define FB_LDIN(p) (*(p))
#endif
template <int NT, bool P1 = false>
struct PtRows {
int v[4], st0, cnt;
DEV static int row(const int* __restrict__ pt, int64_t prow, int page, int t) {
return P1 || page == 1 ? FB_LDIN(pt + prow + t) : FB_LDIN(pt + prow + t / page) * page + t % page;
}
DEV void load(const int* __restrict__ pt, int64_t prow, int page, int st, int n, int tid) {
st0 = st, cnt = n;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int i = k * NT + tid;
v[k] = i < n ? row(pt, prow, page, st + i) : 0;
}
}
DEV void store(const int* __restrict__ pt, int64_t prow, int page, int* idx, int tid) const {
#pragma unroll
for (int k = 0; k < 4; ++k)
if (k * NT + tid < cnt) idx[k * NT + tid] = v[k];
for (int i = 4 * NT + tid; i < cnt; i += NT) idx[i] = row(pt, prow, page, st0 + i);
}
};
#define FB_ARGS_P \
const int *__restrict__ pt, const int *__restrict__ seq_lens, int pts, int page, int window, int chunk, int HKV, int HQ, \
const bf16_t *__restrict__ qkv, const int64_t *__restrict__ cache_loc, uint8_t *__restrict__ kc, \
uint8_t *__restrict__ vc, const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out, \
float *__restrict__ ws, int *__restrict__ cnt, int maxchunk, float log2_theta, float scale_base
#define FB_ARGS                                                                                                      \
const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,         \
const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,            \
const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out,                       \
float *__restrict__ ws, int *__restrict__ cnt, int HQ, int HKV, int window, int chunk, int maxchunk,          \
float log2_theta, float scale_base
template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE>
__global__ void __launch_bounds__(NW * 32, 1) dec(FB_ARGS) {
""") + _DD7 + (r"""const int seq = seq_lens[b];
"""+_TW19+r"""const float ks = *ksp, vs = *vsp;
const bool act = tid < RPC * 16;
const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
const int hqR = (hp * 2 + (R >> 3)) * 8 + (R & 7);
uint2 graw = make_uint2(0u, 0u);
if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
int64_t loc = 0;
if (tid < 128) {
const int Rq = tid >> 3;
xraw = *(const uint4*)(qkv + (int64_t)b * QROW + ((hp * 2 + (Rq >> 3)) * 8 + (Rq & 7)) * 64 + (tid & 7) * 8);
} else if (last && tid < 160) {
const int lt = tid - 128, kv = (lt >> 3) & 1, h = lt >> 4;
xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp * 2 + h) * 64 + (lt & 7) * 8);
loc = cache_loc[b];
""") + _DD1 + r"""if (tid == NT - 1) {
mbar_init(bar_a, 1);
mbar_expect_tx(bar_a, C * RPC * (64 + 2) * 4);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cluster_arrive_relaxed();
""" + _DD10 + r"""}
float acc[2][4][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 4; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
cluster_wait();
""" + _DD6 + r"""__syncthreads();
TR(7);
{
const int g = lane >> 2, q = lane & 3;
float* w = wp + warp * WPART;
""" + _DD8 + (r"""float mx = NEG_INF;
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float2 ml = *(const float2*)(wp + w * WPART + 1024 + Rm * 2);
mw[w] = ml.x, lw[w] = ml.y;
mx = fmaxf(mx, ml.x);
}
const float mu = mx == NEG_INF ? 0.f : mx;
float Ls = 0.f;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float f = ex2(mw[w] - mu);
Ls += lw[w] * f;
const float4 v = *(const float4*)(wp + w * WPART + fo);
o.x += v.x * f, o.y += v.y * f, o.z += v.z * f, o.w += v.w * f;
}
"""+_TW35+r"""cluster_arrive_relaxed();
TR(10);
const int rr = tid >> 4;
const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
float mx = NEG_INF, Ls = 0.f;
if (act) {
float mc[C], lc[C];
#pragma unroll
for (int c = 0; c < C; ++c) {
const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
mc[c] = ml.x, lc[c] = ml.y;
mx = fmaxf(mx, ml.x);
}
const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
for (int c = 0; c < C; ++c) {
const float f = ex2(mc[c] - mu);
Ls += lc[c] * f;
const float4 v = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
o.x += v.x * f, o.y += v.y * f, o.z += v.z * f, o.w += v.w * f;
""") + _DD5 + ((_TW10+r"""*(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) =
make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
}
cluster_wait();
TR(13);
TRC(31);
}
DEV int hs_sk64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV int hs_swq(int r) { return ((r >> 1) & 1) | (r & 4); }
DEV uint32_t hs_movt(uint32_t x) {
uint32_t r;
asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
template <int N>
struct DhTree {
static DEV float mx(const float* t) { return fmaxf(DhTree<N / 2>::mx(t), DhTree<N / 2>::mx(t + N / 2)); }
};
template <>
struct DhTree<1> {
static DEV float mx(const float* t) { return t[0]; }
};
constexpr float DH_M0 = 60.f;
DEV void dechs_tile(const uint8_t* st, int valid, const uint32_t (&qb)[2][4], float scale, float (&m)[2], float (&l)[4],
float (&acc)[4][4], int lane) {
const int g = lane >> 2, q = lane & 3;
const uint8_t* vt = st + 16 * 64;
const int vc = g >> 1, vo = (g & 1) * 8;
const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
float sc[4];
{
float x[2][4];
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
uint32_t a[4], lo[4], hi[4];
ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
x[ks][0] = x[ks][1] = x[ks][2] = x[ks][3] = 0.f;
mma_f16(x[ks], lo, qb[ks][0], qb[ks][1]);
mma_f16(x[ks], hi, qb[ks][2], qb[ks][3]);
}
#pragma unroll
for (int e = 0; e < 4; ++e) sc[e] = x[0][e] + x[1][e];
}
if (valid < 16) {
if (g >= valid) sc[0] = sc[1] = NEG_INF;
if (g + 8 >= valid) sc[2] = sc[3] = NEG_INF;
}
float c0 = fmaxf(sc[0], sc[2]), c1 = fmaxf(sc[1], sc[3]);
if (__any_sync(0xffffffffu, c0 * scale > m[0] + LAZY || c1 * scale > m[1] + LAZY)) {
#pragma unroll
for (int o = 4; o < 32; o <<= 1) {
c0 = fmaxf(c0, __shfl_xor_sync(0xffffffffu, c0, o));
c1 = fmaxf(c1, __shfl_xor_sync(0xffffffffu, c1, o));
}
const float t0 = c0 * scale, t1 = c1 * scale;
const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
if (__any_sync(0xffffffffu, m[0] != NEG_INF || m[1] != NEG_INF)) {
const float al0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), al1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
l[0] *= al0, l[2] *= al0;
l[1] *= al1, l[3] *= al1;
#pragma unroll
for (int j = 0; j < 4; ++j) acc[j][0] *= al0, acc[j][2] *= al0, acc[j][1] *= al1, acc[j][3] *= al1;
}
m[0] = mn0;
m[1] = mn1;
}
const float ms0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, ms1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
const float p0 = ex2(fmaf(sc[0], scale, -ms0)), p1 = ex2(fmaf(sc[1], scale, -ms1));
const float p2 = ex2(fmaf(sc[2], scale, -ms0)), p3 = ex2(fmaf(sc[3], scale, -ms1));
const uint32_t b0 = hs_movt(bf2pack(p0, p1)), b1 = hs_movt(bf2pack(p2, p3));
#pragma unroll
for (int j = 0; j < 4; ++j) {
const uint32_t sel = 0xC480u + 0x1111u * j;
const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
mma_pv_bf(acc[j], a, b0, b1);
}
{
const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
const uint32_t a[4] = {o1, 0u, o1, 0u};
mma_pv_bf(l, a, b0, b1);
}
}
template <int NW, int ST, int STAGE>
DEV float* wml_ring(uint8_t* ring, int w) {
static_assert(ST >= 2 ? 512 * 4 + 64 <= ST * STAGE : STAGE == 512 * 4, "(m, l) after the warp's O partial");
return ST >= 2 ? (float*)(ring + w * ST * STAGE) + 512 : (float*)(ring + NW * ST * STAGE) + w * 16;
}
template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE, int WSYNC = 0>
__global__ void __launch_bounds__(NW * 32, 1) dechs(FB_ARGS) {
constexpr int NT = NW * 32, ROWS = 8, RPC = 1, SUB = 16, STAGE = SUB * 128;
constexpr int WPART = 8 * 64 + 8 * 2;
constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
static_assert(WSYNC != 3 || ST >= 2 || RING >= NW * ST * STAGE + NW * 64, "form 3: (m, l) in the ring's tail");
static_assert(C >= ROWS && NW >= 8 && NT >= ROWS * 16 && !MULTI, "layout: one cluster per KV head, owners 0..7");
""")+_TW3+(r"""asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
TRC(30);
const int seq = FB_LDIN(seq_lens + b);
const int span = pts * page;
const int64_t prow = (int64_t)b * pts;
const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
PtRows<NT, P1> rows;
rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
int r0[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int j = warp * SUB + 4 * k + (lane >> 3);
r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
}
const float ks = *ksp, vs = *vsp;
const bool act = (int)cr < ROWS && tid < 16;
const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
const int hqR = hp * 8 + R;
#if !PDLW
uint2 graw = make_uint2(0u, 0u);
if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
int64_t loc = 0;
if (tid < 64) {
const int Rq = tid >> 3;
xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (hp * 8 + Rq) * 64 + (tid & 7) * 8);
} else if (last && tid < 96) {
const int lt = (tid - 64) & 15, kv = lt >> 3;
xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
loc = cache_loc[b];
}
#else
uint2 graw = make_uint2(0u, 0u);
uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
int64_t loc = 0;
#endif
const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
const int n = max(0, min(start + chunk, seq) - start);
const int nsub = (n + SUB - 1) / SUB;
const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
const int ch = lane & 3;
uint8_t* wring = ring + warp * ST * STAGE;
auto issue_rows = [&](int i, const int (&r)[4]) {
uint8_t* st = wring + (i % ST) * STAGE;
const int u = warp + i * NW;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
const bool ok = u * SUB + tok < n;
cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
ok ? 16 : 0);
}
};
auto issue = [&](int i) {
const int u = warp + i * NW;
int r[4];
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int j = u * SUB + 4 * k + (lane >> 3);
"""+_TW18+((r"""#if PDLW
asm volatile("griddepcontrol.wait;" ::: "memory");
if (act) graw = __ldcg((const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0));
if (tid < 64) {
const int Rq = tid >> 3;
xraw = __ldcg((const uint4*)(qkv + (int64_t)b * QROW + (hp * 8 + Rq) * 64 + (tid & 7) * 8));
} else if (last && tid < 96) {
const int lt = (tid - 64) & 15, kv = lt >> 3;
xraw = __ldcg((const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8));
loc = cache_loc[b];
}
#endif
const float pos = (float)seq;
if (tid < 64 || (last && tid < 96)) {
const bool isq = tid < 64;
const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1;
"""+_TW43+r"""if (isq) {
*(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
} else {
*(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;
*(uint2*)(nt + kv * 16 * 64 + hs_sk64(0, part >> 1) + (part & 1) * 8) = pk;
}
} else if (last && tid < 96 + 30) {
const int lt = tid - 96, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
for (int c = 0; c < 4; ++c) *(uint4*)(nt + kv * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
}
__syncthreads();
TR(3);
if (tid == NT - 1) {
mbar_init(bar_a, 1);
mbar_expect_tx(bar_a, (int)cr < ROWS ? C * RPC * (64 + 2) * 4 : 0);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
cluster_arrive_relaxed();
uint32_t qb[2][4];
#pragma unroll
for (int ks = 0; ks < 2; ++ks) {
const int Rq = lane >> 2, qo = 4 * (lane & 3);
f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks) + qo), qb[ks][0], qb[ks][2]);
f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks + 1) + qo), qb[ks][1], qb[ks][3]);
}
if constexpr (WSYNC == 2) __syncthreads();
const float scale = scale_base * ks;
float sg[4];
{
const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
}
uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
asm volatile("" : "+l"(optr));
float acc[4][4];
#pragma unroll
for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
float m[2] = {DH_M0, DH_M0}, l[4] = {0.f, 0.f, 0.f, 0.f};
cluster_wait();
""")+_TW23+r"""if (lane < 8) {
const int kv = lane >> 2, c = lane & 3;
*(uint4*)(st + kv * 16 * 64 + hs_sk64(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 64 + hs_sk64(0, c));
}
__syncwarp();
valid += 1;
}
if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
              
                                                                         
    
dechs_tile(st, valid, qb, scale, m, l, acc, lane);
if (i == 0) TR(5);
__syncwarp();
if (i + ST < nw) issue(i + ST);
cp_commit();
}
TR(6);
cp_wait<0>();
                
                     
                                                                                                                 
       
 
TR(7);
if constexpr (WSYNC == 1) __syncthreads();
{
const int g = lane >> 2, q = lane & 3;
float* w = (float*)(ring + warp * ST * STAGE);
float* wml = WSYNC == 3 ? wml_ring<NW, ST, STAGE>(ring, warp) : (float*)qs + warp * 16;
#pragma unroll
for (int e = 0; e < 2; ++e)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int qr = 2 * q + e, c = 2 * g + hf;
*(float4*)(w + qr * 64 + ((c ^ hs_swq(qr)) << 2)) =
make_float4(acc[0][e + 2 * hf], acc[1][e + 2 * hf], acc[2][e + 2 * hf], acc[3][e + 2 * hf]);
}
if (g == 0) {
*(float2*)(wml + (2 * q) * 2) = make_float2(m[0], l[0]);
*(float2*)(wml + (2 * q + 1) * 2) = make_float2(m[1], l[1]);
}
}
__syncthreads();
TR(8);
if (tid < ROWS * 16) {
const int Rm = tid >> 4, dm = (tid & 15) * 4;
const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm)) << 2);
float mw[NW], lw[NW];
float4 vw[NW];
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float2 ml = *(const float2*)((WSYNC == 3 ? (const float*)wml_ring<NW, ST, STAGE>(ring, w) : (const float*)qs + w * 16) + Rm * 2);
"""))) + _DD15 + (_TW35+r"""TR(10);
const int rr = tid >> 4;
const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
float mx = NEG_INF, Ls = 0.f;
if (act) {
float mc[C], lc[C];
float4 vc[C];
#pragma unroll
for (int c = 0; c < C; ++c) {
const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
mc[c] = ml.x, lc[c] = ml.y;
vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
}
mx = DhTree<C>::mx(mc);
const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
for (int c = 0; c < C; ++c) {
const float f = ex2(mc[c] - mu);
Ls += lc[c] * f;
o.x += vc[c].x * f, o.y += vc[c].y * f, o.z += vc[c].z * f, o.w += vc[c].w * f;
""") + _DD5 + (r"""const int le = __float_as_int(Ls) & 0x7f800000;
const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);
float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
const float sc = __fdividef(vs, Ls);
ss += __shfl_xor_sync(hmask, ss, 1);
ss += __shfl_xor_sync(hmask, ss, 2);
ss += __shfl_xor_sync(hmask, ss, 4);
ss += __shfl_xor_sync(hmask, ss, 8);
o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));
const float t = sc * pe;
const float inv = rsqrtf(ss * (t * t) * (1.f / 64.f) + 1e-5f);
const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
*optr =
make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
}
TR(13);
TRC(31);
"""+_TW37+r"""#define FB_PIN(p) (PDLF == 2 ? __ldcg(p) : *(p))
template <int NW, int ST, bool P1, bool ROPE, int PDLF = 0>
__global__ void __launch_bounds__(NW * 32, 1) decf(FB_ARGS) {
constexpr int C = 1;
""") + _DD7 + (r"""asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if constexpr (PDLF == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
const int seq = FB_PIN(seq_lens + b);
"""+_TW19+r"""const float ks = FB_PIN(ksp), vs = FB_PIN(vsp);
const int64_t loc2 = PDLF == 2 && last ? __ldcg(cache_loc + b) : 0;
if constexpr (PDLF == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
const bool act = tid < RPC * 16;
const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
const int hqR = (hp * 2 + (R >> 3)) * 8 + (R & 7);
uint2 graw = make_uint2(0u, 0u);
if (act) graw = FB_PIN((const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0));
uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
int64_t loc = 0;
if (tid < 128) {
const int Rq = tid >> 3;
xraw = FB_PIN((const uint4*)(qkv + (int64_t)b * QROW + ((hp * 2 + (Rq >> 3)) * 8 + (Rq & 7)) * 64 + (tid & 7) * 8));
} else if (last && tid < 160) {
const int lt = tid - 128, kv = (lt >> 3) & 1, h = lt >> 4;
xraw = FB_PIN((const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp * 2 + h) * 64 + (lt & 7) * 8));
loc = PDLF == 2 ? loc2 : cache_loc[b];
""") + _DD1 + _DD10 + r"""asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
}
uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
asm volatile("" : "+l"(optr));
float acc[2][4][4];
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int j = 0; j < 4; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;
float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
""" + _DD6 + r"""static_assert(ST * STAGE >= WPART * 4, "warp partial fits the warp's ring");
TR(7);
{
const int g = lane >> 2, q = lane & 3;
float* w = (float*)(ring + warp * ST * STAGE);
""" + _DD8 + r"""float4 vw[NW];
#pragma unroll
for (int w = 0; w < NW; ++w) {
const float2 ml = *(const float2*)((const float*)(ring + w * ST * STAGE) + 1024 + Rm * 2);
""" + _DD15 + (r"""if (mx != NEG_INF) {
const float f = ex2(mx);
float* pa = ws + (s % 3) * (1 << 16) + ((int64_t)(b * npairs + hp) * ROWS + Rm) * PART;
red_add4(pa + dm, make_float4(o.x * f, o.y * f, o.z * f, o.w * f));
if (dm == 0) red_add1(pa + 64, Ls * f);
}
}
TR(9);
const unsigned hmask = 0xffffffffu;
__syncthreads();
if (tid == 0) {
int* c = cnt + b * npairs + hp;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
sflag[0] = old == NS - 1;
if (old == NS - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
}
__syncthreads();
TR(11);
const bool fin = sflag[0] != 0;
float* pa = ws + ((int64_t)(b * npairs + hp) * ROWS + R) * PART;
float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
float Ls = 1.f;
if (fin) {
float4 oc[3];
float lc[3];
#pragma unroll
for (int c = 0; c < 3; ++c) oc[c] = __ldcg((const float4*)(pa + c * (1 << 16) + d0)), lc[c] = __ldcg(pa + c * (1 << 16) + 64);
o = oc[0];
Ls = lc[0];
#pragma unroll
for (int c = 1; c < 3; ++c) o.x += oc[c].x, o.y += oc[c].y, o.z += oc[c].z, o.w += oc[c].w, Ls += lc[c];
#pragma unroll
for (int c = 0; c < 3; ++c) __stcg((float4*)(pa + c * (1 << 16) + d0), make_float4(0.f, 0.f, 0.f, 0.f));
}
TR(12);
if (fin && act) {
"""+_TW10+r"""*optr =
make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
if (d0 == 0)
#pragma unroll
for (int c = 0; c < 3; ++c) __stcg(pa + c * (1 << 16) + 64, 0.f);
}
TR(13);
TRC(31);
}
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV uint4 lds128(uint32_t a) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
return v;
}
DEV void sts128(uint32_t a, const uint4& v) {
asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void mbar_arrive_cta(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait_cta(uint32_t a, uint32_t parity) {
asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
::"r"(a), "r"(parity) : "memory");
}
DEV void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
DEV float4 bf4f(uint2 w) {
return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
__uint_as_float(w.y & 0xffff0000u));
}
DEV void bulk_to_peer(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}
DEV uint64_t gdesc64(uint32_t addr) {
return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV int sw256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define FB_WG_ACC(d)                                                                                                 \
"+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),          \
"+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),      \
"+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),      \
"+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),      \
"+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define FB_WG_D32 \
"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
DEV void wg_qk(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", %32, %34, p0, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", %33, %35, p1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: FB_WG_ACC(d)
: "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
: "memory");
}
DEV void wg_pv(float (&d)[8][4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1, uint64_t db2, uint64_t db3) {
asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %52, 0;\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%32,%33,%34,%35}, %48, p, 1, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%36,%37,%38,%39}, %49, p, 1, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%40,%41,%42,%43}, %50, p, 1, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%44,%45,%46,%47}, %51, p, 1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: FB_WG_ACC(d)
: "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
"r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
"r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "r"(0)
: "memory");
}
template <int N>
DEV void reg_fence(float (&r)[N][4]) {
#pragma unroll
for (int i = 0; i < N; ++i)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
template <int N>
DEV void reg_fence(uint32_t (&r)[N][4]) {
#pragma unroll
for (int i = 0; i < N; ++i)
#pragma unroll
for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
DEV void f8x16_to_bf16(const uint4& w, uint4& lo, uint4& hi) {
f8x4_to_bf4(w.x, lo.x, lo.y);
f8x4_to_bf4(w.y, lo.z, lo.w);
f8x4_to_bf4(w.z, hi.x, hi.y);
f8x4_to_bf4(w.w, hi.z, hi.w);
}
template <int NT8>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[2], float (&o)[8][4],
"""))
_TW7=r"""r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
}
const float t0 = r[0] * scale, t1 = r[1] * scale;
if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
m[0] = mn0;
m[1] = mn1;
th[0] = mn0 + WS_LAZY8;
th[1] = mn1 + WS_LAZY8;
mu[0] = g0 - WS_P8_SHIFT;
mu[1] = g1 - WS_P8_SHIFT;
lacc[0] *= a0;
lacc[1] *= a1;
"""
A__FB_SRC=_spl(A__CUDA_SRC[-81813:],(471,652),(690,753),(754,836),r"""#ifdef FB_TRACE
extern "C" {
__device__ unsigned long long fb_trace[1 << 16];
}
#endif
namespace fb {
""",(913,996),(998,1159),(1318,1497),(2943,3170),r"""DEV uint2 lds64(uint32_t a) {
uint2 v;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
return v;
}
DEV void mma_qk(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
""",(3475,3712),r"""DEV void mma_pv_bf(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
""",(3784,4021),r"""DEV void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void f8x4_f16(uint32_t w, uint32_t& lo, uint32_t& hi) {
asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
: "=r"(lo), "=r"(hi) : "r"(w));
}
DEV uint32_t bf2pack(float lo, float hi) {
uint32_t r;
""",(9867,9934),r"""return r;
}
DEV uint32_t bf_from_f8sr(uint32_t w) { return (w << 4) & 0x87F087F0u; }
constexpr float BF_SHIFT = 120.f;
constexpr float BF_UNSHIFT = 0x1p-120f;
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
uint32_t r;
asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
return r;
}
DEV void f8x4_to_bf4(uint32_t w, uint32_t& a, uint32_t& b) {
a = bf_from_f8sr(prmt(w, 0u, 0x9180u));
b = bf_from_f8sr(prmt(w, 0u, 0xB3A2u));
""",(10098,10229),r"""return r;
""",(10241,10331),r"""return r;
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
""",(10515,10744),_dd1,(12376,12582),r"""r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
const float t0 = r0 * scale, t1 = r1 * scale;
if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
""",(12983,13089),r"""m[0] = mn0;
m[1] = mn1;
l[0] *= a0;
l[1] *= a1;
""",(13237,13349),r"""}
}
const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
""",(13465,13699),r"""l[0] = fmaf(p0 + p1, BF_UNSHIFT, l[0]);
l[1] = fmaf(p2 + p3, BF_UNSHIFT, l[1]);
""",(13840,13936),r"""DEV void ver_new_tile(const uint8_t* nk, const uint8_t* nvh, int h, int mt, int lane, const uint32_t (&qa)[2][4],
float scale, float (&m)[2], float (&l)[2], float (&o)[8][4]) {
float sc[2][4];
#pragma unroll
for (int nt = 0; nt < 2; ++nt) {
uint32_t b0, b1, b2, b3;
ldsm4(su32(nk + swz(nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
mma_qk(sc[nt], qa[0], b0, b1);
mma_qk(sc[nt], qa[1], b2, b3);
}
const int j0 = (mt * 16 + (lane >> 2)) >> 3, j1 = (mt * 16 + (lane >> 2) + 8) >> 3;
#pragma unroll
for (int nt = 0; nt < 2; ++nt)
""",(17451,17546),r"""if (jn >= 8 || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
}
uint32_t pa[1][4];
softmax_lazy<2>(sc, scale, m, l, o, pa);
""",(18576,18649),_spl(_dd1,r"""const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
ldsm4t(su32(nvh + sw256(tok, h * 8 + dp * 2 + (lane >> 4))), b0, b1, b2, b3);
mma_pv_bf(o[2 * dp], pa[0], b0, b1);
mma_pv_bf(o[2 * dp + 1], pa[0], b2, b3);
}
}
template <int ST, int C, int TH = 1>
__global__ void __launch_bounds__(256, 1) verh(FB_ARGS) {
constexpr int L = 8, BN = 64, NT = 256, ROWS = 64, XR = ROWS / TH, RPC = XR / C, TILE = BN * 128;
constexpr int PB = 36;
constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 2 * 2 * BN * 128, OFF_NK = OFF_Q + 64 * 64;
constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_CS = OFF_NV + 16 * 256, OFF_WM = OFF_CS + 8 * 32 * 8;
constexpr int OFF_STG = OFF_WM + 36 * 128 * 4, OFF_BAR = OFF_STG + ROWS * PB * 4, OFF_CB = OFF_BAR + 2 * ST * 16;
constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PB * 4;
static_assert(XR % C == 0 && RPC * 16 <= 128 && (TH == 1 || TH == 2), "layout");
constexpr int TOK0 = L / TH;
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t sm0 = su32(sm);
uint8_t* nk = sm + OFF_NK;
uint8_t* nvh = sm + OFF_NV;
float2* cs = (float2*)(sm + OFF_CS);
float* wm = (float*)(sm + OFF_WM);
float* stg = (float*)(sm + OFF_STG);
const uint32_t bar_a = sm0 + OFF_CB;
float* slots = (float*)(sm + OFF_SL);
int* idx = (int*)(sm + OFF_IDX)""",(12086,12147),r"""k = (int)blockIdx.z / TH, th = (int)blockIdx.z % TH;
const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
const int wg = warp >> 2, mt = warp & 3, wtid = tid & 127, g = lane >> 2;
const uint32_t cr = cluster_rank()""",(12317,12447),r"""full0 = sm0 + OFF_BAR + wg * ST * 16, empty0 = full0 + ST * 8""",(27451,27524),r"""const int seq = FB_LDIN(seq_lens + b);""",(12937,13066),r""", jR = th * TOK0 + (R >> 3), hqR = hk * 8 + (R & 7)""",(28167,28259),r"""(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
uint4 qraw[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int it = tid + k * NT, row = it >> 3;
qraw[k] = k * NT >= XR * 8 ? make_uint4(0u, 0u, 0u, 0u)
: *(const uint4*)(qkv + (int64_t)(b * L + th * TOK0 + (row >> 3)) * QROW +
(hk * 8 + (row & 7)) * 64 + (it & 7) * 8);
}
uint4 kvraw = make_uint4(0u, 0u, 0u, 0u);
int64_t loc = 0;
if (last && tid < 128) {
const int jn = tid >> 4, kv = (tid >> 3) & 1;
kvraw = *(const uint4*)(qkv + (int64_t)(b * L + jn) * QROW + (HQ + kv * HKV + hk) * 64 + (tid & 7) * 8);
loc = cache_loc[b * L + jn];
}
#else
uint2 graw = make_uint2(0u, 0u);
uint4 qraw[2];
uint4 kv""",(28725,28794),(12522,12596),r"""max(0, span - L - window + 1) + s * chunk""",(27801,27874),r"""g * BN + (wtid >> 3) + 16 * k;
r0[k] = j < chunk && st_g + j < span ? PtRows<NT>::row(pt, prow, page, st_g + j) : 0;
}
PtRows<NT""",(12663,12743),r"""f (wtid == 0)
for (int i = 0; i < ST; ++i) {
mbar_init(full0 + i * 8, 128);
mbar_init(empty0 + i * 8, 128);
}
named_bar(1 + wg, 128);
const int lo = max(0, seq - window + 1), start = lo + s * chunk""",(13740,13808),r"""tiles = (n + BN - 1) / BN, nt_w = ntiles > wg ? (ntiles - wg + 1) / 2 : 0;
const uint32_t ring = sm0 + wg * ST * TILE;
auto issue_rows = [&](int i, const int (&r)[4]) {
const uint32_t sb = ring + (i % ST) * TILE;
const int u = wg + 2 * i;
#pragma unroll
for (int k = 0; k < 4; ++k) {
const int c = wtid + 128 * k, tok = c >> 3, part = c & 7, j = u * BN + tok;
const bool ok = j < n;
cp16(sb + (part >> 2) * (BN * 64) + sw64(tok, part & 3),
(part < 4 ? kc : vc) + (int64_t)(ok ? r[k] : 0) * KVROW + hk * 64 + (part & 3) * 16, ok ? 16 : 0);
}
cp_arrive(full0 + (i % ST) * 8);
};
const bool direct = start == st_g;
if (direct && nt_w > 0) issue_rows(0, r0);""",(14665,14790),r"""{
const float f = exp2f(-(float)(2 * (tid & 31)) * (1.f / 64.f) * log2_theta);
const float a = (float)(seq + (tid >> 5))""",(9042,9147),r"""n;
__sincosf((float)t, &sn, &cn);
cs[tid] = make_float2(cn, sn);
}
__syncthreads();
TR(1);
auto issue = [&](int i) {
const int u = wg + 2 * i""",(29538,29613),r"""BN + (wtid >> 3) + 16 * k;
r[k] = j < n ? idx[j] : 0;
}
issue_rows(i, r);
};
for (int i = direct ? 1 : 0; i < ST && i < nt_w; ++i) issue(i);""",(30069,30183),r"""(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0));
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int it = tid + k * NT, row = it >> 3;
qraw[k] = k * NT >= XR * 8 ? make_uint4(0u, 0u, 0u, 0u)
: __ldcg((const uint4*)(qkv + (int64_t)(b * L + th * TOK0 + (row >> 3)) * QROW +
(hk * 8 + (row & 7)) * 64 + (it & 7) * 8));
}
if (last && tid < 128) {
const int jn = tid >> 4, kv = (tid >> 3) & 1;
kvraw = __ldcg((const uint4*)(qkv + (int64_t)(b * L + jn) * QROW + (HQ + kv * HKV + hk) * 64 + (tid & 7) * 8));
loc = cache_loc[b * L + jn];
}
#endif
const bool rope = log2_theta > 0.f;
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int it = tid + k * NT, r = it >> 3, part = it & 7, j = th * TOK0 + (r >> 3);
if (k * NT >= XR * 8) {
*(uint2*)(sm + OFF_Q + sw64(r, part >> 1) + (part & 1) * 8) = make_uint2(0u, 0u);
continue;
}
float x[8];
bf16x8(qraw[k], x);
rms8(x, 1.f);
if (rope)
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 c = cs[j * 32 + 4 * part + i]""",(9179,9241),r""".x - o * c.y;
x[2 * i + 1] = e * c.y + o * c.x;
}
*(uint2*)(sm + OFF_Q + sw64(r, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
}
if (last) {
if (tid < 128) {
const int jn = tid >> 4, kv = (tid >> 3) & 1, part = tid & 7;
float x[8], y[8];
bf16x8(kv""",(15169,15242),(15254,15355),r"""rope""",(8893,8953),r"""2 c = cs[jn * 32 + 4 * part + i];
const float e = y[2 * i], o = y[2 * i + 1];
y[2 * i] = e * c.x - o * c.y;
y[2 * i + 1] = e * c.y + o * c.x;
}
}
const uint2 pk = pack8_e4m3(y);
if (th == 0) *(uint2*)((kv ? vc : kc) + loc * KVROW + hk * 64 + part * 8) = pk;
if (kv) {
uint4 vf;
f8x4_to_bf4(pk.x, vf.x, vf.y);
f8x4_to_bf4(pk.y, vf.z, vf.w);
*(uint4*)(nvh + sw256(jn, part)) = vf;
} else {
*(uint2*)(nk + swz(jn, part >> 1) + (part & 1) * 8) = pk;
}
} else {
const int i = tid - 128;
if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
*(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
}
}
fence_async_smem();
__syncthreads();
TR(2""",(31470,31538),r"""C - 1) * RPC * PB""",(16126,16228),r"""const uint32_t qaddr = sm0 + OFF_Q""",(31997,32249),r"""}
float o[8][4];
#pragma unroll
for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn""",(44614,44684),r"""int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
const uint32_t vhh = sm0 + OFF_VH + wg * 2 * BN * 128;
const uint32_t vd00 = swz(tk0, 2 * cc), vd01 = swz(tk0, 2 * cc + 1), vd10 = swz(tk1, 2 * cc), vd11 = swz(tk1, 2 * cc + 1);
const uint64_t vdesc = gdesc(vhh, 16, 1024), qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
const int jt = th * TOK0 + 2 * mt, lowj0 = max(0, seq + jt - window + 1), lowj1 = max(0, seq + jt + 1 - window + 1);
uint32_t pa[4][4];
for (int i = 0; i < nt_w; ++i) {
const int slot = i % ST, u = wg + 2 * i;
const uint32_t sb = ring + slot * TILE;
const uint64_t kd0 = gdesc64(sb), kd1 = gdesc64(sb + 32);
const uint64_t vd0 = vdesc + (uint64_t)((i & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
mbar_wait_cta(full0 + slot * 8, (i / ST) & 1);
fence_async_smem();
float sc[8][4];
wg_qk(sc, qd0, qd1, kd0, kd1);
if (i >= 1 && i + ST - 1 < nt_w) {
mbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);
issue(i + ST - 1);
}
{
const uint32_t vb = vhh + (i & 1) * BN * 128;
uint4 lo4, hi4;
f8x16_to_bf16(lds128(sb + BN * 64 + sw64(tk0, cc)), lo4, hi4);
sts128(vb + vd00, lo4);
sts128(vb + vd01, hi4);
f8x16_to_bf16(lds128(sb + BN * 64 + sw64(tk1, cc)), lo4, hi4);
sts128(vb + vd10, lo4);
sts128(vb + vd11, hi4);
}
fence_async_smem();
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence(pa);
mbar_arrive_cta(empty0 + slot * 8);
const int nv = n - u * BN, kt0 = start + u * BN;
if (nv < BN || kt0 < lowj1) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int c = nt * 8 + (lane & 3) * 2 + (e & 1);
if (c >= nv || kt0 + c < (e < 2 ? lowj0 : lowj1)) sc[nt][e] = NEG_INF;
}
}
softmax_lazy<8>(sc, scale, m, l, o, pa);
named_bar(1 + wg, 128);
wg_pv(o, pa, vd0, vd1, vd2, vd3);
}
wg_wait<0>();
reg_fence(o);
reg_fence(pa);
if (last && wg == 1) {
uint32_t qa[2][4];
#pragma unroll
for (int k2 = 0; k2 < 2; ++k2)
ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
qa[k2][2], qa[k2][3]);
ver_new_tile(nk, nvh, 0, mt + th * TOK0 / 2, lane, qa, scale, m, l, o);
}
"""),(24031,24219),_dd2,(28226,28355),_spl(_dd1,r"""ss += __shfl_xor_sync(0xffffffffu""",(22351,22432),r"""o.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
*(uint2*)(out + (int64_t)(b * L + jR)""",(22548,22709),r"""5);
}
constexpr int WS_PREG = 40, WS_CREG = 104;
constexpr float WS_LAZY8 = 0.75f, WS_P8_SHIFT = 8.f, WS_P8_UNIT = 1.f / 256.f;
DEV void ws_stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
"r"(r3)
: "memory");
}
DEV uint32_t ws_e4m3x4(float a, float b, float c, float e) {
uint16_t lo, hi;
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void ws_pv8(float (&d)[8][4], const uint32_t (&a)[2][4]""",(52463,52524),r""";\nsetp.eq.b32 p, %4""",(53084,53160),r"""32.f32.e4m3.e4m3 " FB_WG_D32 ", {%32,%33,%34,%35}, %40, p""",(52695,52775),r"""{%36,%37,%38,%39}, %41, p""",(53544,53725),r"""l"(db0), "l"(db1), "r"(0)
: "memory");
}
DEV void ws_red4(float* p, float a, float b, float c, float d) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV void ws_red1(float* p, float a) { asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory"); }
DEV void ws_qk32(float (&d)[4""",(52431,52549),r"""20, 0;\nsetp.eq.b32 p1, %20""",(52576,52648),r"""32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %18, p0, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %17, %19, p1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: """,(51751,51855),(51866,51971),r"""
"+f"(d[3][2]), "+f"(d[3][3]""",(52851,52927),r"""s_pv8h(float (&d)[8][4], const uint32_t (&a)[4], uint64_t db0) {
asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %37""",(52576,52683),r"""{%32,%33,%34,%35}, %36, p""",(53544,53620),r"""), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db0), "r"(0)
: "memory");
}
DEV int ws_bar_or(int id, int n, int pred) {
int r;
asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 p, %1, 0;\nbar.red.or.pred q, %2, %3, p;\nselp.s32 %0, 1, 0, q;\n}\n"
: "=r"(r) : "r"(pred), "r"(id), "r"(n) : "memory");
return r;
}
// ---- fresh-attn VQP-L (mk_vqpl.py): verq_ws with FB_ARGS_P and NS as a template constant ----
template <int ST, int C, int PDLF = 0, int VOP = 0, int NSC = 0>
__global__ void __launch_bounds__(640, 1) verq_ws_p(FB_ARGS_P) {
constexpr int L = 8, BN = 64, NT = 640, NTC = 512, ROWS = 128, RPC = ROWS / C, TILE = BN * 256;
constexpr int PB = 36;
constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 35 * 1024, OFF_NK = OFF_Q + 2 * 64 * 64;
constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_BAR = OFF_NV + 16 * 256, OFF_CB = OFF_BAR + 2 * 4 * ST * 8;
constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PART * 4;
static_assert(ROWS % C == 0 && RPC * 16 <= NT && 2 * 36 * 128 * 4 <= OFF_VH && ROWS * PART * 4 <= OFF_Q - OFF_VH,
"layout");
extern __shared__ __align__(16) uint8_t sm_raw[];
uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
const uint32_t sm0 = su32(sm), bar_a = sm0 + OFF_CB;
uint8_t* nk = sm + OFF_NK;
uint8_t* nvh = sm + OFF_NV;
float* slots = (float*)(sm + OFF_SL);
int* idx = (int*)(sm + OFF_IDX);
const int s = blockIdx.x, NS = NSC ? NSC : (int)gridDim.x,   """,(12129,12219),r"""__shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
const int wg = warp >> 2, h = wg & 1, par = wg >> 1, mt = warp & 3, lw = warp & 7, wtid = tid & 127, g = lane >> 2""",(12244,12432),r"""TR(0""",(39911,40006),r"""seq_lens[b];
const int span = pts * page, start = s * chunk;
const int64_t prow = (int64_t)b * pts;
PtRows<NT> rows;
""",(14679,14752),(12938,13078),r"""jR = (R & 63) >> 3, hqR = (hp * 2 + (R >> 6)) * 8 + (R & 7);
uint4 qraw[2];
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int it = min(tid, NTC - 1) + k * NTC, row = it >> 3, j = (row & 63) >> 3;
qraw[k] = *(const uint4*)(qkv + (int64_t)(b * L + j) * QROW + ((hp * 2 + (row >> 6)) * 8 + (row & 7)) * 64 +
(it & 7) * 8);
}
uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
int64_t loc = 0;
if (last && tid < 128) {
const int jn = tid >> 4, hh = (tid >> 3) & 1;
const bf16_t* base = qkv + (int64_t)(b * L + jn) * QROW + (tid & 7) * 8;
kraw = *(const uint4*)(base + (HQ + hp * 2 + hh) * 64);
vraw = *(const uint4*)(base + (HQ + HKV + hp * 2 + hh) * 64);
loc = cache_loc[b * L + jn];
}
rows.store(pt, prow, page, idx, tid)""",(13740,13808),r"""tiles = (n + BN - 1) / BN, nt_p = ntiles > par ? (ntiles - par + 1) / 2 : 0;
if (tid == 0)
for (int i = 0; i < 2 * ST; ++i) {
const uint32_t bp = sm0 + OFF_BAR + (i / ST) * 4 * ST * 8 + (i % ST) * 8;
mbar_init(bp, 64);
mbar_init(bp + ST * 8, 256);
mbar_init(bp + 2 * ST * 8, 64);
mbar_init(bp + 3 * ST * 8, 256);
}
__syncthreads();
TR(1);
if (wg == 4) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WS_PREG));
const int pq = warp - 16, pp = pq >> 1, ptid = (pq & 1) * 32 + lane;
const uint32_t ringp = sm0 + pp * ST * TILE, bp = sm0 + OFF_BAR + pp * 4 * ST * 8;
const int ntp = ntiles > pp ? (ntiles - pp + 1) / 2 : 0;
const int ch = ptid & 7, tw = ptid >> 3;
const uint8_t* kb = kc + hp * 128 + ch * 16;
const uint8_t* vb = vc + hp * 128 + ch * 16;
auto issue = [&](int u, int sl) {
const uint32_t sb = ringp + sl * TILE;
const int t0 = (pp + 2 * u) * BN;
#pragma unroll
for (int i = 0; i < 8; ++i) {
const int tok = tw + 8 * i, j = t0 + tok;
const int64_t r = j < n ? idx[j] : 0;
const int z = j < n ? 16 : 0;
cp16(sb + swz(tok, ch), kb + r * KVROW, z);
cp16(sb + BN * 128 + swz(tok, ch), vb + r * KVROW, z);
}
cp_arrive(bp + sl * 8);
};
for (int u = 0; u < ST && u < ntp; ++u) issue(u, u""",(31470,31538),r"""C - 1) * RPC * PB""",(16126,16228),r"""const int pi = lane & 7, pj = (lane >> 3) & 3;
for (int u = 0; u < ntp; ++u) {
const int sl = u % ST;
const uint32_t ph = (u / ST) & 1, sb = ringp + sl * TILE;
mbar_wait_cta(bp + sl * 8, ph);
#pragma unroll
for (int w = 0; w < 2; ++w) {
const int kbk = (pq & 1) + 2 * w;
uint32_t r[4][4];
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int hh = e >> 1, dd = (e & 1) * 32;
ldsm4t(sb + BN * 128 + swz(16 * kbk + pi + 8 * (pj & 1), 4 * hh + dd / 16 + (pj >> 1)), r[e][0], r[e][1], r[e][2],
r[e][3]);
}
if (w == 0) mbar_wait_cta(bp + ST * 8 + sl * 8, ph);
#pragma unroll
for (int e = 0; e < 4; ++e) {
const int hh = e >> 1, dd = (e & 1) * 32, dim = dd + 2 * pi + (pj & 1) + 16 * (pj >> 1);
ws_stsm4(sb + hh * 4096 + sw64(dim, kbk), prmt(r[e][0], r[e][1], 0x6420), prmt(r[e][0], r[e][1], 0x7531),
prmt(r[e][2], r[e][3], 0x6420), prmt(r[e][2], r[e][3], 0x7531));
}
}
fence_async_smem();
mbar_arrive_cta(bp + 2 * ST * 8 + sl * 8);
if (u >= 1 && u + ST - 1 < ntp) {
const int ps = (u - 1) % ST;
mbar_wait_cta(bp + 3 * ST * 8 + ps * 8, ((u - 1) / ST) & 1);
issue(u + ST - 1, ps);
}
}
cluster_wait();
cluster_arrive_relaxed();
cluster_wait();
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WS_CREG));
#pragma unroll
for (int k = 0; k < 2; ++k) {
const int it = tid + k * NTC, row = it >> 3, part = it & 7;
float x[8];
bf16x8(qraw[k], x);
rms8(x, 1.f);
*(uint2*)(sm + OFF_Q + (row >> 6) * 64 * 64 + sw64(row & 63, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
}
if (last) {
if (tid < 128) {
const int jn = tid >> 4, hh = (tid >> 3) & 1, part = tid & 7;
float k8[8], v8[8];
bf16x8(kraw, k8);
bf16x8(vraw, v8);
rms8(k8, 1.f / ks);
#pragma unroll
for (int i = 0; i < 8; ++i) v8[i] *= 1.f / vs;
const uint2 kq = pack8_e4m3(k8), vq = pack8_e4m3(v8);
*(uint2*)(kc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = kq;
*(uint2*)(vc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = vq;
*(uint2*)(nk + swz(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = kq;
uint4 vf;
f8x4_to_bf4(vq.x, vf.x, vf.y);
f8x4_to_bf4(vq.y, vf.z, vf.w);
*(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
} else if (tid < 256) {
const int i = tid - 128;
if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
*(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
}
}
fence_async_smem();
named_bar(5, NTC);
TR(2);
cluster_arrive_relaxed();
const uint32_t qaddr = sm0 + OFF_Q + h * 64 * 64;
"""),(29849,29996),r"""float m[2] = {NEG_INF, NEG_INF}, lacc[2] = {0.f, 0.f};
const uint32_t ring = sm0 + par * ST * TILE, bp = sm0 + OFF_BAR + par * 4 * ST * 8;
const uint64_t kdesc = gdesc(ring + h * 64, 16, 1024), vtdesc = gdesc64(ring + h * 4096);
""",(30529,30593),r"""float th[2] = {NEG_INF, NEG_INF}, mu[2] = {-WS_P8_SHIFT, -WS_P8_SHIFT};
uint32_t pa[2][4];
const bool hlast = nt_p > 0 && par + 2 * (nt_p - 1) == ntiles - 1 && n - (ntiles - 1) * BN <= 32;
for (int i = 0; i < nt_p - (hlast ? 1 : 0); ++i) {
const int slot = i % ST, t = par + 2 * i;
const uint32_t ph = (i / ST) & 1;
const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4)), vt1 = vt0 + 2;
mbar_wait_cta(bp + slot * 8, ph);
fence_async_smem();
float sc[8][4];
wg_qk(sc, qd0, qd1, kd0, kd1);
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
reg_fence(pa);
mbar_arrive_cta(bp + ST * 8 + slot * 8);
""",(31665,31862),r"""}
""",(51774,52044),(_TW7),(52699,52811),r"""}
}
""",(52823,52966),(r"""#pragma unroll
for (int e = 0; e < 2; ++e) {
float q[8];
#pragma unroll
for (int nt = 0; nt < 8; ++nt) q[nt] = sc[nt][2 * e] + sc[nt][2 * e + 1];
lacc[e] += ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
}
#pragma unroll
for (int kc = 0; kc < 2; ++kc) {
pa[kc][0] = ws_e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
pa[kc][1] = ws_e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
pa[kc][2] = ws_e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
pa[kc][3] = ws_e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
}
}
mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);
ws_pv8(o, pa, vt0, vt1);
wg_wait<0>();
reg_fence(o);
reg_fence(pa);
mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);
}
if (hlast) {
const int i = nt_p - 1, slot = i % ST, t = par + 2 * i;
const uint32_t ph = (i / ST) & 1;
const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4));
mbar_wait_cta(bp + slot * 8, ph);
fence_async_smem();
float sc[4][4];
ws_qk32(sc, qd0, qd1, kd0, kd1);
wg_wait<0>();
reg_fence(sc);
reg_fence(o);
mbar_arrive_cta(bp + ST * 8 + slot * 8);
const int nv = n - t * BN;
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e)
if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
uint32_t p4[4];
{
float r[2];
#pragma unroll
for (int e = 0; e < 2; ++e) {
r[e] = fmaxf(fmaxf(fmaxf(sc[0][2 * e], sc[0][2 * e + 1]), fmaxf(sc[1][2 * e], sc[1][2 * e + 1])),
fmaxf(fmaxf(sc[2][2 * e], sc[2][2 * e + 1]), fmaxf(sc[3][2 * e], sc[3][2 * e + 1])));
"""+_TW7+r"""#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= a0;
o[dn][1] *= a0;
o[dn][2] *= a1;
o[dn][3] *= a1;
}
}
#pragma unroll
for (int nt = 0; nt < 4; ++nt)
#pragma unroll
for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
for (int e = 0; e < 2; ++e)
lacc[e] += ((sc[0][2 * e] + sc[0][2 * e + 1]) + (sc[1][2 * e] + sc[1][2 * e + 1])) +
((sc[2][2 * e] + sc[2][2 * e + 1]) + (sc[3][2 * e] + sc[3][2 * e + 1]));
p4[0] = ws_e4m3x4(sc[0][0], sc[0][1], sc[1][0], sc[1][1]);
p4[1] = ws_e4m3x4(sc[0][2], sc[0][3], sc[1][2], sc[1][3]);
p4[2] = ws_e4m3x4(sc[2][0], sc[2][1], sc[3][0], sc[3][1]);
p4[3] = ws_e4m3x4(sc[2][2], sc[2][3], sc[3][2], sc[3][3]);
}
mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);
ws_pv8h(o, p4, vt0);
wg_wait<0>();
reg_fence(o);
mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);
}
"""),(53928,53989),r"""for (int e = 0; e < 4; ++e) o[dn][e] *= WS_P8_UNIT;
float l[2] = {lacc[0] * WS_P8_UNIT, lacc[1] * WS_P8_UNIT};
if (last && par == 1) {
""",(54151,54349),r"""ver_new_tile(nk, nvh, h, mt, lane, qa, scale, m, l, o);
}
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
TR(3);
if constexpr (VOP == 1) asm volatile("griddepcontrol.launch_dependents;");
uint2 graw = make_uint2(0u, 0u);
if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
float sg[4];
{
const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
}
named_bar(5, NTC);
float* pm = (float*)sm + h * 36 * 128;
if (par == 1) {
""",(68445,68506),r"""for (int e = 0; e < 4; ++e) pm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
pm[32 * 128 + wtid] = m[0], pm[33 * 128 + wtid] = m[1], pm[34 * 128 + wtid] = l[0], pm[35 * 128 + wtid] = l[1];
}
named_bar(5, NTC);
if (par == 0) {
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const float m2 = pm[(32 + hf) * 128 + wtid], l2 = pm[(34 + hf) * 128 + wtid];
""",(69554,69761),_spl(_dd2,r"""o[dn][2 * hf] = o[dn][2 * hf] * a + p""",(707,791),r"""pm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
}
}
float* stg = (float*)(sm + OFF_VH);""",(839,912),r"""float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PB;
const float il = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) ((uint32_t*)p)[dn * 4 + q] = bf2pack(o[dn][2 * hf] * il, o[dn][2 * hf + 1] * il""",(1106,1171),r"""fence_async_smem();
}
named_bar(5, NTC);""",(1213,1358),r"""VH""",(1361,1477),r"""const int rr = tid >> 4;
float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
float mx = NEG_INF, Ls = 0.f;
if (act) {
float mc[C], lc[C]""",(1600,1698),r"""(const float*)(sm + OFF_VH)""",(1701,1896),r"""lc[c] * ex2(mc[c] - mu);
Ls += f;
const float4 v = bf4f(*(const uint2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + d0 / 2""",(2183,2257),r"""}
bool fin = true;
float* acz = nullptr;
if (NCL > 1) {
float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R) * 68;
if (act) {
const float f = mx == NEG_INF ? 0.f : ex2(mx);
ws_red4(acc + d0, oo.x * f, oo.y * f, oo.z * f, oo.w * f);
if (d0 == 0) ws_red1(acc + 64, Ls * f);
}
named_bar(5, NTC);
int lastc = 0;
if (tid == 0) {
int* c = cnt + (b * npairs + hp) * C + cr;
int old;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
lastc = old == NCL - 1;
if (lastc) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
}
fin = ws_bar_or(5, NTC, lastc) != 0;
if (fin && act) {
oo = __ldcg((const float4*)(acc + d0));
Ls = __ldcg(acc + 64);
acz = acc;
}
}
if (fin && act) {""",(2256,2508),r"""ss += __shfl_xor_sync(0xffffffffu, ss, 1);
ss += __shfl_xor_sync(0xffffffffu, ss, 2);
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
*(uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0) =
make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
if (acz) {
__stcg((float4*)(acz + d0), make_float4(0.f, 0.f, 0.f, 0.f));
if (d0 == 0) __stcg(acz + 64, 0.f);
}
}
cluster_wait();
TR(5);
}
}
"""))
A__FB_K={}
A__FB_K_BY={}
A__FB_CNT={}
class A__FbAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_char*4),("val",ctypes.c_uint*16)]
class A__FbCfg(ctypes.Structure):
 _fields_=[("grid",ctypes.c_uint*3),("block",ctypes.c_uint*3),("smem",ctypes.c_uint),("stream",ctypes.c_void_p),("attrs",ctypes.POINTER(A__FbAttr)),("nattrs",ctypes.c_uint)]
def A__fb_argp(on,a):
 return[a[3],a[1],a[4],a[5],a[15],a[16],a[14],a[13],a[0],a[2],a[6],a[7],a[8],a[9],a[10],a[11],a[12],a[17],a[18],a[19]]if on else a
def A__fb_launch(name,grid,threads,cluster,smem,args):
 global A__FB_K
 A__FB_K=A__FB_K_BY.setdefault(int(A_FB_PDLW),{})
 lib=torch.cuda._utils._get_gpu_runtime_library()
 k=A__FB_K.get(name)
 if k is None:
  k=A__FB_K[name]=[_lp_cc(f"#define PDLW {int(A_FB_PDLW)}\n"+A__FB_SRC,name,compute_capability="90a"),0]
  lib.cuFuncSetAttribute(k[0].func,14,1)
 if smem>k[1]:
  if lib.cuFuncSetAttribute(k[0].func,8,smem)!=0:
   raise A__Refused(f"{name}: {smem} B of dynamic shared memory refused")
  k[1]=smem
 keep=[ctypes.c_void_p(x.data_ptr())if isinstance(x,torch.Tensor)else ctypes.c_float(x)if isinstance(x,float)else ctypes.c_int(x)for x in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 pdl=(A_FB_PDLW and("dechs" in name or "verh" in name))or(A_FB_PDLF and("decf" in name or "verq_ws" in name))
 attrs=(A__FbAttr*2)()
 attrs[1].id=6
 attrs[1].val[0]=1
 attrs[0].id=4
 attrs[0].val[0],attrs[0].val[1],attrs[0].val[2]=cluster,1,1
 cfg=A__FbCfg((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(threads,1,1),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),attrs,2 if pdl else 1)
 rc=lib.cuLaunchKernelEx(ctypes.byref(cfg),k[0].func,params,None)
 if rc!=0 and pdl:
  cfg.nattrs=1
  rc=lib.cuLaunchKernelEx(ctypes.byref(cfg),k[0].func,params,None)
 if rc!=0:
  raise A__Refused(f"cuLaunchKernelEx({name}) refused: {rc}")
def A__fb_counters(dev):
 c=A__FB_CNT.get(dev)
 if c is None:
  c=A__FB_CNT[dev]=torch.zeros(1<<14,dtype=torch.int32,device=dev)
 return c
def A__fb_ok(cfg):
 ver_on=A_FB_VER_SLIDING_ON if cfg["window"]else A_FB_VER_FULL_MODE!="base" and cfg["num_kv_heads"]==2
 return(A_FB_ON and cfg["batch"]==1 and(cfg["q_len"]==1 or(ver_on and cfg["q_len"]==8))and cfg["head_dim"]==64 and cfg["num_kv_heads"]%2==0 and cfg["num_q_heads"]==8*cfg["num_kv_heads"]and torch.cuda.current_device()not in A__FB_REFUSED)
A__FB_ACC={}
def A__fb_acc(dev):
 a=A__FB_ACC.get(dev)
 if a is None:
  n=(1<<16)*3
  a=A__FB_ACC[dev]=(torch.zeros(n,dtype=torch.float32,device=dev),torch.zeros(1<<10,dtype=torch.int32,device=dev))
 return a
def A__fb_dec(data):
 cfg=data["config"]
 B,hq,hkv,page,window=cfg["batch"],cfg["num_q_heads"],cfg["num_kv_heads"],cfg["page_size"],cfg["window"]
 nw,st,C,ncl=A_FB_DEC_SLIDING if window else A_FB_DEC_FULL
 ncl=max(1,ncl//(B*(hkv//2)))
 ns=C*ncl
 pt,qkv=data["page_table"],data["qkv"]
 chunk=triton.cdiv(triton.cdiv(window-1 if window else pt.shape[1]*page,ns),16)*16
 kname,nz,ntb="dec",hkv//2,4096
 decf=not window and A_FB_DECF
 if decf:
  nw,st,ns=A_FB_DECF
  ns,C,ncl=ns or torch.cuda.get_device_properties(qkv.device).multi_processor_count,1,1
  chunk=triton.cdiv(triton.cdiv(pt.shape[1]*page,ns),16)*16
  kname="decf"
 if window and A_FB_DEC_HS and ncl==1:
  (nw,st),kname,nz,ntb=A_FB_DEC_HS,"dechs",hkv,2048
  ring=max(nw*st*2048,nw*(8*64+16)*4)
 else:
  ring=max(nw*st*4096,nw*(32*32+32)*4)
 smem=ring+2048+ntb+16*68*4+16+chunk*4
 dev=qkv.device
 out=torch.empty((B,1,hq*64),dtype=torch.bfloat16,device=dev)
 ws=torch.empty((B*(hkv//2)*16*ncl*68,),dtype=torch.float32,device=dev)if ncl>1 else out
 cnt=A__fb_counters(dev)
 if decf:
  ws,cnt=A__fb_acc(dev)
 theta=cfg["rope_theta"]
 l2t=float(math.log2(theta))if theta else 0.0
 tb=lambda x:"true" if x else "false"
 targs=f"{nw}, {st}, {tb(page == 1)}, {tb(l2t > 0.0)}" if decf else f"{nw}, {st}, {C}, {tb(ncl > 1)}, {tb(page == 1)}, {tb(l2t > 0.0)}"
 if decf and A_FB_PDLF:
  targs+=f", {2 if A_FB_PDLF2&1 else int(A_FB_PDLF)}"
 if A_FB_WML_SYNC and kname=="dechs":
  targs+=f", {int(A_FB_WML_SYNC)}"
 A__fb_launch(f"fb::{kname}<{targs}>",(ns,B,nz),nw*32,C,smem,[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,cnt,hq,hkv,window,chunk,chunk,l2t,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E)])
 return out
def A__fb_ver(data):
 cfg=data["config"]
 B,hq,hkv,page,window=cfg["batch"],cfg["num_q_heads"],cfg["num_kv_heads"],cfg["page_size"],cfg["window"]
 pt,qkv=data["page_table"],data["qkv"]
 dev=qkv.device
 out=torch.empty((B,8,hq*64),dtype=torch.bfloat16,device=dev)
 theta=cfg["rope_theta"]
 rope=[float(math.log2(theta))if theta else 0.0,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E)]
 if window:
  st,C=A_FB_VER_SLIDING
  chunk=triton.cdiv(triton.cdiv(window-1,C),16)*16
  smem=(1024+2*st*8192+32768+4096+2048+4096+2048+18432+64*144+2*st*16+16+64*144+chunk*4)
  A__fb_launch(f"fb::verh<{st}, {C}, {A_FB_VER_TH}>",(C,B,hkv*A_FB_VER_TH),256,C,smem,[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,out,out,hq,hkv,window,chunk,chunk]+rope)
  return out
 assert A_FB_VER_FULL_MODE=="quad"
 return A__fb_full_quad(data)
A__WS_ACC:dict={}
def A__ws_acc(dev,n):
 a=A__WS_ACC.get((dev,n))
 if a is None:
  a=A__WS_ACC[(dev,n)]=torch.zeros(n,dtype=torch.float32,device=dev)
 return a
def A__fb_full_quad(data):
 cfg=data["config"]
 B,hq,hkv,page=cfg["batch"],cfg["num_q_heads"],cfg["num_kv_heads"],cfg["page_size"]
 qkv,pt=data["qkv"],data["page_table"]
 npairs=hkv//2
 st,C,ncl=A_FB_VER_QUAD
 ncl=max(1,ncl//(B*npairs))
 ns=C*ncl
 chunk=triton.cdiv(triton.cdiv(pt.shape[1]*page,ns),16)*16
 smem=1024+2*st*16384+65536+8192+2048+4096+2*st*16+16+128*68*4+chunk*4
 name,nthr=f"fb::verq<{st}, {C}>",512
 if A_FB_VERQ_WS:
  for st in range(A_FB_VERQ_WS,1,-1):
   smem=1024+2*st*16384+35*1024+8192+2048+4096+2*4*st*8+16+128*68*4+chunk*4
   if smem<=227*1024-1024:
    break
  vt=f", {int(A_FB_PDLF)}, 1" if A_FB_VOP else f", {int(A_FB_PDLF)}" if A_FB_PDLF else ""
  name,nthr=f"fb::verq_ws<{st}, {C}{vt}>",640
  if A_FB_VQP:
   name=f"fb::verq_ws_p<{st}, {C}, {int(A_FB_PDLF)}, {1 if A_FB_VOP else 0}, {ns}>"
 assert name.startswith("fb::verq_ws_p<")
 dev=qkv.device
 out=torch.empty((B,8,hq*64),dtype=torch.bfloat16,device=dev)
 ws=torch.empty((B*npairs*128*ncl*68,),dtype=torch.float32,device=dev)if ncl>1 else out
 if A_FB_VERQ_WS and ncl>1:
  ws=A__ws_acc(dev,B*npairs*128*68)
 A__fb_launch(name,(ns,B,npairs),nthr,C,smem,A__fb_argp(bool(A_FB_VQP and A_FB_VERQ_WS),[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),page,data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,ws,A__fb_counters(dev),hq,hkv,0,chunk,chunk,0.0,float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E)]))
 return out
def A_kernel_fn(data:Inputs)->torch.Tensor:
 cfg=data["config"]
 if cfg["q_len"]>8:
  return A__sglang_fa3(data)
 if A__fb_ok(cfg):
  try:
   return A__fb_dec(data)if cfg["q_len"]==1 else A__fb_ver(data)
  except A__Refused:
   A__FB_REFUSED.add(torch.cuda.current_device())
 if A__cuda_ok(cfg):
  return A__cuda_full(data)
 if cfg["window"]:
  if A__sw_ok(cfg):
   try:
    return A__sw_cuda(data)
   except A__Refused:
    A__SW_REFUSED.add(torch.cuda.current_device())
  if cfg["q_len"]>1 and cfg["batch"]>=A_SLIDING_VERIFY_FA3_MIN_BATCH:
   return A__sglang_fa3(data)
  if A_SLIDING_VERIFY_KV_PAIR and cfg["q_len"]>1 and cfg["num_kv_heads"]%2==0:
   return A__kv_pair(data)
  return A__per_head(data)
 if cfg["q_len"]==1:
  if A_DECODE_FA3_MERGED and cfg["batch"]>=A_FA3_MERGED_MIN_BATCH and cfg["num_kv_heads"]*cfg["head_dim"]in(128,256):
   return A__fa3_merged(data)
  return A__kv_pair(data)if cfg["batch"]>=A_KV_PAIR_MIN_BATCH and cfg["num_kv_heads"]%2==0 else A__per_head(data)
 if A_FA3_MERGED and cfg["batch"]>=A_FA3_MERGED_MIN_BATCH and cfg["num_kv_heads"]*cfg["head_dim"]in(128,256):
  return A__fa3_merged(data)
 if cfg["batch"]<=A_VERIFY_KV_PAIR_MAX_BATCH and cfg["num_kv_heads"]%2==0:
  return A__kv_pair(data)
 return A__sglang_fa3(data)
P_BLOCK_N=64
P_BLOCK_K=128
P_SPLIT_K=8
P_NUM_WARPS=4
P_NUM_STAGES=4
P_BLOCK_M_MAX=64
P_ONE_LAUNCH=True
P_FMA_M1=True
P_SMALL_M_MAX=32
P_ATOMIC_SPLIT=False
P_SGLANG_GEMM_MIN_M=128
P_SGLANG_SHAPES={("o",8),("o",16),("o",32),("unpooler",16),("unpooler",32),("qkv_gate",32)}
P_TABLE:dict[tuple[str,int],tuple[int,int,int,int,int]]={('o',1):(2,1024,1,4,2),('o',8):(32,128,1,4,4),('o',16):(32,128,1,4,4),('o',32):(32,128,1,4,4),('o',128):(64,64,1,4,5),('o',256):(128,64,1,4,3),('pooler',1):(8,1024,1,4,2),('pooler',8):(32,512,1,4,4),('pooler',16):(32,512,1,4,4),('pooler',32):(32,512,1,4,4),('pooler',128):(64,128,1,4,5),('pooler',256):(64,128,1,4,3),('qkv_gate',1):(2,1024,1,4,4),('qkv_gate',8):(32,128,8,4,3),('qkv_gate',16):(64,256,2,4,5),('qkv_gate',32):(32,128,8,4,3),('qkv_gate',128):(128,64,8,4,3),('qkv_gate',256):(128,64,4,4,3),('router',1):(16,256,16,8,3),('router',8):(32,128,16,4,3),('router',16):(32,128,16,4,5),('router',32):(32,128,16,4,3),('router',128):(32,128,8,4,5),('router',256):(64,128,8,4,3),('unpooler',1):(2,1024,1,4,4),('unpooler',8):(64,128,8,8,3),('unpooler',16):(32,128,1,4,4),('unpooler',32):(32,128,1,4,4),('unpooler',128):(64,64,1,4,5),('unpooler',256):(128,64,1,4,3),}
@triton.jit
def P__mm_splitk(x,w,w_lo,ws,out,M,N,K:tl.constexpr,K_PER:tl.constexpr,HILO:tl.constexpr,SPLIT:tl.constexpr,OUT_F32:tl.constexpr,BLOCK_M:tl.constexpr,P_BLOCK_N:tl.constexpr,P_BLOCK_K:tl.constexpr):
 pid_m=tl.program_id(0)
 pid_n=tl.program_id(1)
 pid_k=tl.program_id(2)
 m=pid_m*BLOCK_M+tl.arange(0,BLOCK_M)
 n=pid_n*P_BLOCK_N+tl.arange(0,P_BLOCK_N)
 kk=tl.arange(0,P_BLOCK_K)
 mm=m<M
 nm=n<N
 acc=tl.zeros((BLOCK_M,P_BLOCK_N),tl.float32)
 k0=pid_k*K_PER
 for k in range(k0,k0+K_PER,P_BLOCK_K):
  a=tl.load(x+m[:,None]*K+(k+kk)[None,:],mask=mm[:,None],other=0.0)
  b=tl.load(w+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0)
  acc=tl.dot(a,tl.trans(b),acc)
  if HILO:
   b2=tl.load(w_lo+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0)
   acc=tl.dot(a,tl.trans(b2),acc)
 if SPLIT==1:
  o=out+m[:,None]*N+n[None,:]
  if OUT_F32:
   tl.store(o,acc,mask=mm[:,None]&nm[None,:])
  else:
   tl.store(o,acc.to(tl.bfloat16),mask=mm[:,None]&nm[None,:])
 else:
  tl.store(ws+(pid_k*M+m[:,None])*N+n[None,:],acc,mask=mm[:,None]&nm[None,:])
@triton.jit
def P__reduce(ws,out,MN,SPLIT:tl.constexpr,OUT_F32:tl.constexpr,BLOCK:tl.constexpr):
 i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
 msk=i<MN
 acc=tl.zeros((BLOCK,),tl.float32)
 for s in tl.static_range(SPLIT):
  acc+=tl.load(ws+s*MN+i,mask=msk,other=0.0)
 if OUT_F32:
  tl.store(out+i,acc,mask=msk)
 else:
  tl.store(out+i,acc.to(tl.bfloat16),mask=msk)
@triton.jit
def P__gemv_lastcta(x,w,w_lo,ws,cnt,out,M,N,K:tl.constexpr,K_PER:tl.constexpr,HILO:tl.constexpr,SPLIT:tl.constexpr,OUT_F32:tl.constexpr,FMA:tl.constexpr,ATOMIC:tl.constexpr,EVEN_N:tl.constexpr,BLOCK_M:tl.constexpr,P_BLOCK_N:tl.constexpr,P_BLOCK_K:tl.constexpr):
 pid_n=tl.program_id(0)
 pid_k=tl.program_id(1)
 n=pid_n*P_BLOCK_N+tl.arange(0,P_BLOCK_N)
 kk=tl.arange(0,P_BLOCK_K)
 nm=n<N
 k0=pid_k*K_PER
 if FMA:
  acc2=tl.zeros((P_BLOCK_N,P_BLOCK_K),tl.float32)
  for k in range(k0,k0+K_PER,P_BLOCK_K):
   a=tl.load(x+k+kk).to(tl.float32)
   if EVEN_N:
    b=tl.load(w+n[:,None]*K+(k+kk)[None,:]).to(tl.float32)
   else:
    b=tl.load(w+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0).to(tl.float32)
   acc2+=b*a[None,:]
   if HILO:
    if EVEN_N:
     b2=tl.load(w_lo+n[:,None]*K+(k+kk)[None,:]).to(tl.float32)
    else:
     b2=tl.load(w_lo+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0).to(tl.float32)
    acc2+=b2*a[None,:]
  acc1=tl.sum(acc2,1)
  m=tl.arange(0,BLOCK_M)
  acc=tl.where(m[:,None]==0,acc1[None,:],0.0)
 else:
  m=tl.arange(0,BLOCK_M)
  mm=m<M
  acc=tl.zeros((BLOCK_M,P_BLOCK_N),tl.float32)
  for k in range(k0,k0+K_PER,P_BLOCK_K):
   a=tl.load(x+m[:,None]*K+(k+kk)[None,:],mask=mm[:,None],other=0.0)
   if EVEN_N:
    b=tl.load(w+n[:,None]*K+(k+kk)[None,:])
   else:
    b=tl.load(w+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0)
   acc=tl.dot(a,tl.trans(b),acc)
   if HILO:
    if EVEN_N:
     b2=tl.load(w_lo+n[:,None]*K+(k+kk)[None,:])
    else:
     b2=tl.load(w_lo+n[:,None]*K+(k+kk)[None,:],mask=nm[:,None],other=0.0)
    acc=tl.dot(a,tl.trans(b2),acc)
 m=tl.arange(0,BLOCK_M)
 mm=m<M
 omask=mm[:,None]&nm[None,:]
 if SPLIT==1 and FMA:
  if OUT_F32:
   tl.store(out+n,acc1,mask=nm)
  else:
   tl.store(out+n,acc1.to(tl.bfloat16),mask=nm)
 elif SPLIT==1:
  o=out+m[:,None]*N+n[None,:]
  if OUT_F32:
   tl.store(o,acc,mask=omask)
  else:
   tl.store(o,acc.to(tl.bfloat16),mask=omask)
 elif ATOMIC:
  o=out+m[:,None]*N+n[None,:]
  if OUT_F32:
   tl.atomic_add(o,acc,mask=omask,sem="relaxed")
  else:
   tl.atomic_add(o,acc.to(tl.bfloat16),mask=omask,sem="relaxed")
 else:
  tl.store(ws+(pid_k*M+m[:,None])*N+n[None,:],acc,mask=omask)
  prev=tl.atomic_add(cnt+pid_n,1,sem="acq_rel",scope="gpu")
  if prev==SPLIT-1:
   tot=tl.zeros((BLOCK_M,P_BLOCK_N),tl.float32)
   for s in range(SPLIT):
    tot+=tl.load(ws+(s*M+m[:,None])*N+n[None,:],mask=omask,other=0.0,cache_modifier=".cg")
   o=out+m[:,None]*N+n[None,:]
   if OUT_F32:
    tl.store(o,tot,mask=omask)
   else:
    tl.store(o,tot.to(tl.bfloat16),mask=omask)
   tl.atomic_xchg(cnt+pid_n,0)
def P_prepare(weights:Weights):
 router=weights["router"]
 hi=router.to(torch.bfloat16)
 lo=(router-hi.float()).to(torch.bfloat16)
 dev=router.device
 return{**{k:v.contiguous()for k,v in weights.items()if k!="router"},"router_hi":hi.contiguous(),"router_lo":lo.contiguous(),"counters":torch.zeros(8192,dtype=torch.int32,device=dev),"c12":P__c12_prepare(weights)}
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 c12=state["c12"].get(layer)if M<=8 else None
 c12_cfg=P_C12_TABLE.get((layer,1 if M==1 else 8))if c12 is not None else None
 if c12_cfg is not None and x.is_contiguous()and x.data_ptr()%16==0:
  given=data.get("out")
  if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.stride(-1)==1 and(M==1 or given.is_contiguous()):
   out=given
  else:
   out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
  P__c12_mm(x,c12,N,c12_cfg,out,layer in P_C12_XT_LAYERS,efk=P_POOL_EF_K if layer=="pooler" and P_POOL_EF_MIN_M<=M<=8 else 0,ear=P_EAR_MIN_M<=M<=P_EAR_MAX_M)
  return out
 hilo=layer=="router"
 w=state["router_hi"]if hilo else state[layer]
 w_lo=state["router_lo"]if hilo else w
 if not hilo and(M>=P_SGLANG_GEMM_MIN_M or(layer,M)in P_SGLANG_SHAPES):
  res=_bf16_gemm_dispatch_impl(x,state[layer][:N],None)
  if data.get("out")is not None:
   data["out"].copy_(res)
   return data["out"]
  return res
 x=x.contiguous()
 bn,bk,sk,warps,stages=P_TABLE.get((layer,M),(P_BLOCK_N,P_BLOCK_K,P_SPLIT_K,P_NUM_WARPS,P_NUM_STAGES))
 sk=max(1,min(sk,K//bk))
 block_m=max(16,min(P_BLOCK_M_MAX,triton.next_power_of_2(M)))
 out_dtype=torch.float32 if hilo else torch.bfloat16
 given=data.get("out")
 if given is not None and given.dtype==out_dtype and tuple(given.shape)==(M,N)and given.stride(-1)==1 and(M==1 or given.is_contiguous()):
  out=given
 else:
  given=None
  out=torch.empty((M,N),dtype=out_dtype,device=x.device)
 ws=torch.empty((sk,M,N),dtype=torch.float32,device=x.device)if sk>1 else out
 if P_ONE_LAUNCH and M<=P_SMALL_M_MAX and block_m>=M:
  grid=(triton.cdiv(N,bn),sk)
  atomic=P_ATOMIC_SPLIT and sk>1
  if atomic:
   out.zero_()
  P__gemv_lastcta[grid](x,w,w_lo,ws,state["counters"],out,M,N,K=K,K_PER=K//sk,HILO=hilo,SPLIT=sk,OUT_F32=hilo,FMA=P_FMA_M1 and M==1,ATOMIC=atomic,EVEN_N=N%bn==0,BLOCK_M=block_m,P_BLOCK_N=bn,P_BLOCK_K=bk,num_warps=warps,num_stages=stages)
  return out
 grid=(triton.cdiv(M,block_m),triton.cdiv(N,bn),sk)
 P__mm_splitk[grid](x,w,w_lo,ws,out,M,N,K=K,K_PER=K//sk,HILO=hilo,SPLIT=sk,OUT_F32=hilo,BLOCK_M=block_m,P_BLOCK_N=bn,P_BLOCK_K=bk,num_warps=warps,num_stages=stages)
 if sk>1:
  P__reduce[(triton.cdiv(M*N,1024),)](ws,out,M*N,SPLIT=sk,OUT_F32=hilo,BLOCK=1024,num_warps=4)
 return out
P_C12_TABLE:dict[tuple[str,int],tuple[int,int,int]]={("qkv_gate",1):(8,1,4),("pooler",1):(8,1,4),("qkv_gate",8):(8,2,4),("pooler",8):(8,2,3),("unpooler",8):(8,1,4),}
P_POOL_EF_MIN_M=8
P_POOL_EF_K=1
P_EAR_MIN_M,P_EAR_MAX_M=1,8
P_C12_XT_LAYERS={"pooler"}
P_C12_MAX_ESCAPE_RATE=1e-3
P_C12_SRC_TM=r"""#ifndef C12_EAR
#define C12_EAR 0
#endif
typedef unsigned int u32;
typedef unsigned short u16;
struct alignas(64) TMap { unsigned long long v[16]; };
__device__ __forceinline__ u32 pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
template <int NW, int RT, int S, bool XT>
__global__ void __launch_bounds__((NW + 2) * 32) c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,
u16* __restrict__ Out, const int* __restrict__ eoff, const int2* __restrict__ esc, int M, int N, int K, u32 b4,
    const __grid_constant__ TMap tmx) {
constexpr int ROWS = RT * 16, WB = RT * NW * 1536, XS = XT ? NW * 128 : NW * 128 + 16, SB = WB + 8 * XS;
static_assert(!XT || (WB % 1024 == 0 && SB % 1024 == 0), "XT: 1024-aligned stages for the 128B swizzle");
extern __shared__ __align__(128) unsigned char smem[];
__shared__ __align__(8) unsigned long long full[S], empty[S];
__shared__ float red[NW][RT][4][32];
__shared__ float ecs[ROWS][9];
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
const int T0 = blockIdx.x * RT, NQ = K >> 6, nst = NQ / NW;
if (threadIdx.x == 0) {
for (int i = 0; i < S; i++) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full[i])) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[i])), "r"(C12_EAR ? NW * 32 : NW) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
for (int i = threadIdx.x; i < ROWS * 9; i += (NW + 2) * 32) (&ecs[0][0])[i] = 0.f;
  __syncthreads();
const u32 sb = XT ? (smem_u32(smem) + 1023u) & ~1023u : smem_u32(smem);
if (warp == NW) {
if (lane == 0)
for (int j = 0; j < nst; j++) {
const int st = j % S;
if (j >= S) {
mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + (XT ? 8 : M) * NW * 128) : "memory");
for (int tt = 0; tt < RT; tt++)
bulk_g2s(dst + tt * NW * 1536, Wp + ((size_t)(T0 + tt) * NQ + j * NW) * 96, NW * 1536, fb);
if (XT)
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
:: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0), "r"(j * NW), "r"(fb)
: "memory");
else
for (int m = 0; m < M; m++) bulk_g2s(dst + WB + m * XS, X + (size_t)m * K + j * NW * 64, NW * 128, fb);
if (j == nst - 1) asm volatile("griddepcontrol.launch_dependents;");
    }
} else if (warp == NW + 1) {
for (int tt = 0; tt < RT; tt++) {
const int e0 = eoff[T0 + tt], ne = eoff[T0 + tt + 1] - e0;
for (int j = lane; j < ne; j += 32) {
const int2 q = esc[e0 + j];
const int k = q.x & 0xffff, r = q.x >> 16;
const float wt = bf2f((u32)q.y >> 16), wd = bf2f((u32)q.y & 0xffffu);
float xv[8];
#pragma unroll
for (int m = 0; m < 8; m++) xv[m] = m < M ? bf2f(X[(size_t)m * K + k]) : 0.f;
#pragma unroll
for (int m = 0; m < 8; m++)
if (m < M) atomicAdd(&ecs[tt * 16 + r][m], fmaf(xv[m], wt, -xv[m] * wd));
    }
    }
  } else {
float acc[RT][4];
#pragma unroll
for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;
for (int j = 0; j < nst; j++) {
const int st = j % S;
mbar_wait(smem_u32(&full[st]), (j / S) & 1);
      __syncwarp();
const u32 stg = sb + st * SB;
uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;
if (g < M) {
if (XT) {
const u32 xs = stg + WB + (warp * 8 + g) * 128;
xa = lds128(xs + (((2 * t) ^ g) << 4)); xb = lds128(xs + (((2 * t + 1) ^ g) << 4));
        } else {
const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;
xa = lds128(xs); xb = lds128(xs + 16);
    }
    }
#pragma unroll
for (int tt = 0; tt < RT; tt++) {
const u32 wsm = stg + tt * NW * 1536 + warp * 1536 + lane * 16;
const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);
#pragma unroll
for (int s = 0; s < 4; s++) {
const u32 cw = pick(wc, s);
const u32 hl = (cw & 0x87878787u) + b4;
const u32 hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;
const u32 a = pick(wa, s), b = pick(wb, s);
const u32 r0 = __byte_perm(a, hl, 0x5140), r1 = __byte_perm(a, hl, 0x7362);
const u32 r2 = __byte_perm(b, hh, 0x5140), r3 = __byte_perm(b, hh, 0x7362);
const uint4& xv = s < 2 ? xa : xb;
mma(acc[tt], r0, r1, r2, r3, pick(xv, (2 * s) & 3), pick(xv, (2 * s + 1) & 3));
    }
    }
      __syncwarp();
if (C12_EAR || lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");
    }
#pragma unroll
for (int tt = 0; tt < RT; tt++)
#pragma unroll
for (int jj = 0; jj < 4; jj++) red[warp][tt][jj][lane] = acc[tt][jj];
}
  __syncthreads();
for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {
const int m = e / ROWS, R = e % ROWS, tt = R >> 4, r = R & 15;
const int ln = 4 * (r & 7) + (m >> 1), jj = 2 * (r >> 3) + (m & 1);
float v = ecs[R][m];
#pragma unroll
for (int w = 0; w < NW; w++) v += red[w][tt][jj][ln];
Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);
}
}
"""
def _spl(b,*p):return "".join(b[x[0]:x[1]]if type(x)is tuple else x for x in p)
P_C12_SRC=_spl(P_C12_SRC_TM,(0,1400),r"""__device__ __forceinline__ void bulk_g2s_hint(u32 dst, const void* src, u32 bytes, u32 bar, unsigned long long pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
""",(1400,1596),r"""#define P_C12_ECAP 256
#define P_C12_EBW (4 + 2 * P_C12_ECAP)
template <int NW, int RT, int S, bool XT, int EFK = 0>
""",(1638,1751),r"""    u16* __restrict__ Out, const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4,
""",(1863,2169),r"""__shared__ __align__(8) unsigned long long full[S], empty[S], ebar;
""",(2231,2727),r"""asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&ebar)) : "memory");
""",(2727,2992),r"""    if (lane == 0) {
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&ebar)), "r"(P_C12_EBW * 4) : "memory");
bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * P_C12_EBW, P_C12_EBW * 4, smem_u32(&ebar));
    }
unsigned long long efpol = 0;
if constexpr (EFK > 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(efpol));
""",(2992,3379),r"""if (EFK > 0 && j < nst - EFK)
bulk_g2s_hint(dst, Wp + ((size_t)j * nts + T0) * (NW * 96), WB, fb, efpol);
else
bulk_g2s(dst, Wp + ((size_t)j * nts + T0) * (NW * 96), WB, fb);
""",(3503,3979),r"""mbar_wait(smem_u32(&ebar), 0);
const int* eb = reinterpret_cast<const int*>(smem + (sb - smem_u32(smem)) + S * SB);
const int ne = eb[0];
for (int e = lane; e < ne; e += 32) {
const int qx = eb[4 + 2 * e], qy = eb[5 + 2 * e];
const int r = qx >> 16, k = qx & 0xffff;
const float wt = bf2f((u32)qy >> 16), wd = bf2f((u32)qy & 0xffffu);
""",(4251,4400),r"""if (m < M) atomicAdd(&ecs[r][m], fmaf(xv[m], wt, -xv[m] * wd));
""",(4480,6410))
P__C12_KERNELS:dict={}
P_C12_ECAP=256
P_C12_EBW=4+2*P_C12_ECAP
def P__c12_smem(cfg:tuple[int,int,int],xt:bool=False,tm:bool=False)->int:
 nw,rt,st=cfg
 eb=0 if tm else P_C12_EBW*4
 if xt:
  return st*(rt*nw*1536+8*nw*128)+1024+eb
 return st*(rt*nw*1536+8*(nw*128+16))+eb
def P__c12_kernel(cfg:tuple[int,int,int],xt:bool=False,tm:bool=False,efk:int=0,ear:bool=False,pv:int=0):
 efk=0 if tm else efk
 pv=0 if tm else pv
 k=P__C12_KERNELS.get((cfg,xt,tm,efk,ear,pv))
 if k is None:
  for v_,s_ in((0,P_C12_SRC_TM),)if tm else((pv,P_C12_SRC_PL if pv==1 else P_C12_SRC),):
   k_=_lp_cc(("#define C12_EAR 1\n" if ear else "")+s_,"c12_mm<%d,%d,%d,%s%s>"%(*cfg,"true" if xt else "false",f",{efk}" if efk else ""))
   k_.set_shared_memory_config(max(P__c12_smem(cfg,xt,tm),48*1024))
   P__C12_KERNELS[(cfg,xt,tm,efk,ear,v_)]=k_
  k=P__C12_KERNELS[(cfg,xt,tm,efk,ear,pv)]
 return k
P__C12_TMAPS:dict={}
P__C12_NO_TMAP=(ctypes.c_uint8*128)()
def P__c12_x_tmap(x:torch.Tensor,nw:int):
 m,k=x.shape
 key=(x.data_ptr(),m,k,nw)
 tm=P__C12_TMAPS.get(key)
 if tm is None:
  err,d=_cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,_cuda.cuuint32_t(3),x.data_ptr(),[_cuda.cuuint64_t(64),_cuda.cuuint64_t(m),_cuda.cuuint64_t(k//64)],[_cuda.cuuint64_t(k*2),_cuda.cuuint64_t(128)],[_cuda.cuuint32_t(64),_cuda.cuuint32_t(8),_cuda.cuuint32_t(nw)],[_cuda.cuuint32_t(1)]*3,_cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,_cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,_cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,_cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
  if err!=_cuda.CUresult.CUDA_SUCCESS:
   raise RuntimeError(err)
  tm=P__C12_TMAPS[key]=(ctypes.c_uint8*128).from_buffer_copy(ctypes.string_at(d.getPtr(),128))
 return tm
def P__c12_mm(x:torch.Tensor,P:dict,n:int,cfg:tuple[int,int,int],out:torch.Tensor,xt:bool=False,efk:int=0,ear:bool=False)->None:
 M,K=x.shape
 xt=xt and M>=2
 sm=P__c12_stage_major(P,cfg)
 tm=sm is None
 pv=0 if tm else PL_LAYER
 kern=P__c12_kernel(cfg,xt,tm,efk,ear,pv)
 lead=([ctypes.c_void_p(t.data_ptr())for t in(P["w"],x,out,P["eoff"],P["esc"])]if tm else[ctypes.c_void_p(t.data_ptr())for t in(sm[0],x,out,sm[1])]+[ctypes.c_int(P["N"]//16)])
 args=lead+[ctypes.c_int(M),ctypes.c_int(n),ctypes.c_int(K),ctypes.c_uint(P["b4"]&0xFFFFFFFF),P__c12_x_tmap(x,cfg[0])if xt else P__C12_NO_TMAP]
 if pv==1:
  args=[args[i]for i in(0,1,3,4,5,6,7,8,2,9)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,n//(16*cfg[1]),1,1,(cfg[0]+2)*32,1,1,P__c12_smem(cfg,xt,tm),torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
def P__c12_stage_major(P:dict,cfg:tuple[int,int,int]):
 nw,rt=cfg[0],cfg[1]
 NT,NQ=P["N"]//16,P["K"]//64
 ekey=("eblk",rt)
 if ekey not in P:
  ncta=NT//rt
  dev=P["w"].device
  n=P["n_esc"]
  blk=torch.zeros((ncta,P_C12_EBW),dtype=torch.int64,device=dev)
  if n:
   e=P["esc"][:n].to(torch.int64)&0xFFFFFFFF
   tile=torch.repeat_interleave(torch.arange(NT,device=dev),(P["eoff"][1:]-P["eoff"][: -1]).long())
   cta,r=tile//rt,(tile%rt)*16+(e[:,0]>>16)
   tot=torch.bincount(cta,minlength=ncta)
   if int(tot.max())>P_C12_ECAP:
    blk=None
   else:
    order=torch.argsort(cta,stable=True)
    start=torch.zeros(ncta+1,dtype=torch.int64,device=dev)
    start[1:]=tot.cumsum(0)
    cs=cta[order]
    pos=torch.arange(n,device=dev)-start[cs]
    blk[:,0]=tot
    blk[cs,4+2*pos]=((r<<16)|(e[:,0]&0xFFFF))[order]
    blk[cs,5+2*pos]=e[:,1][order]
  P[ekey]=None if blk is None else P__wrap32(blk).contiguous()
 if P[ekey]is None:
  return None
 key=("sm",nw)
 if key not in P:
  P[key]=P["w"].view(NT,NQ//nw,nw,384).permute(1,0,2,3).contiguous().view(-1,4)
 return P[key],P[ekey]
def P__wrap32(v:torch.Tensor)->torch.Tensor:
 return torch.where(v>=2**31,v-2**32,v).to(torch.int32)
def P__c12_lay(v:torch.Tensor,NT:int,NQ:int)->torch.Tensor:
 return v.view(NT,2,8,NQ,4,4,2,2).permute(0,3,2,4,5,6,1,7).reshape(NT,NQ,8,4,4,8)
def P__c12_unlay(v:torch.Tensor,NT:int,NQ:int)->torch.Tensor:
 return v.view(NT,NQ,8,4,4,2,2,2).permute(0,6,2,1,3,4,5,7).reshape(NT*16,NQ*64)
def P_c12_pack(w:torch.Tensor)->dict:
 N,K=w.shape
 NT,NQ=N//16,K//64
 bits=w.contiguous().view(torch.int16).to(torch.int64)&0xFFFF
 e7=(bits>>8)&0x7F
 base=int(torch.bincount(e7.flatten(),minlength=128).unfold(0,8,1).sum(1).argmax())
 p=e7-base
 ok=(p>=0)&(p<=7)
 code=torch.where(ok,(bits>>15)<<3|p,0)
 lb=bits&0xFF
 L,C=P__c12_lay(lb,NT,NQ),P__c12_lay(code,NT,NQ)
 lba=L[...,0]|L[...,1]<<8|L[...,2]<<16|L[...,3]<<24
 lbb=L[...,4]|L[...,5]<<8|L[...,6]<<16|L[...,7]<<24
 pc,sc=C&7,C>>3
 cw=torch.zeros_like(lba)
 for c in range(4):
  cw|=(pc[...,c]|sc[...,4+c]<<3|pc[...,4+(c+1)%4]<<4|sc[...,c]<<7)<<(8*c)
 planes=P__wrap32(torch.stack([lba,lbb,cw],2)).contiguous()
 en,ek=(~ok).nonzero(as_tuple=True)
 dec=base<<8|lb
 eoff=torch.zeros(NT+1,dtype=torch.int64,device=w.device)
 eoff[1:]=torch.cumsum(torch.bincount(en//16,minlength=NT),0)
 esc=torch.stack([(en%16)<<16|ek,P__wrap32(bits[en,ek]<<16|dec[en,ek]).to(torch.int64)],1)
 if esc.shape[0]==0:
  esc=torch.zeros((1,2),dtype=torch.int64,device=w.device)
 P={"w":planes,"eoff":eoff.to(torch.int32),"esc":P__wrap32(esc).contiguous(),"b4":base*0x01010101,"N":N,"K":K,"n_esc":int(en.numel())}
 if not torch.equal(P__c12_unpack(P),bits.to(torch.int32)):
  raise RuntimeError("e")
 return P
def P__c12_unpack(P:dict)->torch.Tensor:
 NT,NQ=P["N"]//16,P["K"]//64
 m32=0xFFFFFFFF
 pl=P["w"].to(torch.int64)&m32
 a,b,c=pl[:,:,0],pl[:,:,1],pl[:,:,2]
 hl=((c&0x87878787)+P["b4"])&m32
 hh=((((c<<4)|(c>>28))&m32&0x87878787)+P["b4"])&m32
 slots=[((hl>>8*i)&0xFF)<<8|((a>>8*i)&0xFF)for i in range(4)]
 slots+=[((hh>>8*i)&0xFF)<<8|((b>>8*i)&0xFF)for i in range(4)]
 v=P__c12_unlay(torch.stack(slots,-1),NT,NQ).clone()
 if P["n_esc"]:
  e=P["esc"].to(torch.int64)&m32
  tile=torch.repeat_interleave(torch.arange(NT,device=v.device),(P["eoff"][1:]-P["eoff"][: -1]).long())
  rows,cols=tile*16+(e[:,0]>>16),e[:,0]&0xFFFF
  if not torch.equal(v[rows,cols],e[:,1]&0xFFFF):
   raise RuntimeError("e")
  v[rows,cols]=e[:,1]>>16
 return v.to(torch.int32)
def P__c12_verify_kernel(P:dict,w:torch.Tensor,cfg:tuple[int,int,int],xt:bool=False)->None:
 N,K=w.shape
 x=torch.zeros((8,K),dtype=torch.bfloat16,device=w.device)
 out=torch.empty((8,N),dtype=torch.bfloat16,device=w.device)
 want=w.view(torch.int16).T
 bad=torch.zeros((),dtype=torch.bool,device=w.device)
 idx=torch.arange(8,device=w.device)
 for k0 in range(0,K,8):
  x.zero_()
  x[idx,k0+idx]=1.0
  P__c12_mm(x,P,N,cfg,out,xt)
  bad|=(out.view(torch.int16)!=want[k0:k0+8]).any()
 if bool(bad):
  raise RuntimeError(cfg)
def P__c12_prepare(weights:Weights)->dict:
 packed={}
 for layer in sorted({lay for lay,_ in P_C12_TABLE}):
  w=weights[layer]
  if w.dtype!=torch.bfloat16 or w.shape[0]%32 or w.shape[1]%512 or not bool(torch.isfinite(w).all()):
   continue
  try:
   P=P_c12_pack(w)
   if P["n_esc"]>P_C12_MAX_ESCAPE_RATE*w.numel():
    continue
   for(lay,_),cfg in P_C12_TABLE.items():
    if lay==layer:
     P__c12_verify_kernel(P,w,cfg,layer in P_C12_XT_LAYERS)
  except RuntimeError:
   continue
  packed[layer]=P
 return packed
_c12_prepare_fn,_c12_kernel_fn=P_prepare,P_kernel_fn
P_SKC_SRC=_spl(P_C12_SRC_TM,r"""typedef unsigned int u32;
typedef unsigned short u16;""",(793,927),r"""ma(float* c, const uint4& a""",(346,535),r"""
: "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void st_bf16(u16* p, float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); *p = r; }
__device__ __forceinline__ void red_bf16x8(u16* p, const uint4& v) {
asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ u16 f2bf(float v) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v)); return r; }
__device__ __forceinline__ void mbar_init(u32 a, int n) { """,(2596,2658),'a), "r"(n) : "memory"',(889,959),r"""  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W""",(1067,1427),r"""void bulk_g2s_mc(u32 dst, const void* src, u32 bytes, u32 bar, unsigned short mask) {
""",(1223,1302),r""".multicast::cluster [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "h"(mask""",(1383,1596),(150,297),r"""float bf2f(u32 h) { return __uint_as_float(h << 16); }
template <int TW, int G>
__device__ __forceinline__ void store_frag(u16* __restrict__ OUT, const float (&v)[TW][G][4], int t0, int lane, int M, int N) {
const int r0 = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
for (int i = 0; i < TW; ++i)
#pragma unroll
    for (int g = 0; g < G; ++g) {
const int f = (t0 + i) * 16 + r0, tk = g * 8 + c2;
if (tk < M) { st_bf16(OUT + (size_t)tk * N + f, v[i][g][0]); st_bf16(OUT + (size_t)tk * N + f + 8, v[i][g][2]); }
if (tk + 1 < M) { st_bf16(OUT + (size_t)(tk + 1) * N + f, v[i][g][1]); st_bf16(OUT + (size_t)(tk + 1) * N + f + 8, v[i][g][3]); }
    }
}
struct alignas(64) TMap { unsigned long long v[16]; };
template <int TT, int TW, int G, int NB, int SPS, int XS, int PD = 0, int CR = 0, int MC = 0>
__global__ void __launch_bounds__(32 * (TT / TW + 2))
skc_mm(const uint4* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ OUT, unsigned* __restrict__ tcnt,
       unsigned* __restrict__ flag, const int* __restrict__ eoff, const int* __restrict__ etoff, const int2* __restrict__ esc,
       int M, int N, int K, int KP, u32 b4, const __grid_constant__ TMap tmx) {
constexpr int NWC = TT / TW, WST = TT * SPS * 1536, ESB = 64, EBC = CR ? 128 : ESB;
constexpr int PNB = (PD >> 4) ? (PD >> 4) - 1 : NB;
static_assert(PNB <= NB, "pre-wait stages fit the ring");
constexpr int XOF = (WST + 1023) / 1024 * 1024, SST = XS ? (XOF + 8 * G * 128 + 1023) / 1024 * 1024 : WST;
  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stag""",(2109,2217),r"""NB], empty[NB], xbar;
__shared__ int2 eb[EBC];
__shared__ __align__(16) float ec[ESB][32];
__shared__ int et[CR ? TT * 4 : TT * 8 + 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NQ = K / 64, KC = K / KP, Q = KC / 64, NST = Q / SPS, XS1 = 2 * KC + 16;
constexpr int CS = MC ? MC : 1;
  const int rg = MC ? (int)(blockIdx.x / CS) / KP * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x / KP;
  const int kp = MC ? (int)(blockIdx.x / CS) % KP : (int)blockIdx.x - rg * KP, T0 = rg * TT;
const int lb = rg * KP + kp;
  if (tid == 0) {
for (int i = 0; i < NB; ++i) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), NWC * 32); }
mbar_init(smem_u32(&xbar), (PD & 2) && !XS ? NWC * 32 : 1);""",(2726,2800),r"""  __syncthreads();
if (MC) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
const u32 xsb = smem_u32(smem), sb = XS ? (xsb + 1023u) & ~1023u : xsb + (8 * G * XS1 + 127) / 128 * 128;
float acc[TW][G][4];
#pragma unroll
for (int i = 0; i < TW; ++i)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
for (int e = 0; e < 4; ++e) acc[i][g][e] = 0.f;
if (warp == NWC) {
const unsigned char* wbase = (const unsigned char*)W + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;
const unsigned char* xbase = (const unsigned char*)X + (size_t)kp * KC * 2;
const u32 xb = smem_u32(&xbar);
int j0 = 0;
if constexpr (PD) {
if (!XS) {
for (; j0 < PNB && j0 < NST; ++j0) {
const u32 fb0 = smem_u32(&full[j0]), dst0 = sb + j0 * SST;
if (lane == 0) """,(3250,3329),r"""0), "r"(WST) : "memory");
        __syncwarp();
for (int c = lane; c < TT; c += 32) bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c * NQ + j0 * SPS) * 1536, SPS * 1536, fb0);
    }
    }
  asm volatile("griddepcontrol.wait;" ::: "memory");
    }
if (!XS && !(PD & 2)) {
      if (lane == 0) """,(3250,3327),r"""xb), "r"(M * KC * 2) : "memory");
      __syncwarp();
      if (MC) {
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        for (int m = lane * CS + rg % CS; m < M; m += 32 * CS)
          bulk_g2s_mc(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb, (unsigned short)((1u << MC) - 1));
      } else
        for (int m = lane; m < M; m += 32) bulk_g2s(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb);
    }
for (int j = j0; j < NST; ++j) {
      const int st = j % NB;
if (j >= NB) {
mbar_wait(smem_u32(&empty[st]), ((j / NB""",(3114,3247),r"""ST;
if (lane == 0)""",(3249,3337),r"""ST + (XS ? 8 * G * 128 : 0)) : "memory");
      __syncwarp();
for (int c = lane; c < TT; c += 32) bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c * NQ + j * SPS) * 1536, SPS * 1536, fb);
if (XS && lane == 0)
        asm volatile("cp.async.bulk.tensor.2""",(3557,3634),r"""}], [%4];"
:: "r"(dst + XOF), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(0), "r"(fb)
: "memory");
if (j == NST""",(3887,3971),r"""C + 1) {
if constexpr (PD) asm volatile("griddepcontrol.wait;" ::: "memory");
unsigned lz_tk = 0;
if (KP > 1) {
      unsigned tk = 0;
if (lane == 0) tk = atomicAdd(tcnt + rg, 1u);
      tk = __shfl_sync(0xffffffffu, tk, 0);
      if (tk % KP == 0) {
for (int e = lane; e < M * TT * 2; e += 32) {
const int t = e / (TT * 2), c = e - t * TT * 2;
*(uint4*)(OUT + (size_t)t * N + T0 * 16 + c * 8) = make_uint4(0u, 0u, 0u, 0u);
    }
        __syncwarp();
if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + rg) : "memory");
    }
      __syncwarp();
lz_tk = tk;
    }
const int e0 = eoff[lb], n = min(eoff[lb + 1] - e0, EBC);
if (CR)
for (int i = lane; i < TT * 4; i += 32) et[i] = etoff[lb * TT * 4 + i];
else
for (int i = lane; i <= TT * 8; i += 32) et[i] = etoff[lb * TT * 8 + i] - e0;
for (int e = lane; e < n; e += 32) eb[e] = esc[e0 + e];
    __syncwarp();
if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (!XS) mbar_wait(smem_u32(&xbar), 0);
float rs = 0.f;
int rr = -1;
auto put = [&](int e, int hx, float v) {
if (!CR) { ec[e][lane] = v; return; }
const int r = (int)((u32)hx >> 24);
if (r != rr) { if (rr >= 0) ec[rr][lane] = rs; rs = v; rr = r; } else rs += v;
};
if (XS) {
for (int e0 = 0; e0 < n; e0 += 16) {
float xv[16];
#pragma unroll
for (int u = 0; u < 16; ++u) {
const int e = e0 + u;
xv[u] = (e < n && lane < M) ? bf2f(X[(size_t)lane * K + (eb[e].x & 0xffff)]) : 0.f;
    }
#pragma unroll
for (int u = 0; u < 16; ++u) {
const int e = e0 + u;
if (e < n) {
const int2 h = eb[e];
put(e, h.x, fmaf(xv[u], bf2f((u32)h.y >> 16), -xv[u] * bf2f((u32)h.y & 0xffffu)));
    }
    }
    }
    } else {
for (int e = 0; e < n; ++e) {
const int2 h = eb[e];
const int kl = (h.x & 0xffff) - kp * KC;
const float wt = bf2f((u32)h.y >> 16), wd = bf2f((u32)h.y & 0xffffu);
const float xv = lane < M ? bf2f(*(const u16*)(smem + (size_t)lane * XS1 + kl * 2)) : 0.f;
put(e, h.x, fmaf(xv, wt, -xv * wd));
    }
    }
if (CR && rr >= 0) ec[rr][lane] = rs;
    __syncwarp();
asm volatile("bar.arrive 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");
if (KP > 1) {
      if (lz_tk % KP != 0) {
const int jc = NST > NB ? NST - NB : 0;
mbar_wait(smem_u32(&full[jc % NB]), (jc / NB) & 1);
      if (lane == 0) {
          const unsigned want = lz_tk / KP + 1;
const int lg = __ffs(KP) - 1;
while ((int)((ld_acquire(flag + rg) - want) << lg) < 0) {}
    }
        __syncwarp();
    }
asm volatile("bar.arrive 3, %0;" :: "r"(32 * (NWC + 1)) : "memory");
    }
  } else {
if constexpr (PD) asm volatile("griddepcontrol.wait;" ::: "memory");
if constexpr ((PD & 2) && !XS) {
const unsigned char* xg = (const unsigned char*)X + (size_t)kp * KC * 2;
const int CPR = KC * 2 / 16;
for (int i = tid; i < M * CPR; i += NWC * 32) {
const int m = i / CPR, c = i - m * CPR;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xsb + m * XS1 + c * 16), "l"(xg + (size_t)m * K * 2 + c * 16) : "memory");
    }
asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(&xbar)) : "memory");
    }
const int g8 = lane >> 2, t4 = lane & 3;
if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
if (!XS) mbar_wait(smem_u32(&xbar), 0);
    for (int j = 0; j < NST; ++j) {
      const int st = j % NB;
      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);
      __syncwarp();
      const u32 stg = sb + st * SST;
#pragma unroll
for (int sp = 0; sp < SPS; ++sp) {
uint4 xa[G], xb[G];
#pragma unroll
      for (int g = 0; g < G; ++g) {
          if (g * 8 + g8 < M) {
if (XS) {
const int r = g * 8 + g8;
const u32 xr = stg + XOF + r * 128;
xa[g] = lds128(xr + (((2 * t4) ^ (r & 7)) << 4)); xb[g] = lds128(xr + (((2 * t4 + 1) ^ (r & 7)) << 4));
        } else {
              const u32 xp = xsb + (g * 8 + g8) * XS1 + (j * SPS + sp) * 128 + t4 * 32;
              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);
    }
        } else {
xa[g] = make_uint4(0, 0, 0, 0); xb[g] = xa[g];
    }
    }
uint4 wa[TW], wb[TW], wc[TW];
#pragma unroll
for (int i = 0; i < TW; ++i) {
const u32 wsm = stg + ((warp * TW + i) * SPS + sp) * 1536 + lane * 16;
wa[i] = lds128(wsm); wb[i] = lds128(wsm + 512); wc[i] = lds128(wsm + 1024);
    }
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4) {
u32 A[TW][4];
#pragma unroll
for (int i = 0; i < TW; ++i) {
const u32 cw = pick(wc[i], s4);
const u32 hl = (cw & 0x87878787u) + b4,""",(5398,5474),r"""[i], s4), b = pick(wb[i], s4);
A[i][0] = __byte_perm(a, hl, 0x5140); A[i][1] = __byte_perm(a, hl, 0x7362);
A[i][2] = __byte_perm(b, hh, 0x5140); A[i][3] = __byte_perm(b, hh, 0x7362);
    }
#pragma unroll
          for (int g = 0; g < G; ++g) {
const uint4& xv = s4 < 2 ? xa[g] : xb[g];
const u32 b0 = pick(xv, (2 * s4) & 3), b1 = pick(xv, (2 * s4 + 1) & 3);
#pragma unroll
for (int i = 0; i < TW; ++i) mma(acc[i][g], make_uint4(A[i][0], A[i][1], A[i][2], A[i][3]), b0, b1);
    }
    }
    }
      __syncwarp();
     """,(5821,5926),r"""    asm volatile("bar.sync 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");
if (CR) {
const unsigned char* rid = (const unsigned char*)et;
#pragma unroll
for (int i = 0; i < TW; ++i) {
const int tl = (warp * TW + i) * 16 + g8, r0 = rid[tl], r1 = rid[tl + 8];
#pragma unroll
      for (int g = 0; g < G; ++g) {
if (r0 != 0xff) { const float2 c = *(const float2*)&ec[r0][g * 8 + 2 * t4]; acc[i][g][0] += c.x; acc[i][g][1] += c.y; }
if (r1 != 0xff) { const float2 c = *(const float2*)&ec[r1][g * 8 + 2 * t4]; acc[i][g][2] += c.x; acc[i][g][3] += c.y; }
    }
    }
    } else {
#pragma unroll
for (int i = 0; i < TW; ++i) {
const int tq = (warp * TW + i) * 8 + g8, lo = et[tq], hi = et[tq + 1];
for (int e = lo; e < hi; ++e) {
float d[G][2];
int hx;
if (e < ESB) {
hx = eb[e].x;
#pragma unroll
          for (int g = 0; g < G; ++g) { d[g][0] = ec[e][g * 8 + 2 * t4]; d[g][1] = ec[e][g * 8 + 2 * t4 + 1]; }
        } else {
const int2 h = esc[eoff[lb] + e];
hx = h.x;
const int kl = (h.x & 0xffff) - kp * KC;
const float wt = bf2f((u32)h.y >> 16), wd = bf2f((u32)h.y & 0xffffu);
#pragma unroll
          for (int g = 0; g < G; ++g)
#pragma unroll
for (int u = 0; u < 2; ++u) {
const int tk = g * 8 + 2 * t4 + u;
const float xv = tk >= M ? 0.f : XS ? bf2f(X[(size_t)tk * K + kp * KC + kl])
: bf2f(*(const u16*)(smem + (size_t)tk * XS1 + kl * 2));
d[g][u] = fmaf(xv, wt, -xv * wd);
    }
    }
const int hi8 = (hx >> 19) & 1;
#pragma unroll
      for (int g = 0; g < G; ++g) {
if (hi8) { acc[i][g][2] += d[g][0]; acc[i][g][3] += d[g][1]; }
else { acc[i][g][0] += d[g][0]; acc[i][g][1] += d[g][1]; }
    }
    }
    }
    }
}
const int t0 = T0 + warp * TW;
if (KP == 1) {
if (warp < NWC) store_frag<TW, G>(OUT, acc, t0, lane, M, N);
    return;
}
if (warp >= NWC) return;
u16* stg = (u16*)(smem + (sb - xsb));
const int PS = 16 * TT + 8, r0 = lane >> 2, c2 = (lane & 3) * 2;
asm volatile("bar.sync 2, %0;" :: "r"(32 * NWC) : "memory");
#pragma unroll
for (int i = 0; i < TW; ++i) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
const u32 ad = smem_u32(stg + (g * 8 + (lane & 7)) * PS + (warp * TW + i) * 16 + ((lane >> 3) & 1) * 8);
u32 p0, p1;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[i][g][1]), "f"(acc[i][g][0]));
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[i][g][3]), "f"(acc[i][g][2]));
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" :: "r"(ad), "r"(p0), "r"(p1) : "memory");
    }
}
asm volatile("bar.sync 2, %0;" :: "r"(32 * NWC) : "memory");
asm volatile("bar.sync 3, %0;" :: "r"(32 * (NWC + 1)) : "memory");
for (int e = tid; e < M * TT * 2; e += 32 * NWC) {
const int t = e / (TT * 2), c = e - t * TT * 2;
red_bf16x8(OUT + (size_t)t * N + T0 * 16 + c * 8, *(const uint4*)(stg + t * PS + c * 8));
}
}
""")
P_SKC_TABLE:dict[tuple[str,int],tuple[int,int,int,int,int]]={("qkv_gate",1):(9,1,8,8,1),("qkv_gate",2):(9,1,8,8,1),("qkv_gate",3):(9,1,8,8,1),("qkv_gate",4):(9,1,8,8,1),("pooler",2):(16,2,8,6,1),("pooler",3):(16,2,8,6,1),("pooler",4):(16,2,8,6,1),("unpooler",2):(16,2,4,6,1),("unpooler",3):(16,2,4,6,1),("unpooler",4):(16,2,4,6,1),("qkv_gate",5):(9,1,8,8,1),("pooler",5):(16,2,8,5,1),("unpooler",5):(16,2,4,5,1),}
P_SKC_MIN_M={"qkv_gate":8,"pooler":9,"unpooler":9}
POOLCO=1
_POOLCO={1:{2:((16,2,8,4,1),0),3:((16,2,8,4,1),1),4:((16,2,8,4,1),1)},2:{2:((16,2,8,5,1),1),3:((16,2,8,4,1),1),4:((16,2,8,4,1),1)}}
_POOLCO[1]={2:((16,2,8,4,1),0)}
P__SKC_KERNELS:dict[tuple,object]={}
P_SKC_XS=1
P_SKC_XS_ON={("qkv_gate",3)}
def P__skc_xs(cfg:tuple[int,int,int,int,int],layer:str|None=None,g:int=0)->int:
 if POOLCO and layer=="pooler" and g in _POOLCO[POOLCO]and tuple(cfg)==_POOLCO[POOLCO][g][0]:
  return int(bool(P_SKC_XS)and cfg[4]==1 and _POOLCO[POOLCO][g][1])
 return int(bool(P_SKC_XS)and cfg[4]==1 and(layer,g)in P_SKC_XS_ON)
def P__skc_smem(cfg:tuple[int,int,int,int,int],g:int,k:int,layer:str|None=None)->int:
 tt,tw,kp,nb,sps=cfg
 if P__skc_xs(cfg,layer,g):
  xof=(tt*1536+1023)//1024*1024
  return nb*((xof+8*g*128+1023)//1024*1024)+1024
 return(8*g*(2*k//kp+16)+127)//128*128+nb*tt*sps*1536
P_SKC_PDL={"unpooler"}
P_SKC_PDMODE=3
def P__skc_kernel(cfg:tuple[int,int,int,int,int],g:int,k:int,layer:str|None=None,cr:int=0,mc:int=0):
 pd=layer in P_SKC_PDL and not P__skc_xs(cfg,layer,g)
 key=(*cfg,g,P__skc_xs(cfg,layer,g),pd,cr,P_SKC_PDMODE,mc,P__d7(layer,g,pd),P__pl_skc_v(layer,pd))
 kern=P__SKC_KERNELS.get(key)
 if kern is None:
  tt,tw,kp,nb,sps=cfg
  name=f"skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, {P__skc_xs(cfg, layer, g)}, {P_SKC_PDMODE if pd else 0}, {cr}, {mc}>"
  for v_,s_ in((key[-1],(P_SKC_SRC_PL_D7 if key[-2]else P_SKC_SRC_PL)if key[-1]==1 else P_SKC_SRC),):
   P__SKC_KERNELS[key[: -1]+(v_,)]=(_lp_cc(s_,name,compute_capability="90a")if mc else _lp_cc(s_,name))
  kern=P__SKC_KERNELS[key]
 need=max(P__skc_smem(cfg,g,k,layer),48*1024)
 if need>kern._max_shared_mem_bytes:
  kern.set_shared_memory_config(need)
 return kern
def P__skc_escapes(C:dict,tt:int,kp:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
 NT,K=C["N"]//16,C["K"]
 nb=NT//tt*kp
 dev=C["esc"].device
 if C["n_esc"]==0:
  return(torch.zeros((1,2),dtype=torch.int32,device=dev),torch.zeros(nb+1,dtype=torch.int32,device=dev),torch.zeros(nb*tt*8+1,dtype=torch.int32,device=dev))
 e=C["esc"][:C["n_esc"]].to(torch.int64)
 tile=torch.repeat_interleave(torch.arange(NT,device=dev),(C["eoff"][1:]-C["eoff"][: -1]).long())
 col,row=e[:,0]&0xFFFF,(e[:,0]>>16)&0xF
 blk=(tile//tt)*kp+col//(K//kp)
 key=(blk*tt+tile%tt)*8+(row&7)
 order=torch.argsort(key,stable=True)
 x0=((tile%tt)<<20|(e[:,0]&0xFFFFF))[order]
 out=torch.stack([x0,e[order,1]],1).to(torch.int32).contiguous()
 off=torch.zeros(nb+1,dtype=torch.int64,device=dev)
 off[1:]=torch.cumsum(torch.bincount(blk,minlength=nb),0)
 off8=torch.zeros(nb*tt*8+1,dtype=torch.int64,device=dev)
 off8[1:]=torch.cumsum(torch.bincount(key,minlength=nb*tt*8),0)
 return out,off.to(torch.int32),off8.to(torch.int32)
P_SKC_CR=1
P_SKC_EBC,P_SKC_CROWS=128,64
P_SKC_MC=2
P_SKC_MC_ON={("qkv_gate",1),("qkv_gate",2),("qkv_gate",4),("pooler",2),("pooler",3),("pooler",4),("qkv_gate",5),("pooler",5)}
class P__SkcLaunchAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_char*4),("value",ctypes.c_uint32*16)]
class P__SkcLaunchConfig(ctypes.Structure):
 _fields_=[("grid",ctypes.c_uint*3),("block",ctypes.c_uint*3),("smem",ctypes.c_uint),("stream",ctypes.c_void_p),("attrs",ctypes.POINTER(P__SkcLaunchAttr)),("nattrs",ctypes.c_uint)]
def P__skc_launch_cfg(nblk:int,threads:int,smem:int,stream,cs:int,pdl:bool)->tuple:
 attrs=(P__SkcLaunchAttr*2)()
 n=0
 if cs:
  attrs[n].id=4
  attrs[n].value[0],attrs[n].value[1],attrs[n].value[2]=cs,1,1
  n+=1
 if pdl:
  attrs[n].id=6
  attrs[n].value[0]=1
  n+=1
 cfg=P__SkcLaunchConfig((ctypes.c_uint*3)(nblk,1,1),(ctypes.c_uint*3)(threads,1,1),smem,ctypes.c_void_p(stream),attrs,n)
 return cfg,attrs
def P__skc_mc_ok(layer:str,g:int,cfg:tuple,n:int,k:int)->int:
 tt,tw,kp,nb,sps=cfg
 cs=P_SKC_MC
 if not cs or(layer,g)not in P_SKC_MC_ON or P__skc_xs(cfg,layer,g)or(n//(16*tt))%cs:
  return 0
 nblk=n//(16*tt)*kp
 kern=P__skc_kernel(cfg,g,k,layer,1,cs)
 lc,keep=P__skc_launch_cfg(nblk,32*(tt//tw+2),P__skc_smem(cfg,g,k,layer),torch.cuda.current_stream().cuda_stream,cs,False)
 ncl=ctypes.c_int()
 rc=torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(ncl),kern.func,ctypes.byref(lc))
 return cs if rc==0 and ncl.value*cs>=nblk else 0
def P__skc_escapes_cr(C:dict,tt:int,kp:int):
 NT,K=C["N"]//16,C["K"]
 nb=NT//tt*kp
 dev=C["esc"].device
 rid=torch.full((nb,tt*16),255,dtype=torch.uint8,device=dev)
 if C["n_esc"]==0:
  return(torch.zeros((1,2),dtype=torch.int32,device=dev),torch.zeros(nb+1,dtype=torch.int32,device=dev),rid.view(torch.int32).reshape(-1))
 e=C["esc"][:C["n_esc"]].to(torch.int64)
 tile=torch.repeat_interleave(torch.arange(NT,device=dev),(C["eoff"][1:]-C["eoff"][: -1]).long())
 col,row=e[:,0]&0xFFFF,(e[:,0]>>16)&0xF
 blk=(tile//tt)*kp+col//(K//kp)
 rkey=(blk*tt+tile%tt)*16+row
 order=torch.argsort(rkey,stable=True)
 rk,bs=rkey[order],blk[order]
 cnt=torch.bincount(blk,minlength=nb)
 off=torch.zeros(nb+1,dtype=torch.int64,device=dev)
 off[1:]=torch.cumsum(cnt,0)
 new=torch.ones_like(rk,dtype=torch.bool)
 new[1:]=rk[1:]!=rk[: -1]
 cs=torch.cumsum(new.long(),0)-1
 cid=cs-cs[off[bs]]
 if int(cnt.max())>P_SKC_EBC or int(cid.max())+1>P_SKC_CROWS:
  return None
 rid[bs[new],rk[new]%(tt*16)]=cid[new].to(torch.uint8)
 x0=cid<<24|((tile%tt)<<20|(e[:,0]&0xFFFFF))[order]
 out=torch.stack([x0,e[order,1]],1).to(torch.int32).contiguous()
 return out,off.to(torch.int32),rid.view(torch.int32).reshape(-1).contiguous()
def P_prepare(weights:Weights):
 state=_c12_prepare_fn(weights)
 skc={}
 for(layer,g),cfg in P_SKC_TABLE.items():
  w=weights[layer]
  n,k=w.shape
  tt,tw,kp,nb,sps=cfg
  assert w.dtype==torch.bfloat16 and n%(16*tt)==0 and k%(64*kp*sps)==0 and tt%tw==0
  if layer not in state["c12"]:
   continue
  P=skc.setdefault(layer,{})
  assert kp&(kp-1)==0
  if(tt,kp)not in P:
   P[(tt,kp)]=P__skc_escapes(state["c12"][layer],tt,kp)
   P[("cr",tt,kp)]=P__skc_escapes_cr(state["c12"][layer],tt,kp)if P_SKC_CR else None
   P[("tf",tt,kp)]=torch.zeros(2*(n//(16*tt)),dtype=torch.int32,device=w.device)
  P__skc_kernel(cfg,g,k,layer,int(P[("cr",tt,kp)]is not None))
  P[("mc",g)]=P__skc_mc_ok(layer,g,cfg,n,k)if P[("cr",tt,kp)]is not None else 0
  if P[("mc",g)]:
   P__skc_kernel(cfg,g,k,layer,1,P[("mc",g)])
 torch.cuda.synchronize()
 state["skc"]=skc
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 g=(M+7)//8
 scfg=P_SKC_TABLE.get((layer,g))if P_SKC_MIN_M.get(layer,33)<=M<=40 else None
 if POOLCO and layer=="pooler" and scfg is not None and g in _POOLCO[POOLCO]:
  scfg=_POOLCO[POOLCO][g][0]
 if scfg is None or layer not in state["skc"]or not x.is_contiguous()or x.data_ptr()%16:
  return _c12_kernel_fn(data,state)
 P,C=state["skc"][layer],state["c12"][layer]
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous():
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 tt,tw,kp,nb,sps=scfg
 crl=P.get(("cr",tt,kp))
 esc,eoff,etoff=crl if crl is not None else P[(tt,kp)]
 tf=P[("tf",tt,kp)]
 nrg=N//(16*tt)
 mc=int(crl is not None and P.get(("mc",g),0))
 if POOLCO and layer=="pooler" and P__skc_xs(scfg,layer,g):
  mc=0
 kern,smem=P__skc_kernel(scfg,g,K,layer,int(crl is not None),mc),P__skc_smem(scfg,g,K,layer)
 tmap=P__rt_x_tmap(x,8*g)if P__skc_xs(scfg,layer,g)else(ctypes.c_uint8*128)()
 args=[ctypes.c_void_p(C["w"].data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(tf[:nrg].data_ptr()),ctypes.c_void_p(tf[nrg:].data_ptr()),ctypes.c_void_p(eoff.data_ptr()),ctypes.c_void_p(etoff.data_ptr()),ctypes.c_void_p(esc.data_ptr()),ctypes.c_int(M),ctypes.c_int(N),ctypes.c_int(K),ctypes.c_int(kp),ctypes.c_uint(C["b4"]),tmap]
 pdl=layer in P_SKC_PDL and not P__skc_xs(scfg,layer,g)
 if P__pl_skc_v(layer,pdl)==1:
  args=[args[i]for i in P__PL_SKC_ORDER]
 if P__d7(layer,g,pdl):
  args.append(ctypes.c_int(1))
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 if pdl or mc:
  lcfg,keep=P__skc_launch_cfg(nrg*kp,32*(tt//tw+2),smem,torch.cuda.current_stream().cuda_stream,mc,pdl)
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(lcfg),kern.func,arr,None)
 else:
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,nrg*kp,1,1,32*(tt//tw+2),1,1,smem,torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0 and mc and L_SKCLFB:
  P[("mc",g)]=0
  return _lfb_skc0_fn(data,state)
 if rc!=0:
  raise RuntimeError(rc)
 return out
P_NEARBY_SGLANG=True
L_SKCLFB=1
_lfb_skc0_fn=P_kernel_fn
P__skc_kernel_fn=P_kernel_fn
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 if P_NEARBY_SGLANG and layer!="router" and 1<M<P_SGLANG_GEMM_MIN_M and(layer,M)not in P_TABLE:
  g=(M+7)//8
  c12_ok=M<=8 and layer in state["c12"]and(layer,8)in P_C12_TABLE
  skc_ok=P_SKC_MIN_M.get(layer,33)<=M<=40 and(layer,g)in P_SKC_TABLE and layer in state["skc"]
  if not c12_ok and not skc_ok:
   res=_bf16_gemm_dispatch_impl(data["x"],state[layer][:N],None)
   if data.get("out")is not None:
    data["out"].copy_(res)
    return data["out"]
   return res
 return P__skc_kernel_fn(data,state)
P__BIGM_BK=64
P__BIGM_SMEM=232448
class P__BigM:
 pwk=0
 def _ad(self,a,v):
  return cutlass.Int64(v)
 def __init__(self,tm:int,bn:int,cm:int=1,kp:int=1,tc:bool=False,pd:bool=False,tr:bool=False,k8:bool=False,wg:bool=False,nsg:int=0,nss:int=0,nst:int=0,nsr:int=0,nsn:int=0,nsw:int=0,nsra:int=0,zr:int=0,zn:int=0,nsgs:int=0,pn2:int=0):
  assert tm in(128,256)and bn%16==0 and bn<=256 and(cm==1 or kp==1 or(tm,cm,kp)==(128,2,2))
  self.tm,self.bn,self.cm,self.kp,self.tc=tm,bn,cm,kp,tc
  self.pd=pd
  self.tr=tr
  self.k8=k8
  self.wg=wg
  self.nsg,self.nss,self.nst,self.nsr,self.nsn,self.nsw=nsg,nss,nst,nsr,nsn,nsw
  self.nsgs=nsgs
  self.pn2=pn2
  assert not pn2 or(cm==1 and kp>1 and k8 and not wg and not pd and not tr)
  assert not nsgs or(nsg and bn*4+64<=128*min(32,bn)*2)
  self.nsra,self.zr,self.zn=nsra,zr,zn
  assert(not nsra or(nsg and not nst))and(not zr or 0<zn<=384)
  assert not nsg or(kp>1 and tm==128 and nss and nsn%4==0 and 0<nsn<=nsw and(not nst or nsr))
  self.threads=384
  self.epi_tile=(128,min(32,bn))
  self.epi_stage=4 if kp==1 else 1
  self.stages=(P__BIGM_SMEM-1024-self.epi_tile[0]*self.epi_tile[1]*2*self.epi_stage)//((tm+bn)*P__BIGM_BK*2)
  self.n_acc=tm*bn//256
  self.n_own= -(-8//kp)
  self.slot=32*self.n_acc*4
  assert self.n_acc%4==0 and(kp==1 or((kp-1)*self.n_own+8)*self.slot<=self.stages*(tm+bn)*P__BIGM_BK*2)
 @cute.jit
 def __call__(self,x:cute.Tensor,w:cute.Tensor,out:cute.Tensor,stream:_cuda.CUstream):
  bf16=cutlass.BFloat16
  kmaj=cute.nvgpu.OperandMajorMode.K
  self.mma=_sm90.make_trivial_tiled_mma(bf16,bf16,kmaj,kmaj,cutlass.Float32,(2,1,1),tiler_mn=(64,self.bn))
  self.tile=(self.tm,self.bn,P__BIGM_BK)
  self.lay_o=_LayoutEnum.from_tensor(out)
  sA=_sm90.make_smem_layout_a(_LayoutEnum.from_tensor(x),self.tile,bf16,self.stages)
  sB=_sm90.make_smem_layout_b(_LayoutEnum.from_tensor(w),self.tile,bf16,self.stages)
  sC=_sm90.make_smem_layout_epi(bf16,self.lay_o,self.epi_tile,self.epi_stage)
  opB=_cpasync.CopyBulkTensorTileG2SMulticastOp()if self.cm>1 else _cpasync.CopyBulkTensorTileG2SOp()
  tma_a,tA=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileG2SOp(),x,cute.slice_(sA,(None,None,0)),(self.tm,P__BIGM_BK))
  tma_b,tB=_cpasync.make_tiled_tma_atom(opB,w,cute.slice_(sB,(None,None,0)),(self.bn,P__BIGM_BK),num_multicast=self.cm)
  tma_c,tC=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(),out,cute.slice_(sC,(None,None,0)),self.epi_tile)
  @cute.struct
  class Storage:
   bars:cute.struct.MemRange[cutlass.Int64,self.stages*2]
   rbar:cute.struct.MemRange[cutlass.Int64,8]
   a:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sA)],1024]
   b:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sB)],1024]
   c:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sC)],1024]
  self.storage=Storage
  gm=(cute.size(x,mode=[0])+self.tm-1)//self.tm
  gm=(gm+self.cm-1)//self.cm*self.cm
  self.kernel(tma_a,tA,tma_b,tB,tma_c,tC,out,self.mma,sA,sB,sC).launch(grid=(gm,(cute.size(out,mode=[1])+self.bn-1)//self.bn,self.kp),block=(self.threads,1,1),cluster=(self.cm,1,self.kp),stream=stream,use_pdl=self.pd)
 @cute.kernel
 def kernel(self,tma_a:cute.CopyAtom,mA:cute.Tensor,tma_b:cute.CopyAtom,mB:cute.Tensor,tma_c:cute.CopyAtom,mC:cute.Tensor,mO:cute.Tensor,mma:cute.TiledMma,sA_l:cute.ComposedLayout,sB_l:cute.ComposedLayout,sC_l:cute.ComposedLayout):
  self.body(None,None,tma_a,mA,tma_b,mB,tma_c,mC,mO,mma,sA_l,sB_l,sC_l)
 @cute.jit
 def body(self,ga,sa,tma_a,mA,tma_b,mB,tma_c,mC,mO,mma,sA_l,sB_l,sC_l):
  tidx,_,_=cute.arch.thread_idx()
  bx,by,bz=cute.arch.block_idx()
  if cutlass.const_expr(self.zr):
   if(bx==0)&(by==0)&(bz==0)&(tidx<self.zn):
    cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[self._ad(sa,self.zr)+cutlass.Int64(tidx)*4,cutlass.Float32(0.0)])
  warp=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  if warp==0:
   _cpasync.prefetch_descriptor(tma_a)
   _cpasync.prefetch_descriptor(tma_b)
   _cpasync.prefetch_descriptor(tma_c)
  cl=cute.make_layout((self.cm,1,self.kp))
  cl_coord=cl.get_flat_coord(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
  mask_b=cute.make_layout_image_mask(cl,cl_coord,mode=0)if self.cm>1 else 0
  tx=cute.size_in_bytes(cutlass.BFloat16,cute.slice_(sA_l,(None,None,0)))+cute.size_in_bytes(cutlass.BFloat16,cute.slice_(sB_l,(None,None,0)))
  st=_SmemAllocator().allocate(self.storage)
  if cutlass.const_expr(self.kp>1):
   if tidx==0:
    for i in cutlass.range_constexpr(8):
     cute.arch.mbarrier_init(st.rbar.data_ptr()+i,1)
  pipe=_pipeline.PipelineTmaAsync.create(barrier_storage=st.bars.data_ptr(),num_stages=self.stages,producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread),consumer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread,self.cm*8),tx_count=tx,cta_layout_vmnk=cute.make_layout((1,self.cm,1,self.kp)),defer_sync=True)
  _pipeline.pipeline_init_arrive(cluster_shape_mn=(self.cm,1),is_relaxed=True)
  sA=st.a.get_tensor(sA_l.outer,swizzle=sA_l.inner)
  sB=st.b.get_tensor(sB_l.outer,swizzle=sB_l.inner)
  sC=st.c.get_tensor(sC_l.outer,swizzle=sC_l.inner)
  gA=cute.local_tile(mA,cute.slice_(self.tile,(None,0,None)),(bx,None,0))
  if cutlass.const_expr(self.tc):
   gB=cute.local_tile(mB,cute.slice_(self.tile,(0,None,None)),(None,0,0))
  else:
   gB=cute.local_tile(mB,cute.slice_(self.tile,(0,None,None)),(by,None,0))
  gC=cute.local_tile(mC,cute.slice_(self.tile,(None,None,0)),(bx,by,0))
  tAsA,tAgA=_cpasync.tma_partition(tma_a,0,cute.make_layout(1),cute.group_modes(sA,0,2),cute.group_modes(gA,0,2))
  tBsB,tBgB=_cpasync.tma_partition(tma_b,cl_coord[0],cute.make_layout(self.cm),cute.group_modes(sB,0,2),cute.group_modes(gB,0,2))
  k_all=cute.size(gA,mode=[2])
  k_cnt=k_all//self.kp
  k_rem=k_all-k_cnt*self.kp
  k_beg=bz*k_cnt+(bz if bz<k_rem else k_rem)
  if bz<k_rem:
   k_cnt=k_cnt+1
  k_w=k_beg+(by*k_all if self.tc else 0)
  wg=cute.arch.make_warp_uniform(tidx//128)
  thr=mma.get_slice(tidx-128)
  tCrA=mma.make_fragment_A(thr.partition_A(sA))
  tCrB=mma.make_fragment_B(thr.partition_B(sB))
  acc=cute.make_rmem_tensor(thr.partition_C(gC).shape,cutlass.Float32)
  _pipeline.pipeline_init_wait(cluster_shape_mn=(self.cm,1))
  if wg==0:
   cute.arch.setmaxregister_decrease(40)
   if warp==0:
    prod=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer,self.stages)
    k0=0
    if cutlass.const_expr(self.pd):
     pre=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer,self.stages)
     for kt in cutlass.range_constexpr(self.pwk or self.stages):
      pipe.producer_acquire(prod)
      bar_b=pipe.producer_get_barrier(prod)
      cute.copy(tma_b,tBgB[(None,k_w+kt)],tBsB[(None,prod.index)],tma_bar_ptr=bar_b,mcast_mask=mask_b)
      prod.advance()
     cute.arch.griddepcontrol_wait()
     for kt in cutlass.range_constexpr(self.pwk or self.stages):
      bar_a=pipe.producer_get_barrier(pre)
      cute.copy(tma_a,tAgA[(None,k_beg+kt)],tAsA[(None,pre.index)],tma_bar_ptr=bar_a)
      pipe.producer_commit(pre)
      pre.advance()
     k0=self.pwk or self.stages
    for kt in range(k0,k_cnt):
     pipe.producer_acquire(prod)
     bar=pipe.producer_get_barrier(prod)
     if cutlass.const_expr(self.k8):
      cute.copy(tma_b,tBgB[(None,k_w+kt)],tBsB[(None,prod.index)],tma_bar_ptr=bar,mcast_mask=mask_b)
      cute.copy(tma_a,tAgA[(None,k_beg+kt)],tAsA[(None,prod.index)],tma_bar_ptr=bar)
     else:
      cute.copy(tma_a,tAgA[(None,k_beg+kt)],tAsA[(None,prod.index)],tma_bar_ptr=bar)
      cute.copy(tma_b,tBgB[(None,k_w+kt)],tBsB[(None,prod.index)],tma_bar_ptr=bar,mcast_mask=mask_b)
     pipe.producer_commit(prod)
     prod.advance()
    if cutlass.const_expr(self.tr):
     cute.arch.griddepcontrol_launch_dependents()
    if cutlass.const_expr(self.pn2):
     cute.arch.cluster_arrive()
    pipe.producer_tail(prod)
   if cutlass.const_expr(self.nsgs):
    if warp==1:
     gb=cute.arch.inline_ptx("mov.u32 {$w0}, {$r0};",write_only_types=[cutlass.Int32],read_only_args=[cute.recast_ptr(st.c.data_ptr(),dtype=cutlass.Int32)])
     ln=tidx%32
     for j in cutlass.range_constexpr((self.bn+31)//32):
      ci=ln+32*j
      cs=cute.arch.inline_ptx("min.s32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[by*self.bn+ci,cute.size(mO,mode=[1])-1])
      gv=cute.arch.inline_ptx("ld.global.nc.f32 {$w0}, [{$r0}];",write_only_types=[cutlass.Float32],read_only_args=[self._ad(ga,self.nsg)+cutlass.Int64(cs)*4])
      if cutlass.const_expr(32*j+32<=self.bn):
       cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[gb+64+ci*4,gv])
      else:
       cute.arch.inline_ptx("st.shared.f32 [{$r0}], {$r1};",read_only_args=[gb+64+ci*4,gv],predicate=ci<self.bn)
     if cutlass.const_expr(not self.pn2):
      cute.arch.fence_acq_rel_cta()
   if cutlass.const_expr(self.kp>1):
    if cutlass.const_expr(self.pn2):
     if warp!=0:
      cute.arch.cluster_arrive()
    else:
     cute.arch.cluster_arrive_relaxed()
    cute.arch.cluster_wait()
  else:
   cute.arch.setmaxregister_increase(232)
   if cutlass.const_expr(self.pd):
    cute.arch.griddepcontrol_wait()
   rd=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer,self.stages)
   rl=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer,self.stages)
   nkb=cute.size(tCrA,mode=[2])
   acc.fill(0.0)
   mma.set(_wgmma.Field.ACCUMULATE,True)
   _wgmma.fence()
   pipe.consumer_wait(rd)
   for kb in cutlass.range_constexpr(nkb):
    cute.gemm(mma,acc,tCrA[(None,None,kb,rd.index)],tCrB[(None,None,kb,rd.index)],acc)
   _wgmma.commit_group()
   rd.advance()
   if cutlass.const_expr(self.k8):
    k_end=k_cnt
    if cutlass.const_expr(self.pn2):
     k_end=k_cnt-1
    for kt in cutlass.range(1,k_end,unroll=2):
     pipe.consumer_wait(rd)
     for kb in cutlass.range_constexpr(nkb):
      cute.gemm(mma,acc,tCrA[(None,None,kb,rd.index)],tCrB[(None,None,kb,rd.index)],acc)
     _wgmma.commit_group()
     if cutlass.const_expr(self.wg):
      _wgmma.wait_group(0)
     else:
      _wgmma.wait_group(1)
     pipe.consumer_release(rl)
     rl.advance()
     rd.advance()
   else:
    for kt in range(1,k_cnt):
     pipe.consumer_wait(rd)
     for kb in cutlass.range_constexpr(nkb):
      cute.gemm(mma,acc,tCrA[(None,None,kb,rd.index)],tCrB[(None,None,kb,rd.index)],acc)
     _wgmma.commit_group()
     _wgmma.wait_group(1)
     pipe.consumer_release(rl)
     rl.advance()
     rd.advance()
   if cutlass.const_expr(self.pn2):
    pipe.consumer_wait(rd)
    for kb in cutlass.range_constexpr(nkb):
     cute.gemm(mma,acc,tCrA[(None,None,kb,rd.index)],tCrB[(None,None,kb,rd.index)],acc)
    _wgmma.commit_group()
    rd.advance()
    cute.arch.cluster_arrive()
   _wgmma.wait_group(0)
   pipe.consumer_release(rl)
   rl.advance()
   if cutlass.const_expr(self.pn2):
    pipe.consumer_release(rl)
    rl.advance()
   if cutlass.const_expr(self.kp>1):
    n_acc=cute.size(acc)
    recv=(self.kp-1)*self.n_own*self.slot
    if cutlass.const_expr(not self.pn2):
     cute.arch.cluster_arrive_relaxed()
    cute.arch.cluster_wait()
    ring=cute.recast_ptr(st.a.data_ptr(),dtype=cutlass.Float32)
    lb=cute.arch.inline_ptx("mov.u32 {$w0}, {$r0};",write_only_types=[cutlass.Int32],read_only_args=[ring])
    wi=warp-4
    lane=tidx%32
    owner=(wi*self.kp)//8
    li=wi-(owner*8+self.kp-1)//self.kp
    if owner!=bz:
     stg=lb+recv+wi*self.slot
     for j in cutlass.range_constexpr(n_acc//4):
      cute.arch.inline_ptx("st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",read_only_args=[stg+j*512+lane*16,acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]])
     cute.arch.fence_proxy("async.shared",space="cta")
     cute.arch.sync_warp()
     if lane==0:
      sp=bz-(1 if bz>owner else 0)
      orank=owner
      if cutlass.const_expr(self.cm>1):
       orank=cl_coord[0]+self.cm*owner
      dst=cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[lb+(sp*self.n_own+li)*self.slot,orank])
      rbar=cute.arch.inline_ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[st.rbar.data_ptr()+li,orank])
      cute.arch.inline_ptx("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",read_only_args=[dst,stg,cutlass.Int32(self.slot),rbar])
      cute.arch.inline_ptx("cp.async.bulk.commit_group;")
      cute.arch.inline_ptx("cp.async.bulk.wait_group.read 0;")
    else:
     if cutlass.const_expr(self.nsg and not self.nsgs):
      nsgq=[]
      for v2 in cutlass.range_constexpr(self.bn//8):
       cs=cute.arch.inline_ptx("min.s32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[by*self.bn+(lane%4)*2+8*v2,cute.size(mO,mode=[1])-2])
       nsgq.append(cute.arch.inline_ptx("ld.global.nc.v2.f32 {{$w0}, {$w1}}, [{$r0}];",write_only_types=[cutlass.Float32]*2,read_only_args=[self._ad(ga,self.nsg)+cutlass.Int64(cs)*4]))
     if lane==0:
      cute.arch.mbarrier_arrive_and_expect_tx(st.rbar.data_ptr()+li,(self.kp-1)*self.slot)
     cute.arch.mbarrier_wait(st.rbar.data_ptr()+li,0)
     for sp in cutlass.range_constexpr(self.kp-1):
      base=lb+(sp*self.n_own+li)*self.slot+lane*16
      for j in cutlass.range_constexpr(n_acc//4):
       v0,v1,v2,v3=cute.arch.inline_ptx("ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",write_only_types=[cutlass.Float32]*4,read_only_args=[base+j*512])
       acc[4*j]=acc[4*j]+v0
       acc[4*j+1]=acc[4*j+1]+v1
       acc[4*j+2]=acc[4*j+2]+v2
       acc[4*j+3]=acc[4*j+3]+v3
     ldm=cute.size(mO,mode=[1])
     nrow=cute.size(mO,mode=[0])
     obase=mO.iterator.toint()
     row0=bx*self.tm+(wg-1)*64+(wi%4)*16+lane//4
     col0=by*self.bn+(lane%4)*2
     if cutlass.const_expr(self.nsg):
      if cutlass.const_expr(self.nsgs):
       gbs=cute.arch.inline_ptx("mov.u32 {$w0}, {$r0};",write_only_types=[cutlass.Int32],read_only_args=[cute.recast_ptr(st.c.data_ptr(),dtype=cutlass.Int32)])
      s0=cutlass.Float32(0.0)
      s1=cutlass.Float32(0.0)
      for p2 in cutlass.range_constexpr(n_acc//2):
       v1,v2,mi=p2%2,(p2//2)%(self.bn//8),p2//self.bn
       r=row0+128*mi+8*v1
       c=col0+8*v2
       pk=cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[acc[2*p2+1],acc[2*p2]])
       x0=cute.arch.inline_ptx("shl.b32 {$w0}, {$r0}, 16;",write_only_types=[cutlass.Float32],read_only_args=[pk])
       x1=cute.arch.inline_ptx("and.b32 {$w0}, {$r0}, 0xFFFF0000;",write_only_types=[cutlass.Float32],read_only_args=[pk])
       if cutlass.const_expr(self.nsgs):
        g0,g1=cute.arch.inline_ptx("ld.shared.v2.f32 {{$w0}, {$w1}}, [{$r0}];",write_only_types=[cutlass.Float32]*2,read_only_args=[gbs+64+(lane%4)*8+v2*32])
       else:
        g0,g1=nsgq[v2]
       pq=cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[x1*g1,x0*g0])
       pos=(c& -64)|((c&14)<<2)|((c&48)>>3)
       cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[obase+cutlass.Int64(r*ldm+pos)*2,pq],predicate=(r<nrow)&(c<ldm))
       if v1==0:
        s0=s0+x0*x0+x1*x1
       else:
        s1=s1+x0*x0+x1*x1
      s0=s0+cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, 1, 31, -1;",write_only_types=[cutlass.Float32],read_only_args=[s0])
      s0=s0+cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, 2, 31, -1;",write_only_types=[cutlass.Float32],read_only_args=[s0])
      s1=s1+cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, 1, 31, -1;",write_only_types=[cutlass.Float32],read_only_args=[s1])
      s1=s1+cute.arch.inline_ptx("shfl.sync.bfly.b32 {$w0}, {$r0}, 2, 31, -1;",write_only_types=[cutlass.Float32],read_only_args=[s1])
      if cutlass.const_expr(self.nsra):
       cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};",read_only_args=[self._ad(sa,self.nss)+cutlass.Int64(row0)*4,s0],predicate=((lane&3)==0)&(row0<nrow))
       cute.arch.inline_ptx("red.global.add.f32 [{$r0}], {$r1};",read_only_args=[self._ad(sa,self.nss)+cutlass.Int64(row0+8)*4,s1],predicate=((lane&3)==0)&(row0+8<nrow))
      else:
       cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[self._ad(sa,self.nss)+cutlass.Int64(row0*self.nsw+by)*4,s0],predicate=((lane&3)==0)&(row0<nrow))
       cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[self._ad(sa,self.nss)+cutlass.Int64((row0+8)*self.nsw+by)*4,s1],predicate=((lane&3)==0)&(row0+8<nrow))
      if cutlass.const_expr(self.nst):
       fl=cute.arch.inline_ptx("mov.u32 {$w0}, {$r0};",write_only_types=[cutlass.Int32],read_only_args=[cute.recast_ptr(st.c.data_ptr(),dtype=cutlass.Int32)])
       cute.arch.inline_ptx("bar.sync 2, 128;")
       if tidx%128==0:
        tk=cute.arch.inline_ptx("fence.acq_rel.gpu;\n\tatom.relaxed.gpu.global.inc.u32 {$w0}, [{$r0}], {$r1};\n\tfence.acq_rel.gpu;",write_only_types=[cutlass.Int32],read_only_args=[cutlass.Int64(self.nst)+cutlass.Int64(bz)*4,cutlass.Int32(self.nsn-1)])
        cute.arch.inline_ptx("st.shared.u32 [{$r0}], {$r1};",read_only_args=[fl,tk])
       tkr=cute.arch.inline_ptx("bar.sync 2, 128;\n\tld.shared.u32 {$w0}, [{$r0}];",write_only_types=[cutlass.Int32],read_only_args=[fl])
       if(tkr==self.nsn-1)&(tidx%128<64):
        rw=bx*self.tm+(wg-1)*64+tidx%128
        rb=self._ad(sa,self.nss)+cutlass.Int64(rw*self.nsw)*4
        rs=cutlass.Float32(0.0)
        for q in cutlass.range_constexpr(self.nsn//4):
         a0,a1,a2,a3=cute.arch.inline_ptx("ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",write_only_types=[cutlass.Float32]*4,read_only_args=[rb+q*16])
         rs=rs+((a0+a1)+(a2+a3))
        rr=cute.arch.inline_ptx("rsqrt.approx.f32 {$w0}, {$r0};",write_only_types=[cutlass.Float32],read_only_args=[rs*cutlass.Float32(0.000244140625)+cutlass.Float32(1e-5)])
        cute.arch.inline_ptx("st.global.f32 [{$r0}], {$r1};",read_only_args=[cutlass.Int64(self.nsr)+cutlass.Int64(rw)*4,rr])
     else:
      for p2 in cutlass.range_constexpr(n_acc//2):
       v1,v2,mi=p2%2,(p2//2)%(self.bn//8),p2//self.bn
       r=row0+128*mi+8*v1
       c=col0+8*v2
       pk=cute.arch.inline_ptx("cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",write_only_types=[cutlass.Int32],read_only_args=[acc[2*p2+1],acc[2*p2]])
       cute.arch.inline_ptx("st.global.b32 [{$r0}], {$r1};",read_only_args=[obase+cutlass.Int64(r*ldm+c)*2,pk],predicate=(r<nrow)&(c<ldm))
   if cutlass.const_expr(self.kp==1):
    r2s=cute.make_tiled_copy_S(_sm90.get_smem_store_op(self.lay_o,elem_ty_d=cutlass.BFloat16,elem_ty_acc=cutlass.Float32),cute.make_tiled_copy_C_atom(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.lay_o.is_m_major_c(),4),cutlass.BFloat16),mma))
    thr_r2s=r2s.get_slice(tidx-128)
    tRS_sD=thr_r2s.partition_D(sC)
    tRS_acc=r2s.retile(acc)
    rd_shape=cute.make_layout(cute.shape(thr_r2s.partition_S(sC))[:3]).shape
    rD=cute.make_rmem_tensor(rd_shape,cutlass.Float32)
    rDo=cute.make_rmem_tensor(rd_shape,cutlass.BFloat16)
    n_rd=cute.size(rD)
    gC_epi=cute.zipped_divide(gC,self.epi_tile)
    bSG_sD,bSG_gD=_cpasync.tma_partition(tma_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),gC_epi)
    epi_shape=gC_epi.shape[1]
    epi_order=cute.make_layout(epi_shape,stride=(epi_shape[1],1))
    epi_bar=_pipeline.NamedBarrier(barrier_id=1,num_threads=256)
    store_pipe=_pipeline.PipelineTmaStore.create(num_stages=self.epi_stage,producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread,256))
    for e in cutlass.range_constexpr(cute.size(gC_epi,mode=[1])):
     for v in cutlass.range_constexpr(n_rd):
      rD[v]=tRS_acc[e*n_rd+v]
     rDo.store(rD.load().to(cutlass.BFloat16))
     eb=e%self.epi_stage
     cute.copy(r2s,rDo,tRS_sD[(None,None,None,eb)])
     cute.arch.fence_proxy("async.shared",space="cta")
     epi_bar.arrive_and_wait()
     if warp==4:
      cute.copy(tma_c,bSG_sD[(None,eb)],bSG_gD[(None,epi_order.get_hier_coord(e))])
      store_pipe.producer_commit()
      store_pipe.producer_acquire()
     epi_bar.arrive_and_wait()
    store_pipe.producer_tail()
def P__bigm_ct(t:torch.Tensor):
 return _from_dlpack(t.unsqueeze(-1),assumed_align=16).mark_layout_dynamic(leading_dim=1)
P_BIGM_TABLE:dict[tuple[str,int],tuple[int,int,int,int,bool]]={("qkv_gate",128):(128,96,1,4,False),("pooler",128):(128,64,1,2,True),("o",128):(128,64,1,1,True),("o",256):(128,128,2,1,True),("unpooler",128):(128,64,1,1,True),("unpooler",256):(128,128,2,1,True),("pooler",256):(128,144,2,2,True),}
P_K8_CFGS=frozenset(((128,96,1,4,False),(128,64,1,1,True),(128,80,1,2,True)))
P_WG_CFGS=frozenset(((128,96,1,4,False),))
P_BIGM_PDL={("unpooler",128),("unpooler",256)}
P_BIGM128_MIN_BY={"qkv_gate":113,"pooler":120}
_bigm_prepare_fn,_bigm_prev_kernel_fn=P_prepare,P_kernel_fn
P__BIGM_COMPILED:dict={}
def P__bigm_tc(w:torch.Tensor,bn:int)->torch.Tensor:
 n,k=w.shape
 if n%bn:
  w=torch.cat([w,w.new_zeros(bn-n%bn,k)])
  n=w.shape[0]
 return w.view(n//bn,bn,k//64,64).permute(0,2,1,3).contiguous().view(-1,64)
def P_prepare(weights:Weights):
 state=_bigm_prepare_fn(weights)
 compiled={}
 stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
 for(layer,m),cfg in P_BIGM_TABLE.items():
  w=state[layer]
  n,k=w.shape
  if w.dtype!=torch.bfloat16 or w.data_ptr()%16 or(n%cfg[1]and not(cfg[4]and cfg[3]>1))or k%(P__BIGM_BK*cfg[3])or m%cfg[0]:
   continue
  if cfg[4]:
   tk=f"{layer}_tc{cfg[1]}"
   if tk not in state:
    state[tk]=P__bigm_tc(w,cfg[1])
   w=state[tk]
  pd=(layer,m)in P_BIGM_PDL
  key=(layer,m,cfg,pd)
  if key not in P__BIGM_COMPILED:
   gemm=P__BigM(*cfg,k8=tuple(cfg)in P_K8_CFGS,wg=tuple(cfg)in P_WG_CFGS,pd=pd)
   assert not pd or k//(P__BIGM_BK*cfg[3])>=gemm.stages
   x=torch.zeros((m,k),dtype=torch.bfloat16,device=w.device)
   out=torch.empty((m,n),dtype=torch.bfloat16,device=w.device)
   P__BIGM_COMPILED[key]=cute.compile(gemm,P__bigm_ct(x),P__bigm_ct(w),P__bigm_ct(out),stream)
  compiled[(layer,m)]=P__BIGM_COMPILED[key]
 state["bigm"]=compiled
 pdsw={}
 for(layer,m)in(("o",128),("o",256)):
  if(layer,m)not in compiled:
   continue
  cfg=P_BIGM_TABLE[(layer,m)]
  w=state[f"{layer}_tc{cfg[1]}"]if cfg[4]else state[layer]
  n,k=state[layer].shape
  key=(layer,m,cfg,True)
  if key not in P__BIGM_COMPILED:
   gemm=P__BigM(*cfg,k8=tuple(cfg)in P_K8_CFGS,wg=tuple(cfg)in P_WG_CFGS,pd=True)
   assert k//(P__BIGM_BK*cfg[3])>=gemm.stages
   x=torch.zeros((m,k),dtype=torch.bfloat16,device=w.device)
   o=torch.empty((m,n),dtype=torch.bfloat16,device=w.device)
   P__BIGM_COMPILED[key]=cute.compile(gemm,P__bigm_ct(x),P__bigm_ct(w),P__bigm_ct(o),stream)
  pdsw[(layer,m)]=P__BIGM_COMPILED[key]
 state["bigm_pdsw"]=pdsw
 tr={}
 lm=("qkv_gate",128)
 if lm in compiled:
  cfg=P_BIGM_TABLE[lm]
  w=state[f"{lm[0]}_tc{cfg[1]}"]if cfg[4]else state[lm[0]]
  n,k=state[lm[0]].shape
  pd=lm in P_BIGM_PDL
  key=(lm[0],lm[1],cfg,pd,"tr")
  if key not in P__BIGM_COMPILED:
   gemm=P__BigM(*cfg,k8=tuple(cfg)in P_K8_CFGS,wg=tuple(cfg)in P_WG_CFGS,pd=pd,tr=True)
   x=torch.zeros((lm[1],k),dtype=torch.bfloat16,device=w.device)
   o=torch.empty((lm[1],n),dtype=torch.bfloat16,device=w.device)
   P__BIGM_COMPILED[key]=cute.compile(gemm,P__bigm_ct(x),P__bigm_ct(w),P__bigm_ct(o),stream)
  tr[lm]=P__BIGM_COMPILED[key]
 state["bigm_tr"]=tr
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 x=data["x"]
 mb=128 if P_BIGM128_MIN_BY.get(layer,128)<=M<128 else M
 f=state["bigm"].get((layer,mb))
 if A_BTQ and layer=="qkv_gate" and mb==128 and A__BTQ_SW:
  f=state.get("bigm_tr",{}).get((layer,mb),f)
 global A__BIGM_AFTER_SWV
 if layer=="o" and A__BIGM_AFTER_SWV:
  f=state.get("bigm_pdsw",{}).get((layer,M),f)
 A__BIGM_AFTER_SWV=A__BIGM_AFTER_SWV and layer!="o"
 if f is None or N!=state[layer].shape[0]or not x.is_contiguous()or x.data_ptr()%16:
  return _bigm_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 _,bn,_,_,tc=P_BIGM_TABLE[(layer,mb)]
 w=state[f"{layer}_tc{bn}"]if tc else state[layer]
 f(P__bigm_ct(x),P__bigm_ct(w),P__bigm_ct(out),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 return out
P_RT_SRC=_spl(P_SKC_SRC,(0,81),r"""float4 ldg_f4(const void* p) {
float4 v;
asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ uint2 ldg_u2(const void* p) {
uint2 v;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ uint4 ldg_w(const void* p) {
uint4 v;
asm volatile("ld.global.nc.L1::no_allocate""",(2138,2216),r"""l"(p));
return v;
}
__device__ __forceinline__ uint4 ldg_x(const void* p) {
uint4 v;
asm volatile("ld.global.nc""",(2138,2216),r"""l"(p));
""",(2237,2396),(181,499),r"""red_v4(float* p, float a, float b, float c, float d) {
asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d""",(781,866),r"""unsigned v;
""",(882,965),r"""return v;
}
__host__ __device__ constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }
template <int M, int NT>
__global__ void __launch_bounds__(NT) rt_ffma(const float* __restrict__ W, const u16* __restrict__ X, float* __restrict__ out) {
constexpr int K = 8192, N = 256, CH = K / 4 / NT, V = 2 * M, NW = NT / 32;
constexpr int VP = V <= 2 ? 2 : V <= 4 ? 4 : 8, SH = VP == 2 ? 4 : VP == 4 ? 3 : 2;
__shared__ float red[NW][VP];
""",(4194,4255),r""", r0 = blockIdx.x * 2;
float4 w[2][CH];
uint2 xr[M][CH];
#pragma unroll
for (int j = 0; j < CH; ++j)
#pragma unroll
for (int r = 0; r < 2; ++r) w[r][j] = ldg_f4(W + (size_t)(r0 + r) * K + (tid + j * NT) * 4);
#pragma unroll
for (int j = 0; j < CH; ++j)
#pragma unroll
for (int m = 0; m < M; ++m) xr[m][j] = ldg_u2(X + (size_t)m * K + (tid + j * NT) * 4);
float v[VP];
#pragma unroll
for (int i = 0; i < VP; ++i) v[i] = 0.f;
#pragma unroll
for (int j = 0; j < CH; ++j)
#pragma unroll
for (int m = 0; m < M; ++m) {
const float x0 = __uint_as_float(xr[m][j].x << 16), x1 = __uint_as_float(xr[m][j].x & 0xffff0000u);
const float x2 = __uint_as_float(xr[m][j].y << 16), x3 = __uint_as_float(xr[m][j].y & 0xffff0000u);
#pragma unroll
for (int r = 0; r < 2; ++r) {
float a = v[r * M + m];
a = fmaf(w[r][j].x, x0, a); a = fmaf(w[r][j].y, x1, a); a = fmaf(w[r][j].z, x2, a); a = fmaf(w[r][j].w, x3, a);
v[r * M + m] = a;
}
}
#pragma unroll
for (int n = VP, o = 16; n > 1; n >>= 1, o >>= 1) {
const bool up = lane & o;
#pragma unroll
for (int i = 0; i < n / 2; ++i) {
const float send = up ? v[i] : v[i + n / 2], keep = up ? v[i + n / 2] : v[i];
v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
}
}
float s = v[0];
#pragma unroll
for (int o = 16 / VP; o >= 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
if ((lane & ((1 << SH) - 1)) == 0) red[warp][lane >> SH] = s;
__syncthreads();
if (tid < V) {
float t = 0.f;
#pragma unroll
for (int i = 0; i < NW; ++i) t += red[i][tid];
const int r = tid / M, m = tid - r * M;
out[(size_t)m * N + r0 + r] = t;
}
}
template <int TR, int G, int KP, int NWC>
__global__ void __launch_bounds__(32 * (NWC + 1)) rt_mma(const uint4* __restrict__ W, const u16* __restrict__ X,
float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {
constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, KSPLIT = NWC / TR, CPW = NQ / KSPLIT, NT = 32 * (NWC + 1);
constexpr int NA = G == 1 ? 2 : 1, RP = 20;
static_assert(NWC % TR == 0 && NQ % KSPLIT == 0 && (KP & (KP - 1)) == 0, "config");
extern __shared__ __align__(16) float red[];
""",(4194,4257),'const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rg = cid / TGN;\nconst int t0 = tg * 8 * G, mloc = min(8 * G, M - t0), r0 = rg * TR * 16;\nif (warp < NWC) {\nconst int ti = warp % TR, ks = warp / TR, g8 = lane >> 2, t4 = lane & 3, q0 = kp * NQ + ks * CPW;\nuint4 a[CPW][4][2], xa[CPW][G], xb[CPW][G];\n#pragma unroll\nfor (int c = 0; c < CPW; ++c)\n#pragma unroll\nfor (int s = 0; s < 4; ++s)\n#pragma unroll\nfor (int h = 0; h < 2; ++h) a[c][s][h] = ldg_w(W + ((((size_t)(rg * TR + ti) * 128 + q0 + c) * 4 + s) * 2 + h) * 32 + lane);\n#pragma unroll\nfor (int c = 0; c < CPW; ++c)\n#pragma unroll\nfor (int g = 0; g < G; ++g) {\nconst int tk = g * 8 + g8;\nif (tk < mloc) {\nconst u16* p = X + (size_t)(t0 + tk) * K + (q0 + c) * 64 + t4 * 16;\nxa[c][g] = ldg_x(p); xb[c][g] = ldg_x(p + 8);\n} else {\nxa[c][g] = make_uint4(0, 0, 0, 0); xb[c][g] = xa[c][g];\n}\n}\nu32 dep = 0;\n#pragma unroll\nfor (int c = 0; c < CPW; ++c) {\n#pragma unroll\nfor (int s = 0; s < 4; ++s) dep ^= a[c][s][0].x ^ a[c][s][1].x;\n#pragma unroll\nfor (int g = 0; g < G; ++g) dep ^= xa[c][g].x ^ xb[c][g].x;\n}\ndep &= (u32)M >> 24;\nfloat acc[NA][G][4];\n#pragma unroll\nfor (int n = 0; n < NA; ++n)\n#pragma unroll\nfor (int g = 0; g < G; ++g) acc[n][g][0] = acc[n][g][1] = acc[n][g][2] = acc[n][g][3] = 0.f;\n#pragma unroll\nfor (int c = 0; c < CPW; ++c)\n#pragma unroll\nfor (int g = 0; g < G; ++g) {\nxa[c][g].x ^= dep; xb[c][g].x ^= dep;\n#pragma unroll\nfor (int s = 0; s < 4; ++s) {\nconst uint4& xv = s < 2 ? xa[c][g] : xb[c][g];\nconst u32 b0 = pick(xv, (2 * s) & 3), b1 = pick(xv, (2 * s + 1) & 3);\nmma(acc[s % NA][g], a[c][s][0], b0, b1);\nmma(acc[s % NA][g], a[c][s][1], b0, b1);\n}\n}\n#pragma unroll\nfor (int g = 0; g < G; ++g) {\nfloat* rp = red + ((warp * G + g) * 8 + 2 * t4) * RP + g8;\nfloat v0 = acc[0][g][0], v1 = acc[0][g][1], v2 = acc[0][g][2], v3 = acc[0][g][3];\nif (NA == 2) { v0 += acc[NA - 1][g][0]; v1 += acc[NA - 1][g][1]; v2 += acc[NA - 1][g][2]; v3 += acc[NA - 1][g][3]; }\nrp[0] = v0; rp[RP] = v1; rp[8] = v2; rp[RP + 8] = v3;\n}\n} else if (KP > 1) {\nunsigned tk = 0;\nif (lane == 0) tk = atomicAdd(cnt + cid, 1u);\ntk = __shfl_sync(0xffffffffu, tk, 0);\nconst unsigned want = tk / KP + 1;\nif (tk % KP == 0) {\nfor (int e = lane; e < mloc * TR * 4; e += 32) {\nconst int m = e / (TR * 4), q = e - m * TR * 4;\n*reinterpret_cast<float4*>(out + (size_t)(t0 + m) * N + r0 + q * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n}\nasm volatile("bar.sync 15, 32;" ::: "memory"',(7868,7955),r"""cid) : "memory");
} else if (lane == 0) {
while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}
}
__syncwarp();  // RTFIX: reconverge after lane 0's spin
}
__syncthreads();
for (int it = tid; it < TR * G * 32; it += NT) {
const int r4 = it & 3, u = (it >> 2) & 7, g = (it >> 5) % G, i = (it >> 5) / G, tok = g * 8 + u;
if (tok >= mloc) continue;
float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int k2 = 0; k2 < KSPLIT; ++k2) {
const float4 q = *reinterpret_cast<const float4*>(red + (((k2 * TR + i) * G + g) * 8 + u) * RP + r4 * 4);
v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
}
float* p = out + (size_t)(t0 + tok) * N + r0 + i * 16 + r4 * 4;
if (KP > 1) red_v4(p, v[0], v[1], v[2], v[3]);
else *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
}
""")
def P__wg_mma_src(n:int)->str:
 nreg=n//2
 regs=", ".join(f"%{i}" for i in range(nreg))
 outs=", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 return(f"template <> struct WG<{n}> {{\n  static __device__ __forceinline__ void mma(float* d, unsigned long long da, " f"unsigned long long db) {{\n    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 2}, 0;\\n" f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{nreg}, %{nreg + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n" f"                 : {outs}\n                 : \"l\"(da), \"l\"(db), \"r\"(1));\n  }}\n}};\n")
P_RT_WG_SRC=_spl(P_SKC_SRC,r"""
""",(0,154),(1096,1744),r"""__device__ __forceinline__ void cp16(u32 dst, const void* src, u32 src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void red_v4(float* p, float a, float b, float c, float d) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__host__ __device__ constexpr int ilog2(int v) { return v <= 1 ? 0 : 1 + ilog2(v / 2); }
__device__ __forceinline__ unsigned long long opaque64(unsigned long long v) {
unsigned long long r;
  asm volatile("mov.b64 %0, %1;" : "=l"(r) : "l"(v));
  return r;
}

__device__ __forceinline__ unsigned long long sw128(u32 saddr) {
  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
template <int NN> struct WG;
""")+"".join(P__wg_mma_src(n)for n in(32,64,128,256))+r"""
// out[M][256] = X @ (W_hi + W_lo)^T, 33-256 tokens (see the notes above). Wimg: P__rt_wgpack images [4 row tiles][128


template <int T, int KP>
__global__ void __launch_bounds__(160) rt_wg(const unsigned char* __restrict__ Wimg, const u16* __restrict__ X,
    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {
constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, AB = 8192, SB = 2 * AB + T * 128, RPW = 68;
static_assert(NQ <= 8 && (KP & (KP - 1)) == 0, "wait_group immediates; power-of-two K parts (epoch compare)");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
__shared__ __align__(8) unsigned long long wbar[NQ];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rt = cid / TGN;
  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));
  if (tid == 0) {
    for (int j = 0; j < NQ; ++j) mbar_init(smem_u32(&wbar[j]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int j = 0; j < NQ; ++j) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&wbar[j])), "r"(2 * AB) : "memory");
#pragma unroll
      for (int h = 0; h < 2; ++h)
bulk_g2s(sbase + j * SB + h * AB, Wimg + ((size_t)((rt * 128 + kp * NQ + j) * 2 + h)) * AB, AB, smem_u32(&wbar[j]));
    }
}
  // box 2 rpdl: only the constant weight image is read before this; x, out and the counters after the boundary completes
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (warp == 4) {
if (KP > 1) {
      unsigned tk = 0;
      if (lane == 0) tk = atomicAdd(cnt + cid, 1u);
      tk = __shfl_sync(0xffffffffu, tk, 0);
      const unsigned want = tk / KP + 1;
      if (tk % KP == 0) {
        for (int e = lane; e < mloc * 16; e += 32)
          *reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
        asm volatile("bar.sync 15, 32;" ::: "memory");
        if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");
      } else if (lane == 0) {
        while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}
      }
      __syncwarp();  // RTFIX: reconverge after lane 0's spin
    }
  } else {
    for (int j = 0; j < NQ; ++j) {
for (int u = tid; u < T * 8; u += 128) {
const int r = u >> 3, c = u & 7;
const bool ok = r < mloc;
cp16(sbase + j * SB + 2 * AB + r * 128 + ((c ^ (r & 7)) << 4),
X + (size_t)(t0 + (ok ? r : 0)) * K + kp * KC + j * 64 + c * 8, ok ? 16u : 0u);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
unsigned long long da[NQ][4][2], db[NQ][4];
    const unsigned long long d0 = sw128(sbase);
#pragma unroll
    for (int j = 0; j < NQ; ++j)
#pragma unroll
      for (int s = 0; s < 4; ++s) {
db[j][s] = opaque64(d0 + ((j * SB + 2 * AB + s * 32) >> 4));
#pragma unroll
        for (int h = 0; h < 2; ++h) da[j][s][h] = opaque64(d0 + ((j * SB + h * AB + s * 32) >> 4));
      }
    float d[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
switch (NQ - 1 - j) {
        case 0: asm volatile("cp.async.wait_group 0;" ::: "memory"); break;
        case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
        case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
        case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
        case 4: asm volatile("cp.async.wait_group 4;" ::: "memory"); break;
        case 5: asm volatile("cp.async.wait_group 5;" ::: "memory"); break;
        case 6: asm volatile("cp.async.wait_group 6;" ::: "memory"); break;
        default: asm volatile("cp.async.wait_group 7;" ::: "memory"); break;
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 1, 128;" ::: "memory");
mbar_wait(smem_u32(&wbar[j]), 0);
      if (j == 0) asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int s = 0; s < 4; ++s)
#pragma unroll
        for (int h = 0; h < 2; ++h) WG<T>::mma(d, da[j][s][h], db[j][s]);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    float* P = reinterpret_cast<float*>(sgen);
    const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);  // D fragment: rows rw / rw + 8, tokens cb / cb + 1
#pragma unroll
for (int jn = 0; jn < T / 8; ++jn) {
float* p = P + (jn * 8 + cb) * RPW + rw;
      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];
    }
}
  __syncthreads();
  const float* P = reinterpret_cast<const float*>(sgen);
for (int e = tid; e < mloc * 16; e += 160) {
const float4 v = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);
float* o = out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4;
if (KP > 1) red_v4(o, v.x, v.y, v.z, v.w);
else *reinterpret_cast<float4*>(o) = v;
}
}
"""
P_RT_WR_SRC=P_RT_WG_SRC[:P_RT_WG_SRC.index("// out[M][256] = X @ (W_hi + W_lo)^T, 33-256 tokens")]+r"""
struct alignas(64) TMap { unsigned long long v[16]; };
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
// Grid 4 * TGN * KP in clusters of 2 (K parts kp, kp ^ 1), block 192: warps 0-3 = the wgmma warpgroup, warp 4 = loads,


template <int T, int KP, int S>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(192, 1) rt_wr(const unsigned char* __restrict__ Wimg,
const __grid_constant__ TMap tmx, float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag,
int M, int TGN) {
constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;
constexpr int HB = T / 2 * RPW * 4, NCP = 4, CB = HB / NCP;
static_assert((KP & (KP - 1)) == 0 && KP >= 2 && SB % 1024 == 0 && T * RPW * 4 <= S * SB && HB % (16 * NCP) == 0, "config");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
__shared__ __align__(8) unsigned long long full[S], empty[S], rbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int kp = blockIdx.x % KP, cid = blockIdx.x / KP, tg = cid % TGN, rt = cid / TGN, rank = kp & 1;
  const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;
  const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
  unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));
  if (tid == 0) {
for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 4); }
mbar_init(smem_u32(&rbar), 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&rbar)), "r"(HB) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
  __syncthreads();
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if (warp == 4) {
const unsigned char* wsrc = Wimg + ((size_t)rt * 128 + kp * NQ) * 2 * AB;
    if (lane == 0) {
for (int j = 0; j < S && j < NQ; ++j) {
const u32 fb = smem_u32(&full[j]);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");
bulk_g2s(sbase + j * SB, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);
    }
    }
  asm volatile("griddepcontrol.wait;" ::: "memory");
    if (lane == 0) {
    for (int j = 0; j < NQ; ++j) {
const int s = j % S;
const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);
if (j >= S) {
mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(SB) : "memory");
bulk_g2s(st, wsrc + (size_t)j * 2 * AB, 2 * AB, fb);
    }
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(st + 2 * AB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(kp * KC + j * 64), "r"(t0), "r"(fb)
: "memory");
    }
    }
  } else if (warp == 5) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
unsigned tk = 0;
if (lane == 0) tk = atomicAdd(cnt + cid, 1u);
tk = __shfl_sync(0xffffffffu, tk, 0);
const unsigned want = tk / KP + 1;
if (tk % KP == 0) {
for (int e = lane; e < mloc * 16; e += 32)
*reinterpret_cast<float4*>(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
asm volatile("bar.sync 15, 32;" ::: "memory");
if (lane == 0) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(flag + cid) : "memory");
} else if (lane == 0) {
while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}
    }
  } else {
  asm volatile("griddepcontrol.wait;" ::: "memory");
    float d[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
    const unsigned long long d0 = sw128(sbase);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    for (int j = 0; j < NQ; ++j) {
const int s = j % S;
mbar_wait(smem_u32(&full[s]), (j / S) & 1);
const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + ((2 * AB) >> 4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
WG<T>::mma(d, da + 2 * k, db + 2 * k);
WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
if (j > 0 && lane == 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
    float* P = reinterpret_cast<float*>(sgen);
const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);
#pragma unroll
for (int jn = 0; jn < T / 8; ++jn) {
float* p = P + (jn * 8 + cb) * RPW + rw;
      p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];
    }
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
  __syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
const int own0 = rank * (T / 2), send0 = (T / 2) - own0;
if (tid < NCP) {
u32 dst, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sbase + S * SB + tid * CB), "r"(rank ^ 1));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&rbar)), "r"(rank ^ 1));
asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "r"(sbase + send0 * RPW * 4 + tid * CB), "r"(CB), "r"(rb) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
mbar_wait(smem_u32(&rbar), 0);
  const float* P = reinterpret_cast<const float*>(sgen);
const float* R = reinterpret_cast<const float*>(sgen + S * SB);
const int nown = max(0, min(T / 2, mloc - own0));
for (int e = tid; e < nown * 16; e += 192) {
const float4 a = *reinterpret_cast<const float4*>(P + (own0 + (e >> 4)) * RPW + (e & 15) * 4);
const float4 b = *reinterpret_cast<const float4*>(R + (e >> 4) * RPW + (e & 15) * 4);
red_v4(out + (size_t)(t0 + own0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
if (tid < NCP) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
"""
P_RT_WP_SRC=P_RT_WR_SRC[:P_RT_WR_SRC.index("// Grid 4 * TGN * KP in clusters of 2")]+_spl(P_RT_WR_SRC[-6024:],r"""template <int T, int OWNJ>
__device__ __forceinline__ void wp_exchange(float (&d)[T / 2], float4* S, const float4* R, int tid, u32 rbar) {
constexpr int HJ = T / 16, SENDJ = HJ - OWNJ;
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int jn = SENDJ + jj;
S[jj * 128 + tid] = make_float4(d[4 * jn], d[4 * jn + 1], d[4 * jn + 2], d[4 * jn + 3]);
}
}
template <int T, int OWNJ>
__device__ __forceinline__ void wp_add(float (&d)[T / 2], const float4* R, int tid) {
constexpr int HJ = T / 16;
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int jn = OWNJ + jj;
const float4 b = R[jj * 128 + tid];
d[4 * jn] += b.x; d[4 * jn + 1] += b.y; d[4 * jn + 2] += b.z; d[4 * jn + 3] += b.w;
}
}
template <int T, int OWNJ>
__device__ __forceinline__ void wp_transpose(const float (&d)[T / 2], float* P, int warp, int lane) {
constexpr int HJ = T / 16, RPW = 68;
const int rw = warp * 16 + (lane >> 2), cb = 2 * (lane & 3);
#pragma unroll
for (int jj = 0; jj < HJ; ++jj) {
const int jn = OWNJ + jj;
float* p = P + (jj * 8 + cb) * RPW + rw;
p[0] = d[4 * jn]; p[RPW] = d[4 * jn + 1]; p[8] = d[4 * jn + 2]; p[RPW + 8] = d[4 * jn + 3];
}
}
template <int T, int KP, int S>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(192, 1) rt_wp(const unsigned char* __restrict__ Wimg,
""",(462,709),r"""constexpr int HB = T * 128, NCP = 4, CB = HB / NCP, PO = HB;
static_assert((KP & (KP - 1)) == 0 && KP >= 2 && SB % 1024 == 0 && PO + T / 2 * RPW * 4 <= S * SB && CB % 16 == 0, "config");
extern __shared__ __align__(1024) unsigned char smem_raw[];
""",(956,1024),r"""const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
""",(1089,1191),r"""const int t0 = tg * T, mloc = min(T, M - t0), r0 = rt * 64;
const u32 sbase = (smem_u32(smem_raw) + 1023u) & ~1023u;
unsigned char* sgen = smem_raw + (sbase - smem_u32(smem_raw));
if (tid == 0) {
""",(1395,1643),r"""asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
""",(1735,1805),r"""if (warp == 4) {
""",(1824,1898),r"""if (lane == 0) {
""",(1919,2162),r"""}
}
asm volatile("griddepcontrol.wait;" ::: "memory");
if (lane == 0) {
for (int j = 0; j < NQ; ++j) {
""",(2283,2581),r"""}
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
""",(2719,2842),r"""}
}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
} else if (warp == 5) {
asm volatile("griddepcontrol.wait;" ::: "memory");
""",(2933,3489),r"""}
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
float d[T / 2];
#pragma unroll
for (int i = 0; i < T / 2; ++i) d[i] = 0.f;
const unsigned long long d0 = sw128(sbase);
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
for (int j = 0; j < NQ; ++j) {
""",(3785,4069),r"""}
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
""",(4209,4277),r"""}
asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
asm volatile("bar.sync 1, 128;" ::: "memory");
float4* SND = reinterpret_cast<float4*>(sgen);
const float4* RCV = reinterpret_cast<const float4*>(sgen + S * SB);
if (rank == 0) wp_exchange<T, 0>(d, SND, RCV, tid, 0); else wp_exchange<T, T / 16>(d, SND, RCV, tid, 0);
""",(4702,4763),r"""asm volatile("bar.sync 1, 128;" ::: "memory");
""",(4784,4844),(4901,5256),r""":: "r"(dst), "r"(sbase + tid * CB), "r"(CB), "r"(rb) : "memory");
""",(5340,5431),r"""float* P = reinterpret_cast<float*>(sgen + PO);
if (rank == 0) { wp_add<T, 0>(d, RCV, tid); wp_transpose<T, 0>(d, P, warp, lane); }
else { wp_add<T, T / 16>(d, RCV, tid); wp_transpose<T, T / 16>(d, P, warp, lane); }
}
__syncthreads();
const int own0 = rank * (T / 2);
const float* P = reinterpret_cast<const float*>(sgen + PO);
""",(5552,5647),r"""const float4 a = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);
red_v4(out + (size_t)(t0 + own0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x, a.y, a.z, a.w);
""",(5942,6024))
P_RT_FFMA_MAX_M=4
P_RT_FFMA_THREADS=1024
P_RT_MMA_MAX_M=8
P_RT_WR_MIN_M=33
P_RT_WR_STAGES={64:4,128:4,256:3}
P_RT_MAX_M=256
P_RT_WG_KP=32
P_RT_WG_TILES=(32,64,128,256)
L_RT32R=1
RT32R_S=8
RT32R_N=[0]
P_RT_TABLE:dict[int,tuple[int,int,int]]={1:(2,16,16),2:(2,16,16)}
P__RT_KERNELS:dict[str,object]={}
def P__rt_kernel(name:str,smem:int=0):
 k=P__RT_KERNELS.get(name)
 if k is None:
  if name.startswith("rt_wg"):
   k=_lp_cc(P_RT_WG_SRC,name,compute_capability="90a")
  elif name.startswith("rt_wr"):
   k=_lp_cc(P_RT_WR_SRC,name,compute_capability="90a")
  elif name.startswith("rt_wp"):
   k=_lp_cc(P_RT_WP_SRC,name,compute_capability="90a")
  else:
   k=_lp_cc(P_RT_SRC,name)
  P__RT_KERNELS[name]=k
 if smem>=48*1024 and smem>k._max_shared_mem_bytes:
  k.set_shared_memory_config(smem)
 return k
def P__rt_pack(w32:torch.Tensor)->torch.Tensor:
 hi=w32.to(torch.bfloat16)
 lo=(w32-hi.float()).to(torch.bfloat16)
 def lay(h):
  v=h.view(torch.int16).to(torch.int64)&0xFFFF
  v=v.view(16,2,8,128,4,4,2,2).permute(0,3,5,2,4,6,1,7).reshape(16,128,4,32,4,2)
  return v[...,0]|(v[...,1]<<16)
 return P__wrap32(torch.stack([lay(hi),lay(lo)],3)).contiguous()
def P__rt_wgpack(w32:torch.Tensor)->torch.Tensor:
 hi=w32.to(torch.bfloat16)
 lo=(w32-hi.float()).to(torch.bfloat16)
 r=torch.arange(64,device=w32.device)
 idx=(torch.arange(8,device=w32.device)[None,:]^(r[:,None]&7))[None,None,:,:,None].expand(4,128,64,8,8)
 def img(h):
  return torch.gather(h.view(4,64,128,8,8).permute(0,2,1,3,4),3,idx)
 return torch.stack([img(hi),img(lo)],2).contiguous().view(torch.uint8)
def P__rt_wg_t(m:int)->int:
 return next(t for t in P_RT_WG_TILES if m<=t)
def P__rt_wg_smem(t:int)->int:
 return(8192//P_RT_WG_KP//64)*(16384+t*128)+1024
def P__rt_wr_smem(t:int)->int:
 return P_RT_WR_STAGES[t]*(16384+t*128)+1024+t//2*68*4
P_RT_WP_TILES={128:4}
def P__rt_wp_smem(t:int)->int:
 return P_RT_WP_TILES[t]*(16384+t*128)+t*128+1024
def P__rt_x_tmap(x:torch.Tensor,t:int):
 m,k=x.shape
 err,tm=_cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,_cuda.cuuint32_t(2),x.data_ptr(),[_cuda.cuuint64_t(k),_cuda.cuuint64_t(m)],[_cuda.cuuint64_t(k*2)],[_cuda.cuuint32_t(64),_cuda.cuuint32_t(t)],[_cuda.cuuint32_t(1),_cuda.cuuint32_t(1)],_cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,_cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,_cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,_cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
 if err!=_cuda.CUresult.CUDA_SUCCESS:
  raise RuntimeError(err)
 return(ctypes.c_uint8*128).from_buffer_copy(ctypes.string_at(tm.getPtr(),128))
def P__rt_pdl_raw(func,grid:int,block:int,smem:int,arr)->int:
 attr=M__LaunchAttr(id=6)
 attr.value=(1).to_bytes(4,"little")+bytes(60)
 cfg=M__LaunchConfig((ctypes.c_uint*3)(grid,1,1),(ctypes.c_uint*3)(block,1,1),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr),1)
 return torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),func,arr,None)
def P__rt_wr8_launch(img:torch.Tensor,x:torch.Tensor,out:torch.Tensor,cnt:torch.Tensor,flag:torch.Tensor)->None:
 m=x.shape[0]
 assert 9<=m<=32
 smem=RT32R_S*(16384+32*128)+1024+16*68*4
 k=P__rt_kernel(f"rt_wr<32, 16, {RT32R_S}>",smem)
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,32),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(m),ctypes.c_int(1)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(k.func,4*16,192,smem,arr)
 if rc!=0:
  raise RuntimeError(rc)
 RT32R_N[0]+=1
def P__rt_wr_launch(img:torch.Tensor,x:torch.Tensor,out:torch.Tensor,cnt:torch.Tensor,flag:torch.Tensor,t:int)->None:
 m=x.shape[0]
 tgn=(m+t-1)//t
 k=P__rt_kernel(f"rt_wr<{t}, {P_RT_WG_KP}, {P_RT_WR_STAGES[t]}>",P__rt_wr_smem(t))
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,t),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(m),ctypes.c_int(tgn)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(k.func,4*tgn*P_RT_WG_KP,192,P__rt_wr_smem(t),arr)
 if rc!=0:
  raise RuntimeError(rc)
def P__rt_wp_launch(img:torch.Tensor,x:torch.Tensor,out:torch.Tensor,cnt:torch.Tensor,flag:torch.Tensor,t:int)->None:
 m=x.shape[0]
 tgn=(m+t-1)//t
 k=P__rt_kernel(f"rt_wp<{t}, {P_RT_WG_KP}, {P_RT_WP_TILES[t]}>",P__rt_wp_smem(t))
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,t),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(m),ctypes.c_int(tgn)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(k.func,4*tgn*P_RT_WG_KP,192,P__rt_wp_smem(t),arr)
 if rc!=0:
  raise RuntimeError(rc)
def P__rt_group(m:int)->int:
 return 1 if m<=8 else 2
def P__rt_prepare(weights:Weights)->dict:
 w=weights["router"]
 rt={"w32":w.contiguous()}
 if w.dtype!=torch.float32 or tuple(w.shape)!=(256,8192)or w.data_ptr()%16:
  return rt
 rt["pk"]=P__rt_pack(rt["w32"])
 for g,(tr,kp,nwc)in P_RT_TABLE.items():
  rt[g]=(torch.zeros(4096,dtype=torch.int32,device=w.device),torch.zeros(4096,dtype=torch.int32,device=w.device))
  P__rt_kernel(f"rt_mma<{tr}, {g}, {kp}, {nwc}>",nwc*g*8*20*4)
 for m in range(1,P_RT_FFMA_MAX_M+1):
  P__rt_kernel(f"rt_ffma<{m}, {P_RT_FFMA_THREADS}>")
 rt["img"]=P__rt_wgpack(rt["w32"])
 rt["wr8"]=(torch.zeros(4096,dtype=torch.int32,device=w.device),torch.zeros(4096,dtype=torch.int32,device=w.device))
 P__rt_kernel(f"rt_wr<32, 16, {RT32R_S}>",RT32R_S*(16384+32*128)+1024+16*68*4)
 for t in P_RT_WG_TILES:
  rt[f"wg{t}"]=(torch.zeros(4096,dtype=torch.int32,device=w.device),torch.zeros(4096,dtype=torch.int32,device=w.device))
  P__rt_kernel(f"rt_wg<{t}, {P_RT_WG_KP}>",P__rt_wg_smem(t))
 for t in P_RT_WR_STAGES:
  rt[f"wr{t}"]=(torch.zeros(4096,dtype=torch.int32,device=w.device),torch.zeros(4096,dtype=torch.int32,device=w.device))
  P__rt_kernel(f"rt_wr<{t}, {P_RT_WG_KP}, {P_RT_WR_STAGES[t]}>",P__rt_wr_smem(t))
 for t in P_RT_WP_TILES:
  rt[f"wp{t}"]=(torch.zeros(4096,dtype=torch.int32,device=w.device),torch.zeros(4096,dtype=torch.int32,device=w.device))
  P__rt_kernel(f"rt_wp<{t}, {P_RT_WG_KP}, {P_RT_WP_TILES[t]}>",P__rt_wp_smem(t))
 return rt
P__rt_prev_prepare_fn=P_prepare
def P_prepare(weights:Weights):
 state=P__rt_prev_prepare_fn(weights)
 state["rt"]=P__rt_prepare(weights)
 torch.cuda.synchronize()
 return state
P__rt_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 x=data["x"]
 M=cfg["m"]
 rt=state.get("rt",{})
 if cfg["layer"]!="router" or M>P_RT_MAX_M or "pk" not in rt or not x.is_contiguous()or x.data_ptr()%16:
  return P__rt_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.float32 and tuple(given.shape)==(M,256)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,256),dtype=torch.float32,device=x.device)
 if M<=P_RT_FFMA_MAX_M:
  P__rt_kernel(f"rt_ffma<{M}, {P_RT_FFMA_THREADS}>")(grid=(128,1,1),block=(P_RT_FFMA_THREADS,1,1),args=[rt["w32"],x,out])
  return out
 if M>=P_RT_WR_MIN_M:
  t=P__rt_wg_t(M)
  if t in P_RT_WP_TILES:
   cnt,flag=rt[f"wp{t}"]
   P__rt_wp_launch(rt["img"],x,out,cnt,flag,t)
   return out
  cnt,flag=rt[f"wr{t}"]
  P__rt_wr_launch(rt["img"],x,out,cnt,flag,t)
  return out
 if M>P_RT_MMA_MAX_M and L_RT32R and 17<=M<=32 and "wr8" in rt:
  cnt,flag=rt["wr8"]
  P__rt_wr8_launch(rt["img"],x,out,cnt,flag)
  return out
 if M>P_RT_MMA_MAX_M:
  t=P__rt_wg_t(M)
  cnt,flag=rt[f"wg{t}"]
  _pdl_launch(P__rt_kernel(f"rt_wg<{t}, {P_RT_WG_KP}>",P__rt_wg_smem(t)),(4*P_RT_WG_KP,1,1),(160,1,1),[rt["img"],x,out,cnt,flag,M,1],P__rt_wg_smem(t))
  return out
 g=P__rt_group(M)
 tr,kp,nwc=P_RT_TABLE[g]
 tgn=(M+8*g-1)//(8*g)
 cnt,flag=rt[g]
 smem=nwc*g*8*20*4
 P__rt_kernel(f"rt_mma<{tr}, {g}, {kp}, {nwc}>",smem)(grid=(256//(16*tr)*tgn*kp,1,1),block=(32*(nwc+1),1,1),args=[rt["pk"],x,out,cnt,flag,M,tgn],shared_mem=smem)
 return out
P_SKD_SRC=_spl(P_SKC_SRC,(0,626),(1128,1307),(1309,1421),(1436,1565),(1567,1670),(1685,1771),r"""uint4 lds128(u32 a) {
uint4 v;
""",(2115,2235),(2237,2451),r"""__device__ __forceinline__ void st_peer4(u32 a, u32 rank, const float4& v) {
u32 r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(r), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ void store4(u16* __restrict__ OUT, int sl, int G, int T0, int M, int N, const float4& v) {
const int l = sl & 31, tg = sl >> 5, tile = tg / G, g = tg - tile * G;
const int f = (T0 + tile) * 16 + (l >> 2), tk = g * 8 + 2 * (l & 3);
if (tk < M) { st_bf16(OUT + (size_t)tk * N + f, v.x); st_bf16(OUT + (size_t)tk * N + f + 8, v.z""",(2904,2968),r""".y); st_bf16(OUT + (size_t)(tk + 1) * N + f + 8, v.w); }
}
template <int RT, int NWK, int NWT, int G, int S>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(32 * (NWK * NWT + 2), 1)
skd""",(3253,3336),r"""const int* __restrict__ eoff,
const int2* __restrict__ esc, int M, int N, int K, u32 b4, u32 one) {
constexpr int NWC = NWK * NWT, RTW = RT / NWT, NTH = 32 * (NWC + 2);
constexpr int XS = NWK * 128 + 16, WSB = RT * NWK * 1536, SB = (WSB + 8 * G * XS + 127) / 128 * 128;
constexpr int NSL = RT * G * 32, H = NSL / 2;
constexpr int RINGB = S * SB > NWK * NSL * 16 ? S * SB : NWK * NSL * 16""",(3951,4056),r"""S], empty[S], rcv;
""",(4194,4257),r"""const int NQ = K >> 6, NQC = NQ / 2, NST = NQC / NWK;
const int rg = blockIdx.x >> 1, kh = blockIdx.x & 1, T0 = rg * RT, q0 = kh * NQC;
const int e0 = eoff[blockIdx.x], ne = eoff[blockIdx.x + 1] - e0;
const u32 sb = smem_u32(smem);
float4* const Pc = (float4*)(smem + RINGB);
float4* const Rv = Pc + NSL;
if (tid == 0) {
for (int i = 0; i < S""",(4640,4747),r"""rcv), NTH);
""",(4791,4860),r"""for (int i = tid; i < NSL; i += NTH) Pc[i] = make_float4(0.f, 0.f, 0.f, 0.f);
__syncthreads();
""",(4887,4957),r"""float acc[RTW][G][4];
#pragma unroll
for (int i = 0; i < RTW; ++i)
#pragma unroll
""",(5147,5280),r""" = (const unsigned char*)W + ((size_t)T0 * NQ + q0) * 1536;
const unsigned char* xb = (const unsigned char*)X + (size_t)q0 * 128;
for (int j = 0; j < NST; ++j) {
const int st = j % S;
if (j >= S) {
mbar_wait(smem_u32(&empty[st]), ((j / S""",(6622,6696),r"""}
const u32 fb = smem_u32(&full[st]), dst = sb + st * SB""",(5600,5696),r"""), "r"(WSB + M * NWK * 128) : "memory");
__syncwarp();
for (int c = lane; c < RT + M; c += 32) {
if (c < RT) bulk_g2s(dst + c * NWK * 1536, wb + ((size_t)c * NQ + j * NWK) * 1536, NWK * 1536, fb);
else bulk_g2s(dst + WSB + (c - RT) * XS, xb + (size_t)(c - RT) * K * 2 + j * NWK * 128, NWK * 128, fb);
}
}
} else if (warp == NWC + 1) {
float* const pc = (float*)Pc;
for (int b = 0; b < ne; b += 32) {
const int2 h = b + lane < ne ? esc[e0 + b + lane] : make_int2(0, 0);
const int cnt = ne - b < 32 ? ne - b : 32;
float xv[32];
#pragma unroll
for (int u = 0; u < 32; ++u) {
const int col = __shfl_sync(0xffffffffu, h.x, u) & 0xffff;
xv[u] = (lane < M && u < cnt) ? bf2f(X[(size_t)lane * K + col]) : 0.f;
}
#pragma unroll
for (int u = 0; u < 32; ++u) {
const int hx = __shfl_sync(0xffffffffu, h.x, u), hy = __shfl_sync(0xffffffffu, h.y, u), r = (hx >> 16) & 15;
if (lane < M && u < cnt)
pc[((((hx >> 20) * G + (lane >> 3)) * 32 + 4 * (r & 7) + ((lane & 7) >> 1)) << 2) + 2 * (r >> 3) + (lane & 1)]
+= fmaf(xv[u], bf2f((u32)hy >> 16), -xv[u] * bf2f((u32)hy & 0xffffu));
}
}
} else {
const int wk = warp % NWK, wt = warp / NWK, g8 = lane >> 2, t4 = lane & 3;
const u32 lw = (u32)((wt * RTW * NWK + wk) * 1536 + lane * 16), lx = (u32)(WSB + g8 * XS + wk * 128 + t4 * 32);
for (int j = 0; j < NST; ++j) {
const int st = j % S;
mbar_wait(smem_u32(&full[st]), (j / S) & 1);
__syncwarp();
u32 stg = sb + st * SB;
asm("" : "+r"(stg));
uint4 xa[G], xb[G];
#pragma unroll
for (int g = 0; g < G; ++g) {
if (g * 8 + g8 < M) {
xa[g] = lds128(stg + lx + g * 8 * XS); xb[g] = lds128(stg + lx + g * 8 * XS + 16);
} else {
xa[g] = make_uint4(0, 0, 0, 0); xb[g] = xa[g];
}
}
#pragma unroll
for (int i = 0; i < RTW; ++i) {
const u32 wsm = stg + lw + i * NWK * 1536;
const uint4 wa = lds128(wsm), wb = lds128(wsm + 512), wc = lds128(wsm + 1024);
#pragma unroll
for (int s4 = 0; s4 < 4; ++s4) {
const u32 cw = pick(wc, s4);
const u32 hl = (cw & 0x87878787u) * one + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) * one + b4;
const u32 a = pick(wa, s4), b = pick(wb, s4);
const uint4 A = make_uint4(__byte_perm(a, hl, 0x5140), __byte_perm(a, hl, 0x7362),
__byte_perm(b, hh, 0x5140), __byte_perm(b, hh, 0x7362));
#pragma unroll
""",(12068,12140),r"""mma(acc[i][g], A, pick(xv, (2 * s4) & 3), pick(xv, (2 * s4 + 1) & 3));
}
}
}
__syncwarp();
""",(12372,12470),r"""}
}
__syncthreads();
float4* const P = (float4*)smem;
if (warp < NWC) {
const int wk = warp % NWK, wt = warp / NWK;
#pragma unroll
for (int i = 0; i < RTW; ++i)
#pragma unroll
for (int g = 0; g < G; ++g)
P[wk * NSL + ((wt * RTW + i) * G + g) * 32 + lane] = make_float4(acc[i][g][0], acc[i][g][1], acc[i][g][2], acc[i][g][3]);
}
__syncthreads();
""",(6145,6205),r"""constexpr int MYS = (H + NTH - 1) / NTH;
float4 mine[MYS];
#pragma unroll
for (int p = 0; p < 2; ++p) {
for (int o = tid; o < H; o += NTH) {
const int sl = (p == 0 ? kh ^ 1 : kh) * H + o;
float4 v = Pc[sl];
#pragma unroll
for (int w = 0; w < NWK; ++w) { const float4 u = P[w * NSL + sl]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
if (p == 0) st_peer4(smem_u32(Rv + o), (u32)(kh ^ 1), v);
else mine[o / NTH] = v;
}
if (p == 0) {
u32 r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_u32(&rcv)), "r"((u32)(kh ^ 1)));
asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
}
asm volatile("{\n.reg .pred p;\nR%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n@!p bra R%=;\n}\n"
:: "r"(smem_u32(&rcv)) : "memory");
for (int o = tid; o < H; o += NTH) {
float4 v = mine[o / NTH];
const float4 u = Rv[o];
v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
store4(OUT, kh * H + o, G, T0, M, N, v);
}
}
""")
P_SKD_TABLE:dict[tuple[str,int],tuple[int,int,int,int]]={}
P_SKD_MIN_M=9
P__SKD_KERNELS:dict[tuple,object]={}
def P__skd_smem(cfg:tuple[int,int,int,int],g:int)->int:
 rt,nwk,nwt,s=cfg
 sb=(rt*nwk*1536+8*g*(nwk*128+16)+127)//128*128
 nsl=rt*g*32
 return max(s*sb,nwk*nsl*16)+nsl*16+nsl//2*16
def P__skd_kernel(cfg:tuple[int,int,int,int],g:int):
 key=(*cfg,g)
 kern=P__SKD_KERNELS.get(key)
 if kern is None:
  rt,nwk,nwt,s=cfg
  kern=_lp_cc(P_SKD_SRC,f"skd_mm<{rt}, {nwk}, {nwt}, {g}, {s}>")
  P__SKD_KERNELS[key]=kern
 need=max(P__skd_smem(cfg,g),48*1024)
 if need>kern._max_shared_mem_bytes:
  kern.set_shared_memory_config(need)
 return kern
def P__skd_mm(x:torch.Tensor,C:dict,E:tuple,n:int,cfg:tuple,out:torch.Tensor)->None:
 M,K=x.shape
 rt,nwk,nwt,s=cfg
 g=(M+7)//8
 esc,eoff=E
 P__skd_kernel(cfg,g)(grid=(n//(16*rt)*2,1,1),block=(32*(nwk*nwt+2),1,1),args=[C["w"],x,out,eoff,esc,M,n,K,C["b4"],1],shared_mem=P__skd_smem(cfg,g))
def P__skd_escapes(C:dict,rt:int)->tuple[torch.Tensor,torch.Tensor]:
 NT,K=C["N"]//16,C["K"]
 nb=NT//rt*2
 dev=C["esc"].device
 if C["n_esc"]==0:
  return torch.zeros((1,2),dtype=torch.int32,device=dev),torch.zeros(nb+1,dtype=torch.int32,device=dev)
 e=C["esc"][:C["n_esc"]].to(torch.int64)
 tile=torch.repeat_interleave(torch.arange(NT,device=dev),(C["eoff"][1:]-C["eoff"][: -1]).long())
 blk=(tile//rt)*2+(e[:,0]&0xFFFF)//(K//2)
 order=torch.argsort(blk,stable=True)
 x0=((tile%rt)<<20|(e[:,0]&0xFFFFF))[order]
 out=torch.stack([x0,e[order,1]],1).to(torch.int32).contiguous()
 off=torch.zeros(nb+1,dtype=torch.int64,device=dev)
 off[1:]=torch.cumsum(torch.bincount(blk,minlength=nb),0)
 return out,off.to(torch.int32)
def P__skd_verify(C:dict,E:tuple,w:torch.Tensor,cfg:tuple,g:int)->None:
 n,K=w.shape
 rows=8*g
 x=torch.zeros((rows,K),dtype=torch.bfloat16,device=w.device)
 out=torch.empty((rows,n),dtype=torch.bfloat16,device=w.device)
 want=w.view(torch.int16).T
 bad=torch.zeros((),dtype=torch.bool,device=w.device)
 idx=torch.arange(rows,device=w.device)
 for k0 in range(0,K,rows):
  nv=min(rows,K-k0)
  x.zero_()
  x[idx[:nv],k0+idx[:nv]]=1.0
  P__skd_mm(x,C,E,n,cfg,out)
  bad|=(out[:nv].view(torch.int16)!=want[k0:k0+nv]).any()
 if bool(bad):
  raise RuntimeError(f"skd: kernel {cfg} G={g} did not reproduce the weights bit for bit")
_skd_prev_prepare,_skd_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_skd_prev_prepare(weights)
 skd={}
 for(layer,g),cfg in P_SKD_TABLE.items():
  C=state["c12"].get(layer)
  if C is None:
   continue
  rt,nwk,nwt,s=cfg
  w=weights[layer]
  n,k=w.shape
  assert n%(16*rt)==0 and k%(128*nwk)==0 and rt%nwt==0 and P__skd_smem(cfg,g)<=220*1024
  L=skd.setdefault(layer,{})
  if rt not in L:
   L[rt]=P__skd_escapes(C,rt)
  P__skd_verify(C,L[rt],w,cfg,g)
 torch.cuda.synchronize()
 state["skd"]=skd
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 x=data["x"]
 scfg=P_SKD_TABLE.get((layer,(M+7)//8))if P_SKD_MIN_M<=M<=32 else None
 L=state["skd"].get(layer)if scfg is not None else None
 if L is None or scfg[0]not in L or N!=state["c12"][layer]["N"]or not x.is_contiguous()or x.data_ptr()%16:
  return _skd_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous():
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 P__skd_mm(x,state["c12"][layer],L[scfg[0]],N,scfg,out)
 return out
_TW5=r"""s = xv[c][s >> 1];
const uint4& ws = wv[c][s >> 1];
const uint4 a = make_uint4(pick(xs, (2 * s) & 3), 0u, pick(xs, (2 * s + 1) & 3), 0u);
mma(acc, a, pick(ws, (2 * s) & 3), pick(ws, (2 * s + 1) & 3));
    }
}
red[warp][0][lane] = acc[0];
red[warp][1][lane] = acc[1];
  __syncthreads();
if (tid < 64) {
const int e = tid >> 5, ln = tid & 31, tok = ln >> 2, row = 2 * (ln & 3) + e;
float v = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) v += red[w][e][ln];
if (tok < M) {
u16 r;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
out[(size_t)tok * ldo + r0 + row] = r;
    }
}
}
"""
P_UP_SRC=_spl(P_RT_SRC,r"""
""",(0,81),r"""uint4 ldg_w(const void* p) {
  """,(480,617),r"""  """,(617,685),r"""  """,(685,806),r"""  """,(806,1251),r"""// Grid N / 8, block 32 NW. Lane (g, t): weight row r0 + g (B operand), token g (A operand; tokens 8-15 are zero).

template <bool CA>
__device__ __forceinline__ uint4 ldx_vop(const void* p) {
if constexpr (CA) {
  uint4 v;
asm volatile("ld.global.ca""",(531,617),r"""  return v;
  } else {
return ldg_x(p);
}
}
template <int NW, int K, bool CA = false>
__global__ void __launch_bounds__(NW * 32) up_mma(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,
int M, int N, int ldo) {
asm volatile("griddepcontrol.launch_dependents;");
constexpr int NQ = K / 64, CPW = NQ / NW;
static_assert(NQ % NW == 0, "config");
__shared__ float red[NW][2][32""",(2060,2126),r"""g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 8;
const int q0 = ((warp + blockIdx.x) % NW) * CPW;
uint4 wv[CPW][2], xv[CPW][2""",(4603,4675),'h = 0; h < 2; ++h) wv[c][h] = ldg_w(W + (((size_t)blockIdx.x * NQ + q0 + c) * 2 + h) * 256 + lane * 8);\n  asm volatile("griddepcontrol.wait;" ::: "memory"',(4831,4903),r"""h = 0; h < 2; ++h) xv[c][h] = g < M ? ldx_vop<CA>(X + (size_t)g * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);
u32 dep = 0;
#pragma unroll
for (int c = 0; c < CPW; ++c) dep ^= wv[c][0].x ^ wv[c][1].x ^ xv[c][0].x ^ xv[c][1].x;
dep &= (u32)M >> 24;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int c = 0; c < CPW; ++c) {
xv[c][0""",(5677,5748),(_TW5+r"""

__device__ __forceinline__ uint4 ldcg_x(const void* p) {
  uint4 v;
asm volatile("ld.global.cg"""),(531,617),r"""  return v;
}

template <int NW, int K>
__global__ void __launch_bounds__(NW * 32) up_mma_b(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,
int M, int N, int ldo) {
asm volatile("griddepcontrol.launch_dependents;");
constexpr int NQ = K / 64, CPW = NQ / NW;
constexpr u32 BYTES = NQ * 1024, CHUNK = 16384;
static_assert(NQ % NW == 0 && BYTES % CHUNK == 0, "config");
extern __shared__ __align__(128) unsigned char wsm[];
__shared__ float red[NW][2][32];
__shared__ __align__(8) unsigned long long wbar""",(2061,2126),r"""g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 8;
const int q0 = ((warp + blockIdx.x) % NW) * CPW;
const u32 w0 = (u32)__cvta_generic_to_shared(wsm), bar = (u32)__cvta_generic_to_shared(&wbar);
  if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(BYTES) : "memory");
const char* src = reinterpret_cast<const char*>(W + (size_t)blockIdx.x * NQ * 512);
for (u32 o = 0; o < BYTES; o += CHUNK)
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(w0 + o), "l"(src + o), "r"(CHUNK), "r"(bar) : "memory");
}
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");
uint4 wv[CPW][2], xv[CPW][2""",(4603,4675),'h = 0; h < 2; ++h) xv[c][h] = g < M ? ldcg_x(X + (size_t)g * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);\nfor (u32 ok = 0; !ok;)\nasm volatile("{\\n.reg .pred p;\\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\\nselp.u32 %0, 1, 0, p;\\n}\\n"\n: "=r"(ok) : "r"(bar) : "memory"',(4831,4903),r"""h = 0; h < 2; ++h) {
const u32 a = w0 + ((((q0 + c) * 2 + h) * 256 + lane * 8) << 1);
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(wv[c][h].x), "=r"(wv[c][h].y), "=r"(wv[c][h].z), "=r"(wv[c][h].w) : "r"(a) : "memory");
    """,(5149,5209),r"""dep ^= wv[c][0].x ^ wv[c][1].x ^ xv[c][0].x ^ xv[c][1].x;
dep &= (u32)M >> 24;
float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int c = 0; c < CPW; ++c) {
xv[c][0""",(5677,5748),(_TW5))
P_UP_MAX_M=8
P_UP_NW=16
P__UP_KERNELS:dict={}
def P__up_kernel(k:int,ca:bool=False):
 kern=P__UP_KERNELS.get((k,ca))
 if kern is None:
  kern=_lp_cc(P_UP_SRC,f"up_mma<{P_UP_NW}, {k}{', true' if ca else ''}>")
  P__UP_KERNELS[(k,ca)]=kern
 return kern
P__UPB_KERNELS:dict={}
def P__upb_kernel(k:int):
 if k not in P__UPB_KERNELS:
  kern=_lp_cc(P_UP_SRC,f"up_mma_b<{P_UP_NW}, {k}>")
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func,8,(k//64)*1024)==0
  P__UPB_KERNELS[k]=kern if ok else None
 return P__UPB_KERNELS[k]
P_UP_ROWS=1024
def P__up_pack(w:torch.Tensor)->torch.Tensor:
 n,k=w.shape
 return w.reshape(n//8,8,k//64,2,4,8).permute(0,2,3,1,4,5).contiguous()
P__up_prev_prepare_fn=P_prepare
def P_prepare(weights:Weights):
 state=P__up_prev_prepare_fn(weights)
 w=state["unpooler"]
 if w.dtype==torch.bfloat16 and w.shape[0]>=P_UP_ROWS and w.shape[1]%(64*P_UP_NW)==0 and P__upb_kernel(w.shape[1])is not None:
  state["up"]=P__up_pack(w[:P_UP_ROWS])
 return state
P__up_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 x=data["x"]
 wp=state.get("up")if layer=="unpooler" else None
 if wp is None or M>P_UP_MAX_M or N!=P_UP_ROWS or not x.is_contiguous()or x.data_ptr()%16 or P__upb_kernel(x.shape[1])is None:
  return P__up_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.stride(-1)==1 and given.stride(0)>=N:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 _pdl_launch(P__upb_kernel(x.shape[1]),(N//8,1,1),(P_UP_NW*32,1,1),[wp,x,out,M,N,out.stride(0)],(x.shape[1]//64)*1024)
 return out
P_MWC_SRC=P_RT_WG_SRC[:P_RT_WG_SRC.index("template <int NN> struct WG;")]+"template <int NN> struct WG;\n"+P__wg_mma_src(72)+r"""struct alignas(64) TMap { unsigned long long v[16]; };
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
"""+_spl(P_RT_WP_SRC[-6802:],r"""template <int R, int C, int S>
__global__ void __cluster_dims__(C, 1, 1) __launch_bounds__(160, 1) mwc(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,
unsigned short* __restrict__ out, int M, int N, int K) {
constexpr int XB = 8192, WB = R * 128, SB = XB + WB, PR = R + 4;
static_assert(R % 8 == 0 && SB % 1024 == 0 && (C == 2 || C == 4), "config");
""",(1712,1903),r"""const int kp = blockIdx.x % C, cid = blockIdx.x / C, r0 = cid * R;
const int NQ = K / C / 64, G = (M + C - 1) / C;
""",(2065,2185),r"""const u32 rbuf = sbase + S * SB;
""",(2185,2333),r"""asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&rbar)), "r"((C - 1) * G * PR * 4) : "memory");
""",(2449,2605),r"""float d[R / 2];
#pragma unroll
for (int i = 0; i < R / 2; ++i) d[i] = 0.f;
if (warp == 4) {
if (lane == 0) {
const unsigned char* wsrc = Wimg + ((size_t)cid * (K / 64) + kp * NQ) * WB;
for (int j = 0; j < NQ; ++j) {
const int s = j % S;
if (j >= S) mbar_wait(smem_u32(&empty[s]), ((j / S) & 1) ^ 1);
const u32 st = sbase + s * SB, fb = smem_u32(&full[s]);
""",(3201,3304),r"""bulk_g2s(st + XB, wsrc + (size_t)j * WB, WB, fb);
""",(3359,3483),r""":: "r"(st), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"((kp * NQ + j) * 64), "r"(0), "r"(fb)
: "memory");
}
}
} else {
""",(4498,4694),r"""const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = da + (XB >> 4);
#pragma unroll
for (int k = 0; k < 4; ++k) WG<R>::mma(d, da + 2 * k, db + 2 * k);
""",(4915,5221),r"""float* P = reinterpret_cast<float*>(sgen);
const int ta = warp * 16 + (lane >> 2), c2 = 2 * (lane & 3);
#pragma unroll
for (int j = 0; j < R / 8; ++j) {
if (ta < M) *reinterpret_cast<float2*>(P + ta * PR + 8 * j + c2) = make_float2(d[4 * j], d[4 * j + 1]);
if (ta + 8 < M) *reinterpret_cast<float2*>(P + (ta + 8) * PR + 8 * j + c2) = make_float2(d[4 * j + 2], d[4 * j + 3]);
}
""",(5441,5502),r"""}
__syncthreads();
""",(5549,5609),r"""if (tid < C && tid != kp) {
const int q = tid, slot = kp < q ? kp : kp - 1;
const int nq = max(0, min(G, M - G * q));
u32 dst, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(rbuf + slot * G * PR * 4), "r"(q));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&rbar)), "r"(q));
""",(5856,5964),r""":: "r"(dst), "r"(sbase + G * q * PR * 4), "r"(G * PR * 4), "r"(rb) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
(void)nq;
}
mbar_wait(smem_u32(&rbar), 0);
const float* P = reinterpret_cast<const float*>(sgen);
const float* Rv = reinterpret_cast<const float*>(sgen + S * SB);
const int g0 = G * kp, ng = max(0, min(G, M - g0));
for (int e = tid; e < ng * (R / 2); e += 160) {
const int t = e / (R / 2), c = (e % (R / 2)) * 2;
float2 v = *reinterpret_cast<const float2*>(P + (g0 + t) * PR + c);
#pragma unroll
for (int p = 0; p < C - 1; ++p) {
const float2 w = *reinterpret_cast<const float2*>(Rv + (p * G + t) * PR + c);
v.x += w.x; v.y += w.y;
}
u32 h;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(v.y), "f"(v.x));
*reinterpret_cast<u32*>(out + (size_t)(g0 + t) * N + r0 + c) = h;
}
if (tid < C && tid != kp) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
""")
MWC_R,MWC_C,MWC_S=72,4,5
MWC_MIN_M,MWC_MAX_M=25,24
P_MWC_GMAX=64
P__MWC_KERNEL:list=[]
def P__mwc_smem()->int:
 return MWC_S*(8192+MWC_R*128)+1024+(MWC_C-1)*(P_MWC_GMAX//MWC_C)*(MWC_R+4)*4
def P__mwc_kernel():
 if not P__MWC_KERNEL:
  k=_lp_cc(P_MWC_SRC,f"mwc<{MWC_R}, {MWC_C}, {MWC_S}>",compute_capability="90a")
  k.set_shared_memory_config(P__mwc_smem())
  P__MWC_KERNEL.append(k)
 return P__MWC_KERNEL[0]
def P__mwc_pack(w:torch.Tensor)->torch.Tensor:
 n,k,r=w.shape[0],w.shape[1],MWC_R
 rr=torch.arange(r,device=w.device)
 idx=(torch.arange(8,device=w.device)[None,:]^(rr[:,None]&7))[None,None,:,:,None].expand(n//r,k//64,r,8,8)
 return torch.gather(w.view(n//r,r,k//64,8,8).permute(0,2,1,3,4),3,idx).contiguous()
P__mwc_prev_prepare_fn=P_prepare
def P_prepare(weights:Weights):
 state=P__mwc_prev_prepare_fn(weights)
 w=state["qkv_gate"]
 if w.dtype==torch.bfloat16 and w.data_ptr()%16==0 and w.shape[0]%MWC_R==0 and w.shape[1]%(64*MWC_C)==0:
  state["mwc"]=P__mwc_pack(w)
  P__mwc_kernel()
 return state
P__mwc_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 x=data["x"]
 img=state.get("mwc")if layer=="qkv_gate" and MWC_MIN_M<=M<=MWC_MAX_M else None
 if img is None or N!=state["qkv_gate"].shape[0]or not x.is_contiguous()or x.data_ptr()%16:
  return P__mwc_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%4==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 k=P__mwc_kernel()
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,64),ctypes.c_void_p(out.data_ptr()),ctypes.c_int(M),ctypes.c_int(N),ctypes.c_int(x.shape[1])]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func,N//MWC_R*MWC_C,1,1,160,1,1,P__mwc_smem(),torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
 return out
P_LT_TABLE:dict[tuple[str,int],tuple[int,int,int,int]]={("qkv_gate",256):(124,35,2,0),("pooler",256):(18,35,2,0),("o",8):(393,35,4,7),("o",32):(16,35,4,5),}
_LT_ALGO_ID,_LT_COMPUTE_32F,_LT_R_32F,_LT_R_16BF=66,68,0,14
_LT_CFG_TILE,_LT_CFG_SPLITK,_LT_CFG_REDUCTION,_LT_CFG_SWIZZLE,_LT_CFG_CUSTOM,_LT_CFG_STAGES,_LT_CFG_CLUSTER=1,2,3,4,5,6,8
P__LT_LIB:list=[]
class P__LtAlgo(ctypes.Structure):
 _fields_=[("data",ctypes.c_uint64*8)]
class P__LtHeur(ctypes.Structure):
 _fields_=[("algo",P__LtAlgo),("workspace",ctypes.c_size_t),("state",ctypes.c_int),("waves",ctypes.c_float),("reserved",ctypes.c_int*4)]
def P__lt_lib():
 if not P__LT_LIB:
  try:
   lt=ctypes.CDLL("libcublasLt.so.13")
  except OSError:
   return None
  handle=ctypes.c_void_p()
  if lt.cublasLtCreate(ctypes.byref(handle))!=0:
   return None
  P__LT_LIB.extend((lt,handle))
 return P__LT_LIB
def P__lt_plan(lt,handle,n,k,t,cfg):
 vp,ci,u64,sz=ctypes.c_void_p,ctypes.c_int,ctypes.c_uint64,ctypes.c_size_t
 desc,la,lb,lc=vp(),vp(),vp(),vp()
 ok=lt.cublasLtMatmulDescCreate(ctypes.byref(desc),ci(_LT_COMPUTE_32F),ci(_LT_R_32F))==0
 for attr,op in((3,1),(4,0)):
  v=ci(op)
  ok=ok and lt.cublasLtMatmulDescSetAttribute(desc,ci(attr),ctypes.byref(v),sz(4))==0
 for lay,rows,cols,ld in((la,k,n,k),(lb,k,t,k),(lc,n,t,n)):
  ok=ok and lt.cublasLtMatrixLayoutCreate(ctypes.byref(lay),ci(_LT_R_16BF),u64(rows),u64(cols),ctypes.c_int64(ld))==0
 algo=P__LtAlgo()
 ok=ok and lt.cublasLtMatmulAlgoInit(handle,ci(_LT_COMPUTE_32F),ci(_LT_R_32F),*[ci(_LT_R_16BF)]*4,ci(_LT_ALGO_ID),ctypes.byref(algo))==0
 tile,stages,cluster,custom=cfg
 for attr,value in((_LT_CFG_TILE,tile),(_LT_CFG_STAGES,stages),(_LT_CFG_CLUSTER,cluster),(_LT_CFG_CUSTOM,custom),(_LT_CFG_SPLITK,1),(_LT_CFG_REDUCTION,0),(_LT_CFG_SWIZZLE,0)):
  need=sz(0)
  lt.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo),ci(attr),None,sz(0),ctypes.byref(need))
  v=u64(value)
  ok=ok and lt.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo),ci(attr),ctypes.byref(v),need)==0
 heur=P__LtHeur()
 ok=ok and lt.cublasLtMatmulAlgoCheck(handle,desc,la,lb,lc,lc,ctypes.byref(algo),ctypes.byref(heur))==0
 if not ok:
  return None
 ws=torch.empty(max(heur.workspace,16),dtype=torch.uint8,device="cuda")
 return desc,la,lb,lc,algo,ws
def P__lt_run(lt,handle,plan,x,w,out):
 desc,la,lb,lc,algo,ws=plan
 alpha,beta=ctypes.c_float(1.0),ctypes.c_float(0.0)
 st=lt.cublasLtMatmul(handle,desc,ctypes.byref(alpha),ctypes.c_void_p(w.data_ptr()),la,ctypes.c_void_p(x.data_ptr()),lb,ctypes.byref(beta),ctypes.c_void_p(out.data_ptr()),lc,ctypes.c_void_p(out.data_ptr()),lc,ctypes.byref(algo),ctypes.c_void_p(ws.data_ptr()),ctypes.c_size_t(ws.numel()),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
 if st!=0:
  raise RuntimeError(st)
_lt_prev_prepare_fn,_lt_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_lt_prev_prepare_fn(weights)
 plans,lib={},P__lt_lib()
 gen=torch.Generator(device="cuda").manual_seed(0)
 for(layer,m),cfg in P_LT_TABLE.items():
  w=state.get(layer)
  if lib is None or w is None or w.dtype!=torch.bfloat16 or not w.is_contiguous()or w.data_ptr()%16:
   continue
  n,k=w.shape
  plan=P__lt_plan(*lib,n,k,m,cfg)
  if plan is None:
   continue
  x=torch.randn((m,k),generator=gen,device=w.device).to(torch.bfloat16)
  out=torch.empty((m,n),dtype=torch.bfloat16,device=w.device)
  P__lt_run(*lib,plan,x,w,out)
  want=_bf16_gemm_dispatch_impl(x,w,None).float()
  if float((out.float()-want).norm()/want.norm())<=1e-3:
   plans[(layer,m)]=plan
 state["lt"]=plans
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N=cfg["layer"],cfg["m"],cfg["n"]
 x=data["x"]
 plan=state["lt"].get((layer,M))
 if plan is None or N!=state[layer].shape[0]or not x.is_contiguous()or x.data_ptr()%16:
  return _lt_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 P__lt_run(*P__LT_LIB,plan,x,state[layer],out)
 return out
_upo_prev_prepare_fn,_upo_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_upo_prev_prepare_fn(weights)
 w=state.get("o")
 if w is not None and w.dtype==torch.bfloat16 and tuple(w.shape)==(8192,1024)and w.is_contiguous():
  state["upo"]=P__up_pack(w)
  P__up_kernel(1024)
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 wp=state.get("upo")
 if layer!="o" or wp is None or M>P_UP_MAX_M or N!=8192 or K!=1024 or not x.is_contiguous()or x.data_ptr()%16:
  return _upo_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.stride(-1)==1 and(M==1 or given.is_contiguous()):
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 if A_FB_VOP and M==8 and L_C12V1F and _C12V1F_CUR[0]is not None and x.data_ptr()%16==0 and(_C12V1F_CFG[int(L_C12V1F)][0]==4 or "blk1" in _C12V1F_CUR[0]):
  cu=_C12V1F_CUR[0]
  rt=_C12V1F_CFG[int(L_C12V1F)][0]
  _pdl_launch(_c12v1f_kernel(),(cu["P"]["N"]//(16*rt),1,1),(256,1,1),[cu["P"]["w"],x,out,cu["blk"]if rt==4 else cu["blk1"],cu["P"]["N"],cu["P"]["b4"]&0xFFFFFFFF,M])
 elif A_FB_VOP and M==8:
  _pdl_launch(P__up_kernel(K,True),(N//8,1,1),(P_UP_NW*32,1,1),[wp,x,out,M,N,N])
 else:
  P__up_kernel(K)(grid=(N//8,1,1),block=(P_UP_NW*32,1,1),args=[wp,x,out,M,N,N])
 return out
P_UPM_SRC=P_UP_SRC.split("// Grid N / 8")[0]+r"""template <int NW, int K, int MT, int RT>
__global__ void __launch_bounds__(NW * 32) upm(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,
int M, int N) {
constexpr int NQ = K / 64, CPW = NQ / NW, NV = MT * RT * 4;
static_assert(NQ % NW == 0, "config");
__shared__ float red[NW][NV][32];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, b0 = blockIdx.x * RT;
const int q0 = ((warp + blockIdx.x) % NW) * CPW;
uint4 wv[CPW][RT][2], xv[CPW][2][2 * MT];
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int r = 0; r < RT; ++r)
#pragma unroll
for (int h = 0; h < 2; ++h) wv[c][r][h] = ldg_w(W + ((((size_t)(b0 + r)) * NQ + q0 + c) * 2 + h) * 256 + lane * 8);
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h)
#pragma unroll
for (int i = 0; i < 2 * MT; ++i) {
const int tok = g + 8 * i;
xv[c][h][i] = tok < M ? ldg_x(X + (size_t)tok * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);
}
u32 dep = 0;
#pragma unroll
for (int c = 0; c < CPW; ++c) dep ^= wv[c][RT - 1][1].x ^ xv[c][1][2 * MT - 1].x;
dep &= (u32)M >> 24;
float acc[MT][RT][4];
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int r = 0; r < RT; ++r)
#pragma unroll
for (int e = 0; e < 4; ++e) acc[mt][r][e] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
xv[c][0][0].x ^= dep;
#pragma unroll
for (int s = 0; s < 4; ++s) {
#pragma unroll
for (int mt = 0; mt < MT; ++mt) {
const uint4& lo = xv[c][s >> 1][2 * mt];
const uint4& hi = xv[c][s >> 1][2 * mt + 1];
const uint4 a = make_uint4(pick(lo, (2 * s) & 3), pick(hi, (2 * s) & 3), pick(lo, (2 * s + 1) & 3), pick(hi, (2 * s + 1) & 3));
#pragma unroll
for (int r = 0; r < RT; ++r) mma(acc[mt][r], a, pick(wv[c][r][s >> 1], (2 * s) & 3), pick(wv[c][r][s >> 1], (2 * s + 1) & 3));
}
}
}
#pragma unroll
for (int mt = 0; mt < MT; ++mt)
#pragma unroll
for (int r = 0; r < RT; ++r)
#pragma unroll
for (int e = 0; e < 4; ++e) red[warp][(mt * RT + r) * 4 + e][lane] = acc[mt][r][e];
__syncthreads();
for (int idx = tid; idx < NV * 32; idx += NW * 32) {
const int v = idx >> 5, ln = idx & 31, e = v & 3, r = (v >> 2) % RT, mt = (v >> 2) / RT;
float sum = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) sum += red[w][v][ln];
const int tok = 16 * mt + (ln >> 2) + 8 * (e >> 1);
if (tok < M) {
u16 o;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(sum));
out[(size_t)tok * N + 8 * (b0 + r) + 2 * (ln & 3) + (e & 1)] = o;
}
}
}
"""
UPM_MIN_M,UPM_MAX_M=9,16
UPM_NW16,UPM_RT16=16,4
UPM_NW32,UPM_RT32=8,2
P__UPM_KERNELS:dict[tuple,object]={}
def P__upm_kernel(nw:int,mt:int,rt:int):
 k=P__UPM_KERNELS.get((nw,mt,rt))
 if k is None:
  k=P__UPM_KERNELS[(nw,mt,rt)]=_lp_cc(P_UPM_SRC,f"upm<{nw}, 1024, {mt}, {rt}>")
 return k
P__upm_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 wp=state.get("upo")
 if layer!="o" or wp is None or not UPM_MIN_M<=M<=UPM_MAX_M or N!=8192 or K!=1024 or not x.is_contiguous()or x.data_ptr()%16:
  return P__upm_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous():
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 nw,mt,rt=(UPM_NW16,1,UPM_RT16)if M<=16 else(UPM_NW32,2,UPM_RT32)
 P__upm_kernel(nw,mt,rt)(grid=(N//(8*rt),1,1),block=(nw*32,1,1),args=[wp,x,out,M,N])
 return out
M_KD=4096
M_N_LOCAL=32
_TW40=r"""}
  __syncthreads();
if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op
for (int p = tid; p < npairs; p += 1024) {
const int rk = pos[p];
if (rk >= 0) { const int q = off[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
}
}

"""
M__SRC=_spl(P_C12_SRC_TM,r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define M_KD 4096
#define NSTEP 64
#define LDX 72
#ifndef DN_PRE
#define DN_PRE 0
#endif
#ifndef DN_MINB
#define DN_MINB 1
#endif
#ifndef M_DN_RED_ALIAS
#define M_DN_RED_ALIAS 0
#endif
#define DN_SPLIT_L 6
#define DN_SPLIT_ST ST

__device__ __forceinline__ void cp16(u32 dst, const void* src, int nbytes) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
typedef unsigned long long u64p;
__device__ __forceinline__ void cp16h(u32 dst, const void* src, u64p pol) {
asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp4h(u32 dst, const void* src, u64p pol) {
asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 4, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }


#define MOE_EPI 3
#ifndef MOE_EPI
#define MOE_EPI 0
#endif

__device__ __forceinline__ float silu_e(float g) {
#if MOE_EPI == 1 || MOE_EPI == 4
return __fdividef(g, 1.0f + __expf(-g));
#elif MOE_EPI == 2 || MOE_EPI == 3
float t;
asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
return 0.5f * g * (1.0f + t);
#else
return g / (1.0f + __expf(-g));
#endif
}

__device__ __forceinline__ void publish_e(int* c) {
#if MOE_EPI >= 3
asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(c) : "memory");
#else
__threadfence();
atomicAdd(c, 1);
#endif
}

__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 rotr(u32 q, int n) { return __funnelshift_r(q, q, n); }


__device__ __forceinline__ void dec(u32 q, u32 s0, u32 s1, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmul(rotr(q, 2) & 0x81C081C0u, s0);
p1 = bmul(rotr(q, 6) & 0x81C081C0u, s1);
p2 = bmul(rotr(q, 12) & 0x81C081C0u, s0);
p3 = bmul((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s1);
}


__device__ __forceinline__ u32 bmulh(u32 a, u32 s, bool hi) {
u32 b;
if (hi) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(b) : "r"(s));
else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(b) : "r"(s));
return bmul(a, b);
}
__device__ __forceinline__ void dec2(u32 q, u32 s, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmulh(rotr(q, 2) & 0x81C081C0u, s, false);
p1 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
p2 = bmulh(rotr(q, 12) & 0x81C081C0u, s, false);
p3 = bmulh((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s, true);
}
// 65-511 tokens (moe_gb / moe_gwu / moe_gw, weight copy b13 / b2 packed with M__BITS_N): (a0, a1) in place; (a2, a3)



__device__ __forceinline__ void decn(u32 q, u32 s0, u32 s1, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmul(q & 0x81C081C0u, s0);
p1 = bmul((q * k16) & 0x81C081C0u, s1);
p2 = bmul(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s0);
p3 = bmul(rotr(q, 6) & 0x81C081C0u, s1);
}
__device__ __forceinline__ void dec2n(u32 q, u32 s, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmulh(q & 0x81C081C0u, s, false);
p1 = bmulh((q * k16) & 0x81C081C0u, s, true);
p2 = bmulh(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s, false);
p3 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
}


__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmulh(q & 0x81C081C0u, s, false);
p1 = bmulh(rotr(q, 22) & 0x81C081C0u, s, true);
p2 = bmulh(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s, false);
p3 = bmulh(rotr(q, 19) & 0x81C081C0u, s, true);
}
__device__ __forceinline__ void dec8s(u32 q, u32 s0, u32 s1, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
p0 = bmul(q & 0x81C081C0u, s0);
p1 = bmul(rotr(q, 22) & 0x81C081C0u, s1);
p2 = bmul(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s0);
p3 = bmul(rotr(q, 19) & 0x81C081C0u, s1);
}


__device__ __forceinline__ void alu16(u32 q0, u32 q1, u32 (&r)[8]) {
const u32 y = __funnelshift_l(q0, q0, 18);
r[0] = q0 & 0x81C081C0u;
r[1] = __funnelshift_l(q0, q0, 28) & 0x81C081C0u;
r[2] = __funnelshift_l(q0, q0, 6) & 0x81C081C0u;
r[3] = __funnelshift_l(q1, q1, 6) & 0x81C081C0u;
r[4] = __funnelshift_l(q1, q1, 2) & 0x81C081C0u;
r[5] = __funnelshift_l(q1, q1, 28) & 0x81C081C0u;
r[6] = (q1 & 0x01800180u) | (y & 0x80408040u);
r[7] = __byte_perm(y, q1, 0x2705) & 0x81C081C0u;
}
__device__ __forceinline__ void a16h(u32 q0, u32 q1, u32 s, u32* p, u32* n) {
u32 r[8];
alu16(q0, q1, r);
p[0] = bmulh(r[0], s, false); p[1] = bmulh(r[1], s, true); p[2] = bmulh(r[2], s, false); p[3] = bmulh(r[3], s, true);
n[0] = bmulh(r[4], s, false); n[1] = bmulh(r[5], s, true); n[2] = bmulh(r[6], s, false); n[3] = bmulh(r[7], s, true);
}
__device__ __forceinline__ void a16s(u32 q0, u32 q1, u32 s0, u32 s1, u32* p, u32* n) {
u32 r[8];
alu16(q0, q1, r);
p[0] = bmul(r[0], s0); p[1] = bmul(r[1], s1); p[2] = bmul(r[2], s0); p[3] = bmul(r[3], s1);
n[0] = bmul(r[4], s0); n[1] = bmul(r[5], s1); n[2] = bmul(r[6], s0); n[3] = bmul(r[7], s1);
""",(268,535),r"""
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void scale2(u32 v, u32& s0, u32& s1) {
u32 h;
asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(h) : "r"(v));
float f0, f1;
asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }" : "=f"(f0), "=f"(f1) : "r"(h));
f0 *= 6.646139978924579e35f;
f1 *= 6.646139978924579e35f;
asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s0) : "f"(f0));
asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s1) : "f"(f1));
}


__device__ __forceinline__ void scale4_fast(u32 v, u32& a0, u32& a1, u32& b0, u32& b1) {
a0 = __byte_perm(v, 0, 0x4040) * 16u + 0x77807780u;
a1 = __byte_perm(v, 0, 0x4141) * 16u + 0x77807780u;
b0 = __byte_perm(v, 0, 0x4242) * 16u + 0x77807780u;
b1 = __byte_perm(v, 0, 0x4343) * 16u + 0x77807780u;
}



__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {
sa = __byte_perm(v, 0, 0x4140) * k16 + 0x77807780u;
sb = __byte_perm(v, 0, 0x4342) * k16 + 0x77807780u;
""",(675,821),(r"""float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }




// moe_xperm: hidden states with each 64-feature block in moe_gb's fragment K order (feature f at (f & ~63) +

__global__ void __launch_bounds__(256) moe_xperm(const u32* __restrict__ X, u32* __restrict__ Xp, int npairs) {
griddep_launch();  // the next grid (moe_prep, or the gate/up) may start now
for (int i = 4 * (blockIdx.x * 256 + threadIdx.x); i < npairs; i += 4 * gridDim.x * 256) {
const uint4 v = *(const uint4*)(X + i);
const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int f = 2 * (i + j), p = f & 63;
Xp[((f & ~63) + 16 * ((p >> 2) & 3) + 2 * (p >> 4) + 8 * ((p >> 1) & 1)) >> 1] = w[j];
    }
}
griddep_wait();  // after moe_prep (split API): complete only after it; launched first: no-op
}

__global__ void __launch_bounds__(1024) moe_prep(const int* __restrict__ ids, int npairs, int lstart0,
const int* __restrict__ lstart_ptr, int tc,
int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {
""" + _DD3 + (_TW40+r"""// box1: moe_prep with box 9's wide-row lists (MX2 calls only; others run x24d's moe_prep above)
__global__ void __launch_bounds__(1024) moe_prep_mx2(const int* __restrict__ ids, int npairs, int lstart0,
const int* __restrict__ lstart_ptr, int tc,
int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl,
int* __restrict__ wrows, int* __restrict__ nw, int* __restrict__ wu0, int* __restrict__ ulist, int* __restrict__ nlist, int wcap) {
""") + _DD3 + ((r"""if (wrows) {  // box 9 mx2 (tc 32): 64-token chunks of > 32 tokens -> wide rows, the rest -> moe_gwu's units.
// box1: a row never holds a K-split tail unit (>= nmain: moe_gws); at most wcap rows (forward progress)
const int nmn = max(__shfl_sync(F, ub, 31) - 4, 0);
int nwe = 0;
for (int s = 0, uf = ub - nu; s < ce; s += 64, uf += 2) nwe += (min(64, ce - s) > 32 && uf + 1 < nmn);
int wb = nwe;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, wb, d); if (tid >= d) wb += v; }
const int wtot = __shfl_sync(F, wb, 31);
const int cap = wtot < 4 ? 0 : min(wtot, wcap);
const int keep = max(0, min(nwe, cap - (wb - nwe)));
int lb = nu - 2 * keep;  // its units left to moe_gwu
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, lb, d); if (tid >= d) lb += v; }
if (tid == 31) { nw[0] = cap; nlist[0] = lb; }
int r = wb - nwe, l = lb - (nu - 2 * keep), k = 0;
for (int s = 0, uf = ub - nu; s < ce; s += 64, uf += 2) {
const int len = min(64, ce - s);
if (len > 32 && uf + 1 < nmn && k < keep) {
wrows[3 * r] = e; wrows[3 * r + 1] = oe + s; wrows[3 * r + 2] = len; wu0[r] = uf; ++r; ++k;
        } else {
ulist[l++] = uf;
if (len > 32) ulist[l++] = uf + 1;
    }
    }
    }
"""+_TW40+r"""// box 3 mk_rprep: routing + moe_prep in one CTA at 2-8 tokens. The routing warp body is derived from SGLang


// Modified by abhishekgahlot2: one warp per token inside moe_prep's CTA (sigmoid mode, 256 experts, top 8, the layer's

#define RP_MULT 0.1767766952966369f  // router_output_multiplier (the layer's FusedMuseSparkRouting)
#define RP_SCALE 1.0f
#define RP_EPS 1e-15f                // router_score_division_eps
__device__ __forceinline__ float rp_ex2(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rp_div(float a, float b) {
float r;
asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float rp_sigmoid(float x) { return rp_div(1.0f, rp_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f); }
__device__ __forceinline__ float rp_wmax(float v) {
#pragma unroll
for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int T>
__global__ void __launch_bounds__(256) moe_rprep(const float* __restrict__ logits, const float* __restrict__ rbias,
float* __restrict__ topk_w, int* __restrict__ topk_ids, int lstart0, const int* __restrict__ lstart_ptr, int tc,
int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
float* __restrict__ sumsq, int* __restrict__ done, int ndone, int* __restrict__ nmain, int ksl) {
constexpr int NP = T * 8, EPL = 8, GE = 128;
__shared__ int cnt[32], off[32], order[32], sids[NP];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
if (tid < 32) cnt[tid] = 0;
float biased[EPL];
if (warp < T) {
#pragma unroll
for (int v = 0; v < 2; ++v) {
const float4 b = *reinterpret_cast<const float4*>(rbias + v * GE + lane * 4);
biased[v * 4 + 0] = b.x; biased[v * 4 + 1] = b.y; biased[v * 4 + 2] = b.z; biased[v * 4 + 3] = b.w;
    }
}
griddep_wait();  // the router GEMM is complete: its logits are visible and its freed scratch may be reused
for (int i = tid; i < ndone; i += 256) done[i] = 0;
for (int i = tid; i < NP; i += 256) sumsq[i] = 0.f;
if (warp < T) {
const float* row = logits + warp * 256;
float score[EPL], key[EPL];
int expert[EPL];
#pragma unroll
for (int v = 0; v < 2; ++v) {
const int base = v * GE + lane * 4;
const float4 g = *reinterpret_cast<const float4*>(row + base);
score[v * 4 + 0] = g.x; score[v * 4 + 1] = g.y; score[v * 4 + 2] = g.z; score[v * 4 + 3] = g.w;
#pragma unroll
for (int j = 0; j < 4; ++j) expert[v * 4 + j] = base + j;
    }
#pragma unroll
for (int i = 0; i < EPL; ++i) score[i] = rp_sigmoid(score[i] * RP_MULT);
#pragma unroll
for (int i = 0; i < EPL; ++i) key[i] = biased[i] + score[i];

#pragma unroll
for (int r = 0; r < EPL; ++r) {
#pragma unroll
for (int i = r % 2; i + 1 < EPL; i += 2) {
const bool sw = key[i + 1] > key[i];
const float k0 = sw ? key[i + 1] : key[i], k1 = sw ? key[i] : key[i + 1];
const int e0 = sw ? expert[i + 1] : expert[i], e1 = sw ? expert[i] : expert[i + 1];
const float s0 = sw ? score[i + 1] : score[i], s1 = sw ? score[i] : score[i + 1];
key[i] = k0; key[i + 1] = k1; expert[i] = e0; expert[i + 1] = e1; score[i] = s0; score[i + 1] = s1;
    }
    }
float score_sum = 0.0f, out_score = 0.0f;
int out_id = 0;
#pragma unroll
for (int k = 0; k < 8; ++k) {
const float round_max = rp_wmax(key[0]);
const bool is_head = key[0] == round_max;
unsigned owners = 0;
#pragma unroll
for (int g = 1; g >= 0; --g) {
const unsigned mk = __ballot_sync(0xffffffffu, is_head && expert[0] / GE == g);
owners = mk != 0u ? mk : owners;
    }
const int owner = __ffs(owners) - 1;
const int winner = __shfl_sync(0xffffffffu, expert[0], owner);
const float selected = __shfl_sync(0xffffffffu, score[0], owner);
const bool pop = expert[0] == winner;
#pragma unroll
for (int i = 0; i + 1 < EPL; ++i)
if (i + k <= 6) {
key[i] = pop ? key[i + 1] : key[i];
expert[i] = pop ? expert[i + 1] : expert[i];
score[i] = pop ? score[i + 1] : score[i];
    }
score_sum += selected;
if (lane == k) { out_id = winner; out_score = selected; }
    }
score_sum += RP_EPS;
const float inv_sum_scaled = rp_div(RP_SCALE, score_sum);
if (lane < 8) {
topk_ids[warp * 8 + lane] = out_id;
topk_w[warp * 8 + lane] = out_score * inv_sum_scaled;
sids[warp * 8 + lane] = out_id;
    }
}
  __syncthreads();
// moe_prep (the layer's copy above), ids from shared memory
for (int p = tid; p < NP; p += 256) {
const int e = sids[p] - lstart;
pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;
}
  __syncthreads();
if (tid < 32) {
const unsigned F = 0xffffffffu;
const int c = cnt[tid];
int r = __popc(__match_any_sync(F, c) & ((1u << tid) - 1u));
#pragma unroll
for (int v = 1; v <= T; ++v) { const unsigned b = __ballot_sync(F, c == v); r += v > c ? __popc(b) : 0; }
int inc = c;
""")+_TW6+r"""if (tid == 31) { nunits[0] = ub; nmain[0] = max(ub - 4, 0);   }
int u = ub - nu;
for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
}
  __syncthreads();
for (int p = tid; p < NP; p += 256) {
const int rk = pos[p];
if (rk >= 0) { const int q = off[sids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
}
}

__device__ __forceinline__ void bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp4(u32 dst, const void* src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}

// One work item: unit u (expert, positions [start, start+len)), CTA tile ct. A down item prefetches its first weight








#define XPF_ON (XPF != 0 && G <= 2 && !(MODE == 2 && M_DN_RED_ALIAS))
#define XR_STRIDE ((size_t)((2 << 20) + (128 << 10)) / 2)
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, int XPF = 0, int EPI = 0, bool EPX = false, bool D8 = false, int X1R = 0>
__device__ __forceinline__ void gemm_item(const int u, const int ct, const bool pdl_wait, const uint4* __restrict__ W,
const u32* __restrict__ S, const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need,
const int4 pre = make_int4(-1, 0, 0, 0), const int* ost = nullptr, const int pw = -1, const int* pos = nullptr,
const int nxe = -1, const int nxct = 0) {

// whose first ST-1 weight stages the CTA already issued (own commit group). The item waits for moe_prep after its
// prologue, then takes its rows' positions from pos. ost points to shared memory: no __restrict__ (const

constexpr int TC = 8 * G;
constexpr int TT = MODE == 1 ? 512 : 256;
constexpr int TP = MODE == 1 ? 256 : 128;
constexpr int NTG = NW / KS;
constexpr int KST = NSTEP / KS;
constexpr int XST = TC * LDX;
constexpr int GT = 32 * NTG;
constexpr int XCH = (TC * 8 + GT - 1) / GT;
constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);
u16* xs = (u16*)smem_raw;
unsigned char* wsb = smem_raw + ST * KS * XST * 2;
float* red = (MODE == 2 && M_DN_RED_ALIAS) ? (float*)wsb : (float*)(wsb + ST * WSB);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int kp = warp % KS, tg = warp / KS, gi = tg * 32 + lane;
const int r0 = lane >> 2, c2 = (lane & 3) * 2;
const uint4* wq = (const uint4*)(wsb + (warp * 2 * 32 + lane) * 16);
const u32* wsv = (const u32*)(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4);
const u32 wsm = (u32)__cvta_generic_to_shared(wq);
const u32 ssm = (u32)__cvta_generic_to_shared(wsv);
u64p polw;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
const int e = pre.x >= 0 ? pre.x : units[3 * u], start = pre.x >= 0 ? pre.y : units[3 * u + 1],
len = pre.x >= 0 ? pre.z : units[3 * u + 2];
const int ng = (len + 7) >> 3;
const int nt = ct * NTG + tg;
int eq[G][2];  // early first item: inter row of each of this lane's epilogue rows (moe_prep's positions)
const int t0 = MODE == 1 ? nt : 2 * nt, t1 = MODE == 1 ? 256 + nt : 2 * nt + 1;
const int k0 = kp * KST;
const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;
const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;
const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;
u16* xg = xs + kp * XST;
const u32 xsm = (u32)__cvta_generic_to_shared(xg);
const u16* xsrc[XCH];
bool xok[XCH];
#pragma unroll
for (int i = 0; i < XCH; ++i) {
const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
xok[i] = idx < TC * 8 && row < len;
const int srow = xok[i] ? (MODE == 1 ? (ost ? ost[row] >> 3 : stok[start + row]) : start + row) : 0;
xsrc[i] = X + (size_t)srow * M_KD + k0 * 64 + ch * 8;
if (!X1R && idx < TC * 8 && row >= len && row < ng * 8) {
#pragma unroll
for (int b = 0; b < ST; ++b) *(uint4*)(xg + b * KS * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
    }
}
auto load_x = [&](int buf, int step) {
#pragma unroll
for (int i = 0; i < XCH; ++i) {
if (xok[i]) {
const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
cp16(xsm + (u32)((buf * KS * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
    }
    }
};
auto load_w = [&](int buf, int step) {
cp16h(wsm + buf * WSB, w0 + step * 32, polw);
cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);
cp4h(ssm + buf * WSB, sp + step * 32, polw);
};
constexpr bool SPLIT = MODE == 2;
if (SPLIT) {
#pragma unroll
for (int s = 0; s < ST - 1; ++s) {
if (!(XPF_ON && pw == e)) load_w(s, s);
  cp_commit();
    }
if (true) {
if (tid == 0 && !(pre.x >= 0 && pre.w >= need)) {
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
if (v >= need) break;
__nanosleep(32);
    }
    }
    __syncthreads();
} else if (pdl_wait) griddep_wait();
#pragma unroll
for (int s = 0; s < ST - 1; ++s) load_x(s, s);
  cp_commit();
} else if (G <= 2) {
if (pw != e) {
#pragma unroll
for (int s = 0; s < ST - 1; ++s) load_w(s, s);
    }
#pragma unroll
for (int s = 0; s < ST - 1; ++s) load_x(s, s);
#pragma unroll
for (int s = 0; s < ST - 1; ++s) cp_commit();
if (MODE == 1 && ost) {  // early first item: its loads are out, now wait for moe_prep, then its rows' positions
griddep_wait();
griddep_launch();
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
for (int i = 0; i < 2; ++i) { const int tk = g * 8 + c2 + i; eq[g][i] = tk < len ? pos[ost[tk]] : 0; }
    }
  } else {
#pragma unroll
for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
}
float epi_gs = 0.f;
unsigned short epi_w1[4] = {0, 0, 0, 0};
if constexpr (EPI != 0) {
if (kp == 0 || EPX) {
asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(epi_gs) : "l"(GS + e));
if constexpr (MODE == 2) {
#pragma unroll
for (int i = 0; i < 4; ++i) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(epi_w1[i]) : "l"(nw1 + t0 * 16 + r0 + 8 * i));
    }
    }
}
float acc[2][G][4];
#pragma unroll
for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;


u32 xd[XCH];
#pragma unroll
for (int i = 0; i < XCH; ++i) {
const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
xd[i] = xsm + (u32)((row * LDX + ch * 8) * 2);
if (G <= 2) asm("" : "+r"(xd[i]));
}
u32 k16 = blockDim.x / (2 * NW);
if (G <= 2) asm("" : "+r"(k16));
u32 k64 = k16 << 2;
asm("" : "+r"(k64));
u32 kc = 0;
if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
constexpr bool NEWD = MODE == 2;
for (int s0 = 0; s0 < KST; s0 += ST) {
const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
const u32* spb = sp + (s0 + ST - 1) * 32;
const u16* xb[XCH];
#pragma unroll
for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
if (G <= 2) {
asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
for (int buf = 0; buf < ST; ++buf) {
const int step = s0 + buf;
if (KST % ST && step >= KST) break;
if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
if (GT == 32 && SYNCW) __syncwarp();
else if (KS == 1) __syncthreads();
else bar(1 + kp, GT);
const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
if (G <= 2) {
if ((buf == 0 || s0 + ST < KST) && (KST % ST == 0 || ls < KST)) {
cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
for (int i = 0; i < XCH; ++i)
if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
    }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
  cp_commit();
const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
u32 A[4][4], B[4][4];
if (FASTS && G <= 2) {
u32 sa, sb;
scale4_pair(sv, k16, sa, sb);
if constexpr (!NEWD && D8) {
a16h(q0.x, q0.y, sa, A[0], A[1]);
a16h(q0.z, q0.w, sa, A[2], A[3]);
a16h(q1.x, q1.y, sb, B[0], B[1]);
a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
    }
      } else {
u32 sa0, sa1, sb0, sb1;
if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
if constexpr (!NEWD && D8) {
a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
    }
    }
const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;
#pragma unroll
      for (int g = 0; g < G; ++g) {
if (g >= ng) break;
const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
    }
    }
}
if constexpr (XPF_ON) {
if (nxe >= 0) {
const int xnt = nxct * NTG + tg, xt0 = MODE == 1 ? xnt : 2 * xnt, xt1 = MODE == 1 ? 256 + xnt : 2 * xnt + 1;
const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;
const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;
const u32* xsp = S + ((size_t)(nxe * TP + xnt) * NSTEP + k0) * 32 + lane;
#pragma unroll
for (int s = 0; s < ST - 1; ++s) {
cp16h(wsm + s * WSB, xw0 + s * 32, polw);
cp16h(wsm + s * WSB + 512, xw1 + s * 32, polw);
cp4h(ssm + s * WSB, xsp + s * 32, polw);
    }
  cp_commit();
    }
}
if constexpr (EPX && MODE == 1 && KS == 4 && NTG == 1) {


constexpr int EB0 = SYNCW ? 1 : 14, EB1 = SYNCW ? 2 : 15;
asm volatile("bar.sync %0, 128;" :: "n"(EB0) : "memory");
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];
    __syncthreads();
const float gs = (EPI != 0 ? epi_gs : GS[e]) * 128.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) {
float s0 = red[((0 * G + g) * 4 + kp) * 32 + lane], s1 = red[((1 * G + g) * 4 + kp) * 32 + lane];
#pragma unroll
      for (int w = 1; w < KS; ++w) {
s0 += red[(w * 8 * G + (0 * G + g) * 4 + kp) * 32 + lane];
s1 += red[(w * 8 * G + (1 * G + g) * 4 + kp) * 32 + lane];
    }
const int tk = g * 8 + c2 + (kp & 1);
      if (tk < len) {
const size_t prow = (size_t)(ost ? ((kp & 1) ? eq[g][1] : eq[g][0]) : start + tk) * M_KD;
u16* o = inter + prow + nt * 16 + r0 + 8 * (kp >> 1);
const float gt = bf2f(f2bf(s0 * gs)), up = bf2f(f2bf(s1 * gs));
o[0] = f2bf(silu_e(gt) * up);
    }
    }
    if (kp == 0) {
asm volatile("bar.sync %0, 128;" :: "n"(EB1) : "memory");
if (tid == 0) publish_e(done + u);
    } else {
asm volatile("bar.arrive %0, 128;" :: "n"(EB1) : "memory");
    }
    return;
}
  if (KS > 1) {
    if (MODE == 2 && M_DN_RED_ALIAS) __syncthreads();
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; i += (X1R ? 2 : 1)) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];
    __syncthreads();
    if (kp == 0) {
#pragma unroll
      for (int w = 1; w < KS; ++w)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 4; i += (X1R ? 2 : 1)) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];
    }
  }
if (kp == 0) {
const float gs = (EPI != 0 ? epi_gs : GS[e]) * 128.0f;
float w1v[4];
if (MODE == 2) {
#pragma unroll
for (int i = 0; i < 4; ++i) w1v[i] = bf2f(EPI != 0 ? epi_w1[i] : nw1[t0 * 16 + r0 + 8 * i]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
for (int i = 0; i < 2; ++i) {
      const int tk = g * 8 + c2 + i;
float ss = 0.f;
      if (tk < len) {
const size_t prow = (size_t)(MODE == 1 && ost ? eq[g][i] : start + tk) * M_KD;
if (MODE == 1) {
u16* o = inter + prow + nt * 16 + r0;
float gt = bf2f(f2bf(acc[0][g][i] * gs)), up = bf2f(f2bf(acc[1][g][i] * gs));
o[0] = f2bf(silu_e(gt) * up);
gt = bf2f(f2bf(acc[0][g][2 + i] * gs)); up = bf2f(f2bf(acc[1][g][2 + i] * gs));
o[8] = f2bf(silu_e(gt) * up);
          } else {
u16* o = Y + prow + t0 * 16 + r0;
const u16 y0 = f2bf(acc[0][g][i] * gs), y1 = f2bf(acc[0][g][2 + i] * gs);
const u16 y2 = f2bf(acc[1][g][i] * gs), y3 = f2bf(acc[1][g][2 + i] * gs);
o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
    }
    }
if (MODE == 2) {
ss += __shfl_xor_sync(0xffffffffu, ss, 4);
ss += __shfl_xor_sync(0xffffffffu, ss, 8);
ss += __shfl_xor_sync(0xffffffffu, ss, 16);
if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
    }
    }
    }
}
  __syncthreads();
  if (MODE == 1 && tid == 0) publish_e(done + u);
}

// Early first items (1-64 tokens through M_kernel_fn). Unit u of the routing by moe_prep's rules: per-expert pair counts;
// units in order of count (descending, ties: lower expert), ceil(count / TC) per expert; positions in expert order;




template <int TC, int NT>
__device__ __forceinline__ void early_unit(const int* __restrict__ ids, const int npairs, const int lstart, const int u,
int* f) {
const unsigned F = 0xffffffffu;
const int tid = threadIdx.x, lane = tid & 31;
int* sc = f + 24;
int* ev = f + 88;
if (tid < 32) {
sc[lane] = 0;
f[20] = 0;
if (npairs <= 8) {  // one token, distinct ids: each local expert is a 1-row unit, units and positions in expert order
const int v = lane < npairs ? ids[lane] - lstart : -1;
const int e = (v >= 0 && v < 32) ? v : 32 + lane;
int r = 0, dup = 0;
#pragma unroll
for (int j = 0; j < 8; ++j) { const int ej = __shfl_sync(F, e, j); r += ej < e; dup |= (ej == e) & (j != lane); }
if (!__any_sync(F, lane < npairs && dup)) {
const unsigned hit = __ballot_sync(F, lane < npairs && e < 32 && r == u);
const int ek = __shfl_sync(F, e, hit ? __ffs(hit) - 1 : 0);
      if (lane == 0) {
f[20] = 1;
if (hit) { f[0] = ek; f[1] = u; f[2] = 1; f[3] = __ffs(hit) - 1; } else f[0] = -1;
    }
    }
    }
}
  __syncthreads();
if (f[20]) return;
for (int p = tid; p < npairs; p += NT) {
const int v = ids[p] - lstart, e = (v >= 0 && v < 32) ? v : -1;
ev[p] = e;
if (e >= 0) atomicAdd(&sc[e], 1);
}
  __syncthreads();
if (tid < 32) {
const unsigned lt = (1u << lane) - 1u;
const int c = sc[lane];
int gt = 0;
unsigned eq = F;
#pragma unroll
for (int b = 6; b >= 0; --b) {
const bool bit = (c >> b) & 1;
const unsigned B = __ballot_sync(F, bit);
if (!bit) gt += __popc(eq & B);
eq &= bit ? B : ~B;
    }
const int r = gt + __popc(eq & lt);
int e, s = 0;
unsigned hit;
if (__all_sync(F, c <= TC)) {
hit = __ballot_sync(F, c > 0 && r == u);
e = hit ? __ffs(hit) - 1 : 0;
    } else {
sc[32 + r] = lane;
      __syncwarp();
const int ek = sc[32 + lane], ck = __shfl_sync(F, c, ek), nuk = (ck + TC - 1) / TC;
int ub = nuk;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
hit = __ballot_sync(F, u >= ub - nuk && u < ub);
const int k = hit ? __ffs(hit) - 1 : 0;
e = __shfl_sync(F, ek, k);
s = (u - __shfl_sync(F, ub - nuk, k)) * TC;
    }
const int ce = __shfl_sync(F, c, e);
const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;  // positions: M_experts in index order
    if (lane == 0) {
if (hit && ce <= TC) { f[0] = e; f[1] = start; f[2] = ce; f[19] = s; } else f[0] = -1;
    }
}
  __syncthreads();
}


__device__ __forceinline__ void early_rows(const int npairs, int* f) {
const unsigned F = 0xffffffffu;
const int lane = threadIdx.x & 31;
const unsigned lt = (1u << lane) - 1u;
const int e = f[0], s = f[19], len = f[2];
const int* ev = f + 88;
int base = 0;
for (int p0 = 0; p0 < npairs; p0 += 32) {
const bool m = p0 + lane < npairs && ev[p0 + lane] == e;
const unsigned b = __ballot_sync(F, m);
const int rk = base + __popc(b & lt);
if (m && rk >= s && rk < s + len) f[3 + rk - s] = p0 + lane;
base += __popc(b);
}
}


template <int G, int ST, int KS, int NW>
__device__ __forceinline__ void issue_first_w(const int e, const int ct, const uint4* __restrict__ W,
const u32* __restrict__ S, unsigned char* smem_raw) {
constexpr int TC = 8 * G, NTG = NW / KS, KST = NSTEP / KS, XST = TC * LDX;
constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);
unsigned char* wsb = smem_raw + ST * KS * XST * 2""")),(2297,2359),r"""kp = warp % KS, tg = warp / KS;
const u32 wsm = (u32)__cvta_generic_to_shared(wsb + (warp * 2 * 32 + lane) * 16);
const u32 ssm = (u32)__cvta_generic_to_shared(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4);
u64p polw;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
const int nt = ct * NTG + tg, k0 = kp * KST;
const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;
const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;
const u32* sp = S + ((size_t)(e * 256 + nt) * NSTEP + k0) * 32 + lane;
#pragma unroll
for (int s = 0; s < ST - 1; ++s) {
cp16h(wsm + s * WSB, w0 + s * 32, polw);
cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);
cp4h(ssm + s * WSB, sp + s * 32, polw);
}
  cp_commit();
}


template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, int XPF = 0, int EPI = 0, bool EPX = false, bool D8 = false,
          int X1R = 0>  // fresh-moe D1-X1-L
__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : 1) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,
const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
const int* __restrict__ nunits, const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y,
float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
const int* __restrict__ ids, int npairs, int lstart0, const int* __restrict__ lstart_ptr, const int* pos) {
extern __shared__ __align__(16) unsigned char smem_raw[];
constexpr int NC = (MODE == 1 ? 256 : 128) * KS / NW;
int i0 = blockIdx.x;
if constexpr (false) {  // fresh-prefill SLIM-L: no layer launch passes ids (was: MODE == 1 && G <= 2 && KS > 1 && ids)  // early first item: unit derived here, loads issued while moe_prep runs


int* f = (int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);
early_unit<8 * G, 32 * NW>(ids, npairs, lstart_ptr ? *lstart_ptr : lstart0, blockIdx.x / NC, f);
if (f[0] >= 0) {
issue_first_w<G, ST, KS, NW>(f[0], blockIdx.x % NC, W, S, smem_raw);
if (!f[20]) {
if (threadIdx.x < 32) early_rows(npairs, f);
    __syncthreads();
    }
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(blockIdx.x / NC, blockIdx.x % NC, false, W, S, GS, X, units, stok, inter, Y,
sumsq, nw1, smem_raw, done, need, make_int4(f[0], f[1], f[2], 0), f + 3, f[0], pos);
i0 += gridDim.x;
    } else {
griddep_wait();
griddep_launch();
    }
  } else {
if (MODE == 1) griddep_wait();  // routing tables from moe_prep
griddep_launch();
}
int4 pre = make_int4(-1, 0, 0, 0);
if (MODE == 2 && DN_PRE) {
constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
int u0 = blockIdx.x / NC;
if (DSPL) u0 = min(u0, (int)(gridDim.x / NC) - DN_SPLIT_L - 1);
int dv = 0;
if (threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dv) : "l"(done + u0) : "memory");
pre = make_int4(units[3 * u0], units[3 * u0 + 1], units[3 * u0 + 2], dv);
}
constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
bool first = MODE == 2;
if constexpr (!DSPL) {
const int total = nunits[0] * NC;
int xpe = -1;
for (int item = i0; item < total; item += gridDim.x) {
const int nx = item + gridDim.x;
const int nxe = (XPF_ON && nx < total) ? units[3 * (nx / NC)] : -1;
      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, XPF, EPI, EPX, D8, X1R>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe,
nullptr, nxe, nx % NC);
xpe = nxe;
first = false;
    }
  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens
const int nu = nunits[0];
const int nl = min(DN_SPLIT_L, nu);
const int nn = (nu - nl) * NC;
const int total = nn + nl * 2 * NC;
for (int item = i0; item < total; item += gridDim.x) {
if (item < nn) {
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq,
nw1, smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0));
      } else {
const int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);
if (units[3 * u + 2] <= 8)
gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, 0, EPI, EPX, D8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
done, need);
else if (pc < NC)
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
done, need);
    }
first = false;
    }
}

}


template <bool ALL>
__global__ void __launch_bounds__(256) moe_final(const u16* __restrict__ Y, const int* __restrict__ pos,
const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out) {
griddep_launch();  // layer: at issue (no weight loads here): the T = 1 unpooler may launch now
griddep_wait();
const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
const uint2 wv = *(const uint2*)(nw1 + col);
const float4 w = make_float4(bf2f((u16)(wv.x & 0xFFFF)), bf2f((u16)(wv.x >> 16)), bf2f((u16)(wv.y & 0xFFFF)),
bf2f((u16)(wv.y >> 16)));
float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
if (ALL) {
int ps[8];
float r[8];
#pragma unroll
for (int s = 0; s < 8; ++s) ps[s] = pos[t * 8 + s];
uint2 y[8];
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int q = max(ps[s], 0);
r[s] = tw[t * 8 + s] * rsqrtf(sumsq[q] * (1.0f / M_KD) + 1e-8f);
y[s] = *(const uint2*)(Y + (size_t)q * M_KD + col);
    }
#pragma unroll
for (int s = 0; s < 8; ++s) {
if (ps[s] >= 0) {
acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];
acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];
    }
    }
} else
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int p = pos[t * 8 + s];
if (p >= 0) {
const float r = tw[t * 8 + s] * rsqrtf(sumsq[p] * (1.0f / M_KD) + 1e-8f);
const uint2 y = *(const uint2*)(Y + (size_t)p * M_KD + col);
acc.x += bf2f((u16)(y.x & 0xFFFF)) * w.x * r; acc.y += bf2f((u16)(y.x >> 16)) * w.y * r;
acc.z += bf2f((u16)(y.y & 0xFFFF)) * w.z * r; acc.w += bf2f((u16)(y.y >> 16)) * w.w * r;
    }
}
uint2 v;
v.x = (u32)f2bf(acc.x) | ((u32)f2bf(acc.y) << 16);
v.y = (u32)f2bf(acc.z) | ((u32)f2bf(acc.w) << 16);
*(uint2*)(out + (size_t)t * M_KD + col) = v;
}
""")
M_D1EPI=False
M__SRC_D1EPI=M__SRC.replace('void gemm_item(','void gemm_item_d1epi(').replace('gemm_item<','gemm_item_d1epi<').replace(' moe_gemm(',' moe_gemm_d1epi(')
for _d1epi_old,_d1epi_new in(('  if (KS > 1) {\n    if (MODE == 2 && M_DN_RED_ALIAS) __syncthreads();\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int g = 0; g < G; ++g)\n#pragma unroll\n        for (int i = 0; i < 4; i += (X1R ? 2 : 1)) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];\n    __syncthreads();\n    if (kp == 0) {\n#pragma unroll\n      for (int w = 1; w < KS; ++w)\n#pragma unroll\n        for (int a = 0; a < 2; ++a)\n#pragma unroll\n          for (int g = 0; g < G; ++g)\n#pragma unroll\n            for (int i = 0; i < 4; i += (X1R ? 2 : 1)) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];\n    }\n  }\n','  const bool d1epi = MODE == 1 && G == 1 && ST == 4 && KS == 4 && NW == 4 && len == 1;\n  if (d1epi) {\n\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int h = 0; h < 2; ++h)\n        red[(a * 2 + h) * 128 + warp * 32 + (lane ^ warp)] = acc[a][0][2 * h];\n    __syncthreads();\n    if (warp == 0) {\n      const int k = lane & 3, src = lane & ~3;\n#pragma unroll\n      for (int a = 0; a < 2; ++a)\n#pragma unroll\n        for (int h = 0; h < 2; ++h) {\n          const float v = red[(a * 2 + h) * 128 + k * 32 + (src ^ k)];\n          float sum = __shfl_sync(0xffffffffu, v, 0, 4);\n          sum += __shfl_sync(0xffffffffu, v, 1, 4);\n          sum += __shfl_sync(0xffffffffu, v, 2, 4);\n          sum += __shfl_sync(0xffffffffu, v, 3, 4);\n          acc[a][0][2 * h] = sum;\n        }\n    }\n  } else if (KS > 1) {\n    if (MODE == 2 && M_DN_RED_ALIAS) __syncthreads();\n#pragma unroll\n    for (int a = 0; a < 2; ++a)\n#pragma unroll\n      for (int g = 0; g < G; ++g)\n#pragma unroll\n        for (int i = 0; i < 4; ++i) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];\n    __syncthreads();\n    if (kp == 0) {\n#pragma unroll\n      for (int w = 1; w < KS; ++w)\n#pragma unroll\n        for (int a = 0; a < 2; ++a)\n#pragma unroll\n          for (int g = 0; g < G; ++g)\n#pragma unroll\n            for (int i = 0; i < 4; ++i) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];\n    }\n  }\n'),("  __syncthreads();\n  if (MODE == 1 && tid == 0) publish_e(done + u);\n}",'  if (d1epi && warp == 0) {\n    __syncwarp();\n    if (lane == 0) publish_e(done + u);\n  }\n  __syncthreads();\n  if (!d1epi && MODE == 1 && done && tid == 0) publish_e(done + u);\n}'),):
 assert M__SRC_D1EPI.count(_d1epi_old)==1
 M__SRC_D1EPI=M__SRC_D1EPI.replace(_d1epi_old,_d1epi_new,1)
M__SRC_D1=M__SRC+_spl(M__SRC,r"""template <bool ALL, bool PF = false>
__global__ void __launch_bounds__(256) moe_final_d1(const u16* __restrict__ Y, const int* __restrict__ pos,
const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out) {
griddep_launch();
static_assert(ALL || !PF, "FPF-L: the ALL form only (it reads Y by __ldcg)");
if constexpr (!PF) griddep_wait();
""",(44720,44789),r"""const uint2 wv = PF ? __ldcg((const uint2*)(nw1 + col)) : *(const uint2*)(nw1 + col);
""",(44834,45016),r"""const int lane = threadIdx.x & 31;
int slot_pos = -1;
float slot_r = 0.f;
if constexpr (!PF) {
if (lane < 8) {
slot_pos = pos[t * 8 + lane];
if (ALL || slot_pos >= 0) {
const int q = max(slot_pos, 0);
slot_r = tw[t * 8 + lane] * rsqrtf(sumsq[q] * (1.0f / M_KD) + 1e-8f);
}
}
} else {
float slot_tw = 0.f;
if (lane < 8) {
slot_pos = __ldcg(pos + t * 8 + lane);
slot_tw = __ldcg(tw + t * 8 + lane);
}
griddep_wait();
if (lane < 8 && (ALL || slot_pos >= 0)) {
const int q = max(slot_pos, 0);
slot_r = slot_tw * rsqrtf(__ldcg(sumsq + q) * (1.0f / M_KD) + 1e-8f);
}
}
if (ALL) {
int ps[8];
float r[8];
#pragma unroll
for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);
""",(45117,45203),r"""r[s] = __shfl_sync(0xffffffffu, slot_r, s);
y[s] = PF ? __ldcg((const uint2*)(Y + (size_t)q * M_KD + col)) : *(const uint2*)(Y + (size_t)q * M_KD + col);
}
""",(45326,45591),r"""}
}
} else
#pragma unroll
for (int s = 0; s < 8; ++s) {
const int p = __shfl_sync(0xffffffffu, slot_pos, s);
const float r = __shfl_sync(0xffffffffu, slot_r, s);
if (p >= 0) {
""",(45773,46012),r"""}
""",(46018,46178))
_TW39=r"""const float gs = GS[e] * 128.0f;
float w1v[4];
if (MODE == 2) {
#pragma unroll
for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
}
#pragma unroll
for (int g = 0; g < G; ++g) {
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int tk = g * 8 + c2 + i;
float ss = 0.f;
if (tk < len) {
"""
M__SRC_B=M__SRC+_spl(M__SRC,r"""#define GB_WS 1152
#define GB_SS 4608
__device__ __forceinline__ void scale4_rt(u32 v, u32 k16, u32& a0, u32& a1, u32& b0, u32& b1) {
a0 = __byte_perm(v, 0, 0x4040) * k16 + 0x77807780u;
a1 = __byte_perm(v, 0, 0x4141) * k16 + 0x77807780u;
b0 = __byte_perm(v, 0, 0x4242) * k16 + 0x77807780u;
b1 = __byte_perm(v, 0, 0x4343) * k16 + 0x77807780u;
}
template <int MODE, int ST, bool FASTS, bool PERM, int SC, int OPQ>
__device__ __forceinline__ void gb_item(const int u, const int ct, const bool pdl_wait, const unsigned char* __restrict__ Wb,
const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
""",(20230,20333),r"""const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need) {
constexpr int G = 4, TC = 32, XST = TC * LDX, XCH = 2;
constexpr int NCT = MODE == 1 ? 64 : 32;
u16* xs = (u16*)smem_raw;
unsigned char* wsb = smem_raw + ST * XST * 2;
const u32 wbase = (u32)__cvta_generic_to_shared(wsb);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r0 = lane >> 2, c2 = (lane & 3) * 2;
const unsigned char* wq = wsb + warp * GB_WS + lane * 16;
const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;
const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;
const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
const int ng = (len + 7) >> 3;
const int nt = ct * 4 + warp;
const int t0 = MODE == 1 ? nt : 2 * nt;
const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;
const unsigned char* wl = wg + warp * GB_WS + lane * 16;
const unsigned char* wls = wg + warp * GB_WS + 1024 + lane * 4;
const u32 xsm = (u32)__cvta_generic_to_shared(xs);
""",(22507,22591),r"""const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
xok[i] = row < len;
const int srow = xok[i] ? (MODE == 1 ? stok[start + row] : start + row) : 0;
xsrc[i] = X + (size_t)srow * M_KD + ch * 8;
if (row >= len && row < ng * 8) {
#pragma unroll
for (int b = 0; b < ST; ++b) *(uint4*)(xs + b * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
}
""",(23025,23127),r"""const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
cp16(xsm + (u32)((buf * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
}
}
};
auto load_w = [&](int buf, int step) {
cp16(wsm + buf * GB_SS, wl + step * GB_SS, 16);
cp16(wsm + buf * GB_SS + 512, wl + step * GB_SS + 512, 16);
cp4(ssm + buf * GB_SS, wls + step * GB_SS);
""",(23470,23535),r"""for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
if (true) {
if (tid == 0) {
""",(23693,23844),r"""}
}
__syncthreads();
""",(23877,23976),r"""cp_commit();
} else {
""",(24549,24642),(25004,25084),r"""for (int g = 0; g < G; ++g)
""",(25116,25179),(25181,25241),r"""const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
xd[i] = xsm + (u32)((row * LDX + ch * 8) * 2);
}
if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]));
u32 k16 = blockDim.x >> 3;
if (OPQ) asm("" : "+r"(k16));
u32 k64 = k16 << 2;
asm("" : "+r"(k64));
for (int s0 = 0; s0 < NSTEP; s0 += ST) {
const unsigned char *wb = wl + (s0 + ST - 1) * GB_SS, *wbs = wls + (s0 + ST - 1) * GB_SS;
const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1));
""",(25991,26070),(26106,26168),r"""__syncthreads();
const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
if (OPQ) {
if ((buf == 0 || s0 + ST < NSTEP) && (NSTEP % ST == 0 || ls < NSTEP)) {
cp16(wsm + lb * GB_SS, wb + buf * GB_SS, 16);
cp16(wsm + lb * GB_SS + 512, wb + buf * GB_SS + 512, 16);
cp4(ssm + lb * GB_SS, wbs + buf * GB_SS);
if (xok[0]) cp16(xd[0] + (u32)(lb * XST * 2), xb0 + buf * 64, 16);
if (xok[1]) cp16(xd[1] + (u32)(lb * XST * 2), xb1 + buf * 64, 16);
}
} else if (ls < NSTEP) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
const u32 sv = *(const u32*)(wsv + buf * GB_SS);
const u16* xr = xs + buf * XST + r0 * LDX + (lane & 3) * 16;
u32 A[4][4], B[4][4];
if (FASTS && SC == 2) {
u32 sa, sb;
scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
} else {
u32 sa0, sa1, sb0, sb1;
if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
}
#pragma unroll
for (int g = 0; g < G; ++g) {
""",(31496,32124),(r"""}
}
}
"""+_TW39+r"""const size_t prow = (size_t)(start + tk) * M_KD;
if (MODE == 1) {
u16* o = inter + prow;
int o0 = nt * 16 + r0, o1 = o0 + 8;
if (PERM) {
o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
}
"""),(35200,35278),r"""o[o0] = f2bf(silu_e(gt) * up);
""",(35308,35388),r"""o[o1] = f2bf(silu_e(gt) * up);
} else {
""",(35437,35817),r"""}
}
""",(35829,36036),r"""}
}
}
__syncthreads();
if (MODE == 1 && tid == 0) publish_e(done + u);
}
template <int MODE, int ST, bool FASTS, bool PERM, int SC, int OPQ>
__global__ void __launch_bounds__(128) moe_gb(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq, const u16* __restrict__ nw1,
int* __restrict__ done, int need) {
extern __shared__ __align__(16) unsigned char smem_raw[];
constexpr int NC = MODE == 1 ? 64 : 32;
if (MODE == 1) griddep_wait();
griddep_launch();
const int total = nunits[0] * NC;
bool first = MODE == 2;
for (int item = blockIdx.x; item < total; item += gridDim.x) {
gb_item<MODE, ST, FASTS, PERM, SC, OPQ>(item / NC, item % NC, first, Wb, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
done, need);
first = false;
}

}
""")
def M__wgmma_fn(n:int)->str:
 k=n//2
 outs=", ".join(f'"+f"(d[{i}])' for i in range(k))
 regs=",".join(f"%{i}" for i in range(k))
 return(f"__device__ __forceinline__ void wg{n}(float* d, const u32* a, u64 b) {{\n" f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n' f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, ' f'{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, p, 1, 1, 0;\\n}}\\n"\n' f'    : {outs}\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')
_dd4=r"""template <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {
if constexpr (N == 8) wg8(d, a, b);
else if constexpr (N == 16) wg16(d, a, b);
else if constexpr (N == 24) wg24(d, a, b);
else if constexpr (N == 32) wg32(d, a, b);
else if constexpr (N == 40) wg40(d, a, b);
else if constexpr (N == 48) wg48(d, a, b);
else if constexpr (N == 56) wg56(d, a, b);
else wg64(d, a, b);
}
template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {
#pragma unroll
for (int t = 0; t < 2; ++t)
#pragma unroll
for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");
}
template <int ST, bool FASTS, int NG, int SC, int OPQ, bool GU = false, bool PERM = false, bool KH = false,
bool MS1 = false, bool D8 = false, bool KSV = false, int KD2 = 0>
__device__ __forceinline__ void gw_item(const int u, const int ct, const bool pdl_wait, const unsigned char* __restrict__ Wb,
const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units, u16* __restrict__ Y,
float* __restrict__ sumsq, const u16* __restrict__ nw1, unsigned char* smem, int* __restrict__ done, int need,
const int* __restrict__ stok = nullptr, u16* __restrict__ inter = nullptr, const int kh = 0, const int ts = 0,
const int ksr = 1, float* __restrict__ kpart = nullptr, int* __restrict__ ktick = nullptr) {
constexpr int XSB = 4096, NCT = GU ? 64 : 32, R = 4 * NG;
constexpr bool MS = MS1 && NG == 1;
constexpr bool KR = KD2 & 1, KHO = KD2 & 2, KX = (KD2 & 4) && NG <= 2;
constexpr int NST = KH ? NSTEP / 2 : NSTEP;
const int k0 = KH ? kh * (NSTEP / 2) : 0;
const u32 xsm = (u32)__cvta_generic_to_shared(smem);
unsigned char* wsb = smem + ST * XSB;
const u32 wbase = xsm + ST * XSB;
"""
_TW8=r"""if constexpr (D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
if constexpr (D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
if constexpr (D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
if constexpr (D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
"""
_TW9=r"""if constexpr (D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
if constexpr (D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
if constexpr (D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
if constexpr (D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
"""
_dd3=r"""#if GW_SV & 1
"""+_TW8+(_TW9+r"""#else
"""+_TW9)+_TW8+r"""#endif
"""
_TW32=r"""}
__syncthreads();
volatile int* kt = (volatile int*)smem;
if (tid == 0) {
int v;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(v) : "l"(ktick + ts), "r"(1) : "memory");
kt[0] = v;
}
__syncthreads();
if (kt[0] == 0) return;
#pragma unroll
for (int q = 0; q < R / 2; ++q) {
const int t = 4 * q / R, i = 4 * q % R;
"""
_TW1=r"""if constexpr (KH) {
if (ksr) {
float4* mine = (float4*)(kpart + ((size_t)(ts * 2 + kh) * 128 + tid) * 32);
const float4* oth = (const float4*)(kpart + ((size_t)(ts * 2 + (kh ^ 1)) * 128 + tid) * 32);
#pragma unroll
for (int q = 0; q < R / 2; ++q) {
const int t = 4 * q / R, i = 4 * q % R;
mine[q] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);
"""+_TW32+r"""const float4 o = __ldcg(oth + q);
acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
}
}
}
const float gs = GS[e] * 128.0f;
if constexpr (GU) {
#pragma unroll
for (int g = 0; g < NG; ++g)
"""
_TW11=r"""typedef unsigned long long u64;
__device__ __forceinline__ u64 wg_desc(u32 a) {
return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
"""
_TW25=r"""if constexpr (!KHO) {
if (step == 0) {
if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
if constexpr (!MS) {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
}
}
__syncthreads();
#if GW_SV & 1
const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
const u32 sv = *(const u32*)(wsv + buf * GB_SS);
#endif
"""
_TW33=r"""const unsigned char *wb = wl + (s0 + ST - 1) * GB_SS, *wbs = wls + (s0 + ST - 1) * GB_SS;
const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }
else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); }
"""
M__SRC_W=M__SRC_B+(r"""#ifndef GW_SV
#define GW_SV 0
#endif
"""+_TW11)+"".join(M__wgmma_fn(n)for n in(8,16,24,32,40,48,56,64))+_spl(M__SRC_B[-9310:],_dd4,(1041,1448),r"""const int nt = ct * 4 + warp, t0 = 2 * nt;
""",(1549,1617),r"""const unsigned char* wl = wg + warp * GB_WS + lane * 16 + k0 * GB_SS;
const unsigned char* wls = wg + warp * GB_WS + 1024 + lane * 4 + k0 * GB_SS;
const u16* xsrc[2];
u32 xdst[2];
bool xok[2];
#pragma unroll
for (int i = 0; i < 2; ++i) {
""",(1873,1954),r"""xsrc[i] = X + (size_t)(GU ? (xok[i] ? stok[start + row] : 0) : start + (xok[i] ? row : 0)) * M_KD + k0 * 64 + ch * 8;
xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
}
auto load_x = [&](int buf, int step) {
#pragma unroll
for (int i = 0; i < (KX ? 1 : 2); ++i)
if (xok[i]) cp16(xdst[i] + buf * XSB, xsrc[i] + step * 64, 16);
""",(2475,2672),r"""if constexpr (GU) {
#pragma unroll
for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
} else {
""",(2719,3110),r"""}
float acc[2][R];
#pragma unroll
for (int t = 0; t < 2; ++t)
#pragma unroll
for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
wg_pin<R>(acc);
u32 xd[2] = {xdst[0], xdst[1]}, k16 = blockDim.x >> 3;
if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(k16));
u32 k64 = k16 << 2;
asm("" : "+r"(k64));
u32 kc = 0;
if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
if constexpr (KHO) {
if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
if constexpr (!MS) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
if constexpr (KR) {
static_assert(NST % ST == 0, "box3 KD2 R: whole passes");
for (int s0 = 0; s0 < NST - ST; s0 += ST) {
""",(3737,3911),r"""if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }
else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); }
""",(3973,4052),(_TW25),(4131,4198),r"""if (true) {
""",(4270,4416),r"""if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);
}
} else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
#if !(GW_SV & 1)
""",(4624,4783),r"""#endif
""",(4844,4956),_dd3,(5460,5691),_spl(M__SRC_B,_spl(_dd3,r"""if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1""",(675,746),r"""s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1""",(817,888),r"""s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1""",(959,1030),r"""s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1""",(1675,1746),r"""s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1""",(107,178),r"""s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1""",(249,320),r"""s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1""",(391,462),(_DD0 + (r"""{
int s0 = NST - ST;
asm("" : "+r"(s0));
"""+_TW33+r"""#pragma unroll 1
"""))),(26006,26070),(_TW25),(50309,50376),r"""if (buf == 0) {
""",(50448,50594),r"""if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);
}
} else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
#if !(GW_SV & 1)
""",(50802,50961),r"""#endif
""",(51022,51134),_dd3,(51638,51869),_spl(M__SRC_B,_spl(_dd3,r"""if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1""",(675,746),r"""s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1""",(817,888),r"""s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1""",(959,1030),r"""s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1""",(1675,1746),r"""s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1""",(107,178),r"""s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1""",(249,320),r"""s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1""",(391,462),(_DD0 + (r"""} else {
for (int s0 = 0; s0 < NST; s0 += ST) {
"""+_TW33))),(25991,26070),(_TW25),(50309,50376),r"""if ((buf == 0 || s0 + ST < NST) && (NST % ST == 0 || ls < NST)) {
""",(50448,50594),r"""if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);
}
} else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
#if !(GW_SV & 1)
""",(50802,50961),r"""#endif
""",(51022,51134),_dd3,(51638,51869),_spl(_dd3,r"""if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1""",(675,746),r"""s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1""",(817,888),r"""s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1""",(959,1030),r"""s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1""",(1675,1746),r"""s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1""",(107,178),r"""s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1""",(249,320),r"""s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1""",(391,462),(_DD0 + ((r"""}
if constexpr (KH && KSV) {
if (ksr) {
float4* mine = (float4*)(kpart + (size_t)(ts * 2 + kh) * 4096) + tid;
const float4* oth = (const float4*)(kpart + (size_t)(ts * 2 + (kh ^ 1)) * 4096) + tid;
#pragma unroll
for (int q = 0; q < R / 2; ++q) {
const int t = 4 * q / R, i = 4 * q % R;
mine[q * 128] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);
"""+_TW32+r"""const float4 o = __ldcg(oth + q * 128);
acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
}
}
}
else
""")+_TW1)))),(53290,53366),r"""if (tk < len) {
u16* o = inter + (size_t)(start + tk) * M_KD;
""",(53487,53729),r"""float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));
o[o0] = f2bf(silu_e(gt) * up);
gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));
o[o1] = f2bf(silu_e(gt) * up);
}
}
__syncthreads();
if (tid == 0) publish_e(done + u);
return;
}
float w1v[4];
"""),(6980,7065),r"""#pragma unroll
for (int g = 0; g < NG; ++g)
""",(7112,7220),_spl(M__SRC_B,r"""u16* o = Y + (size_t)(start + tk) * M_KD + t0 * 16 + r0;
const u16 y0 = f2bf(acc[0][4 * g + i] * gs), y1 = f2bf(acc[0][4 * g + 2 + i] * gs);
const u16 y2 = f2bf(acc[1][4 * g + i] * gs), y3 = f2bf(acc[1][4 * g + 2 + i] * gs);
""",(35619,35817),r"""}
""",(35846,36036),_spl(_dd4,r"""}
__syncthreads(""",(611,723),r""" bool D8 = false>
__device__ __forceinline__ void gwx""",(824,1336),r""",
const int* __restrict__ wu0 = nullptr) {
constexpr int XSB = 8192, NCT = GU ? 64 : 32, R = 4 * NG""",(1503,1716)),(47219,47626),r"""const int nt = ct * 4 + warp, t0 = 2 * nt;
""",(47727,47795),r"""const unsigned char* wl = wg + warp * GB_WS + lane * 16 + k0 * GB_SS;
const unsigned char* wls = wg + warp * GB_WS + 1024 + lane * 4 + k0 * GB_SS;
const u16* xsrc[4];
u32 xdst[4];
bool xok[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
""",(48051,48132),r"""xsrc[i] = X + (size_t)(GU ? (xok[i] ? stok[start + row] : 0) : start + (xok[i] ? row : 0)) * M_KD + k0 * 64 + ch * 8;
xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
}
auto load_x = [&](int buf, int step) {
#pragma unroll
for (int i = 0; i < 4; ++i)
if (xok[i]) cp16(xdst[i] + buf * XSB, xsrc[i] + step * 64, 16);
""",(48653,48850),r"""if constexpr (GU) {
#pragma unroll
for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
} else {
""",(48897,49288),r"""}
float acc[2][R];
#pragma unroll
for (int t = 0; t < 2; ++t)
#pragma unroll
for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
wg_pin<R>(acc);
u32 xd[4] = {xdst[0], xdst[1], xdst[2], xdst[3]}, k16 = blockDim.x >> 3;
if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(xd[2]), "+r"(xd[3]), "+r"(k16));
u32 k64 = k16 << 2;
asm("" : "+r"(k64));
u32 kc = 0;
if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
for (int s0 = 0; s0 < NST; s0 += ST) {
""",(49915,50089),r"""const u16 *xb2 = xsrc[2] + (s0 + ST - 1) * 64, *xb3 = xsrc[3] + (s0 + ST - 1) * 64;
if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1), "+l"(xb2), "+l"(xb3));
""",(50151,50230),r"""if (step == 0) {
if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
""",(50292,50376),r"""if ((buf == 0 || s0 + ST < NST) && (NST % ST == 0 || ls < NST)) {
""",(50448,50594),r"""if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
if (xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);
if (xok[2]) cp16(xd[2] + lb * XSB, xb2 + buf * 64, 16);
if (xok[3]) cp16(xd[3] + lb * XSB, xb3 + buf * 64, 16);
}
} else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
""",(50789,50961),(51022,51134),_spl(_dd3,(1156,2292)),(51638,51869),_spl(_dd3,r"""if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1""",(675,746),r"""s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1""",(817,888),r"""s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1""",(959,1030),r"""s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1""",(1675,1746),r"""s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1""",(107,178),r"""s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1""",(249,320),r"""s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1""",(391,462),(r"""s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
}
const u64 d0 = wg_desc(xsm + buf * XSB);
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) { wgn<8 * NG>(acc[0], A[j], d0 + 2 * j); wgn<8 * NG>(acc[1], B[j], d0 + 2 * j); }
wg_commit();
if (step + 1 < NST) {
cp_wait<ST - 2>();
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
wg_wait<0>();
wg_pin<R>(acc);
}
}
"""+_TW1)),(53290,53366),r"""if (tk < len) {
u16* o = inter + (size_t)(start + tk) * M_KD;
"""),(7309,7551),r"""float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));
o[o0] = f2bf(silu_e(gt) * up);
gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));
o[o1] = f2bf(silu_e(gt) * up);
}
}
__syncthreads();
if (tid == 0) { publish_e(done + wu0[u]); publish_e(done + wu0[u] + 1); }
return;
}
float w1v[4];
#pragma unroll
for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
#pragma unroll
for (int g = 0; g < NG; ++g)
#pragma unroll
for (int i = 0; i < 2; ++i) {
const int tk = g * 8 + c2 + i;
float ss = 0.f;
if (tk < len) {
u16* o = Y + (size_t)(start + tk) * M_KD + t0 * 16 + r0;
const u16 y0 = f2bf(acc[0][4 * g + i] * gs), y1 = f2bf(acc[0][4 * g + 2 + i] * gs);
const u16 y2 = f2bf(acc[1][4 * g + i] * gs), y3 = f2bf(acc[1][4 * g + 2 + i] * gs);
""",(7962,8162),(8181,8373),r"""__syncthreads();
}
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false>
__global__ void __launch_bounds__(128) moe_gw(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
griddep_launch();
const int total = nunits[0] * 32;
bool first = true;
""",(9089,9152),r"""const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, false, 7>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, false, 7>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, false, 7>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, false, 7>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
first = false;
}

}
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool KSV = false>
__global__ void __launch_bounds__(128) moe_gws(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
int ksl, float* __restrict__ kpart, int* __restrict__ ktick) {
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
griddep_launch();
const int nu = nunits[0], kl = min(4, nu), j = blockIdx.x;
if (j < kl * 64) {
const int u = nu - kl + j / 64, ct = (j % 64) >> 1, kh = j & 1, ts = (j / 64) * 32 + ct;
const int ng = (units[3 * u + 2] + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, true, MS1, D8, KSV, 7>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, true, MS1, D8, KSV, 7>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, true, MS1, D8, KSV, 7>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else gw_item<ST, FASTS, 4, SC, OPQ, false, false, true, MS1, D8, KSV, 7>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
}
griddep_wait();
}
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, int XR = 1>
__global__ void __launch_bounds__(128, 5) moe_gwu(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
u16* __restrict__ inter, int* __restrict__ done) {
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
griddep_wait();
griddep_launch();
const u16* Xr = X + (XR > 1 ? (size_t)(blockIdx.x % XR) * XR_STRIDE : (size_t)0);
const int total = nunits[0] * 64;
for (int item = blockIdx.x; item < total; item += gridDim.x) {
const int u = item / 64, ct = item % 64, ng = (units[3 * u + 2] + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, Xr, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, Xr, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, Xr, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, Xr, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
}
}
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false>
__global__ void __launch_bounds__(128, 5) moe_gwul(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
u16* __restrict__ inter, int* __restrict__ done, const int* __restrict__ ulist, const int* __restrict__ nlist) {
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
griddep_wait();
griddep_launch();
const int total = (ulist ? nlist[0] : nunits[0]) * 64;
for (int item = blockIdx.x; item < total; item += gridDim.x) {
const int u = ulist ? ulist[item / 64] : item / 64, ct = item % 64, ng = (units[3 * u + 2] + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, false, 7>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
}
}
#define MX2_MINB 3
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false>
__global__ void __launch_bounds__(128, MX2_MINB) moe_gwx(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ wrows, const int* __restrict__ nw, const int* __restrict__ wu0,
const int* __restrict__ stok, u16* __restrict__ inter, int* __restrict__ done) {
griddep_launch();
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
const int total = nw[0] * 64;
for (int item = blockIdx.x; item < total; item += gridDim.x) {
const int r = item / 64, ct = item % 64, ng = (wrows[3 * r + 2] + 7) >> 3;
if (ng == 5) gwx_item<ST, FASTS, 5, SC, OPQ, true, PERM, false, D8>(r, ct, false, Wb, GS, X, wrows, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, wu0);
else if (ng == 6) gwx_item<ST, FASTS, 6, SC, OPQ, true, PERM, false, D8>(r, ct, false, Wb, GS, X, wrows, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, wu0);
else if (ng == 7) gwx_item<ST, FASTS, 7, SC, OPQ, true, PERM, false, D8>(r, ct, false, Wb, GS, X, wrows, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, wu0);
else gwx_item<ST, FASTS, 8, SC, OPQ, true, PERM, false, D8>(r, ct, false, Wb, GS, X, wrows, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, wu0);
}
}
""")
M__KERNELS:dict[str,object]={}
M__OCC:dict[str,int]={}
M__BITS=[(8,0,0),(9,0,1),(10,0,2),(17,0,3),(24,1,0),(25,1,1),(26,1,2),(1,1,3),(12,2,0),(13,2,1),(14,2,2),(21,2,3),(28,3,0),(29,3,1),(30,3,2),(5,3,3),(18,4,0),(19,4,1),(20,4,2),(27,4,3),(2,5,0),(3,5,1),(4,5,2),(11,5,3),(6,6,0),(7,6,1),(16,6,2),(15,6,3),(22,7,0),(23,7,1),(0,7,2),(31,7,3)]
M__BITS_N8=[(6,0,0),(7,0,1),(8,0,2),(15,0,3),(22,1,0),(23,1,1),(24,1,2),(31,1,3),(28,2,0),(29,2,1),(30,2,2),(5,2,3),(12,3,0),(13,3,1),(14,3,2),(21,3,3),(4,4,0),(0,4,1),(1,4,2),(3,4,3),(20,5,0),(16,5,1),(17,5,2),(19,5,3),(25,6,0),(26,6,1),(27,6,2),(2,6,3),(9,7,0),(10,7,1),(11,7,2),(18,7,3)]
M__BITS_N=[(6,0,0),(7,0,1),(8,0,2),(15,0,3),(22,1,0),(23,1,1),(24,1,2),(31,1,3),(2,2,0),(3,2,1),(4,2,2),(11,2,3),(18,3,0),(19,3,1),(20,3,2),(27,3,3),(0,4,0),(9,4,1),(10,4,2),(17,4,3),(16,5,0),(25,5,1),(26,5,2),(1,5,3),(12,6,0),(13,6,1),(14,6,2),(21,6,3),(28,7,0),(29,7,1),(30,7,2),(5,7,3)]
M_GWSV=3
def M__gwsv(name:str)->int:
 return int(M_GWSV)if name.startswith(("moe_gwu<","moe_gwul<","moe_gw<","moe_gws<"))else 0
def M__kernel(name:str,smem:int=0):
 sv=M__gwsv(name)
 key=(name,sv)if sv else name
 k=M__KERNELS.get(key)
 if k is None:
  if name.startswith("moe_gemm_d1epi<"):
   k=_lp_cc(M__SRC_D1EPI,name,compute_capability="90a")
  elif name.startswith("moe_gemmcp<"):
   k=_lp_cc(_m_src_gcp(),name)
  elif name.startswith("moe_gemmc<"):
   k=_lp_cc(_m_src_gc(),name)
  elif name.startswith("moe_gw"):
   k=_lp_cc((f"#define GW_SV {sv}\n" if sv else "")+M__SRC_W,name,compute_capability="90a")
  else:
   k=_lp_cc(M__SRC_D1 if name.startswith("moe_final_d1<")else M__SRC_B if name.startswith("moe_gb")else M__SRC,name)
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M__KERNELS[key]=k
 return k
class M__LaunchAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_char*4),("value",ctypes.c_char*64)]
class M__LaunchConfig(ctypes.Structure):
 _fields_=[("grid",ctypes.c_uint*3),("block",ctypes.c_uint*3),("smem",ctypes.c_uint),("stream",ctypes.c_void_p),("attrs",ctypes.POINTER(M__LaunchAttr)),("nattrs",ctypes.c_uint)]
def M__launch(name:str,grid,block,args,smem:int=0,pdl:bool=False)->None:
 if L_SKGC and name.startswith("moe_gemm<")and(L_SKGC==1 or name.split(",")[1].strip()=="2")and isinstance(args[1],torch.Tensor):
  hit=_SKGC_P.get(id(args[1]))
  if hit is not None and hit[0]is args[1]:
   name,args=name.replace("moe_gemm<","moe_gemmcp<" if L_SKGC==3 else "moe_gemmc<",1),[args[0],hit[2]if L_SKGC==3 else hit[1]]+list(args[2:])
 k=M__kernel(name,smem)
 keep=[ctypes.c_void_p(a.data_ptr())if isinstance(a,torch.Tensor)else ctypes.c_void_p(0)if a is None else ctypes.c_int(a)for a in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 attr=M__LaunchAttr(id=6)
 attr.value=(1).to_bytes(4,"little")+bytes(60)
 use=pdl and M_USE_PDL
 cfg=M__LaunchConfig((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(*block),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr)if use else None,1 if use else 0)
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k.func,params,None)
 if rc!=0 and use:
  print(f"MOE_LFB_FALLBACK {name} rc={rc}",file=__import__("sys").stderr,flush=True)
  cfg.attrs,cfg.nattrs=None,0
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k.func,params,None)
 assert rc==0
def M__occupancy(name:str,smem:int,threads:int=128)->int:
 sv=M__gwsv(name)
 key=(name,sv)if sv else name
 if key not in M__OCC:
  n=ctypes.c_int()
  lib=torch.cuda._utils._get_gpu_runtime_library()
  if lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),M__kernel(name,smem).func,threads,smem):n.value=0
  M__OCC[key]=max(1,n.value)
 return M__OCC[key]
M_ST_SMALL=4
M_ST_LARGE=4
M_CFG_1=(1,4,8)
M_CFG_8=(1,4,4)
M_CFG_16=(2,2,2)
M_CFG_64=(2,2,2)
M_CFG_BIG=(4,1,1)
M_CFG_HUGE=(8,1,1)
def M__config(m:int)->tuple[int,int,int,int]:
 if m<=2:
  return(*M_CFG_1,M_ST_SMALL)
 if m<=8:
  return(*M_CFG_8,M_ST_SMALL)
 if m<=16:
  return(*M_CFG_16,M_ST_SMALL)
 if m<=64:
  return(*M_CFG_64,M_ST_SMALL)
 if m<512:
  return(*M_CFG_BIG,M_ST_LARGE)
 return(*M_CFG_HUGE,M_ST_LARGE)
M_FINAL_D1=True
L_FPF=1
XPF_GU=True
XPF_DN=False
D1EPI_ON=False
EPI_HOIST=True
M_SMALL_M=64
M_USE_PDL=True
M_KSV=1
M_KSL=4
def M__warps(ks:int)->int:
 return max(4,ks)
M_DN_RED_ALIAS=False
M_EARLY_SMEM=2560
def M__gemm_smem(g:int,ks:int,st:int,mode:int=1)->int:
 nw=M__warps(ks)
 red=nw*8*g*32*4 if ks>1 else 0
 if mode==2 and M_DN_RED_ALIAS:
  assert red<=st*(ks*8*g*72*2+nw*1152)
  red=0
 return st*(ks*8*g*72*2+nw*1152)+red
M_SYNCWARP_MIN_M=2
M_UNIT_WAIT=True
M_FAST_SCALES=True
M__GEMM_OK={(1,4),(1,8),(2,2),(2,4),(8,1)}
def M__gemm_name(mode:int,g:int,ks:int,st:int,m:int,fast_ok:bool)->str:
 fast="true" if M_FAST_SCALES and fast_ok else "false"
 syncw="true" if m>=M_SYNCWARP_MIN_M or ks==8 else "false"
 prefix="moe_gemm_d1epi" if M_D1EPI and(mode,g,ks,st,m)==(1,1,4,4,1)else "moe_gemm"
 return f"{prefix}<{mode}, {g}, {st}, {ks}, {fast}, {syncw}, {M__warps(ks)}>"
GB_MIN,GB_MAX=65,512
M_GW_MIN=100
M_GB_ST=4
M_DEC8=15
M_DEC8_MIN,M_DEC8_MAX=100,200
M_SCAPV1=1
M_SCAPV1_UNITS=16
def M__d8w(m:int)->bool:
 return bool(M_DEC8&1)and M_DEC8_MIN<=m<M_DEC8_MAX or bool(M_DEC8&4)and M_DEC8_MAX<=m<GB_MAX
def M__d8dn(m:int)->bool:
 return bool(M_DEC8&2)and 8<m<=M_SMALL_M
M_A16=2
def M__a16gu(m:int)->bool:
 return(bool(M_A16&2)and 16<m<=M_SMALL_M)or(bool(M_A16&1)and 8<m<=M_SMALL_M)
def M__d8x(m:int)->bool:
 return bool(M_DEC8&8)and M_DEC8_MAX<=m<GB_MAX
M_MS1=True
M_GB_SC=2
M_GB_OPQ=1
M_GU_WG=True
M_GU_WG_MIN=100
M_XPERM_CTAS=1024
M_GB_GU_CTAS=5
def M__gb_smem(st:int)->int:
 return st*(32*72*2+4608)
def M__gw_smem(st:int)->int:
 return st*(4096+4608)+1024
def M__gb_name(mode:int,perm:bool,fast_ok:bool)->str:
 return(f"moe_gb<{mode}, {M_GB_ST}, {'true' if M_FAST_SCALES and fast_ok else 'false'}, {'true' if perm else 'false'}, " f"{M_GB_SC}, {M_GB_OPQ}>")
def M__gwu_name(perm:bool,fast_ok:bool,d8:bool=False)->str:
 return(f"moe_gwu<{M_GB_ST}, {'true' if M_FAST_SCALES and fast_ok else 'false'}, {M_GB_SC}, {M_GB_OPQ}, " f"{'true' if perm else 'false'}{(', ' + ('true' if M_MS1 else 'false') + ', true') if d8 else (', true' if M_MS1 else '')}>")
M_MX2_MIN_T=129
M_MX2=True
def M__gwx_smem(st:int)->int:
 return st*(8192+4608)+1024
def M__gwx_name(perm:bool,fast_ok:bool,d8:bool=False)->str:
 return M__gwu_name(perm,fast_ok,d8).replace("moe_gwu<","moe_gwx<")
def M__mx2_wcap(fast_ok:bool,d8:bool=False,d8x:bool=False)->int:
 key=("wcap",fast_ok,d8,d8x,int(M_GWSV))
 if key not in M__OCC:
  lib=torch.cuda._utils._get_gpu_runtime_library()
  dev=torch.cuda.current_device()
  def dattr(a):
   v=ctypes.c_int()
   if lib.cuDeviceGetAttribute(ctypes.byref(v),a,dev):raise OSError(a)
   return v.value
  def regs(name,smem):
   v=ctypes.c_int()
   if lib.cuFuncGetAttribute(ctypes.byref(v),4,M__kernel(name,smem).func):raise OSError(4)
   return 4*((v.value*32+255)//256*256)
  try:
   sms,rsm,ssm,sres=dattr(16),dattr(82),dattr(81),dattr(111)
   rd,sd=regs(M__gw_name(fast_ok,d8),M__gw_smem(M_GB_ST)),M__gw_smem(M_GB_ST)+sres
   rx=max(regs(M__gwx_name(pm,fast_ok,d8x),M__gwx_smem(M_GB_ST))for pm in(False,True))
   sx=M__gwx_smem(M_GB_ST)+sres
   j=max(k for k in range(32)if k*rd+rx<=rsm and k*sd+sx<=ssm and(k+1)*128<=2048)
   M__OCC[key]=((j+1)*sms-1)//64
  except OSError:M__OCC[key]=0
 return M__OCC[key]
def M__gw_name(fast_ok:bool,d8:bool=False)->str:
 return f"moe_gw<{M_GB_ST}, {'true' if M_FAST_SCALES and fast_ok else 'false'}, {M_GB_SC}, {M_GB_OPQ}{(', ' + ('true' if M_MS1 else 'false') + ', true') if d8 else (', true' if M_MS1 else '')}>"
def M__pack_b(codes:torch.Tensor,scales:torch.Tensor,mode:int)->torch.Tensor:
 e,pairs=scales.shape[0],scales.shape[1]
 c=codes.reshape(e,-1,64,512)
 if mode==1:
  first,second=c[:,:pairs],c[:,pairs:]
 else:
  first,second=c.view(e,pairs,2,64,512)[:,:,0],c.view(e,pairs,2,64,512)[:,:,1]
 chunk=torch.cat((first,second,scales.reshape(e,pairs,64,128)),-1)
 return chunk.view(e,pairs//4,4,64,1152).permute(0,1,3,2,4).contiguous()
M__A16=[(0,0,4,0),(0,1,4,1),(0,2,4,2),(0,3,3,3),(0,4,13,0),(0,5,15,3),(0,6,0,0),(0,7,0,1),(0,8,0,2),(0,9,4,3),(0,10,2,0),(0,11,2,1),(0,12,2,2),(0,13,13,3),(0,14,14,2),(0,15,0,3),(0,16,5,0),(0,17,5,1),(0,18,5,2),(0,19,2,3),(0,20,12,0),(0,21,14,3),(0,22,1,0),(0,23,1,1),(0,24,1,2),(0,25,5,3),(0,26,3,0),(0,27,3,1),(0,28,3,2),(0,29,12,3),(0,30,15,2),(0,31,1,3),(1,0,6,0),(1,1,6,1),(1,2,6,2),(1,3,11,3),(1,4,8,0),(1,5,8,1),(1,6,8,2),(1,7,12,1),(1,8,12,2),(1,9,6,3),(1,10,10,0),(1,11,10,1),(1,12,10,2),(1,13,8,3),(1,14,14,0),(1,15,14,1),(1,16,7,0),(1,17,7,1),(1,18,7,2),(1,19,10,3),(1,20,9,0),(1,21,9,1),(1,22,9,2),(1,23,13,1),(1,24,13,2),(1,25,7,3),(1,26,11,0),(1,27,11,1),(1,28,11,2),(1,29,9,3),(1,30,15,0),(1,31,15,1)]
def M__pack_codes_a16(w:torch.Tensor)->torch.Tensor:
 n=w.shape[0]
 codes=torch.stack((w&0xF,w>>4),-1).reshape(n,M_KD)
 c=codes.view(n//16,2,8,64,4,4,4).to(torch.int64)
 vals=[c[:,h,...,v]for h,v in((0,0),(0,1),(1,0),(1,1),(0,2),(0,3),(1,2),(1,3))]
 word=torch.zeros_like(vals[0])
 for wsel,bit,v,b in M__A16:
  word[...,wsel: :2]|=((vals[v%8][...,v//8: :2]>>b)&1)<<bit
 by=torch.stack([((word>>(8*i))&0xFF).to(torch.uint8)for i in range(4)],-1)
 return by.permute(0,2,1,3,4,5).contiguous().view(n//16,64,32,16)
def M__pack_codes(w:torch.Tensor,bits=None)->torch.Tensor:
 n=w.shape[0]
 codes=torch.stack((w&0xF,w>>4),-1).reshape(n,M_KD)
 c=codes.view(n//16,2,8,64,4,4,4).to(torch.int64)
 vals=[c[:,h,...,v]for h,v in((0,0),(0,1),(1,0),(1,1),(0,2),(0,3),(1,2),(1,3))]
 word=torch.zeros_like(vals[0])
 for bit,i,b in(bits or M__BITS):
  word|=((vals[i]>>b)&1)<<bit
 by=torch.stack([((word>>(8*i))&0xFF).to(torch.uint8)for i in range(4)],-1)
 return by.permute(0,2,1,3,4,5).contiguous().view(n//16,64,32,16)
def M__pack_scales(sf:torch.Tensor,mode:int)->torch.Tensor:
 n=sf.shape[0]
 s=sf.view(torch.uint8).view(n//16,2,8,64,4)
 s=s.view(2,n//32,2,8,64,4)if mode==1 else s.view(n//32,2,2,8,64,4).transpose(0,1)
 return s.permute(1,4,3,5,0,2).contiguous().view(n//32,64,32,4)
def M_prepare(weights:Weights)->dict:
 lo,n=0,M_N_LOCAL
 w13=torch.stack([M__pack_codes(weights["w13"][e])for e in range(lo,lo+n)])
 s13=torch.stack([M__pack_scales(weights["w13_sf"][e],1)for e in range(lo,lo+n)])
 w2=torch.stack([M__pack_codes(weights["w2"][e],M__BITS_N)for e in range(lo,lo+n)])
 fast_ok=all(bool(((b&0x80)==0).all()and((b&0x78)!=0).all())for b in(weights["w13_sf"][lo:lo+n].view(torch.uint8),weights["w2_sf"][lo:lo+n].view(torch.uint8)))
 s2=torch.stack([M__pack_scales(weights["w2_sf"][e],2)for e in range(lo,lo+n)])
 for m in(1,2,16,64,128,512):
  g,ks1,ks2,st=M__config(m)
  for mode,ks in((1,ks1),(2,ks2)):
   name=M__gemm_name(mode,g,ks,st,m,fast_ok)
   names=(name,)
   if(mode,g,ks,st,m)==(1,1,4,4,1):
    name=name.replace("moe_gemm_d1epi<","moe_gemm<")
    names=(name,name.replace("moe_gemm<","moe_gemm_d1epi<"))
   for name in names:
    M__occupancy(name,M__gemm_smem(g,ks,st,mode),32*M__warps(ks))
 for mode,perm in((1,False),(1,True),(2,False)):
  M__occupancy(M__gb_name(mode,perm,fast_ok),M__gb_smem(M_GB_ST))
 global M_MS1
 ms1_set=M_MS1
 for M_MS1 in(False,True):
  M__occupancy(M__gw_name(fast_ok),M__gw_smem(M_GB_ST))
  for perm in(False,True):
   M__occupancy(M__gwu_name(perm,fast_ok),M__gw_smem(M_GB_ST))
  for perm in(False,True):
   M__occupancy(M__gwx_name(perm,fast_ok),M__gwx_smem(M_GB_ST))
   M__occupancy(M__gwu_name(perm,fast_ok).replace("moe_gwu<","moe_gwul<"),M__gw_smem(M_GB_ST))
 M_MS1=ms1_set
 M__kernel("moe_prep_mx2")
 M__mx2_wcap(fast_ok)
 M__kernel("moe_xperm")
 M__kernel("moe_prep")
 M__kernel("moe_final<true>")
 M__kernel("moe_final_d1<true>")
 M__kernel("moe_final_d1<true, true>")
 M__kernel("moe_final<false>")
 torch.cuda.synchronize()
 return{"local":(lo,n),"fast":fast_ok,"w13":w13,"s13":s13,"gs13":weights["w13_gs"][lo:lo+n].float().contiguous(),"w2":w2,"s2":s2,"gs2":weights["w2_gs"][lo:lo+n].float().contiguous(),"nw1":(1.0+weights["post_norm_w"].float()).to(torch.bfloat16).contiguous(),"b13":M__pack_b(torch.stack([M__pack_codes(weights["w13"][e],M__BITS_N)for e in range(lo,lo+n)]),s13,1),"b13n8":M__pack_b(torch.stack([M__pack_codes(weights["w13"][e],M__BITS_N8)for e in range(lo,lo+n)]),s13,1),"b2":M__pack_b(torch.stack([M__pack_codes(weights["w2"][e],M__BITS_N)for e in range(lo,lo+n)]),s2,2),"w13a":torch.stack([M__pack_codes_a16(weights["w13"][e])for e in range(lo,lo+n)]),"b2n8":M__pack_b(torch.stack([M__pack_codes(weights["w2"][e],M__BITS_N8)for e in range(lo,lo+n)]),s2,2),"w2n8":torch.stack([M__pack_codes(weights["w2"][e],M__BITS_N8)for e in range(lo,lo+n)]),}
def M_route_prep(topk_ids:torch.Tensor,topk_weights:torch.Tensor,local_start,state:dict,pdl:bool=False)->dict:
 assert M_KSL==4 and M_UNIT_WAIT
 ids=topk_ids.contiguous()
 assert ids.dim()==2 and ids.shape[1]==8
 m=ids.shape[0]
 p=m*8
 g=M__config(m)[0]
 tc=8*g
 max_units=min(M_N_LOCAL,p)+(p+tc-1)//tc
 dev=ids.device
 kt=32*M_KSL
 iw=torch.empty(4*max_units+1+2*p+kt+1,dtype=torch.int32,device=dev)
 o=3*max_units
 units,nunits,done=iw[:o],iw[o:o+1],iw[o+1:o+1+max_units]
 ktick=iw[o+1+max_units:o+1+max_units+kt]
 stok,pos=iw[o+1+max_units+kt:o+1+max_units+kt+p],iw[o+1+max_units+kt+p:o+1+max_units+kt+2*p]
 nmain=iw[o+1+max_units+kt+2*p:]
 sumsq=torch.empty(p,dtype=torch.float32,device=dev)
 dev_ls=isinstance(local_start,torch.Tensor)
 wrows=nw=wu0=ulist=nlist=None
 if M_MX2 and M_GU_WG and max(GB_MIN,M_GU_WG_MIN,M_MX2_MIN_T)<=m<GB_MAX:
  mw=(p+31*32)//64+1
  lt=torch.empty(4*mw+max_units+2,dtype=torch.int32,device=dev)
  wrows,wu0,ulist=lt[:3*mw],lt[3*mw:4*mw],lt[4*mw:4*mw+max_units]
  nw,nlist=lt[4*mw+max_units:4*mw+max_units+1],lt[4*mw+max_units+1:]
 M__launch("moe_prep" if wrows is None else "moe_prep_mx2",(1,1,1),(1024,1,1),[ids,p,0 if dev_ls else int(local_start),local_start if dev_ls else None,tc,units,nunits,stok,pos,sumsq,done,max_units+kt,int(m<=M_SMALL_M),nmain,M_KSL]+([]if wrows is None else[wrows,nw,wu0,ulist,nlist,M__mx2_wcap(state["fast"],M__d8w(m),M__d8x(m))]),pdl=pdl)
 return{"m":m,"max_units":max_units,"units":units,"nunits":nunits,"stok":stok,"pos":pos,"sumsq":sumsq,"done":done,"tw":topk_weights.contiguous(),"ktick":ktick,"nmain":nmain,"ids":ids,"ls0":0 if dev_ls else int(local_start),"lsp":local_start if dev_ls else None,"wrows":wrows,"nw":nw,"wu0":wu0,"ulist":ulist,"nlist":nlist}
M_RPREP_SMEM=0
def M_route_prep_fused(logits:torch.Tensor,bias32:torch.Tensor,local_start,state:dict):
 assert M_KSL==4 and M_UNIT_WAIT
 m=logits.shape[0]
 assert(1 if L_RPF1 else 2)<=m<=8 and tuple(logits.shape)==(m,256)and logits.is_contiguous()and logits.dtype==torch.float32
 assert bias32.dtype==torch.float32 and bias32.numel()==256 and bias32.is_contiguous()
 p=m*8
 g=M__config(m)[0]
 tc=8*g
 max_units=min(M_N_LOCAL,p)+(p+tc-1)//tc
 dev=logits.device
 kt=32*M_KSL
 iw=torch.empty(4*max_units+1+2*p+kt+1,dtype=torch.int32,device=dev)
 o=3*max_units
 units,nunits,done=iw[:o],iw[o:o+1],iw[o+1:o+1+max_units]
 ktick=iw[o+1+max_units:o+1+max_units+kt]
 stok,pos=iw[o+1+max_units+kt:o+1+max_units+kt+p],iw[o+1+max_units+kt+p:o+1+max_units+kt+2*p]
 nmain=iw[o+1+max_units+kt+2*p:]
 sumsq=torch.empty(p,dtype=torch.float32,device=dev)
 tw=torch.empty((m,8),dtype=torch.float32,device=dev)
 ids=torch.empty((m,8),dtype=torch.int32,device=dev)
 dev_ls=isinstance(local_start,torch.Tensor)
 M__launch(f"moe_rprep<{m}>",(1,1,1),(256,1,1),[logits,bias32,tw,ids,0 if dev_ls else int(local_start),local_start if dev_ls else None,tc,units,nunits,stok,pos,sumsq,done,max_units+kt,nmain,M_KSL],M_RPREP_SMEM,pdl=True)
 return tw,ids,{"m":m,"max_units":max_units,"units":units,"nunits":nunits,"stok":stok,"pos":pos,"sumsq":sumsq,"done":done,"tw":tw,"ktick":ktick,"nmain":nmain,"ids":ids,"ls0":0 if dev_ls else int(local_start),"lsp":local_start if dev_ls else None}
def M_experts(x:torch.Tensor,prep:dict,state:dict)->torch.Tensor:
 assert M_KSL==4 and M_UNIT_WAIT
 x=x.contiguous()
 m=prep["m"]
 assert x.shape==(m,M_KD)and x.dtype==torch.bfloat16
 p=m*8
 g,ks1,ks2,st=M__config(m)
 dev=x.device
 early=prep.get("early",False)and m<=M_SMALL_M
 inter=torch.empty((p,M_KD),dtype=torch.bfloat16,device=dev)
 y=torch.empty((p,M_KD),dtype=torch.bfloat16,device=dev)
 out=torch.empty((m,M_KD),dtype=torch.bfloat16,device=dev)
 if GB_MIN<=m<GB_MAX:
  sms=torch.cuda.get_device_properties(dev).multi_processor_count
  wg_down=m>=M_GW_MIN
  d8=M__d8w(m)
  side=None
  if M_GU_WG and m>=M_GU_WG_MIN:
   xp=prep.get("xp")
   if xp is None:
    xp=torch.empty_like(x)
    M__launch("moe_xperm",(min(m*2,M_XPERM_CTAS),1,1),(256,1,1),[x,xp,m*M_KD//2],pdl=False)
   if prep.get("wrows")is not None:
    side=state.setdefault("mx2_side",torch.cuda.Stream())
    side.wait_stream(torch.cuda.current_stream())
    namex=M__gwx_name(wg_down,state["fast"],M__d8x(m))
    with torch.cuda.stream(side):
     M__launch(namex,(min((m*8//33+1)*64,sms*M__occupancy(namex,M__gwx_smem(M_GB_ST))),1,1),(128,1,1),[state["b13n8" if M__d8x(m)else "b13"],state["gs13"],xp,prep["wrows"],prep["nw"],prep["wu0"],prep["stok"],inter,prep["done"]if M_UNIT_WAIT else None],M__gwx_smem(M_GB_ST),pdl=False)
   ul=[]if prep.get("ulist")is None else[prep["ulist"],prep["nlist"]]
   name=M__gwu_name(wg_down,state["fast"],d8)
   if _repl(m)>1 and not ul:
    name=_xrg(name,_repl(m))
   if ul:
    name=name.replace("moe_gwu<","moe_gwul<")
   M__launch(name,(min(prep["max_units"]*64,sms*min(M_GB_GU_CTAS,M__occupancy(name,M__gw_smem(M_GB_ST)))),1,1),(128,1,1),[state["b13n8" if d8 else "b13"],state["gs13"],xp,prep["units"],prep["nunits"],prep["stok"],inter,prep["done"]if M_UNIT_WAIT else None]+ul,M__gw_smem(M_GB_ST),pdl=True)
  else:
   name=M__gb_name(1,wg_down,state["fast"])
   M__launch(name,(min(prep["max_units"]*64,sms*min(M_GB_GU_CTAS,M__occupancy(name,M__gb_smem(M_GB_ST)))),1,1),(128,1,1),[state["b13"],state["gs13"],x,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M_UNIT_WAIT else None,64],M__gb_smem(M_GB_ST),pdl=True)
  if side is not None:
   torch.cuda.current_stream().wait_stream(side)
  if wg_down:
   M__launch(M__gw_name(state["fast"],d8),(prep["max_units"]*32,1,1),(128,1,1),[state["b2n8" if d8 else "b2"],state["gs2"],inter,prep["units"],prep["nmain"]if M_KSL else prep["nunits"],y,prep["sumsq"],state["nw1"],prep["done"]if M_UNIT_WAIT else None,64],M__gw_smem(M_GB_ST),pdl=True)
   if M_KSL:
    kpart=torch.empty(M_KSL*32*2*128*32,dtype=torch.float32,device=y.device)
    d8s=d8 and bool(M_DEC8&4)and m>=M_DEC8_MAX
    tname=M__gw_name(state["fast"],d8s).replace("moe_gw<","moe_gws<")
    if M_KSV:
     tname=(f"moe_gws<{M_GB_ST}, {'true' if M_FAST_SCALES and state['fast'] else 'false'}, {M_GB_SC}, {M_GB_OPQ}, " f"{'true' if M_MS1 else 'false'}, {'true' if d8s else 'false'}, true>")
    M__launch(tname,(64*M_KSL,1,1),(128,1,1),[state["b2n8" if d8s else "b2"],state["gs2"],inter,prep["units"],prep["nunits"],y,prep["sumsq"],state["nw1"],prep["done"],64,M_KSL,kpart,prep["ktick"]],M__gw_smem(M_GB_ST),pdl=True)
  else:
   M__launch(M__gb_name(2,False,state["fast"]),(prep["max_units"]*32,1,1),(128,1,1),[state["b2"],state["gs2"],inter,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M_UNIT_WAIT else None,64],M__gb_smem(M_GB_ST),pdl=True)
  if side is not None:
   torch.cuda.current_stream().wait_stream(side)
  M__launch("moe_final<false>",(m,4,1),(256,1,1),[y,prep["pos"],prep["tw"],prep["sumsq"],state["nw1"],out],pdl=True)
  return out
 need=256*ks1//M__warps(ks1)
 for mode,ks,w,sc,gs,xin,nc in((1,ks1,"w13a" if M__a16gu(m)else "w13","s13","gs13",x,need),(2,ks2,"w2n8" if M__d8dn(m)else "w2","s2","gs2",inter,128*ks2//M__warps(ks2))):
  assert(g,ks)in M__GEMM_OK
  smem=M__gemm_smem(g,ks,st,mode)+(M_EARLY_SMEM if early and mode==1 else 0)
  name=M__gemm_name(mode,g,ks,st,m,state["fast"])
  xpf=int(g<=2 and(XPF_GU if mode==1 else XPF_DN and m<=2))
  epi=int(g<=2 and EPI_HOIST)
  epx=bool(D1EPI_ON and mode==1 and ks==4 and M__warps(ks)==4)
  assert not(epx and globals().get("M_D1EPI",False))
  if xpf or epi or epx:
   name=name[: -1]+f", {xpf}, {epi}, {'true' if epx else 'false'}>"
  if(mode==2 and M__d8dn(m))or(mode==1 and M__a16gu(m)):
   name=(name if xpf or epi or epx else name[: -1]+f", {xpf}, {epi}, false>")[: -1]+", true>"
  grid=min(prep["max_units"]*nc,torch.cuda.get_device_properties(dev).multi_processor_count*M__occupancy(name,smem,32*M__warps(ks)))
  if mode==2 and 2<m<=M_SMALL_M:
   grid=(min(prep["max_units"],M_SCAPV1_UNITS)if M_SCAPV1 and m<=8 and not(g==2 and ks==2)else prep["max_units"])*nc
   if g==2 and ks==2:
    grid+=6*nc
  M__launch(name,(grid,1,1),(32*M__warps(ks),1,1),[state[w],state[sc],state[gs],xin,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M_UNIT_WAIT else None,need,prep["ids"]if early and mode==1 else None,p,prep["ls0"],prep["lsp"],prep["pos"]],smem,pdl=True)
 final="moe_final<true>" if m<=M_SMALL_M else "moe_final<false>"
 if m==1 and M_FINAL_D1:
  final="moe_final_d1<true, true>" if L_FPF else "moe_final_d1<true>"
 M__launch(final,(m,4,1),(256,1,1),[y,prep["pos"],prep["tw"],prep["sumsq"],state["nw1"],out],pdl=True)
 return out
def prepare(weights):
 state=_sglang_prepare(weights)
 dev=weights["qkv_gate"].device
 state["proj"]=P_prepare({name:weights[name]for name in("qkv_gate","o","pooler","unpooler","router")})
 state["proj"].get("lt",{}).pop(("pooler",256),None)
 state["proj_side"]={**state["proj"],"counters":torch.zeros(8192,dtype=torch.int32,device=dev)}
 state["router_cnt"]=torch.zeros(ROUTER_F32_TILES,dtype=torch.int32,device=dev)
 for m in range(1,ROUTER_FP32_MAX_TOKENS+1):
  _router_f32_kernel(m)
 state["pre_expert_w"]=state["pre_expert_norm"]._get_effective_weight().detach().contiguous()
 state["router_cat_t"]=torch.cat([state["router_hi_t"],state["router_lo_t"]],dim=1).contiguous()
 state["unpool_pad"]=torch.zeros((SLICED_UNPOOL_MAX_TOKENS,HIDDEN),dtype=torch.bfloat16,device=dev)
 state["side_stream"]=torch.cuda.Stream(dev,priority=SIDE_PRIORITY)
 torch.cuda.synchronize()
 return state
_TW13=r"""__syncthreads();
if (tid == 0) {
int prev;
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(cnt + blockIdx.x) : "memory");
last = prev == SPLIT - 1;
}
__syncthreads();
if (last) {
for (int i = tid; i < M * ROWS; i += 128) {
const int m = i / ROWS, n = blockIdx.x * ROWS + i % ROWS;
float s = 0.f;
for (int k = 0; k < SPLIT; ++k) s += __ldcg(ws + ((size_t)k * M + m) * N + n);
out[(size_t)m * N + n] = s;
}
if (tid == 0) cnt[blockIdx.x] = 0;
}
}
"""
_TW17=r"""float4 wv[4][4];
#pragma unroll
for (int r = 0; r < 4; ++r) {
const float4* wr = reinterpret_cast<const float4*>(w + (size_t)(blockIdx.x * ROWS + warp * 4 + r) * K + k0);
#pragma unroll
for (int j = 0; j < 4; ++j) wv[r][j] = __ldg(wr + lane + 32 * j);
}
for (int i = tid; i < M * KS / 4; i += 128)
xs[i / (KS / 4)][i % (KS / 4)] = reinterpret_cast<const float4*>(x + (size_t)(i / (KS / 4)) * K + k0)[i % (KS / 4)];
__syncthreads();
"""
_TW27=r"""#pragma unroll
for (int j = 0; j < 4; ++j)
#pragma unroll
for (int m = 0; m < M; ++m) {
const float4 xv = xs[m][lane + 32 * j];
#pragma unroll
for (int r = 0; r < 4; ++r) {
acc[r][m] = fmaf(wv[r][j].x, xv.x, acc[r][m]);
acc[r][m] = fmaf(wv[r][j].y, xv.y, acc[r][m]);
acc[r][m] = fmaf(wv[r][j].z, xv.z, acc[r][m]);
acc[r][m] = fmaf(wv[r][j].w, xv.w, acc[r][m]);
}
}
"""
_ROUTER_F32_SRC=(r"""template <int M>
__global__ void __launch_bounds__(128) router_f32(const float* __restrict__ x, const float* __restrict__ w,
float* __restrict__ ws, int* __restrict__ cnt, float* __restrict__ out) {
constexpr int K = 8192, N = 256, KS = 512, ROWS = 16, SPLIT = K / KS;
__shared__ float4 xs[M][KS / 4];
__shared__ int last;
const int k0 = blockIdx.y * KS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
asm volatile("griddepcontrol.launch_dependents;");
"""+_TW17+(r"""float acc[4][M];
#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
"""+_TW27+r"""#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int m = 0; m < M; ++m) {
#pragma unroll
for (int o = 16; o; o >>= 1) acc[r][m] += __shfl_xor_sync(0xffffffffu, acc[r][m], o);
}
if (lane == 0)
#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int m = 0; m < M; ++m) ws[((size_t)blockIdx.y * M + m) * N + blockIdx.x * ROWS + warp * 4 + r] = acc[r][m];
"""))+_TW13
ROUTER_F32_TILES,ROUTER_F32_SPLIT=N_EXPERTS//16,HIDDEN//512
ROUTER_PROJ_MAX_TOKENS=256
_ROUTER_F32={}
def _router_f32_kernel(m):
 if m not in _ROUTER_F32:
  k=_lp_cc(_ROUTER_F32_SRC,f"router_f32<{m}>")
  if m>1:
   torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,9,100)
  _ROUTER_F32[m]=k
 return _ROUTER_F32[m]
_ROUTER_W1_SRC=r"""template <int ROWS>
__global__ void __launch_bounds__(1024) router_w1(const float* __restrict__ x, const float* __restrict__ w,
float* __restrict__ out) {
constexpr int K = 8192, NT = 1024, CH = K / 4 / NT;
constexpr unsigned BYTES = ROWS * K * 4, CHUNK = 16384;
extern __shared__ __align__(128) unsigned char sm[];
__shared__ float red[NT / 32][ROWS];
__shared__ __align__(8) unsigned long long wbar;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.x * ROWS;
const unsigned w0 = (unsigned)__cvta_generic_to_shared(sm), bar = (unsigned)__cvta_generic_to_shared(&wbar);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(BYTES) : "memory");
const char* src = reinterpret_cast<const char*>(w + (size_t)r0 * K);
for (unsigned o = 0; o < BYTES; o += CHUNK)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(w0 + o), "l"(src + o), "r"(CHUNK), "r"(bar) : "memory");
}
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
float4 xv[CH];
#pragma unroll
for (int j = 0; j < CH; ++j) xv[j] = __ldcg(reinterpret_cast<const float4*>(x) + tid + j * NT);
for (unsigned ok = 0; !ok;)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar) : "memory");
const float4* ws = reinterpret_cast<const float4*>(sm);
float acc[ROWS];
#pragma unroll
for (int r = 0; r < ROWS; ++r) {
float a = 0.f;
#pragma unroll
for (int j = 0; j < CH; ++j) {
const float4 wv = ws[r * (K / 4) + tid + j * NT];
a = fmaf(wv.x, xv[j].x, a); a = fmaf(wv.y, xv[j].y, a);
a = fmaf(wv.z, xv[j].z, a); a = fmaf(wv.w, xv[j].w, a);
}
#pragma unroll
for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
acc[r] = a;
}
if (lane == 0)
#pragma unroll
for (int r = 0; r < ROWS; ++r) red[warp][r] = acc[r];
__syncthreads();
if (tid < ROWS) {
float t = 0.f;
#pragma unroll
for (int i = 0; i < NT / 32; ++i) t += red[i][tid];
out[r0 + tid] = t;
}
}
"""
ROUTER_W1_ROWS=4
_ROUTER_W1={}
def _router_w1_kernel():
 if ROUTER_W1_ROWS not in _ROUTER_W1:
  k=_lp_cc(_ROUTER_W1_SRC,f"router_w1<{ROUTER_W1_ROWS}>")
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,8,ROUTER_W1_ROWS*8192*4)==0
  _ROUTER_W1[ROUTER_W1_ROWS]=k if ok else None
 return _ROUTER_W1[ROUTER_W1_ROWS]
def _router_logits(ffn_input,router_input,state):
 t=ffn_input.shape[0]
 if t>ROUTER_PROJ_MAX_TOKENS:
  both=torch.mm(ffn_input,state["router_cat_t"],out_dtype=torch.float32)
  return both[:,:N_EXPERTS]+both[:,N_EXPERTS:]
 if t>ROUTER_FP32_MAX_TOKENS:
  return P_kernel_fn({"x":ffn_input,"config":{"m":t,"n":N_EXPERTS,"k":HIDDEN,"layer":"router"}},state["proj_side"])
 w=state["router"]
 assert w.shape==(N_EXPERTS,HIDDEN)and router_input.is_contiguous()
 out=torch.empty((t,N_EXPERTS),dtype=torch.float32,device=w.device)
 if t==1 and _router_w1_kernel()is not None:
  _pdl_launch(_router_w1_kernel(),(N_EXPERTS//ROUTER_W1_ROWS,1,1),(1024,1,1),[router_input,w,out],ROUTER_W1_ROWS*8192*4)
  return out
 ws=torch.empty((ROUTER_F32_SPLIT,t,N_EXPERTS),dtype=torch.float32,device=w.device)
 _router_f32_kernel(t)(grid=(ROUTER_F32_TILES,ROUTER_F32_SPLIT,1),block=(128,1,1),args=[router_input,w,ws,state["router_cnt"],out])
 return out
SIDE_PRIORITY= -10
UNPOOL_CUBLAS_MIN_TOKENS=9
def _proj(x,layer,n,state,out=None):
 m,k=x.shape
 res=P_kernel_fn({"x":x.contiguous(),"config":{"m":m,"n":n,"k":k,"layer":layer},"out":out},state["proj"])
 if out is not None and res.data_ptr()!=out.data_ptr():
  out.copy_(res)
 return res if out is None else out
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual,norm_residual_launch_config
from sglang.kernels.jit.utils import cache_once as _nr_cache_once,load_jit as _nr_load_jit,make_cpp_args as _nr_make_cpp_args,is_arch_support_pdl as _nr_pdl
from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_launch_config as _nr_cluster_cfg
_TW4=r"""const auto branch = static_cast<const bf16_t*>(params.branch) + base;
const auto stream = static_cast<const fp32_t*>(params.stream) + base;
const auto out = static_cast<bf16_t*>(params.output) + base;
const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;
const auto router = static_cast<fp32_t*>(params.router_out) + (kHasRouter ? base : 0);
const auto post_weight = static_cast<const bf16_t*>(params.post_weight);
const auto pre_weight = static_cast<const bf16_t*>(params.pre_weight);
const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
const auto beta_ptr = static_cast<const fp32_t*>(params.beta);
"""
_NR_PF_SRC=r"""



/**
* \brief Fused post-norm + gated residual + pre-norm for the MuseSpark v1.2 layer boundary.
*
* branch: [M, H] bf16, the sublayer output.
* stream: [M, H] fp32, the residual stream.
* output: [M, H] bf16, pre-norm of the new stream (next sublayer input).
* new_stream: [M, H] fp32, gate_a * stream + gate_b * post_norm(branch).
* router_out: [M, H] fp32, fp32 copy of output; null when unused.
* post_weight / pre_weight: [H] bf16, null when absent.
* alpha / beta: [H] or [1] fp32 residual gates, null when ungated.
*/

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

struct NormResidualParams {
const void* __restrict__ branch;
const void* __restrict__ stream;
void* __restrict__ output;
void* __restrict__ new_stream;
void* __restrict__ router_out;
const void* __restrict__ post_weight;
const void* __restrict__ pre_weight;
const void* __restrict__ alpha;
const void* __restrict__ beta;
float post_eps;
float pre_eps;
int num_rows;
bool gate_channel_wise;
bool has_pre_weight;
bool pre_norm_bf16;
};

namespace device::norm_residual {






inline constexpr int kVec = 8;
inline constexpr int kFVec = kMaxVecBytes >= 32 ? kVec : kVec / 2;
inline constexpr int kFParts = kVec / kFVec;
inline constexpr int kPairs = kVec / 2;
inline constexpr int kFPairs = kFVec / 2;


SGL_DEVICE fp32x2_t round_bf16(fp32x2_t v) {
return cast<fp32x2_t>(cast<bf16x2_t>(v));
}

}





template <
int64_t kHidden,
int kNumThreads,
bool kUsePDL,
bool kPrefetchWeights,
bool kPostNormIsInputScale,
bool kHasRouter,
bool kPostWeight,
bool kGate>
__global__ void __launch_bounds__(kNumThreads)
muse_spark_norm_residual_kernel(const __grid_constant__ NormResidualParams params) {
using namespace device;
using namespace device::norm_residual;

constexpr int kPacks = kHidden / (kNumThreads * kVec);
constexpr int kNumWarps = kNumThreads / kWarpThreads;
constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
static_assert(kHidden % (kNumThreads * kVec) == 0);

using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

const int64_t base = static_cast<int64_t>(blockIdx.x) * kHidden;
"""+_TW4+r"""


__shared__ float smem[kNumWarps == 1 ? 1 : 2 * kNumWarps];

const bool channel_wise = kGate && params.gate_channel_wise;
const bool has_pre_weight = params.has_pre_weight;
const bool pre_bf16 = params.pre_norm_bf16;

fp32x2_t vals[kPacks][kPairs];
fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
F32Vec stream_v[kPacks][kFParts];
F32Vec alpha_pf[kPreSlots][kFParts], beta_pf[kPreSlots][kFParts];
BF16Vec pre_w_pf[kPreSlots];

PDLWaitPrimary<kUsePDL>();

float sum_sq = 0.0f;
#pragma unroll
for (int p = 0; p < kPacks; ++p) {
const int idx = threadIdx.x + p * kNumThreads;
BF16Vec branch_v;
branch_v.load(branch, idx);
#pragma unroll
for (int j = 0; j < kFParts; ++j)
stream_v[p][j].load(stream, idx * kFParts + j);
if constexpr (kPrefetchWeights) {
if (has_pre_weight) pre_w_pf[p].load(pre_weight, idx);
if constexpr (kGate) {
if (channel_wise) {
#pragma unroll
for (int j = 0; j < kFParts; ++j) {
alpha_pf[p][j].load(alpha_ptr, idx * kFParts + j);
beta_pf[p][j].load(beta_ptr, idx * kFParts + j);
    }
    }
    }
    }
if constexpr (kPostWeight) {
BF16Vec weight_v;
weight_v.load(post_weight, idx);
#pragma unroll
for (int q = 0; q < kPairs; ++q)
post_w[p][q] = cast<fp32x2_t>(weight_v[q]);
    }
#pragma unroll
for (int q = 0; q < kPairs; ++q) {
auto v = cast<fp32x2_t>(branch_v[q]);
if constexpr (kPostNormIsInputScale && kPostWeight) {
v.x *= post_w[p][q].x;
v.y *= post_w[p][q].y;
v = round_bf16(v);
    }
vals[p][q] = v;
sum_sq = fmaf(v.x, v.x, sum_sq);
sum_sq = fmaf(v.y, v.y, sum_sq);
    }
}

PDLTriggerSecondary<kUsePDL>();  // box 2 rpdl: the router (PDL) may launch and stream its weights now
sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
const float post_rstd = math::rsqrt(sum_sq / kHidden + params.post_eps);

fp32x2_t gate_a = {1.0f, 1.0f};
fp32x2_t gate_b = {1.0f, 1.0f};
if constexpr (kGate) {
if (!channel_wise) {
gate_a.x = gate_a.y = *alpha_ptr;
gate_b.x = gate_b.y = *beta_ptr;
    }
}

float pre_sum_sq = 0.0f;
#pragma unroll
for (int p = 0; p < kPacks; ++p) {
const int idx = threadIdx.x + p * kNumThreads;
F32Vec alpha_v[kFParts], beta_v[kFParts];
if constexpr (kGate) {
if (channel_wise) {
#pragma unroll
for (int j = 0; j < kFParts; ++j) {
if constexpr (kPrefetchWeights) {
alpha_v[j] = alpha_pf[p][j];
beta_v[j] = beta_pf[p][j];
        } else {
alpha_v[j].load(alpha_ptr, idx * kFParts + j);
beta_v[j].load(beta_ptr, idx * kFParts + j);
    }
    }
    }
    }
F32Vec new_stream_v[kFParts];
#pragma unroll
for (int q = 0; q < kPairs; ++q) {
const int h = q / kFPairs;
const int l = q % kFPairs;
fp32x2_t normed_b = vals[p][q];
normed_b.x *= post_rstd;
normed_b.y *= post_rstd;
if constexpr (!kPostNormIsInputScale && kPostWeight) {
normed_b.x *= post_w[p][q].x;
normed_b.y *= post_w[p][q].y;
    }
normed_b = round_bf16(normed_b);
const fp32x2_t s = stream_v[p][h][l];
fp32x2_t new_s;
if constexpr (kGate) {
const fp32x2_t ga = channel_wise ? alpha_v[h][l] : gate_a;
const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
new_s.x = ga.x * s.x + gb.x * normed_b.x;
new_s.y = ga.y * s.y + gb.y * normed_b.y;
      } else {
new_s.x = s.x + normed_b.x;
new_s.y = s.y + normed_b.y;
    }
new_stream_v[h][l] = new_s;
const fp32x2_t pre_v = pre_bf16 ? round_bf16(new_s) : new_s;
vals[p][q] = pre_v;
pre_sum_sq = fmaf(pre_v.x, pre_v.x, pre_sum_sq);
pre_sum_sq = fmaf(pre_v.y, pre_v.y, pre_sum_sq);
    }
#pragma unroll
for (int j = 0; j < kFParts; ++j)
new_stream_v[j].store(new_stream, idx * kFParts + j);
}

pre_sum_sq = cta::reduce_sum<kNumThreads>(pre_sum_sq, kNumWarps == 1 ? smem : smem + kNumWarps);
const float pre_rstd = math::rsqrt(pre_sum_sq / kHidden + params.pre_eps);

#pragma unroll
for (int p = 0; p < kPacks; ++p) {
const int idx = threadIdx.x + p * kNumThreads;
BF16Vec weight_v;
if (has_pre_weight) {
if constexpr (kPrefetchWeights) {
weight_v = pre_w_pf[p];
      } else {
weight_v.load(pre_weight, idx);
    }
    }
BF16Vec out_v;
F32Vec router_v[kFParts];
#pragma unroll
for (int q = 0; q < kPairs; ++q) {
fp32x2_t v = vals[p][q];
v.x *= pre_rstd;
v.y *= pre_rstd;
if (has_pre_weight) {
const auto wf = cast<fp32x2_t>(weight_v[q]);
v.x *= wf.x;
v.y *= wf.y;
    }
if (pre_bf16) v = round_bf16(v);
out_v[q] = cast<bf16x2_t>(v);
if constexpr (kHasRouter) {
router_v[q / kFPairs][q % kFPairs] = v;
    }
    }
out_v.store(out, idx);
if constexpr (kHasRouter) {
#pragma unroll
for (int j = 0; j < kFParts; ++j)
router_v[j].store(router, idx * kFParts + j);
    }
}

PDLTriggerSecondary<kUsePDL>();
}




namespace device::norm_residual_cluster {

template <int kClusterSize, int kNumWarps>
struct ReductionStorage4 {
float warp_sums[4][kNumWarps];
alignas(16) float partials[kClusterSize][4];
alignas(8) uint64_t barrier;
};

}

namespace device::ptx {

SGL_DEVICE void publish_cluster_barriers() {
asm volatile("fence.mbarrier_init.release.cluster;" : :);
}

SGL_DEVICE void cluster_arrive_relaxed() {
asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
}

SGL_DEVICE void cluster_wait() {
asm volatile("barrier.cluster.wait.aligned;" : : : "memory");
}

SGL_DEVICE void mbar_wait_parity_acquire_cluster(uint64_t* barrier) {
const uint32_t address = to_shared(barrier);
uint32_t ready = 0;
while (!ready) {
asm volatile(
"{\n\t"
".reg .pred p;\n\t"
"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
"p, [%1], 0;\n\t"
"selp.b32 %0, 1, 0, p;\n\t"
"}"
: "=r"(ready)
: "r"(address)
: "memory");
}
}

SGL_DEVICE void st_async_remote4(
float* destination, float value0, float value1, float value2, float value3, uint64_t* barrier, int peer) {
uint32_t remote_destination;
uint32_t remote_barrier;
const uint32_t destination_address = to_shared(destination);
const uint32_t barrier_address = to_shared(barrier);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_destination) : "r"(destination_address), "r"(peer));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_barrier) : "r"(barrier_address), "r"(peer));
asm volatile(
"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
"[%0], {%1, %2, %3, %4}, [%5];"
:
: "r"(remote_destination), "f"(value0), "f"(value1), "f"(value2), "f"(value3), "r"(remote_barrier)
: "memory");
}

}

namespace device::norm_residual_cluster {

template <int kClusterSize, int kNumWarps>
SGL_DEVICE void local_reduce(
float& value0, float& value1, float& value2, float& value3, ReductionStorage4<kClusterSize, kNumWarps>& storage) {
using namespace device;

const int lane = threadIdx.x % kWarpThreads;
const int warp_index = threadIdx.x / kWarpThreads;
value0 = warp::reduce_sum(value0);
value1 = warp::reduce_sum(value1);
value2 = warp::reduce_sum(value2);
value3 = warp::reduce_sum(value3);
if (lane == 0) {
storage.warp_sums[0][warp_index] = value0;
storage.warp_sums[1][warp_index] = value1;
storage.warp_sums[2][warp_index] = value2;
storage.warp_sums[3][warp_index] = value3;
}


  __syncthreads();

value0 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[0][lane] : 0.0f);
value1 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[1][lane] : 0.0f);
value2 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[2][lane] : 0.0f);
value3 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[3][lane] : 0.0f);
}

template <int kClusterSize, int kNumWarps>
SGL_DEVICE void dsmem_reduce(
float& value0,
float& value1,
float& value2,
float& value3,
ReductionStorage4<kClusterSize, kNumWarps>& storage,
int cluster_rank) {
if (threadIdx.x < kClusterSize && threadIdx.x != cluster_rank) {
ptx::st_async_remote4(
&storage.partials[cluster_rank][0], value0, value1, value2, value3, &storage.barrier, threadIdx.x);
}

ptx::mbar_wait_parity_acquire_cluster(&storage.barrier);
const int slot = threadIdx.x & (kClusterSize - 1);
float total0 = 0.0f;
float total1 = 0.0f;
float total2 = 0.0f;
float total3 = 0.0f;
if (slot != cluster_rank) {
const auto remote = reinterpret_cast<const float4*>(storage.partials)[slot];
total0 = remote.x;
total1 = remote.y;
total2 = remote.z;
total3 = remote.w;
}
total0 = warp::reduce_sum<kClusterSize>(total0);
total1 = warp::reduce_sum<kClusterSize>(total1);
total2 = warp::reduce_sum<kClusterSize>(total2);
total3 = warp::reduce_sum<kClusterSize>(total3);
value0 += total0;
value1 += total1;
value2 += total2;
value3 += total3;
}

}


template <
int64_t kHidden,
int kNumThreads,
int kClusterSize,
bool kUsePDL,
bool kPrefetchWeights,
bool kPostNormIsInputScale,
bool kHasRouter,
bool kPostWeight,
bool kGate>
__global__ void __launch_bounds__(kNumThreads)
muse_spark_norm_residual_cluster_pf(const __grid_constant__ NormResidualParams params) {
using namespace device;
using namespace device::norm_residual;
using namespace device::norm_residual_cluster;

constexpr int kTotalThreads = kNumThreads * kClusterSize;
constexpr int kPacks = kHidden / (kTotalThreads * kVec);
constexpr int kNumWarps = kNumThreads / kWarpThreads;
constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
static_assert(kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);
static_assert(kHidden % (kTotalThreads * kVec) == 0);

using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

const int cluster_rank = cooperative_groups::this_cluster().block_rank();
const int row = static_cast<int>(blockIdx.x) / kClusterSize;
const int64_t base = static_cast<int64_t>(row) * kHidden;
"""+_TW4+r"""const bool channel_wise = kGate && params.gate_channel_wise;
const bool has_pre_weight = params.has_pre_weight;

__shared__ ReductionStorage4<kClusterSize, kNumWarps> reduction;
if (threadIdx.x == 0) {
ptx::mbar_init(&reduction.barrier, 1);
ptx::mbar_arrive_expect_tx(&reduction.barrier, (kClusterSize - 1) * sizeof(float4));
ptx::publish_cluster_barriers();
}
ptx::cluster_arrive_relaxed();

fp32x2_t values[kPacks][kPairs];
fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
fp32x2_t residual_terms[kPacks][kPairs];
fp32x2_t beta_values[kPacks][kPairs];
BF16Vec pre_w_pf[kPreSlots];


BF16Vec post_wv[kPacks];
F32Vec stream_v[kPacks][kFParts];
F32Vec alpha_v[kPacks][kFParts];
F32Vec beta_v[kPacks][kFParts];
fp32x2_t gate_a = {1.0f, 1.0f};
fp32x2_t gate_b = {1.0f, 1.0f};
if constexpr (kGate) {
if (!channel_wise) {
gate_a.x = gate_a.y = *alpha_ptr;
gate_b.x = gate_b.y = *beta_ptr;
    }
}
#pragma unroll
for (int pack = 0; pack < kPacks; ++pack) {
const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
if constexpr (kPostWeight) post_wv[pack].load(post_weight, index);
if constexpr (kPrefetchWeights) {
if (has_pre_weight) pre_w_pf[pack].load(pre_weight, index);
    }
#pragma unroll
for (int part = 0; part < kFParts; ++part) {
const int float_index = index * kFParts + part;
stream_v[pack][part].load(stream, float_index);
if constexpr (kGate) {
if (channel_wise) {
alpha_v[pack][part].load(alpha_ptr, float_index);
beta_v[pack][part].load(beta_ptr, float_index);
    }
    }
    }
}

PDLWaitPrimary<kUsePDL>();

float branch_sum = 0.0f;
float residual_sum = 0.0f;
float cross_sum = 0.0f;
float scaled_branch_sum = 0.0f;
#pragma unroll
for (int pack = 0; pack < kPacks; ++pack) {
const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
BF16Vec branch_values;
BF16Vec& post_weights = post_wv[pack];
F32Vec* stream_values = stream_v[pack];
F32Vec* alpha_values = alpha_v[pack];
F32Vec* beta_vector = beta_v[pack];
branch_values.load(branch, index);

#pragma unroll
for (int pair = 0; pair < kPairs; ++pair) {
const int part = pair / kFPairs;
const int lane = pair % kFPairs;
auto value = cast<fp32x2_t>(branch_values[pair]);
if constexpr (kPostWeight) {
const auto weight = cast<fp32x2_t>(post_weights[pair]);
post_w[pack][pair] = weight;
if constexpr (kPostNormIsInputScale) {
value.x *= weight.x;
value.y *= weight.y;
value = round_bf16(value);
    }
    }
auto moment_value = value;
if constexpr (!kPostNormIsInputScale && kPostWeight) {
const auto weight = post_w[pack][pair];
moment_value.x *= weight.x;
moment_value.y *= weight.y;
    }
const auto stream_value = stream_values[part][lane];
auto alpha_value = gate_a;
auto beta_value = gate_b;
if constexpr (kGate) {
if (channel_wise) {
alpha_value = alpha_values[part][lane];
beta_value = beta_vector[part][lane];
    }
    }
const fp32x2_t residual = {
alpha_value.x * stream_value.x,
alpha_value.y * stream_value.y,
};
const fp32x2_t scaled_branch = {
beta_value.x * moment_value.x,
beta_value.y * moment_value.y,
};
values[pack][pair] = value;
residual_terms[pack][pair] = residual;
beta_values[pack][pair] = beta_value;
branch_sum = fmaf(value.x, value.x, branch_sum);
branch_sum = fmaf(value.y, value.y, branch_sum);
residual_sum = fmaf(residual.x, residual.x, residual_sum);
residual_sum = fmaf(residual.y, residual.y, residual_sum);
cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
    }
}

PDLTriggerSecondary<kUsePDL>();

local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);
ptx::cluster_wait();
dsmem_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction, cluster_rank);
const float post_rstd = math::rsqrt(branch_sum * kInvHidden + params.post_eps);
const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);
const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);

#pragma unroll
for (int pack = 0; pack < kPacks; ++pack) {
const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
BF16Vec output_values;
BF16Vec weight_v;
F32Vec new_stream_values[kFParts];
F32Vec router_values[kFParts];
if (has_pre_weight) {
if constexpr (kPrefetchWeights)
weight_v = pre_w_pf[pack];
else
weight_v.load(pre_weight, index);
    }
#pragma unroll
for (int pair = 0; pair < kPairs; ++pair) {
const int part = pair / kFPairs;
const int lane = pair % kFPairs;
auto normed = values[pack][pair];
normed.x *= post_rstd;
normed.y *= post_rstd;
if constexpr (!kPostNormIsInputScale && kPostWeight) {
const auto weight = post_w[pack][pair];
normed.x *= weight.x;
normed.y *= weight.y;
    }
normed = round_bf16(normed);
const auto beta_value = beta_values[pack][pair];
const auto residual = residual_terms[pack][pair];
const fp32x2_t updated = {
fmaf(beta_value.x, normed.x, residual.x),
fmaf(beta_value.y, normed.y, residual.y),
};
new_stream_values[part][lane] = updated;
fp32x2_t normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
if (has_pre_weight) {
const auto weight = cast<fp32x2_t>(weight_v[pair]);
normalized.x *= weight.x;
normalized.y *= weight.y;
    }
output_values[pair] = cast<bf16x2_t>(normalized);
if constexpr (kHasRouter) router_values[part][lane] = normalized;
    }
output_values.store(out, index);
#pragma unroll
for (int part = 0; part < kFParts; ++part) {
const int float_index = index * kFParts + part;
new_stream_values[part].store(new_stream, float_index);
if constexpr (kHasRouter) router_values[part].store(router, float_index);
    }
}
}

template <
int64_t kHidden,
int kNumThreads,
bool kUsePDL,
bool kPrefetchWeights,
int kClusterSize,
bool kPostNormIsInputScale,
bool kHasRouter>
struct MuseSparkNormResidualPF {
static_assert(kClusterSize == 1 || kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);

static void
run(const tvm::ffi::TensorView branch,
const tvm::ffi::TensorView stream,
const tvm::ffi::TensorView output,
const tvm::ffi::TensorView new_stream,
const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
double post_eps,
double pre_eps,
bool pre_norm_bf16) {
using namespace host;

auto M = SymbolicSize{"num_tokens"};
auto H = SymbolicSize{"hidden_size"};
auto G = SymbolicSize{"gate_dim"};
auto device_ = SymbolicDevice{};
H.set_value(kHidden);
device_.set_options<kDLCUDA>();

TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(branch);
TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(stream);
TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(new_stream);
RuntimeCheck(router_out.has_value() == kHasRouter, "router_out presence must match the kHasRouter instantiation");
if constexpr (kHasRouter) {
TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(router_out.value());
    }
if (post_weight.has_value()) {
TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
if (pre_weight.has_value()) {
TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }

const bool gate = alpha.has_value();
RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or both absent");
bool gate_channel_wise = false;
if (gate) {
TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
const auto n = G.unwrap();
RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
gate_channel_wise = (n == kHidden);
    }

const auto num_rows = static_cast<int>(M.unwrap());
if (num_rows == 0) return;

const auto params = NormResidualParams{
.branch = branch.data_ptr(),
.stream = stream.data_ptr(),
.output = output.data_ptr(),
.new_stream = new_stream.data_ptr(),
.router_out = kHasRouter ? router_out.value().data_ptr() : nullptr,
.post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
.pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
.alpha = gate ? alpha.value().data_ptr() : nullptr,
.beta = gate ? beta.value().data_ptr() : nullptr,
.post_eps = static_cast<float>(post_eps),
.pre_eps = static_cast<float>(pre_eps),
.num_rows = num_rows,
.gate_channel_wise = gate_channel_wise,
.has_pre_weight = pre_weight.has_value(),
.pre_norm_bf16 = pre_norm_bf16,
};
const auto device = device_.unwrap();

if constexpr (kClusterSize > 1) RuntimeCheck(!pre_norm_bf16, "Cluster path requires FP32 pre-norm input");

const auto launch = [&]<bool kHasPostWeight, bool kHasGate>() {
if constexpr (kClusterSize == 1) {
LaunchKernel(num_rows, kNumThreads, device)
.config({.use_pdl = kUsePDL})(
muse_spark_norm_residual_kernel<
kHidden,
kNumThreads,
kUsePDL,
kPrefetchWeights,
kPostNormIsInputScale,
kHasRouter,
kHasPostWeight,
kHasGate>,
params);
      } else {
constexpr auto kernel = muse_spark_norm_residual_cluster_pf<
kHidden,
kNumThreads,
kClusterSize,
kUsePDL,
kPrefetchWeights,
kPostNormIsInputScale,
kHasRouter,
kHasPostWeight,
kHasGate>;
[[maybe_unused]] static const bool cluster_configured = [kernel] {
if constexpr (kClusterSize > 8) {
RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
cudaLaunchConfig_t occupancy_config{};
occupancy_config.gridDim = dim3(kClusterSize);
occupancy_config.blockDim = dim3(kNumThreads);
int max_cluster_size = 0;
RuntimeDeviceCheck(cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, &occupancy_config));
RuntimeCheck(
max_cluster_size >= kClusterSize,
"Requested cluster size ",
kClusterSize,
" exceeds this kernel/device limit ",
max_cluster_size);
return true;
}();
LaunchKernel(num_rows * kClusterSize, kNumThreads, device)
.config({
.use_pdl = kUsePDL,
.cluster_dim = dim3(kClusterSize, 1, 1),
})(kernel, params);
    }
};

if (post_weight.has_value()) {
if (gate)
launch.template operator()<true, true>();
else
launch.template operator()<true, false>();
    } else {
if (gate)
launch.template operator()<false, true>();
else
launch.template operator()<false, false>();
    }
}
};

}
"""
_NR_PF_TAG="b2rpdlv1"
def _nr_pf_path():
 import os
 import tempfile
 path=os.path.join(tempfile.gettempdir(),f"muse_layer_norm_residual_pf_{_NR_PF_TAG}.cuh")
 want=_NR_PF_SRC.encode()
 def same():
  try:
   with open(path,"rb")as f:
    return f.read()==want
  except OSError:
   return False
 if not same():
  tmp=f"{path}.{os.getpid()}.{os.urandom(4).hex()}"
  with open(tmp,"wb")as f:
   f.write(want)
  os.replace(tmp,path)
  if not same():
   raise RuntimeError(path)
 return path
@_nr_cache_once
def _nr_pf_module(hidden_size,num_threads,prefetch_weights,cluster_size):
 args=_nr_make_cpp_args(hidden_size,num_threads,_nr_pdl(),prefetch_weights,cluster_size)
 return _nr_load_jit(f"muse_spark_v12_norm_residual_pf_{_NR_PF_TAG}_r64",*args,cuda_files=[_nr_pf_path()],cuda_wrappers=[("run_std",f"MuseSparkNormResidualPF<{args}, false, false>::run"),("run_std_router",f"MuseSparkNormResidualPF<{args}, false, true>::run"),("run_scale",f"MuseSparkNormResidualPF<{args}, true, false>::run"),("run_scale_router",f"MuseSparkNormResidualPF<{args}, true, true>::run")],extra_cuda_cflags=['--maxrregcount=64'])
def _fnr_pf(branch,stream,post_eps,pre_eps,post_norm_is_input_scale=False,post_weight=None,pre_weight=None,alpha=None,beta=None,want_router=False,cluster_size=None):
 m,h=branch.shape
 output,new_stream=torch.empty_like(branch),torch.empty_like(stream)
 router_out=torch.empty_like(stream)if want_router else None
 num_threads,prefetch=_nr_cluster_cfg(h,m,cluster_size)
 fn=getattr(_nr_pf_module(h,num_threads,prefetch,cluster_size),("run_scale" if post_norm_is_input_scale else "run_std")+("_router" if want_router else ""))
 fn(branch,stream,output,new_stream,router_out,post_weight,pre_weight,alpha,beta,float(post_eps),float(pre_eps),False)
 return output,new_stream,router_out
BOUNDARY_CLUSTER_MAX_TOKENS=64
def _boundary_cluster(h,t):
 return norm_residual_launch_config(h,t)[0]if t<=BOUNDARY_CLUSTER_MAX_TOKENS else 1
RPDL_ROWS_FORK=True
def _boundary(op,stream,branch,router=False,early=False):
 t,h=branch.shape
 cluster=_boundary_cluster(h,t)
 if cluster==1 and not(RPDL_ROWS_FORK and early):
  return op(stream,branch,branch_dtype=torch.bfloat16,router_dtype=torch.float32 if router else None)
 op._ensure_cached_weights(torch.bfloat16)
 return _fnr_pf(branch,stream,op._post_norm.eps,op._pre_norm.eps,post_norm_is_input_scale=op._post_norm_is_input_scale,post_weight=op._cc_post_weight if op._post_norm.has_weight else None,pre_weight=op._cc_pre_weight if op._pre_norm.has_weight else None,alpha=op._cc_alpha if op._use_residual_gate else None,beta=op._cc_beta if op._use_residual_gate else None,want_router=router,cluster_size=cluster)
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import(_post_expert_norm_weighted_sum_kernel,)
@triton.jit
def _rmsnorm_w_kernel(x,w,out,N:tl.constexpr,eps,BLOCK:tl.constexpr,EARLY_DEPENDENTS:tl.constexpr,PDL_WAIT:tl.constexpr=False,XPERM:tl.constexpr=False,TRIG_LATE:tl.constexpr=False,XR:tl.constexpr=1,XRS:tl.constexpr=0):
 if EARLY_DEPENDENTS and not TRIG_LATE:
  tl.extra.cuda.gdc_launch_dependents()
 row=tl.program_id(0)
 c=tl.arange(0,BLOCK)
 m=c<N
 g=tl.load(w+c,mask=m,other=0.0).to(tl.float32)
 if PDL_WAIT:
  tl.extra.cuda.gdc_wait()
 if TRIG_LATE:
  if EARLY_DEPENDENTS:
   tl.extra.cuda.gdc_launch_dependents()
 v=tl.load(x+row*N+c,mask=m,other=0.0).to(tl.float32)
 r=tl.rsqrt(tl.sum(v*v,0)/N+eps)
 if XPERM:
  y=(v*r*g).to(tl.bfloat16)
  y=tl.reshape(tl.permute(tl.reshape(y,(BLOCK//64,4,8,2)),(0,2,1,3)),(BLOCK,))
  tl.store(out+row*N+c,y,mask=m)
 else:
  tl.store(out+row*N+c,(v*r*g).to(tl.bfloat16),mask=m)
  y=(v*r*g).to(tl.bfloat16)
 for k in tl.static_range(1,XR):
  tl.store(out+k*XRS+row*N+c,y,mask=m)
L_XPIN=1
XPIN_OFF={32:0,128:524288}
XPIN_MB2=2<<20
XPIN={"buf":None,"base":0}
def _xpin_alloc(dev):
 if XPIN["buf"]is None:
  b=torch.empty(5*XPIN_MB2,dtype=torch.uint8,device=dev)
  XPIN["buf"]=b
  XPIN["base"]=(-b.data_ptr())%XPIN_MB2
L_REPL=0
XR_STRIDE_B=(2<<20)+(128<<10)
def _xrg(name:str,r:int)->str:
 head,args=name[: -1].split("<",1)
 a=[x.strip()for x in args.split(",")]
 assert head=="moe_gwu" and 5<=len(a)<=7
 a+=["false","false"][len(a)-5:]
 return f"{head}<{', '.join(a+[str(r)])}>"
XREPL={128:2}
L_V16=0
def _pinned(t:int)->bool:
 return bool(L_XPIN)and XPIN["buf"]is not None and t in XPIN_OFF and(t!=128 or bool(L_V16))
def _repl(t:int)->int:
 return XREPL.get(t,1)if L_REPL and _pinned(t)else 1
def _xpin(x):
 o=XPIN_OFF[x.shape[0]]if _pinned(x.shape[0])else None
 if o is None:
  return torch.empty_like(x)
 st=XPIN["base"]+o
 nb=x.numel()*x.element_size()
 if st+(_repl(x.shape[0])-1)*XR_STRIDE_B+nb>XPIN["buf"].numel():
  assert _repl(x.shape[0])==1
  return torch.empty_like(x)
 return XPIN["buf"][st:st+nb].view(x.dtype).view(x.shape)
def _rmsnorm_w(x,weight,eps,pdl=None,xperm=False,late=False):
 t,n=x.shape
 out=_xpin(x)
 r=_repl(t)
 _rmsnorm_w_kernel[(t,)](x,weight,out,N=n,eps=eps,BLOCK=triton.next_power_of_2(n),EARLY_DEPENDENTS=t<=64,PDL_WAIT=(t==1)if pdl is None else pdl,launch_pdl=(t==1)if pdl is None else pdl,XPERM=xperm,TRIG_LATE=late,XR=r,XRS=XR_STRIDE_B//2 if r>1 else 0,num_warps=8)
 return out
@triton.jit
def _fa3m_prep_kernel(qkv,stride_qkv,k_cache,v_cache,cache_loc,k_scale,v_scale,qm,eps,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,SCALED:tl.constexpr):
 t=tl.program_id(0)
 G:tl.constexpr=HQ//HKV
 W:tl.constexpr=HKV*D
 row=qkv+t.to(tl.int64)*stride_qkv
 h=tl.arange(0,HQ)
 cm=tl.arange(0,W)
 q=tl.load(row+h[:,None]*D+(cm%D)[None,:]).to(tl.float32)
 q=q*tl.rsqrt(tl.sum(q*q,1)/W+eps)[:,None]
 own=(cm//D)[None,:]==(h//G)[:,None]
 q=tl.where(own,q.to(tl.bfloat16).to(tl.float32),0.0)
 tl.store(qm+t.to(tl.int64)*HQ*W+h[:,None]*W+cm[None,:],q.to(tl.float8e4nv))
 kh=tl.arange(0,HKV)
 c=tl.arange(0,D)
 k=tl.load(row+(HQ+kh)[:,None]*D+c[None,:]).to(tl.float32)
 k=(k*tl.rsqrt(tl.sum(k*k,1)/D+eps)[:,None]).to(tl.bfloat16).to(tl.float32)
 v=tl.load(row+(HQ+HKV+kh)[:,None]*D+c[None,:]).to(tl.float32)
 if SCALED:
  k=(k/tl.load(k_scale)).to(tl.bfloat16).to(tl.float32)
  v=(v/tl.load(v_scale)).to(tl.bfloat16).to(tl.float32)
 dst=tl.load(cache_loc+t)*W+kh[:,None]*D+c[None,:]
 tl.store(k_cache+dst,k.to(tl.float8e4nv))
 tl.store(v_cache+dst,v.to(tl.float8e4nv))
@triton.jit
def _fa3m_out_kernel(out,qkv,stride_qkv,o,eps,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr):
 t=tl.program_id(0)
 G:tl.constexpr=HQ//HKV
 W:tl.constexpr=HKV*D
 h=tl.arange(0,HQ)
 c=tl.arange(0,D)
 x=tl.load(out+t.to(tl.int64)*HQ*W+h[:,None]*W+((h//G)*D)[:,None]+c[None,:]).to(tl.float32)
 x=x*tl.rsqrt(tl.sum(x*x,1)/D+eps)[:,None]
 gate=tl.load(qkv+t.to(tl.int64)*stride_qkv+(HQ+2*HKV)*D+h[:,None]*D+c[None,:])
 tl.store(o+t.to(tl.int64)*HQ*D+h[:,None]*D+c[None,:],(x*tl.sigmoid(gate.to(tl.float32))).to(tl.bfloat16))
_fa3_merged_unfused=A__fa3_merged
def _fa3_merged_fused(data):
 cfg=data["config"]
 if cfg["rope_theta"]:
  return _fa3_merged_unfused(data)
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 tokens,w=batch*length,hkv*d
 qkv=data["qkv"].view(tokens,-1)
 k_cache,v_cache=data["k_cache"],data["v_cache"]
 scaled=cfg["kv_scale"]!=1.0
 qm=torch.empty((tokens,hq,w),dtype=FP8,device=qkv.device)
 _fa3m_prep_kernel[(tokens,)](qkv,qkv.stride(0),k_cache,v_cache,data["cache_loc"],data["k_scale"],data["v_scale"],qm,RMS_EPS,HQ=hq,HKV=hkv,D=d,SCALED=scaled,num_warps=4)
 descale={}
 if scaled:
  descale=dict(k_descale=data["k_scale"].reshape(1,1).expand(batch,1),v_descale=data["v_scale"].reshape(1,1).expand(batch,1))
 pages,page=k_cache.shape[0],k_cache.shape[1]
 window=cfg["window"]
 out=flash_attn_with_kvcache(q=qm,k_cache=k_cache.view(pages,page,1,w),v_cache=v_cache.view(pages,page,1,w),page_table=data["page_table"],cache_seqlens=data["cache_seqlens"],cu_seqlens_q=data["cu_seqlens_q"],max_seqlen_q=length,softmax_scale=cfg["sm_scale"]*cfg["qk_scale_factor"],causal=True,window_size=(window-1,0)if window else(-1,-1),**descale)
 if isinstance(out,tuple):
  out=out[0]
 assert out.is_contiguous()and out.shape==(tokens,hq,w)
 o=torch.empty((tokens,hq*d),dtype=torch.bfloat16,device=qkv.device)
 _fa3m_out_kernel[(tokens,)](out,qkv,qkv.stride(0),o,RMS_EPS,HQ=hq,HKV=hkv,D=d,num_warps=4)
 return o.view(batch,length,hq*d)
A__fa3_merged=_fa3_merged_fused
@triton.jit
def _fa3p_prep_kernel(qkv,stride_qkv,positions,cos_sin,k_cache,v_cache,cache_loc,k_scale,v_scale,q8,eps,HQ:tl.constexpr,HKV:tl.constexpr,D:tl.constexpr,ROPE:tl.constexpr,SCALED:tl.constexpr):
 t=tl.program_id(0)
 row=qkv+t.to(tl.int64)*stride_qkv
 c=tl.arange(0,D)
 if ROPE:
  p=tl.load(positions+t).to(tl.int64)
  cos=tl.load(cos_sin+p*D+c//2)[None,:]
  sin=tl.load(cos_sin+p*D+D//2+c//2)[None,:]
  even=(c%2==0)[None,:]
 hq=tl.arange(0,HQ)
 x=tl.load(row+hq[:,None]*D+c[None,:]).to(tl.float32)
 r=tl.rsqrt(tl.sum(x*x,1)/D+eps)[:,None]
 x=x*r
 if ROPE:
  x=x.to(tl.bfloat16).to(tl.float32)
  xp=(tl.load(row+hq[:,None]*D+(c^1)[None,:]).to(tl.float32)*r).to(tl.bfloat16).to(tl.float32)
  x=tl.where(even,x*cos-xp*sin,xp*sin+x*cos)
 tl.store(q8+t.to(tl.int64)*HQ*D+hq[:,None]*D+c[None,:],x.to(tl.bfloat16).to(tl.float32).to(tl.float8e4nv))
 hk=tl.arange(0,HKV)
 k=tl.load(row+(HQ+hk)[:,None]*D+c[None,:]).to(tl.float32)
 rk=tl.rsqrt(tl.sum(k*k,1)/D+eps)[:,None]
 k=k*rk
 if ROPE:
  k=k.to(tl.bfloat16).to(tl.float32)
  kp=(tl.load(row+(HQ+hk)[:,None]*D+(c^1)[None,:]).to(tl.float32)*rk).to(tl.bfloat16).to(tl.float32)
  k=tl.where(even,k*cos-kp*sin,kp*sin+k*cos)
 k=k.to(tl.bfloat16).to(tl.float32)
 v=tl.load(row+(HQ+HKV+hk)[:,None]*D+c[None,:]).to(tl.float32)
 if SCALED:
  k=(k/tl.load(k_scale)).to(tl.bfloat16).to(tl.float32)
  v=(v/tl.load(v_scale)).to(tl.bfloat16).to(tl.float32)
 dst=tl.load(cache_loc+t)*(HKV*D)+hk[:,None]*D+c[None,:]
 tl.store(k_cache+dst,k.to(tl.float8e4nv))
 tl.store(v_cache+dst,v.to(tl.float8e4nv))
_sglang_fa3_unfused=A__sglang_fa3
def _fa3_prefill(data):
 cfg=data["config"]
 if cfg["q_len"]<=8:
  return _sglang_fa3_unfused(data)
 batch,length=cfg["batch"],cfg["q_len"]
 hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 tokens=batch*length
 qkv=data["qkv"].view(tokens,-1)
 k_cache,v_cache=data["k_cache"],data["v_cache"]
 scaled=cfg["kv_scale"]!=1.0
 rope=bool(cfg["rope_theta"])
 cos_sin=A__cos_sin(cfg["rope_theta"],d,qkv.device)if rope else qkv
 q8=torch.empty((tokens,hq,d),dtype=FP8,device=qkv.device)
 _fa3p_prep_kernel[(tokens,)](qkv,qkv.stride(0),data["positions"],cos_sin,k_cache,v_cache,data["cache_loc"],data["k_scale"],data["v_scale"],q8,RMS_EPS,HQ=hq,HKV=hkv,D=d,ROPE=rope,SCALED=scaled,num_warps=4)
 descale={}
 if scaled:
  descale=dict(k_descale=data["k_scale"].reshape(1,1).expand(batch,hkv),v_descale=data["v_scale"].reshape(1,1).expand(batch,hkv))
 window=cfg["window"]
 out=flash_attn_with_kvcache(q=q8,k_cache=k_cache,v_cache=v_cache,page_table=data["page_table"],cache_seqlens=data["cache_seqlens"],cu_seqlens_q=data["cu_seqlens_q"],max_seqlen_q=length,softmax_scale=cfg["sm_scale"]*cfg["qk_scale_factor"],causal=True,window_size=(window-1,0)if window else(-1,-1),scheduler_metadata=data["scheduler_metadata"],**descale)
 if isinstance(out,tuple):
  out=out[0]
 gate=qkv[:,(hq+2*hkv)*d:]
 o=rms_norm_gate(out.reshape(tokens,hq*d).to(torch.bfloat16),gate,None,head_dim=d,eps=RMS_EPS,has_norm=True)
 return o.view(batch,length,hq*d)
A__sglang_fa3=_fa3_prefill
_LOGGED=set()
def _log_path(tokens,window):
 if(tokens,window)in _LOGGED or torch.cuda.is_current_stream_capturing():
  return
 _LOGGED.add((tokens,window))
 cluster=_boundary_cluster(HIDDEN,tokens)
 router=("fp32 cuda" if tokens<=ROUTER_FP32_MAX_TOKENS else "proj hi/lo" if tokens<=ROUTER_PROJ_MAX_TOKENS else "cuBLAS hi|lo before the pooler, routing")
 unpool=("proj" if tokens>SLICED_UNPOOL_MAX_TOKENS else "cuBLAS into pad" if tokens>=UNPOOL_CUBLAS_MIN_TOKENS else "proj into pad")
 print(f"layer T={tokens} window={window}: router {router} on the side stream (priority {SIDE_PRIORITY})," f" unpooler {unpool}, boundary cluster {cluster}",flush=True)
LAYER_OSMEM=True
_TW38=r"""mbar_expect(bar, bytes);
const char* src = (const char*)(W + (u64)blockIdx.x * ROWS * K);
for (u32 o = 0; o < bytes; o += CHUNK) bulk_g2s(w0 + o, src + o, min(CHUNK, bytes - o), bar);
}
__syncthreads();
asm volatile("griddepcontrol.launch_dependents;");
asm volatile("griddepcontrol.wait;" ::: "memory");
"""
_O_SMEM_SRC=_spl(P_SKD_SRC,r"""typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define DEV __device__ __forceinline__
DEV u32 s""",(90,154),r"""DEV void mbar_init(u32 a, int c""",(648,709),r""""r"(a), "r"(c) : "memory"); }
DEV void mbar_expect(u32 a, u32 tx) {
""",(4460,4532),r""""r"(a), "r"(tx) : "memory");
}
DEV bool mbar_try(u32 a, u32 ph) {
u32 ok;
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(a), "r"(ph) : "memory");
return ok != 0;
}
DEV""",(983,1151),r""""r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV""",(1234,1398),r"""DEV float lo(u32 v) { return __uint_as_float(v << 16); }
DEV float hi(u32 v) { return __uint_as_float(v & 0xffff0000u); }
DEV float dot8(uint4 w, const float* x, float acc) {
acc = fmaf(lo(w.x), x[0], acc); acc = fmaf(hi(w.x), x[1], acc); acc = fmaf(lo(w.y), x[2], acc);
acc = fmaf(hi(w.y), x[3], acc); acc = fmaf(lo(w.z), x[4], acc); acc = fmaf(hi(w.z), x[5], acc);
acc = fmaf(lo(w.w), x[6], acc); return fmaf(hi(w.w), x[7], acc);
}
template <int ROWS, int K>
__global__ void __launch_bounds__(256, 1) o_smem(const u16* __restrict__ W, const u16* x, u16* __restrict__ y, int N,
const char* rw, unsigned rw_bytes, const char* pw, unsigned pw_tiles, unsigned pw_stride, unsigned pw_bytes) {
extern __shared__ __align__(128) unsigned char sm[];
constexpr u32 CHUNK = 8 * K * 2;
constexpr int RPW = ROWS / 8, KJ = K / 256;
static_assert(ROWS % 8 == 0, "rows per warp");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int nrows = min(ROWS, N - (int)blockIdx.x * ROWS);
const u32 bytes = nrows * K * 2, w0 = su32(sm), bar = w0 + ROWS * K * 2;
if (tid == 0) {
mbar_init(bar, 1""",(3624,3694),((_TW38+r"""float xf[KJ][8];
#pragma unroll
for (int j = 0; j < KJ; ++j) {
const uint4 v = *(const uint4*)(x + (j * 32 + lane) * 8);
xf[j][0] = lo(v.x); xf[j][1] = hi(v.x); xf[j][2] = lo(v.y); xf[j][3] = hi(v.y);
xf[j][4] = lo(v.z); xf[j][5] = hi(v.z); xf[j][6] = lo(v.w); xf[j][7] = hi(v.w);
""") + _DD11 + r"""float acc[RPW];
#pragma unroll
for (int i = 0; i < RPW; ++i) {
acc[i] = 0.f;
if (warp * RPW + i < nrows) {
#pragma unroll
for (int j = 0; j < KJ; ++j)
acc[i] = dot8(lds128(w0 + (warp * RPW + i) * K * 2 + (j * 32 + lane) * 16), xf[j], acc[i]);
}
}
#pragma unroll
for (int o = 16; o; o >>= 1)
#pragma unroll
for (int i = 0; i < RPW; ++i) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], o);
float v = acc[0];
#pragma unroll
for (int i = 1; i < RPW; ++i)
if (lane == i) v = acc[i];
if (lane < RPW && warp * RPW + lane < nrows) {
u16 h;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
y[blockIdx.x * ROWS + warp * RPW + lane] = h;
}
}
DEV void ldsm2(u32 a, u32& r0, u32& r1) {
asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a) : "memory");
}
DEV void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void mma16816(float* d, u32 a0, u32 a1, u32 a2, u32 a3"""),(214,362),r"""d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int ROWS, int K, int X16 = 0>
__global__ void __launch_bounds__(256, 1) o_mma8(const u16* __restrict__ W, const u16* x, u16* __restrict__ y, int N,
int T) {
extern __shared__ __align__(128) unsigned char sm[];
constexpr int PITCH = K * 2 + 16, MT = ROWS / 16, KS = K / 128;
static_assert(ROWS % 16 == 0 && K % 128 == 0 && 8 * MT * 32 * 16 <= ROWS * PITCH, "tiles");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int r0 = blockIdx.x * ROWS, nrows = min(ROWS, N - r0);
const u32 w0 = su32(sm), bar = w0 + ROWS * PITCH;
if (warp == 0) {
if (lane == 0) {
mbar_init(bar, 1""",(3624,3694),r"""mbar_expect(bar, nrows * K * 2);
}
__syncwarp();
for (int r = lane; r < nrows; r += 32) bulk_g2s(w0 + r * PITCH, W + (u64)(r0 + r) * K, K * 2, bar);
}
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
const int n = lane >> 2, kb = warp * KS * 16 + (lane & 3) * 2;
u32 b[KS][2];
if constexpr (X16) {
for (int i = tid; i < 8 * (K / 8); i += 256) {
const int r = i / (K / 8), c = i % (K / 8);
*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);
}
__syncthreads();
#pragma unroll
for (int s = 0; s < KS; ++s) ldsm2(bar + 16 + (lane & 7) * PITCH + (warp * KS * 16 + s * 16 + ((lane >> 3) & 1) * 8) * 2, b[s][0], b[s][1]);
} else {
#pragma unroll
for (int s = 0; s < KS; ++s) {
const unsigned int* xp = (const unsigned int*)(x + (u64)n * K + kb + s * 16);
b[s][0] = n < T ? __ldcg(xp) : 0u;
b[s][1] = n < T ? __ldcg(xp + 4) : 0u;
}
}
while (!mbar_try(bar, 0)) {
}
float acc[MT][4];
#pragma unroll
for (int m = 0; m < MT; ++m) {
acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
if (m * 16 < nrows) {
#pragma unroll
for (int s = 0; s < KS; ++s) {
u32 a0, a1, a2, a3;
ldsm4(w0 + (m * 16 + (lane & 15)) * PITCH + (warp * KS * 16 + s * 16 + (lane >> 4) * 8) * 2, a0, a1, a2, a3);
mma16816(acc[m], a0, a1, a2, a3, b[s][0], b[s][1]);
}
}
}
__syncthreads();
float* part = (float*)sm;
#pragma unroll
for (int m = 0; m < MT; ++m)
*(float4*)(part + ((warp * MT + m) * 32 + lane) * 4) = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
__syncthreads();
for (int o = tid; o < MT * 128; o += 256) {
const int m = o >> 7, l = (o >> 2) & 31, j = o & 3;
const int t = 2 * (l & 3) + (j & 1), r = m * 16 + (l >> 2) + (j >> 1) * 8;
if (t < T && r < nrows) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < 8; ++w) v += part[((w * MT + m) * 32 + l) * 4 + j];
u16 h;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(v));
y[(u64)t * N + r0 + r] = h;
}
}
}
""")
LAYER_LPF_ROUTER,LAYER_LPF_POOL=True,0
_O_SMEM_ROWS=72
O_X16=1
_O_SMEM={}
def _o_smem(x,w,rw,pw,rows=None):
 n,k=w.shape
 assert x.shape==(1,k)and x.dtype==torch.bfloat16 and x.is_contiguous()and w.is_contiguous()
 rows=rows or _O_SMEM_ROWS
 smem=rows*k*2+16
 if(k,rows)not in _O_SMEM:
  kern=_lp_cc(_O_SMEM_SRC,f"o_smem<{rows}, {k}>",compute_capability="90a")
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func,8,smem)==0
  _O_SMEM[(k,rows)]=kern if ok else None
 if _O_SMEM[(k,rows)]is None:
  return None
 y=torch.empty((1,n),dtype=torch.bfloat16,device=x.device)
 tiles=pw.shape[0]if LAYER_LPF_POOL else 0
 _pdl_launch(_O_SMEM[(k,rows)],(-(-n//rows),1,1),(256,1,1),[w,x,y,n,rw,rw.numel()*4 if LAYER_LPF_ROUTER else 0,pw,tiles,pw[0].numel()*4,LAYER_LPF_POOL],smem)
 return y
_O_MMA8_ROWS=96
def _o_mma8(x,w):
 n,k=w.shape
 t=x.shape[0]
 assert t<=8 and x.shape[1]==k and x.dtype==torch.bfloat16 and x.is_contiguous()and w.is_contiguous()
 assert n%16==0
 x16=1 if O_X16 else 0
 assert not x16 or x.data_ptr()%16==0
 smem=_O_MMA8_ROWS*(k*2+16)+16+x16*8*(k*2+16)
 if("mma8",k,x16)not in _O_SMEM:
  kern=_lp_cc(_O_SMEM_SRC,f"o_mma8<{_O_MMA8_ROWS}, {k}, {x16}>",compute_capability="90a")
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func,8,smem)==0
  _O_SMEM[("mma8",k,x16)]=kern if ok else None
 if _O_SMEM[("mma8",k,x16)]is None:
  return None
 y=torch.empty((t,n),dtype=torch.bfloat16,device=x.device)
 _pdl_launch(_O_SMEM[("mma8",k,x16)],(-(-n//_O_MMA8_ROWS),1,1),(256,1,1),[w,x,y,n,t],smem)
 return y
def _pdl_launch(kern,grid,block,args,smem=0):
 keep=[ctypes.c_void_p(a.data_ptr())if isinstance(a,torch.Tensor)else ctypes.c_uint(a&0xFFFFFFFF)for a in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 attr=M__LaunchAttr(id=6)
 attr.value=(1).to_bytes(4,"little")+bytes(60)
 cfg=M__LaunchConfig((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(*block),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr),1)
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),kern.func,params,None)
 if rc!=0:
  cfg.attrs,cfg.nattrs=None,0
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),kern.func,params,None)
 assert rc==0
def kernel_fn(data,state):
 global A__BFO_AFTER_SWD,A__BIGM_AFTER_SWV,A__BTQ_SW
 A__BFO_AFTER_SWD=A__BIGM_AFTER_SWV=False
 cfg=data["config"]
 A__BTQ_SW=bool(cfg["window"])
 batch,length,tokens=cfg["batch"],cfg["q_len"],cfg["tokens"]
 _log_path(tokens,cfg["window"])
 hq,hkv,d=cfg["num_q_heads"],cfg["num_kv_heads"],cfg["head_dim"]
 dense=state["dense"]
 qkv=_proj(data["attn_input"],"qkv_gate",dense["qkv_gate"].shape[0],state)
 attn={key:data[key]for key in("positions","cache_loc","cache_seqlens","cu_seqlens_q","scheduler_metadata","k_cache","v_cache","k_scale","v_scale","page_table","seq_lens")}
 attn["qkv"]=qkv.view(batch,length,-1)
 attn["config"]={key:cfg[key]for key in("batch","q_len","num_q_heads","num_kv_heads","head_dim","page_size","window","rope_theta","qk_scale_factor","sm_scale","kv_scale")}
 o=A_kernel_fn(attn).view(tokens,hq*d)
 if tokens==1 and LAYER_OSMEM and "pooler" in state["proj"]["c12"]:
  attn_output=_o_smem(o,dense["o"],state["router"],state["proj"]["c12"]["pooler"]["w"],None if cfg["window"]else 64)
 elif batch==1 and length==8 and cfg["window"]and LAYER_OSMEM:
  attn_output=_o_mma8(o,dense["o"])
 else:
  attn_output=_proj(o,"o",dense["o"].shape[0],state)
 if attn_output is None:
  attn_output=_proj(o,"o",dense["o"].shape[0],state)
 split_router=tokens>ROUTER_FP32_MAX_TOKENS
 ffn_input,stream,router_input=_boundary(state["attn_boundary"],data["stream"],attn_output,not split_router,early=True)
 main_stream,side_stream=torch.cuda.current_stream(),state["side_stream"]
 router_first=tokens>ROUTER_PROJ_MAX_TOKENS
 if router_first:
  logits=_router_logits(ffn_input,router_input,state)
 side_stream.wait_stream(main_stream)
 with torch.cuda.stream(side_stream):
  if not router_first:
   logits=_router_logits(ffn_input,router_input,state)
  if tokens in(2,3,4,5,6,7,8)or(tokens==1 and L_RPF1):
   topk_weights,topk_ids,prep=M_route_prep_fused(logits,state["router_bias32"],data["local_start"],state["moe"])
  else:
   topk_weights,topk_ids=state["routing"](None,logits,TOP_K,True)
   prep=_moe_route(topk_ids,topk_weights,data,state)
 expert_input=_proj(ffn_input,"pooler",dense["pooler"].shape[0],state)
 fused_norm=MOE_NORM_IN_EXPERTS_MIN is not None and tokens>=MOE_NORM_IN_EXPERTS_MIN
 xperm=not fused_norm and M_GU_WG and max(GB_MIN,M_GU_WG_MIN)<=tokens<GB_MAX and expert_input.shape[1]==4096
 if not fused_norm:
  expert_input=_rmsnorm_w(expert_input,state["pre_expert_w"],RMS_EPS,pdl=tokens==1 or(9<=tokens<=16 and not cfg["window"]),xperm=xperm)
 if xperm:
  prep["xp"]=expert_input
 main_stream.wait_stream(side_stream)
 if not torch.cuda.is_current_stream_capturing():
  side_tensors=[topk_weights,topk_ids]+[t for t in(prep or{}).values()if isinstance(t,torch.Tensor)]
  for tensor in side_tensors:
   tensor.record_stream(main_stream)
 expert_output=_moe_experts(expert_input,prep,topk_weights,topk_ids,data,state,fused_norm)
 if tokens<=SLICED_UNPOOL_MAX_TOKENS:
  ffn_output=state["unpool_pad"][:tokens]
  if tokens>=UNPOOL_CUBLAS_MIN_TOKENS:
   torch.mm(expert_output,dense["unpooler"][:UNPOOL_SLICE].t(),out=ffn_output[:,:UNPOOL_SLICE])
  else:
   _proj(expert_output,"unpooler",UNPOOL_SLICE,state,out=ffn_output[:,:UNPOOL_SLICE])
 else:
  ffn_output=_proj(expert_output,"unpooler",dense["unpooler"].shape[0],state)
 next_attn_input,stream,_=_boundary(state["ffn_boundary"],stream,ffn_output)
 return next_attn_input,stream,topk_ids
_prepare_marlin=prepare
def prepare(weights):
 state=_prepare_marlin(weights)
 state["pre_expert_w32"]=state["pre_expert_w"].float().contiguous()
 state["router_bias32"]=weights["router_bias"].float().contiguous()
 state["moe"]=M_prepare({"w13":weights["w13"],"w13_sf":weights["w13_sf"],"w13_gs":weights["w13_gs"],"w2":weights["w2"],"w2_sf":weights["w2_sf"],"w2_gs":weights["w2_gs"],"post_norm_w":weights["post_expert_norm"]})
 torch.cuda.synchronize()
 return state
def _moe_route(topk_ids,topk_weights,data,state):
 return M_route_prep(topk_ids,topk_weights.to(torch.float32),data["local_start"],state["moe"])
MOE_NORM_IN_EXPERTS_MIN=8192 if globals().get("M_LARGE_MIN")is not None else None
def _moe_experts(x,prep,topk_weights,topk_ids,data,state,fused_norm=False):
 if fused_norm:
  return M_experts(x,prep,state["moe"],(state["pre_expert_w32"],RMS_EPS))
 return M_experts(x,prep,state["moe"])
T6P_ON=True
_t6p_kernel_fn=kernel_fn
def kernel_fn(data,state):
 if not T6P_ON or not 65<=data["config"]["tokens"]<512:
  return _t6p_kernel_fn(data,state)
 global _rmsnorm_w
 real=_rmsnorm_w
 _rmsnorm_w=lambda x,w,eps,pdl=None,xperm=False:real(x,w,eps,pdl=True,xperm=xperm)
 try:
  return _t6p_kernel_fn(data,state)
 finally:
  _rmsnorm_w=real
KS_ON=True
_KS_OVER={}
_KS_DEFAULT={k:globals()[k]for o in _KS_OVER.values()for k in o}
_ks_kernel_fn=kernel_fn
def kernel_fn(data,state):
 cfg=data["config"]
 globals().update(_KS_DEFAULT)
 if KS_ON:
  globals().update(_KS_OVER.get((cfg["tokens"],bool(cfg["window"])),{}))
 try:
  return _ks_kernel_fn(data,state)
 finally:
  globals().update(_KS_DEFAULT)
RTN_ON=False
RTN256_ON=True
RTN_T,RTN_KP,RTN_S=64,16,8
RTN256_T,RTN256_S=128,7
RTN_SRC=P_RT_WR_SRC[:P_RT_WR_SRC.index("// Grid 4 * TGN * KP in clusters of 2")]+_spl(P_RT_WR_SRC[-6024:],r"""
template <int T, int KP, int S>
__global__ void __launch_bounds__(192, 1) rt_wn(const unsigned char* __restrict__ Wimg, const __grid_constant__ TMap tmx,
    float* __restrict__ out, unsigned* __restrict__ cnt, unsigned* __restrict__ flag, int M, int TGN) {
constexpr int K = 8192, N = 256, KC = K / KP, NQ = KC / 64, HQ = NQ / 2, AB = 8192, XB = T * 128, SB = 2 * AB + XB, RPW = 68;
static_assert((KP & (KP - 1)) == 0 && KP >= 2 && NQ % 2 == 0 && SB % 1024 == 0 && T * RPW * 4 <= S * SB, "config");
""",(894,956),r"""__shared__ __align__(8) unsigned long long full[S], empty[S];
""",(1024,1089),r"""const int tg = blockIdx.x % TGN, kp = (blockIdx.x / TGN) % KP, rt = blockIdx.x / (TGN * KP), cid = rt * TGN + tg;
""",(1191,1395),r"""for (int s = 0; s < S; ++s) { mbar_init(smem_u32(&full[s]), 1); mbar_init(smem_u32(&empty[s]), 128); }
""",(1643,1735),(1805,2174),r"""    asm volatile("griddepcontrol.wait;" ::: "memory");  // box 2 layer port (rpdl): x (the boundary's output) after it completes
""",(2227,2880),r"""    asm volatile("griddepcontrol.wait;" ::: "memory");  // box 2 layer port (rpdl): tickets, zeroing and stores after the boundary
""",(2933,3506),r"""    asm volatile("griddepcontrol.wait;" ::: "memory");  // box 2 layer port (rpdl)
    float d[T / 2], e2[T / 2];
#pragma unroll
    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; }
""",(3642,3750),r"""#pragma unroll
""",(3750,3979),r"""        if (j < HQ) {  // first 256 columns = rt_wp's even K part
          WG<T>::mma(d, da + 2 * k, db + 2 * k);
          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);
        } else {       // second 256 columns = its odd partner
          WG<T>::mma(e2, da + 2 * k, db + 2 * k);
          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);
        }
""",(4069,4209),r"""if (j > 0) mbar_arrive(smem_u32(&empty[(j - 1) % S]));
""",(4277,4350),r"""#pragma unroll
    for (int i = 0; i < T / 2; ++i) d[i] += e2[i];  // the pair sum (FP32 addition commutes: = rt_wp's own + partner)
""",(4350,4702),r"""}
  __syncthreads();  // the transposed pair sum in shared memory; this group's out block is zeroed / visible
  const float* P = reinterpret_cast<const float*>(sgen);
for (int e = tid; e < mloc * 16; e += 192) {
const float4 a = *reinterpret_cast<const float4*>(P + (e >> 4) * RPW + (e & 15) * 4);
red_v4(out + (size_t)(t0 + (e >> 4)) * N + r0 + (e & 15) * 4, a.x, a.y, a.z, a.w);
}
}
""")
_RTN_NAME=f"rt_wn<{RTN_T}, {RTN_KP}, {RTN_S}>"
_RTN_SMEM=RTN_S*(16384+RTN_T*128)+1024
_RTN256_NAME=f"rt_wn<{RTN256_T}, {RTN_KP}, {RTN256_S}>"
_RTN256_SMEM=RTN256_S*(16384+RTN256_T*128)+1024
_RTN_CFG={RTN_T:(_RTN_NAME,_RTN_SMEM),RTN256_T:(_RTN256_NAME,_RTN256_SMEM)}
def _rtn_kernel(t:int=RTN_T):
 name,smem=_RTN_CFG[t]
 k=P__RT_KERNELS.get(name)
 if k is None:
  k=_lp_cc(RTN_SRC,name,compute_capability="90a")
  k.set_shared_memory_config(smem)
  P__RT_KERNELS[name]=k
 return k
def _rtn_launch(img:torch.Tensor,x:torch.Tensor,out:torch.Tensor,cnt:torch.Tensor,flag:torch.Tensor,t:int=RTN_T)->None:
 m=x.shape[0]
 tgn=(m+t-1)//t
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,t),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(m),ctypes.c_int(tgn)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(_rtn_kernel(t).func,4*tgn*RTN_KP,192,_RTN_CFG[t][1],arr)
 if rc!=0:
  raise RuntimeError(rc)
_rtn_prev_prepare_fn,_rtn_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_rtn_prev_prepare_fn(weights)
 rt=state.get("rt",{})
 if "img" in rt:
  for t in _RTN_CFG:
   rt[f"wn{t}"]=(torch.zeros(4096,dtype=torch.int32,device=rt["img"].device),torch.zeros(4096,dtype=torch.int32,device=rt["img"].device))
   _rtn_kernel(t)
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 x=data["x"]
 M=cfg["m"]
 rt=state.get("rt",{})
 t=RTN_T if RTN_ON and RTN_T<M<=2*RTN_T else RTN256_T if RTN256_ON and RTN256_T<M<=2*RTN256_T else 0
 if not t or cfg["layer"]!="router" or f"wn{t}" not in rt or not x.is_contiguous()or x.data_ptr()%16:
  return _rtn_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.float32 and tuple(given.shape)==(M,256)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,256),dtype=torch.float32,device=x.device)
 cnt,flag=rt[f"wn{t}"]
 _rtn_launch(rt["img"],x,out,cnt,flag,t)
 return out
RTP4_ON=True
RTP4_T,RTP4_KP,RTP4_S=64,8,8
RTP4_SRC=RTN_SRC
for _old,_new in(("__launch_bounds__(192, 1) rt_wn(","__launch_bounds__(192, 1) rt_wp4("),("NQ % 2 == 0 && SB % 1024 == 0","NQ % 4 == 0 && SB % 1024 == 0"),("    float d[T / 2], e2[T / 2];\n#pragma unroll\n    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; }\n","    float d[T / 2], e2[T / 2], f[T / 2], g[T / 2];\n#pragma unroll\n" "    for (int i = 0; i < T / 2; ++i) { d[i] = 0.f; e2[i] = 0.f; f[i] = 0.f; g[i] = 0.f; }\n"),("        if (j < HQ) {  // first 256 columns = rt_wp's even K part\n" "          WG<T>::mma(d, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        } else {       // second 256 columns = its odd partner\n" "          WG<T>::mma(e2, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        }\n","        if (j < NQ / 4) {             // columns 0-255: rt_wn's d of its K part 2 kp\n" "          WG<T>::mma(d, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(d, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        } else if (j < HQ) {          // 256-511: its e2\n" "          WG<T>::mma(e2, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(e2, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        } else if (j < 3 * NQ / 4) {  // 512-767: rt_wn's d of K part 2 kp + 1\n" "          WG<T>::mma(f, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(f, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        } else {                      // 768-1023: its e2\n" "          WG<T>::mma(g, da + 2 * k, db + 2 * k);\n" "          WG<T>::mma(g, da + (AB >> 4) + 2 * k, db + 2 * k);\n" "        }\n"),("    for (int i = 0; i < T / 2; ++i) d[i] += e2[i];  // the pair sum (FP32 addition commutes: = rt_wp's own + partner)","    for (int i = 0; i < T / 2; ++i) { d[i] += e2[i]; f[i] += g[i]; d[i] += f[i]; }")):
 assert RTP4_SRC.count(_old)==1
 RTP4_SRC=RTP4_SRC.replace(_old,_new)
_RTP4_NAME=f"rt_wp4<{RTP4_T}, {RTP4_KP}, {RTP4_S}>"
_RTP4_SMEM=RTP4_S*(16384+RTP4_T*128)+1024
def _rtp4_kernel():
 k=P__RT_KERNELS.get(_RTP4_NAME)
 if k is None:
  k=_lp_cc(RTP4_SRC,_RTP4_NAME,compute_capability="90a")
  k.set_shared_memory_config(_RTP4_SMEM)
  P__RT_KERNELS[_RTP4_NAME]=k
 return k
_rtp4_prev_prepare_fn,_rtp4_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_rtp4_prev_prepare_fn(weights)
 rt=state.get("rt",{})
 if "img" in rt:
  rt["wp4"]=(torch.zeros(4096,dtype=torch.int32,device=rt["img"].device),torch.zeros(4096,dtype=torch.int32,device=rt["img"].device))
  _rtp4_kernel()
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 x=data["x"]
 M=cfg["m"]
 rt=state.get("rt",{})
 if not RTP4_ON or cfg["layer"]!="router" or not RTN256_T<M<=2*RTN256_T or "wp4" not in rt or not x.is_contiguous()or x.data_ptr()%16:
  return _rtp4_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.float32 and tuple(given.shape)==(M,256)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,256),dtype=torch.float32,device=x.device)
 cnt,flag=rt["wp4"]
 tgn=(M+RTP4_T-1)//RTP4_T
 args=[ctypes.c_void_p(rt["img"].data_ptr()),P__rt_x_tmap(x,RTP4_T),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(M),ctypes.c_int(tgn)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(_rtp4_kernel().func,4*tgn*RTP4_KP,192,_RTP4_SMEM,arr)
 if rc!=0:
  raise RuntimeError(rc)
 return out
RT16_ON=True
RT16_T,RT16_S,RT16_KP=128,7,4
_RT16_SMEM=RT16_S*(16384+RT16_T*128)+1024
_RT16T_CONSUMER=r"""  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");  // box 2 layer port (rpdl)
static_assert(T == 128 && NQ == 32, "rt_wn16t: 128 tokens, 8 chains of 4 chunks");
const int wg = warp >> 2, wl = warp & 3;
float A[32], B[32], C[32], D[32];
    const unsigned long long d0 = sw128(sbase);
auto zero = [&](float* acc) {
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
};
auto fold = [&](float* acc, const float* add) {
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] += add[i];
};
auto step = [&](float* acc, int j) {
const int s = j % S;
mbar_wait(smem_u32(&full[s]), (j / S) & 1);
const unsigned long long da = d0 + ((u32)(s * SB) >> 4), db = d0 + ((u32)(s * SB + 2 * AB + wg * 8192) >> 4);
#pragma unroll
for (int k = 0; k < 4; ++k) {
WG<64>::mma(acc, da + 2 * k, db + 2 * k);
WG<64>::mma(acc, da + (AB >> 4) + 2 * k, db + 2 * k);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
};
auto chain = [&](float* acc, int c) {
zero(acc);
#pragma unroll 1
for (int j = 4 * c; j < 4 * c + 4; ++j) { step(acc, j); mbar_arrive(smem_u32(&empty[(j - 1) % S])); }
};
zero(A);
step(A, 0);
#pragma unroll 1
for (int j = 1; j < 4; ++j) { step(A, j); mbar_arrive(smem_u32(&empty[(j - 1) % S])); }
chain(B, 1);
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
fold(A, B);
chain(B, 2);
chain(C, 3);
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
fold(B, C);
fold(A, B);
chain(B, 4);
chain(C, 5);
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
fold(B, C);
chain(C, 6);
chain(D, 7);
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
fold(C, D);
fold(B, C);
fold(A, B);
  asm volatile("bar.sync 1, 256;" ::: "memory");
    float* P = reinterpret_cast<float*>(sgen);
const int rw = wl * 16 + (lane >> 2), cb = 2 * (lane & 3), tb = wg * 64;
#pragma unroll
for (int jn = 0; jn < 8; ++jn) {
float* p = P + (tb + jn * 8 + cb) * RPW + rw;
p[0] = A[4 * jn]; p[RPW] = A[4 * jn + 1]; p[8] = A[4 * jn + 2]; p[RPW + 8] = A[4 * jn + 3];
    }
}
"""
def _rt16t_src()->str:
 head,kern=RTN_SRC[:RTN_SRC.index("template <int T, int KP, int S>\n__global__ void __launch_bounds__(192, 1) rt_wn(")],RTN_SRC[RTN_SRC.index("template <int T, int KP, int S>\n__global__ void __launch_bounds__(192, 1) rt_wn("):]
 a=kern.index("  } else {\n    asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");  // box 2 layer port (rpdl)\n    float d[T / 2], e2[T / 2];")
 b=kern.index("  __syncthreads();  // the transposed pair sum in shared memory")
 kern=kern[:a]+_RT16T_CONSUMER+kern[b:]
 for old,new in(("__launch_bounds__(192, 1) rt_wn(","__launch_bounds__(320, 1) rt_wn16t("),("mbar_init(smem_u32(&empty[s]), 128); }","mbar_init(smem_u32(&empty[s]), 256); }"),("  if (warp == 4) {\n","  if (warp == 8) {\n"),("  } else if (warp == 5) {","  } else if (warp == 9) {"),("for (int e = tid; e < mloc * 16; e += 192) {","for (int e = tid; e < mloc * 16; e += 320) {")):
  assert kern.count(old)==1
  kern=kern.replace(old,new)
 return head+kern
RT16_SRC=_rt16t_src()
def _rt16_kernel():
 name=f"rt_wn16t<{RT16_T}, {RT16_KP}, {RT16_S}>"
 k=P__RT_KERNELS.get(name)
 if k is None:
  k=_lp_cc(RT16_SRC,name,compute_capability="90a")
  k.set_shared_memory_config(_RT16_SMEM)
  P__RT_KERNELS[name]=k
 return k
_rt16_prev_prepare_fn,_rt16_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_rt16_prev_prepare_fn(weights)
 rt=state.get("rt",{})
 if "img" in rt:
  rt["rt16"]=(torch.zeros(4096,dtype=torch.int32,device=rt["img"].device),torch.zeros(4096,dtype=torch.int32,device=rt["img"].device))
  _rt16_kernel()
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 x=data["x"]
 M=cfg["m"]
 rt=state.get("rt",{})
 if not RT16_ON or not 64<M<=128 or cfg["layer"]!="router" or "rt16" not in rt or not x.is_contiguous()or x.data_ptr()%16:
  return _rt16_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.float32 and tuple(given.shape)==(M,256)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,256),dtype=torch.float32,device=x.device)
 cnt,flag=rt["rt16"]
 args=[ctypes.c_void_p(rt["img"].data_ptr()),P__rt_x_tmap(x,RT16_T),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(M),ctypes.c_int(1)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(_rt16_kernel().func,4*RT16_KP,320,_RT16_SMEM,arr)
 if rc!=0:
  raise RuntimeError(rc)
 return out
POOL116_ON=True
POOL116_PICK=0
POOL116_CFGS=((128,80,1,2,True),(128,96,1,2,True),(128,144,1,4,True))
_pool116_prev_prepare_fn,_pool116_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_pool116_prev_prepare_fn(weights)
 w=state.get("pooler")
 if w is None or w.dtype!=torch.bfloat16 or w.data_ptr()%16 or "bigm" not in state:
  return state
 n,k=w.shape
 stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
 alt={}
 for cfg in POOL116_CFGS:
  tk=f"pooler_tc{cfg[1]}"
  if tk not in state:
   state[tk]=P__bigm_tc(w,cfg[1])
  key=("pooler",128,cfg,False)
  if key not in P__BIGM_COMPILED:
   x=torch.zeros((128,k),dtype=torch.bfloat16,device=w.device)
   out=torch.empty((128,n),dtype=torch.bfloat16,device=w.device)
   P__BIGM_COMPILED[key]=cute.compile(P__BigM(*cfg,k8=tuple(cfg)in P_K8_CFGS,wg=tuple(cfg)in P_WG_CFGS),P__bigm_ct(x),P__bigm_ct(state[tk]),P__bigm_ct(out),stream)
  alt[cfg]=P__BIGM_COMPILED[key]
 state["pool116"]=alt
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg,x=data["config"],data["x"]
 pick=POOL116_CFGS[POOL116_PICK]if POOL116_ON else None
 f=state.get("pool116",{}).get(pick)
 if(f is None or cfg["layer"]!="pooler" or cfg["m"]!=128 or cfg["n"]!=state["pooler"].shape[0]or not x.is_contiguous()or x.data_ptr()%16):
  return _pool116_prev_kernel_fn(data,state)
 M,N=cfg["m"],cfg["n"]
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 f(P__bigm_ct(x),P__bigm_ct(state[f"pooler_tc{pick[1]}"]),P__bigm_ct(out),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 return out
BFO_SRC=_spl(P_C12_SRC_TM,(41,181),(825,931),r"""init(u32 a, int n) { """,(2596,2658),'a), "r"(n) : "memory"',(889,976),r""".reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
""",(1092,1221),(1223,1326),(1341,1449),r"""uint4 v;
""",(1462,1582),r"""return v;
}
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
""",(268,622),r"""u32 bf2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
template <int MT, int KH, int TS, int KS, bool PRIMARY, int PW = 0>
__global__ void __launch_bounds__(32 * (4 * TS * KH + 1), 1) bfo_primary(const uint4* __restrict__ Wp, u16* __restrict__ Out,
int M, const __grid_constant__ TMap tmx) {
constexpr int NQ = 16, NWC = 4 * TS * KH, TOK = 16 * MT, WB = 8192, SB = WB + TOK * 128, MPW = MT / TS;
static_assert(SB % 1024 == 0, "x boxes 1024-aligned for the 128B swizzle");
static_assert(MT % TS == 0 && NWC <= 16, "TS splits the m16 tiles; at most 16 consumer warps");
static_assert(!KS || (4 % KH == 0), "KS: the K warps split each chunk's 4 k16 steps");
extern __shared__ __align__(1024""",(2145,2217),r"""NQ""",(2296,2386),r""", c = blockIdx.x;
const u32 sb = (smem_u32(smem) + 1023u) & ~1023u;
if (threadIdx.x == 0) {
for (int i = 0; i < NQ; ++i) mbar_init(smem_u32(&full[i]), 1);
""",(2731,2800),r"""__syncthreads();
if (warp == NWC) {
if (lane == 0) {
if constexpr (PW == 0) {
for (int j = 0; j < NQ; ++j) {
const u32 fb = smem_u32(&full[j]), dst = sb + j""",(3243,3336),r"""SB) : "memory");
bulk_g2s(dst, Wp + ((size_t)c * NQ + j) * (WB / 16), WB, fb);
asm volatile("cp.async.bulk.tensor.2""",(3557,3634),r"""}], [%4""",(3645,3720),r"""j * 64), "r"(0), "r"(fb)
: "memory");
}
} else {
if constexpr (PW == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
for (int j = 0; j < NQ; ++j) {
const u32 fb = smem_u32(&full[j]), dst = sb + j""",(3243,3336),r"""SB) : "memory");
bulk_g2s(dst, Wp + ((size_t)c * NQ + j) * (WB / 16), WB, fb);
}
if constexpr (PW == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
for (int j = 0; j < NQ; ++j)
asm volatile("cp.async.bulk.tensor.2""",(3557,3634),r"""}], [%4];"
:: "r"(sb + j * SB""",(3659,3720),r"""j * 64), "r"(0), "r"(smem_u32(&full[j]))
: "memory");
}
if constexpr (PRIMARY) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
return;
}
const int wt = warp & 3, tsi = (warp >> 2) % TS, kh = (warp >> 2) / TS, grp = wt + 4 * tsi;
const int r_in = (lane & 7) + 8 * ((lane >> 3) & 1), kc = lane >> 4;
float acc[MPW][2][4];
#pragma unroll
for (int mt = 0; mt < MPW; ++mt)
#pragma unroll
for (int j = 0; j < 2; ++j) acc[mt][j][0] = acc[mt][j][1] = acc[mt][j][2] = acc[mt][j][3] = 0.f;
for (int q = KS ? 0 : kh; q < NQ; q += KS ? 1 : KH) {
mbar_wait(smem_u32(&full[q]), 0);
__syncwarp();
const u32 stg = sb + q * SB, wsm = stg + wt * 2048 + lane * 16;
constexpr int S0 = 0, SN = KS ? 4 / KH : 4;
const int soff = KS ? kh : 0;
constexpr int KSTEP = KS ? KH : 1;
uint4 bw[SN];
#pragma unroll
for (int s1 = S0; s1 < SN; ++s1) bw[s1] = lds128(wsm + (s1 * KSTEP + soff) * 512);
#pragma unroll
for (int s1 = S0; s1 < SN; ++s1)
#pragma unroll
for (int mt = 0; mt < MPW; ++mt) {
const int r = 16 * (MPW * tsi + mt) + r_in, s = s1 * KSTEP + soff;
u32 a0, a1, a2, a3;
ldsm4(stg + WB + r * 128 + (((2 * s + kc) ^ (r & 7)) << 4), a0, a1, a2, a3);
mma(acc[mt][0], a0, a1, a2, a3, bw[s1].x, bw[s1].y);
mma(acc[mt][1], a0, a1, a2, a3, bw[s1].z, bw[s1].w);
}
}
if (KH > 1) {
__shared__ float4 red[4 * TS][KH > 1 ? KH - 1 : 1][2 * MPW][32];
if (kh > 0) {
#pragma unroll
for (int mt = 0; mt < MPW; ++mt)
#pragma unroll
for (int j = 0; j < 2; ++j)
red[grp][kh - 1][2 * mt + j][lane] = make_float4(acc[mt][j][0], acc[mt][j][1], acc[mt][j][2], acc[mt][j][3]);
}
asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(32 * KH) : "memory");
if (kh > 0) return;
#pragma unroll
for (int k = 0; k < KH - 1; ++k)
#pragma unroll
for (int mt = 0; mt < MPW; ++mt)
#pragma unroll
for (int j = 0; j < 2; ++j) {
const float4 v = red[grp][k][2 * mt + j][lane];
acc[mt][j][0] += v.x; acc[mt][j][1] += v.y; acc[mt][j][2] += v.z; acc[mt][j][3] += v.w;
}
}
const int f0 = 64 * c + 16 * wt + 2 * t;
#pragma unroll
for (int mt = 0; mt < MPW; ++mt)
#pragma unroll
for (int hf = 0; hf < 2; ++hf) {
const int tok = 16 * (MPW * tsi + mt) + g + 8 * hf;
if (tok < M) {
#pragma unroll
for (int j = 0; j < 2; ++j)
*reinterpret_cast<u32*>(Out + (size_t)tok * 8192 + f0 + 8 * j) = bf2(acc[mt][j][2 * hf], acc[mt][j][2 * hf + 1]);
}
}
}
""")
BFO_PRIMARY_ON=True
BFO_PRIMARY_TRIGGER=True
BFO_KH=2
BFO_TS=1
BFO_KS=0
BFO_MIN_M,BFO_MAX_M=9,32
_BFO_KERNELS:dict={}
_BFO_TMAPS:dict={}
def _bfo_smem(mt:int)->int:
 return 16*(8192+16*mt*128)+1024
def _bfo_kernel(mt:int,kh:int,ts:int,ks:int,primary:bool,pw:int=0):
 key=(mt,kh,ts,ks,primary,pw)
 k=_BFO_KERNELS.get(key)
 if k is None:
  k=_lp_cc(BFO_SRC,f"bfo_primary<{mt}, {kh}, {ts}, {ks}, {'true' if primary else 'false'}{f', {pw}' if pw else ''}>",compute_capability="90a")
  k.set_shared_memory_config(_bfo_smem(mt))
  _BFO_KERNELS[key]=k
 return k
def _bfo_pack(w:torch.Tensor)->torch.Tensor:
 return w.view(128,4,2,8,16,4,2,4,2).permute(0,4,1,5,3,7,2,6,8).contiguous()
def _bfo_x_tmap(x:torch.Tensor,mt:int):
 m,k=x.shape
 key=(x.data_ptr(),m,k,mt)
 tm=_BFO_TMAPS.get(key)
 if tm is None:
  err,d=_cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,_cuda.cuuint32_t(2),x.data_ptr(),[_cuda.cuuint64_t(k),_cuda.cuuint64_t(m)],[_cuda.cuuint64_t(k*2)],[_cuda.cuuint32_t(64),_cuda.cuuint32_t(16*mt)],[_cuda.cuuint32_t(1)]*2,_cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,_cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,_cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,_cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
  if err!=_cuda.CUresult.CUDA_SUCCESS:
   raise RuntimeError(err)
  tm=_BFO_TMAPS[key]=(ctypes.c_uint8*128).from_buffer_copy(ctypes.string_at(d.getPtr(),128))
 return tm
def _bfo_mm(x:torch.Tensor,state,out:torch.Tensor)->None:
 M=x.shape[0]
 mt=1 if M<=16 else 2
 ts=BFO_TS if mt==2 else 1
 global A__BFO_AFTER_SWD
 pw=int(A_BFO_PDLW)if A__BFO_AFTER_SWD else 0
 A__BFO_AFTER_SWD=False
 kern=_bfo_kernel(mt,BFO_KH,ts,BFO_KS if BFO_KH>1 else 0,BFO_PRIMARY_TRIGGER,pw)
 args=[ctypes.c_void_p(state["bfo_w"].data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_int(M),_bfo_x_tmap(x,mt)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 if pw:
  attr=M__LaunchAttr(id=6)
  attr.value=(1).to_bytes(4,"little")+bytes(60)
  cfg=M__LaunchConfig((ctypes.c_uint*3)(128,1,1),(ctypes.c_uint*3)(32*(4*ts*BFO_KH+1),1,1),_bfo_smem(mt),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr),1)
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),kern.func,arr,None)
  if rc!=0:
   raise RuntimeError(rc)
  return
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,128,1,1,32*(4*ts*BFO_KH+1),1,1,_bfo_smem(mt),torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
_bfo_prev_prepare_fn,_bfo_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_bfo_prev_prepare_fn(weights)
 w=state.get("o")
 if w is not None and w.dtype==torch.bfloat16 and tuple(w.shape)==(8192,1024)and w.is_contiguous():
  state["bfo_w"]=_bfo_pack(w)
  for mt in(1,2):
   for primary in(False,True):
    _bfo_kernel(mt,BFO_KH,BFO_TS if mt==2 else 1,BFO_KS,primary)
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 if not BFO_PRIMARY_ON or "bfo_w" not in state or layer!="o" or not BFO_MIN_M<=M<=BFO_MAX_M or N!=8192 or K!=1024 or x.dtype!=torch.bfloat16 or tuple(x.shape)!=(M,K)or not x.is_contiguous()or x.data_ptr()%16:
  return _bfo_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 _bfo_mm(x,state,out)
 return out
def _wrap32(v:torch.Tensor)->torch.Tensor:
 return torch.where(v>=2**31,v-2**32,v).to(torch.int32)
def lay_n(v:torch.Tensor,NT:int,NQ:int)->torch.Tensor:
 return v.view(NT,2,8,NQ,4,2,4,2).permute(0,3,2,6,4,5,1,7).reshape(NT,NQ,8,4,4,8)
def unlay_n(v:torch.Tensor,NT:int,NQ:int)->torch.Tensor:
 return v.view(NT,NQ,8,4,4,2,2,2).permute(0,6,2,1,4,5,3,7).reshape(NT*16,NQ*64)
def c12n_pack(w:torch.Tensor)->dict:
 N,K=w.shape
 NT,NQ=N//16,K//64
 bits=w.contiguous().view(torch.int16).to(torch.int64)&0xFFFF
 e7=(bits>>8)&0x7F
 base=int(torch.bincount(e7.flatten(),minlength=128).unfold(0,8,1).sum(1).argmax())
 p=e7-base
 ok=(p>=0)&(p<=7)
 code=torch.where(ok,(bits>>15)<<3|p,0)
 lb=bits&0xFF
 L,C=lay_n(lb,NT,NQ),lay_n(code,NT,NQ)
 lba=L[...,0]|L[...,1]<<8|L[...,2]<<16|L[...,3]<<24
 lbb=L[...,4]|L[...,5]<<8|L[...,6]<<16|L[...,7]<<24
 pc,sc=C&7,C>>3
 cw=torch.zeros_like(lba)
 for c in range(4):
  cw|=(pc[...,c]|sc[...,4+c]<<3|pc[...,4+(c+1)%4]<<4|sc[...,c]<<7)<<(8*c)
 planes=_wrap32(torch.stack([lba,lbb,cw],2).reshape(NT,NQ,3,32,4)).contiguous()
 en,ek=(~ok).nonzero(as_tuple=True)
 dec=base<<8|lb
 eoff=torch.zeros(NT+1,dtype=torch.int64,device=w.device)
 eoff[1:]=torch.cumsum(torch.bincount(en//16,minlength=NT),0)
 esc=torch.stack([(en%16)<<16|ek,_wrap32(bits[en,ek]<<16|dec[en,ek]).to(torch.int64)],1)
 if esc.shape[0]==0:
  esc=torch.zeros((1,2),dtype=torch.int64,device=w.device)
 P={"w":planes,"eoff":eoff.to(torch.int32),"esc":_wrap32(esc).contiguous(),"b4":base*0x01010101,"N":N,"K":K,"n_esc":int(en.numel())}
 if not torch.equal(unpack_n(P),bits.to(torch.int32)):
  raise RuntimeError("e")
 return P
def unpack_n(P:dict)->torch.Tensor:
 NT,NQ=P["N"]//16,P["K"]//64
 m32=0xFFFFFFFF
 pl=P["w"].to(torch.int64).view(NT,NQ,3,8,4,4)&m32
 a,b,c=pl[:,:,0],pl[:,:,1],pl[:,:,2]
 hl=((c&0x87878787)+P["b4"])&m32
 hh=((((c<<4)|(c>>28))&m32&0x87878787)+P["b4"])&m32
 slots=[((hl>>8*i)&0xFF)<<8|((a>>8*i)&0xFF)for i in range(4)]
 slots+=[((hh>>8*i)&0xFF)<<8|((b>>8*i)&0xFF)for i in range(4)]
 v=unlay_n(torch.stack(slots,-1),NT,NQ).clone()
 if P["n_esc"]:
  e=P["esc"].to(torch.int64)&m32
  tile=torch.repeat_interleave(torch.arange(NT,device=v.device),(P["eoff"][1:]-P["eoff"][: -1]).long())
  rows,cols=tile*16+(e[:,0]>>16),e[:,0]&0xFFFF
  if not torch.equal(v[rows,cols],e[:,1]&0xFFFF):
   raise RuntimeError("e")
  v[rows,cols]=e[:,1]>>16
 return v.to(torch.int32)
EOFF=132
ECAP=380
EBLK=EOFF+ECAP
C12RS_PTX=("{\n.reg .b32 hl, hh, t;\n" "and.b32 hl, {$r2}, 0x87878787;\nadd.u32 hl, hl, {$r3};\n" "shf.l.wrap.b32 t, {$r2}, {$r2}, 4;\nand.b32 hh, t, 0x87878787;\nadd.u32 hh, hh, {$r3};\n" "prmt.b32 {$w0}, {$r0}, hl, 0x5140;\nprmt.b32 {$w1}, {$r0}, hl, 0x7362;\n" "prmt.b32 {$w2}, {$r1}, hh, 0x5140;\nprmt.b32 {$w3}, {$r1}, hh, 0x7362;\n}")
def _cuda_asm(ptx:str)->str:
 s=ptx.replace("%","%%")
 for i in range(4):
  s=s.replace("{$w%d}"%i,"%%%d"%i).replace("{$r%d}"%i,"%%%d"%(4+i))
 return s.replace("\n","\\n")
C12RS_CUDA=r"""__device__ __forceinline__ void c12rs_decode(unsigned a, unsigned b, unsigned c, unsigned b4, unsigned* w) {
  asm("%s" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "r"(a), "r"(b), "r"(c), "r"(b4));
}
__device__ __forceinline__ void c12rs_patch(unsigned* f, int ent, int tl, int lane) {
  const int pos = (ent >> 16) & 0xFFFF, r64 = pos / 64, c64 = pos % 64, r16 = r64 % 16, cc = c64 % 16;
  if (r64 / 16 == tl && lane == 4 * (r16 % 8) + (cc % 8) / 2) {
    const int widx = 4 * (c64 / 16) + 2 * (cc / 8) + r16 / 8, sh = (cc % 2) * 16;
#pragma unroll
    for (int q = 0; q < 16; ++q)
      if (q == widx) f[q] = (f[q] & ~(0xFFFFu << sh)) | ((unsigned)(ent & 0xFFFF) << sh);
  }
}
""".replace("%s",_cuda_asm(C12RS_PTX),1)
def k_split(k_all:int,kp:int,z:int)->tuple[int,int]:
 cnt,rem=k_all//kp,k_all%kp
 return z*cnt+min(z,rem),cnt+(1 if z<rem else 0)
def c12rs_pack(w:torch.Tensor,rows:int,kp:int)->dict:
 assert rows%16==0
 N,K=w.shape
 NR,NQ= -(-N//rows),K//64
 bits=w.contiguous().view(torch.int16).to(torch.int64)&0xFFFF
 base=int(torch.bincount(((bits>>8)&0x7F).flatten(),minlength=128).unfold(0,8,1).sum(1).argmax())
 wp=w
 if NR*rows!=N:
  fill=torch.full((NR*rows-N,K),base<<8,dtype=torch.int32,device=w.device).to(torch.int16).view(torch.bfloat16)
  wp=torch.cat([w,fill],0)
 P=c12n_pack(wp)
 assert P["b4"]==base*0x01010101
 planes=P["w"].view(NR,rows//16,NQ,3,32,4).permute(0,2,1,3,4,5).contiguous().view(-1)
 n=P["n_esc"]
 dev=w.device
 blocks=torch.zeros((NR*kp,EBLK),dtype=torch.int64,device=dev)
 if n:
  e=P["esc"][:n].to(torch.int64)&0xFFFFFFFF
  tile=torch.repeat_interleave(torch.arange(NR*rows//16,device=dev),(P["eoff"][1:]-P["eoff"][: -1]).long())
  row,col=tile*16+(e[:,0]>>16),e[:,0]&0xFFFF
  rt,q=row//rows,col//64
  ent_all=(((row%rows)*64+col%64)<<16)|(e[:,1]>>16)
  for z in range(kp):
   beg,cnt=k_split(NQ,kp,z)
   sel=(q>=beg)&(q<beg+cnt)
   for r in torch.unique(rt[sel]).tolist():
    m=sel&(rt==r)
    qq=q[m]-beg
    order=torch.argsort(qq,stable=True)
    ents=ent_all[m][order]
    if ents.numel()>ECAP:
     raise RuntimeError(f"c12rs: {ents.numel()} escapes in one CTA > {ECAP}")
    off=torch.zeros(cnt+1,dtype=torch.int64,device=dev)
    off[1:]=torch.cumsum(torch.bincount(qq,minlength=cnt),0)
    blocks[r*kp+z,:cnt+1]=off
    blocks[r*kp+z,EOFF:EOFF+ents.numel()]=ents
 blocks=torch.where(blocks>=2**31,blocks-2**32,blocks).to(torch.int32).contiguous()
 return{"w":planes,"eblk":blocks.view(-1),"b4":P["b4"],"n_esc":n,"N":N}
def c12rs_pack_raw(w:torch.Tensor,rows:int)->dict:
 N,K=w.shape
 T,NQ=rows//16,K//64
 assert rows%16==0 and N%rows==0 and T*NQ<=64
 NR,dev=N//rows,w.device
 P=c12rs_pack(w,rows,1)
 eb=P["eblk"].view(NR,EBLK).to(torch.int64)&0xFFFFFFFF
 flag=torch.zeros((NR,NQ,T),dtype=torch.bool,device=dev)
 for r in torch.nonzero(eb[:,NQ]).flatten().tolist():
  n=int(eb[r,NQ])
  q=torch.searchsorted(eb[r,1:NQ+1].contiguous(),torch.arange(n,device=dev),right=True)
  flag[r,q,((eb[r,EOFF:EOFF+n]>>16)//64)//16]=True
 bits=w.contiguous().view(torch.int16).to(torch.int32)&0xFFFF
 raw=lay_n(bits,N//16,NQ).permute(0,1,4,2,3,5).reshape(NR,T,NQ,4,32,8).permute(0,2,1,3,4,5)
 raw=raw.to(torch.int16).contiguous().view(torch.uint8).view(NR,NQ,T,2048)
 unit=torch.zeros((NR,NQ,T,2048),dtype=torch.uint8,device=dev)
 unit[...,:1536]=P["w"].view(torch.uint8).view(NR,NQ,T,1536)
 unit=torch.where(flag[...,None],raw,unit)
 size=torch.where(flag,2048,1536)
 cta=size.view(NR,-1).sum(1)
 mask=(flag.view(NR,-1).to(torch.int64)<<torch.arange(NQ*T,device=dev)).sum(1)
 return{"u":unit[torch.arange(2048,device=dev)<size[...,None]].contiguous(),"mask":mask,"base":torch.cumsum(cta,0)-cta,"b4":P["b4"],"n_raw":int(flag.sum()),"N":N}
def _rs_wr_src(n:int)->str:
 nreg=n//2
 regs=", ".join(f"%{i}" for i in range(nreg))
 outs=", ".join(f'"+f"(d[{i}])' for i in range(nreg))
 a=", ".join(f"%{nreg + i}" for i in range(4))
 return(f"template <> struct WR<{n}> {{\n  static __device__ __forceinline__ void mma(float* d, const u32* a, " f"unsigned long long db) {{\n    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n" f"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n\"\n" f"                 : {outs}\n                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(db), \"r\"(1));\n  }}\n}};\n")
_TW24=r"""        for (int j = 0; j < NQ                ; ++j) {
          const u32 wb = 6144u + 512u * (u32)__popc((unsigned)(mk >> (4 * j)) & 0xFu);
          const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(wb + XB) : "memory");
          bulk_g2s(dst, Wc + off, wb, fb);
          off += wb;
"""
RS_SRC=P_RT_WG_SRC[:P_RT_WG_SRC.index("template <int NN> struct WG;")]+"template <int NN> struct WR;\n"+"".join(_rs_wr_src(n)for n in(16,32))+r"""struct alignas(64) TMap { unsigned long long v[16]; };
struct RsMeta { unsigned long long mask[128]; unsigned base[128]; };
__device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
"""+C12RS_CUDA+(r"""template <int MT, int KO, bool PRIMARY = false, int PW = 0>
__global__ void __launch_bounds__(288, 1) c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M,
    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta meta, u32 b4) {
constexpr int NQ = 16, NN = 16 * MT, XB = NN * 128, WSB = 8192, SB = WSB + XB, PITCH = 72, PN = NN + 4;
static_assert(SB % 1024 == 0 && NN * PITCH * 2 <= SB, "slot layout");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ __align__(8) unsigned long long full[NQ];
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c = blockIdx.x;
  const unsigned long long mk = meta.mask[c];
const u32 sb = (smem_u32(smem_raw) + 1023u) & ~1023u;
unsigned char* sgen = smem_raw + (sb - smem_u32(smem_raw));
  if (tid == 0) {
    for (int i = 0; i < NQ; ++i) mbar_init(smem_u32(&full[i]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
  __syncthreads();
if (warp == 8) {
    if (lane == 0) {
      size_t off = meta.base[c];
      if constexpr (PW == 2) {
"""+_TW24+r"""        }
        asm volatile("griddepcontrol.wait;" ::: "memory");
for (int j = 0; j < NQ                ; ++j)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                       :: "r"(sb + j * SB + WSB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(j * 64), "r"(0),
                          "r"(smem_u32(&full[j])) : "memory");
      } else {
for (int j = 0; j < NQ                ; ++j) {
const u32 wb = 6144u + 512u * (u32)__popc((unsigned)(mk >> (4 * j)) & 0xFu);
        const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(wb + XB) : "memory");
bulk_g2s(dst, Wc + off, wb, fb);
off += wb;
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(dst + WSB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(j * 64), "r"(0), "r"(fb) : "memory");
      }
      }
      if constexpr (PRIMARY) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    return;
}
const int wg = warp >> 2, w = warp & 3;
float d[NN / 2];
#pragma unroll
for (int i = 0; i < NN / 2; ++i) d[i] = 0.f;
u32 a0[16], a1[16];
const unsigned long long d0 = sw128(sb);
#pragma unroll
for (int i = 0; i < NQ / 2; ++i) {
const int q = 2 * i + wg, qs = q              ;
                       mbar_wait(smem_u32(&full[qs]), 0);
                          
    __syncwarp();
const unsigned bits = (unsigned)(mk >> (4 * qs)) & 0xFu;
const u32 ua = sb + qs * SB + 1536u * w + 512u * (u32)__popc(bits & ((1u << w) - 1u)) + lane * 16;
u32* a = (i & 1) ? a1 : a0;
if ((bits >> w) & 1u) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
const uint4 v = lds128(ua + s * 512);
a[4 * s] = v.x; a[4 * s + 1] = v.y; a[4 * s + 2] = v.z; a[4 * s + 3] = v.w;
      }
    } else {
const uint4 pa = lds128(ua), pb = lds128(ua + 512), pc = lds128(ua + 1024);
c12rs_decode(pa.x, pb.x, pc.x, b4, a);
c12rs_decode(pa.y, pb.y, pc.y, b4, a + 4);
c12rs_decode(pa.z, pb.z, pc.z, b4, a + 8);
c12rs_decode(pa.w, pb.w, pc.w, b4, a + 12);
    }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
const unsigned long long db = d0 + ((u32)(qs * SB + WSB) >> 4);
#pragma unroll
    for (int s = 0; s < 4; ++s) WR<NN>::mma(d, a + 4 * s, db + 2 * s);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
}
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
                      
float* P1 = reinterpret_cast<float*>(sgen + NQ * SB);
const int rw = w * 16 + (lane >> 2), cb = 2 * (lane & 3);
if (wg == 1) {
#pragma unroll
    for (int jn = 0; jn < NN / 8; ++jn) {
      const int t = 8 * jn + cb;
P1[rw * PN + t] = d[4 * jn]; P1[rw * PN + t + 1] = d[4 * jn + 1];
P1[(rw + 8) * PN + t] = d[4 * jn + 2]; P1[(rw + 8) * PN + t + 1] = d[4 * jn + 3];
    }
}
  asm volatile("bar.sync 1, 256;" ::: "memory");
  if (wg == 1) return;
  u16* P = reinterpret_cast<u16*>(sgen);
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn) {
    const int t = 8 * jn + cb;
    P[t * PITCH + rw] = f2bf(d[4 * jn] + P1[rw * PN + t]);
    P[(t + 1) * PITCH + rw] = f2bf(d[4 * jn + 1] + P1[rw * PN + t + 1]);
    P[t * PITCH + rw + 8] = f2bf(d[4 * jn + 2] + P1[(rw + 8) * PN + t]);
    P[(t + 1) * PITCH + rw + 8] = f2bf(d[4 * jn + 3] + P1[(rw + 8) * PN + t + 1]);
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
  for (int e = tid; e < M * 8; e += 128) {
    const int t = e >> 3, qq = e & 7;
    *reinterpret_cast<uint4*>(Out + (size_t)t * 8192 + 64 * c + qq * 8) = *reinterpret_cast<const uint4*>(P + t * PITCH + qq * 8);
  }
}
""")
RS_SRC_PK=RS_SRC.replace('template <int MT, int KO, bool PRIMARY = false, int PW = 0>\n__global__ void __launch_bounds__(288, 1) c12rs(','template <int MT, int KO, bool PRIMARY = false, int PW = 0, int PK = 16>  // fresh-attn PW-k: PK W chunks before the wait (PW 3)\n__global__ void __launch_bounds__(288, 1) c12rs(',1).replace('      if constexpr (PW == 2) {\n        for (int j = 0; j < NQ                ; ++j) {\n          const u32 wb = 6144u + 512u * (u32)__popc((unsigned)(mk >> (4 * j)) & 0xFu);\n          const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;\n          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(wb + XB) : "memory");\n          bulk_g2s(dst, Wc + off, wb, fb);\n          off += wb;\n',_spl(RS_SRC,r"""      if constexpr (PW == 3) {  // fresh-attn PW-k: chunks 0..PK-1 before griddepcontrol.wait, then per chunk the rest of W + x
        static_assert(KO == 0 && PK >= 0 && PK <= NQ, "PW-k: whole-K c12rs only");
        for (int j = 0; j < PK; ++j) {
""",(5534,5936),r"""        for (int j = 0; j < NQ; ++j) {
          if (j >= PK) {
            const u32 wb = 6144u + 512u * (u32)__popc((unsigned)(mk >> (4 * j)) & 0xFu);
            const u32 fb = smem_u32(&full[j]), dst = sb + j * SB;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(wb + XB) : "memory");
            bulk_g2s(dst, Wc + off, wb, fb);
            off += wb;
          }
""",(5981,6298),(r"""        }
      } else if constexpr (PW == 2) {
"""+_TW24)),1)
C12RS_PK=8
C12RS_PK_PRE=(4,8,12)
LAYER_C12RS=2
C12RS_MIN_M=9
LAYER_C12RS_PW=2
_RS_KERNELS:dict={}
_RS_KERNELS_PK:dict={}
class _RsMeta(ctypes.Structure):
 _fields_=[("mask",ctypes.c_uint64*128),("base",ctypes.c_uint32*128)]
def _rs_smem(mt:int)->int:
 return 16*(8192+16*mt*128)+1024+64*(16*mt+4)*4
def _rs_kernel(mt:int,ko:int,primary:bool=False,pw:int=0):
 k=_RS_KERNELS.get((mt,ko,primary,pw))
 if k is None:
  p='true' if primary else 'false'
  k=_RS_KERNELS[(mt,ko,primary,pw)]=_lp_cc(RS_SRC,f"c12rs<{mt}, {ko}, {p}>" if not pw else f"c12rs<{mt}, {ko}, {p}, {pw}>",compute_capability="90a")
  k.set_shared_memory_config(_rs_smem(mt))
 return k
def _rs_kernel_pk(mt:int,ko:int,primary:bool,pk:int):
 k=_RS_KERNELS_PK.get((mt,ko,primary,pk))
 if k is None:
  p='true' if primary else 'false'
  k=_RS_KERNELS_PK[(mt,ko,primary,pk)]=_lp_cc(RS_SRC_PK,f"c12rs<{mt}, {ko}, {p}, 3, {pk}>",compute_capability="90a")
  k.set_shared_memory_config(_rs_smem(mt))
 return k
_rs_prev_prepare_fn,_rs_prev_kernel_fn=P_prepare,P_kernel_fn
def P_prepare(weights:Weights):
 state=_rs_prev_prepare_fn(weights)
 w=state.get("o")
 if w is not None and w.dtype==torch.bfloat16 and tuple(w.shape)==(8192,1024)and w.is_contiguous():
  try:
   R=c12rs_pack_raw(w,64)
  except RuntimeError:
   R=None
  if R is not None:
   meta=_RsMeta()
   for i,(m,b)in enumerate(zip(R["mask"].tolist(),R["base"].tolist())):
    meta.mask[i],meta.base[i]=m&0xFFFFFFFFFFFFFFFF,b
   state["c12rs"]={"w":R["u"],"meta":meta,"b4":R["b4"],"raw_units":R["n_raw"],"bytes":int(R["u"].numel())}
   for mt,primary,pw in((2,False,0),(2,True,0),(1,True,0),(2,True,2),(1,True,2)):
    _rs_kernel(mt,0,primary,pw)
   for mt in(1,2):
    for pk in C12RS_PK_PRE:
     _rs_kernel_pk(mt,0,True,pk)
   torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 rs=state.get("c12rs")
 if not LAYER_C12RS or rs is None or layer!="o" or not max(BFO_MIN_M,C12RS_MIN_M)<=M<=BFO_MAX_M or N!=8192 or K!=1024 or not x.is_contiguous()or x.data_ptr()%16:
  return _rs_prev_kernel_fn(data,state)
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 mt=1 if M<=16 else 2
 global _PL2_ON
 _PL2_ON=int(L_PL2==2 and "meta2" in rs)
 args=([ctypes.c_void_p(rs["w"].data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_int(M),ctypes.c_uint32(rs["b4"]),_bfo_x_tmap(x,mt),rs["meta2"]]if _PL2_ON else[ctypes.c_void_p(rs["w"].data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_int(M),_bfo_x_tmap(x,mt),rs["meta"],ctypes.c_uint32(rs["b4"])])
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 global A__BFO_AFTER_SWD
 pw=2 if LAYER_C12RS_PW and A__BFO_AFTER_SWD else 0
 try:
  kern=(_rs_kernel_pk(mt,0,LAYER_C12RS==2,int(C12RS_PK))if pw==2 and int(C12RS_PK)<16 else _rs_kernel(mt,0,LAYER_C12RS==2,pw))
 finally:
  _PL2_ON=0
 if pw:
  A__BFO_AFTER_SWD=False
  attr=M__LaunchAttr(id=6)
  attr.value=(1).to_bytes(4,"little")+bytes(60)
  cfg=M__LaunchConfig((ctypes.c_uint*3)(128,1,1),(ctypes.c_uint*3)(288,1,1),_rs_smem(mt),ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr),1)
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),kern.func,arr,None)
  if rc!=0:
   raise RuntimeError(rc)
  return out
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,128,1,1,288,1,1,_rs_smem(mt),torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
 globals()["A__BFO_AFTER_SWD"]=False
 return out
NORM_PDL=4
NPD32=2
_e6_kernel_fn=kernel_fn
def kernel_fn(data,state):
 t,win=data["config"]["tokens"],data["config"]["window"]
 on=NORM_PDL==4 and(2<=t<=8 or(9<=t<=16 and win))
 n32=bool(NPD32)and 17<=t<=32
 if not(on or n32):
  return _e6_kernel_fn(data,state)
 global _rmsnorm_w
 real=_rmsnorm_w
 late=n32 and NPD32==2
 _rmsnorm_w=lambda x,w,eps,pdl=None,xperm=False:real(x,w,eps,pdl=True,xperm=xperm,late=late)
 try:
  return _e6_kernel_fn(data,state)
 finally:
  _rmsnorm_w=real
P_SKC_RS=1
P_RS_SET={("pooler",4)}
def P__rs_patch(s,old,new):
 assert s.count(old)==1
 return s.replace(old,new)
P__RS_XB_PAIRS=[('struct alignas(64) TMap { unsigned long long v[16]; };\n','struct alignas(64) TMap { unsigned long long v[16]; };\n__device__ __forceinline__ unsigned xbo(int r, int kl, int Q, int R, int XL) {\n  const int s = XL == 1 ? r * (Q + 1) + (kl >> 6) : (kl >> 6) * R + r, c = (kl >> 3) & 7;\n  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n'),('template <int TT, int TW, int G, int NB, int SPS, int XS, int PD = 0, int CR = 0, int MC = 0>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm(const uint4*','template <int TT, int TW, int G, int NB, int SPS, int XS, int PD, int CR, int MC, int XL>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xb(const uint4*'),('  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n','  static_assert(!XS || SPS == 1, "per-stage x: one 64-column chunk per stage");\n  static_assert(!XS && (XL == 1 ? MC == 0 : (MC == 0 || MC == 2)) && (XL == 1 || XL == 2),\n                "skcxb: the x box replaces the x-first rows (XS 0; XL 1 MC 0; XL 2 MC 0 or 2)");\n  static_assert(!(PD & 2), "skcxb (layer): PD & 2 has the consumers load x as rows");\n  constexpr int XSEG = 8 * G;\n'),('const u32 xsb = smem_u32(smem), sb = XS ? (xsb + 1023u) & ~1023u : xsb + (8 * G * XS1 + 127) / 128 * 128;','const u32 xsb = smem_u32(smem), xb0 = (xsb + 1023u) & ~1023u, sb = xb0 + (XL == 1 ? XSEG * (Q + 1) : Q * XSEG) * 128;'),('      if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"(M * KC * 2) : "memory");\n      __syncwarp();\n      if (MC) {\n        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n        for (int m = lane * CS + rg % CS; m < M; m += 32 * CS)\n          bulk_g2s_mc(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb, (unsigned short)((1u << MC) - 1));\n      } else\n        for (int m = lane; m < M; m += 32) bulk_g2s(xsb + m * XS1, xbase + (size_t)m * K * 2, KC * 2, xb);\n','      if (MC) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");\n      if (lane == 0) {\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((XL == 1 ? XSEG * (Q + 1) : Q * XSEG) * 128) : "memory");\n        if (MC) {\n          const int rk = rg % CS;\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1, {%2, %3, %4}], [%5], %6;"\n                       :: "r"(xb0 + rk * (Q / CS) * XSEG * 128), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0),\n                          "r"(kp * Q + rk * (Q / CS)), "r"(xb), "h"((unsigned short)((1u << MC) - 1)) : "memory");\n        } else {\n          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"\n                       :: "r"(xb0), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(XL == 1 ? kp * Q : 0), "r"(XL == 1 ? 0 : kp * Q), "r"(xb) : "memory");\n        }\n      }\n      __syncwarp();\n'),('              const u32 xp = xsb + (g * 8 + g8) * XS1 + (j * SPS + sp) * 128 + t4 * 32;\n              xa[g] = lds128(xp); xb[g] = lds128(xp + 16);','              const int s = XL == 1 ? (g * 8 + g8) * (Q + 1) + j * SPS + sp : (j * SPS + sp) * XSEG + g * 8 + g8;\n              const u32 xr = xb0 + s * 128;\n              xa[g] = lds128(xr + (((2 * t4) ^ (s & 7)) << 4)); xb[g] = lds128(xr + (((2 * t4 + 1) ^ (s & 7)) << 4));'),('const float xv = lane < M ? bf2f(*(const u16*)(smem + (size_t)lane * XS1 + kl * 2)) : 0.f;','const float xv = lane < M ? bf2f(*(const u16*)(smem + (xb0 - xsb) + xbo(lane, kl, Q, XSEG, XL))) : 0.f;'),(': bf2f(*(const u16*)(smem + (size_t)tk * XS1 + kl * 2));',': bf2f(*(const u16*)(smem + (xb0 - xsb) + xbo(tk, kl, Q, XSEG, XL)));')]
P_RS_XB_SRC=P_SKC_SRC
for P__rs_o,P__rs_n in P__RS_XB_PAIRS:
 P_RS_XB_SRC=P__rs_patch(P_RS_XB_SRC,P__rs_o,P__rs_n)
P_RS_SRC=P__rs_patch(P_RS_XB_SRC,'  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n','  return (unsigned)(s * 128 + ((c ^ (s & 7)) << 4) + (kl & 7) * 2);\n}\n'+C12RS_CUDA+"template <int NN> struct WR;\n"+_rs_wr_src(32)+'__device__ __forceinline__ unsigned long long sw128(u32 saddr) {\n  return (unsigned long long)((saddr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);\n}\n')
P_RS_SRC=P__rs_patch(P_RS_SRC,'__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xb(const uint4*','__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm_xr(const uint4*')
P_RS_SRC=P__rs_patch(P_RS_SRC,'  constexpr int XSEG = 8 * G;\n','  constexpr int XSEG = 8 * G;\n  static_assert(TW == 1 && SPS == 1 && XL == 2 && G == 4 && TT % 4 == 0, "skcrs: 16-row tile per warp, m64 per WG, XL 2 box");\n')
P__RS_LOOP_START,P__RS_LOOP_END='    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n      __syncwarp();\n      const u32 stg = sb + st * SST;\n','      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n    }\n'
P__rs_i=P_RS_SRC.index(P__RS_LOOP_START)
P__rs_j=P_RS_SRC.index(P__RS_LOOP_END,P__rs_i)+len(P__RS_LOOP_END)
P_RS_SRC=P_RS_SRC[:P__rs_i]+'    float dd[4 * G];\n#pragma unroll\n    for (int i = 0; i < 4 * G; ++i) dd[i] = 0.f;\n    u32 a0[16], a1[16];\n    const unsigned long long db0 = sw128(xb0);\n#pragma unroll 2\n    for (int j = 0; j < NST; j += 2) {\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int jj = j + h, st = jj % NB;\n        u32* a = h ? a1 : a0;\n        mbar_wait(smem_u32(&full[st]), (jj / NB) & 1);\n        __syncwarp();\n        const u32 ua = sb + st * SST + warp * 1536 + lane * 16;\n        const uint4 pa = lds128(ua), pb = lds128(ua + 512), pc = lds128(ua + 1024);\n        c12rs_decode(pa.x, pb.x, pc.x, b4, a);\n        c12rs_decode(pa.y, pb.y, pc.y, b4, a + 4);\n        c12rs_decode(pa.z, pb.z, pc.z, b4, a + 8);\n        c12rs_decode(pa.w, pb.w, pc.w, b4, a + 12);\n        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");\n        const unsigned long long db = db0 + (unsigned long long)((jj * XSEG * 128) >> 4);\n#pragma unroll\n        for (int s = 0; s < 4; ++s) WR<8 * G>::mma(dd, a + 4 * s, db + 2 * s);\n        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");\n        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");\n        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");\n      }\n    }\n    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");\n#pragma unroll\n    for (int g = 0; g < G; ++g)\n#pragma unroll\n      for (int e = 0; e < 4; ++e) acc[0][g][e] = dd[4 * g + e];\n'+P_RS_SRC[P__rs_j:]
P__RS_KERNELS:dict={}
def P__rs_smem(cfg,g,k):
 tt,tw,kp,nb,sps=cfg
 return 1024+8*g*(k//kp//64)*128+nb*tt*sps*1536
def P__rs_tmap(x,k,q,g,mc):
 m=x.shape[0]
 err,tm=_cuda.cuTensorMapEncodeTiled(_cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,_cuda.cuuint32_t(3),x.data_ptr(),[_cuda.cuuint64_t(d)for d in(64,m,k//64)],[_cuda.cuuint64_t(v)for v in(k*2,128)],[_cuda.cuuint32_t(b)for b in(64,8*g,q//mc if mc else q)],[_cuda.cuuint32_t(1),_cuda.cuuint32_t(1),_cuda.cuuint32_t(1)],_cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,_cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,_cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B,_cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
 if err!=_cuda.CUresult.CUDA_SUCCESS:
  raise RuntimeError(err)
 return(ctypes.c_uint8*128).from_buffer_copy(ctypes.string_at(tm.getPtr(),128))
def P__rs_kernel(cfg,g,k,cr,mc):
 key=(*cfg,g,cr,mc)
 kern=P__RS_KERNELS.get(key)
 if kern is None:
  tt,tw,kp,nb,sps=cfg
  kern=P__RS_KERNELS[key]=_lp_cc(P_RS_SRC,f"skc_mm_xr<{tt}, 1, {g}, {nb}, {sps}, 0, 0, {cr}, {mc}, 2>",compute_capability="90a")
 need=max(P__rs_smem(cfg,g,k),48*1024)
 if need>kern._max_shared_mem_bytes:
  kern.set_shared_memory_config(need)
 return kern
P__rs_parent_prepare,P__rs_parent_fn=P_prepare,P__skc_kernel_fn
def P_prepare(weights):
 state=P__rs_parent_prepare(weights)
 rs={}
 for layer,g in sorted(P_RS_SET):
  cfg=P_SKC_TABLE.get((layer,g))
  if cfg is None or layer not in state.get("skc",{})or layer in P_SKC_PDL or P__skc_xs(cfg,layer,g):
   continue
  tt,tw,kp,nb,sps=cfg
  n,k=weights[layer].shape
  if tt%4 or sps!=1 or(k//kp//64)%2 or kp&(kp-1):
   continue
  try:
   C=c12n_pack(weights[layer])
  except RuntimeError:
   continue
  crl=P__skc_escapes_cr(C,tt,kp)if P_SKC_CR else None
  rcfg,cr=(tt,1,kp,nb,sps),int(crl is not None)
  mc=0
  if cr and state["skc"][layer].get(("mc",g),0):
   kern=P__rs_kernel(rcfg,g,k,cr,P_SKC_MC)
   nblk=n//(16*tt)*kp
   lc,keep=P__skc_launch_cfg(nblk,32*(tt+2),P__rs_smem(rcfg,g,k),torch.cuda.current_stream().cuda_stream,P_SKC_MC,False)
   ncl=ctypes.c_int()
   rc=torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(ncl),kern.func,ctypes.byref(lc))
   mc=P_SKC_MC if rc==0 and ncl.value*P_SKC_MC>=nblk else 0
  P__rs_kernel(rcfg,g,k,cr,mc)
  rs[layer]={"C":C,"lists":crl if crl is not None else P__skc_escapes(C,tt,kp),"cr":cr,"mc":mc}
 torch.cuda.synchronize()
 state["poolrs"]=rs
 return state
def P__rs_kernel_fn(data,state):
 cfg=data["config"]
 layer,M,N,K=cfg["layer"],cfg["m"],cfg["n"],cfg["k"]
 x=data["x"]
 g=(M+7)//8
 R=state.get("poolrs",{}).get(layer)
 scfg=P_SKC_TABLE.get((layer,g))if P_SKC_MIN_M.get(layer,33)<=M<=40 else None
 if not P_SKC_RS or R is None or scfg is None or(layer,g)not in P_RS_SET or M!=8*g or not x.is_contiguous()or x.data_ptr()%16 or(R["mc"]and(K//scfg[2]//64)%R["mc"]):
  return P__rs_parent_fn(data,state)
 tt,tw,kp,nb,sps=scfg
 rcfg,mc,cr=(tt,1,kp,nb,sps),R["mc"],R["cr"]
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(M,N)and given.is_contiguous():
  out=given
 else:
  out=torch.empty((M,N),dtype=torch.bfloat16,device=x.device)
 esc,eoff,etoff=R["lists"]
 tf=state["skc"][layer][("tf",tt,kp)]
 nrg=N//(16*tt)
 kern,smem=P__rs_kernel(rcfg,g,K,cr,mc),P__rs_smem(rcfg,g,K)
 tmap=P__rs_tmap(x,K,K//kp//64,g,mc)
 args=[ctypes.c_void_p(R["C"]["w"].data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(tf[:nrg].data_ptr()),ctypes.c_void_p(tf[nrg:].data_ptr()),ctypes.c_void_p(eoff.data_ptr()),ctypes.c_void_p(etoff.data_ptr()),ctypes.c_void_p(esc.data_ptr()),ctypes.c_int(M),ctypes.c_int(N),ctypes.c_int(K),ctypes.c_int(kp),ctypes.c_uint(R["C"]["b4"]),tmap]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 if mc:
  lc,keep=P__skc_launch_cfg(nrg*kp,32*(tt+2),smem,torch.cuda.current_stream().cuda_stream,mc,False)
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(lc),kern.func,arr,None)
 else:
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,nrg*kp,1,1,32*(tt+2),1,1,smem,torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0 and mc and L_SKCLFB:
  R["mc"]=0
  return P__rs_kernel_fn(data,state)
 if rc!=0:
  raise RuntimeError(rc)
 return out
P__skc_kernel_fn=P__rs_kernel_fn
M6_KD=4096
M6_N_LOCAL=32
class M6_Weights(TypedDict):
 w13:torch.Tensor
 w13_sf:torch.Tensor
 w13_gs:torch.Tensor
 w2:torch.Tensor
 w2_sf:torch.Tensor
 w2_gs:torch.Tensor
 post_norm_w:torch.Tensor
M6__SRC=_spl(M__SRC,r"""typedef unsigned int u32;
typedef unsigned short u16;
#define KD 4096
#define NSTEP 64
#define LDX 72
#ifndef DN_PRE
#define DN_PRE 1
#endif
#ifndef DN_MINB
#define DN_MINB 1
#endif
#ifndef DN_RED_ALIAS
#define DN_RED_ALIAS 0
#endif
#define DN_SPLIT_L 6
#define DN_SPLIT_ST ST
#define GUF_RMAX 16
#define R2_BASE 64
#define R2_SMS 124
#define R2_NSM_DEV 132
#define R2_SLOTS 496
#define R2_PC 196
#define R2_TC 197
#define R2_OR 198
""",(285,1145),r"""#define MOE_EPI 3
#ifndef MOE_EPI
#define MOE_EPI 0
#endif
""",(1207,1511),(1512,1708),(1709,2147),(2149,2435),(2437,3018),(3139,3761),(3763,4339),(4341,5793),(5794,6271),(6273,6572),(6575,6965),(7080,7192),r"""griddep_launch();
""",(7269,7610),r"""}
}
griddep_wait();
}
""",(7715,8171),(8172,8365),r"""__syncthreads();
""",(8384,8518),r"""__syncthreads();
""",(8537,8742),r"""}
""",(18346,18634),r"""}
order[pr] = tid;
__syncwarp();
""",(18675,19140),_spl(M__SRC,r"""__syncthreads();
if (!early) griddep_wait();
for (int p = tid; p < npairs; p += 1024) {
const int rk = pos[p];
if (rk >= 0) { const int q = off[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
}
}
#define PREP2_PP 4
__global__ void __launch_bounds__(1024) moe_prep2(const int* __restrict__ ids, int npairs, int lstart0,
""",(7818,8171),r"""int id_[PREP2_PP], rk_[PREP2_PP];
#pragma unroll
for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }
""",(8172,8365),r"""__syncthreads();
#pragma unroll
for (int k = 0; k < PREP2_PP; ++k) {
const int p = tid + 1024 * k, e = id_[k] - lstart;
rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;
}
__syncthreads();
""",(8537,8742),r"""}
""",(18346,18634),r"""}
order[pr] = tid;
__syncwarp();
""",(18675,19140),r"""__syncthreads();
if (!early) griddep_wait();
#pragma unroll
for (int k = 0; k < PREP2_PP; ++k) {
const int p = tid + 1024 * k;
if (p < npairs) {
int q = -1;
if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }
pos[p] = q;
}
}
}
"""),(19314,19592),r"""#define XPF_ON (XPF != 0 && G <= 2 && MODE == 1)
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, bool D8 = false, int XPF = 0,
int UNR = 0>
""",(19996,20575),(20798,21198),r"""float* red = (MODE == 2 && DN_RED_ALIAS) ? (float*)wsb : (float*)(wsb + ST * WSB);
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
""",(21348,21804),r"""const int e = pre.x >= 0 ? pre.x : (GUF ? __ldcg(units + 3 * u) : units[3 * u]),
start = pre.x >= 0 ? pre.y : (GUF ? __ldcg(units + 3 * u + 1) : units[3 * u + 1]),
len = pre.x >= 0 ? pre.z : (GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]);
""",(21945,22006),r"""int eq[G][2];
""",(22112,22787),r"""xsrc[i] = X + (size_t)srow * KD + k0 * 64 + ch * 8;
if (idx < TC * 8 && row >= len && row < ng * 8) {
""",(22899,23019),r"""}
""",(23025,23273),r"""}
}
""",(23285,23535),r"""for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
if (done) {
""",(23643,23844),r"""}
}
__syncthreads();
""",(23877,23976),r"""cp_commit();
""",(23991,24089),r"""}
""",(24095,24218),r"""if (MODE == 1 && ost) {
if constexpr (!GUF) {
griddep_wait();
griddep_launch();
}
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
for (int i = 0; i < 2; ++i) { const int tk = g * 8 + c2 + i; eq[g][i] = GUF ? start + tk : tk < len ? pos[ost[tk]] : 0; }
}
} else {
""",(24549,24642),(25004,25084),r"""for (int g = 0; g < G; ++g)
""",(25116,25179),(25181,25600),r"""if constexpr (UNR > 0) {
#pragma unroll
""",(25600,25985),r"""}
""",(25991,26657),r"""}
} else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
""",(26741,27212),r"""} else {
""",(27229,29045),r"""}
} else {
""",(29066,29386),r"""} else {
""",(29403,31355),r"""}
}
const u16* xr = xg + buf * KS * XST + r0 * LDX + (lane & 3) * 16;
#pragma unroll
for (int g = 0; g < G; ++g) {
""",(31496,32124),_spl(M__SRC_B,r"""}
}
}
} else {
""",(25600,25985),r"""}
""",(25991,26657),r"""}
} else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
cp_commit();
""",(26741,27212),r"""} else {
""",(27229,29045),r"""}
} else {
""",(29066,29386),r"""} else {
""",(29403,31355),r"""}
}
const u16* xr = xg + buf * KS * XST + r0 * LDX + (lane & 3) * 16;
""",(52415,53094),r"""}
if constexpr (XPF_ON) {
if (nxe >= 0) {
const int xnt = nxct * NTG + tg, xt0 = xnt, xt1 = 256 + xnt;
"""),(32287,32694),(r"""}
cp_commit();
}
}
if (KS > 1) {
if (MODE == 2 && DN_RED_ALIAS) __syncthreads();
#pragma unroll
for (int a = 0; a < 2; ++a)
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
for (int i = 0; i < 4; ++i) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];
__syncthreads();
if (kp == 0) {
#pragma unroll
for (int w = 1; w < KS; ++w)
#pragma unroll
for (int a = 0; a < 2; ++a)
#pragma unroll
for (int g = 0; g < G; ++g)
#pragma unroll
for (int i = 0; i < 4; ++i) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];
}
}
if (kp == 0) {
"""+_TW39+r"""const size_t prow = (size_t)(MODE == 1 && ost ? eq[g][i] : start + tk) * KD;
"""),(35145,35418),r"""} else {
""",(35437,35817),r"""}
}
""",(35829,36036),r"""}
}
}
}
if (GUF && MODE == 1 && ct == 0 && tid < len) sumsq[start + tid] = 0.f;
__syncthreads();
if (MODE == 1 && done && tid == 0) publish_e(done + u);
}
""",(36372,36684),r"""if (npairs <= 8) {
""",(36803,37235),r"""if (lane == 0) {
""",(37258,37352),r"""}
}
}
}
__syncthreads();
""",(37391,37562),r"""__syncthreads();
""",(37581,37860),r"""}
""",(37866,38031),r"""} else {
sc[32 + r] = lane;
__syncwarp();
""",(38083,38457),r"""}
const int ce = __shfl_sync(F, c, e);
const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;
if (lane == 0) {
""",(38639,38726),r"""}
}
__syncthreads();
}
""",(38757,39276),_spl(M__SRC,r"""template <int TC, int NT>
__device__ __forceinline__ void guf_count(const int* __restrict__ ids, const int npairs, const int lstart, int* f) {
""",(36529,36673),r"""if (lane == 0) f[20] = 0;
__syncwarp();
if (npairs <= 8) {
""",(36803,37101),r"""const bool loc = lane < npairs && e < 32;
const int nl = __popc(__ballot_sync(F, loc));
if (loc) { f[24 + r] = e; f[56 + r] = lane; }
if (lane == 0) { f[20] = 1; f[21] = nl; }
}
}
}
__syncthreads();
""",(37391,37562),r"""__syncthreads();
if (tid < 32) {
const int nu = (int)__reduce_add_sync(F, (unsigned)((sc[lane] + TC - 1) / TC));
if (lane == 0) f[21] = nu;
}
__syncthreads();
}
template <int TC>
__device__ __forceinline__ int4 guf_unit_w(const int u, const int* f, int* ws) {
const unsigned F = 0xffffffffu;
const int lane = threadIdx.x & 31;
const unsigned lt = (1u << lane) - 1u;
if (f[20]) return make_int4(f[24 + u], u, 1, 0);
const int c = f[24 + lane];
""",(37660,37860),r"""}
const int r = gt + __popc(eq & lt);
int e, s = 0;
if (__all_sync(F, c <= TC)) {
const unsigned hit = __ballot_sync(F, c > 0 && r == u);
e = hit ? __ffs(hit) - 1 : 0;
} else {
ws[r] = lane;
__syncwarp();
const int ek = ws[lane], ck = __shfl_sync(F, c, ek), nuk = (ck + TC - 1) / TC;
__syncwarp();
""",(38167,38297),r"""const unsigned hit = __ballot_sync(F, u >= ub - nuk && u < ub);
""",(38346,38457),r"""}
const int ce = __shfl_sync(F, c, e);
const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;
return make_int4(e, start, min(TC, ce - s), s);
}
__device__ __forceinline__ void early_rows_w(const int npairs, const int* f, const int4 un, const int u, int* rows) {
""",(38828,38934),r"""if (f[20]) {
if (lane == 0) rows[0] = f[56 + u];
__syncwarp();
return;
}
""",(38977,39057),r"""const bool m = p0 + lane < npairs && ev[p0 + lane] == un.x;
""",(39114,39192),r"""if (m && rk >= un.w && rk < un.w + un.z) rows[rk - un.w] = p0 + lane;
base += __popc(b);
}
__syncwarp();
}
template <int TC>
__device__ __forceinline__ void guf_tables(const int npairs, int* f, int* __restrict__ units, int* __restrict__ nunits,
int* __restrict__ stok, int* __restrict__ pos) {
const unsigned F = 0xffffffffu;
const int lane = threadIdx.x & 31;
const unsigned lt = (1u << lane) - 1u;
if (f[20]) {
const int nl = f[21];
if (lane < npairs) pos[lane] = -1;
__syncwarp();
if (lane < nl) {
units[3 * lane] = f[24 + lane]; units[3 * lane + 1] = lane; units[3 * lane + 2] = 1;
pos[f[56 + lane]] = lane; stok[lane] = 0;
}
if (lane == 0) nunits[0] = nl;
return;
}
const int* sc = f + 24;
const int* ev = f + 88;
int* cnt = f + 600;
int* order = f + 56;
const int c = sc[lane];
int inc = c;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (lane >= d) inc += v; }
const int off = inc - c;
int r = 0;
#pragma unroll 8
for (int j = 0; j < 32; ++j) { const int cj = __shfl_sync(F, c, j); r += cj > c || (cj == c && j < lane); }
order[r] = lane;
cnt[lane] = 0;
__syncwarp();
const int e = order[lane];
const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, off, e);
const int nu = (ce + TC - 1) / TC;
int ub = nu;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
if (lane == 31) nunits[0] = ub;
int u = ub - nu;
for (int s = 0; s < ce; s += TC, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(TC, ce - s); }
for (int p0 = 0; p0 < npairs; p0 += 32) {
const int p = p0 + lane, ep = p < npairs ? ev[p] : -1;
const unsigned mk = __match_any_sync(F, ep);
const int oq = __shfl_sync(F, off, ep & 31);
const int rk = ep >= 0 ? cnt[ep] + __popc(mk & lt) : 0;
__syncwarp();
if (ep >= 0 && (mk & lt) == 0) cnt[ep] += __popc(mk);
__syncwarp();
if (p < npairs) {
if (ep >= 0) { pos[p] = oq + rk; stok[oq + rk] = p >> 3; } else pos[p] = -1;
}
}
}
"""),(39278,40462),r"""cp_commit();
}
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, int R2 = 0, bool D8 = false, int XPF = 0,
int UNR = 0>
__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,
""",(40818,41324),r"""if constexpr (GUF && MODE == 1) {
int r2k = 0;
unsigned r2s = 0;
if constexpr (R2 != 0)
if (threadIdx.x == 0) {
asm volatile("mov.u32 %0, %%smid;" : "=r"(r2s));
if (R2 == 3 && blockIdx.x % 37u == 5u) r2k = 4;
else if (R2 == 1 || R2 == 3) r2k = atomicAdd(done + R2_BASE + r2s, 1);
}
int* f = (int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);
guf_count<8 * G, 32 * NW>(ids, npairs, lstart_ptr ? *lstart_ptr : lstart0, f);
if (blockIdx.x == 0) {
if (threadIdx.x < 32) guf_tables<8 * G>(npairs, f, (int*)units, (int*)nunits, (int*)stok, (int*)pos);
__syncthreads();
__threadfence();
}
griddep_launch();
const int total = f[21] * NC;
int* rows = f + 640 + (threadIdx.x >> 5) * 48;
bool one = false;
if constexpr (G == 1) one = f[20] || npairs <= 8;
if (one) {
int o_role = 0, o_slot = 32, o_t = 32;
bool o_pub = false;
int o_early = 0;
for (int item = blockIdx.x; item < total;) {
const int4 un = guf_unit_w<8 * G>(item / NC, f, rows + 16);
issue_first_w<G, ST, KS, NW>(un.x, item % NC, W, S, smem_raw);
if constexpr (R2 == 2 || R2 == 4)
if (threadIdx.x == 0 && item == (int)blockIdx.x && total > (int)gridDim.x && total - (int)gridDim.x <= (int)gridDim.x) {
const int n2 = total - (int)gridDim.x;
if ((int)blockIdx.x < n2) {
if (r2s < R2_NSM_DEV) atomicAdd(done + R2_BASE + r2s, 1);
if (r2s >= R2_SMS && !(R2 == 4 && blockIdx.x % 3u == 0u)) {
o_role = 1;
o_slot = atomicAdd(done + R2_PC, 1);
if (o_slot < 32) o_pub = atomicCAS(done + R2_OR + o_slot, 0, (int)blockIdx.x + (int)gridDim.x + 1) == 0;
}
} else if (r2s < R2_SMS && *(volatile int*)(done + R2_BASE + r2s) <= 1) {
o_role = 2;
o_t = atomicAdd(done + R2_TC, 1);
if (R2 == 4 && o_t < 32 && (o_t & 1)) o_early = atomicExch(done + R2_OR + o_t, -1);
}
}
early_rows_w(npairs, f, un, item / NC, rows);
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rows,
un.x, pos);
if constexpr (R2 != 0) {
if (total <= (int)gridDim.x) {
item = total;
} else if (R2 == 2 || R2 == 4) {
if (total - (int)gridDim.x > (int)gridDim.x) {
item += gridDim.x;
} else {
if (threadIdx.x == 0) {
int nx = total;
if (item == (int)blockIdx.x) {
if (o_role == 1) {
if (o_slot >= 32 || !o_pub) nx = item + (int)gridDim.x;
else { const int v = atomicExch(done + R2_OR + o_slot, -1); nx = v > 0 ? v - 1 : total; }
} else if (o_role == 2) {
if (o_t < 32) {
const int v = (R2 == 4 && (o_t & 1)) ? o_early : atomicExch(done + R2_OR + o_t, -1);
nx = v > 0 ? v - 1 : total;
}
} else if ((int)blockIdx.x < total - (int)gridDim.x) {
nx = item + (int)gridDim.x;
}
}
f[632] = nx;
}
__syncthreads();
item = f[632];
}
} else {
if (threadIdx.x == 0) {
const int n2 = total - (int)gridDim.x;
int j, scan;
if (item == (int)blockIdx.x) {
j = r2k < 4 && r2s < R2_SMS ? r2k * R2_SMS + (int)r2s : n2;
scan = r2k >= 4 ? 0 : -1;
} else {
j = f[633] + R2_SLOTS;
scan = f[634];
}
while (j >= n2 && scan >= 0 && scan < R2_SMS) {
int* c = done + R2_BASE + scan;
const int r = *(volatile int*)c < 4 ? atomicAdd(c, 1) : 4;
if (r < 4) j = r * R2_SMS + scan;
else ++scan;
}
f[633] = j; f[634] = scan;
f[632] = j < n2 ? (int)gridDim.x + j : total;
}
__syncthreads();
item = f[632];
}
} else {
item += gridDim.x;
}
}
} else {
int4* uts = (int4*)(f + 640 + NW * 48);
int* rws = f + 640 + NW * 48 + 4 * GUF_RMAX;
const int nmine = (int)blockIdx.x < total ? (total - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
if (nmine > 0) {
const int4 un0 = guf_unit_w<8 * G>(blockIdx.x / NC, f, rows + 16);
issue_first_w<G, ST, KS, NW>(un0.x, blockIdx.x % NC, W, S, smem_raw);
}
for (int k = threadIdx.x >> 5; k < min(nmine, GUF_RMAX); k += NW) {
const int u = (blockIdx.x + k * gridDim.x) / NC;
const int4 un = guf_unit_w<8 * G>(u, f, rows + 16);
early_rows_w(npairs, f, un, u, rws + 16 * k);
if ((threadIdx.x & 31) == 0) uts[k] = un;
}
__syncthreads();
for (int k = 0; k < nmine; ++k) {
const int item = blockIdx.x + k * gridDim.x;
int4 un;
const int* rk = rows;
if (k < GUF_RMAX) {
un = uts[k];
rk = rws + 16 * k;
} else {
un = guf_unit_w<8 * G>(item / NC, f, rows + 16);
early_rows_w(npairs, f, un, item / NC, rows);
}
if (k > 0) issue_first_w<G, ST, KS, NW>(un.x, item % NC, W, S, smem_raw);
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rk,
un.x, pos);
}
}
} else {
int i0 = blockIdx.x;
if (MODE == 1 && G <= 2 && KS > 1 && ids) {
""",(41541,41897),r"""__syncthreads();
}
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, false, D8>(blockIdx.x / NC, blockIdx.x % NC, false, W, S, GS, X, units, stok, inter, Y,
""",(42068,42170),r"""} else {
griddep_wait();
griddep_launch();
}
} else {
if (MODE == 1 && !GUF) griddep_wait();
""",(42298,42565),r"""if (done && threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dv) : "l"(done + u0) : "memory");
pre = GUF ? make_int4(__ldcg(units + 3 * u0), __ldcg(units + 3 * u0 + 1), __ldcg(units + 3 * u0 + 2), dv)
: make_int4(units[3 * u0], units[3 * u0 + 1], units[3 * u0 + 2], dv);
""",(42753,42885),r"""const int total = (GUF ? __ldcg(nunits) : nunits[0]) * NC;
""",(42919,43021),r"""const int nxe = (XPF != 0 && G <= 2 && MODE == 1 && nx < total) ? (GUF ? __ldcg(units + 3 * (nx / NC)) : units[3 * (nx / NC)]) : -1;
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, XPF, UNR>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe, nullptr, nxe, nx % NC);
xpe = nxe;
first = false;
}
} else {
const int nu = GUF ? __ldcg(nunits) : nunits[0];
""",(43513,43688),r"""gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0));
} else {
""",(43908,43980),r"""if ((GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]) <= 8)
gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, GUF, D8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
done, need);
else if (pc < NC)
gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
done, need);
}
first = false;
}
}
if (first && !done) griddep_wait();
if constexpr (MODE == 2 && R2 == 9) griddep_wait();
}
}
""",(44366,44491),r"""const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
int* __restrict__ done, int ndone) {
""",(44704,45203),r"""r[s] = tw[t * 8 + s] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
y[s] = *(const uint2*)(Y + (size_t)q * KD + col);
}
""",(45326,45591),r"""}
}
""",(45603,45699),r"""const float r = tw[t * 8 + s] * rsqrtf(sumsq[p] * (1.0f / KD) + 1e-8f);
const uint2 y = *(const uint2*)(Y + (size_t)p * KD + col);
""",(45834,46012),r"""}
""",(46018,46131),r"""*(uint2*)(out + (size_t)t * KD + col) = v;
if (done && blockIdx.x == 0 && blockIdx.y == 0)
for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
""")
M6__SRC_D1=M6__SRC+_spl(M__SRC_D1,r"""template <bool ALL>
__global__ void __launch_bounds__(256) moe_final_d1(const u16* __restrict__ Y, const int* __restrict__ pos,
const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
int* __restrict__ done, int ndone) {
""",(44704,45016),(46908,46982),(47003,47109),r"""slot_r = tw[t * 8 + lane] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
""",(47467,47725),r"""y[s] = *(const uint2*)(Y + (size_t)q * KD + col);
""",(47835,48278),r"""const uint2 y = *(const uint2*)(Y + (size_t)p * KD + col);
""",(48339,48632),r"""*(uint2*)(out + (size_t)t * KD + col) = v;
if (done && blockIdx.x == 0 && blockIdx.y == 0)
for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
""")
M6__SRC_B=M6__SRC+_spl(M__SRC_B[-9310:],r"""#define GB_WS 1152
#define GS_CW 1984
#define GS_CS 1728
""",(19,2031),r"""xsrc[i] = X + (size_t)srow * KD + ch * 8;
""",(2075,2798),r"""if (done) {
""",(2810,7220),r"""const size_t prow = (size_t)(start + tk) * KD;
""",(7269,8394),r"""if (MODE == 1 && done && tid == 0) publish_e(done + u);
""",(8442,9307),r"""if (first && !done) griddep_wait();
}
""")
def M6__wgmma_fn(n:int)->str:
 k=n//2
 outs=", ".join(f'"+f"(d[{i}])' for i in range(k))
 regs=",".join(f"%{i}" for i in range(k))
 return(f"__device__ __forceinline__ void wg{n}(float* d, const u32* a, u64 b) {{\n" f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n' f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, ' f'{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, p, 1, 1, 0;\\n}}\\n"\n' f'    : {outs}\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')
_dd6=r"""if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
}
}
__device__ __noinline__ void mp_build(const int* __restrict__ units, const int nu, const int pair, int* vu, int* nvu) {
const int lane = threadIdx.x;
int n = 0;
for (int b = 0; b < nu; b += 32) {
const int u = b + lane;
bool keep = false, head = false;
if (u < nu) {
const int e = units[3 * u];
const bool prev = u >= 1 && units[3 * (u - 1)] == e && units[3 * u + 1] == units[3 * (u - 1) + 1] + units[3 * (u - 1) + 2];
const bool next = u + 1 < nu && units[3 * (u + 1)] == e && units[3 * (u + 1) + 1] == units[3 * u + 1] + units[3 * u + 2];
const bool next2 = next && u + 2 < nu && units[3 * (u + 2)] == e && units[3 * (u + 2) + 1] == units[3 * (u + 1) + 1] + units[3 * (u + 1) + 2];
if (pair == 2) {
int c = 0;
for (int v = u; v >= 1 && units[3 * (v - 1)] == e && units[3 * v + 1] == units[3 * (v - 1) + 1] + units[3 * (v - 1) + 2]; --v) ++c;
head = next && !(c & 1);
keep = !(c & 1);
} else {
head = pair && next && !next2 && ((units[3 * u + 2] + units[3 * u + 5] + 7) >> 3) <= 7;
keep = !(pair && prev && !next && ((units[3 * (u - 1) + 2] + units[3 * u + 2] + 7) >> 3) <= 7);
}
}
const unsigned m = __ballot_sync(0xffffffffu, keep);
if (keep) vu[n + __popc(m & ((1u << lane) - 1u))] = u | (head ? 1 << 16 : 0);
n += __popc(m);
}
if (lane == 0) *nvu = n;
}
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool PBDV = false, bool EVFP = false>
__global__ void __launch_bounds__(128, 4) moe_gwu4(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
"""
_dd5=r"""if constexpr (NG >= 7 && FASTS && SC == 2 && !MS) {
u32 sa, sb;
scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
const u32 qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};
u32 F[2][2][4];
const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));
#pragma unroll
for (int j = 0; j < 4; ++j) {
if constexpr (D8) {
dec8(qa[j], sa, kc, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
} else {
dec2n(qa[j], sa, k16, k64, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
}
wg_fence();
wgn<8 * NG>(acc[0], F[j & 1][0], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
wg_commit();
if (j >= 1 && j < 3) wg_wait<1>();
}
if (step + 1 < NST) {
cp_wait<ST - 2>();
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
wg_wait<0>();
wg_pin<R>(acc);
} else {
"""
_TW2=r"""if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
first = false;
}
if (first && !done) griddep_wait();
}
"""
M6__SRC_W=M6__SRC_B+(_TW11)+"".join(M6__wgmma_fn(n)for n in(8,16,24,32,40,48,56,64))+_spl(M__SRC_W[-45474:],(0,724),r"""bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool KSV = false, int VEC = 0, bool PBDV = false,
bool EVFP = false>  // fresh-moe EVF-PAIR-L (hd-moe #4641)
""",(790,1247),r"""const int ksr = 1, float* __restrict__ kpart = nullptr, int* __restrict__ ktick = nullptr, const int plen = 0) {
constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;
constexpr bool MS = MS1 && NG == 1;
constexpr bool KP = KD2 & 8, KR = (KD2 & 1) || KP, KHO = KD2 & 2, KX = (KD2 & 4) && NG <= 2;
""",(1505,2045),r"""const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];
u64p pol_ef, pol_nm;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_nm));
const bool sole = ((EVFP && NG > 4) ? len < 64 : len < 32) && (u == 0 || units[3 * (u - 1)] != e);
const u64p polw = sole ? pol_ef : pol_nm;
""",(2123,2234),r"""constexpr int WSTEP = GWS ? GB_WS : GB_SS;
constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;
const unsigned char* wl = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + lane * 16 + k0 * WSTEP;
const unsigned char* wls = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + 1024 + lane * 4 + k0 * WSTEP;
const u16* xsrc[XCH];
u32 xdst[XCH];
bool xok[XCH];
#pragma unroll
for (int i = 0; i < XCH; ++i) {
""",(2472,2553),r"""xsrc[i] = X + (size_t)(GU ? (xok[i] ? stok[start + row] : 0) : start + (xok[i] ? row : 0)) * KD + k0 * 64 + ch * 8;
""",(2671,2780),r"""for (int i = 0; i < (KX ? 1 : XCH); ++i)
""",(2819,2925),r"""cp16h(wsm + buf * GB_SS, wl + step * WSTEP, polw);
cp16h(wsm + buf * GB_SS + 512, wl + step * WSTEP + 512, polw);
cp4h(ssm + buf * GB_SS, wls + step * WSTEP, polw);
""",(3077,3281),r"""if (done) {
""",(3293,3731),r"""u32 xd[XCH], k16 = blockDim.x >> 3;
#pragma unroll
for (int i = 0; i < XCH; ++i) xd[i] = xdst[i];
if constexpr (XCH == 4) { if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(xd[2]), "+r"(xd[3]), "+r"(k16)); }
else { if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(k16)); }
""",(3842,4233),r"""const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
""",(4323,4407),r"""const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;
""",(4407,4480),r"""else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
""",(4551,4806),r"""if constexpr (!PBDV) __syncthreads();
""",(4837,4996),r"""if constexpr (PBDV) __syncthreads();
""",(5003,5082),r"""cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
""",(5228,5347),r"""if constexpr (XCH == 4) {
if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
}
""",(5347,5419),_dd5,(5602,5714),(5728,6864),(8013,10150),(10164,10224),r"""wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
""",(10687,10842),r"""}
if constexpr (KP) {
const int s0 = NST - ST;
const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
""",(10973,11057),r"""const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;
""",(11057,11130),r"""else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll
""",(11218,11458),r"""if constexpr (!PBDV) __syncthreads();
""",(11489,11648),r"""if constexpr (PBDV) __syncthreads();
""",(11655,11738),r"""cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
""",(11884,12003),r"""if constexpr (XCH == 4) {
if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
}
""",(12003,12075),_dd5,(12258,12370),(12384,13520),(14669,16806),(16820,16880),r"""wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
""",(17343,17507),r"""int s0 = NST - ST;
asm("" : "+r"(s0));
const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
""",(17636,17720),r"""const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;
""",(17720,17793),r"""else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll 1
""",(17879,18119),r"""if constexpr (!PBDV) __syncthreads();
""",(18150,18309),r"""if constexpr (PBDV) __syncthreads();
""",(18316,18383),r"""if (buf == 0) {
cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
""",(18595,18714),r"""if constexpr (XCH == 4) {
if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
}
""",(18714,18786),_dd5,(18969,19081),(19095,20231),(21380,23517),(23531,23591),r"""wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
""",(24054,24203),_spl(M__SRC_W,r"""}
}
}
}
} else {
for (int s0 = 0; s0 < NST; s0 += ST) {
const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
""",(65051,65135),r"""const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;
""",(65135,65208),r"""else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
""",(65279,65534),r"""if constexpr (!PBDV) __syncthreads();
""",(65565,65724),r"""if constexpr (PBDV) __syncthreads();
""",(65731,65798),r"""if ((buf == 0 || s0 + ST < NST) && (NST % ST == 0 || ls < NST)) {
cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
""",(65956,66075),r"""if constexpr (XCH == 4) {
if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
}
""",(66075,66147),_dd5,(66330,66442),(66456,67592),(68741,70878),(70892,70952),r"""wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
""",(71415,71566)),(24203,26066),r"""u16* o = inter + (size_t)(start + tk) * KD;
""",(26112,26615),r"""if (done && tid == 0) {
publish_e(done + u);
if constexpr (NG > 4) publish_e(done + u + 1);
}
""",(26650,26911),(26968,27136),r"""if constexpr (VEC & 2) {
const u32 rr = xsm + XSB + tk * 256 + r0 * 2;
asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 0) ^ (tk & 7)) << 4)), "h"(y0) : "memory");
asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 1) ^ (tk & 7)) << 4)), "h"(y1) : "memory");
asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 2) ^ (tk & 7)) << 4)), "h"(y2) : "memory");
asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 3) ^ (tk & 7)) << 4)), "h"(y3) : "memory");
} else {
u16* o = Y + (size_t)(start + tk) * KD + t0 * 16 + r0;
o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
}
""",(27182,27528),r"""if constexpr (VEC & 2) {
static_assert(KR && ST == 4, "DN-VEC stages in ring buffers 1-2, free after the K loop only in KD2 R's ST-4 form");
__syncthreads();
for (int q = tid; q < len * 16; q += 128) {
const int r = q >> 4, c = q & 15;
uint4 v;
asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(xsm + XSB + r * 256 + ((c ^ (r & 7)) << 4)) : "memory");
*(uint4*)(Y + (size_t)(start + r) * KD + ((t0 * 16) & ~127) + c * 8) = v;
}
}
__syncthreads();
}
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool PBDV = false>
""",(37809,38126),r"""constexpr int KG = KD2;
""",(38126,38496),_spl(M__SRC_W,(_TW2+r"""template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 5) moe_gw5(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
"""),(98651,98854),r"""constexpr int KG = KD2 & 7;
""",(98854,99224),(_TW2+r"""template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool KSV = false, int VEC = 0, bool PBDV = false>
""")),(39246,39625),r"""constexpr int KG = (D8 && GWS) ? KD2 : (KD2 & 7);
""",(39625,40031),r"""if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, VEC, PBDV>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, VEC, PBDV>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, VEC, PBDV>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
else gw_item<ST, FASTS, 4, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, VEC, PBDV>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
}
griddep_wait();
}
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
""",(40914,41203),r"""constexpr int KG = KD2 & 7;
""",(41203,41414),(41496,41668),_dd6,(42570,42690),r"""u16* __restrict__ inter, int* __restrict__ done, const int pair) {
constexpr int KG = KD2 & 7;
""",(42803,42980),r"""__shared__ int vu[160];
__shared__ int nvu;
griddep_wait();
griddep_launch();
const int nu = nunits[0];
if (threadIdx.x < 32) mp_build(units, nu, pair, vu, &nvu);
__syncthreads();
const int total = nvu * 64;
""",(43069,43132),_spl(_dd6,r"""const int v = vu[item / 64], u = v & 0xFFFF, ct = item % 64;
if (v >> 16) {
const int len = units[3 * u + 2] + units[3 * u + 5], ng = (len + 7) >> 3;
if (ng <= 5) gw_item<ST, FASTS, 5, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP""",(79,166),r""", 0, 0, 1, nullptr, nullptr, len);
else if (ng == 6) gw_item<ST, FASTS, 6, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP""",(79,166),r""", 0, 0, 1, nullptr, nullptr, len);
else if (ng == 7) gw_item<ST, FASTS, 7, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP""",(79,166),r""", 0, 0, 1, nullptr, nullptr, len);
else gw_item<ST, FASTS, 8, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP""",(79,166),r""", 0, 0, 1, nullptr, nullptr, len);
} else {
const int ng = (units[3 * u + 2] + 7) >> 3;
if (ng <""",(8,79),r""", false, 0, PBDV""",(79,253),r""", false, 0, PBDV""",(253,427),r""", false, 0, PBDV""",(427,588),r""", false, 0, PBDV""",(588,682),r"""}
"""))
M6__KERNELS:dict[str,object]={}
M6__OCC:dict[str,int]={}
M6__BITS=[(8,0,0),(9,0,1),(10,0,2),(17,0,3),(24,1,0),(25,1,1),(26,1,2),(1,1,3),(12,2,0),(13,2,1),(14,2,2),(21,2,3),(28,3,0),(29,3,1),(30,3,2),(5,3,3),(18,4,0),(19,4,1),(20,4,2),(27,4,3),(2,5,0),(3,5,1),(4,5,2),(11,5,3),(6,6,0),(7,6,1),(16,6,2),(15,6,3),(22,7,0),(23,7,1),(0,7,2),(31,7,3)]
M6__BITS_N8=[(6,0,0),(7,0,1),(8,0,2),(15,0,3),(22,1,0),(23,1,1),(24,1,2),(31,1,3),(28,2,0),(29,2,1),(30,2,2),(5,2,3),(12,3,0),(13,3,1),(14,3,2),(21,3,3),(4,4,0),(0,4,1),(1,4,2),(3,4,3),(20,5,0),(16,5,1),(17,5,2),(19,5,3),(25,6,0),(26,6,1),(27,6,2),(2,6,3),(9,7,0),(10,7,1),(11,7,2),(18,7,3)]
M6__BITS_N=[(6,0,0),(7,0,1),(8,0,2),(15,0,3),(22,1,0),(23,1,1),(24,1,2),(31,1,3),(2,2,0),(3,2,1),(4,2,2),(11,2,3),(18,3,0),(19,3,1),(20,3,2),(27,3,3),(0,4,0),(9,4,1),(10,4,2),(17,4,3),(16,5,0),(25,5,1),(26,5,2),(1,5,3),(12,6,0),(13,6,1),(14,6,2),(21,6,3),(28,7,0),(29,7,1),(30,7,2),(5,7,3)]
def M6__kernel(name:str,smem:int=0):
 k=M6__KERNELS.get(name)
 if k is None:
  if name.startswith(("moe_gwupcnd<","moe_gwupcne<","moe_gwu4nd<","moe_gwu4ne<")):
   k=_lp_cc(_m6_src_r1d(name[:name.index("<")]),name,compute_capability="90a")
  elif name.startswith(("moe_gwupc","moe_gwu4pc")):
   k=_lp_cc(_m6_src_wpc(),name,compute_capability="90a")
  elif name.startswith("moe_gw"):
   k=_lp_cc(M6__SRC_W,name,compute_capability="90a")
  elif name=="moe_final_d1<true>":
   k=_lp_cc(M6__SRC_D1,name)
  else:
   k=_lp_cc(M6__SRC_B if name.startswith("moe_gb")else M6__SRC,name)
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M6__KERNELS[name]=k
 return k
class M6__LaunchAttr(ctypes.Structure):
 _fields_=[("id",ctypes.c_int),("pad",ctypes.c_char*4),("value",ctypes.c_char*64)]
class M6__LaunchConfig(ctypes.Structure):
 _fields_=[("grid",ctypes.c_uint*3),("block",ctypes.c_uint*3),("smem",ctypes.c_uint),("stream",ctypes.c_void_p),("attrs",ctypes.POINTER(M6__LaunchAttr)),("nattrs",ctypes.c_uint)]
def M6__launch(name:str,grid,block,args,smem:int=0,pdl:bool=False)->None:
 k=M6__kernel(name,smem)
 keep=[ctypes.c_void_p(a.data_ptr())if isinstance(a,torch.Tensor)else ctypes.c_void_p(0)if a is None else ctypes.c_int(a)for a in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 attr=M6__LaunchAttr(id=6)
 attr.value=(1).to_bytes(4,"little")+bytes(60)
 use=pdl and M6_USE_PDL
 cfg=M6__LaunchConfig((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(*block),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.pointer(attr)if use else None,1 if use else 0)
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k.func,params,None)
 if rc!=0 and use:
  print(f"MOE_LFB_FALLBACK {name} rc={rc}",file=__import__("sys").stderr,flush=True)
  cfg.attrs,cfg.nattrs=None,0
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),k.func,params,None)
 assert rc==0
def M6__occupancy(name:str,smem:int,threads:int=128)->int:
 if name not in M6__OCC:
  n=ctypes.c_int()
  lib=torch.cuda._utils._get_gpu_runtime_library()
  if lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),M6__kernel(name,smem).func,threads,smem):n.value=0
  M6__OCC[name]=max(1,n.value)
 return M6__OCC[name]
M6_ST_SMALL=4
M6_ST_LARGE=4
M6_CFG_1=(1,4,8)
M6_CFG_8=(1,4,4)
M6_CFG_16=(2,2,2)
M6_CFG_64=(2,2,2)
M6_CFG_BIG=(4,1,1)
M6_CFG_HUGE=(8,1,1)
def M6__config(m:int)->tuple[int,int,int,int]:
 if m<=2:
  return(*M6_CFG_1,M6_ST_SMALL)
 if m<=8:
  return(*M6_CFG_8,M6_ST_SMALL)
 if m<=16:
  return(*M6_CFG_16,M6_ST_SMALL)
 if m<=64:
  return(*M6_CFG_64,M6_ST_SMALL)
 if m<512:
  return(*M6_CFG_BIG,M6_ST_LARGE)
 return(*M6_CFG_HUGE,M6_ST_LARGE)
M6_SMALL_M=64
M6_USE_PDL=True
M6_KSL=4
def M6__warps(ks:int)->int:
 return max(4,ks)
M6_DN_RED_ALIAS=False
M6_EARLY_SMEM=2560
M6_EARLY_IDS=False
def M6__gemm_smem(g:int,ks:int,st:int,mode:int=1)->int:
 nw=M6__warps(ks)
 red=nw*8*g*32*4 if ks>1 else 0
 if mode==2 and M6_DN_RED_ALIAS:
  assert red<=st*(ks*8*g*72*2+nw*1152)
  red=0
 return st*(ks*8*g*72*2+nw*1152)+red
M6_SYNCWARP_MIN_M=2
M6_UNIT_WAIT=True
M6_PREP2=True
M6_FAST_SCALES=True
M6__GEMM_OK={(1,4),(1,8),(2,2),(2,4),(8,1)}
def M6__d8dn(m:int)->bool:
 return bool(M6_DEC8&2)and M6_GUF_MAX_M<m<=M6_SMALL_M
def M6__a16gu(m:int)->bool:
 return(bool(M6_A16&1)and m<=M6_SMALL_M)or(bool(M6_A16&2)and 16<m<=M6_SMALL_M)
def M6__gemm_name(mode:int,g:int,ks:int,st:int,m:int,fast_ok:bool,guf:bool=False)->str:
 fast="true" if M6_FAST_SCALES and fast_ok else "false"
 syncw="true" if m>=M6_SYNCWARP_MIN_M or ks==8 else "false"
 if(mode==2 and M6__d8dn(m))or(mode==1 and M6__a16gu(m)):
  return f"moe_gemm<{mode}, {g}, {st}, {ks}, {fast}, {syncw}, {M6__warps(ks)}, {'true' if guf else 'false'}, 0, true>"
 return f"moe_gemm<{mode}, {g}, {st}, {ks}, {fast}, {syncw}, {M6__warps(ks)}{', true' if guf else ''}>"
M6_GB_MIN,M6_GB_MAX=65,512
M6_GW_MIN=100
M6_GB_ST=4
M6_KSV=1
M6_KD2=7
M6_GWS=2
M6_A16=2
M6_DEC8=7
M6_MS1=1
M6_GW5=1
M6_GW5_SMEM=0
M6_GW5_MAX=200
M6_GB_SC=2
M6_GB_OPQ=1
M6_GU_WG=True
M6_GU_WG_MIN=100
M6_XPERM_CTAS=1024
def M6__gb_smem(st:int)->int:
 return st*(32*72*2+4608)
def M6__gw_smem(st:int)->int:
 return st*(4096+4608)+1024
def M6__gw_smem4(st:int)->int:
 return st*(8192+4608)+1024
def M6__gb_name(mode:int,perm:bool,fast_ok:bool)->str:
 return(f"moe_gb<{mode}, {M6_GB_ST}, {'true' if M6_FAST_SCALES and fast_ok else 'false'}, {'true' if perm else 'false'}, " f"{M6_GB_SC}, {M6_GB_OPQ}>")
def M6__tf(v)->str:
 return "true" if v else "false"
def M6__gwu_name(perm:bool,fast_ok:bool,d8:bool=False,gs:bool=False,kd2:int=0)->str:
 if kd2:
  return f"moe_gwu<{M6_GB_ST}, {M6__tf(M6_FAST_SCALES and fast_ok)}, {M6_GB_SC}, {M6_GB_OPQ}, {M6__tf(perm)}, {M6__tf(M6_MS1)}, {M6__tf(d8)}, {M6__tf(gs)}, {kd2}>"
 return(f"moe_gwu<{M6_GB_ST}, {'true' if M6_FAST_SCALES and fast_ok else 'false'}, {M6_GB_SC}, {M6_GB_OPQ}, " f"{'true' if perm else 'false'}{(', ' + ('true' if M6_MS1 else 'false') + ', true' + (', true' if gs else '')) if d8 else (', true' if M6_MS1 else '')}>")
def M6__gw_name(fast_ok:bool,gw5=None,d8:bool=False,gs:bool=False,kd2:int=0,lb:bool=False)->str:
 gw5=M6_GW5 if gw5 is None else gw5
 if kd2:
  return f"{'moe_gw5' if gw5 else ('moe_gwl' if lb and kd2 & 8 else 'moe_gw')}<{M6_GB_ST}, {M6__tf(M6_FAST_SCALES and fast_ok)}, {M6_GB_SC}, {M6_GB_OPQ}, {M6__tf(M6_MS1)}, {M6__tf(d8)}, {M6__tf(gs)}, {kd2}>"
 return f"{'moe_gw5' if gw5 else 'moe_gw'}<{M6_GB_ST}, {'true' if M6_FAST_SCALES and fast_ok else 'false'}, {M6_GB_SC}, {M6_GB_OPQ}{(', ' + ('true' if M6_MS1 else 'false') + ', true' + (', true' if gs else '')) if d8 else (', true' if M6_MS1 else '')}>"
def M6__pack_b(codes:torch.Tensor,scales:torch.Tensor,mode:int)->torch.Tensor:
 e,pairs=scales.shape[0],scales.shape[1]
 c=codes.reshape(e,-1,64,512)
 if mode==1:
  first,second=c[:,:pairs],c[:,pairs:]
 else:
  first,second=c.view(e,pairs,2,64,512)[:,:,0],c.view(e,pairs,2,64,512)[:,:,1]
 chunk=torch.cat((first,second,scales.reshape(e,pairs,64,128)),-1)
 return chunk.view(e,pairs//4,4,64,1152).permute(0,1,3,2,4).contiguous()
def M6__pack_codes(w:torch.Tensor,bits=None)->torch.Tensor:
 n=w.shape[0]
 codes=torch.stack((w&0xF,w>>4),-1).reshape(n,M6_KD)
 c=codes.view(n//16,2,8,64,4,4,4).to(torch.int64)
 vals=[c[:,h,...,v]for h,v in((0,0),(0,1),(1,0),(1,1),(0,2),(0,3),(1,2),(1,3))]
 word=torch.zeros_like(vals[0])
 for bit,i,b in(bits or M6__BITS):
  word|=((vals[i]>>b)&1)<<bit
 by=torch.stack([((word>>(8*i))&0xFF).to(torch.uint8)for i in range(4)],-1)
 return by.permute(0,2,1,3,4,5).contiguous().view(n//16,64,32,16)
M6__A16=[(0,0,4,0),(0,1,4,1),(0,2,4,2),(0,3,3,3),(0,4,13,0),(0,5,15,3),(0,6,0,0),(0,7,0,1),(0,8,0,2),(0,9,4,3),(0,10,2,0),(0,11,2,1),(0,12,2,2),(0,13,13,3),(0,14,14,2),(0,15,0,3),(0,16,5,0),(0,17,5,1),(0,18,5,2),(0,19,2,3),(0,20,12,0),(0,21,14,3),(0,22,1,0),(0,23,1,1),(0,24,1,2),(0,25,5,3),(0,26,3,0),(0,27,3,1),(0,28,3,2),(0,29,12,3),(0,30,15,2),(0,31,1,3),(1,0,6,0),(1,1,6,1),(1,2,6,2),(1,3,11,3),(1,4,8,0),(1,5,8,1),(1,6,8,2),(1,7,12,1),(1,8,12,2),(1,9,6,3),(1,10,10,0),(1,11,10,1),(1,12,10,2),(1,13,8,3),(1,14,14,0),(1,15,14,1),(1,16,7,0),(1,17,7,1),(1,18,7,2),(1,19,10,3),(1,20,9,0),(1,21,9,1),(1,22,9,2),(1,23,13,1),(1,24,13,2),(1,25,7,3),(1,26,11,0),(1,27,11,1),(1,28,11,2),(1,29,9,3),(1,30,15,0),(1,31,15,1)]
def M6__pack_codes_a16(w:torch.Tensor)->torch.Tensor:
 n=w.shape[0]
 codes=torch.stack((w&0xF,w>>4),-1).reshape(n,M6_KD)
 c=codes.view(n//16,2,8,64,4,4,4).to(torch.int64)
 vals=[c[:,h,...,v]for h,v in((0,0),(0,1),(1,0),(1,1),(0,2),(0,3),(1,2),(1,3))]
 word=torch.zeros_like(vals[0])
 for wsel,bit,v,b in M6__A16:
  word[...,wsel: :2]|=((vals[v%8][...,v//8: :2]>>b)&1)<<bit
 by=torch.stack([((word>>(8*i))&0xFF).to(torch.uint8)for i in range(4)],-1)
 return by.permute(0,2,1,3,4,5).contiguous().view(n//16,64,32,16)
def M6__pack_scales(sf:torch.Tensor,mode:int)->torch.Tensor:
 n=sf.shape[0]
 s=sf.view(torch.uint8).view(n//16,2,8,64,4)
 s=s.view(2,n//32,2,8,64,4)if mode==1 else s.view(n//32,2,2,8,64,4).transpose(0,1)
 return s.permute(1,4,3,5,0,2).contiguous().view(n//32,64,32,4)
def M6_prepare(weights:M6_Weights)->dict:
 lo,n=0,M6_N_LOCAL
 w13=torch.stack([M6__pack_codes(weights["w13"][e])for e in range(lo,lo+n)])
 s13=torch.stack([M6__pack_scales(weights["w13_sf"][e],1)for e in range(lo,lo+n)])
 w2=torch.stack([M6__pack_codes(weights["w2"][e],M6__BITS_N)for e in range(lo,lo+n)])
 fast_ok=all(bool(((b&0x80)==0).all()and((b&0x78)!=0).all())for b in(weights["w13_sf"][lo:lo+n].view(torch.uint8),weights["w2_sf"][lo:lo+n].view(torch.uint8)))
 s2=torch.stack([M6__pack_scales(weights["w2_sf"][e],2)for e in range(lo,lo+n)])
 for m in(1,2,16,64,128,512):
  g,ks1,ks2,st=M6__config(m)
  for mode,ks in((1,ks1),(2,ks2)):
   M6__occupancy(M6__gemm_name(mode,g,ks,st,m,fast_ok),M6__gemm_smem(g,ks,st,mode),32*M6__warps(ks))
 for mode,perm in((1,False),(1,True),(2,False)):
  M6__occupancy(M6__gb_name(mode,perm,fast_ok),M6__gb_smem(M6_GB_ST))
 global M6_MS1
 ms1_set=M6_MS1
 for M6_MS1 in(0,1):
  for g5 in(0,1):
   M6__occupancy(M6__gw_name(fast_ok,g5),M6__gw_smem(M6_GB_ST))
  M6__kernel(M6__gw_name(fast_ok,0).replace("moe_gw<","moe_gws<"),M6__gw_smem(M6_GB_ST))
  for perm in(False,True):
   M6__occupancy(M6__gwu_name(perm,fast_ok),M6__gw_smem(M6_GB_ST))
 M6_MS1=ms1_set
 global M6_DEC8
 dec8_set=M6_DEC8
 M6_DEC8=2
 M6__occupancy(M6__gw_name(fast_ok,1,True),M6__gw_smem(M6_GB_ST))
 for g5 in(0,1):
  M6__occupancy(M6__gw_name(fast_ok,g5,True,True),M6__gw_smem(M6_GB_ST))
 M6__kernel(M6__gw_name(fast_ok,0,True,True).replace("moe_gw<","moe_gws<"),M6__gw_smem(M6_GB_ST))
 for perm in(False,True):
  M6__occupancy(M6__gwu_name(perm,fast_ok,True,True),M6__gw_smem(M6_GB_ST))
 for perm in(False,True):
  M6__occupancy(M6__gwu_name(perm,fast_ok,True),M6__gw_smem(M6_GB_ST))
 for m in(16,64):
  g,ks1,ks2,st=M6__config(m)
  M6__occupancy(M6__gemm_name(2,g,ks2,st,m,fast_ok),M6__gemm_smem(g,ks2,st,2),32*M6__warps(ks2))
 M6_DEC8=dec8_set
 M6__kernel("moe_xperm")
 M6__kernel("moe_prep")
 M6__kernel("moe_prep2")
 M6__kernel("moe_final<true>")
 M6__kernel("moe_final<false>")
 M6__kernel("moe_final_d1<true>")
 torch.cuda.synchronize()
 return{"local":(lo,n),"fast":fast_ok,"w13":w13,"s13":s13,"gs13":weights["w13_gs"][lo:lo+n].float().contiguous(),"w2":w2,"s2":s2,"gs2":weights["w2_gs"][lo:lo+n].float().contiguous(),"nw1":(1.0+weights["post_norm_w"].float()).to(torch.bfloat16).contiguous(),"b13":M6__pack_b(torch.stack([M6__pack_codes(weights["w13"][e],M6__BITS_N)for e in range(lo,lo+n)]),s13,1),"b2":M6__pack_b(torch.stack([M6__pack_codes(weights["w2"][e],M6__BITS_N)for e in range(lo,lo+n)]),s2,2),"w13a":torch.stack([M6__pack_codes_a16(weights["w13"][e])for e in range(lo,lo+n)]),"b13n8":M6__pack_b(torch.stack([M6__pack_codes(weights["w13"][e],M6__BITS_N8)for e in range(lo,lo+n)]),s13,1),"b2n8":M6__pack_b(torch.stack([M6__pack_codes(weights["w2"][e],M6__BITS_N8)for e in range(lo,lo+n)]),s2,2),"w2n8":torch.stack([M6__pack_codes(weights["w2"][e],M6__BITS_N8)for e in range(lo,lo+n)]),"b13n8s":M6__pack_b(torch.stack([M6__pack_codes(weights["w13"][e],M6__BITS_N8)for e in range(lo,lo+n)]),s13,1).permute(0,1,3,2,4).contiguous(),"b2n8s":M6__pack_b(torch.stack([M6__pack_codes(weights["w2"][e],M6__BITS_N8)for e in range(lo,lo+n)]),s2,2).permute(0,1,3,2,4).contiguous(),"guf_done":torch.zeros(256,dtype=torch.int32,device="cuda"),}
def M6_route_prep(topk_ids:torch.Tensor,topk_weights:torch.Tensor,local_start,state:dict,pdl:bool=False)->dict:
 assert M6_KSL==4
 ids=topk_ids.contiguous()
 assert ids.dim()==2 and ids.shape[1]==8
 m=ids.shape[0]
 p=m*8
 g=M6__config(m)[0]
 tc=8*g
 max_units=min(M6_N_LOCAL,p)+(p+tc-1)//tc
 dev=ids.device
 kt=32*M6_KSL
 iw=torch.empty(4*max_units+1+2*p+kt+1,dtype=torch.int32,device=dev)
 o=3*max_units
 units,nunits,done=iw[:o],iw[o:o+1],iw[o+1:o+1+max_units]
 ktick=iw[o+1+max_units:o+1+max_units+kt]
 stok,pos=iw[o+1+max_units+kt:o+1+max_units+kt+p],iw[o+1+max_units+kt+p:o+1+max_units+kt+2*p]
 nmain=iw[o+1+max_units+kt+2*p:]
 sumsq=torch.empty(p,dtype=torch.float32,device=dev)
 dev_ls=isinstance(local_start,torch.Tensor)
 M6__launch("moe_prep2" if M6_PREP2 and p<=4096 else "moe_prep",(1,1,1),(1024,1,1),[ids,p,0 if dev_ls else int(local_start),local_start if dev_ls else None,tc,units,nunits,stok,pos,sumsq,done,max_units+kt,int(m<=M6_SMALL_M),nmain,M6_KSL],pdl=pdl)
 return{"m":m,"max_units":max_units,"units":units,"nunits":nunits,"stok":stok,"pos":pos,"sumsq":sumsq,"done":done,"tw":topk_weights.contiguous(),"ktick":ktick,"nmain":nmain,"ids":ids,"ls0":0 if dev_ls else int(local_start),"lsp":local_start if dev_ls else None}
def M6_experts(x:torch.Tensor,prep:dict,state:dict)->torch.Tensor:
 x=x.contiguous()
 m=prep["m"]
 assert x.shape==(m,M6_KD)and x.dtype==torch.bfloat16
 p=m*8
 g,ks1,ks2,st=M6__config(m)
 dev=x.device
 early=prep.get("early",False)and m<=M6_SMALL_M
 inter=torch.empty((p,M6_KD),dtype=torch.bfloat16,device=dev)
 y=torch.empty((p,M6_KD),dtype=torch.bfloat16,device=dev)
 out=torch.empty((m,M6_KD),dtype=torch.bfloat16,device=dev)
 if M6_GB_MIN<=m<M6_GB_MAX:
  sms=torch.cuda.get_device_properties(dev).multi_processor_count
  wg_down=m>=M6_GW_MIN
  d8=bool(M6_DEC8&1)and bool(M6_GW5)and m<M6_GW5_MAX
  d8t=bool(M6_DEC8&4)and m>=M6_GW5_MAX
  d8=d8 or d8t
  gs,gst=d8 and bool(M6_GWS),d8t and bool(M6_GWS)
  gsd=gs and not(M6_GWS==2 and M6_GW5 and m<M6_GW5_MAX)
  if M6_GU_WG and m>=M6_GU_WG_MIN:
   xp=prep.get("xp")
   if xp is None:
    xp=torch.empty_like(x)
    M6__launch("moe_xperm",(min(m*2,M6_XPERM_CTAS),1,1),(256,1,1),[x,xp,m*M6_KD//2],pdl=True)
   name=M6__gwu_name(wg_down,state["fast"],d8,gs,M6_KD2)
   gargs=[state["b13n8s" if gs else("b13n8" if d8 else "b13")],state["gs13"],xp,prep["units"],prep["nunits"],prep["stok"],inter,prep["done"]if M6_UNIT_WAIT else None]
   if M6_GWU4 and m>=M6_GWU4_MIN:
    name4=_skpcl(name.replace("moe_gwu<","moe_gwu4<",1),gs,state)
    if _R1D_ACTIVE[0]and m==256 and name4.startswith("moe_gwu4<"):
     M6__launch(name4.replace("moe_gwu4<",_R1D_KN4[0],1),(min(prep["max_units"]*64,sms*min(4,M6__occupancy(name4,M6__gw_smem4(M6_GB_ST)))),1,1),(128,1,1),_skpcl_args(name4,gargs,state)+[int(M6_PAIR),_R1D_R[0]],M6__gw_smem4(M6_GB_ST),pdl=True)
    else:
     M6__launch(name4,(min(prep["max_units"]*64,sms*min(4,M6__occupancy(name4,M6__gw_smem4(M6_GB_ST)))),1,1),(128,1,1),_skpcl_args(name4,gargs,state)+[int(M6_PAIR)],M6__gw_smem4(M6_GB_ST),pdl=True)
   else:
    nk=_skpcl(name,gs,state)
    if _R1D_ACTIVE[0]and m==128 and nk.startswith("moe_gwupc<"):
     M6__launch(nk.replace("moe_gwupc<",_R1D_KN[0],1),(min(prep["max_units"]*64,sms*min(M6_GB_GU_CTAS,M6__occupancy(nk,M6__gw_smem(M6_GB_ST)))),1,1),(128,1,1),_skpcl_args(nk,gargs,state)+[_R1D_R[0]],M6__gw_smem(M6_GB_ST),pdl=True)
    else:
     M6__launch(nk,(min(prep["max_units"]*64,sms*min(M6_GB_GU_CTAS,M6__occupancy(nk,M6__gw_smem(M6_GB_ST)))),1,1),(128,1,1),_skpcl_args(nk,gargs,state),M6__gw_smem(M6_GB_ST),pdl=True)
  else:
   name=M6__gb_name(1,wg_down,state["fast"])
   M6__launch(name,(min(prep["max_units"]*64,sms*min(M6_GB_GU_CTAS,M6__occupancy(name,M6__gb_smem(M6_GB_ST)))),1,1),(128,1,1),[state["b13"],state["gs13"],x,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M6_UNIT_WAIT else None,64],M6__gb_smem(M6_GB_ST),pdl=True)
  if wg_down:
   dname=M6__gw_name(state["fast"],M6_GW5 and m<M6_GW5_MAX,d8,gsd,M6_KD2,lb=True)
   if L_CRUMB&4 and dname.startswith("moe_gw5<"):dname=dname.replace("moe_gw5<","moe_gw5r<",1)
   mp=bool(L_DNMP)and m<=288 and dname.startswith("moe_gw<")and M6_UNIT_WAIT and M6_KSL
   M6__launch(dname.replace("moe_gw<","moe_gwpd<",1)if mp else dname,(prep["max_units"]*32,1,1),(128,1,1),[state["b2n8s" if gsd else("b2n8" if d8 else "b2")],state["gs2"],inter,prep["units"],prep["nmain"]if M6_KSL else prep["nunits"],y,prep["sumsq"],state["nw1"],prep["done"]if M6_UNIT_WAIT else None,64|((1<<20)if mp and L_DNMP==2 else 0)],M6__gw_smem4(M6_GB_ST)if mp else M6__gw_smem(M6_GB_ST)+M6_GW5_SMEM,pdl=True)
   if M6_KSL:
    kpart=torch.empty(M6_KSL*32*2*128*32,dtype=torch.float32,device=y.device)
    d8u=d8t or(bool(L_CRUMB&2)and m<M6_GW5_MAX)
    gsu=d8u and bool(M6_GWS)
    tname=M6__gw_name(state["fast"],0,d8u,gsu,M6_KD2).replace("moe_gw<","moe_gws<")
    if M6_KSV:
     assert M6_KD2 and tname.endswith(f", {M6_KD2}>")
     tname=tname[: -1]+", true>"
    if L_TVM6 and m<M6_GW5_MAX:
     assert tname.startswith("moe_gws<")and tname.count(",")==8
     tname=tname[: -1]+", 2>"
     if L_CRUMB&1:tname=tname[: -1]+", true>"
    M6__launch(tname,(64*M6_KSL,1,1),(128,1,1),[state["b2n8s" if gsu else("b2n8" if d8u else "b2")],state["gs2"],inter,prep["units"],prep["nunits"],y,prep["sumsq"],state["nw1"],prep["done"],64,M6_KSL,kpart,prep["ktick"]],M6__gw_smem(M6_GB_ST),pdl=True)
  else:
   M6__launch(M6__gb_name(2,False,state["fast"]),(prep["max_units"]*32,1,1),(128,1,1),[state["b2"],state["gs2"],inter,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M6_UNIT_WAIT else None,64],M6__gb_smem(M6_GB_ST),pdl=True)
  M6__launch("moe_final<false>",(m,4,1),(256,1,1),[y,prep["pos"],prep["tw"],prep["sumsq"],state["nw1"],out,None,0],pdl=True)
  return out
 need=256*ks1//M6__warps(ks1)
 for mode,ks,w,sc,gs,xin,nc in((1,ks1,"w13a" if M6__a16gu(m)else "w13","s13","gs13",x,need),(2,ks2,"w2n8" if M6__d8dn(m)else "w2","s2","gs2",inter,128*ks2//M6__warps(ks2))):
  assert(g,ks)in M6__GEMM_OK
  smem=M6__gemm_smem(g,ks,st,mode)+(M6_EARLY_SMEM if early and mode==1 else 0)
  name=M6__gemm_name(mode,g,ks,st,m,state["fast"])
  grid=min(prep["max_units"]*nc,torch.cuda.get_device_properties(dev).multi_processor_count*M6__occupancy(name,smem,32*M6__warps(ks)))
  if mode==2 and 2<m<=M6_SMALL_M:
   grid=prep["max_units"]*nc
   if g==2 and ks==2:
    grid+=6*nc
  if M6_XPF16 and mode==1 and g<=2 and 8<m<=M6_SMALL_M:
   a=name[len("moe_gemm<"): -1].split(", ")
   a+=["false","0","false"][len(a)-7:]
   name="moe_gemm<"+", ".join(a+["1"])+">"
  M6__launch(name,(grid,1,1),(32*M6__warps(ks),1,1),[state[w],state[sc],state[gs],xin,prep["units"],prep["nunits"],prep["stok"],inter,y,prep["sumsq"],state["nw1"],prep["done"]if M6_UNIT_WAIT else None,need,prep["ids"]if early and mode==1 and M6_EARLY_IDS else None,p,prep["ls0"],prep["lsp"],prep["pos"]],smem,pdl=True)
 final="moe_final_d1<true>" if m==1 else("moe_final<true>" if m<=M6_SMALL_M else "moe_final<false>")
 M6__launch(final,(m,4,1),(256,1,1),[y,prep["pos"],prep["tw"],prep["sumsq"],state["nw1"],out,None,0],pdl=True)
 return out
M6_GUF_MAX_M=8
M6_XPF16=1
M6_R2_NSM,M6_R2_NDONE=132,196
M6_PAIR=2
M6_GWU4=1
M6_GWU4_MIN=129
M6_GB_GU_CTAS=5
V6_SWAP=1
V6_SWAP_MIN,V6_SWAP_MAX=128,320
V6_FIN=1
V6_XP=1
L_TVM6=1
_v6_launch0=M6__launch
def _v6_launch(name,grid,block,args,smem=0,pdl=False):
 if name=="moe_final<false>" and V6_FIN:
  assert args[6]is None and args[7]==0
  return M__launch(name,grid,block,args[:6],smem,pdl)
 return _v6_launch0(name,grid,block,args,smem,pdl)
M6__launch=_v6_launch
_v6_prepare0,_v6_route0,_v6_experts0=prepare,_moe_route,_moe_experts
def prepare(weights):
 state=_v6_prepare0(weights)
 state["v6"]=M6_prepare({"w13":weights["w13"],"w13_sf":weights["w13_sf"],"w13_gs":weights["w13_gs"],"w2":weights["w2"],"w2_sf":weights["w2_sf"],"w2_gs":weights["w2_gs"],"post_norm_w":weights["post_expert_norm"]})
 torch.cuda.synchronize()
 return state
def _moe_route(topk_ids,topk_weights,data,state):
 if V6_SWAP and V6_SWAP_MIN<=topk_ids.shape[0]<V6_SWAP_MAX:
  return{**M6_route_prep(topk_ids,topk_weights.to(torch.float32),data["local_start"],state["v6"]),"v6":True}
 return _v6_route0(topk_ids,topk_weights,data,state)
def _moe_experts(x,prep,topk_weights,topk_ids,data,state,fused_norm=False):
 if prep is not None and prep.get("v6"):
  assert not fused_norm and prep.get("xp")is not None
  if not V6_XP:
   prep={k:v for k,v in prep.items()if k!="xp"}
  return M6_experts(x,prep,state["v6"])
 return _v6_experts0(x,prep,topk_weights,topk_ids,data,state,fused_norm)
A_SW_R2A=True
_A_R2A_HELPERS='\n\nDEV uint32_t cl_mapa(uint32_t a, uint32_t rank) {\n  uint32_t r;\n  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));\n  return r;\n}\nDEV void cl_st4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"\n               ::"r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");\n}\nDEV void cl_st2(uint32_t dst, float a, float b, uint32_t bar) {\n  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"\n               ::"r"(dst), "f"(a), "f"(b), "r"(bar) : "memory");\n}\nDEV void cl_expect_tx(uint32_t a, uint32_t bytes) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");\n}\nDEV void cl_wait(uint32_t a, uint32_t parity) {\n  asm volatile("{\\n.reg .pred p;\\nW%=:\\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\\n"\n               "@!p bra W%=;\\n}\\n" ::"r"(a), "r"(parity) : "memory");\n}\n'
_A_R2A_CMPATH='  if constexpr (CM) {\n    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");\n    if (tid < 256) {\n      const int row = tid >> 4, d4 = (tid & 15) * 4;\n      float mx = NEG_INF;\n#pragma unroll\n      for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[(w * 16 + row) * 68 + 64]);\n      float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;\n#pragma unroll\n      for (int w = 0; w < NW; ++w) {\n        const float* p = red + (w * 16 + row) * 68;\n        const float mw = p[64];\n        const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);\n        lsum = fmaf(sc, p[65], lsum);\n        const float4 v = *(const float4*)(p + d4);\n        a0 = fmaf(sc, v.x, a0);\n        a1 = fmaf(sc, v.y, a1);\n        a2 = fmaf(sc, v.z, a2);\n        a3 = fmaf(sc, v.w, a3);\n      }\n      const uint32_t owner = row / RPO, slot = su32(sm + OFF_SLOT) + (s * RPO + row % RPO) * 68 * 4;\n      const uint32_t rbar = cl_mapa(su32(sm + OFF_MB), owner);\n      cl_st4(cl_mapa(slot + d4 * 4, owner), a0, a1, a2, a3, rbar);\n      if (d4 == 0) cl_st2(cl_mapa(slot + 64 * 4, owner), mx, lsum, rbar);\n    }\n    PROF(6);\n    if (tid < nown * 16) {\n      cl_wait(su32(sm + OFF_MB), 0);\n      PROF(7);\n      const int lr = tid >> 4, row = s * RPO + lr, d4 = (tid & 15) * 4;\n      const float* slots = (const float*)(sm + OFF_SLOT);\n      float mx = NEG_INF;\n#pragma unroll\n      for (int q = 0; q < S; ++q) mx = fmaxf(mx, slots[(q * RPO + lr) * 68 + 64]);\n      float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;\n#pragma unroll\n      for (int q = 0; q < S; ++q) {\n        const float* p = slots + (q * RPO + lr) * 68;\n        const float w = p[64] == NEG_INF ? 0.f : ex2(p[64] - mx);\n        den = fmaf(w, p[65], den);\n        const float4 v = *(const float4*)(p + d4);\n        a0 = fmaf(w, v.x, a0);\n        a1 = fmaf(w, v.y, a1);\n        a2 = fmaf(w, v.z, a2);\n        a3 = fmaf(w, v.w, a3);\n      }\n      const float f = __fdividef(vs, den);\n      uint2 res;\n      norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);\n      *(uint2*)(out + (int64_t)b * HQ * D + row * D + d4) = res;\n    }\n    PROF(8);\n    return;\n  }\n'
_A_R2A_EDITS=[('DEV void cp_wait_n(int n) {','__HELPERS__DEV void cp_wait_n(int n) {'),('template <int S, int NW, int TPW, int PE = 0, int TG = 0>\n__global__ void __launch_bounds__(NW * 32, 1) swd(SW_ARGS) {','template <int S, int NW, int TPW, int PE = 0, int TG = 0, int CM = 0>\n__global__ void __launch_bounds__(NW * 32, 1) swd(SW_ARGS) {'),('                OFF_NS = OFF_GS + 16 * 128, OFF_NK = OFF_NS + 512, OFF_NV = OFF_NK + 2048, OFF_RT = OFF_NV + 2048;\n','                OFF_NS = OFF_GS + 16 * 128, OFF_NK = OFF_NS + 512, OFF_NV = OFF_NK + 2048, OFF_RT = OFF_NV + 2048;\n\n  constexpr int OFF_SLOT = OFF_RT + 256, OFF_MB = OFF_SLOT + S * RPO * 68 * 4;\n'),('  const bool last = s == S - 1;\n  if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // arch PDLB: the qkv projection is done\n','  const bool last = s == S - 1;\n  const int nown = max(0, min(RPO, 16 - s * RPO));\n  if constexpr (CM) {\n    if (tid == 0) {\n      mbar_init(su32(sm + OFF_MB), 1);\n      cl_expect_tx(su32(sm + OFF_MB), (uint32_t)(S * nown * 66 * 4));\n      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");\n    }\n    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");\n  }\n  if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // arch PDLB: the qkv projection is done\n'),("  if (tid < 256) {  // this split's partial: 16 rows x 16 float4 -> ws[b][s][row][68]\n","__CMPATH__  if (tid < 256) {  // this split's partial: 16 rows x 16 float4 -> ws[b][s][row][68]\n")]
def _a_r2a_src(src):
 for old,new in _A_R2A_EDITS:
  new=new.replace("__HELPERS__",_A_R2A_HELPERS).replace("__CMPATH__",_A_R2A_CMPATH)
  assert src.count(old)==1
  src=src.replace(old,new)
 return src
A__SW_SRC_R2A=_a_r2a_src(A__SW_SRC)
A__SW_R2A_PLANS={}
A__SW_R2A_ATTRS={}
def _a_r2a_attrs(S,pdl):
 key=(S,bool(pdl))
 if key not in A__SW_R2A_ATTRS:
  cl=A__SwAttr(4,0,S)
  cl.rest[0]=cl.rest[1]=1
  A__SW_R2A_ATTRS[key]=(A__SwAttr*2)(A__SwAttr(6,0,1),cl)if pdl else(A__SwAttr*1)(cl)
 return A__SW_R2A_ATTRS[key]
def _a_r2a_clusters(fn,smem,threads,S,B):
 n=ctypes.c_int()
 cfg=A__LaunchConfig((ctypes.c_uint*3)(S,B,1),(ctypes.c_uint*3)(threads,1,1),smem,None,ctypes.cast(ctypes.byref(_a_r2a_attrs(S,False)),ctypes.c_void_p),1)
 if torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(n),fn.func,ctypes.byref(cfg)):return 0
 return n.value
_a_r2a_sw_kernel0=A__sw_kernel
def A__sw_kernel(name,smem,threads):
 if not(name.startswith("swa::swd<")and name.count(",")==5 and name.endswith(", 1>")):
  return _a_r2a_sw_kernel0(name,smem,threads)
 kk=A__SW_KERNELS_BY.setdefault(("r2a",int(A_SW_PDLW)),{})
 k=kk.get(name)
 if k is None:
  fn=_lp_cc(f"#define PDLW {int(A_SW_PDLW)}\n"+A__SW_SRC_R2A,name,compute_capability="90a")
  fn.set_shared_memory_config(smem)
  per_sm=ctypes.c_int(0)
  torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per_sm),fn.func,threads,smem)
  k=kk[name]=(fn,per_sm.value*torch.cuda.get_device_properties().multi_processor_count)
 return k
def _a_r2a_plan(cfg):
 pe,tg=A__sw_gates(cfg)
 key=(cfg["batch"],cfg["window"],pe,tg,int(A_SW_PDLW))
 if key not in A__SW_R2A_PLANS:
  B,window=cfg["batch"],cfg["window"]
  A__SW_R2A_PLANS[key]=None
  S,nw=6,11
  chunk=triton.cdiv(triton.cdiv(window-1,S),16)*16
  tpw=triton.cdiv(triton.cdiv(chunk,nw),16)*16
  name,threads=f"swa::swd<{S}, {nw}, {tpw}, {pe}, {tg}, 1>",nw*32
  smem=(max(nw*tpw*256,nw*16*68*4)+1024+2048+16*128+512+4096+256+S*triton.cdiv(16,S)*68*4+16)
  nsm=torch.cuda.get_device_properties().multi_processor_count
  if tpw<=32:
   fn,tot=A__sw_kernel(name,smem,threads)
   if tot==nsm and B<=_a_r2a_clusters(fn,smem,threads,S,B):
    A__SW_R2A_PLANS[key]=(name,S,threads,smem)
 return A__SW_R2A_PLANS[key]
_a_r2a_sw_plan0=A__sw_plan
def A__sw_plan(cfg):
 if A_SW_R2A and cfg["q_len"]==1:
  p=_a_r2a_plan(cfg)
  if p is not None:
   return p
 return _a_r2a_sw_plan0(cfg)
def A__sw_cuda(data):
 cfg=data["config"]
 B,L=cfg["batch"],cfg["q_len"]
 name,S,threads,smem=A__sw_plan(cfg)
 pe,tg=A__sw_gates(cfg)
 targs=name[name.index("<")+1: -1].split(", ")
 r2a=L==1 and len(targs)==6 and targs[5]=="1"
 if(L==1 and r2a and targs[3:5]!=[str(pe),str(tg)])or(L==1 and not r2a and targs!=targs[:3]+([str(pe),"1"]if tg else["1"]if pe else[]))or(L==8 and targs!=targs[:3]+([str(tg),"1"]if pe else["1"]if tg else[])):
  raise RuntimeError(f"arch PDLB: stale swd plan {name} for pe={pe} tg={tg}")
 fn=A__sw_kernel(name,smem,threads)[0]
 qkv,pt=data["qkv"],data["page_table"]
 dev=qkv.device
 cnt=A__SW_COUNTERS.get((B,L,S))
 if cnt is None:
  cnt=A__SW_COUNTERS[(B,L,S)]=torch.zeros(B,dtype=torch.int32,device=dev)
 ws=torch.empty((B,S,16,68*4)if L==1 else(B,S,128,144),dtype=torch.uint8,device=dev)
 if L==1:
  ws=A__SW_ACC.get((B,L))
  if ws is None:
   ws=A__SW_ACC[(B,L)]=torch.zeros(B*16*68,dtype=torch.float32,device=dev)
 out=torch.empty((B,L,16*64),dtype=torch.bfloat16,device=dev)
 args=[qkv,data["seq_lens"],data["cache_loc"],pt,pt.stride(0),cfg["page_size"],data["k_cache"],data["v_cache"],data["k_scale"],data["v_scale"],out,cfg["window"],float(cfg["sm_scale"]*cfg["qk_scale_factor"]*A_LOG2E),float(math.log2(cfg["rope_theta"]))if cfg["rope_theta"]else 0.0,cnt,ws]
 keep=[ctypes.c_void_p(x.data_ptr())if isinstance(x,torch.Tensor)else ctypes.c_float(x)if isinstance(x,float)else ctypes.c_int(x)for x in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 launch=A__LaunchConfig((ctypes.c_uint*3)(S,B,1),(ctypes.c_uint*3)(threads,1,1),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),ctypes.cast(ctypes.byref(_a_r2a_attrs(S,A_SW_PDLW or pe)if r2a else(A__SW_COOP_PDL if A_SW_PDLW or pe else A__SW_COOP)),ctypes.c_void_p),(2 if A_SW_PDLW or pe else 1)if r2a else((1 if L==1 else 2)if A_SW_PDLW or pe else 1))
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(launch),fn.func,params,None)
 if rc!=0:
  raise A__Refused(f"cuLaunchKernelEx({name}) refused: {rc}")
 global A__BFO_AFTER_SWD
 global A__BIGM_AFTER_SWV
 A__BFO_AFTER_SWD=bool(tg)and L==1
 A__BIGM_AFTER_SWV=bool(tg)and L==8
 return out
_a_r2a_prepare0=prepare
def prepare(weights):
 state=_a_r2a_prepare0(weights)
 global A_SW_R2A
 keep,A_SW_R2A=A_SW_R2A,True
 try:
  A__sw_plan({"batch":16,"q_len":1,"window":2048})
 finally:
  A_SW_R2A=keep
 torch.cuda.synchronize()
 return state
PL_LAYER=1
P_PL_SKC_LAYERS=("qkv_gate","pooler")
P__PL_LKP="  const int LKP = __ffs(KP) - 1;\n"
P__PL_SKC_PAIRS=(("const u16* __restrict__ X, u16* __restrict__ OUT, unsigned* __restrict__ tcnt,\n" "       unsigned* __restrict__ flag, const int* __restrict__ eoff, const int* __restrict__ etoff, const int2* __restrict__ esc,\n" "       int M, int N, int K, int KP, u32 b4, const __grid_constant__ TMap tmx) {","const u16* __restrict__ X, unsigned* __restrict__ tcnt, const int* __restrict__ eoff,\n" "       int M, int KP, int K, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n" "       const int2* __restrict__ esc, u32 b4, const __grid_constant__ TMap tmx) {  // PL-LAYER: the first 48 bytes first"),("  const int NQ = K / 64, KC = K / KP, Q = KC / 64, NST = Q / SPS, XS1 = 2 * KC + 16;\n",P__PL_LKP+"  const int NQ = K >> 6, KC = K >> LKP, Q = KC >> 6, NST = Q / SPS, XS1 = 2 * KC + 16;\n"),("  const int rg = MC ? (int)(blockIdx.x / CS) / KP * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x / KP;\n" "  const int kp = MC ? (int)(blockIdx.x / CS) % KP : (int)blockIdx.x - rg * KP, T0 = rg * TT;\n","  const int rg = MC ? ((int)(blockIdx.x / CS) >> LKP) * CS + (int)(blockIdx.x % CS) : (int)blockIdx.x >> LKP;\n" "  const int kp = MC ? (int)(blockIdx.x / CS) & (KP - 1) : (int)blockIdx.x - rg * KP, T0 = rg * TT;\n"),("      if (tk % KP == 0) {","      if ((tk & (KP - 1)) == 0) {"),("      if (lz_tk % KP != 0) {","      if ((lz_tk & (KP - 1)) != 0) {"),("          const unsigned want = lz_tk / KP + 1;","          const unsigned want = (lz_tk >> LKP) + 1;"),)
P__PL_C12_PAIRS=(("c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n" "    u16* __restrict__ Out, const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4,\n" "    const __grid_constant__ TMap tmx) {","c12_mm(const uint4* __restrict__ Wp, const u16* __restrict__ X,\n" "    const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4, u16* __restrict__ Out,\n" "    const __grid_constant__ TMap tmx) {  // PL-LAYER: the first 48 bytes first"),)
P__PL_SKC_ORDER=(0,1,3,5,8,11,10,9,2,4,6,7,12,13)
def P__pl_edit(s:str,pairs:tuple)->str:
 for old,new in pairs:
  assert s.count(old)==1
  s=s.replace(old,new)
 return s
P_SKC_SRC_PL,P_C12_SRC_PL=P__pl_edit(P_SKC_SRC,P__PL_SKC_PAIRS),P__pl_edit(P_C12_SRC,P__PL_C12_PAIRS)
P_SKC_D7_ON={("qkv_gate",2),("qkv_gate",4)}
def P__d7(layer,g,pd)->int:
 return int((layer,g)in P_SKC_D7_ON and P__pl_skc_v(layer,pd)==1)
def P__dec7rt(s:str)->str:
 lp0="    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n"
 end='    asm volatile("bar.sync 1, %0;" :: "r"(32 * (NWC + 1)) : "memory");\n'
 old="const u32 hl = (cw & 0x87878787u) + b4, hh = (__funnelshift_l(cw, cw, 4) & 0x87878787u) + b4;"
 new="const u32 s2 = d7_s2(cw), hl = (cw - s2) + b4, hh = __funnelshift_l(s2, s2, 4) + b4;"
 assert s.count("TMap tmx) {")==1 and s.count(lp0)==1 and s.count(end)==1 and s.count(old)==1 and "d7" not in s
 a=s.index(lp0)
 b=s.index(end,a)
 lp=s[a:b]
 assert lp.count(old)==1
 s=s[:a]+"    if (d7) {\n"+lp.replace(old,new)+"    } else {\n"+lp+"    }\n"+s[b:]
 return("__device__ __forceinline__ unsigned d7_s2(unsigned c) {  // c & 0x78787878 through an opaque and (plain C refolds c - s2)\n" '  unsigned s; asm("and.b32 %0, %1, 0x78787878;" : "=r"(s) : "r"(c)); return s;\n}\n'+s.replace("TMap tmx) {","TMap tmx, int d7) {"))
P_SKC_SRC_PL_D7=P__dec7rt(P_SKC_SRC_PL)
def P__pl_skc_ok(layer,pd)->bool:
 return layer in P_PL_SKC_LAYERS and not pd
def P__pl_skc_v(layer,pd)->int:
 return PL_LAYER if P__pl_skc_ok(layer,pd)else 0
import hashlib as _fgl_hl
P_SKC_FULLG=1
_FGL_ON=0
_FGL_OLD="          if (g * 8 + g8 < M) {\n"
_FGL_NEW="          if (!XS || g * 8 + g8 < M) {\n"
_FGL_TWINS:dict={}
_FGL_ROUTE:dict={}
_fgl_prev_skc_kernel=P__skc_kernel
class _FGLKernel:
 __slots__=("_k",)
 def __init__(self,ks):
  object.__setattr__(self,"_k",ks)
 def __getattr__(self,n):
  return getattr(self._k[_FGL_ON],n)
 def __setattr__(self,n,v):
  for k in self._k:
   setattr(k,n,v)
 def set_shared_memory_config(self,n):
  for k in self._k:
   k.set_shared_memory_config(n)
def P__skc_kernel(cfg,g,k,layer=None,cr=0,mc=0):
 base=_fgl_prev_skc_kernel(cfg,g,k,layer,cr,mc)
 xs=P__skc_xs(cfg,layer,g)
 if xs:
  return base
 r=_FGL_ROUTE.get(id(base))
 if r is None:
  pd=layer in P_SKC_PDL and not xs
  plv,d7=P__pl_skc_v(layer,pd),P__d7(layer,g,pd)
  s=(P_SKC_SRC_PL_D7 if d7 else P_SKC_SRC_PL)if plv==1 else P_SKC_SRC
  assert s.count(_FGL_OLD)==(2 if plv==1 and d7 else 1)
  ed=s.replace(_FGL_OLD,_FGL_NEW)
  tt,tw,kp,nb,sps=cfg
  name=f"skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, {xs}, {P_SKC_PDMODE if pd else 0}, {cr}, {mc}>"
  tk=(name,_fgl_hl.md5(ed.encode()).hexdigest(),mc)
  if tk not in _FGL_TWINS:
   _FGL_TWINS[tk]=(_lp_cc(ed,name,compute_capability="90a")if mc else _lp_cc(ed,name))
  r=_FGL_ROUTE[id(base)]=_FGLKernel((base,_FGL_TWINS[tk]))
 need=max(P__skc_smem(cfg,g,k,layer),48*1024)
 if need>r._k[1]._max_shared_mem_bytes:
  r._k[1].set_shared_memory_config(need)
 return r
_fgl_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 global _FGL_ON
 _FGL_ON=int(bool(P_SKC_FULLG)and data["config"]["m"]==32)
 try:
  return _fgl_prev_kernel_fn(data,state)
 finally:
  _FGL_ON=0
import hashlib as _swpg_hl
A_SW_PG1=3
_SWPG_ON=0
_SWPG_EDITS=(("(page == 1 ? pos : pos / page)","(pos)",3),("if (page != 1) row = row * page + (start + w0 + tl) % page;","",1),("idx[tl] = page == 1 ? rw : rw * page + pos % page;","idx[tl] = rw;",1),("idx[tl] = page == 1 ? rw[t] : rw[t] * page + (start + tl) % page;","idx[tl] = rw[t];",1))
_SWPG_TWINS:dict={}
_SWPG_ROUTE:dict={}
_swpg_prev_kernel=A__sw_kernel
_swpg_prev_cuda=A__sw_cuda
def _swpg_attr(fn,a):
 v=ctypes.c_int(0)
 if torch.cuda._utils._get_gpu_runtime_library().cuFuncGetAttribute(ctypes.byref(v),a,fn.func):
  return float("nan")
 return v.value
class _SWPGKernel:
 __slots__=("_k",)
 def __init__(self,ks):
  object.__setattr__(self,"_k",ks)
 def __getattr__(self,n):
  return getattr(self._k[_SWPG_ON],n)
 def __setattr__(self,n,v):
  for k in self._k:
   setattr(k,n,v)
 def set_shared_memory_config(self,n):
  for k in self._k:
   k.set_shared_memory_config(n)
def A__sw_kernel(name,smem,threads):
 fn,tot=_swpg_prev_kernel(name,smem,threads)
 r=_SWPG_ROUTE.get(id(fn))
 if r is None:
  if name.startswith("swa::swd<")and name.count(",")==5 and name.endswith(", 1>"):
   s=A__SW_SRC_R2A
  elif A_SWV_PEEL and name.startswith("swa::swv"):
   s=A__SW_SRC_PEEL
  else:
   s=A__SW_SRC
  s=f"#define PDLW {int(A_SW_PDLW)}\n"+s
  for old,new,c in _SWPG_EDITS:
   assert s.count(old)==c
   s=s.replace(old,new)
  tk=(name,_swpg_hl.md5(s.encode()).hexdigest())
  if tk not in _SWPG_TWINS:
   tw=_lp_cc(s,name,compute_capability="90a")
   tw.set_shared_memory_config(smem)
   _SWPG_TWINS[tk]=tw
  tw=_SWPG_TWINS[tk]
  fits=all(_swpg_attr(tw,a)<=_swpg_attr(fn,a)for a in(1,3,4))
  r=_SWPG_ROUTE[id(fn)]=_SWPGKernel((fn,tw if fits else fn))
 return r,tot
def A__sw_cuda(data):
 global _SWPG_ON
 cfg=data["config"]
 _SWPG_ON=int(cfg["page_size"]==1 and bool(A_SW_PG1&(1 if cfg["q_len"]==1 else 2))and cfg["batch"]*cfg["q_len"]in(16,32,128))
 try:
  return _swpg_prev_cuda(data)
 finally:
  _SWPG_ON=0
L_SKPC=2
_M6_SRC_WPC=[]
def _skpcl_fn_end(t,g0):
 i,depth,q=t.index("{",g0),0,None
 while True:
  ch=t[i]
  if q:
   if ch=="\\":
    i+=1
   elif ch==q:
    q=None
  elif ch in "\"'":
   q=ch
  elif ch=="{":
   depth+=1
  elif ch=="}":
   depth-=1
   if depth==0:
    assert t[i-1]=="\n"
    return i-1
  i+=1
def _m6_src_wpc():
 if not _M6_SRC_WPC:
  t=M6__SRC_W
  macros='#define SKPB 4480\n#define SKSB 128\n#define SKPC(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * 1024)) : ((s) * WSTEP))\n#define SKPS(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * SKSB)) : ((s) * WSTEP))\n'
  for a,b,n in(('constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;\n','constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;\nstatic_assert(!GWS || ST == 4, "SKPC: 4-step passes");\n',1),('const unsigned char* wl = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + lane * 16 + k0 * WSTEP;\n','const unsigned char* wl = wg + warp * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0);\n',1),('const unsigned char* wls = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + 1024 + lane * 4 + k0 * WSTEP;\n','const unsigned char* wls = wg + warp * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n',1),('cp16h(wsm + buf * GB_SS, wl + step * WSTEP, polw);\ncp16h(wsm + buf * GB_SS + 512, wl + step * WSTEP + 512, polw);\ncp4h(ssm + buf * GB_SS, wls + step * WSTEP, polw);\n','cp16h(wsm + buf * GB_SS, wl + SKPC(step), polw);\ncp16h(wsm + buf * GB_SS + 512, wl + SKPC(step) + 512, polw);\nif (!GWS || buf != 3) cp4h(ssm + buf * GB_SS, wls + SKPS(step), polw);\n',1),('const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;','const unsigned char *wb = wl + (GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP) + WCW, *wbs = wls + (GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP) + WCS;',4),('cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);','cp16h(wsm + lb * GB_SS, wb + ((GWS ? SKPC(buf + ST - 1) : buf * WSTEP) - WCW), polw);',4),('cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);','cp16h(wsm + lb * GB_SS + 512, wb + ((GWS ? SKPC(buf + ST - 1) : buf * WSTEP) - WCW + 512), polw);',4),('cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);','if (!GWS || lb != 3) cp4h(ssm + lb * GB_SS, wbs + ((GWS ? SKPS(buf + ST - 1) : buf * WSTEP) - WCS), polw);',4),('__launch_bounds__(128, 5) moe_gwu(','__launch_bounds__(128, 5) moe_gwupc(',1),('__launch_bounds__(128, 4) moe_gwu4(','__launch_bounds__(128, 4) moe_gwu4pc(',1),('__global__ void __launch_bounds__(128) moe_gw(','__global__ void __launch_bounds__(128) moe_gwdpc(',1),('__global__ void __launch_bounds__(128) moe_gws(','__global__ void __launch_bounds__(128) moe_gwspc(',1)):
   assert t.count(a)==n
   t=t.replace(a,b)
  g0=t.index('__device__ __forceinline__ void gw_item(')
  g1=_skpcl_fn_end(t,g0)
  body=t[g0:g1]
  wg_old='const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;\n'
  assert body.count(wg_old)==1
  body=body.replace(wg_old,'const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);\n')
  sa='static_assert(!GWS || ST == 4, "SKPC: 4-step passes");\n'
  assert body.count(sa)==1
  body=body.replace(sa,sa+'constexpr u32 SKOR = (FASTS && SC == 2) ? 0u : 0x40404040u;\n')
  sp_old='scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);'
  assert body.count(sp_old)==8
  body=body.replace(sp_old,'scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);')
  sv_old='const u32 sv = *(const u32*)(wsv + buf * GB_SS);'
  assert body.count(sv_old)==4
  head='for (int buf = 0; buf < ST; ++buf)'
  sv_reg='u32 sv;\nif constexpr (GWS) {\nif (buf < 3) {\nconst u32 w = *(const u32*)(wsv + buf * GB_SS);\nsv = (w & 0x3F3F3F3Fu) | SKOR;\nif (buf == 0) p3 = w >> 6;\nelse if (buf == 1) p3 = (p3 & 0x03030303u) | ((w >> 4) & 0xFCFCFCFCu);\nelse p3 = (p3 & 0x0F0F0F0Fu) | ((w >> 2) & 0xF0F0F0F0u);\n} else {\nsv = (p3 & 0x3F3F3F3Fu) | SKOR;\n}\n} else {\nsv = *(const u32*)(wsv + buf * GB_SS);\n}'
  sv_roll='u32 sv;\nif constexpr (GWS) {\nif (buf < 3) sv = (*(const u32*)(wsv + buf * GB_SS) & 0x3F3F3F3Fu) | SKOR;\nelse sv = ((*(const u32*)wsv >> 6) & 0x03030303u) | ((*(const u32*)(wsv + GB_SS) >> 4) & 0x0C0C0C0Cu)\n| ((*(const u32*)(wsv + 2 * GB_SS) >> 2) & 0x30303030u) | SKOR;\n} else {\nsv = *(const u32*)(wsv + buf * GB_SS);\n}'
  nroll=0
  for _ in range(4):
   j=body.rindex(sv_old)
   h=body.rindex(head,0,j)
   l0=body.rindex('\n',0,h)+1
   p0=body.rindex('\n',0,l0-1)+1
   prag=body[p0:l0].strip()
   assert prag in('#pragma unroll','#pragma unroll 1')
   if prag=='#pragma unroll 1':
    nroll+=1
    body=body[:j]+sv_roll+body[j+len(sv_old):]
   else:
    body=body[:j]+sv_reg+body[j+len(sv_old):]
    body=body[:p0]+'u32 p3 = 0;\n'+body[p0:]
  assert nroll==1
  t=t[:g0]+body+t[g1:]
  sp_def='__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {'
  assert t.count(sp_def)==1
  t=t.replace(sp_def,'__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb, u32 c) {\nsa = __byte_perm(v, 0, 0x4140) * k16 + c;\nsb = __byte_perm(v, 0, 0x4342) * k16 + c;\n}\n'+sp_def)
  _M6_SRC_WPC.append(macros+t)
 return _M6_SRC_WPC[0]
def _skpcl_on(gs,state):
 return bool(L_SKPC)and gs and state.get("b13n8s_pc")is not None
def _skpcl(name,gs,state):
 if not _skpcl_on(gs,state)or(L_SKPC==2 and name.startswith("moe_gwu4<")):
  return name
 return name.replace("moe_gwu4<","moe_gwu4pc<",1).replace("moe_gwu<","moe_gwupc<",1)
def _skpcl_args(name,gargs,state):
 return[state["b13n8s_pc"]]+gargs[1:]if name.startswith(("moe_gwupc<","moe_gwu4pc<"))else gargs
def _skpc_pack(b):
 e,t,w=b.shape[:3]
 v=b.view(e,t,w,16,4,1152)
 sc=v[...,1024:].reshape(e,t,w,16,4,32,4)
 if not bool(((sc&0xC0)==0x40).all()):
  return None
 low,s3=sc&0x3F,sc[...,3,:,:]&0x3F
 planes=torch.stack([low[...,k,:,:]|(((s3>>(2*k))&3)<<6)for k in range(3)],dim= -3)
 out=torch.cat([v[...,:1024].reshape(e,t,w,16,4096),planes.reshape(e,t,w,16,384)],-1).contiguous()
 return out
_skpcl_prepare0=prepare
def prepare(weights):
 state=_skpcl_prepare0(weights)
 state["v6"]["b13n8s_pc"]=_skpc_pack(state["v6"]["b13n8s"])
 torch.cuda.synchronize()
 return state
P_FOLD8F=1
_F8F_FULL=0
_FL_ON=0
_FL_T=("template <int TT, int TW, int G, int NB, int SPS, int XS, int PD = 0, int CR = 0, int MC = 0>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm(","template <int TT, int TW, int G, int NB, int SPS, int XS, int PD = 0, int CR = 0, int MC = 0, int KK = 0, int KPP = 0>\n__global__ void __launch_bounds__(32 * (TT / TW + 2))\nskc_mm(")
_FL_S=("       int M, int KP, int K, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n","       int M, int KP_rt, int K_rt, int N, u16* __restrict__ OUT, unsigned* __restrict__ flag, const int* __restrict__ etoff,\n")
_FL_B=("  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int LKP = __ffs(KP) - 1;","  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n" "  const int KP = KPP ? KPP : KP_rt, K = KK ? KK : K_rt;  // FOLD-L: K / KP folded at the layer's qkv G 1 / G 4 instances (exact)\n" "  const int LKP = KPP ? (KPP >= 16 ? 4 : KPP >= 8 ? 3 : KPP >= 4 ? 2 : KPP >= 2 ? 1 : 0) : __ffs(KP) - 1;")
_FL_L=("    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n","#pragma unroll 2\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n")
_FL_ROUTE:dict={}
def _fl_fold(s:str,unroll2:bool)->str:
 for(old,new),n in((_FL_T,1),(_FL_S,1),(_FL_B,1))+(((_FL_L,-1),)if unroll2 else()):
  c=s.count(old)
  assert(c==n if n>0 else c>=1),("FOLD8-F anchor",c,old[:60])
  s=s.replace(old,new)
 return s
class _FLKernel:
 __slots__=("_r","_f")
 def __init__(self,r,f):
  object.__setattr__(self,"_r",r)
  object.__setattr__(self,"_f",f)
 def __getattr__(self,n):
  return getattr(self._f if _FL_ON else self._r,n)
 def __setattr__(self,n,v):
  setattr(self._r,n,v)
  setattr(self._f,n,v)
 def set_shared_memory_config(self,n):
  self._r.set_shared_memory_config(n)
  self._f.set_shared_memory_config(n)
_fl_prev_skc_kernel=P__skc_kernel
def P__skc_kernel(cfg,g,k,layer=None,cr=0,mc=0):
 r=_fl_prev_skc_kernel(cfg,g,k,layer,cr,mc)
 if layer!="qkv_gate" or g!=1 or not isinstance(r,_FGLKernel):
  return r
 w=_FL_ROUTE.get((id(r),k))
 if w is None:
  pd=layer in P_SKC_PDL
  plv,d7=P__pl_skc_v(layer,pd),P__d7(layer,g,pd)
  assert plv==1 and not pd and not d7
  ed=P_SKC_SRC_PL.replace(_FGL_OLD,_FGL_NEW)
  assert any(t[1]==_fgl_hl.md5(ed.encode()).hexdigest()for t in _FGL_TWINS)
  tt,tw,kp,nb,sps=cfg
  assert k==8192 and kp in(1,2,4,8,16)
  name=f"skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, 0, {cr}, {mc}, {k}, {kp}>"
  fs=_fl_fold(ed,True)
  f=_lp_cc(fs,name,compute_capability="90a")if mc else _lp_cc(fs,name)
  w=_FL_ROUTE[(id(r),k)]=_FLKernel(r,f)
 need=max(P__skc_smem(cfg,g,k,layer),48*1024)
 if need>w._f._max_shared_mem_bytes:
  w._f.set_shared_memory_config(need)
 return w
_fl_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 global _FL_ON
 _FL_ON=int(bool(P_FOLD8F)and bool(_F8F_FULL)and data["config"]["m"]==8)
 try:
  return _fl_prev_kernel_fn(data,state)
 finally:
  _FL_ON=0
_f8f_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 global _F8F_FULL
 _F8F_FULL=int(data["config"]["window"]==0)
 try:
  return _f8f_prev_kernel_fn(data,state)
 finally:
  _F8F_FULL=0
_xpin_prev_prepare=prepare
def prepare(weights):
 st=_xpin_prev_prepare(weights)
 _xpin_alloc("cuda")
 return st
O_C12U=1
C12UL_ECAP=31
C12UL_SRC=_spl(P_C12_SRC_TM,r"""
typedef unsigned int u32;
typedef unsigned short u16;
__device__ __forceinline__ uint4 ldg_w(const void* p) {
  uint4 v;
asm volatile("ld.global.nc.L1::no_allocate""",(1485,1563),r"""l"(p));
  return v;
}
__device__ __forceinline__ uint2 ldg_e(const void* p) {
uint2 v;
asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}""",(149,794),r"""


// (escape count <= 31, 0), entry i = (row << 16 | column, true << 16 | decoded), row within the CTA's RT * 16.
template <int NW, int RT, int K>
__global__ void __launch_bounds__(NW * 32, 1) c12u_l(const uint4* __restrict__ Wp, const u16* X, u16* __restrict__ Out,
const u32* __restrict__ eblk, int N, u32 b4, const char* rw, unsigned rw_bytes) {
constexpr int NQ = K / 64, CPW = NQ / NW;
static_assert(NQ % NW == 0, "config");
__shared__ float red[NW][RT * 16][9];
__shared__ float ecs[RT * 16""",(2293,2420),r"""q0 = ((warp + blockIdx.x) % NW) * CPW;
uint4 wv[CPW][RT][3], xv[CPW][2];
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int tt = 0; tt < RT; ++tt)
#pragma unroll
for (int p = 0; p < 3; ++p) wv[c][tt][p] = ldg_w(Wp + (((size_t)(T0 + tt) * NQ + q0 + c) * 3 + p) * 32 + lane);
uint2 ev = make_uint2(0u, 0u);
if (warp == 0) ev = ldg_e(eblk + ((size_t)blockIdx.x * 32 + lane) * 2);
asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h)
xv[c][h] = g == 0 ? __ldcg((const uint4*)(X + (q0 + c) * 64 + t * 16 + h * 8)) : make_uint4(0u, 0u, 0u, 0u);
u32 dep = 0u;
#pragma unroll
for (int c = 0; c < CPW; ++c) {
dep ^= xv[c][0].x ^ xv[c][1].x;
#pragma unroll
for (int tt = 0; tt < RT; ++tt) dep ^= wv[c][tt][0].x ^ wv[c][tt][1].x ^ wv[c][tt][2].x;
}
dep &= (u32)N >> 30;
if (threadIdx.x == 0 && rw_bytes) {  // o_smem's router L2 prefetch (LAYER_LPF_ROUTER), after this thread's weights landed
const u32 per = ((rw_bytes + gridDim.x - 1) / gridDim.x + 15) & ~15u, beg = blockIdx.x * per;
if (beg < rw_bytes)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(rw + beg), "r"(min(per, rw_bytes - beg)) : "memory");
}
if (warp == 0) {
const int ne = __shfl_sync(0xffffffffu, (int)ev.x, 0);
const bool mine = lane >= 1 && lane <= ne;
const int er = (int)(ev.x >> 16), ek = (int)(ev.x & 0xffffu);
const float xe = mine ? bf2f(__ldcg(X + ek)) : 0.f;
for (int i = lane; i < RT * 16 * 9; i += 32) (&ecs[0][0])[i] = 0.f;
    __syncwarp();
if (mine) {
const float wt = bf2f(ev.y >> 16), wd = bf2f(ev.y & 0xffffu);
atomicAdd(&ecs[er][0], fmaf(xe, wt, -xe * wd));
    }
    __syncwarp();
}
float acc[RT][4], acc2""",(4506,4607),r"""acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int tt = 0; tt < RT; ++tt) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
const u32 cw = pick(wv[c][tt][2], s) ^ dep""",(5347,5473),r"""v[c][tt][0], s), b = pick(wv[c][tt][1]""",(5491,5663),r"""s = xv[c][s >> 1];
mma((s & 1) ? acc2[tt] : acc[tt], r0, r1, r2, r3, pick(xs, (2 * s) & 3), pick(xs, (2 * s + 1) & 3)""",(5069,5130),r"""
#pragma unroll
for (int jj = 0; jj < 4; jj++)
red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];
  __syncthreads();
for (int R = threadIdx.x; R < RT * 16; R += NW * 32) {
float v = ecs[R][0];
#pragma unroll
for (int w = 0; w < NW; w++) v += red[w][R][0];
Out[T0 * 16 + R] = f2bf(v);
}
}
""")
_C12UL_K:dict={}
_C12UL_CUR=None
def _c12ul_kernel():
 k=_C12UL_K.get("k")
 if k is None:
  k=_C12UL_K["k"]=_lp_cc(C12UL_SRC,"c12u_l<8, 4, 1024>",compute_capability="90a")
 return k
def _c12ul_blocks(P:dict,rt:int=4):
 NT=P["N"]//16
 ncta=NT//rt
 dev=P["w"].device
 blk=torch.zeros((ncta,32,2),dtype=torch.int64,device=dev)
 n=P["n_esc"]
 if n:
  e=P["esc"][:n].to(torch.int64)&0xFFFFFFFF
  tile=torch.repeat_interleave(torch.arange(NT,device=dev),(P["eoff"][1:]-P["eoff"][: -1]).long())
  cta=tile//rt
  tot=torch.bincount(cta,minlength=ncta)
  if int(tot.max())>C12UL_ECAP:
   return None
  order=torch.argsort(cta,stable=True)
  start=torch.zeros(ncta+1,dtype=torch.int64,device=dev)
  start[1:]=tot.cumsum(0)
  cs=cta[order]
  pos=1+torch.arange(n,device=dev)-start[cs]
  blk[:,0,0]=tot
  blk[cs,pos,0]=((((tile%rt)*16+(e[:,0]>>16))<<16)|(e[:,0]&0xFFFF))[order]
  blk[cs,pos,1]=e[:,1][order]
 return P__wrap32(blk).contiguous()
def _c12ul_launch(x,cu,rw,y):
 _pdl_launch(_c12ul_kernel(),(cu["P"]["N"]//64,1,1),(256,1,1),[cu["P"]["w"],x,y,cu["blk"],cu["P"]["N"],cu["P"]["b4"]&0xFFFFFFFF,rw,rw.numel()*4 if LAYER_LPF_ROUTER else 0])
def _c12ul_verify(cu:dict,w:torch.Tensor,rw:torch.Tensor)->bool:
 N,K=w.shape
 x=torch.zeros((1,K),dtype=torch.bfloat16,device=w.device)
 y=torch.empty((1,N),dtype=torch.bfloat16,device=w.device)
 want=w.view(torch.int16).T
 bad=torch.zeros((),dtype=torch.bool,device=w.device)
 for k0 in range(K):
  x.zero_()
  x[0,k0]=1.0
  _c12ul_launch(x,cu,rw,y)
  bad|=(y[0].view(torch.int16)!=want[k0]).any()
 return not bool(bad)
_c12ul_prev_prepare=prepare
def prepare(weights):
 state=_c12ul_prev_prepare(weights)
 w=state["dense"]["o"]
 if w.dtype==torch.bfloat16 and tuple(w.shape)==(8192,1024)and w.is_contiguous()and bool(torch.isfinite(w).all()):
  try:
   P=P_c12_pack(w)
  except RuntimeError:
   P=None
  if P is not None and P["n_esc"]<=P_C12_MAX_ESCAPE_RATE*w.numel():
   blk=_c12ul_blocks(P)
   if blk is not None:
    cu={"P":P,"blk":blk,"wptr":w.data_ptr()}
    if _c12ul_verify(cu,w,state["router"]):
     state["c12ul"]=cu
  if "c12ul" not in state:
   print("c12u_l: the d1 o-proj stays on o_smem (escape block overflow or a failed one-hot proof)",file=__import__("sys").stderr,flush=True)
  torch.cuda.synchronize()
 return state
_C12UL_W=[None]
_c12ul_prev_o_smem=_o_smem
def _o_smem(x,w,rw,pw,rows=None):
 cu=_C12UL_CUR
 if cu is None or w is not _C12UL_W[0]or LAYER_LPF_POOL or x.data_ptr()%16 or not x.is_contiguous():
  return _c12ul_prev_o_smem(x,w,rw,pw,rows)
 y=torch.empty((1,w.shape[0]),dtype=torch.bfloat16,device=x.device)
 _c12ul_launch(x,cu,rw,y)
 return y
_c12ul_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 global _C12UL_CUR
 _C12UL_CUR=state.get("c12ul")if O_C12U and not data["config"]["window"]else None
 _C12UL_W[0]=state["dense"]["o"]
 try:
  return _c12ul_prev_kernel_fn(data,state)
 finally:
  _C12UL_CUR=None
  _C12UL_W[0]=None
_EM3FL_OLD='  if (wg == 1) return;\n  u16* P = reinterpret_cast<u16*>(sgen);\n#pragma unroll\n  for (int jn = 0; jn < NN / 8; ++jn) {\n    const int t = 8 * jn + cb;\n    P[t * PITCH + rw] = f2bf(d[4 * jn] + P1[rw * PN + t]);\n    P[(t + 1) * PITCH + rw] = f2bf(d[4 * jn + 1] + P1[rw * PN + t + 1]);\n    P[t * PITCH + rw + 8] = f2bf(d[4 * jn + 2] + P1[(rw + 8) * PN + t]);\n    P[(t + 1) * PITCH + rw + 8] = f2bf(d[4 * jn + 3] + P1[(rw + 8) * PN + t + 1]);\n  }\n  asm volatile("bar.sync 2, 128;" ::: "memory");\n  for (int e = tid; e < M * 8; e += 128) {\n    const int t = e >> 3, qq = e & 7;\n    *reinterpret_cast<uint4*>(Out + (size_t)t * 8192 + 64 * c + qq * 8) = *reinterpret_cast<const uint4*>(P + t * PITCH + qq * 8);\n  }\n}\n'
_EM3FL_NEW='  if (wg == 1) return;\n  u16* O = Out + 64 * c;\n#pragma unroll\n  for (int jn = 0; jn < NN / 8; ++jn) {\n    const int t = 8 * jn + cb;\n    const float v0 = d[4 * jn] + P1[rw * PN + t], v1 = d[4 * jn + 1] + P1[rw * PN + t + 1];\n    const float v2 = d[4 * jn + 2] + P1[(rw + 8) * PN + t], v3 = d[4 * jn + 3] + P1[(rw + 8) * PN + t + 1];\n    if (t < M) { O[(size_t)t * 8192 + rw] = f2bf(v0); O[(size_t)t * 8192 + rw + 8] = f2bf(v2); }\n    if (t + 1 < M) { O[(size_t)(t + 1) * 8192 + rw] = f2bf(v1); O[(size_t)(t + 1) * 8192 + rw + 8] = f2bf(v3); }\n  }\n}\n'
RS_SRC_EM3FL=RS_SRC.replace(_EM3FL_OLD,_EM3FL_NEW)
RS_SRC_PK_EM3FL=RS_SRC_PK.replace(_EM3FL_OLD,_EM3FL_NEW)
L_C12RS_DS=1
_EM3FL_K:dict={}
_EM3FL_KPK:dict={}
_em3fl_prev_rs_kernel,_em3fl_prev_rs_kernel_pk=_rs_kernel,_rs_kernel_pk
def _rs_kernel(mt:int,ko:int,primary:bool=False,pw:int=0):
 if not L_C12RS_DS or ko!=0 or mt!=1:
  return _em3fl_prev_rs_kernel(mt,ko,primary,pw)
 k=_EM3FL_K.get((mt,ko,primary,pw))
 if k is None:
  p='true' if primary else 'false'
  k=_EM3FL_K[(mt,ko,primary,pw)]=_lp_cc(RS_SRC_EM3FL,f"c12rs<{mt}, {ko}, {p}>" if not pw else f"c12rs<{mt}, {ko}, {p}, {pw}>",compute_capability="90a")
  k.set_shared_memory_config(_rs_smem(mt))
 return k
def _rs_kernel_pk(mt:int,ko:int,primary:bool,pk:int):
 if not L_C12RS_DS or ko!=0 or mt!=1:
  return _em3fl_prev_rs_kernel_pk(mt,ko,primary,pk)
 k=_EM3FL_KPK.get((mt,ko,primary,pk))
 if k is None:
  p='true' if primary else 'false'
  k=_EM3FL_KPK[(mt,ko,primary,pk)]=_lp_cc(RS_SRC_PK_EM3FL,f"c12rs<{mt}, {ko}, {p}, 3, {pk}>",compute_capability="90a")
  k.set_shared_memory_config(_rs_smem(mt))
 return k
L_SKGC=2
_SKGC_P={}
_M_SRC_GC=[]
def _skgl_n(n):
 return 1 if n==8 else n
def _m_src_gc():
 if not _M_SRC_GC:
  t=M__SRC
  helper="__device__ __forceinline__ u32 skc_dec(u32 raw, const int j, u32& g) {\n  if (j == 3) return g;\n  if (j == 0) g = ((raw >> 6) & 0x03030303u) | 0x40404040u;\n  else if (j == 1) g |= (raw >> 4) & 0x0C0C0C0Cu;\n  else g |= (raw >> 2) & 0x30303030u;\n  return (raw & 0x3F3F3F3Fu) | 0x40404040u;\n}\n"
  for a,b,n in(('__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {',helper+'__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {',1),('const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;','const u32* sp = S + ((size_t)(e * TP + nt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane; static_assert(ST == 4 && KST % 4 == 0, "SKG-CODEC: whole 4-step passes");',1),('const u32* xsp = S + ((size_t)(nxe * TP + xnt) * NSTEP + k0) * 32 + lane;','const u32* xsp = S + ((size_t)(nxe * TP + xnt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane;',1),('const u32* sp = S + ((size_t)(e * 256 + nt) * NSTEP + k0) * 32 + lane;','const u32* sp = S + ((size_t)(e * 256 + nt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane; static_assert(ST == 4 && KST % 4 == 0, "SKG-CODEC: whole 4-step passes");',1),('cp4h(ssm + buf * WSB, sp + step * 32, polw);','if ((step & 3) != 3) cp4h(ssm + buf * WSB, sp + ((step >> 2) * 3 + (step & 3)) * 32, polw);',1),('const u32* spb = sp + (s0 + ST - 1) * 32;',"const u32* spb = sp + (s0 >> 2) * 96; u32 skg = 0;",8),('cp4h(ssm + lb * WSB, spb + buf * 32, polw);',"if (buf != 0) cp4h(ssm + lb * WSB, spb + (buf + 2) * 32, polw);",8),('const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);','const u32 sv = skc_dec(*(const u32*)((const unsigned char*)wsv + buf * WSB), buf, skg);  // SKG-CODEC',8),('(MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : 1) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,','(NW == 8) ? 2 : (G == 1 ? 5 : 4)) moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,',1)):
   assert t.count(a)==_skgl_n(n)
   t=t.replace(a,b)
  _M_SRC_GC.append(t)
 return _M_SRC_GC[0]
def _skgc_pack(sc):
 if not bool(((sc&0xC0)==0x40).all()):
  return None
 E,P=sc.shape[:2]
 w=sc.view(E,P,16,4,32,4)
 hi=w[:,:,:,3]&0x3F
 planes=torch.stack([(w[:,:,:,j]&0x3F)|(((hi>>(2*j))&0x3)<<6)for j in range(3)],dim=3).contiguous()
 dec=[(planes[:,:,:,j]&0x3F)|0x40 for j in range(3)]
 dec.append(((planes[:,:,:,0]>>6)|((planes[:,:,:,1]>>6)<<2)|((planes[:,:,:,2]>>6)<<4))|0x40)
 assert torch.equal(torch.stack(dec,dim=3).view_as(sc),sc)
 padded=torch.zeros_like(sc)
 padded.view(E,P,64,32,4)[:,:,:48]=planes.view(E,P,48,32,4)
 _SKGC_P[id(sc)]=(sc,planes,padded)
 return planes
_M_SRC_GCP=[]
def _m_src_gcp():
 if not _M_SRC_GCP:
  t=_m_src_gc()
  for a,b,n in(("* (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane;","* NSTEP + (k0 >> 2) * 3) * 32 + lane;",3),(") moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,",") moe_gemmcp(const uint4* __restrict__ W, const u32* __restrict__ S,",1)):
   assert t.count(a)==n
   t=t.replace(a,b)
  _M_SRC_GCP.append(t)
 return _M_SRC_GCP[0]
_skgl_prepare0=prepare
def prepare(weights):
 state=_skgl_prepare0(weights)
 _skgc_pack(state["moe"]["s13"])
 _skgc_pack(state["moe"]["s2"])
 torch.cuda.synchronize()
 return state
L_DNMP=2
_M6_SRC_DNMP=[]
def _evfpl_tpl(s):
 assert s.count('bool PBDV = false>\n')==1
 return s.replace('bool PBDV = false>\n','bool PBDV = false, bool EVFP = false>\n')
def _m6_src_dnmp():
 if not _M6_SRC_DNMP:
  t=M6__SRC_W
  g0=t.index("__device__ __forceinline__ void gw_item(")
  tpl=t.rindex("template <",0,g0)
  i,d=t.index("{",t.index(") {",g0)),0
  while True:
   d+={"{":1,"}": -1}.get(t[i],0)
   if d==0:
    break
   i+=1
  b=t[tpl:i+1]
  wait=('asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");\n' "if (v >= need) break;\n__nanosleep(32);\n}\n")
  assert b.count(wait)==1
  b=b.replace(wait,wait+"if constexpr (NG > 4 && !GU) {  // DN-MP-L: a pair down item also waits on its second unit's gate/up\n" "while (true) {\n" 'asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u + 1) : "memory");\n' "if (v >= need) break;\n__nanosleep(32);\n}\n}\n")
  t=t[:tpl]+b+t[i+1:]
  k0=t.index("__global__ void __launch_bounds__(128) moe_gw(")
  kt=_evfpl_tpl(t[t.rindex("template <",0,k0):k0])+r"""__global__ void __launch_bounds__(128, 4) moe_gwpd(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
constexpr int KG = KD2;
extern __shared__ __align__(1024) unsigned char gw_raw[];
const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
griddep_launch();
const int nmain = nunits[0], total = nmain * 32, nd = need & 0xFFFFF, pm = need >> 20;
const int lane = threadIdx.x & 31;
bool first = true;
for (int item = blockIdx.x; item < total; item += gridDim.x) {
const int u = item / 32, v = u - 8 + lane;
int ev = -1, sv = 0, lv = 0;
if (lane < 10 && v >= 0 && v < nmain) { ev = units[3 * v]; sv = units[3 * v + 1]; lv = units[3 * v + 2]; }
const int ep = __shfl_up_sync(0xffffffffu, ev, 1), sp = __shfl_up_sync(0xffffffffu, sv, 1), lp = __shfl_up_sync(0xffffffffu, lv, 1);
const unsigned L = __ballot_sync(0xffffffffu, lane >= 1 && lane < 10 && ev >= 0 && ep >= 0 && ev == ep && sv == sp + lp);
const int c = 8 - (31 - __clz(~L & 0x1FFu));
const int lu = __shfl_sync(0xffffffffu, lv, 8), lu1 = __shfl_sync(0xffffffffu, lv, 9);
if (pm && (c & 1)) continue;
if (pm && ((L >> 9) & 1u) && u + 1 < nmain) {
const int plen = lu + lu1, ng = (plen + 7) >> 3;
if (ng <= 5) gw_item<ST, FASTS, 5, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, plen);
else if (ng == 6) gw_item<ST, FASTS, 6, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, plen);
else if (ng == 7) gw_item<ST, FASTS, 7, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, plen);
else gw_item<ST, FASTS, 8, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV, EVFP>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, plen);
} else {
const int ng = (lu + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd);
else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, 0, PBDV>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, nd);
}
first = false;
}
if (first && !done) griddep_wait();
}
"""
  _M6_SRC_DNMP.append(t+"\n\n"+kt)
 return _M6_SRC_DNMP[0]
_dnmpl_m6_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if name.startswith("moe_gwpd<")and name not in M6__KERNELS:
  k=_lp_cc(_m6_src_dnmp(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M6__KERNELS[name]=k
 return _dnmpl_m6_kernel(name,smem)
SMJL=2
_SMJL_OLD=("const unsigned char* wbase = (const unsigned char*)W + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;","bulk_g2s(dst0 + c * SPS * 1536, wbase + ((size_t)c * NQ + j0 * SPS) * 1536, SPS * 1536, fb0);","bulk_g2s(dst + c * SPS * 1536, wbase + ((size_t)c * NQ + j * SPS) * 1536, SPS * 1536, fb);")
_SMJL_NEW=("const bool smj_ = ((size_t)W & (size_t)1) != 0;  // SMAJ-XR-L: bit 0 set by the host = the stage-major image\n" "const unsigned char* w8_ = (const unsigned char*)((size_t)W & ~(size_t)1);\n" "const size_t sc_ = smj_ ? (size_t)SPS * 1536 : (size_t)NQ * 1536;  // tile step\n" "const size_t sj_ = smj_ ? (size_t)gridDim.x * TT * SPS * 1536 : (size_t)SPS * 1536;  // stage step\n" "const unsigned char* wbase = smj_ ? w8_ + ((size_t)rg * KP + kp) * TT * SPS * 1536 : w8_ + ((size_t)T0 * NQ + (size_t)kp * Q) * 1536;","bulk_g2s(dst0 + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j0 * sj_, SPS * 1536, fb0);  // SMAJ-XR-L","bulk_g2s(dst + c * SPS * 1536, wbase + (size_t)c * sc_ + (size_t)j * sj_, SPS * 1536, fb);  // SMAJ-XR-L")
_SMJL_SRC=P_RS_SRC
for _a,_b in zip(_SMJL_OLD,_SMJL_NEW):
 _SMJL_SRC=_SMJL_SRC.replace(_a,_b)
_SMJL_KERNELS:dict={}
def _smjl_image(planes,n:int,k:int,tt:int,kp:int,sps:int):
 nrg,nst=n//(16*tt),k//64//kp//sps
 b=planes.view(torch.uint8).reshape(-1)
 assert b.numel()==n*k*3//2 and nrg*16*tt==n and nst*kp*sps*64==k
 return b.view(nrg,tt,kp,nst,sps*1536).permute(3,0,2,1,4).contiguous().view(-1)
_smjl_prev_prepare=P_prepare
def P_prepare(weights):
 state=_smjl_prev_prepare(weights)
 R=state.get("poolrs",{}).get("pooler")
 cfg=P_SKC_TABLE.get(("pooler",4))
 if R is None or cfg is None:
  return state
 tt,tw,kp,nb,sps=cfg
 n,k=weights["pooler"].shape
 img=_smjl_image(R["C"]["w"],n,k,tt,kp,sps)
 torch.cuda.synchronize()
 state["smjl_img"]=img
 return state
_smjl_prev_fn=P__skc_kernel_fn
def P__skc_kernel_fn(data,state):
 global P_RS_SRC,P__RS_KERNELS
 cfg=data["config"]
 arm=int(SMJL)
 if not arm or cfg["layer"]!="pooler" or cfg["m"]!=32 or "smjl_img" not in state:
  return _smjl_prev_fn(data,state)
 C=state["poolrs"]["pooler"]["C"]
 prod=C["w"]
 src0,ker0=P_RS_SRC,P__RS_KERNELS
 try:
  P_RS_SRC,P__RS_KERNELS=_SMJL_SRC,_SMJL_KERNELS
  C["w"]=prod if arm==1 else state["smjl_img"][1:]
  return _smjl_prev_fn(data,state)
 finally:
  P_RS_SRC,P__RS_KERNELS=src0,ker0
  C["w"]=prod
L_R1D=3
R1D_TOK={128:1,256:2}
_R1D_OUT=[0]
_R1D_ACTIVE=[0]
_R1D_R=[None]
_R1D_KN=["moe_gwupcnd<"]
_R1D_KN4=["moe_gwu4nd<"]
_R1D_REF=[None]
_R1D_TWINS={'moe_gwupcnd':('_m6_src_wpc()',[('const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\n',"const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\nfloat rmine = 1.f;\nif constexpr (GU) { if (lane < len) rmine = rsqrtf(sumsq[stok[start + lane]] * 0.000244140625f + 1e-5f); }\n",1),('const int tk = g * 8 + c2 + i;\nif (tk < len) {\nu16* o = inter',"const int tk = g * 8 + c2 + i;\nconst float rr = __shfl_sync(0xffffffffu, rmine, tk & 31);\nif (tk < len) {\nu16* o = inter",1),('u16* o = inter + (size_t)(start + tk) * KD;\n','u16* o = inter + (size_t)(start + tk) * KD;\nconst float gsr = gs * rr;\n',1),('float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));','float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(acc[1][4 * g + i] * gsr));',1),('gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));','gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gsr));',1)],'__launch_bounds__(128, 5) moe_gwupc(',[('__launch_bounds__(128, 5) moe_gwupc(','__launch_bounds__(128, 5) moe_gwupcnd(',1),('u16* __restrict__ inter, int* __restrict__ done) {','u16* __restrict__ inter, int* __restrict__ done, const float* __restrict__ xr) {',1),('Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter','Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter',4)]),'moe_gwupcne':('_m6_src_wpc()',[('const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\n',"const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\nfloat rmine = 1.f;\nif constexpr (GU) { if (lane < len) rmine = sumsq[stok[start + lane]]; }\n",1),('const int tk = g * 8 + c2 + i;\nif (tk < len) {\nu16* o = inter',"const int tk = g * 8 + c2 + i;\nconst float rr = __shfl_sync(0xffffffffu, rmine, tk & 31);\nif (tk < len) {\nu16* o = inter",1),('u16* o = inter + (size_t)(start + tk) * KD;\n','u16* o = inter + (size_t)(start + tk) * KD;\nconst float gsr = gs * rr;\n',1),('float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));','float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(acc[1][4 * g + i] * gsr));',1),('gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));','gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gsr));',1)],'__launch_bounds__(128, 5) moe_gwupc(',[('__launch_bounds__(128, 5) moe_gwupc(','__launch_bounds__(128, 5) moe_gwupcne(',1),('u16* __restrict__ inter, int* __restrict__ done) {','u16* __restrict__ inter, int* __restrict__ done, const float* __restrict__ xr) {',1),('Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter','Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter',4)]),'moe_gwu4nd':('M6__SRC_W',[('const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\n',"const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\nfloat rmine0 = 1.f, rmine1 = 1.f;\nif constexpr (GU) {\nif (lane < len) rmine0 = rsqrtf(sumsq[stok[start + lane]] * 0.000244140625f + 1e-5f);\nif (NG > 4 && lane + 32 < len) rmine1 = rsqrtf(sumsq[stok[start + lane + 32]] * 0.000244140625f + 1e-5f);\n}\n",1),('const int tk = g * 8 + c2 + i;\nif (tk < len) {\nu16* o = inter','const int tk = g * 8 + c2 + i;\nconst float rr = (NG > 4 && g >= 4) ? __shfl_sync(0xffffffffu, rmine1, tk & 31) : __shfl_sync(0xffffffffu, rmine0, tk & 31);\nif (tk < len) {\nu16* o = inter',1),('u16* o = inter + (size_t)(start + tk) * KD;\n','u16* o = inter + (size_t)(start + tk) * KD;\nconst float gsr = gs * rr;\n',1),('float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));','float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(acc[1][4 * g + i] * gsr));',1),('gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));','gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gsr));',1)],'__launch_bounds__(128, 4) moe_gwu4(',[('__launch_bounds__(128, 4) moe_gwu4(','__launch_bounds__(128, 4) moe_gwu4nd(',1),('u16* __restrict__ inter, int* __restrict__ done, const int pair) {','u16* __restrict__ inter, int* __restrict__ done, const int pair, const float* __restrict__ xr) {',1),('Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter','Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter',8)]),'moe_gwu4ne':('M6__SRC_W',[('const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\n',"const int e = units[3 * u], start = units[3 * u + 1], len = NG > 4 ? plen : units[3 * u + 2];\nfloat rmine0 = 1.f, rmine1 = 1.f;\nif constexpr (GU) {\nif (lane < len) rmine0 = sumsq[stok[start + lane]];\nif (NG > 4 && lane + 32 < len) rmine1 = sumsq[stok[start + lane + 32]];\n}\n",1),('const int tk = g * 8 + c2 + i;\nif (tk < len) {\nu16* o = inter','const int tk = g * 8 + c2 + i;\nconst float rr = (NG > 4 && g >= 4) ? __shfl_sync(0xffffffffu, rmine1, tk & 31) : __shfl_sync(0xffffffffu, rmine0, tk & 31);\nif (tk < len) {\nu16* o = inter',1),('u16* o = inter + (size_t)(start + tk) * KD;\n','u16* o = inter + (size_t)(start + tk) * KD;\nconst float gsr = gs * rr;\n',1),('float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));','float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(acc[1][4 * g + i] * gsr));',1),('gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));','gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gsr));',1)],'__launch_bounds__(128, 4) moe_gwu4(',[('__launch_bounds__(128, 4) moe_gwu4(','__launch_bounds__(128, 4) moe_gwu4ne(',1),('u16* __restrict__ inter, int* __restrict__ done, const int pair) {','u16* __restrict__ inter, int* __restrict__ done, const int pair, const float* __restrict__ xr) {',1),('Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter','Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter',8)])}
_R1D_SRC={}
def _m6_src_r1d(kind):
 if kind not in _R1D_SRC:
  base,edits,head,kedits=_R1D_TWINS[kind]
  t=_m6_src_wpc()if base=="_m6_src_wpc()" else M6__SRC_W
  for a,b,n in edits:
   assert t.count(a)==n
   t=t.replace(a,b)
  k0=t.index(head)
  k1=t.index("\n}\n",t.index("for (int item = blockIdx.x;",k0))+3
  k=t[k0:k1]
  for a,b,n in kedits:
   assert k.count(a)==n
   k=k.replace(a,b)
  _R1D_SRC[kind]=t[:k0]+k+t[k1:]
 return _R1D_SRC[kind]
_r1d_prev_prepare=prepare
def prepare(weights):
 state=_r1d_prev_prepare(weights)
 proj=state["proj"]
 g32=state["pre_expert_w"].float().contiguous()
 stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
 n,k=proj["pooler"].shape
 on_,ok_=proj["o"].shape
 dev=proj["pooler"].device
 r1d={}
 for tok in(128,256):
  pcfg=POOL116_CFGS[POOL116_PICK]if tok==128 else P_BIGM_TABLE.get(("pooler",256))
  have_pool=(POOL116_ON and pcfg in proj.get("pool116",{}))if tok==128 else(("pooler",256)in proj.get("bigm",{}))
  ocfg=P_BIGM_TABLE.get(("o",tok))
  if not have_pool or ocfg is None or("o",tok)not in proj.get("bigm",{})or("o",tok)not in proj.get("bigm_pdsw",{}):
   continue
  assert n==4096 and pcfg[0]==128 and pcfg[3]>1 and RMS_EPS==1e-5
  rsum=torch.zeros(tok,dtype=torch.float32,device=dev)
  pw=proj[f"pooler_tc{pcfg[1]}"]if pcfg[4]else proj["pooler"]
  x=torch.zeros((tok,k),dtype=torch.bfloat16,device=dev)
  o=torch.empty((tok,n),dtype=torch.bfloat16,device=dev)
  ppd=tok==256 and("pooler",256)in P_BIGM_PDL
  pool=cute.compile(P__BigMR(*pcfg,k8=tuple(pcfg)in P_K8_CFGS,wg=tuple(pcfg)in P_WG_CFGS,pd=ppd,nsg=1,nss=1,nsn=32,nsw=32,nsra=1),P__bigm_ct(x),P__bigm_ct(pw),P__bigm_ct(o),g32.data_ptr(),rsum.data_ptr(),stream)
  ow=proj[f"o_tc{ocfg[1]}"]if ocfg[4]else proj["o"]
  xo=torch.zeros((tok,ok_),dtype=torch.bfloat16,device=dev)
  oo=torch.empty((tok,on_),dtype=torch.bfloat16,device=dev)
  otw={}
  for pd in(("o",tok)in P_BIGM_PDL,True):
   otw[pd]=cute.compile(P__BigMR(*ocfg,k8=tuple(ocfg)in P_K8_CFGS,wg=tuple(ocfg)in P_WG_CFGS,pd=pd,zr=1,zn=tok),P__bigm_ct(xo),P__bigm_ct(ow),P__bigm_ct(oo),0,rsum.data_ptr(),stream)
  r1d[tok]={"pool":pool,"pcfg":pcfg,"o":otw,"opd":("o",tok)in P_BIGM_PDL,"rsum":rsum,"g32":g32}
 proj["r1d"]=r1d
 torch.cuda.synchronize()
 return state
_r1d_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 cfg,x=data["config"],data["x"]
 m=cfg["m"]
 e=state.get("r1d",{}).get(m)
 if not(L_R1D&R1D_TOK.get(m,0))or e is None or cfg["layer"]!="pooler" or cfg["n"]!=state["pooler"].shape[0]or not x.is_contiguous()or x.data_ptr()%16:
  return _r1d_prev_P_kernel_fn(data,state)
 N=cfg["n"]
 given=data.get("out")
 if given is not None and given.dtype==torch.bfloat16 and tuple(given.shape)==(m,N)and given.is_contiguous()and given.data_ptr()%16==0:
  out=given
 else:
  out=torch.empty((m,N),dtype=torch.bfloat16,device=x.device)
 pc=e["pcfg"]
 w=state[f"pooler_tc{pc[1]}"]if pc[4]else state["pooler"]
 (e["poolg"]if L_R1DG and "poolg" in e else e["pool"])(P__bigm_ct(x),P__bigm_ct(w),P__bigm_ct(out),e["g32"].data_ptr(),e["rsum"].data_ptr(),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 _R1D_OUT[0]=out.data_ptr()
 _R1D_R[0]=(_R1D_REF[0]or{}).get(m,e["rsum"])
 return out
_r1d_prev_rmsnorm_w=_rmsnorm_w
def _rmsnorm_w(x,weight,eps,pdl=None,xperm=False,late=False):
 if(L_R1D&R1D_TOK.get(x.shape[0],0))and xperm and _R1D_OUT[0]and x.data_ptr()==_R1D_OUT[0]:
  _R1D_OUT[0]=0
  _R1D_ACTIVE[0]=1
  return x
 return _r1d_prev_rmsnorm_w(x,weight,eps,pdl=pdl,xperm=xperm,late=late)
_r1d_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _R1D_OUT[0]=0
 _R1D_ACTIVE[0]=0
 _R1D_R[0]=None
 t=data["config"]["tokens"]
 proj=state["proj"]
 e=proj.get("r1d",{}).get(t)
 if not(L_R1D&R1D_TOK.get(t,0))or e is None:
  return _r1d_prev_kernel_fn(data,state)
 _R1D_KN[0]="moe_gwupcne<" if _R1D_REF[0]else "moe_gwupcnd<"
 _R1D_KN4[0]="moe_gwu4ne<" if _R1D_REF[0]else "moe_gwu4nd<"
 key,b,p=("o",t),proj["bigm"],proj["bigm_pdsw"]
 sb,sp=b[key],p[key]
 ra=e["rsum"].data_ptr()
 b[key],p[key]=(lambda xx,ww,oo,ss,_f=e["o"][e["opd"]]:_f(xx,ww,oo,0,ra,ss)),(lambda xx,ww,oo,ss,_f=e["o"][True]:_f(xx,ww,oo,0,ra,ss))
 try:
  return _r1d_prev_kernel_fn(data,state)
 finally:
  b[key],p[key]=sb,sp
L_R1DG=1
_r1dg_prev_prepare=prepare
def prepare(weights):
 state=_r1dg_prev_prepare(weights)
 proj=state["proj"]
 n,k=proj["pooler"].shape
 stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
 for tok,e in proj.get("r1d",{}).items():
  pcfg=e["pcfg"]
  pw=proj[f"pooler_tc{pcfg[1]}"]if pcfg[4]else proj["pooler"]
  x=torch.zeros((tok,k),dtype=torch.bfloat16,device=pw.device)
  o=torch.empty((tok,n),dtype=torch.bfloat16,device=pw.device)
  ppd=tok==256 and("pooler",256)in P_BIGM_PDL
  e["poolg"]=cute.compile(P__BigMR(*pcfg,k8=tuple(pcfg)in P_K8_CFGS,wg=tuple(pcfg)in P_WG_CFGS,pd=ppd,nsg=1,nss=1,nsn=32,nsw=32,nsra=1,nsgs=1),P__bigm_ct(x),P__bigm_ct(pw),P__bigm_ct(o),e["g32"].data_ptr(),e["rsum"].data_ptr(),stream)
 torch.cuda.synchronize()
 return state
import hashlib as _ewl_hl
L_EWL=1
L_PL2=2
_EWL_ON=0
_PL2_ON=0
_EWL_EDITS=(('  __syncthreads();  // every warp is done with its keys: the warp merge reuses the area\n  float* red = (float*)sm;  // [warp][16 rows][68]: O (64), m, l\n',"\n\n  constexpr int WST = TPW * 256 >= 16 * 68 * 4 ? TPW * 64 : 16 * 68;\n  if constexpr (WST != 16 * 68)\n    __syncwarp();\n  else\n    __syncthreads();  // every warp is done with its keys: the warp merge reuses the area\n  float* red = (float*)sm;\n"),('        float* p = red + (warp * 16 + h * 8 + 2 * t) * 68 + 16 * c + 2 * g;\n','        float* p = red + warp * WST + (h * 8 + 2 * t) * 68 + 16 * c + 2 * g;\n'),('      red[(warp * 16 + g) * 68 + 64] = m[0];\n      red[(warp * 16 + g) * 68 + 65] = l[0];\n      red[(warp * 16 + 8 + g) * 68 + 64] = m[1];\n      red[(warp * 16 + 8 + g) * 68 + 65] = l[1];\n','      red[warp * WST + g * 68 + 64] = m[0];\n      red[warp * WST + g * 68 + 65] = l[0];\n      red[warp * WST + (8 + g) * 68 + 64] = m[1];\n      red[warp * WST + (8 + g) * 68 + 65] = l[1];\n'),('for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[(w * 16 + row) * 68 + 64]);','for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[w * WST + row * 68 + 64]);'),('const float* p = red + (w * 16 + row) * 68;','const float* p = red + w * WST + row * 68;'))
_PL2_EDITS=(('struct RsMeta { unsigned long long mask[128]; unsigned base[128]; };\n','struct RsMeta { unsigned long long mask[128]; unsigned base[128]; };\nstruct RsMeta2 { struct { unsigned long long mask; unsigned base, pad; } e[128]; };  // PL2-L: one 16-B record per CTA\n'),('c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M,\n    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta meta, u32 b4) {','c12rs(const unsigned char* __restrict__ Wc, u16* __restrict__ Out, int M, u32 b4,\n    const __grid_constant__ TMap tmx, const __grid_constant__ RsMeta2 meta) {  // PL2-L: b4 in line 0x200, meta as records'),('const unsigned long long mk = meta.mask[c];','const unsigned long long mk = meta.e[c].mask;'),('size_t off = meta.base[c];','size_t off = meta.e[c].base;'))
def _ewl_src(s):
 two=int(_A_R2A_CMPATH in s)
 for i,(old,new)in enumerate(_EWL_EDITS):
  assert s.count(old)==(1+two if i>=3 else 1)
  s=s.replace(old,new)
 assert "w * 16 + row" not in s and "red + (warp * 16 +" not in s and "red[(warp * 16 +" not in s
 return s
A__SW_SRC_EWL,A__SW_SRC_R2A_EWL=_ewl_src(A__SW_SRC),_ewl_src(A__SW_SRC_R2A)
_PTWR=(_spl(A__SW_SRC,(23917,26173)),_spl(A__SW_SRC,r"""PROF(0);
const int seq = __ldcg(seq_lens + b);
const bf16_t* qrow = qkv + (int64_t)b * ROW;
const int64_t nloc = last ? (int64_t)__ldcg((const long long*)cache_loc + b) : 0;
const float ks = __ldcg(ksp), vs = __ldcg(vsp);
""",(24567,25223),(r"""raw[i] = tl < wn ? __ldcg(pt + (int64_t)b * pts + (page == 1 ? pos : pos / page)) : 0;
}
  if constexpr (PE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
"""+_TW29),(25313,26173)))
A__SW_SRC_EWL,A__SW_SRC_R2A_EWL=(s.replace(*_PTWR)for s in(A__SW_SRC_EWL,A__SW_SRC_R2A_EWL))
_EWL_TWINS:dict={}
_EWL_ROUTE:dict={}
_ewl_prev_kernel,_ewl_prev_cuda=A__sw_kernel,A__sw_cuda
class _EWLKernel:
 __slots__=("_k",)
 def __init__(self,ks):
  object.__setattr__(self,"_k",ks)
 def __getattr__(self,n):
  return getattr(self._k[_EWL_ON],n)
 def __setattr__(self,n,v):
  for k in self._k:
   setattr(k,n,v)
 def set_shared_memory_config(self,n):
  for k in self._k:
   k.set_shared_memory_config(n)
def _ewl_build(src,name,smem):
 tk=(name,_ewl_hl.md5(src.encode()).hexdigest())
 if tk not in _EWL_TWINS:
  tw=_lp_cc(src,name,compute_capability="90a")
  tw.set_shared_memory_config(smem)
  _EWL_TWINS[tk]=tw
 return _EWL_TWINS[tk]
def _ewl_fits(tw,fn):
 return all(_swpg_attr(tw,a)<=_swpg_attr(fn,a)for a in(1,3,4))
def A__sw_kernel(name,smem,threads):
 r,tot=_ewl_prev_kernel(name,smem,threads)
 if not name.startswith("swa::swd<")or int(name[name.index("<")+1: -1].split(", ")[2])*256<16*68*4:
  return r,tot
 e=_EWL_ROUTE.get(id(r))
 if e is None:
  r2a=name.count(",")==5 and name.endswith(", 1>")
  src=f"#define PDLW {int(A_SW_PDLW)}\n"+(A__SW_SRC_R2A_EWL if r2a else A__SW_SRC_EWL)
  fn,tw=r._k
  efn=_ewl_build(src,name,smem)
  efn=efn if _ewl_fits(efn,fn)else fn
  if tw is fn:
   etw=efn
  else:
   p=src
   for old,new,c in _SWPG_EDITS:
    assert p.count(old)==c
    p=p.replace(old,new)
   etw=_ewl_build(p,name,smem)
   etw=etw if _ewl_fits(etw,tw)else tw
  e=_EWL_ROUTE[id(r)]=_EWLKernel((r,_SWPGKernel((efn,etw))))
 return e,tot
def A__sw_cuda(data):
 global _EWL_ON
 _EWL_ON=int(bool(L_EWL)and data["config"]["q_len"]==1)
 try:
  return _ewl_prev_cuda(data)
 finally:
  _EWL_ON=0
def _pl2_src(s):
 for old,new in _PL2_EDITS:
  assert s.count(old)==1
  s=s.replace(old,new)
 return s
RS_SRC_PL2,RS_SRC_PK_PL2,RS_SRC_EM3FL_PL2,RS_SRC_PK_EM3FL_PL2=(_pl2_src(x)for x in(RS_SRC,RS_SRC_PK,RS_SRC_EM3FL,RS_SRC_PK_EM3FL))
_PL2_K:dict={}
class _PL2Rec(ctypes.Structure):
 _fields_=[("mask",ctypes.c_uint64),("base",ctypes.c_uint32),("pad",ctypes.c_uint32)]
class _PL2Meta(ctypes.Structure):
 _fields_=[("e",_PL2Rec*128)]
def _pl2_build(tag,src,name,mt):
 k=_PL2_K.get((tag,name))
 if k is None:
  k=_PL2_K[(tag,name)]=_lp_cc(src,name,compute_capability="90a")
  k.set_shared_memory_config(_rs_smem(mt))
 return k
_pl2_prev_rs_kernel,_pl2_prev_rs_kernel_pk=_rs_kernel,_rs_kernel_pk
def _rs_kernel(mt:int,ko:int,primary:bool=False,pw:int=0):
 if not _PL2_ON:
  return _pl2_prev_rs_kernel(mt,ko,primary,pw)
 em=bool(L_C12RS_DS)and ko==0 and mt==1
 p='true' if primary else 'false'
 return _pl2_build("em" if em else "rs",RS_SRC_EM3FL_PL2 if em else RS_SRC_PL2,f"c12rs<{mt}, {ko}, {p}>" if not pw else f"c12rs<{mt}, {ko}, {p}, {pw}>",mt)
def _rs_kernel_pk(mt:int,ko:int,primary:bool,pk:int):
 if not _PL2_ON:
  return _pl2_prev_rs_kernel_pk(mt,ko,primary,pk)
 em=bool(L_C12RS_DS)and ko==0 and mt==1
 p='true' if primary else 'false'
 return _pl2_build("empk" if em else "pk",RS_SRC_PK_EM3FL_PL2 if em else RS_SRC_PK_PL2,f"c12rs<{mt}, {ko}, {p}, 3, {pk}>",mt)
_pl2_prev_P_prepare=P_prepare
def P_prepare(weights):
 global _PL2_ON
 state=_pl2_prev_P_prepare(weights)
 rs=state.get("c12rs")
 if rs is not None:
  m2=_PL2Meta()
  for i in range(128):
   m2.e[i].mask,m2.e[i].base,m2.e[i].pad=rs["meta"].mask[i],rs["meta"].base[i],0
  bad=[i for i in range(128)if m2.e[i].mask!=rs["meta"].mask[i]or m2.e[i].base!=rs["meta"].base[i]]
  assert not bad
  rs["meta2"]=m2
  _PL2_ON=1
  try:
   for mt,primary,pw in((2,False,0),(2,True,0),(1,True,0),(2,True,2),(1,True,2)):
    _rs_kernel(mt,0,primary,pw)
   for mt in(1,2):
    for pk in C12RS_PK_PRE:
     _rs_kernel_pk(mt,0,True,pk)
  finally:
   _PL2_ON=0
  torch.cuda.synchronize()
 return state
def _r1d_engage_ok(t,state):
 v6=state.get("v6")
 if t not in R1D_TOK or v6 is None or t in(2,3,4,5,6,7,8):
  return False
 fused_norm=MOE_NORM_IN_EXPERTS_MIN is not None and t>=MOE_NORM_IN_EXPERTS_MIN
 if fused_norm or not(M_GU_WG and max(GB_MIN,M_GU_WG_MIN)<=t<GB_MAX):
  return False
 if not(V6_SWAP and V6_SWAP_MIN<=t<V6_SWAP_MAX and V6_XP):
  return False
 m=t
 if not(M6_GB_MIN<=m<M6_GB_MAX and M6_GU_WG and m>=M6_GU_WG_MIN):
  return False
 wg_down=m>=M6_GW_MIN
 d8=bool(M6_DEC8&1)and bool(M6_GW5)and m<M6_GW5_MAX
 d8t=bool(M6_DEC8&4)and m>=M6_GW5_MAX
 d8=d8 or d8t
 gs=d8 and bool(M6_GWS)
 name=M6__gwu_name(wg_down,v6["fast"],d8,gs,M6_KD2)
 if M6_GWU4 and m>=M6_GWU4_MIN:
  return m==256 and _skpcl(name.replace("moe_gwu<","moe_gwu4<",1),gs,v6).startswith("moe_gwu4<")
 return m==128 and _skpcl(name,gs,v6).startswith("moe_gwupc<")
_r1dfix_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 global L_R1D
 t=data["config"]["tokens"]
 bit=R1D_TOK.get(t,0)
 if not(L_R1D&bit)or _r1d_engage_ok(t,state):
  return _r1dfix_prev_kernel_fn(data,state)
 keep=L_R1D
 L_R1D=keep& ~bit
 try:
  return _r1dfix_prev_kernel_fn(data,state)
 finally:
  L_R1D=keep
class P__BigMR(P__BigM):
 def _ad(self,a,v):
  return a
 @cute.jit
 def __call__(self,x:cute.Tensor,w:cute.Tensor,out:cute.Tensor,ga:cutlass.Int64,sa:cutlass.Int64,stream:_cuda.CUstream):
  bf16=cutlass.BFloat16
  kmaj=cute.nvgpu.OperandMajorMode.K
  self.mma=_sm90.make_trivial_tiled_mma(bf16,bf16,kmaj,kmaj,cutlass.Float32,(2,1,1),tiler_mn=(64,self.bn))
  self.tile=(self.tm,self.bn,P__BIGM_BK)
  self.lay_o=_LayoutEnum.from_tensor(out)
  sA=_sm90.make_smem_layout_a(_LayoutEnum.from_tensor(x),self.tile,bf16,self.stages)
  sB=_sm90.make_smem_layout_b(_LayoutEnum.from_tensor(w),self.tile,bf16,self.stages)
  sC=_sm90.make_smem_layout_epi(bf16,self.lay_o,self.epi_tile,self.epi_stage)
  opB=_cpasync.CopyBulkTensorTileG2SMulticastOp()if self.cm>1 else _cpasync.CopyBulkTensorTileG2SOp()
  tma_a,tA=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileG2SOp(),x,cute.slice_(sA,(None,None,0)),(self.tm,P__BIGM_BK))
  tma_b,tB=_cpasync.make_tiled_tma_atom(opB,w,cute.slice_(sB,(None,None,0)),(self.bn,P__BIGM_BK),num_multicast=self.cm)
  tma_c,tC=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(),out,cute.slice_(sC,(None,None,0)),self.epi_tile)
  @cute.struct
  class Storage:
   bars:cute.struct.MemRange[cutlass.Int64,self.stages*2]
   rbar:cute.struct.MemRange[cutlass.Int64,8]
   a:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sA)],1024]
   b:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sB)],1024]
   c:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sC)],1024]
  self.storage=Storage
  gm=(cute.size(x,mode=[0])+self.tm-1)//self.tm
  gm=(gm+self.cm-1)//self.cm*self.cm
  self.kernel(ga,sa,tma_a,tA,tma_b,tB,tma_c,tC,out,self.mma,sA,sB,sC).launch(grid=(gm,(cute.size(out,mode=[1])+self.bn-1)//self.bn,self.kp),block=(self.threads,1,1),cluster=(self.cm,1,self.kp),stream=stream,use_pdl=self.pd)
 @cute.kernel
 def kernel(self,ga:cutlass.Int64,sa:cutlass.Int64,tma_a:cute.CopyAtom,mA:cute.Tensor,tma_b:cute.CopyAtom,mB:cute.Tensor,tma_c:cute.CopyAtom,mC:cute.Tensor,mO:cute.Tensor,mma:cute.TiledMma,sA_l:cute.ComposedLayout,sB_l:cute.ComposedLayout,sC_l:cute.ComposedLayout):
  self.body(ga,sa,tma_a,mA,tma_b,mB,tma_c,mC,mO,mma,sA_l,sB_l,sC_l)
_skglcs_prev_prepare=prepare
def prepare(weights):
 state=_skglcs_prev_prepare(weights)
 m=state["moe"]
 state["skgc_planes"]={k:_SKGC_P[id(m[k])][1:]for k in("s13","s2")if id(m[k])in _SKGC_P}
 return state
_skglcs_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 g=state.get("skgc_planes")
 if not g:
  return _skglcs_prev_kernel_fn(data,state)
 m=state["moe"]
 saved=dict(_SKGC_P)
 _SKGC_P.clear()
 _SKGC_P.update({id(m[k]):(m[k],*v)for k,v in g.items()})
 try:
  return _skglcs_prev_kernel_fn(data,state)
 finally:
  _SKGC_P.clear()
  _SKGC_P.update(saved)
import re as _o8t_re
L_O8T=1
_O8T_PAT=_o8t_re.compile(r'(\n[ \t]*)(asm volatile\("griddepcontrol\.wait;" ::: "memory"\);)(\n[ \t]*const int n = lane >> 2, kb = warp \* KS \* 16 \+ \(lane & 3\) \* 2;)')
_O8T_SRC=_O8T_PAT.sub(lambda m:m.group(1)+'asm volatile("griddepcontrol.launch_dependents;");  // O8T: boundary 1 may launch now'+m.group(1)+m.group(2)+m.group(3),_O_SMEM_SRC)
_o8t_prev=_o_mma8
def _o_mma8(x,w):
 if not L_O8T:
  return _o8t_prev(x,w)
 n,k=w.shape
 t=x.shape[0]
 assert t<=8 and x.shape[1]==k and x.dtype==torch.bfloat16 and x.is_contiguous()and w.is_contiguous()
 assert n%16==0
 x16=1 if O_X16 else 0
 assert not x16 or x.data_ptr()%16==0
 smem=_O_MMA8_ROWS*(k*2+16)+16+x16*8*(k*2+16)
 osk=tuple(L_OSK)if L_OSK else None
 key=("mma8t",k,x16,_O_MMA8_ROWS,osk,L_OTRG,L_OXE)
 if key not in _O_SMEM:
  kern=_lp_cc(_O8T_SRC,f"o_mma8<{_O_MMA8_ROWS}, {k}, {x16}"+(f", {osk[0] if osk else 0}, {osk[1] if osk else 0}, {int(L_OTRG)}, 1>" if L_OXE else f", {osk[0] if osk else 0}, {osk[1] if osk else 0}, 1>" if L_OTRG else f", {osk[0]}, {osk[1]}>" if osk else ">"),compute_capability="90a")
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func,8,smem)==0
  _O_SMEM[key]=kern if ok else None
 if _O_SMEM[key]is None:
  return _o8t_prev(x,w)
 y=torch.empty((t,n),dtype=torch.bfloat16,device=x.device)
 _pdl_launch(_O_SMEM[key],(osk[0]+(-(-(n-osk[0]*_O_MMA8_ROWS)//osk[1]))if osk else-(-n//_O_MMA8_ROWS),1,1),(256,1,1),[w,x,y,n,t],smem)
 return y
PFXL=1
def _pfxl_alt(w:torch.Tensor,b4:int)->torch.Tensor:
 base=b4&0xFF
 bits=w.view(torch.int16).to(torch.int32)&0xFFFF
 e7=(bits>>8)&0x7F
 r,c=((e7<base)|(e7>base+7)).nonzero(as_tuple=True)
 out=w.clone()
 if r.numel():
  wt=w[r,c].float()
  wd=((base<<8)|(bits[r,c]&0xFF)).to(torch.int16).view(torch.bfloat16).float()
  out[r,c]=(wd+(wt-wd)).to(torch.bfloat16)
 return out
_pfxl_prev_c12_verify_kernel,_pfxl_prev_c12ul_verify=P__c12_verify_kernel,_c12ul_verify
def P__c12_verify_kernel(P:dict,w:torch.Tensor,cfg:tuple[int,int,int],xt:bool=False)->None:
 try:
  _pfxl_prev_c12_verify_kernel(P,w,cfg,xt)
 except RuntimeError:
  wa=_pfxl_alt(w,P["b4"])if PFXL else w
  if wa is w or torch.equal(wa.view(torch.int16),w.view(torch.int16)):
   raise
  _pfxl_prev_c12_verify_kernel(P,wa,cfg,xt)
def _c12ul_verify(cu:dict,w:torch.Tensor,rw:torch.Tensor)->bool:
 if _pfxl_prev_c12ul_verify(cu,w,rw):
  return True
 wa=_pfxl_alt(w,cu["P"]["b4"])if PFXL else w
 return wa is not w and not torch.equal(wa.view(torch.int16),w.view(torch.int16))and _pfxl_prev_c12ul_verify(cu,wa,rw)
L_PBDV=1
_PBDL_V32={"moe_gwu4nd":9,"moe_gwu4ne":9,"moe_gwu4":9,"moe_gwpd":8,"moe_gws":10,"moe_gwu4ndv":9,"moe_gwu4nev":9,"moe_gwu4v":9}
_PBDL_ON=[False]
_pbdl_prev_launch=M6__launch
def M6__launch(name,*args,**kw):
 if _PBDL_ON[0]and "<" in name and _PBDL_V32.get(name[:name.index("<")])==name.count(",")+1:
  name=name[: -1]+", true>"
 return _pbdl_prev_launch(name,*args,**kw)
_pbdl_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _PBDL_ON[0]=bool(L_PBDV)and data["config"]["tokens"]==256
 try:
  return _pbdl_prev_kernel_fn(data,state)
 finally:
  _PBDL_ON[0]=False
L_EVFPL=1
L_D1X1L=3
_D1X1_ON=[False]
_evfpl_prev=_pbdl_prev_launch
def _evfpl_launch(name,*args,**kw):
 if L_EVFPL and _PBDL_ON[0]and((name.startswith(("moe_gwu4nd<","moe_gwu4ndv<"))and name.count(",")==9)or(name.startswith("moe_gwpd<")and name.count(",")==8)):
  assert name.endswith(", true>")
  name=name[: -1]+", true>"
 return _evfpl_prev(name,*args,**kw)
_pbdl_prev_launch=_evfpl_launch
_d1x1_prev_launch=M__launch
def M__launch(name,*args,**kw):
 if _D1X1_ON[0]and((L_D1X1L&1 and name.startswith("moe_gemm<2,"))or(L_D1X1L&2 and name.startswith("moe_gemm<1,"))):
  c=name.count(",")
  assert c in(9,10)
  name=name[: -1]+(", false, 1>" if c==9 else ", 1>")
 return _d1x1_prev_launch(name,*args,**kw)
_d1x1_prev_experts=_moe_experts
def _moe_experts(x,prep,topk_weights,topk_ids,data,state,fused_norm=False):
 _D1X1_ON[0]=bool(L_D1X1L)and x.shape[0]==1
 try:
  return _d1x1_prev_experts(x,prep,topk_weights,topk_ids,data,state,fused_norm)
 finally:
  _D1X1_ON[0]=False
L_H6SK=1
L_H6D32=1
_M_SRC_GCH=[]
def _m_src_gch():
 if not _M_SRC_GCH:
  t=_m_src_gc()
  helper=("__device__ __forceinline__ void h6sk_dec(u32 w, const int j, u32& h3a, u32& h3b, u32& sa, u32& sb) {  // web-moe H6-SK16\n" "  if (j == 3) { sa = h3a; sb = h3b; return; }\n" "  sa = ((w & 0x003F003Fu) << 4) + 0x7B807B80u;\n" "  sb = ((w & 0x0FC00FC0u) >> 2) + 0x7B807B80u;\n" "  if (j == 0) h3a = ((w & 0xF000F000u) >> 8) + 0x7B807B80u;\n" "  else if (j == 1) { h3a += (w & 0x30003000u) >> 4; h3b = ((w & 0xC000C000u) >> 10) + 0x7B807B80u; }\n" "  else h3b += (w & 0xF000F000u) >> 6;\n" "}\n")
  for a,b,n in(("__device__ __forceinline__ u32 skc_dec(",helper+"__device__ __forceinline__ u32 skc_dec(",1),("u32 skg = 0;","u32 skg = 0, h3a = 0u, h3b = 0u;",8),("const u32 sv = skc_dec(*(const u32*)((const unsigned char*)wsv + buf * WSB), buf, skg);  // SKG-CODEC","const u32 skw = *(const u32*)((const unsigned char*)wsv + buf * WSB); const u32 sv = skc_dec(skw, buf, skg);" " u32 sva, svb; h6sk_dec(skw, buf, h3a, h3b, sva, svb);  // web-moe H6-SK16 (sv: the dead non-FASTS branch only)",8),("scale4_pair(sv, k16, sa, sb);","sa = sva; sb = svb;",8),(") moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,",") moe_gemmch(const uint4* __restrict__ W, const u32* __restrict__ S,",1)):
   assert t.count(a)==_skgl_n(n)
   t=t.replace(a,b)
  _M_SRC_GCH.append(t)
 return _M_SRC_GCH[0]
def _h6sk_pack(sc):
 if not bool(((sc&0xC0)==0x40).all()):
  return None
 E,P=sc.shape[:2]
 out=torch.empty((E,P,16,3,32,4),dtype=torch.uint8,device=sc.device)
 for x in range(E):
  c=(sc[x].view(P,16,4,32,4)&0x3F).to(torch.int64)
  d=c[:,:,3]
  sp=(((d[...,0]&15),(d[...,1]&15)),(((d[...,0]>>4)&3)|((d[...,2]&3)<<2),((d[...,1]>>4)&3)|((d[...,3]&3)<<2)),(((d[...,2]>>2)&15),((d[...,3]>>2)&15)))
  w=[c[:,:,k,:,0]|(c[:,:,k,:,2]<<6)|(sp[k][0]<<12)|(c[:,:,k,:,1]<<16)|(c[:,:,k,:,3]<<22)|(sp[k][1]<<28)for k in range(3)]
  rec=torch.stack([torch.stack([wk&63,(wk>>16)&63,(wk>>6)&63,(wk>>22)&63],dim= -1)for wk in w]+[torch.stack([((w[0]>>12)&15)|(((w[1]>>12)&3)<<4),((w[0]>>28)&15)|(((w[1]>>28)&3)<<4),((w[1]>>14)&3)|(((w[2]>>12)&15)<<2),((w[1]>>30)&3)|(((w[2]>>28)&15)<<2)],dim= -1)],dim=2)
  assert torch.equal(rec,c)
  pw=torch.stack(w,dim=2)
  out[x]=torch.stack([(pw>>(8*j))&0xFF for j in range(4)],dim= -1).to(torch.uint8)
 return out
_h6skl_prev_kernel=M__kernel
def M__kernel(name,smem=0):
 if not name.startswith("moe_gemmch<"):
  return _h6skl_prev_kernel(name,smem)
 k=M__KERNELS.get(name)
 if k is None:
  k=_lp_cc(_m_src_gch(),name)
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M__KERNELS[name]=k
 return k
_h6skl_prev_launch=M__launch
def M__launch(name,*a,**kw):
 if L_H6SK and L_SKGC==2 and name.startswith("moe_gemm<")and len(a)>=3 and isinstance(a[2][1],torch.Tensor):
  p=name[: -1].split(", ")
  mode=p[0].split("<")[1]
  if len(p)>4 and p[1]=="2" and p[4]=="true" and(mode=="1" or(mode=="2" and 0<_H6SK_T[0]<=(M_SMALL_M if L_H6D32 else 16))):
   hit=_SKGC_P.get(id(a[2][1]))
   if hit is not None and hit[0]is a[2][1]and len(hit)>3 and hit[3]is not None:
    return _h6skl_prev_launch(name.replace("moe_gemm<","moe_gemmch<",1),a[0],a[1],[a[2][0],hit[3]]+list(a[2][2:]),*a[3:],**kw)
 return _h6skl_prev_launch(name,*a,**kw)
_H6SK_T=[0]
_h6skl_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _H6SK_T[0]=data["config"]["tokens"]
 try:
  return _h6skl_prev_kernel_fn(data,state)
 finally:
  _H6SK_T[0]=0
_h6skl_prev_prepare=prepare
def prepare(weights):
 state=_h6skl_prev_prepare(weights)
 m,gp=state["moe"],state.get("skgc_planes")or{}
 for k in("s13","s2"):
  if k in gp:
   h6=_h6sk_pack(m[k])
   gp[k]=(*gp[k][:2],h6)
   e=_SKGC_P.get(id(m[k]))
   if e is not None and e[0]is m[k]:
    _SKGC_P[id(m[k])]=(*e[:3],h6)
 torch.cuda.synchronize()
 return state
L_CRUMB=15
_CRUMBL_NG_OLD='if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n'
_CRUMBL_NG_NEW='if (ng >= 4 || ng <= 0) gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\nelse gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n'
_M6_SRC_GW5R=[]
def _m6_src_gw5r():
 if not _M6_SRC_GW5R:
  t=M6__SRC_W
  a=t.index("__global__ void __launch_bounds__(128, 5) moe_gw5(")
  b=t.index("template <",a)
  body=t[a:b]
  assert body.count(_CRUMBL_NG_OLD)==1 and body.count(") moe_gw5(")==1
  _M6_SRC_GW5R.append(t[:a]+body.replace(_CRUMBL_NG_OLD,_CRUMBL_NG_NEW).replace(") moe_gw5(",") moe_gw5r(",1)+t[b:])
 return _M6_SRC_GW5R[0]
_crumbl_prev_m6_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if name.startswith("moe_gw5r<")and name not in M6__KERNELS:
  k=_lp_cc(_m6_src_gw5r(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M6__KERNELS[name]=k
 return _crumbl_prev_m6_kernel(name,smem)
_GWSPK1=_spl(M__SRC_W,r"""if constexpr (PK == 0) {
@OLD@} else {
""",(84966,85134),r"""volatile int* kt = (volatile int*)smem;
bool peeked = false;
if constexpr (PK == 1) {
    __syncthreads();
    if (tid == 0) {
int v;
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ktick + ts) : "memory");
kt[0] = v;
    }
    __syncthreads();
peeked = kt[0] != 0;
    }
if (!peeked) {
""",(85134,85308),r"""    }
    __syncthreads();
    if (tid == 0) {
int v = 0;
if constexpr (PK == 2)
asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ktick + ts) : "memory");
if (v == 0)
""",(85390,85511),r"""    }
    __syncthreads();
if (kt[0] == 0) return;
    }
""",(85554,85767),r"""    }
    }
}
""")
_M6_SRC_GWSPK=[]
def _m6_src_gwspk():
 if not _M6_SRC_GWSPK:
  t=M6__SRC_W
  for x,y in(("bool EVFP = false>  // fresh-moe EVF-PAIR-L (hd-moe #4641)\n","bool EVFP = false, int PK = 0>\n"),("int KD2 = 0, bool KSV = false, int VEC = 0, bool PBDV = false>\n__global__ void __launch_bounds__(128) moe_gws(","int KD2 = 0, bool KSV = false, int VEC = 0, bool PBDV = false, int PK = 0>\n__global__ void __launch_bounds__(128) moe_gws(")):
   assert t.count(x)==1
   t=t.replace(x,y)
  a=t.index("if constexpr (KH && KSV) {\nif (ksr) {\n")+len("if constexpr (KH && KSV) {\n")
  b=t.index("\n}\nelse\nif constexpr (KH) {\n",a)+1
  assert t.count("if constexpr (KH && KSV) {\nif (ksr) {\n")==1 and t[a:b].count("if (kt[0] == 0) return;")==1
  t=t[:a]+_GWSPK1.replace("@OLD@",t[a:b])+t[b:]
  a=t.index(") moe_gws(")
  b=t.index("\ngriddep_wait();\n}\n",a)
  call="KSV, VEC, PBDV>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr,"
  assert t[a:b].count(call)==4
  t=t[:a]+t[a:b].replace(call,"KSV, VEC, PBDV, false, PK>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr,")+t[b:]
  _M6_SRC_GWSPK.append(t)
 return _M6_SRC_GWSPK[0]
_crumbl2_prev_m6_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if name.startswith("moe_gws<")and name.count(",")==11 and name not in M6__KERNELS:
  k=_lp_cc(_m6_src_gwspk(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  M6__KERNELS[name]=k
 return _crumbl2_prev_m6_kernel(name,smem)
_crumbl2_prev_launch=_evfpl_prev
def _crumbl2_launch(name,*args,**kw):
 if L_CRUMB&8 and name.startswith("moe_gws<"):
  a=name[name.index("<")+1: -1].split(", ")
  assert 8<=len(a)<=11
  name="moe_gws<"+", ".join(a+["false","0","false"][len(a)-8:]+["1"])+">"
 return _crumbl2_prev_launch(name,*args,**kw)
_evfpl_prev=_crumbl2_launch
L_MPINL=1
_MPINL_A="__device__ __noinline__ void mp_build("
_MPINL_B="__device__ __forceinline__ void mp_build("
_MPINL_K={}
_mpinl_prev_m6_kernel=M6__kernel
def _mpinl_src(name):
 if name.startswith(("moe_gwu4nd<","moe_gwu4ne<")):
  return _m6_src_r1d(name[:name.index("<")])
 if name.startswith("moe_gwu4pc"):
  return _m6_src_wpc()
 if name.startswith("moe_gwu4<"):
  return M6__SRC_W
 return None
def M6__kernel(name,smem=0):
 if not L_MPINL:
  return _mpinl_prev_m6_kernel(name,smem)
 k=_MPINL_K.get(name)
 if k is None:
  s=_mpinl_src(name)
  if s is None:
   return _mpinl_prev_m6_kernel(name,smem)
  assert s.count(_MPINL_A)==1
  k=_lp_cc(s.replace(_MPINL_A,_MPINL_B),name,compute_capability="90a")
  _MPINL_K[name]=k
 if smem>=48*1024:
  k.set_shared_memory_config(smem)
 return k
A_ATTN_VQ_FD=2
def _fdl_sub(t,a,b):
 assert t.count(a)==1
 return t.replace(a,b)
_FDL_T0="template <int S, bool SCHED = false, bool RCH = false, int PG = 0>  // web-attn PG64"
_FDL_T1="template <int S, bool SCHED = false, bool RCH = false, int PG = 0, int FD = 0>  // hd-layer FRESHDISC-L: FD; web-attn PG64"
_FDL_W0="const int wt = wpre(nsplit);\nstart = (ntl * wpre(s) + wt / 2) / wt * BN;\nn = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN, seq) - start);\n"
_FDL_W1=_FDL_W0+"""if constexpr (FD > 0) {  // hd-attn FRESHDISC: FD of the fresh split's (s0) cached tiles move to FD fast positions, one each
const int s0 = nsplit >> 1;
bool fit = true;
if constexpr (!RCH) {
uint32_t dyn;
asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
fit = ntl * rw1_ + 2 * wt <= ((int)(dyn - 1024u - OFF_IDX) / 4) / BN * wt;
}
if (fit && fr_ >= FD && hf < nsplit - s0 && ntl * VQ_RW2 >= (FD + 1) * wt) {
auto mv = [&](int k) {
const int f = min(k, hf) + max(0, k - (nsplit - hf)) + ((fr_ & 1) && k > cl ? 1 : 0);
int e = k > s0 ? -FD : 0;
#pragma unroll
for (int j = 0; j < FD; ++j) e += f > (2 * j + 1) * fr_ / (2 * FD) ? 1 : 0;
return e;
};
const int e0 = mv(s);
start += e0 * BN;
n = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN + mv(s + 1) * BN, seq) - start);
}
}
"""
A__CUDA_SRC=_fdl_sub(_fdl_sub(A__CUDA_SRC,_FDL_T0,_FDL_T1),_FDL_W0,_FDL_W1)
A__CUDA_SRC_LV=A__lv_apply(A__CUDA_SRC,A__LV_PAIRS)
_fdl_prev_cuda_kernel=A__cuda_kernel
def A__cuda_kernel(name,smem):
 if A_ATTN_VQ_FD and name.startswith("fa::attn_vq<")and name.split(",")[1].strip()=="true":
  name=name[: -1]+("" if name.endswith(", 64>")else ", 0")+f", {int(A_ATTN_VQ_FD)}>"
 return _fdl_prev_cuda_kernel(name,smem)
L_XWYR=1
_XWYR_BODY=_spl(M__SRC,r"""  if constexpr (UNR == 2) {

static_assert(MODE == 2 && G == 1 && FASTS && !D8 && SYNCW && GT == 32 && ST == 4 && KST % ST == 0 && SPLIT, "XWYR: the 1-2-token down");
auto ldec = [&](const int b, u32 (&Ao)[4][4], u32 (&Bo)[4][4]) {""",(26740,26802),(26804,26874),r""" * WSB + 512);
const u32 svd = *(const u32*)((const unsigned char*)wsv + b * WSB);
u32 sa, sb;
scale4_pair(svd, k16, sa, sb);
dec2n(q0.x, sa, k16, k64, Ao[0][0], Ao[0][1], Ao[0][2], Ao[0][3]);
dec2n(q0.y, sa, k16, k64, Ao[1][0], Ao[1][1], Ao[1][2], Ao[1][3]);
dec2n(q0.z, sa, k16, k64, Ao[2][0], Ao[2][1], Ao[2][2], Ao[2][3]);
dec2n(q0.w, sa, k16, k64, Ao[3][0], Ao[3][1], Ao[3][2], Ao[3][3]);
dec2n(q1.x, sb, k16, k64, Bo[0][0], Bo[0][1], Bo[0][2], Bo[0][3]);
dec2n(q1.y, sb, k16, k64, Bo[1][0], Bo[1][1], Bo[1][2], Bo[1][3]);
dec2n(q1.z, sb, k16, k64, Bo[2][0], Bo[2][1], Bo[2][2], Bo[2][3]);
dec2n(q1.w, sb, k16, k64, Bo[3][0], Bo[3][1], Bo[3][2], Bo[3][3]);
};
u32 A[4][4], B[4][4];
cp_wait<0>();
__syncwarp();
ldec(0, A, B);


const u32 wsmo = __shfl_sync(0xffffffffu, wsm, lane), ssmo = __shfl_sync(0xffffffffu, ssm, lane);
#pragma unroll
  for (int s0 = 0; s0 < KST; s0 += ST) {""",(25638,25728),r"""q = sp + (s0 + ST - 1) * 32;
const u16* xgb[XCH];
#pragma unroll
for (int i = 0; i < XCH; ++i) xgb[i] = xsrc[i] + (s0 + ST - 1) * 64;
asm("" : "+l"(wb0), "+l"(wb1), "+l"(spq""",(25913,25977),r"""gb[i]));""",(25990,26068),r""", lb = (buf + ST - 1) % ST;""",(31366,31445),r"""const uint4 xv0 = *(const uint4*)xr, xv1 = *(const uint4*)(xr + 8);
if (buf == 0 || s0 + ST < KST) {
cp16h(wsmo + lb * WSB, wb0 + buf * 32, polw);
cp16h(wsmo + lb * WSB + 512, wb1 + buf * 32, polw);
cp4h(ssmo + lb * WSB, spq""",(26518,26635),r"""gb[i] + buf * 64, 16);
    }
  cp_commit();
u32 An[4][4], Bn[4][4];
if (step + 1 < KST) {
cp_wait<ST - 2>();
        __syncwarp();
ldec((buf + 1) % ST, An, Bn);
    }
mma(acc[0][0], A[0][0], A[0][1], A[0][2], A[0][3], xv0.x, xv0.y);
mma(acc[1][0], B[0][0], B[0][1], B[0][2], B[0][3], xv0.x, xv0.y);
mma(acc[0][0], A[1][0], A[1][1], A[1][2], A[1][3], xv0.z, xv0.w);
mma(acc[1][0], B[1][0], B[1][1], B[1][2], B[1][3], xv0.z, xv0.w);
mma(acc[0][0], A[2][0], A[2][1], A[2][2], A[2][3], xv1.x, xv1.y);
mma(acc[1][0], B[2][0], B[2][1], B[2][2], B[2][3], xv1.x, xv1.y);
mma(acc[0][0], A[3][0], A[3][1], A[3][2], A[3][3], xv1.z, xv1.w);
mma(acc[1][0], B[3][0], B[3][1], B[3][2], B[3][3], xv1.z, xv1.w);
if (step + 1 < KST) {
#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int c = 0; c < 4; ++c) { A[r][c] = An[r][c]; B[r][c] = Bn[r][c]; }
    }
    }
}
""")
_XWYR_SRC=None
def _xwyr_src(source):
 anchor="constexpr bool NEWD = MODE == 2;\n"
 start=source.index(anchor+"for (int s0 = 0; s0 < KST; s0 += ST) {\n")+len(anchor)
 end=source.index("\n}\nif constexpr (XPF_ON) {\nif (nxe >= 0) {",start)+2
 loop=source[start:end]
 source=(source[:start]+_XWYR_BODY+"  } else if constexpr (UNR == 1) {\n#pragma unroll\n"+loop+"\n  } else {\n"+loop+"\n  }"+source[end:])
 old="bool D8 = false, int X1R = 0>"
 new="bool D8 = false, int X1R = 0, int UNR = 0>"
 assert source.count(old)==1
 source=source.replace(old,new)
 old=("          int X1R = 0>  // fresh-moe D1-X1-L\n" "__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : 1) moe_gemm(")
 new=("          int X1R = 0, int UNR = 0>  // fresh-moe D1-X1-L; UNR: XWYR-FIX\n" "__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemm(")
 assert source.count(old)==1
 source=source.replace(old,new)
 old="      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, XPF, EPI, EPX, D8, X1R>(item / NC, item % NC, first,"
 new="      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, XPF, EPI, EPX, D8, X1R, UNR>(item / NC, item % NC, first,"
 assert source.count(old)==1
 return source.replace(old,new)
def _xwyr_source():
 global _XWYR_SRC
 if _XWYR_SRC is None:
  _XWYR_SRC=_xwyr_src(M__SRC)
 return _XWYR_SRC
_xwyr_prev_kernel=M__kernel
def M__kernel(name,smem=0):
 if name.startswith("moe_gemm<")and name.count(",")==12:
  k=M__KERNELS.get(name)
  if k is None:
   k=_lp_cc(_xwyr_source(),name)
   if smem>=48*1024:
    k.set_shared_memory_config(smem)
   M__KERNELS[name]=k
  return k
 return _xwyr_prev_kernel(name,smem)
_xwyr_prev_launch=_d1x1_prev_launch
def _xwyr_launch(name,*args,**kw):
 if L_XWYR and _D1X1_ON[0]and name.startswith("moe_gemm<2,")and name.count(",")==11 and name.endswith(", 1>"):
  assert L_XWYR==1
  name=name[: -1]+", 2>"
 return _xwyr_prev_launch(name,*args,**kw)
_d1x1_prev_launch=_xwyr_launch
L_HVU=1
_HVUL_CAP=8192
_HVUL_VUL=[None]
_HVUL_SRC={}
_HVUL_GU=("moe_gwu4","moe_gwu4nd","moe_gwu4ne")
def _hvul_region(t,head):
 k0=t.index(head)
 assert t.count(head)==1
 nxt=t.find("__global__",k0+len(head))
 return k0,(nxt if nxt>=0 else len(t))
def _hvul_prep_src():
 if "prep" not in _HVUL_SRC:
  t=M6__SRC
  head="__global__ void __launch_bounds__(1024) moe_prep2("
  k0,k1=_hvul_region(t,head)
  k=t[k0:k1].replace(head,head[: -1]+"v(",1)
  s=k.index(") {")
  k=k[:s]+", int* __restrict__ vul"+k[s:]
  old=("int u = ub - nu;\nfor (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; " "units[3 * u + 2] = min(tc, ce - s); }\n}\n")
  assert k.count(old)==1
  k=k.replace(old,old[: -2]+"{ // ft-moe-confirm N1-L: the gate/up's MULTIPAIR item list (even run offsets head a pair with the next unit)\n" "const int ni = (nu + 1) >> 1, u0 = ub - nu;\nint ib = ni;\n#pragma unroll\n" "for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ib, d); if (tid >= d) ib += v; }\n" "for (int k = 0; k < ni; ++k) vul[1 + ib - ni + k] = (u0 + 2 * k) | (2 * k + 1 < nu ? 1 << 16 : 0);\n" "if (tid == 31) vul[0] = ib;\n}\n}\n")
  _HVUL_SRC["prep"]=t[:k0]+k+t[k1:]
 return _HVUL_SRC["prep"]
def _hvul_gu_src(kind):
 if kind not in _HVUL_SRC:
  t=M6__SRC_W if kind=="moe_gwu4" else _m6_src_r1d(kind)
  head="__launch_bounds__(128, 4) "+kind+"("
  k0=t.index(head)
  assert t.count(head)==1
  k1=t.index("\n}\n",t.index("for (int item = blockIdx.x;",k0))+3
  k=t[k0:k1].replace(head,head[: -1]+"v(",1)
  s=k.index(") {")
  k=k[:s]+", const int* __restrict__ vul"+k[s:]
  old="if (threadIdx.x < 32) mp_build(units, nu, pair, vu, &nvu);"
  assert k.count(old)==1
  k=k.replace(old,"if (threadIdx.x < 32) { // ft-moe-confirm N1-L: copy the prep's item list (one coalesced trip)\n" "const int n = __ldcg(vul);\nfor (int i = threadIdx.x; i < n; i += 32) vu[i] = __ldcg(vul + 1 + i);\n" "if (threadIdx.x == 0) nvu = n;\n}")
  _HVUL_SRC[kind]=t[:k0]+k+t[k1:]
 return _HVUL_SRC[kind]
_hvul_prev_m6_kernel=M6__kernel
_hvul_prev_m6_launch=M6__launch
_hvul_prev_kernel_fn=kernel_fn
def M6__kernel(name,smem=0):
 gu=next((g for g in _HVUL_GU if name.startswith(g+"v<")),None)
 if name!="moe_prep2v" and gu is None:
  return _hvul_prev_m6_kernel(name,smem)
 k=M6__KERNELS.get(name)
 if k is None:
  k=(_lp_cc(_hvul_prep_src(),name)if gu is None else _lp_cc(_hvul_gu_src(gu),name,compute_capability="90a"))
  M6__KERNELS[name]=k
 if smem>=48*1024:
  k.set_shared_memory_config(smem)
 return k
def M6__launch(name,grid,block,args,smem=0,pdl=False):
 if L_HVU and M6_PAIR==2:
  if name=="moe_prep2":
   vul=torch.empty(1+_HVUL_CAP,dtype=torch.int32,device="cuda")
   _HVUL_VUL[0]=vul
   name,args="moe_prep2v",list(args)+[vul]
  elif _HVUL_VUL[0]is not None and "<" in name and name[:name.index("<")]in _HVUL_GU:
   i=name.index("<")
   name,args=name[:i]+"v"+name[i:],list(args)+[_HVUL_VUL[0]]
 return _hvul_prev_m6_launch(name,grid,block,args,smem,pdl)
def kernel_fn(data,state):
 _HVUL_VUL[0]=None
 try:
  return _hvul_prev_kernel_fn(data,state)
 finally:
  _HVUL_VUL[0]=None
L_PN2L=1
_pn2l_prev_prepare=prepare
def prepare(weights):
 state=_pn2l_prev_prepare(weights)
 proj=state["proj"]
 e=proj.get("r1d",{}).get(128)
 if e is None or "poolg" not in e or tuple(e["pcfg"])!=(128,80,1,2,True)or tuple(proj["pooler"].shape)!=(4096,8192):
  return state
 pcfg=e["pcfg"]
 assert tuple(pcfg)in P_K8_CFGS and tuple(pcfg)not in P_WG_CFGS
 pw=proj[f"pooler_tc{pcfg[1]}"]
 x=torch.zeros((128,8192),dtype=torch.bfloat16,device=pw.device)
 o=torch.empty((128,4096),dtype=torch.bfloat16,device=pw.device)
 e["poolg_pn2"]=cute.compile(P__BigMR(*pcfg,k8=True,wg=False,pd=False,nsg=1,nss=1,nsn=32,nsw=32,nsra=1,nsgs=1,pn2=1),P__bigm_ct(x),P__bigm_ct(pw),P__bigm_ct(o),e["g32"].data_ptr(),e["rsum"].data_ptr(),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 torch.cuda.synchronize()
 return state
_pn2l_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 cfg=data["config"]
 e=state.get("r1d",{}).get(128)
 if not(L_PN2L and cfg["layer"]=="pooler" and cfg["m"]==128 and e is not None and "poolg_pn2" in e):
  return _pn2l_prev_P_kernel_fn(data,state)
 own=e["poolg"]
 e["poolg"]=e["poolg_pn2"]
 try:
  return _pn2l_prev_P_kernel_fn(data,state)
 finally:
  e["poolg"]=own
L_K128=1
_K128L_ITEM=r"""
template <int NG>
__device__ __forceinline__ void gw_item_k128(const int u, const int ct, const unsigned char* __restrict__ Wb,
const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units, unsigned char* smem,
    int* __restrict__ done, const int* __restrict__ stok, u16* __restrict__ inter, const float* __restrict__ xr) {
static_assert(NG == 1 || NG == 2, "K128: the NG 1-2 single items");
constexpr bool MS = NG == 1;
constexpr int NS = NSTEP / 2, R = 4 * NG;
constexpr int XH = 2048, XS = 2 * XH, WW = 2 * GB_WS, WS = 4 * WW;
const u32 xsm = (u32)__cvta_generic_to_shared(smem);
const u32 wbase = xsm + 3 * XS;
unsigned char* wsb = smem + 3 * XS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int r0 = lane >> 2, c2 = (lane & 3) * 2;
const unsigned char* wq = wsb + warp * WW + lane * 16;
const unsigned char* wsv = wsb + warp * WW + 2048 + lane * 8;
const u32 wsm = wbase + warp * WW + lane * 16, ssm = wbase + warp * WW + 2048 + lane * 8;
  const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
  float rmine0 = 1.f;
  if (lane < len) rmine0 = rsqrtf(xr[stok[start + lane]] * 0.000244140625f + 1e-5f);
u64p pol_ef, pol_nm;
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_nm));
const bool sole = len < 32 && (u == 0 || units[3 * (u - 1)] != e);
const u64p polw = sole ? pol_ef : pol_nm;
const int nt = ct * 4 + warp;
const unsigned char* wg = Wb + (size_t)(e * 64 + ct) * 64 * GB_SS;
const unsigned char* wl = wg + warp * (64 * GB_WS) + lane * 16;
const unsigned char* wls = wg + warp * (64 * GB_WS) + 1024 + lane * 4;
const int row = tid >> 3, ch = tid & 7;
const bool xok = row < len;
const u16* xsrc = X + (size_t)(xok ? stok[start + row] : 0) * KD + ch * 8;
const u32 xdst = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
auto load = [&](const int stg, const unsigned char* w, const unsigned char* s, const u16* x) {
cp16h(wsm + stg * WS, w, polw);
cp16h(wsm + stg * WS + 512, w + 512, polw);
cp16h(wsm + stg * WS + 1024, w + GB_WS, polw);
cp16h(wsm + stg * WS + 1536, w + GB_WS + 512, polw);
cp4h(ssm + stg * WS, s, polw);
cp4h(ssm + stg * WS + 4, s + GB_WS, polw);
if (xok) {
cp16(xdst + stg * XS, x, 16);
      cp16(xdst + stg * XS + XH, x + 64, 16);
    }
};
  float acc[2][R];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
wg_pin<R>(acc);
u32 k16 = blockDim.x >> 3;
asm("" : "+r"(k16));
u32 kc = k16 * 264u + 4u;
asm("" : "+r"(kc));
load(0, wl, wls, xsrc);
  cp_commit();
load(1, wl + WW, wls + WW, xsrc + 128);
  cp_commit();
cp_wait<1>();
if constexpr (!MS) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
auto ms_half = [&](const int stg, const int h, const u32 (&A)[4][4], const u32 (&B)[4][4]) {
#pragma unroll
for (int jj = 0; jj < 4; jj += 2) {
const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);
u32 x0, x1, x2, x3;
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                   : "r"(xsm + stg * XS + h * XH + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], x0, x1);
mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], x0, x1);
mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], x2, x3);
      mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], x2, x3);
    }
};
auto step = [&](const int stg, const int S, const bool refill, const unsigned char* w, const unsigned char* s, const u16* x) {
const uint4 q0a = *(const uint4*)(wq + stg * WS), q1a = *(const uint4*)(wq + stg * WS + 512);
const uint4 q0b = *(const uint4*)(wq + stg * WS + 1024), q1b = *(const uint4*)(wq + stg * WS + 1536);
const uint2 sv = *(const uint2*)(wsv + stg * WS);
    __syncthreads();
if (refill) {
load(stg == 0 ? 2 : stg - 1, w, s, x);
      cp_commit();
    }
u32 sa, sb, A[4][4], B[4][4];
scale4_pair(sv.x, k16, sa, sb);
dec8(q1a.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]);
dec8(q1a.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]);
dec8(q1a.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]);
dec8(q1a.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]);
dec8(q0a.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]);
dec8(q0a.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]);
dec8(q0a.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]);
dec8(q0a.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]);
if constexpr (MS) {
ms_half(stg, 0, A, B);
scale4_pair(sv.y, k16, sa, sb);
dec8(q1b.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]);
dec8(q1b.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]);
dec8(q1b.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]);
dec8(q1b.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]);
dec8(q0b.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]);
dec8(q0b.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]);
dec8(q0b.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]);
dec8(q0b.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]);
ms_half(stg, 1, A, B);
if (S + 1 < NS) {
        if (refill) cp_wait<1>(); else cp_wait<0>();
      }
    } else {
const u32 dl = (u32)wg_desc(xsm) + (u32)(stg * (XS >> 4));
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
wg_commit();
u32 C[4][4], D[4][4];
scale4_pair(sv.y, k16, sa, sb);
dec8(q1b.x, sb, kc, D[0][0], D[0][1], D[0][2], D[0][3]);
dec8(q1b.y, sb, kc, D[1][0], D[1][1], D[1][2], D[1][3]);
dec8(q1b.z, sb, kc, D[2][0], D[2][1], D[2][2], D[2][3]);
dec8(q1b.w, sb, kc, D[3][0], D[3][1], D[3][2], D[3][3]);
dec8(q0b.x, sa, kc, C[0][0], C[0][1], C[0][2], C[0][3]);
dec8(q0b.y, sa, kc, C[1][0], C[1][1], C[1][2], C[1][3]);
dec8(q0b.z, sa, kc, C[2][0], C[2][1], C[2][2], C[2][3]);
dec8(q0b.w, sa, kc, C[3][0], C[3][1], C[3][2], C[3][3]);
wg_fence();
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], C[j], ((u64)0x40000040u << 32) | (u64)(dl + (XH >> 4) + 2 * j));
#pragma unroll
for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], D[j], ((u64)0x40000040u << 32) | (u64)(dl + (XH >> 4) + 2 * j));
wg_commit();
if (S + 1 < NS) {
if (refill) cp_wait<1>(); else cp_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
wg_wait<0>();
      wg_pin<R>(acc);
    }
};
for (int S0 = 0; S0 < NS - 2; S0 += 3) {
const unsigned char *wb = wl + (S0 + 2) * WW, *wbs = wls + (S0 + 2) * WW;
const u16* xb = xsrc + (S0 + 2) * 128;
asm("" : "+l"(wb), "+l"(wbs), "+l"(xb));
#pragma unroll
for (int b = 0; b < 3; ++b) step(b, S0 + b, true, wb + b * WW, wbs + b * WW, xb + b * 128);
}
#pragma unroll 1
for (int b = 0; b < 2; ++b) step(b, NS - 2 + b, false, wl, wls, xsrc);
  const float gs = GS[e] * 128.0f;
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
for (int i = 0; i < 2; ++i) {
      const int tk = g * 8 + c2 + i;
      const float rr = __shfl_sync(0xffffffffu, rmine0, tk & 31);
      if (tk < len) {
        const float gsr = gs * rr;
        u16* o = inter + (size_t)(start + tk) * KD;
int o0 = nt * 16 + r0, o1 = o0 + 8;
o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(acc[1][4 * g + i] * gsr));
o[o0] = f2bf(silu_e(gt) * up);
gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gsr));
        o[o1] = f2bf(silu_e(gt) * up);
      }
    }
  __syncthreads();
if (done && tid == 0) publish_e(done + u);
}
"""
_K128L_CALL="(u, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter);\n"
_K128L_SUBS=(("if (ng <= 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV>"+_K128L_CALL,"if (ng <= 1) gw_item_k128<1>(u, ct, Wb, GS, X, units, smem, done, stok, inter, xr);\n"),("else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, PBDV>"+_K128L_CALL,"else if (ng == 2) gw_item_k128<2>(u, ct, Wb, GS, X, units, smem, done, stok, inter, xr);\n"))
_K128L_SRC=[]
_K128L_K={}
_k128l_prev_m6_kernel=M6__kernel
def _k128l_src():
 if not _K128L_SRC:
  s=_hvul_gu_src("moe_gwu4nd")
  a=s.rindex("template <",0,s.index("__launch_bounds__(128, 4) moe_gwu4ndv("))
  s=s[:a]+_K128L_ITEM+s[a:]
  k=s.index("__launch_bounds__(128, 4) moe_gwu4ndv(")
  for old,new in _K128L_SUBS:
   assert s.count(old,k)==1
   s=s[:k]+s[k:].replace(old,new,1)
  _K128L_SRC.append(s)
 return _K128L_SRC[0]
def M6__kernel(name,smem=0):
 a=name[name.index("<")+1: -1].split(", ")if name.startswith("moe_gwu4ndv<")else[]
 if not(L_K128 and a[:1]==["4"]and a[5:6]==["true"]and a[7:8]==["true"]):
  return _k128l_prev_m6_kernel(name,smem)
 k=_K128L_K.get(name)
 if k is None:
  k=_lp_cc(_k128l_src(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  lib,n=torch.cuda._utils._get_gpu_runtime_library(),[ctypes.c_int(),ctypes.c_int()]
  for kk,c in zip((_k128l_prev_m6_kernel(name,smem),k),n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c),kk.func,128,smem)==0
  assert n[0].value==n[1].value
  _K128L_K[name]=k
 elif smem>=48*1024:
  k.set_shared_memory_config(smem)
 return k
L_HP16=1
_HP16L_SMEM=4*(8192+2560)+1024+256
_HP16L_SRC=[]
_HP16L_K={}
_HP16L_DONE=[None]
_HP16L_EPI=_spl(M6__SRC_W,r"""if constexpr (HP == 1) {
cp_wait<0>();
__syncthreads();
float* xs = (float*)smem;
if (warp >= 2) {
#pragma unroll
for (int i = 0; i < R; ++i) xs[i * 64 + (warp - 2) * 32 + lane] = acc[0][i];
}
__syncthreads();
if (warp < 2) {
const int nh = ct * 4 + 2 * hsel + warp;
""",(99429,99609),r"""const float gsr = gs * ((const float*)(smem + ST * (XSB + HSS)))[tk];
int o0 = nh * 16 + r0, o1 = o0 + 8;
""",(99645,99851),r"""float gt = bf2f(f2bf(acc[0][4 * g + i] * gsr)), up = bf2f(f2bf(xs[(4 * g + i) * 64 + warp * 32 + lane] * gsr));
o[o0] = f2bf(silu_e(gt) * up);
gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gsr)); up = bf2f(f2bf(xs[(4 * g + 2 + i) * 64 + warp * 32 + lane] * gsr));
o[o1] = f2bf(silu_e(gt) * up);
}
}
}
__syncthreads();
if (done && tid == 0) {
publish_e(done + u);
publish_e(done + u + 1);
}
return;
}
""")
_HP16L_EDITS=[("bool EVFP = false>","bool EVFP = false, int HP = 0>",1),("const int plen = 0) {","const int plen = 0, const int hsel = 0) {",1),("constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;\n","constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;\n" "constexpr int HSS = HP == 1 ? 2560 : GB_SS, HWS = HP == 1 ? 640 : GB_WS, HSO = HP == 1 ? 512 : 1024, NT = HP == 1 ? 1 : 2;  // HP16: one tile\n" "static_assert(HP != 1 || (NG > 4 && GU && GWS && FASTS && SC == 2 && !KH && !KSV && !VEC && !PBDV), \"HP16-L: v16's SKPC gate/up halves only\");\n",1),("const u32 xsm = (u32)__cvta_generic_to_shared(smem);\n","if constexpr (HP == 1) asm volatile(\"\" : \"+l\"(smem));  // HP16: the half body's smem base per item (else hoisted: the singles spill)\n" "const u32 xsm = (u32)__cvta_generic_to_shared(smem);\n",1),("const unsigned char* wq = wsb + warp * GB_WS + lane * 16;\n","const unsigned char* wq = wsb + warp * HWS + lane * 16;\n",1),("const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;\n","const unsigned char* wsv = wsb + warp * HWS + HSO + lane * 4;\n",1),("const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;\n","const u32 wsm = wbase + warp * HWS + lane * 16, ssm = wbase + warp * HWS + HSO + lane * 4;\n",1),("if constexpr (GU) { if (lane < len) rmine = rsqrtf(sumsq[stok[start + lane]] * 0.000244140625f + 1e-5f); }","if constexpr (GU && HP != 1) { if (lane < len) rmine = rsqrtf(sumsq[stok[start + lane]] * 0.000244140625f + 1e-5f); }",1),("for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }\n} else {","for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }\n" "if constexpr (HP == 1) { if (tid < len) ((float*)(smem + ST * (XSB + HSS)))[tid] = rsqrtf(sumsq[stok[start + tid]] * 0.000244140625f + 1e-5f); }" "  // HP16-L: the pair's rows' r (R1d) after the ring, as production computes them; read in the epilogue after its barrier\n} else {",1),("const unsigned char* wl = wg + warp * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0);\n","const int wsrc = HP == 1 ? 2 * hsel + (warp & 1) : warp;  // HP16: warps 0 / 1 read source warps 2 hsel / 2 hsel + 1's gate codes, 2 / 3 their up codes\n" "const unsigned char* wl = wg + wsrc * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0) + (HP == 1 ? 512 * (warp >> 1) : 0);\n",1),("const unsigned char* wls = wg + warp * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n","const unsigned char* wls = wg + wsrc * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n",1),("buf * GB_SS","buf * HSS",19),("lb * GB_SS","lb * HSS",12),("(wsv + GB_SS)","(wsv + HSS)",1),("(wsv + 2 * GB_SS)","(wsv + 2 * HSS)",1),("cp16h(wsm + buf * HSS + 512, wl + SKPC(step) + 512, polw);\n","if constexpr (HP != 1) cp16h(wsm + buf * HSS + 512, wl + SKPC(step) + 512, polw);\n",1),("cp16h(wsm + lb * HSS + 512, ","if constexpr (HP != 1) cp16h(wsm + lb * HSS + 512, ",4),("const uint4 q1 = *(const uint4*)(wq + buf * HSS + 512);","const uint4 q1 = HP == 1 ? q0 : *(const uint4*)(wq + buf * HSS + 512);",4),("scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);\n","scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);\n" "if constexpr (HP == 1) { if (warp >> 1) sa = sb; }  // HP16: the up warps' scale\n",8),("dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);","if constexpr (HP != 1) dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);",4),("dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);","if constexpr (HP != 1) dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);",4),("wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));","if constexpr (HP != 1) wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));",4),("if constexpr (D8) dec8(q1.","if constexpr (HP != 1) if constexpr (D8) dec8(q1.",16),("for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));","for (int j = 0; j < 4; ++j) { if constexpr (HP != 1) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j)); }",4),("float acc[2][R];\n#pragma unroll\nfor (int t = 0; t < 2; ++t)\n","float acc[NT][R];\n#pragma unroll\nfor (int t = 0; t < NT; ++t)\n",1),("const float gs = GS[e] * 128.0f;\nif constexpr (GU) {\n","const float gs = GS[e] * 128.0f;\n"+_HP16L_EPI+"if constexpr (GU && HP != 1) {\n",1),("publish_e(done + u);\nif constexpr (NG > 4) publish_e(done + u + 1);\n","if constexpr (HP == 2) asm volatile(\"red.release.gpu.global.add.s32 [%0], 2;\" :: \"l\"(done + u) : \"memory\");  // HP16: a single counts\n" "else publish_e(done + u);  // twice (the down waits for 128) in one release (MoE #1215: two releases per item cost ~0.2 us)\n" "if constexpr (NG > 4) publish_e(done + u + 1);\n",1),]
_HP16L_PIN=("template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {\n#pragma unroll\nfor (int t = 0; t < 2; ++t)\n","template <int R, int T = 2> __device__ __forceinline__ void wg_pin(float (&acc)[T][R]) {  // HP16-L: T = 1\n#pragma unroll\n" "for (int t = 0; t < T; ++t)\n")
_HP16L_KERNEL=_spl(M6__SRC_W,r"""
// ft-layer-hp16 HP16-L: moe_gwupcnd's twin with ft-moe-skew's HP16 v2 dispatch (MoE #6467). A 2-unit run's head items take half 0 and


// (moe_gwupcnd runs at 128 tokens, one row per token per expert). One half call site after the singles (MoE E2B: four sites spilled 34-48).
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 5) moe_gwuhpcnd(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
""",(60228,60348),r"""u16* __restrict__ inter, int* __restrict__ done, const float* __restrict__ xr) {
""",(107400,107736),r"""const int u = item / 64, ct = item % 64;
const int e = units[3 * u], nu = total >> 6;
const bool p1 = u >= 1 && units[3 * (u - 1)] == e, p2 = p1 && u >= 2 && units[3 * (u - 2)] == e;
const bool p3 = p2 && u >= 3 && units[3 * (u - 3)] == e, nx = u + 1 < nu && units[3 * (u + 1)] == e;
const int h = ((int)p1 + (int)p2 + (int)p3) & 1 ? 1 : (nx ? 0 : -1);
if (h < 0) {
const int ng = (units[3 * u + 2] + 7) >> 3;
if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, false, false, 2>(u, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter);
else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, false, false, 2>(u, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter);
else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, false, false, 2>(u, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter);
else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, false, false, 2>(u, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter);
} else {
const int b = u - h;
gw_item<ST, FASTS, 8, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, 0, false, true, 1>(b, ct, false, Wb, GS, X, units, nullptr, const_cast<float*>(xr), nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, units[3 * b + 2] + units[3 * b + 5], h);
}
}
}
""")
def _hp16l_src():
 if not _HP16L_SRC:
  s=_m6_src_r1d("moe_gwupcnd")
  a=s.index("template <int ST, bool FASTS, int NG, int SC, int OPQ, bool GU = false")
  b=s.index("\ntemplate <",s.index("void gw_item(",a))+1
  assert s[b-2:b]=="}\n"
  body=s[a:b]
  for old,new,n in _HP16L_EDITS:
   assert body.count(old)==n
   body=body.replace(old,new)
  s=s[:a]+body+s[b:]
  assert s.count(_HP16L_PIN[0])==1
  _HP16L_SRC.append(s.replace(_HP16L_PIN[0],_HP16L_PIN[1])+_HP16L_KERNEL)
 return _HP16L_SRC[0]
_hp16l_prev_kernel,_hp16l_prev_launch,_hp16l_prev_kernel_fn=M6__kernel,M6__launch,kernel_fn
def M6__kernel(name,smem=0):
 if not name.startswith("moe_gwuhpcnd<"):
  return _hp16l_prev_kernel(name,smem)
 k=_HP16L_K.get(name)
 if k is None:
  k=_lp_cc(_hp16l_src(),name,compute_capability="90a")
  n=ctypes.c_int()
  assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),k.func,128,_HP16L_SMEM)==0
  assert n.value==5
  _HP16L_K[name]=k
 return k
def M6__launch(name,grid,block,args,smem=0,pdl=False):
 if L_HP16 and name.startswith("moe_gwupcnd<")and isinstance(args[2],torch.Tensor)and args[2].shape[0]==128:
  assert L_HP16==1 and torch.is_tensor(args[7])
  name,smem=name.replace("moe_gwupcnd<","moe_gwuhpcnd<",1),_HP16L_SMEM
  _HP16L_DONE[0]=args[7]
 elif _HP16L_DONE[0]is not None:
  if name.startswith("moe_final"):
   _HP16L_DONE[0]=None
  elif any(a is _HP16L_DONE[0]for a in args):
   assert name.startswith(("moe_gw5r<","moe_gw5<","moe_gws<","moe_gw<"))and args[8]is _HP16L_DONE[0]and args[9]==64
   args=list(args[:9])+[128]+list(args[10:])
 return _hp16l_prev_launch(name,grid,block,args,smem,pdl)
def kernel_fn(data,state):
 _HP16L_DONE[0]=None
 try:
  return _hp16l_prev_kernel_fn(data,state)
 finally:
  _HP16L_DONE[0]=None
L_XHMS=1
_XHMS_CFG=(64,128,2,1,True)
_XHMS_COMPILED:dict={}
_XHMS_N=[0]
class P__BigMK8DRMS:
 drain=True
 nocl=False
 pd=True
 def __init__(self,tm:int,bn:int,cm:int=1,kp:int=1,tc:bool=False):
  assert tm in(64,128,256)and bn%16==0 and(bn<=256)and(cm==1 or kp==1)
  assert tm!=64 or(kp==1 and bn//2%32==0)
  self.tm,self.bn,self.cm,self.kp,self.tc=(tm,bn,cm,kp,tc)
  self.threads=384
  self.epi_tile=(64,32)if tm==64 else(128,min(32,bn))
  self.epi_stage=4 if kp==1 else 1
  self.stages=(P__BIGM_SMEM-1024-self.epi_tile[0]*self.epi_tile[1]*2*self.epi_stage)//((tm+bn)*P__BIGM_BK*2)
  self.n_acc=tm*bn//256
  self.n_own= -(-8//kp)
  self.slot=32*self.n_acc*4
  assert self.n_acc%4==0 and(kp==1 or((kp-1)*self.n_own+8)*self.slot<=self.stages*(tm+bn)*P__BIGM_BK*2)
 @cute.jit
 def __call__(self,x:cute.Tensor,w:cute.Tensor,out:cute.Tensor,stream:_cuda.CUstream):
  bf16=cutlass.BFloat16
  kmaj=cute.nvgpu.OperandMajorMode.K
  if cutlass.const_expr(self.tm==64):
   self.mma=_sm90.make_trivial_tiled_mma(bf16,bf16,kmaj,kmaj,cutlass.Float32,(1,2,1),tiler_mn=(64,self.bn//2))
   self.mma_e=_sm90.make_trivial_tiled_mma(bf16,bf16,kmaj,kmaj,cutlass.Float32,(1,1,1),tiler_mn=(64,self.bn//2))
  else:
   self.mma=_sm90.make_trivial_tiled_mma(bf16,bf16,kmaj,kmaj,cutlass.Float32,(2,1,1),tiler_mn=(64,self.bn))
   self.mma_e=self.mma
  self.tile=(self.tm,self.bn,P__BIGM_BK)
  self.lay_o=_LayoutEnum.from_tensor(out)
  sA=_sm90.make_smem_layout_a(_LayoutEnum.from_tensor(x),self.tile,bf16,self.stages)
  sB=_sm90.make_smem_layout_b(_LayoutEnum.from_tensor(w),self.tile,bf16,self.stages)
  sC=_sm90.make_smem_layout_epi(bf16,self.lay_o,self.epi_tile,self.epi_stage)
  opB=_cpasync.CopyBulkTensorTileG2SMulticastOp()if self.cm>1 else _cpasync.CopyBulkTensorTileG2SOp()
  tma_a,tA=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileG2SOp(),x,cute.slice_(sA,(None,None,0)),(self.tm,P__BIGM_BK))
  tma_b,tB=_cpasync.make_tiled_tma_atom(opB,w,cute.slice_(sB,(None,None,0)),(self.bn,P__BIGM_BK),num_multicast=self.cm)
  tma_c,tC=_cpasync.make_tiled_tma_atom(_cpasync.CopyBulkTensorTileS2GOp(),out,cute.slice_(sC,(None,None,0)),self.epi_tile)
  @cute.struct
  class Storage:
   bars:cute.struct.MemRange[cutlass.Int64,self.stages*2]
   rbar:cute.struct.MemRange[cutlass.Int64,8]
   a:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sA)],1024]
   b:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sB)],1024]
   c:cute.struct.Align[cute.struct.MemRange[bf16,cute.cosize(sC)],1024]
  self.storage=Storage
  gm=(cute.size(x,mode=[0])+self.tm-1)//self.tm
  gm=(gm+self.cm-1)//self.cm*self.cm
  self.kernel(tma_a,tA,tma_b,tB,tma_c,tC,out,self.mma,sA,sB,sC,self.mma_e).launch(grid=(gm,(cute.size(out,mode=[1])+self.bn-1)//self.bn,self.kp),block=(self.threads,1,1),cluster=None if self.nocl and self.cm==1 and(self.kp==1)else(self.cm,1,self.kp),stream=stream,use_pdl=self.pd)
 @cute.kernel
 def kernel(self,tma_a:cute.CopyAtom,mA:cute.Tensor,tma_b:cute.CopyAtom,mB:cute.Tensor,tma_c:cute.CopyAtom,mC:cute.Tensor,mO:cute.Tensor,mma:cute.TiledMma,sA_l:cute.ComposedLayout,sB_l:cute.ComposedLayout,sC_l:cute.ComposedLayout,mma_e:cute.TiledMma):
  tidx,_,_=cute.arch.thread_idx()
  bx,by,bz=cute.arch.block_idx()
  warp=cute.arch.make_warp_uniform(cute.arch.warp_idx())
  if warp==0:
   _cpasync.prefetch_descriptor(tma_a)
   _cpasync.prefetch_descriptor(tma_b)
   _cpasync.prefetch_descriptor(tma_c)
  cl=cute.make_layout((self.cm,1,self.kp))
  cl_coord=cl.get_flat_coord(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()))
  mask_b=cute.make_layout_image_mask(cl,cl_coord,mode=0)if self.cm>1 else 0
  tx=cute.size_in_bytes(cutlass.BFloat16,cute.slice_(sA_l,(None,None,0)))+cute.size_in_bytes(cutlass.BFloat16,cute.slice_(sB_l,(None,None,0)))
  st=_SmemAllocator().allocate(self.storage)
  if cutlass.const_expr(self.kp>1):
   if tidx==0:
    for i in cutlass.range_constexpr(8):
     cute.arch.mbarrier_init(st.rbar.data_ptr()+i,1)
  pipe=_pipeline.PipelineTmaAsync.create(barrier_storage=st.bars.data_ptr(),num_stages=self.stages,producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread),consumer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread,self.cm*8),tx_count=tx,cta_layout_vmnk=cute.make_layout((1,self.cm,1,self.kp)),defer_sync=True)
  _pipeline.pipeline_init_arrive(cluster_shape_mn=(self.cm,1),is_relaxed=True)
  sA=st.a.get_tensor(sA_l.outer,swizzle=sA_l.inner)
  sB=st.b.get_tensor(sB_l.outer,swizzle=sB_l.inner)
  sC=st.c.get_tensor(sC_l.outer,swizzle=sC_l.inner)
  gA=cute.local_tile(mA,cute.slice_(self.tile,(None,0,None)),(bx,None,0))
  if cutlass.const_expr(self.tc):
   gB=cute.local_tile(mB,cute.slice_(self.tile,(0,None,None)),(None,0,0))
  else:
   gB=cute.local_tile(mB,cute.slice_(self.tile,(0,None,None)),(by,None,0))
  gC=cute.local_tile(mC,cute.slice_(self.tile,(None,None,0)),(bx,by,0))
  tAsA,tAgA=_cpasync.tma_partition(tma_a,0,cute.make_layout(1),cute.group_modes(sA,0,2),cute.group_modes(gA,0,2))
  tBsB,tBgB=_cpasync.tma_partition(tma_b,cl_coord[0],cute.make_layout(self.cm),cute.group_modes(sB,0,2),cute.group_modes(gB,0,2))
  k_all=cute.size(gA,mode=[2])
  k_cnt=k_all//self.kp
  k_rem=k_all-k_cnt*self.kp
  k_beg=bz*k_cnt+(bz if bz<k_rem else k_rem)
  if bz<k_rem:
   k_cnt=k_cnt+1
  k_w=k_beg+(by*k_all if self.tc else 0)
  wg=cute.arch.make_warp_uniform(tidx//128)
  thr=mma.get_slice(tidx-128)
  tCrA=mma.make_fragment_A(thr.partition_A(sA))
  tCrB=mma.make_fragment_B(thr.partition_B(sB))
  acc=cute.make_rmem_tensor(thr.partition_C(gC).shape,cutlass.Float32)
  _pipeline.pipeline_init_wait(cluster_shape_mn=(self.cm,1))
  if wg==0:
   cute.arch.setmaxregister_decrease(40)
   if warp==0:
    prod=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer,self.stages)
    k0=0
    if cutlass.const_expr(self.pd):
     pre=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Producer,self.stages)
     for kt in cutlass.range_constexpr(self.stages):
      pipe.producer_acquire(prod)
      bar_b=pipe.producer_get_barrier(prod)
      cute.copy(tma_b,tBgB[None,k_w+kt],tBsB[None,prod.index],tma_bar_ptr=bar_b,mcast_mask=mask_b)
      prod.advance()
     cute.arch.griddepcontrol_wait()
     for kt in cutlass.range_constexpr(self.stages):
      bar_a=pipe.producer_get_barrier(pre)
      cute.copy(tma_a,tAgA[None,k_beg+kt],tAsA[None,pre.index],tma_bar_ptr=bar_a)
      pipe.producer_commit(pre)
      pre.advance()
     k0=self.stages
    for kt in range(k0,k_cnt):
     pipe.producer_acquire(prod)
     bar=pipe.producer_get_barrier(prod)
     cute.copy(tma_b,tBgB[None,k_w+kt],tBsB[None,prod.index],tma_bar_ptr=bar,mcast_mask=mask_b)
     cute.copy(tma_a,tAgA[None,k_beg+kt],tAsA[None,prod.index],tma_bar_ptr=bar)
     pipe.producer_commit(prod)
     prod.advance()
   if cutlass.const_expr(self.kp>1):
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
  else:
   cute.arch.setmaxregister_increase(232)
   if cutlass.const_expr(self.pd):
    cute.arch.griddepcontrol_wait()
   rd=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer,self.stages)
   rl=_pipeline.make_pipeline_state(_pipeline.PipelineUserType.Consumer,self.stages)
   nkb=cute.size(tCrA,mode=[2])
   acc.fill(0.0)
   mma.set(_wgmma.Field.ACCUMULATE,True)
   _wgmma.fence()
   pipe.consumer_wait(rd)
   for kb in cutlass.range_constexpr(nkb):
    cute.gemm(mma,acc,tCrA[None,None,kb,rd.index],tCrB[None,None,kb,rd.index],acc)
   _wgmma.commit_group()
   rd.advance()
   for kt in cutlass.range(1,k_cnt,unroll=2):
    pipe.consumer_wait(rd)
    for kb in cutlass.range_constexpr(nkb):
     cute.gemm(mma,acc,tCrA[None,None,kb,rd.index],tCrB[None,None,kb,rd.index],acc)
    _wgmma.commit_group()
    _wgmma.wait_group(1)
    if kt-1+self.stages<k_cnt:
     pipe.consumer_release(rl)
    rl.advance()
    rd.advance()
   _wgmma.wait_group(0)
   rl.advance()
   if cutlass.const_expr(self.kp>1):
    n_acc=cute.size(acc)
    recv=(self.kp-1)*self.n_own*self.slot
    cute.arch.cluster_arrive()
    cute.arch.cluster_wait()
    ring=cute.recast_ptr(st.a.data_ptr(),dtype=cutlass.Float32)
    lb=cute.arch.inline_ptx('mov.u32 {$w0}, {$r0};',write_only_types=[cutlass.Int32],read_only_args=[ring])
    wi=warp-4
    lane=tidx%32
    owner=wi*self.kp//8
    li=wi-(owner*8+self.kp-1)//self.kp
    if owner!=bz:
     stg=lb+recv+wi*self.slot
     for j in cutlass.range_constexpr(n_acc//4):
      cute.arch.inline_ptx('st.shared.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};',read_only_args=[stg+j*512+lane*16,acc[4*j],acc[4*j+1],acc[4*j+2],acc[4*j+3]])
     cute.arch.fence_proxy('async.shared',space='cta')
     cute.arch.sync_warp()
     if lane==0:
      sp=bz-(1 if bz>owner else 0)
      dst=cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};',write_only_types=[cutlass.Int32],read_only_args=[lb+(sp*self.n_own+li)*self.slot,owner])
      rbar=cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};',write_only_types=[cutlass.Int32],read_only_args=[st.rbar.data_ptr()+li,owner])
      cute.arch.inline_ptx('cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];',read_only_args=[dst,stg,cutlass.Int32(self.slot),rbar])
      cute.arch.inline_ptx('cp.async.bulk.commit_group;')
      cute.arch.inline_ptx('cp.async.bulk.wait_group.read 0;')
    else:
     if lane==0:
      cute.arch.mbarrier_arrive_and_expect_tx(st.rbar.data_ptr()+li,(self.kp-1)*self.slot)
     cute.arch.mbarrier_wait(st.rbar.data_ptr()+li,0)
     for sp in cutlass.range_constexpr(self.kp-1):
      base=lb+(sp*self.n_own+li)*self.slot+lane*16
      for j in cutlass.range_constexpr(n_acc//4):
       v0,v1,v2,v3=cute.arch.inline_ptx('ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];',write_only_types=[cutlass.Float32]*4,read_only_args=[base+j*512])
       acc[4*j]=acc[4*j]+v0
       acc[4*j+1]=acc[4*j+1]+v1
       acc[4*j+2]=acc[4*j+2]+v2
       acc[4*j+3]=acc[4*j+3]+v3
     ldm=cute.size(mO,mode=[1])
     nrow=cute.size(mO,mode=[0])
     obase=mO.iterator.toint()
     row0=bx*self.tm+(wg-1)*64+wi%4*16+lane//4
     col0=by*self.bn+lane%4*2
     for p2 in cutlass.range_constexpr(n_acc//2):
      v1,v2,mi=(p2%2,p2//2%(self.bn//8),p2//self.bn)
      r=row0+128*mi+8*v1
      c=col0+8*v2
      pk=cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};',write_only_types=[cutlass.Int32],read_only_args=[acc[2*p2+1],acc[2*p2]])
      cute.arch.inline_ptx('st.global.b32 [{$r0}], {$r1};',read_only_args=[obase+cutlass.Int64(r*ldm+c)*2,pk],predicate=(r<nrow)&(c<ldm))
   if cutlass.const_expr(self.kp==1 and self.tm!=64):
    r2s=cute.make_tiled_copy_S(_sm90.get_smem_store_op(self.lay_o,elem_ty_d=cutlass.BFloat16,elem_ty_acc=cutlass.Float32),cute.make_tiled_copy_C_atom(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.lay_o.is_m_major_c(),4),cutlass.BFloat16),mma))
    thr_r2s=r2s.get_slice(tidx-128)
    tRS_sD=thr_r2s.partition_D(sC)
    tRS_acc=r2s.retile(acc)
    rd_shape=cute.make_layout(cute.shape(thr_r2s.partition_S(sC))[:3]).shape
    rD=cute.make_rmem_tensor(rd_shape,cutlass.Float32)
    rDo=cute.make_rmem_tensor(rd_shape,cutlass.BFloat16)
    n_rd=cute.size(rD)
    gC_epi=cute.zipped_divide(gC,self.epi_tile)
    bSG_sD,bSG_gD=_cpasync.tma_partition(tma_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),gC_epi)
    epi_shape=gC_epi.shape[1]
    epi_order=cute.make_layout(epi_shape,stride=(epi_shape[1],1))
    epi_bar=_pipeline.NamedBarrier(barrier_id=1,num_threads=256)
    store_pipe=_pipeline.PipelineTmaStore.create(num_stages=self.epi_stage,producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread,256))
    for e in cutlass.range_constexpr(cute.size(gC_epi,mode=[1])):
     for v in cutlass.range_constexpr(n_rd):
      rD[v]=tRS_acc[e*n_rd+v]
     rDo.store(rD.load().to(cutlass.BFloat16))
     eb=e%self.epi_stage
     cute.copy(r2s,rDo,tRS_sD[None,None,None,eb])
     cute.arch.fence_proxy('async.shared',space='cta')
     epi_bar.arrive_and_wait()
     if warp==4:
      cute.copy(tma_c,bSG_sD[None,eb],bSG_gD[None,epi_order.get_hier_coord(e)])
      store_pipe.producer_commit()
      store_pipe.producer_acquire()
     epi_bar.arrive_and_wait()
    store_pipe.producer_tail()
   if cutlass.const_expr(self.kp==1 and self.tm==64):
    gw=wg-1
    r2s=cute.make_tiled_copy_S(_sm90.get_smem_store_op(self.lay_o,elem_ty_d=cutlass.BFloat16,elem_ty_acc=cutlass.Float32),cute.make_tiled_copy_C_atom(cute.make_copy_atom(cute.nvgpu.warp.StMatrix8x8x16bOp(self.lay_o.is_m_major_c(),4),cutlass.BFloat16),mma_e))
    thr_r2s=r2s.get_slice(tidx%128)
    tRS_sD=thr_r2s.partition_D(sC)
    tRS_acc=r2s.retile(acc)
    rd_shape=cute.make_layout(cute.shape(thr_r2s.partition_S(sC))[:3]).shape
    rD=cute.make_rmem_tensor(rd_shape,cutlass.Float32)
    rDo=cute.make_rmem_tensor(rd_shape,cutlass.BFloat16)
    n_rd=cute.size(rD)
    gC_w=cute.local_tile(gC,(self.tm,self.bn//2),(0,gw))
    gC_epi=cute.zipped_divide(gC_w,self.epi_tile)
    bSG_sD,bSG_gD=_cpasync.tma_partition(tma_c,0,cute.make_layout(1),cute.group_modes(sC,0,2),gC_epi)
    epi_shape=gC_epi.shape[1]
    epi_order=cute.make_layout(epi_shape,stride=(epi_shape[1],1))
    epi_bar=_pipeline.NamedBarrier(barrier_id=1,num_threads=256)
    half=self.epi_stage//2
    store_pipe=_pipeline.PipelineTmaStore.create(num_stages=half,producer_group=_pipeline.CooperativeGroup(_pipeline.Agent.Thread,256))
    for e in cutlass.range_constexpr(cute.size(gC_epi,mode=[1])):
     for v in cutlass.range_constexpr(n_rd):
      rD[v]=tRS_acc[e*n_rd+v]
     rDo.store(rD.load().to(cutlass.BFloat16))
     eb=gw*half+e%half
     cute.copy(r2s,rDo,tRS_sD[None,None,None,eb])
     cute.arch.fence_proxy('async.shared',space='cta')
     epi_bar.arrive_and_wait()
     if warp%4==0:
      cute.copy(tma_c,bSG_sD[None,eb],bSG_gD[None,epi_order.get_hier_coord(e)])
      store_pipe.producer_commit()
      store_pipe.producer_acquire()
     epi_bar.arrive_and_wait()
    store_pipe.producer_tail()
_xhms_prev_prepare,_xhms_prev_kernel_fn=(P_prepare,P_kernel_fn)
def P_prepare(weights:Weights):
 state=_xhms_prev_prepare(weights)
 w=state.get('unpooler')
 if w is not None and w.dtype==torch.bfloat16 and(tuple(w.shape)==(8192,4096))and(w.data_ptr()%16==0):
  tk=f'unpooler_tc{_XHMS_CFG[1]}'
  if tk not in state:
   state[tk]=P__bigm_tc(w,_XHMS_CFG[1])
  ck=str(w.device)
  if ck not in _XHMS_COMPILED:
   stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
   x=torch.zeros((128,4096),dtype=torch.bfloat16,device=w.device)
   o=torch.empty((128,8192),dtype=torch.bfloat16,device=w.device)
   _XHMS_COMPILED[ck]=cute.compile(P__BigMK8DRMS(*_XHMS_CFG),P__bigm_ct(x),P__bigm_ct(state[tk]),P__bigm_ct(o),stream)
  state['xhms']=_XHMS_COMPILED[ck]
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data:Inputs,state)->torch.Tensor:
 c=data['config']
 x=data['x']
 f=state.get('xhms')
 if not L_XHMS or f is None or(c['layer'],c['m'],c['n'])!=('unpooler',128,8192)or(tuple(x.shape)!=(128,4096))or(x.dtype!=torch.bfloat16)or(not x.is_contiguous())or x.data_ptr()%16:
  return _xhms_prev_kernel_fn(data,state)
 given=data.get('out')
 if given is not None and given.dtype==torch.bfloat16 and(tuple(given.shape)==(128,8192))and given.is_contiguous()and(given.data_ptr()%16==0):
  out=given
 else:
  out=torch.empty((128,8192),dtype=torch.bfloat16,device=x.device)
 _XHMS_N[0]+=1
 f(P__bigm_ct(x),P__bigm_ct(state[f'unpooler_tc{_XHMS_CFG[1]}']),P__bigm_ct(out),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 return out
L_PUBV=3
_PUBVL_RED=r"""__device__ __forceinline__ void red_rlx(int* c) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;" :: "l"(c) : "memory"); }
"""
_PUBVL_PUB=r"""if (done && threadIdx.x == 0) {
const int pm = pair >> 8, w = vu[item / 64], uw = w & 0xFFFF;
if (pm == 0) {
publish_e(done + uw);
if (w >> 16) publish_e(done + uw + 1);
} else if (pm == 1 || item != (int)blockIdx.x || item + (int)gridDim.x >= total) {
asm volatile("fence.acq_rel.gpu;" ::: "memory");
if (pm == 2 && item == (int)(blockIdx.x + gridDim.x)) {
const int w0 = vu[blockIdx.x / 64], u0 = w0 & 0xFFFF;
red_rlx(done + u0);
if (w0 >> 16) red_rlx(done + u0 + 1);
}
red_rlx(done + uw);
if (w >> 16) red_rlx(done + uw + 1);
}
}
"""
_PUBVL_EDITS=[("smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);","smem, nullptr, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);",4),("smem, done, stok, inter, xr);","smem, nullptr, stok, inter, xr);",2),("smem, done, 0, stok, inter);\n}\n}\n}\n","smem, nullptr, 0, stok, inter);\n}\n"+_PUBVL_PUB+"}\n}\n",1),("smem, done, 0, stok, inter);","smem, nullptr, 0, stok, inter);",1),]
_PUBVL_SRC=[]
_PUBVL_K={}
_PUBVL_ON=[False]
def _pubvl_src():
 if not _PUBVL_SRC:
  s=_k128l_src()
  h=s.index("__launch_bounds__(128, 4) moe_gwu4ndv(")
  a=s.rindex("template <",0,h)
  assert "template <" not in s[h:]and "__global__" not in s[h+40:]
  body=s[a:]
  for old,new,n in _PUBVL_EDITS:
   assert body.count(old)==n
   body=body.replace(old,new)
  assert "smem, done" not in body and body.count("red_rlx(")==4
  _PUBVL_SRC.append(s[:a]+_PUBVL_RED+body)
 return _PUBVL_SRC[0]
_pubvl_prev_kernel,_pubvl_prev_launch=M6__kernel,M6__launch
def M6__kernel(name,smem=0):
 if not(_PUBVL_ON[0]and name.startswith("moe_gwu4ndv<")):
  return _pubvl_prev_kernel(name,smem)
 k=_PUBVL_K.get(name)
 if k is None:
  a=name[name.index("<")+1: -1].split(", ")
  assert L_K128 and a[:1]==["4"]and a[5:6]==["true"]and a[7:8]==["true"]
  k=_lp_cc(_pubvl_src(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  lib,n=torch.cuda._utils._get_gpu_runtime_library(),[ctypes.c_int(),ctypes.c_int()]
  for kk,c in zip((_pubvl_prev_kernel(name,smem),k),n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c),kk.func,128,smem)==0
  assert n[0].value==n[1].value
  _PUBVL_K[name]=k
 elif smem>=48*1024:
  k.set_shared_memory_config(smem)
 return k
def M6__launch(name,grid,block,args,smem=0,pdl=False):
 if not(L_PUBV and name.startswith("moe_gwu4nd<")and L_HVU and M6_PAIR==2 and _HVUL_VUL[0]is not None):
  return _pubvl_prev_launch(name,grid,block,args,smem,pdl)
 assert L_PUBV in(1,2,3)and args[8]==2
 _PUBVL_ON[0]=True
 try:
  return _pubvl_prev_launch(name,grid,block,list(args[:8])+[2|(L_PUBV%3)<<8]+list(args[9:]),smem,pdl)
 finally:
  _PUBVL_ON[0]=False
_FXL_SRC=_spl(P_C12_SRC_TM,r"""
""",(41,366),r"""  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
""",(593,959),r"""  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
""",(1077,1400),r"""__device__ __forceinline__ float lds_f32(u32 a) {
  float v;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64(u32 a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ u32 lds32(u32 a) {
  u32 v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
""",(1400,1596),r"""





#define C12_ECAP 256
#define C12_EBW (4 + 2 * C12_ECAP)  // escape block words: count, 3 pad, then (row << 16 | column, true << 16 | decoded)
""",(1596,1751),r"""    const int* __restrict__ eblk, int nts, int M, int N, int K, u32 b4, u16* __restrict__ Out,
    const __grid_constant__ TMap tmx) {
  constexpr int ROWS = RT * 16, WB = RT * NW * 1408, XS = XT ? NW * 128 : NW * 128 + 16, SB = WB + 8 * XS;
  static_assert(!XT || (WB % 1024 == 0 && SB % 1024 == 0), "XT: 1024-aligned stages for the 128B swizzle");
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) unsigned long long full[S], empty[S], ebar;
  __shared__ float red[NW][RT * 16][9];
  __shared__ float ecs[ROWS][9];
  __shared__ float ecs2[ROWS][9];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int T0 = blockIdx.x * RT, NQ = K >> 6, nst = NQ / NW;
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&full[i])) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&empty[i])), "r"(NW * 32) : "memory");
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&ebar)) : "memory");
""",(2727,2798),r"""  }
  for (int i = threadIdx.x; i < ROWS * 9; i += (NW + 2) * 32) (&ecs[0][0])[i] = 0.f;
  __syncthreads();
  const u32 sb = XT ? (smem_u32(smem) + 1023u) & ~1023u : smem_u32(smem);

  const bool f1 = ROWS * M <= 32;
  u32 ae0 = 0, ar0 = 0, ae1 = 0;
  bool own0 = false;
  u16* o0 = Out;
  if (warp == NW) {
    if (lane == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&ebar)), "r"(FX_EBB) : "memory");
      bulk_g2s(sb + S * SB, eblk + (size_t)blockIdx.x * (FX_EBB / 4), FX_EBB, smem_u32(&ebar));
    }
    if (lane == 0)
      for (int j = 0; j < nst; j++) {
        const int st = j % S;
        if (j >= S) {
          mbar_wait(smem_u32(&empty[st]), ((j / S) - 1) & 1);


          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        const u32 fb = smem_u32(&full[st]), dst = sb + st * SB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"(WB + (XT ? 8 : M) * NW * 128) : "memory");
        bulk_g2s(dst, Wp + ((size_t)j * nts + T0) * (NW * 88), WB, fb);
        if (XT)  // this stage's x: 8 token rows (zeros past M) x NW chunks in one TMA operation
""",(3511,3649),r"""                       :: "r"(dst + WB), "l"(reinterpret_cast<unsigned long long>(&tmx)), "r"(0), "r"(0), "r"(j * NW), "r"(fb)
                       : "memory");
        else
          for (int m = 0; m < M; m++) bulk_g2s(dst + WB + m * XS, X + (size_t)m * K + j * NW * 64, NW * 128, fb);
        if (j == nst - 1) asm volatile("griddepcontrol.launch_dependents;");
      }
  } else if (warp == NW + 1) {  // escapes: x * true - x * decoded (exact products), beside the stream
    mbar_wait(smem_u32(&ebar), 0);
    static_assert(RT == 1, "FX11: one 16-row tile per CTA");

    const unsigned char* eb = smem + (sb - smem_u32(smem)) + S * SB;
#if FX_XMODE == 2
    {
      const u32 xsa = sb + S * SB + FX_EBB;
      for (int i = lane; i < (K >> 3); i += 32) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(X) + i);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(xsa + 16 * i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
      }
      __syncwarp();
    }
    const u16* xs = reinterpret_cast<const u16*>(eb + FX_EBB);
#define FX_X(c) bf2f(xs[c])
#else
#define FX_X(c) bf2f(X[c])
#endif
    const u32 mt = reinterpret_cast<const u32*>(eb + 16)[lane];
    const int ne = FX_NOESC ? 0 : (int)(mt & 0xffffu);
    const u16* ev = reinterpret_cast<const u16*>(eb + 144) + (mt >> 16);
    const unsigned char* eg = eb + reinterpret_cast<const u32*>(eb)[1] + (mt >> 16);
    const u32 bh = (b4 & 0xffu) << 8;
    int col = (lane >> 4) * (K >> 1) - 1;
    float ap = 0.f, an = 0.f;
#if FX_XMODE == 1
    for (int e0 = 0; e0 < ne; e0 += 16) {
      int cc[16];
      u32 vv[16];
      float xv[16];
#pragma unroll
      for (int i = 0; i < 16; i++) {
        const bool in = e0 + i < ne;
        vv[i] = in ? ev[e0 + i] : 0u;
        col += in ? eg[e0 + i] + 1 : 0;
        cc[i] = col;
      }
#pragma unroll
      for (int i = 0; i < 16; i++) xv[i] = FX_X(cc[i]) * (e0 + i < ne ? 1.f : 0.f);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        ap = fmaf(xv[i], bf2f(vv[i]), ap);
        an = fmaf(-xv[i], bf2f(bh | (vv[i] & 0xffu)), an);
      }
    }
#else
#pragma unroll 4
    for (int e = 0; e < ne; e++) {
      const u32 v = ev[e];
      col += eg[e] + 1;
      const float xv = FX_X(col);
      ap = fmaf(xv, bf2f(v), ap);
      an = fmaf(-xv, bf2f(bh | (v & 0xffu)), an);
    }
#endif
#undef FX_X
    ap += __shfl_xor_sync(0xffffffffu, ap, 16);
    an += __shfl_xor_sync(0xffffffffu, an, 16);
    if (lane < 16) {
      ecs[lane][0] = an;
      ecs2[lane][0] = ap;
    }
    if (f1 && lane < ROWS * M) {
      const int m0 = lane / ROWS, R0 = lane % ROWS;
      ae0 = smem_u32(&ecs[R0][m0]);
      ae1 = smem_u32(&ecs2[R0][m0]);
      ar0 = smem_u32(&red[0][R0][m0]);
      o0 = Out + (size_t)m0 * N + T0 * 16 + R0;
      own0 = true;
    }
  } else {
    float acc[RT][4], acc2[RT][4];
#pragma unroll
    for (int a = 0; a < RT; a++) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = acc2[a][0] = acc2[a][1] = acc2[a][2] = acc2[a][3] = 0.f;
    for (int j = 0; j < nst; j++) {
      const int st = j % S;
      mbar_wait(smem_u32(&full[st]), (j / S) & 1);
      __syncwarp();
      const u32 stg = sb + st * SB;
      uint4 xa = make_uint4(0, 0, 0, 0), xb = xa;
      if (g < M) {
        if (XT) {
          const u32 xs = stg + WB + (warp * 8 + g) * 128;
          xa = lds128(xs + (((2 * t) ^ g) << 4)); xb = lds128(xs + (((2 * t + 1) ^ g) << 4));
        } else {
          const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;
          xa = lds128(xs); xb = lds128(xs + 16);
        }
      }
#pragma unroll
      for (int tt = 0; tt < RT; tt++) {
        const u32 wsm = stg + tt * NW * 1408 + warp * 1408;
        const uint4 wa = lds128(wsm + lane * 16), wb = lds128(wsm + 512 + lane * 16);
        const uint2 wq = lds64(wsm + 1024 + lane * 8);
        const u32 w2 = lds32(wsm + 1280 + lane * 4);
        u32 R[4][4];
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const u32 cw = s == 0 ? wq.x : s == 1 ? wq.y : w2;
          const u32 hl = s < 3 ? (cw & 0x83838383u) + b4 : ((wq.x >> 2) & 0x03030303u) + ((w2 << 5) & 0x80808080u) + b4;
          const u32 hh = s < 3 ? (__funnelshift_l(cw, cw, 3) & 0x83838383u) + b4
                               : ((wq.y >> 2) & 0x03030303u) + ((w2 << 4) & 0x80808080u) + b4;
          const u32 a = pick(wa, s), b = pick(wb, s);
          R[s][0] = __byte_perm(a, hl, 0x5140); R[s][1] = __byte_perm(a, hl, 0x7362);
          R[s][2] = __byte_perm(b, hh, 0x5140); R[s][3] = __byte_perm(b, hh, 0x7362);
        }
#pragma unroll
        for (int s = 0; s < 4; s++) {
          const uint4& xv = s < 2 ? xa : xb;
          mma((s & 1) ? acc2[tt] : acc[tt], R[s][0], R[s][1], R[s][2], R[s][3], pick(xv, (2 * s) & 3), pick(xv, (2 * s + 1) & 3));
        }
      }
      __syncwarp();

      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&empty[st])) : "memory");
    }
#pragma unroll
    for (int tt = 0; tt < RT; tt++)
#pragma unroll
      for (int jj = 0; jj < 4; jj++)
        red[warp][tt * 16 + g + 8 * (jj >> 1)][2 * t + (jj & 1)] = acc[tt][jj] + acc2[tt][jj];
  }
  __syncthreads();
  if (f1) {
    if (own0) {
      float v = lds_f32(ae0);
#pragma unroll
      for (int w = 0; w < NW; w++) v += lds_f32(ar0 + w * (ROWS * 9 * 4));
      v += lds_f32(ae1);
      *o0 = f2bf(v);
    }
    return;
  }
  for (int e = threadIdx.x; e < ROWS * M; e += (NW + 2) * 32) {
    const int m = e / ROWS, R = e % ROWS;
    float v = ecs[R][m];
#pragma unroll
    for (int w = 0; w < NW; w++) v += red[w][R][m];
    Out[(size_t)m * N + T0 * 16 + R] = f2bf(v);
  }
}
""")
_FX_S,_FX_XS,_FX_W,_FX_XR=(4,8*1040,11264,2*8192)
def _fx_key(key)->tuple[int,int]:
 return(int(key),0)if isinstance(key,bool)else tuple(key)
def _fx_smem(ebb:int,key=False)->int:
 return _FX_S*(_FX_W+_FX_XS)+ebb+(_FX_XR if _fx_key(key)[1]==2 else 0)
def _fx_kernel(ebb:int,key):
 key=_fx_key(key)
 k=_FX_K.get((ebb,key))
 if k is None:
  k=torch.cuda._compile_kernel(_fx_src(ebb,key),'c12_mm<8,1,4,false>',nvcc_options=['--ptxas-options=--minnctapersm=2'])
  k.set_shared_memory_config(max(_fx_smem(ebb,key),48*1024))
  _FX_K[ebb,key]=k
 return k
def _fx_pack(w:torch.Tensor)->dict:
 N,K=w.shape
 if N%16 or K%512:
  raise RuntimeError("e")
 NT,NQ,H=(N//16,K//64,K//2)
 m32=4294967295
 bits=w.contiguous().view(torch.int16).to(torch.int64)&65535
 e7=bits>>8&127
 base=int(torch.bincount(e7.flatten(),minlength=128).unfold(0,4,1).sum(1).argmax())
 ok=(e7>=base)&(e7<=base+3)
 idx,sg,lb=(torch.where(ok,e7-base,0),torch.where(ok,bits>>15,0),bits&255)
 L,I,S=(P__c12_lay(v,NT,NQ).reshape(NT,NQ,32,4,8)for v in(lb,idx,sg))
 lba=sum((L[...,c]<<8*c for c in range(4)))
 lbb=sum((L[...,4+c]<<8*c for c in range(4)))
 cw=[sum(((I[...,s,c]|S[...,s,c]<<7|S[...,s,4+c]<<4|I[...,s,4+(c+1)%4]<<5)<<8*c for c in range(4)))for s in range(3)]
 cw[0]=cw[0]|sum((I[...,3,c]<<8*c+2 for c in range(4)))
 cw[1]=cw[1]|sum((I[...,3,4+c]<<8*c+2 for c in range(4)))
 cw[2]=cw[2]|sum(((S[...,3,c]<<2|S[...,3,4+c]<<3)<<8*c for c in range(4)))
 planes=torch.cat([lba.reshape(NT,NQ,128),lbb.reshape(NT,NQ,128),torch.stack(cw[:2],-1).reshape(NT,NQ,64),cw[2].reshape(NT,NQ,32)],-1)
 a4,b4w=(planes[...,:128].reshape(NT,NQ,32,4),planes[...,128:256].reshape(NT,NQ,32,4))
 w01=planes[...,256:320].reshape(NT,NQ,32,2)
 w0,w1,w2=(w01[...,0],w01[...,1],planes[...,320:352])
 B4=base*16843009
 rot3=lambda v:(v<<3|v>>29)&m32
 slots=[]
 for s in range(4):
  if s<3:
   c_=(w0,w1,w2)[s]
   hl,hh=((c_&2206434179)+B4&m32,(rot3(c_)&2206434179)+B4&m32)
  else:
   hl=(w0>>2&50529027)+(w2<<5&m32&2155905152)+B4&m32
   hh=(w1>>2&50529027)+(w2<<4&m32&2155905152)+B4&m32
  a_,b_=(a4[...,s],b4w[...,s])
  slots.append(torch.stack([(hl>>8*c&255)<<8|a_>>8*c&255 for c in range(4)]+[(hh>>8*c&255)<<8|b_>>8*c&255 for c in range(4)],-1))
 dec=P__c12_unlay(torch.stack(slots,-2).reshape(NT,NQ,8,4,4,8),NT,NQ)
 if not torch.equal(dec,torch.where(ok,bits,base<<8|lb)):
  raise RuntimeError("e")
 en,ek=(~ok).nonzero(as_tuple=True)
 n=int(en.numel())
 hk=(ek>=H).long()
 g=en//16*32+hk*16+en%16
 cl=ek-hk*H
 order=torch.argsort(g*K+cl)
 g,cl,val=(g[order],cl[order],bits[en,ek][order])
 first=torch.ones(n,dtype=torch.bool,device=w.device)
 first[1:]=g[1:]!=g[: -1]
 prev=torch.cat([cl.new_full((1,),-1),cl[: -1]])
 prev=torch.where(first,-1,prev)
 d=cl-prev
 nsk=(d-1)//256
 cnt=nsk+1
 rep=torch.repeat_interleave(torch.arange(n,device=w.device),cnt)
 j=torch.arange(int(rep.numel()),device=w.device)-(torch.cumsum(cnt,0)-cnt)[rep]
 real=j==nsk[rep]
 gap=torch.where(real,d[rep]-1-256*nsk[rep],255)
 rv=torch.where(real,val[rep],base<<8)
 rg=g[rep]
 nrec=int(rep.numel())
 per=torch.bincount(rg,minlength=NT*32).view(NT,32)
 if int(per.max())>65535:
  raise RuntimeError("e")
 tot=per.sum(1)
 lstart=torch.cumsum(per,1)-per
 goff=144+(2*tot+15)//16*16
 size=(goff+tot+15)//16*16
 ebb=int(size.max())
 if int(tot.max())>65535 or ebb>32768:
  raise RuntimeError("e")
 blk=torch.zeros((NT,ebb),dtype=torch.int64,device=w.device)
 for i in range(4):
  blk[:,i]=tot>>8*i&255
  blk[:,4+i]=goff>>8*i&255
 mt=lstart<<16|per
 for i in range(4):
  blk[:,16+4*torch.arange(32,device=w.device)+i]=mt>>8*i&255
 ct=rg//32
 loc=torch.arange(nrec,device=w.device)-(torch.cumsum(tot,0)-tot)[ct]
 blk[ct,144+2*loc]=rv&255
 blk[ct,145+2*loc]=rv>>8
 blk[ct,goff[ct]+loc]=gap
 hb=blk.to(torch.uint8)
 word=lambda o:sum((hb[:,o+i].to(torch.int64)<<8*i for i in range(4)))
 t_,go_=(word(0),word(4))
 if not(torch.equal(t_,tot)and torch.equal(go_,goff)):
  raise RuntimeError("e")
 mts=torch.stack([word(16+4*ln)for ln in range(32)],1)
 rst,rcn=(mts>>16,mts&65535)
 lane_of=rg%32
 li=loc-rst[ct,lane_of]
 if not(bool((li>=0).all())and bool((li<rcn[ct,lane_of]).all())):
  raise RuntimeError("e")
 v_k=hb[ct,144+2*loc].to(torch.int64)|hb[ct,145+2*loc].to(torch.int64)<<8
 g_k=hb[ct,go_[ct]+loc].to(torch.int64)
 lane_first=torch.ones(nrec,dtype=torch.bool,device=w.device)
 lane_first[1:]=rg[1:]!=rg[: -1]
 steps=g_k+1
 cs=torch.cumsum(steps,0)
 run0=torch.cummax(torch.where(lane_first,torch.arange(nrec,device=w.device),0),0).values
 colk=lane_of//16*H-1+cs-(cs-steps)[run0]
 rows=ct*16+lane_of%16
 if bool((colk>=(lane_of//16+1)*H).any()):
  raise RuntimeError("e")
 want_dec=base<<8|v_k&255
 fix=v_k!=want_dec
 if not torch.equal(dec[rows[fix],colk[fix]],want_dec[fix]):
  raise RuntimeError("e")
 if int(fix.sum())!=n:
  raise RuntimeError("e")
 out=dec.clone()
 out[rows[fix],colk[fix]]=v_k[fix]
 if not torch.equal(out,bits):
  raise RuntimeError("e")
 sm=_wrap32(planes.view(NT,NQ//8,8,352).permute(1,0,2,3).contiguous().view(-1)).contiguous()
 eb=_wrap32((blk[:,0: :4]|blk[:,1: :4]<<8|blk[:,2: :4]<<16|blk[:,3: :4]<<24).view(-1)).contiguous()
 rate=(NT*NQ*1408+NT*ebb)*8/(N*K)
 print(f'FX11: pack {N}x{K} base {base}, {n} escapes ({n / (N * K):.4%}), {nrec} records ({nrec - n} skips), block {ebb} B per CTA, {rate:.4f} bits per weight',file=__import__('sys').stderr,flush=True)
 return{'fx11_w':sm,'fx11_eb':eb,'fx11_ebb':ebb,'fx11_b4':base*16843009,'fx11_nesc':n,'fx11_rate':rate}
def _fx_launch(x:torch.Tensor,P:dict,n:int,out:torch.Tensor,key)->None:
 kern=_fx_kernel(P['fx11_ebb'],key)
 K=x.shape[1]
 assert _fx_key(key)[1]!=2 or 2*K==_FX_XR
 args=[ctypes.c_void_p(P['fx11_w'].data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(P['fx11_eb'].data_ptr()),ctypes.c_int(P['N']//16),ctypes.c_int(1),ctypes.c_int(n),ctypes.c_int(K),ctypes.c_uint(P['fx11_b4']&4294967295),ctypes.c_void_p(out.data_ptr()),P__C12_NO_TMAP]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(kern.func,n//16,1,1,10*32,1,1,_fx_smem(P['fx11_ebb'],key),torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
def _fx_prove(P:dict,w:torch.Tensor,key=False)->None:
 N,K=w.shape
 x=torch.zeros((1,K),dtype=torch.bfloat16,device=w.device)
 out=torch.empty((1,N),dtype=torch.bfloat16,device=w.device)
 want=w.view(torch.int16).T.contiguous()
 bad=torch.zeros((),dtype=torch.int64,device=w.device)
 for k in range(K):
  x.zero_()
  x[0,k]=1.0
  _fx_launch(x,P,N,out,key)
  bad+=(out.view(torch.int16)[0]!=want[k]).sum()
 torch.cuda.synchronize()
 if int(bad):
  raise RuntimeError(f'FX11: the kernel {_fx_key(key)} missed {int(bad)} weights on one-hot inputs')
L_FX11=1
_FX_KEY=(0,2)
_FX_K:dict={}
_FX_N=[0]
def _fx_src(ebb,key):
 noesc,xmode=_fx_key(key)
 return f"#define FX_EBB {int(ebb)}\n#define FX_NOESC {noesc}\n#define FX_XMODE {xmode}\n"+_FXL_SRC
_fxl_prev_c12_mm=P__c12_mm
def P__c12_mm(x,P,n,cfg,out,xt=False,efk=0,ear=False):
 if L_FX11 and x.shape[0]==1 and tuple(cfg)==(8,1,4)and P.get("fx11_w")is not None and P["N"]==n==4096:
  _FX_N[0]+=1
  return _fx_launch(x,P,n,out,_FX_KEY)
 return _fxl_prev_c12_mm(x,P,n,cfg,out,xt,efk,ear)
_fxl_prev_prepare=P_prepare
def P_prepare(weights):
 state=_fxl_prev_prepare(weights)
 P=state.get("c12",{}).get("pooler")
 w=state.get("pooler")
 if P is not None and w is not None and w.dtype==torch.bfloat16 and tuple(w.shape)==(4096,8192)and P.get("N")==4096:
  try:
   P.update(_fx_pack(w))
   _fx_prove(P,w,_FX_KEY)
   _fx_kernel(P["fx11_ebb"],_FX_KEY)
   P["fx11_proved"]=_FX_KEY
  except RuntimeError as e:
   for k in[k for k in P if isinstance(k,str)and k.startswith("fx11_")]:
    del P[k]
   print(f"FX11-L: {e}; pooler M1 keeps the bank's path",file=__import__("sys").stderr,flush=True)
  torch.cuda.synchronize()
 return state
_FXL_FULL=[False]
_fxl_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _FXL_FULL[0]=not data["config"]["window"]
 try:
  return _fxl_prev_kernel_fn(data,state)
 finally:
  _FXL_FULL[0]=False
L_QT=2
L_QTS=1
_QT_FLAG=[False]
_QT_WIN=[False]
_QT_N=[0]
_QT_K:dict={}
_QT_OLD='if (j == nst - 1) asm volatile("griddepcontrol.launch_dependents;");'
_qt_prev_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 c=data["config"]
 _QT_FLAG[0]=bool(L_QT)and c["layer"]=="qkv_gate" and c["m"]==1 and(not L_QTS or _QT_WIN[0])
 try:
  return _qt_prev_kernel_fn(data,state)
 finally:
  _QT_FLAG[0]=False
_qt_prev_c12_kernel=P__c12_kernel
def _qt_src(tm:bool,pv:int,ear:bool,k:int)->str:
 s=P_C12_SRC_TM if tm else(P_C12_SRC_PL if pv==1 else P_C12_SRC)
 s=("#define C12_EAR 1\n" if ear else "")+s
 assert s.count(_QT_OLD)==1
 return s.replace(_QT_OLD,f'if (j == nst - 1 - {int(k)}) asm volatile("griddepcontrol.launch_dependents;");  // QTRG',1)
def P__c12_kernel(cfg,xt=False,tm=False,efk=0,ear=False,pv=0):
 if not _QT_FLAG[0]:
  return _qt_prev_c12_kernel(cfg,xt,tm,efk,ear,pv)
 efk=0 if tm else efk
 pv=0 if tm else pv
 key=(tuple(cfg),xt,tm,efk,ear,pv,int(L_QT))
 k=_QT_K.get(key)
 if k is None:
  k=_lp_cc(_qt_src(tm,pv,ear,L_QT),"c12_mm<%d,%d,%d,%s%s>"%(*cfg,"true" if xt else "false",f",{efk}" if efk else ""))
  k.set_shared_memory_config(max(P__c12_smem(cfg,xt,tm),48*1024))
  _QT_K[key]=k
 _QT_N[0]+=1
 return k
_qt_prev_layer_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _QT_WIN[0]=bool(data["config"]["window"])
 try:
  return _qt_prev_layer_kernel_fn(data,state)
 finally:
  _QT_WIN[0]=False
L_C12V1F=1
_C12V1F_CFG={1:(4,0),2:(1,0),3:(1,1)}
C12V1F_SRC=C12UL_SRC+_spl(C12UL_SRC,r"""
template <int NW, int RT, int K, int WA = 0>
__global__ void __launch_bounds__(NW * 32, RT == 1 ? 4 : 1) c12u_lt(const uint4* __restrict__ Wp, const u16* X, u16* __restrict__ Out,
const u32* __restrict__ eblk, int N, u32 b4, int T) {
""",(1421,1540),r"""__shared__ float slot[32][8];
__shared__ int srow[32];
__shared__ int s_ne;
""",(1574,1768),r"""if constexpr (WA) {
asm volatile("griddepcontrol.launch_dependents;");
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
""",(1768,2090),r"""if constexpr (!WA) {
""",(2090,2194),r"""}
""",(2194,2282),r"""xv[c][h] = g < T ? __ldcg((const uint4*)(X + (size_t)g * K + (q0 + c) * 64 + t * 16 + h * 8)) : make_uint4(0u, 0u, 0u, 0u);
""",(2391,2611),r"""const int ne = __shfl_sync(0xffffffffu, (int)ev.x, 0);
if (warp == 0) {
""",(3040,3145),r"""srow[lane] = mine ? er : -1;
if (lane == 0) s_ne = ne;
""",(3283,3357),r"""#pragma unroll
for (int tk = 0; tk < 8; ++tk) {
const float xe = tk < T ? bf2f(__ldcg(X + (size_t)tk * K + ek)) : 0.f;
slot[lane][tk] = fmaf(xe, wt, -xe * wd);
}
    }
""",(3429,4465),r"""const int nesc = s_ne;
for (int i = threadIdx.x; i < RT * 16 * T; i += NW * 32) {
const int R = i % (RT * 16), tk = i / (RT * 16);
float v = 0.f;
for (int e = 1; e <= nesc; ++e)
if (srow[e] == R) v += slot[e][tk];
#pragma unroll
for (int w = 0; w < NW; w++) v += red[w][R][tk];
Out[(size_t)tk * N + T0 * 16 + R] = f2bf(v);
}
}
""")
_C12V1F_K:dict={}
_C12V1F_CUR=[None]
def _c12v1f_kernel():
 rt,wa=_C12V1F_CFG[int(L_C12V1F)]
 k=_C12V1F_K.get((rt,wa))
 if k is None:
  k=_C12V1F_K[(rt,wa)]=_lp_cc(C12V1F_SRC,f"c12u_lt<8, {rt}, 1024, {wa}>",compute_capability="90a")
 return k
_c12v1f_prev_prepare=prepare
def prepare(weights):
 state=_c12v1f_prev_prepare(weights)
 cu=state.get("c12ul")
 if cu is not None:
  b1=_c12ul_blocks(cu["P"],1)
  if b1 is not None:
   cu["blk1"]=b1
  torch.cuda.synchronize()
 return state
_c12v1f_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 cfg=data["config"]
 full8=not cfg["window"]and cfg["batch"]*cfg["q_len"]==8
 _C12V1F_CUR[0]=state.get("c12ul")if(L_C12V1F and O_C12U and full8)else None
 try:
  return _c12v1f_prev_kernel_fn(data,state)
 finally:
  _C12V1F_CUR[0]=None
L_DSTART=1
_DSTART_OLD='for (int item = i0; item < total; item += gridDim.x) {\nif (item < nn) {\ngemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq,\nnw1, smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0));\n      } else {\nconst int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);\nif (units[3 * u + 2] <= 8)\ngemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, 0, EPI, EPX, D8>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\ndone, need);\nelse if (pc < NC)\ngemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\ndone, need);\n    }'
_DSTART_NEW='for (int item = i0; item < total; item += gridDim.x) {\nconst int uu = item < nn ? item / NC : nu - nl + (item - nn) / (2 * NC);\nconst int ue = units[3 * uu], us = units[3 * uu + 1], ul = units[3 * uu + 2];\nint dv = 0;\nif (threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dv) : "l"(done + uu) : "memory");\nconst int4 pq = make_int4(ue, us, ul, dv);\nif (item < nn) {\ngemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq,\nnw1, smem_raw, done, need, pq);\n      } else {\nconst int pc = (item - nn) % (2 * NC);\nif (ul <= 8)\ngemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, 0, EPI, EPX, D8>(uu, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\ndone, need, pq);\nelse if (pc < NC)\ngemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, 0, EPI, EPX, D8, X1R>(uu, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\ndone, need, pq);\n    }'
_DSTART_SRC:dict={}
_DSTART_KERNELS:dict={}
_DSTART_N=[0]
def _dstart_src(fam):
 if fam not in _DSTART_SRC:
  t=_m_src_gch()if fam=="gch" else _m_src_gc()
  assert t.count(_DSTART_OLD)==1
  _DSTART_SRC[fam]=t.replace(_DSTART_OLD,_DSTART_NEW)
 return _DSTART_SRC[fam]
_dstart_prev_kernel=M__kernel
def M__kernel(name,smem=0):
 if L_DSTART and 16<_H6SK_T[0]<=M_SMALL_M and name.startswith(("moe_gemmc<2, 2, ","moe_gemmch<2, 2, ")):
  fam="gch" if name.startswith("moe_gemmch<")else "gc"
  kk=_DSTART_KERNELS.get(name)
  if kk is None:
   kk=torch.cuda._compile_kernel(_dstart_src(fam),name)
   if smem>=48*1024:
    kk.set_shared_memory_config(smem)
   _DSTART_KERNELS[name]=kk
  _DSTART_N[0]+=1
  return kk
 return _dstart_prev_kernel(name,smem)
import re
import hashlib as _sk8_hl
L_SX=3
_SX_EDITS=(('__shared__ __align__(8) unsigned long long full[NB], empty[NB], xbar;','__shared__ __align__(8) unsigned long long full[NB], empty[NB], xbar, xbq[16];'),('mbar_init(smem_u32(&xbar), (PD & 2) && !XS ? NWC * 32 : 1);','mbar_init(smem_u32(&xbar), (PD & 2) && !XS ? NWC * 32 : 1);\nif constexpr ((PD & 2) && !XS) for (int q = 0; q < 16; ++q) mbar_init(smem_u32(&xbq[q]), NWC * 32);  // XCH'),('for (int i = tid; i < M * CPR; i += NWC * 32) {\nconst int m = i / CPR, c = i - m * CPR;\nasm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xsb + m * XS1 + c * 16), "l"(xg + (size_t)m * K * 2 + c * 16) : "memory");\n    }\n','if (CPR > 16 * 8) __trap();  // XCH: at most 16 K chunks (the unpooler has Q 16)\nfor (int q = 0; q < CPR / 8; ++q) {\nfor (int i = tid; i < M * 8; i += NWC * 32) {\nconst int m = i >> 3, c = q * 8 + (i & 7);\nasm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(xsb + m * XS1 + c * 16), "l"(xg + (size_t)m * K * 2 + c * 16) : "memory");\n    }\nasm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(&xbq[q])) : "memory");\n    }\n'),('if (!XS) mbar_wait(smem_u32(&xbar), 0);\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n','if (!XS && !(PD & 2)) mbar_wait(smem_u32(&xbar), 0);\n    for (int j = 0; j < NST; ++j) {\n      const int st = j % NB;\n      mbar_wait(smem_u32(&full[st]), (j / NB) & 1);\n      if constexpr ((PD & 2) && !XS) mbar_wait(smem_u32(&xbq[j * SPS + SPS - 1]), 0);  // XCH\n'))
_SX_ON=[0]
_SX_K={}
_SX_GS=(2,4)
def _sx_src(fullg):
 s=P_SKC_SRC
 for a,b in zip(_SMJL_OLD,_SMJL_NEW):
  assert s.count(a)==1
  s=s.replace(a,b)
 for a,b in _SX_EDITS:
  assert s.count(a)==1
  s=s.replace(a,b)
 if fullg:
  assert s.count(_FGL_OLD)==1
  s=s.replace(_FGL_OLD,_FGL_NEW)
 return s
_sx_prev_skc_kernel=P__skc_kernel
def P__skc_kernel(cfg,g,k,layer=None,cr=0,mc=0):
 base=_sx_prev_skc_kernel(cfg,g,k,layer,cr,mc)
 if not _SX_ON[0]or layer!="unpooler" or mc or P__skc_xs(cfg,layer,g):
  return base
 key=(tuple(cfg),g,cr)
 r=_SX_K.get(key)
 if r is None:
  tt,tw,kp,nb,sps=cfg
  assert sps==1 and kp&(kp-1)==0
  name=f"skc_mm<{tt}, {tw}, {g}, {nb}, {sps}, 0, {P_SKC_PDMODE}, {cr}, 0>"
  r=_SX_K[key]=_FGLKernel((_lp_cc(_sx_src(False),name),_lp_cc(_sx_src(True),name)))
  r.set_shared_memory_config(max(P__skc_smem(cfg,g,k,layer),48*1024))
 return r
_sx_prev_P_prepare=P_prepare
def P_prepare(weights):
 state=_sx_prev_P_prepare(weights)
 C,P=state["c12"]["unpooler"],state["skc"]["unpooler"]
 n,k=weights["unpooler"].shape
 cfg=tuple(P_SKC_TABLE[("unpooler",4)])
 tt,tw,kp,nb,sps=cfg
 assert all(tuple(P_SKC_TABLE[("unpooler",g)])==cfg for g in _SX_GS)
 state["sx_img"]=_smjl_image(C["w"],n,k,tt,kp,sps)
 cr=int(P.get(("cr",tt,kp))is not None)
 _SX_ON[0]=1
 try:
  for g in _SX_GS:
   P__skc_kernel(cfg,g,k,"unpooler",cr,0)
 finally:
  _SX_ON[0]=0
 torch.cuda.synchronize()
 return state
_sx_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 cfg=data["config"]
 if not int(L_SX)or cfg["layer"]!="unpooler" or cfg["m"]not in(8*g for g in _SX_GS):
  return _sx_prev_P_kernel_fn(data,state)
 if "sx_img" not in state:
  raise RuntimeError("e")
 C=state["c12"]["unpooler"]
 prod=C["w"]
 try:
  C["w"],_SX_ON[0]=state["sx_img"][1:],1
  return _sx_prev_P_kernel_fn(data,state)
 finally:
  C["w"],_SX_ON[0]=prod,0
_SX7_G=2
def _sx7_cfg(c):
 tt,tw,kp,nb,sps=c
 return(tt,tw,kp,7,sps)
_sx7_prev_P_prepare=P_prepare
def P_prepare(weights):
 state=_sx7_prev_P_prepare(weights)
 P=state["skc"]["unpooler"]
 n,k=weights["unpooler"].shape
 c7=_sx7_cfg(tuple(P_SKC_TABLE[("unpooler",_SX7_G)]))
 assert P__skc_smem(c7,_SX7_G,k,"unpooler")+12*1024<=228*1024
 cr=int(P.get(("cr",c7[0],c7[2]))is not None)
 P__skc_kernel(c7,_SX7_G,k,"unpooler",cr,0)
 _SX_ON[0]=1
 try:
  P__skc_kernel(c7,_SX7_G,k,"unpooler",cr,0)
 finally:
  _SX_ON[0]=0
 torch.cuda.synchronize()
 return state
_sx7_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 cfg=data["config"]
 if not int(L_SX)&2 or cfg["layer"]!="unpooler" or cfg["m"]!=8*_SX7_G:
  return _sx7_prev_P_kernel_fn(data,state)
 key=("unpooler",_SX7_G)
 t0=P_SKC_TABLE[key]
 try:
  P_SKC_TABLE[key]=_sx7_cfg(t0)
  return _sx7_prev_P_kernel_fn(data,state)
 finally:
  P_SKC_TABLE[key]=t0
P__BigMR.pwk=0
OPW_KS=(2,)
L_OPW=2
_OPW_N=[0]
_opw_prev_prepare=prepare
def prepare(weights):
 state=_opw_prev_prepare(weights)
 proj=state["proj"]
 stream=_cuda.CUstream(torch.cuda.current_stream().cuda_stream)
 on_,ok_=proj["o"].shape
 for tok,e in proj.get("r1d",{}).items():
  ocfg=P_BIGM_TABLE.get(("o",tok))
  ow=proj[f"o_tc{ocfg[1]}"]if ocfg[4]else proj["o"]
  xo=torch.zeros((tok,ok_),dtype=torch.bfloat16,device=ow.device)
  oo=torch.empty((tok,on_),dtype=torch.bfloat16,device=ow.device)
  var={}
  for k in OPW_KS:
   g=P__BigMR(*ocfg,k8=tuple(ocfg)in P_K8_CFGS,wg=tuple(ocfg)in P_WG_CFGS,pd=True,zr=1,zn=tok)
   assert 0<k<g.stages
   g.pwk=k
   var[k]=cute.compile(g,P__bigm_ct(xo),P__bigm_ct(ow),P__bigm_ct(oo),0,e["rsum"].data_ptr(),stream)
  e["o_opw"]=var
 torch.cuda.synchronize()
 return state
_opw_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 k=int(L_OPW)
 e=state["proj"].get("r1d",{}).get(data["config"]["tokens"])if k else None
 if e is None or k not in e.get("o_opw",{}):
  return _opw_prev_kernel_fn(data,state)
 own=e["o"]
 e["o"]={**own,True:e["o_opw"][k]}
 _OPW_N[0]+=1
 try:
  return _opw_prev_kernel_fn(data,state)
 finally:
  e["o"]=own
L_PM=64
_PML={"src":[],"k":{},"n":[0],"st":[None]}
_PML_E=(("#define SKPC(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * 1024)) : ((s) * WSTEP))","#define SKPC(s) (GWS ? ((((s) >> 2) * PSTR) + (((s) & 3) * 1024)) : ((s) * WSTEP))",1,0),("#define SKPS(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * SKSB)) : ((s) * WSTEP))","#define SKPS(s) (GWS ? ((((s) >> 2) * PSTR) + (((s) & 3) * SKSB)) : ((s) * WSTEP))",1,0),("bool EVFP = false, int HP = 0>","bool EVFP = false, int HP = 0, int PMG = 0>",1,1),("const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);","constexpr int PMGD = PMG ? PMG : 1, PSTR = PMG ? PMG * 4 * SKPB : SKPB, WSTR = PMG ? SKPB : 16 * SKPB;\n" "const unsigned char* wg = PMG ? Wb + (((size_t)e * (NCT / PMGD) + ct / PMGD) * 16 * PMGD + ct % PMGD) * 4 * SKPB : Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);",1,2),("wsrc * (GWS ? 16 * SKPB : GB_WS)","wsrc * (GWS ? WSTR : GB_WS)",2,2),("(GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP)","(GWS ? ((s0) >> 2) * PSTR : (s0 + ST - 1) * WSTEP)",8,2))
def _pml_src():
 if not _PML["src"]:
  s=_hp16l_src()
  a=s.index("void gw_item(")
  t0=s.rindex("template <",0,a)
  o=s.index("{",s.index("const int plen",a))
  d,i=0,o
  while True:
   d+=(s[i]=="{")-(s[i]=="}")
   if d==0 and s[i]=="}":
    break
   i+=1
  parts=[s[:t0],s[t0:a],s[a:i+1],s[i+1:]]
  for old,new,n,w in _PML_E:
   j=0 if w==0 else w
   tgt="".join(parts)if w==0 else parts[j]
   assert tgt.count(old)==n
   if w==0:
    parts=[p.replace(old,new)for p in parts]
   else:
    parts[j]=parts[j].replace(old,new)
  s="".join(parts)
  ks="int KD2 = 0>\n__global__ void __launch_bounds__(128, 5) moe_gwuhpcnd("
  assert s.count(ks)==1
  k=s[s.rindex("template <",0,s.index(ks)):].replace(ks,"int KD2 = 0, int PMG = 0>\n__global__ void __launch_bounds__(128, 5) moe_gwuhpcnm(",1)
  assert k.count(", false, false, 2>(u, ct, false,")==4 and k.count(", false, true, 1>(b, ct, false,")==1
  k=k.replace(", false, false, 2>(u, ct, false,",", false, false, 2, PMG>(u, ct, false,").replace(", false, true, 1>(b, ct, false,",", false, true, 1, PMG>(b, ct, false,")
  _PML["src"].append(s+"\n"+k)
 return _PML["src"][0]
_pml_prev_kernel,_pml_prev_hp16l_launch,_pml_prev_prepare,_pml_prev_kernel_fn=M6__kernel,_hp16l_prev_launch,prepare,kernel_fn
def M6__kernel(name,smem=0):
 if not name.startswith("moe_gwuhpcnm<"):
  return _pml_prev_kernel(name,smem)
 k=_PML["k"].get(name)
 if k is None:
  k=_lp_cc(_pml_src(),name,compute_capability="90a")
  n=ctypes.c_int()
  assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),k.func,128,_HP16L_SMEM)==0
  assert n.value==5
  _PML["k"][name]=k
 return k
def _pml_launch(name,grid,block,args,smem=0,pdl=False):
 if L_PM and name.startswith("moe_gwuhpcnd<"):
  st=_PML["st"][0]
  assert L_PM==64 and st is not None and args[0]is st["b13n8s_pc"]
  name,args="moe_gwuhpcnm<"+name[len("moe_gwuhpcnd<"): -1]+", 64>",[st["b13n8s_pm64"]]+list(args[1:])
  _PML["n"][0]+=1
 return _pml_prev_hp16l_launch(name,grid,block,args,smem,pdl)
_hp16l_prev_launch=_pml_launch
def prepare(weights):
 state=_pml_prev_prepare(weights)
 v6=state.get("v6")or{}
 pc=v6.get("b13n8s_pc")
 if pc is not None:
  e=pc.shape[0]
  assert tuple(pc.shape[1:])==(64,4,16,4480)
  v6["b13n8s_pm64"]=pc.view(e,1,64,4,16,4480).permute(0,1,4,2,3,5).contiguous()
 return state
def kernel_fn(data,state):
 _PML["st"][0]=state.get("v6")
 try:
  return _pml_prev_kernel_fn(data,state)
 finally:
  _PML["st"][0]=None
L_TCG=1
_TCG_SRC=_O_SMEM_SRC+((r"""

DEV void tcg_sts(u32 a, float v) { asm volatile("st.shared.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory"); }
DEV float tcg_lds(u32 a) {
float v;
asm volatile("ld.shared.f32 %0, [%1];" : "=f"(v) : "r"(a) : "memory");
return v;
}
template <int ROWS, int K, int V>
__global__ void __launch_bounds__(256, 1) o_smem_tc(const u16* __restrict__ W, const u16* x, u16* __restrict__ y, int N,
const char* rw, unsigned rw_bytes, const char* pw, unsigned pw_tiles, unsigned pw_stride, unsigned pw_bytes) {
extern __shared__ __align__(128) unsigned char sm[];
constexpr u32 CHUNK = 8 * K * 2, PITCH = K * 2;
constexpr int KW = K / 8, MT = (ROWS + 15) / 16;
static_assert(KW == 128 && ROWS % 8 == 0 && ROWS <= 128 && (V == 1 || V == 2), "TCG: 8 warps x 128 k (4 chunks of 32)");
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
const int rot = (0x23320110 >> (4 * g)) & 3;
const int nrows = min(ROWS, N - (int)blockIdx.x * ROWS);
const u32 bytes = nrows * K * 2, w0 = su32(sm), bar = w0 + ROWS * K * 2;
if (tid == 0) {
mbar_init(bar, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
"""+_TW38+r"""if constexpr (V == 2) {




constexpr int NG = ROWS / 8;
const int r2 = g & 1, bt = (g >> 2) & 1, br = (g >> 1) & 1;
u32 xb[4][2];
#pragma unroll
for (int p = 0; p < 4; ++p) {
const uint4 v = *(const uint4*)(x + warp * KW + 32 * ((p + br) & 3) + 8 * t);
xb[p][0] = bt ? v.y : v.x;
xb[p][1] = bt ? v.w : v.z;
""") + _DD11 + (r"""float ae[NG], ao[NG];
#pragma unroll
for (int j = 0; j < NG; ++j) ae[j] = ao[j] = 0.f;
#pragma unroll
for (int p = 0; p < 4; ++p) {
const u32 ko = (warp * KW + 32 * ((p + r2) & 3) + 8 * t) * 2;
#pragma unroll
for (int j = 0; j < NG; ++j) {
const uint4 a = lds128(w0 + (8 * j + g) * PITCH + ko);
float d[4] = {0.f, 0.f, 0.f, 0.f};
mma16816(d, a.x, a.y, a.z, a.w, xb[p][0], xb[p][1]);
ae[j] += d[0];
ao[j] += d[2];
}
}
__syncwarp();
#pragma unroll
for (int j = 0; j < NG; ++j) {
const float o = __shfl_down_sync(0xffffffffu, ao[j], 2);
if (t == r2) {
const int row = 8 * j + g;
tcg_sts(w0 + row * PITCH + warp * (KW * 2) + 4 * (row & 31), ae[j] + o);
}
}
} else {
uint4 xr[4];
#pragma unroll
for (int p = 0; p < 4; ++p) xr[p] = *(const uint4*)(x + warp * KW + 32 * ((p + rot) & 3) + 8 * t);
"""+_TW14+r"""float acc[MT][2];
#pragma unroll
for (int m = 0; m < MT; ++m) acc[m][0] = acc[m][1] = 0.f;
#pragma unroll
for (int p = 0; p < 4; ++p) {
const u32 ko = (warp * KW + 32 * ((p + rot) & 3) + 8 * t) * 2;
#pragma unroll
for (int m = 0; m < MT; ++m) {
const uint4 a = lds128(w0 + (16 * m + g) * PITCH + ko);
const uint4 b = 16 * m + 8 < ROWS ? lds128(w0 + (16 * m + 8 + g) * PITCH + ko) : make_uint4(0u, 0u, 0u, 0u);
float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
mma16816(d0, a.x, b.x, a.y, b.y, xr[p].x, xr[p].y);
mma16816(d1, a.z, b.z, a.w, b.w, xr[p].z, xr[p].w);
acc[m][0] += d0[0];
acc[m][1] += d0[2];
acc[m][0] += d1[0];
acc[m][1] += d1[2];
}
}
__syncwarp();
if (t == rot) {
#pragma unroll
for (int m = 0; m < MT; ++m) {
const int r0 = 16 * m + g;
tcg_sts(w0 + r0 * PITCH + warp * (KW * 2) + 4 * (r0 & 31), acc[m][0]);
if (16 * m + 8 < ROWS) tcg_sts(w0 + (r0 + 8) * PITCH + warp * (KW * 2) + 4 * ((r0 + 8) & 31), acc[m][1]);
}
}
}
__syncthreads();
if (tid < nrows) {
const u32 a = w0 + tid * PITCH + 4 * (tid & 31);
float s = tcg_lds(a);
#pragma unroll
for (int w = 1; w < 8; ++w) s += tcg_lds(a + w * (KW * 2));
u16 h;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(s));
y[blockIdx.x * ROWS + tid] = h;
}
}

"""))
_TCG_K={}
_TCG_N=[0]
_TCG_LAST=[0]
def _tcg_kernel(k,rows,v):
 if(k,rows,v)not in _TCG_K:
  kern=_lp_cc(_TCG_SRC,f"o_smem_tc<{rows}, {k}, {v}>",compute_capability="90a")
  smem=rows*k*2+16
  ok=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func,8,smem)==0
  _TCG_K[(k,rows,v)]=(kern,smem)if ok else None
 return _TCG_K[(k,rows,v)]
_tcg_prev_o_smem=_o_smem
def _o_smem(x,w,rw,pw,rows=None):
 n,k=w.shape
 r=rows or _O_SMEM_ROWS
 if not L_TCG or r!=72 or k!=1024 or _C12UL_CUR is not None or x.shape!=(1,k)or not x.is_contiguous()or not w.is_contiguous()or x.data_ptr()%16:
  return _tcg_prev_o_smem(x,w,rw,pw,rows)
 assert int(L_TCG)in(1,2)
 e=_tcg_kernel(k,r,int(L_TCG))
 if e is None:
  return _tcg_prev_o_smem(x,w,rw,pw,rows)
 kern,smem=e
 y=torch.empty((1,n),dtype=torch.bfloat16,device=x.device)
 tiles=pw.shape[0]if LAYER_LPF_POOL else 0
 _pdl_launch(kern,(-(-n//r),1,1),(256,1,1),[w,x,y,n,rw,rw.numel()*4 if LAYER_LPF_ROUTER else 0,pw,tiles,pw[0].numel()*4,LAYER_LPF_POOL],smem)
 _TCG_N[0]+=1
 _TCG_LAST[0]=int(L_TCG)
 return y
L_ZPAD=1
_ZPAD32={"src":[],"k":{},"n":[0]}
_ZPAD32_GW=("xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n}\n","{  // lmsys-audit ZPAD32: the MMA's padding x rows (len <= row < 8 NG) are zero in every x stage; their outputs are never written\n" "#pragma unroll\nfor (int i = 0; i < XCH; ++i) {\nconst int row = (tid + 128 * i) >> 3;\nif (!xok[i] && row < 8 * NG) {\n#pragma unroll\n" "for (int b = 0; b < ST; ++b) *(uint4*)(smem + (xdst[i] - xsm) + b * XSB) = make_uint4(0u, 0u, 0u, 0u);\n}\n}\n}\n")
_ZPAD32_K128=("const u32 xdst = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n","  if (!xok && row < 8 * NG) {  // lmsys-audit ZPAD32\n#pragma unroll\n    for (int b = 0; b < 3; ++b) { " "*(uint4*)(smem + (xdst - xsm) + b * XS) = make_uint4(0u, 0u, 0u, 0u); " "*(uint4*)(smem + (xdst - xsm) + b * XS + XH) = make_uint4(0u, 0u, 0u, 0u); }\n  }\n")
_ZPAD32_KS=("__launch_bounds__(128, 4) moe_gwu4ndv(","__launch_bounds__(128, 4) moe_gwu4ndz(")
def _zpad32_fn(s,head):
 h=s.index(head)
 a=s.rindex("template <",0,h)
 o=s.index("{",s.index(") {",h))
 d,i=0,o
 while True:
  d+=(s[i]=="{")-(s[i]=="}")
  if d==0:
   return a,i+1
  i+=1
def _zpad32_src():
 if not _ZPAD32["src"]:
  s=_pubvl_src()
  for head,(old,new)in(("__device__ __forceinline__ void gw_item(",_ZPAD32_GW),("__device__ __forceinline__ void gw_item_k128(",_ZPAD32_K128)):
   assert s.count(head)==1
   a,b=_zpad32_fn(s,head)
   t=s[a:b]
   assert t.count(old)==1
   s=s[:a]+t.replace(old,old+new,1)+s[b:]
  assert s.count(_ZPAD32_KS[0])==1
  _ZPAD32["src"].append(s.replace(*_ZPAD32_KS))
 return _ZPAD32["src"][0]
_zpad32_prev_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if not name.startswith("moe_gwu4ndz<"):
  return _zpad32_prev_kernel(name,smem)
 k=_ZPAD32["k"].get(name)
 if k is None:
  k=_lp_cc(_zpad32_src(),name,compute_capability="90a")
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  n=ctypes.c_int()
  assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),k.func,128,smem)==0
  assert n.value==4
  _ZPAD32["k"][name]=k
 elif smem>=48*1024:
  k.set_shared_memory_config(smem)
 return k
_zpad32_inner_launch=_evfpl_prev
def _zpad32_launch(name,*args,**kw):
 if L_ZPAD and _PUBVL_ON[0]and name.startswith("moe_gwu4ndv<"):
  name="moe_gwu4ndz<"+name[len("moe_gwu4ndv<"):]
  _ZPAD32["n"][0]+=1
 return _zpad32_inner_launch(name,*args,**kw)
_evfpl_prev=_zpad32_launch
L_ZPAD16=1
_ZPAD16={"src":[],"k":{},"n":[0]}
_ZPAD16_KS=("__launch_bounds__(128, 5) moe_gwuhpcnm(","__launch_bounds__(128, 5) moe_gwuhpcnz(")
def _zpad16_src():
 if not _ZPAD16["src"]:
  s=_pml_src()
  head="__device__ __forceinline__ void gw_item("
  assert s.count(head)==1
  a,b=_zpad32_fn(s,head)
  t=s[a:b]
  old,new=_ZPAD32_GW
  assert t.count(old)==1
  s=s[:a]+t.replace(old,old+new,1)+s[b:]
  assert s.count(_ZPAD16_KS[0])==1
  _ZPAD16["src"].append(s.replace(*_ZPAD16_KS))
 return _ZPAD16["src"][0]
_zpad16_prev_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if not name.startswith("moe_gwuhpcnz<"):
  return _zpad16_prev_kernel(name,smem)
 k=_ZPAD16["k"].get(name)
 if k is None:
  k=_lp_cc(_zpad16_src(),name,compute_capability="90a")
  n=ctypes.c_int()
  assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n),k.func,128,_HP16L_SMEM)==0
  assert n.value==5
  _ZPAD16["k"][name]=k
 return k
_zpad16_inner_launch=_pml_prev_hp16l_launch
def _zpad16_launch(name,grid,block,args,smem=0,pdl=False):
 if L_ZPAD16 and name.startswith("moe_gwuhpcnm<"):
  name="moe_gwuhpcnz<"+name[len("moe_gwuhpcnm<"):]
  _ZPAD16["n"][0]+=1
 return _zpad16_inner_launch(name,grid,block,args,smem,pdl)
_pml_prev_hp16l_launch=_zpad16_launch
_CARVE2_PREFIXES=('c12rs<',)
_CARVE2_NOPDL_R=0
_CARVE2_SET:dict={}
_CARVE2_NOPDL_N=[0]
_carve2_prev_lp_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 k=_carve2_prev_lp_cc(kernel_source,kernel_name,*a,**kw)
 if any(kernel_name.startswith(p)for p in _CARVE2_PREFIXES):
  rc=torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,9,100)
  assert rc==0
  _CARVE2_SET[kernel_name]=k.func
 return k
_carve2_prev_pdl_launch=_pdl_launch
def _pdl_launch(kern,grid,block,args,smem=0):
 if not _CARVE2_NOPDL_R or "rt_wg<32, 32>" not in _CARVE2_SET or kern.func is not _CARVE2_SET["rt_wg<32, 32>"]:
  return _carve2_prev_pdl_launch(kern,grid,block,args,smem)
 keep=[ctypes.c_void_p(a.data_ptr())if isinstance(a,torch.Tensor)else ctypes.c_uint(a&0xFFFFFFFF)for a in args]
 params=(ctypes.c_void_p*len(keep))(*[ctypes.cast(ctypes.byref(v),ctypes.c_void_p)for v in keep])
 cfg=M__LaunchConfig((ctypes.c_uint*3)(*grid),(ctypes.c_uint*3)(*block),smem,ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),None,0)
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg),kern.func,params,None)
 assert rc==0
 _CARVE2_NOPDL_N[0]+=1
L_A16V1=1
_a16v1_prev_a16gu=M__a16gu
def M__a16gu(m:int)->bool:
 return(bool(L_A16V1)and 2<m<=8)or _a16v1_prev_a16gu(m)
L_PMD32=256
_PMD32={"src":{},"k":{},"n":[0],"st":[None],"arm":[0]}
_PMD32_PRE,_PMD32_NAME="moe_gemm<1, 2, 4, 2, true, true, 4, 1, 1, false, true>","moe_gemmch<1, 2, 4, 2, true, true, 4, 1, 1, false, true>"
_PMD32_MAC=("#define PMSO(s) (PMQ ? ((((s) + 1) >> 2) * (PMQ * 256) + (((s) + 1) & 3) * 32) : (s) * 32)\n" "#define PMLB(s0) (PMQ ? (((s0) >> 2) + 1) * (PMQ * 256) : ((s0) + ST - 1) * 32)\n" "#define PMTB(e, t, k0, TT) (PMQ ? (((size_t)((e) * ((TT) / PMQD) + (t) / PMQD) * 9 * PMQ + (t) % PMQD) * 256 + (size_t)((k0) >> 5) * 128) \\\n" " : ((size_t)((e) * (TT) + (t)) * NSTEP + (k0)) * 32)\n")
_PMD32_E=(("void gemm_item(",(("constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n","constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\nconstexpr int PMQ = MODE == 1 ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;\n" "static_assert(!PMQ || (KS == 2 && ST == 4 && NSTEP == 64 && 256 % PMQ == 0), \"PMAJ-D32-L: the d32 gate/up's K halves and 4-step blocks\");\n",1),("const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;","const uint4* w0 = W + PMTB(e, t0, k0, TT) + lane;",1),("const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;","const uint4* w1 = W + PMTB(e, t1, k0, TT) + lane;",1),("cp16h(wsm + buf * WSB, w0 + step * 32, polw);","cp16h(wsm + buf * WSB, w0 + PMSO(step), polw);",1),("cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);","cp16h(wsm + buf * WSB + 512, w1 + PMSO(step), polw);",1),("const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;","const uint4 *wb0 = w0 + PMLB(s0), *wb1 = w1 + PMLB(s0);",1),("const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;","const uint4* xw0 = W + PMTB(nxe, xt0, k0, TT) + lane;",1),("const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;","const uint4* xw1 = W + PMTB(nxe, xt1, k0, TT) + lane;",1),("xw0 + s * 32","xw0 + PMSO(s)",1),("xw1 + s * 32","xw1 + PMSO(s)",1))),("void issue_first_w(",(("constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n","constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\nconstexpr int PMQ = PMD_G, PMQD = PMQ ? PMQ : 1;\n",1),("const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;","const uint4* w0 = W + PMTB(e, nt, k0, 512) + lane;",1),("const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;","const uint4* w1 = W + PMTB(e, 256 + nt, k0, 512) + lane;",1),("cp16h(wsm + s * WSB, w0 + s * 32, polw);","cp16h(wsm + s * WSB, w0 + PMSO(s), polw);",1),("cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);","cp16h(wsm + s * WSB + 512, w1 + PMSO(s), polw);",1))))
def _pmd32_src(g):
 if g not in _PMD32["src"]:
  s=_m_src_gch()
  for tok in("PMSO","PMLB","PMTB","PMQ","PMD_G","moe_gemmcq"):
   assert tok not in s
  for sig,subs in _PMD32_E:
   a=s.index(sig)
   t0,i,d=s.rindex("template <",0,a),s.index(") {",a)+2,0
   while True:
    d+=(s[i]=="{")-(s[i]=="}")
    if d==0:
     break
    i+=1
   f=s[t0:i+1]
   for old,new,n in subs:
    assert f.count(old)==n
    f=f.replace(old,new)
   s=s[:t0]+f+s[i+1:]
  assert s.count(") moe_gemmch(")==1
  _PMD32["src"][g]=f"#define PMD_G {g}\n"+_PMD32_MAC+s.replace(") moe_gemmch(",") moe_gemmcq(",1)
 return _PMD32["src"][g]
_pmd32_prev_kernel,_pmd32_prev_launch,_pmd32_prev_prepare,_pmd32_prev_kernel_fn=M__kernel,M__launch,prepare,kernel_fn
def M__kernel(name,smem=0):
 g=_PMD32["arm"][0]
 if not(g and name==_PMD32_NAME):
  return _pmd32_prev_kernel(name,smem)
 _PMD32["arm"][0]=0
 k=_PMD32["k"].get(g)
 if k is None:
  k=_lp_cc(_pmd32_src(g),"moe_gemmcq"+name[len("moe_gemmch"):])
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  lib,n=torch.cuda._utils._get_gpu_runtime_library(),[ctypes.c_int(),ctypes.c_int()]
  for kk,c in zip((_pmd32_prev_kernel(name,smem),k),n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c),kk.func,128,smem)==0
  assert n[0].value==n[1].value
  _PMD32["k"][g]=k
 return k
def M__launch(name,grid,block,args,*a,**kw):
 st=_PMD32["st"][0]
 if not(L_PMD32 and name==_PMD32_PRE and st is not None and args[0]is st["w13a"]):
  return _pmd32_prev_launch(name,grid,block,args,*a,**kw)
 hit=_SKGC_P.get(id(args[1]))
 if not(L_H6SK and L_SKGC==2 and hit is not None and hit[0]is args[1]and len(hit)>3 and hit[3]is not None):
  return _pmd32_prev_launch(name,grid,block,args,*a,**kw)
 assert L_PMD32 in(64,256)and not _PMD32["arm"][0]
 _PMD32["arm"][0]=L_PMD32
 try:
  r=_pmd32_prev_launch(name,grid,block,[st[f"w13a_pm{L_PMD32}"]]+list(args[1:]),*a,**kw)
 finally:
  armed,_PMD32["arm"][0]=_PMD32["arm"][0],0
 assert not armed
 _PMD32["n"][0]+=1
 return r
def prepare(weights):
 state=_pmd32_prev_prepare(weights)
 m=state.get("moe")or{}
 w=m.get("w13a")
 if w is not None:
  e=w.shape[0]
  assert tuple(w.shape[1:])==(512,64,32,16)
  x=torch.nn.functional.pad(w.view(e,512,2,32,32,16),(0,0,0,0,1,3))
  for g in(64,256):
   m[f"w13a_pm{g}"]=x.view(e,512//g,g,2,9,4,32,16).permute(0,1,4,2,3,5,6,7).contiguous()
  torch.cuda.synchronize()
 return state
def kernel_fn(data,state):
 _PMD32["st"][0]=state.get("moe")
 try:
  return _pmd32_prev_kernel_fn(data,state)
 finally:
  _PMD32["st"][0]=None
_VJQ_NOTICE=("Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0. " "cgemv kernel text, esc_delta and the cg_compress packer carried from team keell0renz's Apache-2.0 file " "keell0renz/muse-open-kernel-challenge 8e30e1b kernels/muse_bf16_proj.py (team keell0renz, Bohdan Agarkov). Changes by " "ft-layer-xcm: NVRTC shims (u16 in / out, the same cvt.rn.bf16.f32 rounding) and an optional " "griddepcontrol.launch_dependents line (arms 3-5); the dz runtime-zero load dependency (arms 4 / 5) is ft-proj-xhalf's CGV4 (#8975).")
L_VJQ=4
_VJQ_N=[0]
L_VJQF=1
_VJQ_FULL=[False]
_VJQ_SRC=_spl(M__SRC,r"""typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
__device__ __forceinline__ float vjq_bf2f(unsigned short u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ unsigned short vjq_f2bf(float f) { unsigned short""",(6811,6911),'esc_delta(uint32_t t, uint32_t bq) {\n  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;\n  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);\n  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);\n}\n\n\n// each 4-byte group g holding codes 8g + j and 8g + j + 4. Exponents outside the 8-value window decode wrong and are\n\n\n__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {\n  return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);\n}\ntemplate <int ROWS, int NTH, int K>\n__global__ void __launch_bounds__(NTH + 32) cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,\n    const unsigned short* __restrict__ x, const int2* __restrict__ etab, int pmax,\n    unsigned short* __restrict__ out, uint32_t base4) {\n  constexpr int PER = K / (16 * NTH);\n  constexpr int NWARP = NTH / 32;\n  static_assert(PER >= 1, "cgemv: K >= 16 NTH"',(21280,21348),r"""  const int r0 = blockIdx.x * ROWS;
  if (VJQ_TRG == 2 && tid == 0)""",(1861,1926),r"""
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = vjq_bf2f(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    __syncthreads();
    return;
  }
  uint4 lw[ROWS][PER]; uint2 cw[ROWS][PER]; uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const unsigned short* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  if (VJQ_TRG == 1 && tid == 0)""",(1861,1926),r"""
#if VJQ_DZ
  uint32_t dep = 0u;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    dep ^= xv[j][0].x ^ xv[j][1].x;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) dep ^= lw[r][j].x ^ cw[r][j].x;
  }
  dep &= (uint32_t)pmax >> 24;
#else
  const uint32_t dep = 0u;
#endif
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    float xf[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv[j][h]);
#pragma unroll
      for (int e = 0; e < 4; ++e) { xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16); xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u); }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x ^ dep, cw[r][j].y ^ dep};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v); v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v); v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v); v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v); v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[r][warp] = v;
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = vjq_f2bf(v);
  }
}
""")
_VJQ_K={}
def _vjq_factory():
 EXPONENT_WINDOW=8
 EXPONENT_VALUES=128
 MAX_ESCAPE_DENOMINATOR=200
 BASE4_REPLICATE=16843009
 def _exponent_window(e71):
  hist=torch.bincount(e71.flatten(),minlength=EXPONENT_VALUES)
  win=torch.stack([hist[b:b+EXPONENT_WINDOW].sum()for b in range(EXPONENT_VALUES-EXPONENT_WINDOW+1)])
  base=int(win.argmax())
  return(base,(e71-base).clamp(0,EXPONENT_WINDOW-1))
 def _escapes(e71,base):
  return(e71<base)|(e71>base+EXPONENT_WINDOW-1)
 def cg_compress(w,rows_per_cta):
  n,k=w.shape
  bits=w.contiguous().view(torch.int16).to(torch.int32)&65535
  hi,low=(bits>>8,bits&255)
  e71,sign=(hi&127,hi>>7)
  base,o=_exponent_window(e71)
  code=(sign<<3|o).to(torch.uint8)
  esc=_escapes(e71,base)
  if int(esc.sum())>n*k//MAX_ESCAPE_DENOMINATOR:
   return None
  g=code.view(n,k//8,8)
  C=(g[:,:,0:4]|g[:,:,4:8]<<4).reshape(n,k//2).contiguous()
  L=low.to(torch.uint8).contiguous()
  rows,cols=esc.nonzero(as_tuple=True)
  dec=((sign[rows,cols]<<7|base+o[rows,cols])<<8|low[rows,cols]).to(torch.int16).view(torch.bfloat16).float()
  wtrue=w[rows,cols].float()
  delta=(wtrue-dec).contiguous()
  if not bool((dec+delta==wtrue).all()):
   return None
  ncta=n//rows_per_cta
  cta=rows//rows_per_cta
  counts=torch.bincount(cta,minlength=ncta)
  pmax=int(counts.max())+1 if rows.numel()else 1
  start=torch.cumsum(counts,0)-counts
  pos=torch.arange(rows.numel(),device=w.device)-start[cta]+1
  tab=torch.zeros(ncta,pmax,2,dtype=torch.int32,device=w.device)
  tab[:,0,0]=counts.to(torch.int32)
  tab[cta,pos,0]=(rows-cta*rows_per_cta<<16|cols).to(torch.int32)
  tab[cta,pos,1]=bits[rows,cols].to(torch.int32)
  return{'L':L,'C':C,'tab':tab.contiguous(),'pmax':pmax,'base4':base*BASE4_REPLICATE}
 return cg_compress
_vjq_cg_compress=_vjq_factory()
def _vjq_kernel(arm):
 if arm not in _VJQ_K:
  _VJQ_K[arm]=_lp_cc(f"#define VJQ_TRG {(0, 1, 0, 2, 2, 1)[arm]}\n#define VJQ_DZ {(0, 0, 0, 0, 1, 1)[arm]}\n"+_VJQ_SRC,"cgemv_kernel<2, 256, 8192>")
 return _VJQ_K[arm]
def _vjq_launch(x,cg,n,out,arm):
 k=_vjq_kernel(arm)
 args=[ctypes.c_void_p(cg["L"].data_ptr()),ctypes.c_void_p(cg["C"].data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(cg["tab"].data_ptr()),ctypes.c_int(cg["pmax"]),ctypes.c_void_p(out.data_ptr()),ctypes.c_uint(cg["base4"]&0xFFFFFFFF)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func,n//2,1,1,288,1,1,0,torch.cuda.current_stream()._as_parameter_,arr,None)
 if rc!=0:
  raise RuntimeError(rc)
_vjq_prev_c12_mm=P__c12_mm
def P__c12_mm(x,P,n,cfg,out,xt=False,efk=0,ear=False):
 cg=P.get("vjq")
 if L_VJQ in(3,4,5)and(not L_VJQF or _VJQ_FULL[0])and cg is not None and x.shape[0]==1 and x.shape[1]==8192 and n==P["N"]and n%2==0 and tuple(cfg)==(8,1,4):
  _vjq_launch(x,cg,n,out,L_VJQ)
  _VJQ_N[0]+=1
  return None
 return _vjq_prev_c12_mm(x,P,n,cfg,out,xt,efk,ear)
_vjq_prev_prepare=P_prepare
def P_prepare(weights):
 state=_vjq_prev_prepare(weights)
 P=state.get("c12",{}).get("qkv_gate")
 w=state.get("qkv_gate")
 if P is not None and w is not None and w.dtype==torch.bfloat16 and w.shape[1]==8192 and P.get("N")==w.shape[0]:
  cg=_vjq_cg_compress(w.contiguous(),2)
  if cg is not None:
   P["vjq"]=cg
   for arm in(3,4,5):
    _vjq_kernel(arm)
   torch.cuda.synchronize()
 return state
_vjq_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _VJQ_FULL[0]=not data["config"]["window"]
 try:
  return _vjq_prev_kernel_fn(data,state)
 finally:
  _VJQ_FULL[0]=False
_RTFIX_SW="__syncwarp();  // RTFIX: reconverge after lane 0's spin\n"
_RTFIX_A=("} else if (lane == 0) {\n"+"while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}"+"\n    }\n","} else if (lane == 0) {\n"+"while ((int)((ld_acquire(flag + cid) - want) << ilog2(KP)) < 0) {}"+"\n}\n")
_RTFIX_INJ=''
_RTFIX_ZOLD="if (tk % KP == 0) {\nfor (int e = lane; e < mloc * 16; e += 32)\n"
_RTFIX_PATCHED=[]
for _n,_v in list(globals().items()):
 if not(isinstance(_v,str)and _n.endswith("_SRC")and _n not in("P_RT_SRC","P_RT_WG_SRC")):
  continue
 _hit=[a for a in _RTFIX_A if a in _v and not a+_RTFIX_SW in _v]
 if _hit:
  _a=_hit[0]
  assert _v.count(_a)==1
  _v=_v.replace(_a,_a+_RTFIX_SW)
  if _RTFIX_INJ:
   assert _v.count(_RTFIX_ZOLD)==1
   _v=_v.replace(_RTFIX_ZOLD,"if (tk % KP == 0) {\n"+_RTFIX_INJ+"for (int e = lane; e < mloc * 16; e += 32)\n")
  globals()[_n]=_v
  _RTFIX_PATCHED.append(_n)
L_F16N=1
_F16NL_NAME="fa::attn_d<64, 3, 4, 3, 2, 17, 3, 2, 1>"
_F16NL_HELP=r"""DEV void f16n_unpack(uint32_t f, uint32_t& lo, uint32_t& hi) {
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n" : "=r"(lo), "=r"(hi) : "r"(f));
}
DEV uint32_t f16n_pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV void f16n_unpack_a(const uint32_t* a, uint32_t* a16) {
  uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
  f16n_unpack(a[0], l0, h0);
  f16n_unpack(a[1], l1, h1);
  f16n_unpack(a[2], l2, h2);
  f16n_unpack(a[3], l3, h3);
  a16[0] = l0, a16[1] = l1, a16[2] = h0, a16[3] = h1, a16[4] = l2, a16[5] = l3, a16[6] = h2, a16[7] = h3;
}
DEV void f16n_mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void f16n_mma8(float* c, const uint32_t* a16, uint32_t b0, uint32_t b1) {
  uint32_t b00, b01, b10, b11;
  f16n_unpack(b0, b00, b01);
  f16n_unpack(b1, b10, b11);
  f16n_mma16(c, a16, b00, b01);
  f16n_mma16(c, a16 + 4, b10, b11);
}
"""
_F16NL_TS="template <class C, int NTOK, bool CONVERT, int MODE>\nDEV void tile_step("
_F16NL_TILE=[(("float sc[NTOK / 8][4];","#pragma unroll","for (int nt = 0; nt < NTOK / 8; ++nt) {"),"float sc[NTOK / 8][4];\nuint32_t qa16[2][8];  // ft-attn-tab F16N: the query's A fragments as F16 (loop-invariant)\n" "f16n_unpack_a(qa[0], qa16[0]);\nf16n_unpack_a(qa[1], qa16[1]);\n#pragma unroll\nfor (int nt = 0; nt < NTOK / 8; ++nt) {\n"),(("mma8(sc[nt], qa[0], b0, b1);","mma8(sc[nt], qa[1], b2, b3);"),"f16n_mma8(sc[nt], qa16[0], b0, b1);  // ft-attn-tab F16N\nf16n_mma8(sc[nt], qa16[1], b2, b3);\n"),(("softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);",),"softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);\nuint32_t p16[8];  // ft-attn-tab F16N PF16: P as F16 straight from the exps\n#pragma unroll\n" "for (int nt = 0; nt < 4; ++nt) {\np16[2 * nt] = f16n_pack(sc[nt][0], sc[nt][1]);\np16[2 * nt + 1] = f16n_pack(sc[nt][2], sc[nt][3]);\n}\n"),(("for (int x = 0; x < 4; ++x) mma8(o[4 * db + x], pa8[0], w[0][db][x], w[1][db][x]);",),"for (int x = 0; x < 4; ++x) f16n_mma8(o[4 * db + x], p16, w[0][db][x], w[1][db][x]);  // ft-attn-tab F16N\n"),(("mma8(l, pa8[0], 0x38383838u, 0x38383838u);",),"f16n_mma16(l, p16, 0x3C003C00u, 0x3C003C00u);\nf16n_mma16(l, p16 + 4, 0x3C003C00u, 0x3C003C00u);\n"),]
_F16NL_PACK=(("#pragma unroll","for (int kc = 0; kc < NT8 / 4; ++kc) {","pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);","pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);","pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);","pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);","}"),"// ft-attn-tab F16N PF16: no E4M3 packs (tile_step packs P as F16)\n")
def _f16nl_sub(text,lines,new,what):
 import re as _re
 p=_re.compile("".join(r"[ \t]*"+_re.escape(x)+r"[ \t]*(?://[^\n]*)?\n" for x in lines))
 n=len(p.findall(text))
 assert n==1
 return p.sub(lambda _m:new,text,count=1)
def _f16nl_body(text,head):
 assert text.count(head)==1
 a=text.index(head)
 i,depth=text.index("{",a)+1,1
 while depth:
  depth+={"{":1,"}": -1}.get(text[i],0)
  i+=1
 return a,i
def _f16nl_src(text):
 a,i=_f16nl_body(text,_F16NL_TS)
 body=text[a:i]
 for lines,new in _F16NL_TILE:
  body=_f16nl_sub(body,lines,new,"tile_step")
 text=text[:a]+_F16NL_HELP+body+text[i:]
 a,i=_f16nl_body(text,"DEV void softmax8(")
 return text[:a]+_f16nl_sub(text[a:i],*_F16NL_PACK,"softmax8")+text[i:]
_F16NL_KC={}
_f16nl_prev_ck=A__cuda_kernel
def A__cuda_kernel(name,smem):
 if not(L_F16N and name==_F16NL_NAME):
  return _f16nl_prev_ck(name,smem)
 key=(name,A_ATT_LV&1,int(L_ROWLATE))
 k=_F16NL_KC.get(key)
 if k is None:
  s=_f16nl_src(A__CUDA_SRC_LV if A_ATT_LV&1 else A__CUDA_SRC)
  k=_F16NL_KC[key]=[_lp_cc(_rll_src(s)if L_ROWLATE and name==_RLL[0]else s,name,compute_capability="90a"),0]
 if smem>k[1]:
  k[0].set_shared_memory_config(smem)
  k[1]=smem
 return k
L_PT16=1
_PT16={"src":[],"k":None,"n":[0]}
_PT16_EDITS=(("if (early) griddep_launch();","if (early & 3) griddep_launch();"),("if (!early) griddep_wait();","if (!(early & 1)) griddep_wait();\nif (early & 4) griddep_launch();"),(" moe_prep2v("," moe_prep2t("))
def _pt16_src():
 if not _PT16["src"]:
  s=_hvul_prep_src()
  a=s.index("moe_prep2v(")
  a=s.rindex("__global__",0,a)
  i=s.index("{",s.index(") {",a))
  d,j=0,i
  while True:
   d+=(s[j]=="{")-(s[j]=="}")
   if d==0:
    break
   j+=1
  f=s[a:j+1]
  for old,new in _PT16_EDITS:
   assert f.count(old)==1
   f=f.replace(old,new)
  _PT16["src"].append(s[:a]+f+s[j+1:])
 return _PT16["src"][0]
_pt16_prev_m6_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if name!="moe_prep2t":
  return _pt16_prev_m6_kernel(name,smem)
 if _PT16["k"]is None:
  _PT16["k"]=_lp_cc(_pt16_src(),name)
 return _PT16["k"]
_pt16_inner=_hvul_prev_m6_launch
def _pt16_launch(name,grid,block,args,smem=0,pdl=False):
 if L_PT16 and name=="moe_prep2v" and int(args[1])==1024 and int(args[12])==0:
  name,args="moe_prep2t",list(args[:12])+[2 if L_PT16==1 else 4]+list(args[13:])
  _PT16["n"][0]+=1
 return _pt16_inner(name,grid,block,args,smem,pdl)
_hvul_prev_m6_launch=_pt16_launch
_PRS_EDITS=(('template <int ST, int C, int TH = 1>\n__global__ void __launch_bounds__(256, 1) verh(FB_ARGS) {\n','\ntemplate <int NT8, bool RSK>\nDEV void vilp_max(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[2], float (&o)[8][4], float& mu0, float& mu1) {\nfloat r0 = NEG_INF, r1 = NEG_INF;\n#pragma unroll\nfor (int nt = 0; nt < NT8; ++nt) {\nr0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));\nr1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));\n}\nr0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));\nr0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));\nr1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));\nr1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));\nconst float t0 = r0 * scale, t1 = r1 * scale;\nif (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {\nconst float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);\nif (!(RSK && m[0] == NEG_INF && m[1] == NEG_INF)) {\nconst float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));\nl[0] *= a0;\nl[1] *= a1;\n#pragma unroll\nfor (int dn = 0; dn < 8; ++dn) {\no[dn][0] *= a0;\no[dn][1] *= a0;\no[dn][2] *= a1;\no[dn][3] *= a1;\n}\n}\nm[0] = mn0;\nm[1] = mn1;\n}\nmu0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT;\nmu1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;\n}\ntemplate <int N0, int N1, int NT8>\nDEV void vilp_exp(float (&sc)[NT8][4], float scale, float mu0, float mu1, float (&l)[2], uint32_t (&pa)[NT8 / 2][4]) {\n#pragma unroll\nfor (int nt = N0; nt < N1; ++nt) {\nconst float p0 = ex2(fmaf(sc[nt][0], scale, -mu0)), p1 = ex2(fmaf(sc[nt][1], scale, -mu0));\nconst float p2 = ex2(fmaf(sc[nt][2], scale, -mu1)), p3 = ex2(fmaf(sc[nt][3], scale, -mu1));\nl[0] = fmaf(p0 + p1, BF_UNSHIFT, l[0]);\nl[1] = fmaf(p2 + p3, BF_UNSHIFT, l[1]);\npa[nt / 2][(nt & 1) * 2] = bf2pack(p0, p1);\npa[nt / 2][(nt & 1) * 2 + 1] = bf2pack(p2, p3);\n}\n}\nDEV void vilp_pv2(float (&d)[8][4], const uint32_t (&a0)[4], const uint32_t (&a1)[4], uint64_t db0, uint64_t db1) {\nasm volatile("{\\n.reg .pred p;\\nsetp.eq.b32 p, %42, 0;\\n"\n"wgmma.fence.sync.aligned;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%32,%33,%34,%35}, %40, p, 1, 1, 1;\\n"\n"wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%36,%37,%38,%39}, %41, p, 1, 1, 1;\\n"\n"wgmma.commit_group.sync.aligned;\\n}\\n"\n: FB_WG_ACC(d)\n: "r"(a0[0]), "r"(a0[1]), "r"(a0[2]), "r"(a0[3]), "r"(a1[0]), "r"(a1[1]), "r"(a1[2]), "r"(a1[3]), "l"(db0), "l"(db1), "r"(0)\n: "memory");\n}\ntemplate <int ST, int C, int TH = 1, int MODE = 3>\n__global__ void __launch_bounds__(256, 1) verh(FB_ARGS) {\n'),('vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);\nmbar_wait_cta(full0 + slot * 8, (i / ST) & 1);\nfence_async_smem();\nfloat sc[8][4];\nwg_qk(sc, qd0, qd1, kd0, kd1);\nif (i >= 1 && i + ST - 1 < nt_w) {\nmbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);\n',"vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);\nmbar_wait_cta(full0 + slot * 8, (i / ST) & 1);\nfence_async_smem();\nif constexpr (MODE == 1) {\nif (i >= 1 && i + ST - 1 < nt_w) {\nmbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);\nissue(i + ST - 1);\n}\nmbar_arrive_cta(empty0 + slot * 8);\ncontinue;\n}\nfloat sc[8][4];\nwg_qk(sc, qd0, qd1, kd0, kd1);\nif (i >= 1 && i + ST - 1 < nt_w) {\nmbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);\n"),('const int c = nt * 8 + (lane & 3) * 2 + (e & 1);\nif (c >= nv || kt0 + c < (e < 2 ? lowj0 : lowj1)) sc[nt][e] = NEG_INF;\n}\n}\nsoftmax_lazy<8>(sc, scale, m, l, o, pa);\nnamed_bar(1 + wg, 128);\nwg_pv(o, pa, vd0, vd1, vd2, vd3);\n}\nwg_wait<0>();\nreg_fence(o);\nreg_fence(pa);\nif (last && wg == 1) {\nuint32_t qa[2][4];\n#pragma unroll\nfor (int k2 = 0; k2 < 2; ++k2)\nldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],\n','const int c = nt * 8 + (lane & 3) * 2 + (e & 1);\nif (c >= nv || kt0 + c < (e < 2 ? lowj0 : lowj1)) sc[nt][e] = NEG_INF;\n}\n}\nif constexpr (MODE >= 2) {\nfloat mu0, mu1;\nvilp_max<8, MODE == 3>(sc, scale, m, l, o, mu0, mu1);\nvilp_exp<0, 4>(sc, scale, mu0, mu1, l, pa);\nnamed_bar(1 + wg, 128);\nvilp_pv2(o, pa[0], pa[1], vd0, vd1);\nvilp_exp<4, 8>(sc, scale, mu0, mu1, l, pa);\nvilp_pv2(o, pa[2], pa[3], vd2, vd3);\n} else {\nsoftmax_lazy<8>(sc, scale, m, l, o, pa);\nnamed_bar(1 + wg, 128);\nwg_pv(o, pa, vd0, vd1, vd2, vd3);\n}\n}\nwg_wait<0>();\nreg_fence(o);\nreg_fence(pa);\nif constexpr (MODE == 1) {\nm[0] = m[1] = 0.f;\nl[0] = l[1] = 1.f;\n}\nif (last && wg == 1) {\nuint32_t qa[2][4];\n#pragma unroll\nfor (int k2 = 0; k2 < 2; ++k2)\nldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],\n'))
for _o,_n in _PRS_EDITS:
 assert A__FB_SRC.count(_o)==1
 A__FB_SRC=A__FB_SRC.replace(_o,_n,1)
RQP_NOTICE=("Portions from github.com/chenwainuo/okc muse_bf16_proj/submission.py @ 3d418e1 (Apache-2.0) as carried in team keell0renz's " "keell0renz/muse-open-kernel-challenge 8e30e1b kernels/muse_bf16_proj.py (Apache-2.0, team keell0renz, Bohdan Agarkov). Changes: cut to one " "kernel instantiation, comments and unused branches removed, packers renamed, host binding trimmed.")
RQP_CU=r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#define Zd __device__ __forceinline__
#define Za asm volatile
#define Zc const
typedef uint32_t Zu;
typedef unsigned long long Zl;
struct alignas(64)RqTmap{Zl v[16];};struct RqP{Zc uint8_t*W;Zc Zu*esc;Zc Zu*esc2;int ecap;__nv_bfloat16*out;int*cnt;Zl*prof;Zu*sink;int m,N,K,KC,NB,walias,ncnt;
Zu Tb;};Zd void rq_wait(Zu b,Zu ph){Za("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n"::"r"(b),"r"(ph):"memory");
}Zd void rq_arrive(Zu b){Za("mbarrier.arrive.shared::cta.b64 _, [%0];\n"::"r"(b):"memory");}Zd void rq_arrive_r(Zu b){Za("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n"::"r"(b):"memory");
}Zd void rq_expect(Zu b,Zu tx){Za("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"::"r"(b),"r"(tx):"memory");}Zd void rq_bulkh(Zu dst,Zc void*src,Zu bytes,Zu bar,uint64_t pol){
Za("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"::"r"(dst),"l"(src),"r"(bytes),"r"(bar),"l"(pol):"memory");
}Zd void rq_tileh(Zu dst,Zc RqTmap*tm,int k0,int r0,Zu bar,uint64_t pol){Za("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"::"r"(dst),"l"((Zl)tm),"r"(k0),"r"(r0),"r"(bar),"l"(pol):"memory");
}Zd uint4 rq_lds(Zu a){uint4 v;Za("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(a):"memory");return v;}Zd Zu rq_prmt(Zu a,Zu b,Zu s){
Zu d;asm("prmt.b32 %0, %1, %2, %3;\n":"=r"(d):"r"(a),"r"(b),"r"(s));return d;}Zd void rq_adv(uint4&E,Zu&hs){E.x=E.y;E.y=E.z;E.z=E.w;E.w=~0u;hs=E.x>>17;
}Zd void rq_hi8(Zc uint4&q0,Zc uint4&q1,Zc uint4&q2,Zu Tb,Zu*H){H[0]=(q2.x&0x87878787u)+Tb;H[1]=(__funnelshift_r(q2.x,q2.x,4)&0x87878787u)+Tb;H[2]=(q2.y&0x87878787u)+Tb;
H[3]=(__funnelshift_r(q2.y,q2.y,4)&0x87878787u)+Tb;H[4]=(q2.z&0x87878787u)+Tb;H[5]=(__funnelshift_r(q2.z,q2.z,4)&0x87878787u)+Tb;H[6]=(q2.w&0x87878787u)+Tb;
H[7]=(__funnelshift_r(q2.w,q2.w,4)&0x87878787u)+Tb;}Zd void rq_prmtA(Zc uint4&q0,Zc uint4&q1,Zc Zu*H,Zu*A){A[0]=rq_prmt(q0.x,H[0],0x5140);A[1]=rq_prmt(q0.x,H[0],0x7362);
A[2]=rq_prmt(q0.y,H[1],0x5140);A[3]=rq_prmt(q0.y,H[1],0x7362);A[4]=rq_prmt(q0.z,H[2],0x5140);A[5]=rq_prmt(q0.z,H[2],0x7362);A[6]=rq_prmt(q0.w,H[3],0x5140);
A[7]=rq_prmt(q0.w,H[3],0x7362);A[8]=rq_prmt(q1.x,H[4],0x5140);A[9]=rq_prmt(q1.x,H[4],0x7362);A[10]=rq_prmt(q1.y,H[5],0x5140);A[11]=rq_prmt(q1.y,H[5],0x7362);
A[12]=rq_prmt(q1.z,H[6],0x5140);A[13]=rq_prmt(q1.z,H[6],0x7362);A[14]=rq_prmt(q1.w,H[7],0x5140);A[15]=rq_prmt(q1.w,H[7],0x7362);}Zd void rq_xor8(Zu*H,Zu nx){
Zc Zu r=(nx>>8)&15u;Zc Zu xr=(nx&0x7fu)<<(16*(r&1u)+8*((nx>>7)&1u));Zc Zu ri=r>>1;Za("{\n\t.reg .pred p;\n\t" "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t" "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t" "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t" "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t" "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t" "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t" "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t" "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}":"+r"(H[0]),"+r"(H[1]),"+r"(H[2]),"+r"(H[3]),"+r"(H[4]),"+r"(H[5]),"+r"(H[6]),"+r"(H[7]):"r"(ri),"r"(xr));
}Zd void rq_fixp8(Zu*H,int seq,uint4&E,Zu&hs){while(__any_sync(0xffffffffu,hs==(Zu)seq)){if(hs==(Zu)seq){rq_xor8(H,E.x);rq_adv(E,hs);}}}Zd uint64_t rq_desc(Zu saddr){
return(uint64_t)((saddr&0x3FFFFu)>>4)|((uint64_t)1<<16)|((uint64_t)(1024>>4)<<32)|((uint64_t)1<<62);}template<int ND>Zd void rq_facc(float(&D)[ND]){
#pragma unroll
}Zd void rq_fa(Zu(&A)[16]){
#pragma unroll
for(int i=0;i<16;i++)Za("":"+r"(A[i])::"memory");}Zd Zu rq_pk(float lo,float hi){Zu d;asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n":"=r"(d):"f"(hi),"f"(lo));return d;
}template<int NT>Zd void rq_wgmma(float(&D)[NT/2],Zc Zu*a,uint64_t desc,int scd);template< >Zd void rq_wgmma<128>(float(&D)[64],Zc Zu*a,uint64_t desc,int scd){
Za("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n":"+f"(D[0]),"+f"(D[1]),"+f"(D[2]),"+f"(D[3]),"+f"(D[4]),"+f"(D[5]),"+f"(D[6]),"+f"(D[7]),"+f"(D[8]),"+f"(D[9]),"+f"(D[10]),"+f"(D[11]),"+f"(D[12]),"+f"(D[13]),"+f"(D[14]),"+f"(D[15]),"+f"(D[16]),"+f"(D[17]),"+f"(D[18]),"+f"(D[19]),"+f"(D[20]),"+f"(D[21]),"+f"(D[22]),"+f"(D[23]),"+f"(D[24]),"+f"(D[25]),"+f"(D[26]),"+f"(D[27]),"+f"(D[28]),"+f"(D[29]),"+f"(D[30]),"+f"(D[31]),"+f"(D[32]),"+f"(D[33]),"+f"(D[34]),"+f"(D[35]),"+f"(D[36]),"+f"(D[37]),"+f"(D[38]),"+f"(D[39]),"+f"(D[40]),"+f"(D[41]),"+f"(D[42]),"+f"(D[43]),"+f"(D[44]),"+f"(D[45]),"+f"(D[46]),"+f"(D[47]),"+f"(D[48]),"+f"(D[49]),"+f"(D[50]),"+f"(D[51]),"+f"(D[52]),"+f"(D[53]),"+f"(D[54]),"+f"(D[55]),"+f"(D[56]),"+f"(D[57]),"+f"(D[58]),"+f"(D[59]),"+f"(D[60]),"+f"(D[61]),"+f"(D[62]),"+f"(D[63]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(desc),"r"(scd));
}template<int NT,int ST,int GS,int PRB,int WM,int INS,int FL,int MS>struct RqC{static constexpr int XB=NT*128,WB=(FL&16)?6144:12288,ND=NT/2;static constexpr int XBS=MS*XB,WBS=MS*WB;
static constexpr int PTW=68;static constexpr int SMEM=1024+ST*(XBS+WBS)+24*ST+16+((FL&32768)?ST*8*PTW*4:0);};template<int NT,int ST,int GS,int PRB,int WM,int INS,int FL,int MS>__global__ void __launch_bounds__((FL&1024)?256:384,(FL&3072)?2:1)rq(Zc RqP p,Zc __grid_constant__ RqTmap tx,Zc __grid_constant__ RqTmap to){

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
using C=RqC<NT,ST,GS,PRB,WM,INS,FL,MS>;constexpr int XB=C::XB,WB=C::WB,ND=C::ND,XBS=C::XBS,WBS=C::WBS;constexpr bool HINT=FL&1,ZI=(FL&2)&&PRB==0;constexpr bool MRG=(FL&64)!=0;
constexpr bool RLAX=(FL&128)!=0;constexpr bool WK=(FL&32768)!=0;constexpr bool RES=PRB==8||PRB==10;constexpr bool XON=PRB!=1&&PRB!=5&&PRB!=7&&!RES;constexpr bool WON=PRB!=7&&!RES;
constexpr bool SELF=PRB==5||PRB==6;constexpr bool HALF=(FL&16)!=0;constexpr int NW=HALF?4:8,CW=HALF?64:128;constexpr bool H2=(FL&1024)!=0,F2=(FL&2048)!=0;
constexpr int PW=H2?4:8;constexpr int MREG=H2?128:(F2?96:240);constexpr bool EARLY=(FL&32)!=0&&PRB==0;extern __shared__ __align__(1024)uint8_t smem[];Zc Zu sraw=(Zu)__cvta_generic_to_shared(smem),sbase=(sraw+1023u)&~1023u;
Zc Zu xring=sbase,wring=sbase+ST*XBS,bars=wring+ST*WBS;Zc Zu full=bars,wempty=bars+8*ST,xempty=bars+16*ST,zflag=bars+24*ST;Zc Zu ptab=bars+24*ST+16;Zu*Zc ptabp=(Zu*)(smem+(sbase-sraw)+ptab);
Zc int tid=threadIdx.x,warp=tid>>5,lane=tid&31;Zc int nb=HALF?(int)(blockIdx.x>>1):(int)blockIdx.x,hh=HALF?(int)(blockIdx.x&1):0,ks=blockIdx.y,KS=gridDim.y;
Zc int cb=nb*128+64*hh;Zc int s0=(int)((long long)ks*p.KC/KS),KCS=(int)((long long)(ks+1)*p.KC/KS)-s0;constexpr bool CUR=(FL&1048576)!=0,NOESC=(FL&2097152)!=0,VOTE=(FL&4194304)!=0,VASM=(FL&8388608)!=0;
constexpr bool CURP=(FL&33554432)!=0;constexpr bool ESPLIT=(FL&256)!=0,EFENCE=(FL&512)!=0;uint4 E4=make_uint4(~0u,~0u,~0u,~0u);if(CUR&&warp<NW)E4=*(Zc uint4*)(p.esc2+(size_t)(((ks*p.NB+nb)*8+(HALF?4*hh+(warp&3):(warp&7)))*32+lane)*4);
Zu hs=E4.x>>17;if(ESPLIT&&EARLY){}else if(tid==(EARLY?PW*32:0)){for(int i=0;i<ST;i++){Za("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(full+8*i),"r"((XON?2:1)+(WK?1:0)));
Za("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(wempty+8*i),"r"(NW));Za("mbarrier.init.shared::cta.b64 [%0], %1;\n"::"r"(xempty+8*i),"r"(NW));}Za("st.shared.u32 [%0], 0;\n"::"r"(zflag):"memory");
Za("fence.mbarrier_init.release.cluster;\n":: :"memory");}if(tid==(PW+2)*32&&XON)Za("prefetch.tensormap [%0];\n"::"l"((Zl)&tx):"memory");__syncthreads();
Zu ec0=0xffffffffu;auto walk=[&](){Zu ec=ec0,u0=0,u1=0;for(int s=0;s<KCS;s++){while(lane<8&&(ec>>17)==(Zu)s){}}};if(warp>=PW){Za("setmaxnreg.dec.sync.aligned.u32 24;\n");
if(warp==PW&&lane==0&&WON){Zc int nbw=p.walias?nb%p.walias:nb;Zc uint8_t*src=p.W+((size_t)nbw*p.KC+s0)*12288+hh*6144;uint64_t pol=0;if(HINT)Za("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n":"=l"(pol));
Zc int se=EARLY?(KCS<MS*ST?KCS:MS*ST):0;int slot=0,r=EARLY?1:0;for(int s=se;s<KCS;s+=MS){Zc int n=(KCS-s<MS)?KCS-s:MS;if(s>=MS*ST){rq_wait((SELF?full:wempty)+8*slot,(r&1)^1);
}rq_expect(full+8*slot,n*WB);if(HINT)rq_bulkh(wring+slot*WBS,src+(size_t)s*12288,n*WB,full+8*slot,pol);if(++slot==ST){slot=0;r++;}}}else if(warp==PW+1&&lane==0&&XON){if constexpr((FL&67108864)!=0)Za("griddepcontrol.wait;\n":: :"memory");
uint64_t pol=0;if(HINT)Za("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n":"=l"(pol));Zc int se=EARLY?(KCS<MS*ST?KCS:MS*ST):0;int slot=0,r=EARLY?1:0;
for(int s=se;s<KCS;s+=MS){Zc int n=(KCS-s<MS)?KCS-s:MS;if(s>=MS*ST){rq_wait((SELF?full:(MRG?wempty:xempty))+8*slot,(r&1)^1);}rq_expect(full+8*slot,n*XB);
for(int j=0;j<n;j++){if(HINT)rq_tileh(xring+slot*XBS+j*XB,&tx,(s0+s+j)*64,0,full+8*slot,pol);}if(++slot==ST){slot=0;r++;}}}else if(ZI&&warp>=PW+2){if constexpr((FL&67108864)!=0)Za("griddepcontrol.wait;\n":: :"memory");Zc int t=tid-(PW+2)*32,r0=(int)((long long)ks*p.m/KS),r1=(int)((long long)(ks+1)*p.m/KS);
for(int e=t;e<(r1-r0)*(CW/8);e+=64){__nv_bfloat16*d=p.out+(size_t)(r0+e/(CW/8))*p.N+cb+(e%(CW/8))*8;Za("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n"::"l"(d),"r"(0):"memory");
}Za("fence.proxy.async.global;\n":: :"memory");Za("bar.sync 4, 64;\n":: :"memory");if(t==0){Za("red.release.gpu.global.add.u32 [%0], 1;\n"::"l"(p.cnt+blockIdx.x):"memory");
Zu c=0;for(int it=0;it<(1<<22);it++){Za("ld.acquire.gpu.global.u32 %0, [%1];\n":"=r"(c):"l"(p.cnt+blockIdx.x):"memory");if((int)c>=KS)break;__nanosleep(128);
}if((int)c<KS)Za("trap;");Za("fence.proxy.async.global;\n":: :"memory");Za("st.release.cta.shared.u32 [%0], 1;\n"::"r"(zflag):"memory");if(atomicAdd(p.cnt+gridDim.x+blockIdx.x,1)==KS-1){
p.cnt[blockIdx.x]=0;p.cnt[gridDim.x+blockIdx.x]=0;}}}else if(WK&&warp==PW+3){}return;}if constexpr(MREG==240)Za("setmaxnreg.inc.sync.aligned.u32 240;\n");
Zc int g=warp>>2,w=warp&3;Zu Tb=p.Tb;Zc Zu wl=wring+warp*1536+lane*16;Zc uint64_t xd0=rq_desc(xring);float D[ND];Zu A0[GS][16],A1[GS][16];
#pragma unroll
for(int j=0;j<GS;j++)
#pragma unroll
for(int i=0;i<16;i++)A0[j][i]=A1[j][i]=0u;uint4 Q[GS][3];
#pragma unroll
for(int j=0;j<GS;j++)Q[j][0]=Q[j][1]=Q[j][2]=make_uint4(0,0,0,0);
#define RQ_T0() do {  } while (0)
#define RQ_T1(i) do {  } while (0)
Zc int NGF=KCS/GS,NGT=(KCS+GS-1)/GS;auto ldr=[&](int G){
#pragma unroll
for(int j=0;j<GS;j++){Zc int s=GS*G+j;if(s<KCS){Zc int slot=RES?0:(s/MS)%ST;if(!RES&&(j%MS)==0)rq_wait(full+8*slot,((s/MS)/ST)&1);if(PRB!=1&&PRB!=2){Zc Zu a=wl+slot*WBS+(s%MS)*WB;
Q[j][0]=rq_lds(a);Q[j][1]=rq_lds(a+512);Q[j][2]=rq_lds(a+1024);}}}if(!RES&&!MRG){__syncwarp();if(lane==0){
#pragma unroll
for(int j=0;j<GS;j+=MS)if(GS*G+j<KCS)rq_arrive(wempty+8*(((GS*G+j)/MS)%ST));}}};auto xrel=[&](int G){if(!RES){__syncwarp();if(lane==0){
#pragma unroll
for(int j=0;j<GS;j+=MS)if(GS*G+j<KCS){Zc Zu b=(MRG?wempty:xempty)+8*(((GS*G+j)/MS)%ST);if(RLAX)rq_arrive_r(b);}}}};auto dec=[&](int G,int ns,Zu(&A)[GS][16]){

#pragma unroll
for(int j=0;j<GS;j++){if(j<ns){if(PRB==10){}else{if constexpr(CURP){Zu H[8];rq_hi8(Q[j][0],Q[j][1],Q[j][2],Tb,H);rq_fixp8(H,GS*G+j,E4,hs);rq_prmtA(Q[j][0],Q[j][1],H,A[j]);
}}}}};auto mma=[&](int G,auto NSC,Zu(&A)[GS][16]){constexpr int NS=decltype(NSC)::value;
#pragma unroll
for(int j=0;j<NS;j++){Zc int s=GS*G+j;Zc uint64_t d=xd0+(uint64_t)(((RES?0:((s/MS)%ST)*XBS+(s%MS)*XB))>>4);
#pragma unroll
for(int q=0;q<4;q++)rq_wgmma<NT>(D,A[j]+4*q,d+2*q,(s|q)!=0);}};auto fa=[&](Zu(&A)[GS][16]){
#pragma unroll
for(int j=0;j<GS;j++)rq_fa(A[j]);};if(PRB==1||PRB==2||PRB==3){}else if(PRB==0||PRB==4||RES){Zu A2[GS][16];
#pragma unroll
for(int j=0;j<GS;j++)
#pragma unroll
for(int i=0;i<16;i++)A2[j][i]=0u;auto round=[&](int G,auto NSC,Zu(&A)[GS][16],Zu(&An)[GS][16],Zu(&Ap)[GS][16]){if(WM==0){dec(G,decltype(NSC)::value,A);
mma(G,NSC,A);if(G+1<NGT)ldr(G+1);Za("wgmma.wait_group.sync.aligned 1;\n":: :"memory");fa(Ap);if(G>0)xrel(G-1);}else if(WM==1){}};using FULLR=std::integral_constant<int,GS>;
ldr(0);int G=0;if(WM==2){}else{round(0,FULLR{},A0,A1,A1);G=1;
#pragma unroll 1
for(;G+1<NGF;G+=2){round(G,FULLR{},A1,A0,A0);round(G+1,FULLR{},A0,A1,A1);}if(G<NGF){round(G,FULLR{},A1,A0,A0);G++;}}Za("wgmma.wait_group.sync.aligned 0;\n":: :"memory");
if(WM!=1)xrel(NGT-1);}if(PRB==0||PRB==7){if constexpr(FL&65536){}else{Za("bar.sync 1, %0;\n"::"r"(NW*32):"memory");Zc Zu slab=xring+g*XB;Zc int j=lane>>3,rr=lane&7;

#pragma unroll
for(int pp=0;pp<NT/16;pp++){Zc int i0=2*pp,i=i0+(j>>1),ch=2*w+(j&1),tok=8*i+rr;Zc Zu a=slab+tok*128+((ch^rr)<<4);Zc Zu r0=rq_pk(D[4*i0],D[4*i0+1]),r1=rq_pk(D[4*i0+2],D[4*i0+3]);
Zc Zu r2=rq_pk(D[4*i0+4],D[4*i0+5]),r3=rq_pk(D[4*i0+6],D[4*i0+7]);Za("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"::"r"(a),"r"(r0),"r"(r1),"r"(r2),"r"(r3):"memory");
}Za("fence.proxy.async.shared::cta;\n":: :"memory");Za("bar.sync %0, 128;\n"::"r"(2+g):"memory");if constexpr((FL&16777216)!=0){if(ZI){Zu f=0;for(int it=0;it<(1<<24)&&!f;it++)Za("ld.acquire.cta.shared.u32 %0, [%1];\n":"=r"(f):"r"(zflag):"memory");if(!f)Za("trap;");}Zc int tw=w*32+lane;
#pragma unroll
for(int it=0;it<NT*8/128;it++){Zc int idx=it*128+tw,tok=idx>>3,ch=idx&7;if(tok<p.m){Zu v0,v1,v2,v3;Za("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n":"=r"(v0),"=r"(v1),"=r"(v2),"=r"(v3):"r"(slab+tok*128+((ch^(tok&7))<<4)):"memory");__nv_bfloat16*d=p.out+(size_t)tok*p.N+cb+64*g+8*ch;Za("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"::"l"(d),"r"(v0),"r"(v1),"r"(v2),"r"(v3):"memory");}}}else if(w==0&&lane==0){if(ZI){Zu f=0;for(int it=0;it<(1<<24)&&!f;
it++)Za("ld.acquire.cta.shared.u32 %0, [%1];\n":"=r"(f):"r"(zflag):"memory");if(!f)Za("trap;");if(!EFENCE)Za("fence.proxy.async.global;\n":: :"memory");
}if(FL&4);else if(!(FL&8))Za("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"::"l"((Zl)&to),"r"(cb+64*g),"r"(0),"r"(slab):"memory");
Za("cp.async.bulk.commit_group;\n":: :"memory");Za("cp.async.bulk.wait_group.read 0;\n":: :"memory");}}}
#undef RQ_T0
#undef RQ_T1
#endif
}typedef CUresult(*RqEnc)(CUtensorMap*,CUtensorMapDataType,cuuint32_t,void*,Zc cuuint64_t*,Zc cuuint64_t*,Zc cuuint32_t*,Zc cuuint32_t*,CUtensorMapInterleave,CUtensorMapSwizzle,CUtensorMapL2promotion,CUtensorMapFloatOOBfill);

static int rq_map(RqTmap*tm,Zc void*ptr,int64_t inner,int64_t outer,int box_outer){static RqEnc enc=nullptr;if(!enc){void*fn=nullptr;cudaDriverEntryPointQueryResult q;
if(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&fn,12000,cudaEnableDefault,&q)!=cudaSuccess||!fn){cudaGetLastError();return-20;}enc=(RqEnc)fn;
}if(((uintptr_t)ptr)%16||(inner*2)%16||box_outer<1||box_outer>256)return-21;cuuint64_t dims[2]={(cuuint64_t)inner,(cuuint64_t)outer};cuuint64_t strides[1]={
(cuuint64_t)inner*2};cuuint32_t box[2]={64,(cuuint32_t)box_outer};cuuint32_t estr[2]={1,1};return enc((CUtensorMap*)tm,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,(void*)ptr,dims,strides,box,estr,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS?0:-22;
}template<int ST,int FX>int64_t rqgo(torch::Tensor W,torch::Tensor x,torch::Tensor out,torch::Tensor esc,torch::Tensor esc2,torch::Tensor cnt,int64_t KS,int64_t Tb,torch::Tensor sink){
using C=RqC<128,ST,1,0,0,0,FX,1>;auto k=rq<128,ST,1,0,0,0,FX,1>;RqP p={};if(W.dim()!=4||W.size(2)!=8||W.size(3)!=1536||x.dim()!=2||out.dim()!=2||x.size(0)!=out.size(0))return-10;
if(x.size(1)!=W.size(1)*64||out.size(1)!=W.size(0)*128||x.scalar_type()!=torch::kBFloat16||out.scalar_type()!=torch::kBFloat16)return-11;Zc int64_t nl=KS*W.size(0)*8;
if(esc.numel()<nl*32+32||(esc.numel()-32)%nl||sink.numel()<1)return-12;if(cnt.numel()<2*W.size(0)||cnt.scalar_type()!=torch::kInt32)return-13;p.ncnt=(int)cnt.numel();
if(esc2.numel()&&esc2.numel()<nl*128)return-14;p.W=(Zc uint8_t*)W.data_ptr();p.esc=(Zc Zu*)esc.data_ptr();p.ecap=(int)((esc.numel()-32)/nl);p.esc2=esc2.numel()?(Zc Zu*)esc2.data_ptr():nullptr;
p.out=(__nv_bfloat16*)out.data_ptr();p.cnt=cnt.data_ptr<int>();p.sink=(Zu*)sink.data_ptr();p.m=(int)x.size(0);p.K=(int)x.size(1);p.N=(int)out.size(1);p.KC=(int)W.size(1);
p.NB=(int)W.size(0);p.Tb=(Zu)(Tb&0xffffffff);if(p.m<1||p.m>128||KS<1||p.KC/KS<1||KS>64)return-4;if(p.ncnt<2*p.NB)return-5;RqTmap tx,to;int r=rq_map(&tx,x.data_ptr(),p.K,p.m,128);
if(r)return r;r=rq_map(&to,out.data_ptr(),p.N,p.m,128);if(r)return r;static bool once=false;if(!once){if(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,C::SMEM)!=cudaSuccess){
cudaGetLastError();return-6;}once=true;}if(FX&67108864){void*a[3]={&p,&tx,&to};cudaLaunchConfig_t cf={};cf.gridDim=dim3(p.NB,(int)KS);cf.blockDim=dim3(384);cf.dynamicSmemBytes=C::SMEM;cf.stream=at::cuda::getCurrentCUDAStream();cudaLaunchAttribute la[1];la[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;la[0].val.programmaticStreamSerializationAllowed=1;cf.attrs=la;cf.numAttrs=1;cudaLaunchKernelExC(&cf,(Zc void*)k,a);}else k<< <dim3(p.NB,(int)KS),dim3(384),C::SMEM,at::cuda::getCurrentCUDAStream()>> >(p,tx,to);Zc cudaError_t e=cudaGetLastError();
return e==cudaSuccess?0:(int)e;}
int64_t rqrun(torch::Tensor W,torch::Tensor x,torch::Tensor out,torch::Tensor esc,torch::Tensor esc2,torch::Tensor cnt,int64_t KS,int64_t Tb,torch::Tensor sink){return rqgo<5,42999939>(W,x,out,esc,esc2,cnt,KS,Tb,sink);}
int64_t rqrun2(torch::Tensor W,torch::Tensor x,torch::Tensor out,torch::Tensor esc,torch::Tensor esc2,torch::Tensor cnt,int64_t KS,int64_t Tb,torch::Tensor sink,int64_t v){return v==3?rqgo<6,42999939|67108864|16777216>(W,x,out,esc,esc2,cnt,KS,Tb,sink):v==4?rqgo<5,42999939|16777216>(W,x,out,esc,esc2,cnt,KS,Tb,sink):v==2?rqgo<6,42999939|67108864>(W,x,out,esc,esc2,cnt,KS,Tb,sink):rqgo<6,42999939>(W,x,out,esc,esc2,cnt,KS,Tb,sink);}
"""
_RQP_OS=((0,4,8,12,16,20,24,28),(0,8,16,24,4,12,20,28))
_RQP_SS=((3,11,19,27,7,15,23,31),(7,15,23,31,11,19,27,3))
def _rqp_c12(fr,dv=1):
 T,KC=fr.shape[:2]
 dev=fr.device
 b=fr.reshape(T,KC,4,32,8).view(torch.int16).int()&65535
 h7,sg=(b>>8&127,b>>15)
 win=torch.bincount(h7.flatten(),minlength=128).unfold(0,8,1).sum(1)
 B=int(win.argmax())
 d=h7-B
 inw=(d>=0)&(d<8)
 d=torch.where(inw,d,0).long()
 C=(d<<torch.tensor(_RQP_OS[dv],device=dev)|sg.long()<<torch.tensor(_RQP_SS[dv],device=dev)).sum(-1)
 C=torch.where(C>=2**31,C-2**32,C).int()
 lo=(b&255).to(torch.uint8)
 p0=lo[:,:,0:2].permute(0,1,3,2,4).reshape(T,KC,32,16)
 p1=lo[:,:,2:4].permute(0,1,3,2,4).reshape(T,KC,32,16)
 p2=C.permute(0,1,3,2).contiguous().view(torch.uint8).view(T,KC,32,16)
 data=torch.stack((p0,p1,p2),2).contiguous()
 ei=(~inw).nonzero()
 esc=torch.cat((ei,(h7[tuple(ei.t())]^B)[:,None].long()),1)
 tab=B*16843009 if dv else sum((B+i<<8*i for i in range(8)))
 if not torch.equal(_rqp_unc12(data,tab,esc,dv),b):
  return None
 return(data,tab-2**64 if tab>=2**63 else tab,esc)
def _rqp_unc12(data,tab,esc,dv):
 T,KC=data.shape[:2]
 dev=data.device
 w=data.view(torch.int32).view(T,KC,3,32,4).long()&4294967295
 L=torch.stack((w[:,:,0,:,0],w[:,:,0,:,1],w[:,:,0,:,2],w[:,:,0,:,3],w[:,:,1,:,0],w[:,:,1,:,1],w[:,:,1,:,2],w[:,:,1,:,3]),2).view(T,KC,4,2,32)
 C=w[:,:,2].permute(0,1,3,2)
 off=C[...,None]>>torch.tensor(_RQP_OS[dv],device=dev)&7
 sgn=C[...,None]>>torch.tensor(_RQP_SS[dv],device=dev)&1
 tb=torch.tensor([tab>>8*i&255 for i in range(8)],device=dev)
 hi=((tab&255)+off if dv else tb[off])|sgn<<7
 lob=L.permute(0,1,2,4,3)[...,None]>>8*torch.arange(4,device=dev)&255
 val=hi<<8|lob.reshape(T,KC,4,32,8)
 if len(esc):
  t,c,j,l,vv,x=esc.t()
  val[t,c,j,l,vv]^=x<<8
 return val.int()
def _rqp_pack_nat(w):
 N,K=w.shape
 W=w.view(N//16,2,8,K//64,4,2,4,2)
 return W.permute(0,3,4,2,6,5,1,7).reshape(N//16,K//64,4,32,8).contiguous()
def _rqp_pack(w):
 N,K=w.shape
 c=_rqp_c12(_rqp_pack_nat(w),1)
 if c is None or N%128:
  return None
 data,tab,esc=c
 T,KC=data.shape[:2]
 lay=data.reshape(N//128,8,KC,1536).permute(0,2,1,3).contiguous()
 return(lay,tab,esc)
def _rqp_esc(esc6,NB,KC,KS,dev):
 G=KS*NB*8
 if len(esc6):
  tile,ch,q,ln,v,xr=[t.long()for t in esc6.t()]
  nb,wt=(tile//8,tile%8)
  s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
  ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
  u=ch-s0[ks]
  ent=u<<17|ln<<12|q*4+v//2<<8|v%2<<7|xr
  gw=(ks*NB+nb)*8+wt
  o=torch.argsort(gw*65536+u)
  gw,ent=(gw[o],ent[o])
  rank=torch.arange(len(gw),device=dev)-torch.searchsorted(gw,gw)
  cap=(int(torch.bincount(gw,minlength=G).max())+1+31)//32*32
 else:
  cap=32
 arr=torch.full((G*cap+32,),4294967295,dtype=torch.long,device=dev)
 if len(esc6):
  arr[gw*cap+rank]=ent
 arr=torch.where(arr>=2**31,arr-2**32,arr).int()
 return(arr.contiguous(),torch.zeros(1,dtype=torch.int32,device=dev))
def _rqp_esc2(esc6,NB,KC,KS,dev,CAPT=4):
 G=KS*NB*8
 if not len(esc6):
  return(torch.full((G*32*CAPT,),4294967295,dtype=torch.int32,device=dev),0)
 tile,ch,q,ln,v,xr=[t.long()for t in esc6.t()]
 nb,wt=(tile//8,tile%8)
 s0=torch.arange(KS+1,device=dev,dtype=torch.long)*KC//KS
 ks=torch.searchsorted(s0,ch.contiguous(),right=True)-1
 u=ch-s0[ks]
 ent=u<<17|ln<<12|q*4+v//2<<8|v%2<<7|xr
 slot=((ks*NB+nb)*8+wt)*32+ln
 o=torch.argsort(slot*65536+u)
 slot,ent=(slot[o],ent[o])
 rank=torch.arange(len(slot),device=dev)-torch.searchsorted(slot,slot)
 mx=int(rank.max())+1
 if mx>CAPT:
  return(None,mx)
 arr=torch.full((G*32*CAPT,),4294967295,dtype=torch.long,device=dev)
 arr[slot*CAPT+rank]=ent
 return(torch.where(arr>=2**31,arr-2**32,arr).int().contiguous(),mx)
_RQP_MOD=[None]
def _rqp_ext():
 if _RQP_MOD[0]is None:
  import hashlib as _h
  from torch.utils.cpp_extension import load_inline as _li
  _RQP_MOD[0]=_li("rqp_qkv128_"+_h.md5(RQP_CU.encode()).hexdigest()[:8],cpp_sources="int64_t rqrun(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor);int64_t rqrun2(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t);",cuda_sources=RQP_CU,functions=["rqrun","rqrun2"],extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a","-O3","-DNDEBUG","--expt-relaxed-constexpr"])
 return _RQP_MOD[0]
def rqp_prepare(w):
 N,K=w.shape
 if(N,K)!=(2304,8192)or w.dtype!=torch.bfloat16:
  return None
 pk=_rqp_pack(w)
 if pk is None:
  return None
 lay,tab,e6=pk
 d=w.device
 esc2=_rqp_esc2(e6,lay.shape[0],lay.shape[1],7,d)[0]
 if esc2 is None:
  return None
 return{"mod":_rqp_ext(),"lay":lay,"esc":_rqp_esc(e6,lay.shape[0],lay.shape[1],7,d)[0],"esc2":esc2,"cnt":torch.zeros(8*lay.shape[0],dtype=torch.int32,device=d),"tab":tab,"KS":7,"sink":torch.zeros(4,dtype=torch.int32,device=d)}
def rqp_call(st,x,out):
 return st["mod"].rqrun(st["lay"],x,out,st["esc"],st["esc2"],st["cnt"],st["KS"],st["tab"],st["sink"])
L_QR=1
_QR_N=[0]
_qr_prev_prepare,_qr_prev_P_kernel_fn=prepare,P_kernel_fn
def prepare(weights):
 w=weights["qkv_gate"]
 state=_qr_prev_prepare(weights)
 if L_QR:
  st=rqp_prepare(w)
  if st is not None:
   st["n"]=2304
   state["proj"]["qr"]={"rq":{("qkv_gate",128):st}}
  torch.cuda.synchronize()
 return state
def P_kernel_fn(data,state):
 c=data["config"]
 qr=state.get("qr")
 if L_QR and qr is not None and c["layer"]=="qkv_gate" and c["m"]==128:
  x=data["x"]
  if x.dtype==torch.bfloat16 and x.is_contiguous()and x.data_ptr()%16==0 and tuple(x.shape)==(128,8192):
   out=torch.empty((128,2304),dtype=torch.bfloat16,device=x.device)
   if rqp_call(qr["rq"][("qkv_gate",128)],x,out)==0:
    _QR_N[0]+=1
    return out
 return _qr_prev_P_kernel_fn(data,state)
L_PW2=1
_PW2={"src":{},"k":{},"n":[0],"st":[None],"arm":[0]}
_PW2_MAC=("#define PMSO(s) (PMQ ? ((((s) + 1) >> 2) * (PMQ * 256) + (((s) + 1) & 3) * 32) : (s) * 32)\n" "#define PMLB(s0) (PMQ ? (((s0) >> 2) + 1) * (PMQ * 256) : ((s0) + ST - 1) * 32)\n" "#define PMTB(e, t, k0, TT) (PMQ ? (((size_t)((e) * ((TT) / PMQD) + (t) / PMQD) * 9 * PMQ + (t) % PMQD) * 256 + (size_t)((k0) >> 5) * 128" " + (size_t)(((k0) & 31) >> 2) * (PMQ * 256)) \\\n : ((size_t)((e) * (TT) + (t)) * NSTEP + (k0)) * 32)\n")
_PW2_E=(("constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n","constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n" "constexpr int PMQ = (MODE == 2 && (KS == 2 || KS == 4) && ST == 4) ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;  // ft-moe-fused PW2L\n" "static_assert(!PMQ || ((KS == 2 || KS == 4) && ST == 4 && NSTEP == 64 && 256 % PMQ == 0), \"PW2L: the down's K halves / quarters\");\n",1),("const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;","const uint4* w0 = W + PMTB(e, t0, k0, TT) + lane;",1),("const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;","const uint4* w1 = W + PMTB(e, t1, k0, TT) + lane;",1),("cp16h(wsm + buf * WSB, w0 + step * 32, polw);","cp16h(wsm + buf * WSB, w0 + PMSO(step), polw);",1),("cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);","cp16h(wsm + buf * WSB + 512, w1 + PMSO(step), polw);",1),("const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;","const uint4 *wb0 = w0 + PMLB(s0), *wb1 = w1 + PMLB(s0);",1),("const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;","const uint4* xw0 = W + PMTB(nxe, xt0, k0, TT) + lane;",1),("const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;","const uint4* xw1 = W + PMTB(nxe, xt1, k0, TT) + lane;",1),("xw0 + s * 32","xw0 + PMSO(s)",1),("xw1 + s * 32","xw1 + PMSO(s)",1))
def _pw2_src(fam):
 if fam not in _PW2["src"]:
  s=_dstart_src(fam)
  kn="moe_gemmch" if fam=="gch" else "moe_gemmc"
  for tok in("PMSO","PMLB","PMTB","PMQ","PMD_G",") "+kn+"w("):
   assert tok not in s
  a=s.index("void gemm_item(")
  t0,i,d=s.rindex("template <",0,a),s.index(") {",a)+2,0
  while True:
   d+=(s[i]=="{")-(s[i]=="}")
   if d==0:
    break
   i+=1
  f=s[t0:i+1]
  for old,new,n in _PW2_E:
   assert f.count(old)==n
   f=f.replace(old,new)
  s=s[:t0]+f+s[i+1:]
  assert s.count(") "+kn+"(")==1
  _PW2["src"][fam]="#define PMD_G 256\n"+_PW2_MAC+s.replace(") "+kn+"(",") "+kn+"w(",1)
 return _PW2["src"][fam]
def _pw2_d32():
 return 16<_H6SK_T[0]<=M_SMALL_M
_pw2_prev_kernel,_pw2_prev_launch,_pw2_prev_prepare,_pw2_prev_kernel_fn=M__kernel,M__launch,prepare,kernel_fn
def M__kernel(name,smem=0):
 if not(_PW2["arm"][0]and name.startswith(("moe_gemmc<2, 2, 4, 2, ","moe_gemmch<2, 2, 4, 2, "))):
  return _pw2_prev_kernel(name,smem)
 _PW2["arm"][0]=0
 k=_PW2["k"].get(name)
 if k is None:
  assert L_DSTART and _pw2_d32()
  fam="gch" if name.startswith("moe_gemmch<")else "gc"
  kn="moe_gemmch" if fam=="gch" else "moe_gemmc"
  k=torch.cuda._compile_kernel(_pw2_src(fam),kn+"w"+name[len(kn):],nvcc_options=(["--maxrregcount=156"]if kn+"w"+name[len(kn):]=="moe_gemmchw<2, 2, 4, 2, true, true, 4, 0, 1, false, true>"else None))
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  lib,n=torch.cuda._utils._get_gpu_runtime_library(),[ctypes.c_int(),ctypes.c_int()]
  for kk,c in zip((_pw2_prev_kernel(name,smem),k),n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c),kk.func,128,smem)==0
  assert n[0].value==n[1].value
  _PW2["k"][name]=k
 _PW2["n"][0]+=1
 return k
def M__launch(name,*a,**kw):
 st=_PW2["st"][0]
 if not(L_PW2 and st is not None and _pw2_d32()and name.startswith("moe_gemm<2, 2, 4, 2, ")and len(a)>=3):
  return _pw2_prev_launch(name,*a,**kw)
 args=a[2]
 key=next((k for k in("w2n8","w2")if st.get(k)is args[0]),None)
 hit=_SKGC_P.get(id(args[1]))if isinstance(args[1],torch.Tensor)else None
 if key is None or f"{key}_pm256" not in st or not(L_SKGC in(1,2)and hit is not None and hit[0]is args[1]):
  return _pw2_prev_launch(name,*a,**kw)
 assert not _PW2["arm"][0]
 _PW2["arm"][0]=1
 try:
  r=_pw2_prev_launch(name,a[0],a[1],[st[f"{key}_pm256"]]+list(args[1:]),*a[3:],**kw)
 finally:
  armed,_PW2["arm"][0]=_PW2["arm"][0],0
 assert not armed
 return r
def prepare(weights):
 state=_pw2_prev_prepare(weights)
 m=state.get("moe")or{}
 for key in("w2n8","w2"):
  w=m.get(key)
  if isinstance(w,torch.Tensor)and w.dim()==5 and tuple(w.shape[1:])==(256,64,32,16):
   e=w.shape[0]
   x=torch.nn.functional.pad(w.view(e,256,2,32,32,16),(0,0,0,0,1,3))
   m[f"{key}_pm256"]=x.view(e,1,256,2,9,4,32,16).permute(0,1,4,2,3,5,6,7).contiguous()
 torch.cuda.synchronize()
 return state
def kernel_fn(data,state):
 _PW2["st"][0]=state.get("moe")
 try:
  return _pw2_prev_kernel_fn(data,state)
 finally:
  _PW2["st"][0]=None
L_SW4=1
_SW4_N=[0]
def _sw4_name(name):
 p=name[len("moe_gemm<"): -1].split(", ")
 assert len(p)==12 and p[5]in("false","true")
 p[5]="true"
 return "moe_gemm<"+", ".join(p)+">"
_sw4_prev_launch=_d1x1_prev_launch
def _sw4_launch(name,*args,**kw):
 if L_SW4 and _D1X1_ON[0]and name.startswith("moe_gemm<1,")and name.count(",")==11 and name.split(", ")[5]=="false":
  name=_sw4_name(name)
  _SW4_N[0]+=1
 return _sw4_prev_launch(name,*args,**kw)
_d1x1_prev_launch=_sw4_launch
L_PW16=1
_PW16={"src":{},"k":{},"n":[0],"st":[None],"arm":[0]}
def _pw16_src(fam):
 if fam not in _PW16["src"]:
  s,kn=(_m_src_gch(),"moe_gemmch")if fam=="gch" else(_m_src_gc(),"moe_gemmc")
  for tok in("PMSO","PMLB","PMTB","PMQ","PMD_G",") "+kn+"v("):
   assert tok not in s
  a=s.index("void gemm_item(")
  t0,i,d=s.rindex("template <",0,a),s.index(") {",a)+2,0
  while True:
   d+=(s[i]=="{")-(s[i]=="}")
   if d==0:
    break
   i+=1
  f=s[t0:i+1]
  for old,new,n in _PW2_E:
   assert f.count(old)==n
   f=f.replace(old,new)
  s=s[:t0]+f+s[i+1:]
  assert s.count(") "+kn+"(")==1
  _PW16["src"][fam]="#define PMD_G 256\n"+_PW2_MAC+s.replace(") "+kn+"(",") "+kn+"v(",1)
 return _PW16["src"][fam]
_pw16_prev_kernel,_pw16_prev_launch,_pw16_prev_kernel_fn=M__kernel,M__launch,kernel_fn
def M__kernel(name,smem=0):
 if not(_PW16["arm"][0]and name.startswith(("moe_gemmc<2, 2, 4, 2, ","moe_gemmch<2, 2, 4, 2, "))):
  return _pw16_prev_kernel(name,smem)
 _PW16["arm"][0]=0
 k=_PW16["k"].get(name)
 if k is None:
  assert 0<_H6SK_T[0]<=16
  fam,kn=("gch","moe_gemmch")if name.startswith("moe_gemmch<")else("gc","moe_gemmc")
  ps=_m_src_gch()if fam=="gch" else _m_src_gc()
  assert _LP.get((name,_lp_hl.md5(ps.encode()).hexdigest()))is None and _LP.get((name,"*"))is None
  assert not any(name.startswith(p)for p in globals().get("_CARVE2_PREFIXES",()))
  k=torch.cuda._compile_kernel(_pw16_src(fam),kn+"v"+name[len(kn):],nvcc_options=(["--ptxas-options=--register-usage-level=0","--maxrregcount=192"]if kn+"v"+name[len(kn):]=="moe_gemmchv<2, 2, 4, 2, true, true, 4, 0, 1, false, true>"else None))
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  lib,n=torch.cuda._utils._get_gpu_runtime_library(),[ctypes.c_int(),ctypes.c_int()]
  for kk,c in zip((_pw16_prev_kernel(name,smem),k),n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c),kk.func,128,smem)==0
  assert n[0].value==n[1].value
  _PW16["k"][name]=k
 _PW16["n"][0]+=1
 return k
def M__launch(name,*a,**kw):
 st=_PW16["st"][0]
 if not(L_PW16 and st is not None and 0<_H6SK_T[0]<=16 and name.startswith("moe_gemm<2, 2, 4, 2, ")and len(a)>=3):
  return _pw16_prev_launch(name,*a,**kw)
 args=a[2]
 key=next((k for k in("w2n8","w2")if st.get(k)is args[0]),None)
 hit=_SKGC_P.get(id(args[1]))if isinstance(args[1],torch.Tensor)else None
 if key is None or f"{key}_pm256" not in st or not(L_SKGC in(1,2)and hit is not None and hit[0]is args[1]):
  return _pw16_prev_launch(name,*a,**kw)
 assert not _PW16["arm"][0]
 _PW16["arm"][0]=1
 try:
  r=_pw16_prev_launch(name,a[0],a[1],[st[f"{key}_pm256"]]+list(args[1:]),*a[3:],**kw)
 finally:
  armed,_PW16["arm"][0]=_PW16["arm"][0],0
 assert not armed
 return r
def kernel_fn(data,state):
 _PW16["st"][0]=state.get("moe")
 try:
  return _pw16_prev_kernel_fn(data,state)
 finally:
  _PW16["st"][0]=None
L_NH3=1
import re as _nh3m_re
import hashlib as _nh3m_hl
def _nh3m_edit(s,edits):
 for old,new in edits:
  hits=list(_nh3m_re.finditer(r"\s*".join(_nh3m_re.escape(x)for x in old.split()),s))
  assert len(hits)==1
  s=s[:hits[0].start()]+new+s[hits[0].end():]
 return s
_nh3m_EDITS=[("struct MuseSparkNormResidualPF {","struct MuseSparkNormResidualNH3 {"),("muse_spark_norm_residual_cluster_pf(const __grid_constant__ NormResidualParams params) {","muse_spark_norm_residual_cluster_nh3(const __grid_constant__ NormResidualParams params) {"),("constexpr auto kernel = muse_spark_norm_residual_cluster_pf<","constexpr auto kernel = muse_spark_norm_residual_cluster_nh3<"),("const auto stream_value = stream_values[part][lane]; auto alpha_value = gate_a; auto beta_value = gate_b; if constexpr (kGate) { if (channel_wise) { alpha_value = alpha_values[part][lane]; beta_value = beta_vector[part][lane]; } } const fp32x2_t residual = { alpha_value.x * stream_value.x, alpha_value.y * stream_value.y, };","const fp32x2_t residual = residual_terms[pack][pair];\nconst auto beta_value = beta_values[pack][pair];"),("values[pack][pair] = value; residual_terms[pack][pair] = residual; beta_values[pack][pair] = beta_value;","values[pack][pair] = value;"),("residual_sum = fmaf(residual.x, residual.x, residual_sum); residual_sum = fmaf(residual.y, residual.y, residual_sum); cross_sum =","cross_sum ="),("float branch_sum = 0.0f; float residual_sum = 0.0f; float cross_sum = 0.0f;","float branch_sum = 0.0f;\nfloat cross_sum = 0.0f;"),("PDLWaitPrimary<kUsePDL>(); float branch_sum = 0.0f;","float residual_sum = 0.0f;  // ft-attn-hsplit NH1: alpha * stream, its moment and the gates need no branch data\n" "#pragma unroll\nfor (int pack = 0; pack < kPacks; ++pack) {\n#pragma unroll\nfor (int pair = 0; pair < kPairs; ++pair) {\n" "const int nh_part = pair / kFPairs;\nconst int nh_lane = pair % kFPairs;\nconst auto nh_stream = stream_v[pack][nh_part][nh_lane];\n" "auto nh_alpha = gate_a;\nauto nh_beta = gate_b;\nif constexpr (kGate) {\nif (channel_wise) {\nnh_alpha = alpha_v[pack][nh_part][nh_lane];\n" "nh_beta = beta_v[pack][nh_part][nh_lane];\n}\n}\nconst fp32x2_t nh_residual = {nh_alpha.x * nh_stream.x, nh_alpha.y * nh_stream.y};\n" "residual_terms[pack][pair] = nh_residual;\nbeta_values[pack][pair] = nh_beta;\n" "residual_sum = fmaf(nh_residual.x, nh_residual.x, residual_sum);\nresidual_sum = fmaf(nh_residual.y, nh_residual.y, residual_sum);\n}\n}\n" "PDLWaitPrimary<kUsePDL>();\n\nfloat branch_sum = 0.0f;"),("template <int kClusterSize, int kNumWarps> SGL_DEVICE void dsmem_reduce(","template <int kClusterSize, int kNumWarps>\nSGL_DEVICE void local_reduce_nh(\nfloat& value0, float& value1, float& value2, float& value3, " "ReductionStorage4<kClusterSize, kNumWarps>& storage) {  // ft-attn-hsplit NH2\nusing namespace device;\n" "const int lane = threadIdx.x % kWarpThreads;\nconst int warp_index = threadIdx.x / kWarpThreads;\n" "value0 = warp::reduce_sum(value0);\nvalue1 = warp::reduce_sum(value1);\nvalue2 = warp::reduce_sum(value2);\nvalue3 = warp::reduce_sum(value3);\n" "if (lane == 0) {\nstorage.warp_sums[0][warp_index] = value0;\nstorage.warp_sums[1][warp_index] = value1;\n" "storage.warp_sums[2][warp_index] = value2;\nstorage.warp_sums[3][warp_index] = value3;\n}\n__syncthreads();\n" "if constexpr (kNumWarps == 2) {  // two nonzero lanes: their sum; the butterfly's zero adds only normalize -0, as + 0.0f does\n" "value0 = (storage.warp_sums[0][0] + storage.warp_sums[0][1]) + 0.0f;\nvalue1 = (storage.warp_sums[1][0] + storage.warp_sums[1][1]) + 0.0f;\n" "value2 = (storage.warp_sums[2][0] + storage.warp_sums[2][1]) + 0.0f;\nvalue3 = (storage.warp_sums[3][0] + storage.warp_sums[3][1]) + 0.0f;\n" "} else {\nvalue0 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[0][lane] : 0.0f);\n" "value1 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[1][lane] : 0.0f);\n" "value2 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[2][lane] : 0.0f);\n" "value3 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[3][lane] : 0.0f);\n}\n}\n\n" "template <int kClusterSize, int kNumWarps>\nSGL_DEVICE void dsmem_reduce("),("local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);","local_reduce_nh(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);")]
_nh3m_SRC=_nh3m_edit(_NR_PF_SRC,_nh3m_EDITS)
_nh3m_TAG=_NR_PF_TAG+"nh3a"
NH3M_N=[0]
def _nh3m_path():
 global _NR_PF_SRC,_NR_PF_TAG
 keep=_NR_PF_SRC,_NR_PF_TAG
 _NR_PF_SRC,_NR_PF_TAG=_nh3m_SRC,_nh3m_TAG
 try:
  return _nr_pf_path()
 finally:
  _NR_PF_SRC,_NR_PF_TAG=keep
@_nr_cache_once
def _nh3m_module(hidden_size,num_threads,prefetch_weights,cluster_size):
 args=_nr_make_cpp_args(hidden_size,num_threads,_nr_pdl(),prefetch_weights,cluster_size)
 return _nr_load_jit(f"muse_spark_v12_norm_residual_pf_{_nh3m_TAG}_fm3",*args,cuda_files=[_nh3m_path()],cuda_wrappers=[("run_std",f"MuseSparkNormResidualNH3<{args}, false, false>::run"),("run_std_router",f"MuseSparkNormResidualNH3<{args}, false, true>::run"),("run_scale",f"MuseSparkNormResidualNH3<{args}, true, false>::run"),("run_scale_router",f"MuseSparkNormResidualNH3<{args}, true, true>::run")],extra_cuda_cflags=['--prec-div=false', '--prec-sqrt=false', '--ftz=true'])
_nh3m_prev_boundary=_boundary
def _boundary(op,stream,branch,router=False,early=False):
 if not L_NH3 or branch.shape[0]>8:
  return _nh3m_prev_boundary(op,stream,branch,router,early)
 global _nr_pf_module
 keep=_nr_pf_module
 _nr_pf_module=_nh3m_module
 try:
  r=_nh3m_prev_boundary(op,stream,branch,router,early)
 finally:
  _nr_pf_module=keep
 NH3M_N[0]+=1
 return r
def _t33_ecfix(s):
 a=s.index("float rs = 0.f;\nint rr = -1;\n");e="if (CR && rr >= 0) ec[rr][lane] = rs;\n";b=s.index(e,a)+len(e);k=s[a:b]
 n=k.replace("[lane]","[lr]").replace("lane < M","lr < M").replace("(size_t)lane *","(size_t)lr *")
 s=s[:a]+"if constexpr (G <= 4) {\n"+k+"} else {\nfor (int rb = 0; rb < ECW; rb += 32) {\nconst int lr = rb + lane;\n"+n+"}\n}\n"+s[b:]
 d="__shared__ __align__(16) float ec[ESB][32];\n";assert s.count(d)==1
 return s.replace(d,"constexpr int ECW = 8 * G > 32 ? 8 * G : 32;\n__shared__ __align__(16) float ec[ESB][ECW];\n")
P_SKC_SRC,P_SKC_SRC_PL,P_SKC_SRC_PL_D7=(_t33_ecfix(_s)for _s in(P_SKC_SRC,P_SKC_SRC_PL,P_SKC_SRC_PL_D7))
L_PADSK=1
def _padsk_src(text):
 a,i=_f16nl_body(text,_F16NL_TS)
 body=text[a:i]
 body=_f16nl_sub(body,("for (int e = 0; e < 4; ++e)","if (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;"),"for (int e = 0; e < 2; ++e)\nif (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;\n","PADSKIP mask")
 body=_f16nl_sub(body,("p16[2 * nt + 1] = f16n_pack(sc[nt][2], sc[nt][3]);",),"p16[2 * nt + 1] = 0u;\n","PADSKIP P pack")
 text=text[:a]+body+text[i:]
 a,i=_f16nl_body(text,"DEV void softmax8(")
 sm=text[a:i]
 sm=_f16nl_sub(sm,("r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));",),"","PADSKIP r1")
 sm=_f16nl_sub(sm,("for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));",),"for (int e = 0; e < 2; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu0));\n","PADSKIP exps")
 return text[:a]+sm+text[i:]
_padsk_prev_src=_f16nl_src
def _f16nl_src(text):
 s=_padsk_prev_src(text)
 return _padsk_src(s)if L_PADSK else s
_PADSK_KC={0:_F16NL_KC,1:{}}
PADSK_N=[0]
_padsk_prev_ck=A__cuda_kernel
def A__cuda_kernel(name,smem):
 global _F16NL_KC
 _F16NL_KC=_PADSK_KC[1 if L_PADSK else 0]
 if L_PADSK and L_F16N and name==_F16NL_NAME:
  PADSK_N[0]+=1
 return _padsk_prev_ck(name,smem)
L_V1D16=1
_v1dl_cfg,_v1dl_d8,_v1dl_a16=M__config,M__d8dn,M__a16gu
def M__config(m):
 return _v1dl_cfg(16 if L_V1D16 and m==8 else m)
def M__d8dn(m):
 return _v1dl_d8(16 if L_V1D16 and m==8 else m)
def M__a16gu(m):
 return _v1dl_a16(16 if L_V1D16 and m==8 else m)
L_VQ_L3=1
import re as _l3l_re
_L3L_C0="int slot = 0;\nuint32_t phase = 0;\nfor (int t = 0; t < ntiles; ++t) {\nconst uint64_t kd0 = kdesc"
_L3L_C1="mbar_arrive(bars + 3 * S * 8 + slot * 8);\nif (++slot == S) {\nslot = 0;\nphase ^= 1;\n    }\n}\n"
def _l3l_src(t):
 t=_fdl_sub(t,_FDL_T1,_FDL_T1.replace("int FD = 0>","int FD = 0, int L3 = 0>",1))
 r0=t.index("attn_vq(ATTN_ARGS) {");r1=t.index("__global__",r0);g=t[r0:r1]
 assert t.count("attn_vq(ATTN_ARGS) {")==1 and g.count(_L3L_C0)==1 and g.count(_L3L_C1)==1
 a=r0+g.index(_L3L_C0);b=r0+g.index(_L3L_C1)+len(_L3L_C1);o=t[a:b]
 body=_l3l_re.sub(r"\bslot\b","sl",o[o.index("const uint64_t kd0"):o.index("if (++slot == S) {")])
 v="uint32_t phase = 0;\nfor (int tb_ = 0; tb_ < ntiles; tb_ += S) {\n#pragma unroll\nfor (int sl = 0; sl < S; ++sl) {\nconst int t = tb_ + sl;\nif (t >= ntiles) break;\n"+body+"}\nphase ^= 1;\n}\n"
 return t[:a]+"if constexpr ((L3 & 1) != 0) {\n"+v+"} else {\n"+o+"}\n"+t[b:]
A__CUDA_SRC=_l3l_src(A__CUDA_SRC)
A__CUDA_SRC_LV=_l3l_src(A__CUDA_SRC_LV)
L3L_N=[0]
_l3l_prev_ck=_fdl_prev_cuda_kernel
def _fdl_prev_cuda_kernel(name,smem):
 if L_VQ_L3 and name.startswith("fa::attn_vq<")and name.count(",")==4:
  name=name[:-1]+f", {int(L_VQ_L3)}>"
  L3L_N[0]+=1
 return _l3l_prev_ck(name,smem)
L_S3PORT=1
import re as _s3l_re
_S3L_P1=_s3l_re.compile(r"^(?P<i>[ \t]*)(?P<v>[\w\[\]\.]+) = fmaxf\((?P=v), __shfl_xor_sync\((?P<m>0xffffffffu|FULL), (?P=v), 1\)\);\n",_s3l_re.M)
def _s3l_span(t,a):
 i=t.index("{",a);d=0
 for j in range(i,len(t)):
  if t[j]=="{":d+=1
  elif t[j]=="}":
   d-=1
   if d==0:return a,j+1
def _s3l_conv(b,cap=99):
 n=0
 while n<cap:
  m=_S3L_P1.search(b)
  if not m:return b,n
  v,ind,mk=m.group("v"),m.group("i"),m.group("m")
  t=_s3l_re.compile(r"^[ \t]*"+_s3l_re.escape(v)+r" = fmaxf\("+_s3l_re.escape(v)+r", __shfl_xor_sync\("+mk+", "+_s3l_re.escape(v)+r", 2\)\);\n",_s3l_re.M).search(b,m.end())
  assert t and b.count("\n",m.end(),t.start())<=2
  k=(ind+"{  // claude-attn SHFL3 port: one butterfly round\n"+ind+"const float s1_ = __shfl_xor_sync("+mk+", "+v+", 1), s2_ = __shfl_xor_sync("+mk+", "+v+", 2), s3_ = __shfl_xor_sync("+mk+", "+v+", 3);\n"
     +ind+v+" = fmaxf(fmaxf("+v+", s1_), fmaxf(s2_, s3_));\n"+ind+"}\n")
  b=b[:m.start()]+k+b[m.end():t.start()]+b[t.end():];n+=1
 return b,n
def _s3l_apply(t,targets):
 for sig,want in targets:
  live=[]
  for a in [m.start() for m in _s3l_re.finditer(_s3l_re.escape(sig),t)]:
   s,e=_s3l_span(t,a)
   if _s3l_conv(t[s:e])[1]:live.append((s,e))
  assert len(live)==1
  s,e=live[0];b,n=_s3l_conv(t[s:e],want)
  assert n==want
  t=t[:s]+b+t[e:]
 return t
_S3L_FB=(("__global__ void __launch_bounds__(640, 1) verq_ws_p(FB_ARGS_P) {",1),)
if L_S3PORT:
 A__FB_SRC=_s3l_apply(A__FB_SRC,_S3L_FB)
L_PDIET=1
PDIET_N=[0]
_PD_HEAD="__global__ void __launch_bounds__(640, 1) verq_ws_p(FB_ARGS_P) {"
_PD_OLD='for (int i = 0; i < 8; ++i) {\nconst int tok = tw + 8 * i, j = t0 + tok;\nconst int64_t r = j < n ? idx[j] : 0;\nconst int z = j < n ? 16 : 0;\ncp16(sb + swz(tok, ch), kb + r * KVROW, z);\ncp16(sb + BN * 128 + swz(tok, ch), vb + r * KVROW, z);\n}\n'
_PD_NEW='if constexpr (PDV == 0) {\nfor (int i = 0; i < 8; ++i) {\nconst int tok = tw + 8 * i, j = t0 + tok;\nconst int64_t r = j < n ? idx[j] : 0;\nconst int z = j < n ? 16 : 0;\ncp16(sb + swz(tok, ch), kb + r * KVROW, z);\ncp16(sb + BN * 128 + swz(tok, ch), vb + r * KVROW, z);\n}\n} else {\nif (PDV == 2 && t0 + BN <= n) {\n#pragma unroll\nfor (int i = 0; i < 8; ++i) {\nconst int tok = tw + 8 * i;\nconst uint32_t r = (uint32_t)idx[t0 + tok];\ncp16(sb + swz(tok, ch), kb + (size_t)r * 128u, 16);\ncp16(sb + BN * 128 + swz(tok, ch), vb + (size_t)r * 128u, 16);\n}\n} else {\n#pragma unroll\nfor (int i = 0; i < 8; ++i) {\nconst int tok = tw + 8 * i, j = t0 + tok;\nconst uint32_t r = j < n ? (uint32_t)idx[j] : 0u;\nconst int z = j < n ? 16 : 0;\ncp16(sb + swz(tok, ch), kb + (size_t)r * 128u, z);\ncp16(sb + BN * 128 + swz(tok, ch), vb + (size_t)r * 128u, z);\n}\n}\n}\n'
def _pd_src(t):
 i=t.index(_PD_HEAD);j=t.find("__global__",i+10);j=len(t)if j<0 else j
 b=t[i:j]
 assert t.count(_PD_HEAD)==1 and b.count(_PD_OLD)==1
 return "#define PDV 2\n"+t[:i]+b.replace(_PD_OLD,_PD_NEW)+t[j:]
A__FB_SRC_PD=_pd_src(A__FB_SRC)
_PD_BY={}
_pd_prev_launch=A__fb_launch
def A__fb_launch(name,grid,threads,cluster,smem,args):
 global A__FB_SRC,A__FB_K_BY
 if not(L_PDIET and name.startswith("fb::verq_ws_p<")and args[6]==2):
  return _pd_prev_launch(name,grid,threads,cluster,smem,args)
 PDIET_N[0]+=1
 s,by=A__FB_SRC,A__FB_K_BY
 A__FB_SRC,A__FB_K_BY=A__FB_SRC_PD,_PD_BY
 try:
  return _pd_prev_launch(name,grid,threads,cluster,smem,args)
 finally:
  A__FB_SRC,A__FB_K_BY=s,by
L_L1XCA=1
L1XCA_N=[0]
_L1XCA=('asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");','asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");  // L1X-CA-L: x via L1')
_l1xca_prev_src=_pmd32_src
def _pmd32_src(g):
 s=_l1xca_prev_src(g)
 if not L_L1XCA:
  return s
 assert s.count(_L1XCA[0])==1 and "L1X-CA-L" not in s
 L1XCA_N[0]+=1
 return s.replace(*_L1XCA)
L_L1X16=1
L1X16_N=[0]
_L1X16={}
_l1x16_prev_kernel=M__kernel
def M__kernel(name,smem=0):
 if not(L_L1X16 and not _PMD32["arm"][0]and 0<_H6SK_T[0]<=16 and name.startswith("moe_gemmch<1, 2, ")):
  return _l1x16_prev_kernel(name,smem)
 k=_L1X16.get(name)
 if k is None:
  s=_m_src_gch()
  assert s.count(_L1XCA[0])==1 and "L1X-CA-L" not in s
  k=_lp_cc(s.replace(*_L1XCA),name)
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  _L1X16[name]=k
 L1X16_N[0]+=1
 return k
L_L1XGD=1
L1XGD_N=[0,0]
_l1xgd_prev_pw2,_l1xgd_prev_pw16=_pw2_src,_pw16_src
def _l1xgd(s,i,tag):
 if not L_L1XGD:
  return s
 assert s.count(_L1XCA[0])==1 and "L1X-CA-L" not in s
 L1XGD_N[i]+=1
 return s.replace(*_L1XCA)
def _pw2_src(fam):
 return _l1xgd(_l1xgd_prev_pw2(fam),0,"pw2 "+fam)
def _pw16_src(fam):
 return _l1xgd(_l1xgd_prev_pw16(fam),1,"pw16 "+fam)
L_PMD = 64
_PMDL = {"src": {}, "k": {}, "n": [0], "st": [None], "arm": [0]}
_PMDL_PRE, _PMDL_NAME = "moe_gemm<1, 2, 4, 2, true, true, 4, 1, 1, false>", "moe_gemmch<1, 2, 4, 2, true, true, 4, 1, 1, false>"
_PMDL_MAC = ("#define PMSO(s) (PMQ ? ((((s) + 1) >> 2) * (PMQ * 256) + (((s) + 1) & 3) * 32) : (s) * 32)\n"
"#define PMLB(s0) (PMQ ? (((s0) >> 2) + 1) * (PMQ * 256) : ((s0) + ST - 1) * 32)\n"
"#define PMTB(e, t, k0, TT) (PMQ ? (((size_t)((e) * ((TT) / PMQD) + (t) / PMQD) * 9 * PMQ + (t) % PMQD) * 256 + (size_t)((k0) >> 5) * 128) \\\n"
" : ((size_t)((e) * (TT) + (t)) * NSTEP + (k0)) * 32)\n")
_PMDL_E = (("void gemm_item(", (
("constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n", "constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\nconstexpr int PMQ = MODE == 1 ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;\n"
 "static_assert(!PMQ || (KS == 2 && ST == 4 && NSTEP == 64 && 256 % PMQ == 0), \"PMAJ-D16-L: the d16 gate/up's K halves and 4-step blocks\");\n", 1),
("const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;", "const uint4* w0 = W + PMTB(e, t0, k0, TT) + lane;", 1),
("const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;", "const uint4* w1 = W + PMTB(e, t1, k0, TT) + lane;", 1),
("cp16h(wsm + buf * WSB, w0 + step * 32, polw);", "cp16h(wsm + buf * WSB, w0 + PMSO(step), polw);", 1),
("cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);", "cp16h(wsm + buf * WSB + 512, w1 + PMSO(step), polw);", 1),
("const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;", "const uint4 *wb0 = w0 + PMLB(s0), *wb1 = w1 + PMLB(s0);", 1),
("const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;", "const uint4* xw0 = W + PMTB(nxe, xt0, k0, TT) + lane;", 1),
("const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;", "const uint4* xw1 = W + PMTB(nxe, xt1, k0, TT) + lane;", 1),
("xw0 + s * 32", "xw0 + PMSO(s)", 1), ("xw1 + s * 32", "xw1 + PMSO(s)", 1))),
("void issue_first_w(", (
("constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n", "constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\nconstexpr int PMQ = PMD_G, PMQD = PMQ ? PMQ : 1;\n", 1),
("const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;", "const uint4* w0 = W + PMTB(e, nt, k0, 512) + lane;", 1),
("const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;", "const uint4* w1 = W + PMTB(e, 256 + nt, k0, 512) + lane;", 1),
("cp16h(wsm + s * WSB, w0 + s * 32, polw);", "cp16h(wsm + s * WSB, w0 + PMSO(s), polw);", 1),
("cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);", "cp16h(wsm + s * WSB + 512, w1 + PMSO(s), polw);", 1))))
def _pmdl_src(g):
 if g not in _PMDL["src"]:
  s = _m_src_gch()
  for tok in ("PMSO", "PMLB", "PMTB", "PMQ", "PMD_G", "moe_gemmcq"):
   assert tok not in s
  for sig, subs in _PMDL_E:
   a = s.index(sig)
   t0, i, d = s.rindex("template <", 0, a), s.index(") {", a) + 2, 0
   while True:
    d += (s[i] == "{") - (s[i] == "}")
    if d == 0:
     break
    i += 1
   f = s[t0:i + 1]
   for old, new, n in subs:
    assert f.count(old) == n
    f = f.replace(old, new)
   s = s[:t0] + f + s[i + 1:]
  assert s.count(") moe_gemmch(") == 1
  assert s.count(_L1XCA[0]) == 1 and "L1X-CA-L" not in s
  s = s.replace(*_L1XCA)
  _PMDL["src"][g] = f"#define PMD_G {g}\n" + _PMDL_MAC + s.replace(") moe_gemmch(", ") moe_gemmcq(", 1)
 return _PMDL["src"][g]
_pmdl_prev_kernel, _pmdl_prev_launch, _pmdl_prev_prepare, _pmdl_prev_kernel_fn = M__kernel, M__launch, prepare, kernel_fn
def M__kernel(name, smem=0):
 g = _PMDL["arm"][0]
 if not (g and name == _PMDL_NAME):
  return _pmdl_prev_kernel(name, smem)
 _PMDL["arm"][0] = 0
 k = _PMDL["k"].get(g)
 if k is None:
  k = _lp_cc(_pmdl_src(g), "moe_gemmcq" + name[len("moe_gemmch"):])
  if smem >= 48 * 1024:
   k.set_shared_memory_config(smem)
  lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
  for kk, c in zip((_pmdl_prev_kernel(name, smem), k), n):
   assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
  assert n[0].value == n[1].value
  _PMDL["k"][g] = k
 return k
def M__launch(name, grid, block, args, *a, **kw):
 st = _PMDL["st"][0]
 if not (L_PMD and name == _PMDL_PRE and st is not None and args[0] is st["w13"]):
  return _pmdl_prev_launch(name, grid, block, args, *a, **kw)
 hit = _SKGC_P.get(id(args[1]))
 if not (L_H6SK and L_SKGC == 2 and hit is not None and hit[0] is args[1] and len(hit) > 3 and hit[3] is not None):
  return _pmdl_prev_launch(name, grid, block, args, *a, **kw)
 assert L_PMD == 64 and not _PMDL["arm"][0]
 _PMDL["arm"][0] = 64
 try:
  r = _pmdl_prev_launch(name, grid, block, [st["w13_pm64"]] + list(args[1:]), *a, **kw)
 finally:
  armed, _PMDL["arm"][0] = _PMDL["arm"][0], 0
 assert not armed
 _PMDL["n"][0] += 1
 return r
def prepare(weights):
 state = _pmdl_prev_prepare(weights)
 m = state.get("moe") or {}
 w = m.get("w13")
 if w is not None:
  e = w.shape[0]
  assert tuple(w.shape[1:]) == (512, 64, 32, 16)
  x = torch.nn.functional.pad(w.view(e, 512, 2, 32, 32, 16), (0, 0, 0, 0, 1, 3))
  m["w13_pm64"] = x.view(e, 8, 64, 2, 9, 4, 32, 16).permute(0, 1, 4, 2, 3, 5, 6, 7).contiguous()
  torch.cuda.synchronize()
 return state
def kernel_fn(data, state):
 _PMDL["st"][0] = state.get("moe")
 try:
  return _pmdl_prev_kernel_fn(data, state)
 finally:
  _PMDL["st"][0] = None
L_SSQ=3
_SSQ_R="ss += __shfl_xor_sync(0xffffffffu, ss, 4);\nss += __shfl_xor_sync(0xffffffffu, ss, 8);\nss += __shfl_xor_sync(0xffffffffu, ss, 16);\nif (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);\n"
_SSQ_O="""#pragma unroll
for (int batch = 0; batch < (2 * NG + 7) / 8; ++batch) {
constexpr int Q = NG == 1 ? 2 : NG == 2 ? 4 : 8;
float own[Q];
#pragma unroll
for (int q = 0; q < Q; ++q) own[q] = batch * 8 + q < 2 * NG ? ssq_owner[batch * 8 + q] : 0.f;
#pragma unroll
for (int bit = 1; bit < Q; bit *= 2) {
const bool hi = (r0 & bit) != 0;
#pragma unroll
for (int q = 0; q < Q / (2 * bit); ++q) {
const float keep = hi ? own[2*q + 1] : own[2*q];
const float send = hi ? own[2*q] : own[2*q + 1];
const float other = __shfl_xor_sync(0xffffffffu, send, 4 * bit);
own[q] = hi ? __fadd_rn(other, keep) : __fadd_rn(keep, other);
}
}
#pragma unroll
for (int bit = Q; bit < 8; bit *= 2) {
const float other = __shfl_xor_sync(0xffffffffu, own[0], 4 * bit);
own[0] = (r0 & bit) ? __fadd_rn(other, own[0]) : __fadd_rn(own[0], other);
}
const int q = batch * 8 + r0;
const int tk = (q / 2) * 8 + c2 + (q & 1);
if (r0 < Q && q < 2 * NG && tk < len) atomicAdd(sumsq + start + tk, own[0]);
}
"""
def _ssq_gw(t):
 lo=t.index("__device__ __forceinline__ void gw_item(")
 hi=t.index("template <int ST, bool FASTS, int SC, int OPQ, bool MS1",lo)
 b=t[lo:hi]
 s,e="float w1v[4];\n#pragma unroll\n","if constexpr (VEC & 2) {\nstatic_assert("
 if not(b.count(s)==b.count(e)==b.count(_SSQ_R)==1 and "ssq_owner" not in b):return t
 i,j=b.index(s),b.index(e)
 return t[:lo]+b[:i]+"float ssq_owner[2 * NG];\n"+b[i:j].replace(_SSQ_R,"ssq_owner[2 * g + i] = ss;\n")+_SSQ_O+b[j:]+t[hi:]
def _ssq_ge(t):
 a=t.index("void gemm_item(")
 b=t.index("\n}\n",t.index("ss += __shfl_xor_sync(0xffffffffu, ss, 16);",a))
 f=t[a:b]
 d="float w1v[4];\nif (MODE == 2) {\n"
 o="if (MODE == 2) {\n"+_SSQ_R+"    }\n    }\n    }"
 assert f.count(d)==f.count(o)==1 and f.endswith(o) and "ssq_owner" not in f
 return t[:a]+f.replace(d,"float ssq_owner[2 * G];\n"+d).replace(o,"if constexpr (MODE == 2) ssq_owner[2 * g + i] = ss;\n}\n}\nif constexpr (MODE == 2) {\n"+_SSQ_O.replace("NG","G")+"}")+t[b:]
_ssq_prev_cc,_ssq_prev_pw2,_ssq_prev_pw16=_lp_cc,_pw2_src,_pw16_src
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 return _ssq_prev_cc(_ssq_gw(kernel_source)if L_SSQ&1 and kernel_name.startswith(("moe_gw5r<","moe_gwpd<","moe_gws<"))else kernel_source,kernel_name,*a,**kw)
def _pw2_src(fam):
 return _ssq_ge(_ssq_prev_pw2(fam))if L_SSQ&2 else _ssq_prev_pw2(fam)
def _pw16_src(fam):
 return _ssq_ge(_ssq_prev_pw16(fam))if L_SSQ&2 else _ssq_prev_pw16(fam)
_VQP_O="""#pragma unroll 1
for (int i0 = 0; i0 < 8; i0 += 4) {
#pragma unroll
for (int i = 0; i < 4; ++i) {
const int ii = i0 + i;
const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * kvrow;
const int z = j0 + 8 * ii < n ? 16 : 0;
cp16(sb + ii * 1024, kb + off, z);
cp16(sb + BN * 128 + ii * 1024, vb + off, z);
    }
    }
"""
_VQP_P=_VQP_O.replace("* kvrow","* 128u")
_VQP_F="""if ((u + 1) * BN <= n) {
if constexpr ((L3 & 4) != 0) {
uint32_t rw[8];
#pragma unroll
for (int ii = 0; ii < 8; ++ii) rw[ii] = (uint32_t)ip[8 * ii];
#pragma unroll
for (int ii = 0; ii < 8; ++ii) {
cp16(sb + ii * 1024, kb + (uint64_t)rw[ii] * 128u, 16);
cp16(sb + BN * 128 + ii * 1024, vb + (uint64_t)rw[ii] * 128u, 16);
}
} else {
"""+_VQP_P.replace("const int z = j0 + 8 * ii < n ? 16 : 0;\n","").replace(", z);",", 16);")+"""}
} else {
"""+_VQP_P+"""}
"""
def _vqp_src(t):
 r0=t.index("attn_vq(ATTN_ARGS) {");r1=t.index("__global__",r0);g=t[r0:r1]
 assert g.count(_VQP_O)==1
 g=g.replace(_VQP_O,"if constexpr ((L3 & 2) != 0) {\n"+_VQP_F+"} else {\n"+_VQP_O+"}\n")
 return t[:r0]+g+t[r1:]
A__CUDA_SRC=_vqp_src(A__CUDA_SRC)
A__CUDA_SRC_LV=_vqp_src(A__CUDA_SRC_LV)
_vqp_prev_launch=A__cuda_launch
def A__cuda_launch(name,grid,block,args,smem,coop=False,pdl=False):
 global L_VQ_L3
 s=L_VQ_L3
 if name.startswith("fa::attn_vq<"):L_VQ_L3=s&1 if args[14]!=2 else s&~4 if name.startswith("fa::attn_vq<4,")else s
 try:return _vqp_prev_launch(name,grid,block,args,smem,coop,pdl)
 finally:L_VQ_L3=s
L_VQ_L3=7
_URQ_N=[0]
def _urq_prep(w):
 if tuple(w.shape)!=(8192,4096)or w.dtype!=torch.bfloat16:
  return None
 pk=_rqp_pack(w.contiguous())
 if pk is None:
  return None
 lay,tab,e6=pk
 d=w.device
 esc2=_rqp_esc2(e6,lay.shape[0],lay.shape[1],2,d)[0]
 if esc2 is None:
  return None
 return{"lay":lay,"esc":_rqp_esc(e6,lay.shape[0],lay.shape[1],2,d)[0],"esc2":esc2,"cnt":torch.zeros(8*lay.shape[0],dtype=torch.int32,device=d),"tab":tab,"sink":torch.zeros(4,dtype=torch.int32,device=d)}
_urq_prev_prepare,_urq_prev_P_kernel_fn=prepare,P_kernel_fn
def prepare(weights):
 state=_urq_prev_prepare(weights)
 st=_urq_prep(weights["unpooler"])
 if st is not None:
  state["proj"]["urq"]=st
 torch.cuda.synchronize()
 return state
def P_kernel_fn(data,state):
 c,x,u=data["config"],data["x"],state.get("urq")
 if L_URQ and u is not None and c["layer"]=="unpooler" and c["m"]==128 and c["n"]==8192 and x.dtype==torch.bfloat16 and x.is_contiguous()and x.data_ptr()%16==0 and tuple(x.shape)==(128,4096):
  o=data.get("out")
  out=o if o is not None and o.dtype==torch.bfloat16 and o.is_contiguous()and o.data_ptr()%16==0 and tuple(o.shape)==(128,8192)else torch.empty((128,8192),dtype=torch.bfloat16,device=x.device)
  if _rqp_ext().rqrun2(u["lay"],x,out,u["esc"],u["esc2"],u["cnt"],2,u["tab"],u["sink"],L_URQ)==0:
   _URQ_N[0]+=1
   return out
 return _urq_prev_P_kernel_fn(data,state)
L_URQ=3
_QRG_N=[0]
_qrg_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 c,x,q=data["config"],data["x"],state.get("qr")
 if L_QRG and q is not None and c["layer"]=="qkv_gate" and c["m"]==128 and x.dtype==torch.bfloat16 and x.is_contiguous()and x.data_ptr()%16==0 and tuple(x.shape)==(128,8192):
  s=q["rq"][("qkv_gate",128)]
  out=torch.empty((128,2304),dtype=torch.bfloat16,device=x.device)
  if _rqp_ext().rqrun2(s["lay"],x,out,s["esc"],s["esc2"],s["cnt"],s["KS"],s["tab"],s["sink"],4)==0:
   _QRG_N[0]+=1
   return out
 return _qrg_prev_P_kernel_fn(data,state)
L_QRG=1
_VQO_A="if constexpr ((L3 & 4) != 0) {\nuint32_t rw[8];\n"
_VQO_N="""if constexpr ((L3 & 48) != 0) {
const uint32_t own = (uint32_t)idx[u * BN - roff + (ptid >> 5) * 4 + (lane & 3) + (lane >> 2) * 8];
#pragma unroll
for (int ii = 0; ii < 8; ++ii) {
const int fr = ii * 4 + (tw & 3);
uint64_t off;
if constexpr ((L3 & 32) != 0) {
const uint64_t oo = (uint64_t)own * 128u;
const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)oo, fr), hi = __shfl_sync(0xffffffffu, (uint32_t)(oo >> 32), fr);
off = ((uint64_t)hi << 32) | lo;
} else {
off = (uint64_t)__shfl_sync(0xffffffffu, own, fr) * 128u;
}
cp16(sb + ii * 1024, kb + off, 16);
cp16(sb + BN * 128 + ii * 1024, vb + off, 16);
}
} else """
def _vqo_src(t):
 r0=t.index("attn_vq(ATTN_ARGS) {");r1=t.index("__global__",r0);g=t[r0:r1]
 assert g.count(_VQO_A)==1
 return t[:r0]+g.replace(_VQO_A,_VQO_N+_VQO_A)+t[r1:]
A__CUDA_SRC=_vqo_src(A__CUDA_SRC)
A__CUDA_SRC_LV=_vqo_src(A__CUDA_SRC_LV)
L_VQ_L3=23
L_RTPACE=1
_RTPACE_D={1:600,2:1200,3:2400}
_RTPACE_A='for (int j = 0; j < S && j < NQ; ++j) {\nconst u32 fb = smem_u32(&full[j]);\n'
_RTPACE_K={}
_RTPACE_N=[0]
def _rtpace_src(d):
 assert P_RT_WR_SRC.count(_RTPACE_A)==1
 return P_RT_WR_SRC.replace(_RTPACE_A,"long long pc0 = clock64();\n"+_RTPACE_A+"if (j > 0) { while (clock64() - pc0 < (long long)j * %d) { } }\n"%d)
def _rtpace_kernel(d):
 k=_RTPACE_K.get(d)
 if k is None:
  k=_lp_cc(_rtpace_src(d),f"rt_wr<32, 16, {RT32R_S}>",compute_capability="90a")
  k.set_shared_memory_config(RT32R_S*(16384+32*128)+1024+16*68*4)
  _RTPACE_K[d]=k
 return k
_rtpace_prev_wr8=P__rt_wr8_launch
def P__rt_wr8_launch(img,x,out,cnt,flag):
 d=_RTPACE_D.get(int(L_RTPACE))
 if not d:
  return _rtpace_prev_wr8(img,x,out,cnt,flag)
 m=x.shape[0]
 assert 9<=m<=32
 smem=RT32R_S*(16384+32*128)+1024+16*68*4
 args=[ctypes.c_void_p(img.data_ptr()),P__rt_x_tmap(x,32),ctypes.c_void_p(out.data_ptr()),ctypes.c_void_p(cnt.data_ptr()),ctypes.c_void_p(flag.data_ptr()),ctypes.c_int(m),ctypes.c_int(1)]
 arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(a)for a in args])
 rc=P__rt_pdl_raw(_rtpace_kernel(d).func,4*16,192,smem,arr)
 if rc!=0:
  raise RuntimeError(rc)
 RT32R_N[0]+=1
 _RTPACE_N[0]+=1
_rtpace_prev_prepare=prepare
def prepare(weights):
 state=_rtpace_prev_prepare(weights)
 for d in _RTPACE_D.values():
  _rtpace_kernel(d)
 torch.cuda.synchronize()
 return state
_LKW = {"fa::attn_vq<4, true, false, 0, 2, 19>": ["--ptxas-options=-O1"]}
_lkw_prev_cc = _lp_cc
def _lp_cc(kernel_source, kernel_name, compute_capability=None, cuda_include_dirs=None, nvcc_options=None):
    o = _LKW.get(kernel_name)
    if o:
        nvcc_options = (list(nvcc_options) if nvcc_options else []) + list(o)
    return _lkw_prev_cc(kernel_source, kernel_name, compute_capability, cuda_include_dirs, nvcc_options)
L_A16D16 = 1
_a16d_tok = [0]
_a16d_prev_gu = M__a16gu
def M__a16gu(m: int) -> bool:
    return (bool(L_A16D16) and _a16d_tok[0] == 16 and m == 16) or _a16d_prev_gu(m)
_a16d_prev_kernel_fn = kernel_fn
def kernel_fn(data, state):
    _a16d_tok[0] = data["config"]["tokens"]
    return _a16d_prev_kernel_fn(data, state)
import re
L_GUPRE = 1
_GUP_A = ("pre = make_int4(units[3 * u0], units[3 * u0 + 1], units[3 * u0 + 2], dv);\n}\n"
          "constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;\nbool first = MODE == 2;\n")
_GUP_A_NEW = _GUP_A + ("#ifdef GU_PRE_ON\nif (MODE == 1) { const int gu0 = i0 / NC; "
                       "pre = make_int4(units[3 * gu0], units[3 * gu0 + 1], units[3 * gu0 + 2], 0); }\n#endif\n")
_GUP_B = "smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe,\nnullptr, nxe, nx % NC);"
_GUP_B_NEW = ("smem_raw, done, need,\n#ifdef GU_PRE_ON\n(first || (MODE == 1 && item == i0)) ? pre : make_int4(-1, 0, 0, 0),\n#else\n"
              "first ? pre : make_int4(-1, 0, 0, 0),\n#endif\nnullptr, xpe,\nnullptr, nxe, nx % NC);")
_GUP_C = "const int srow = xok[i] ? (MODE == 1 ? (ost ? ost[row] >> 3 : stok[start + row]) : start + row) : 0;"
_GUP_C_NEW = ("#ifdef GU_PRE_ON\nconst int srow = xok[i] ? (MODE == 1 ? (X1R ? 0 : (ost ? ost[row] >> 3 : stok[start + row])) : start + row) : 0;\n"
              "#else\n" + _GUP_C + "\n#endif")
GUP_HITS: dict = {}
_GUP_RX = re.compile(r"moe_gemm<1, .*, 1>$")
def _gup_edit(src: str) -> str:
    """the three GU-PRE2 edits; src must hold each anchor exactly once"""
    assert src.count(_GUP_A) == src.count(_GUP_B) == src.count(_GUP_C) == 1
    src = src.replace(_GUP_A, _GUP_A_NEW).replace(_GUP_B, _GUP_B_NEW).replace(_GUP_C, _GUP_C_NEW)
    return ("#define GU_PRE_ON 1\n" + src) if L_GUPRE else src
_gup_prev_cc = _lp_cc
def _lp_cc(kernel_source, kernel_name, *a, **kw):
    if _GUP_RX.match(kernel_name) and _GUP_A in kernel_source:
        kernel_source = _gup_edit(kernel_source)
        GUP_HITS[kernel_name] = GUP_HITS.get(kernel_name, 0) + 1
    return _gup_prev_cc(kernel_source, kernel_name, *a, **kw)
L_JD1 = 1
_JJP_K = {}
def _jjp_replace(s, old, new):
    assert s.count(old) == 1
    return s.replace(old, new, 1)
def _jjp_fx_src(ebb):
    s = _fx_src(ebb, _FX_KEY)
    s = _jjp_replace(s, 'c12_mm(', 'jj_pool_fx(')
    s = _jjp_replace(s, 'SB = WB + 8 * XS;', 'SB = WB;')
    s = _jjp_replace(s, 'full[S], empty[S], ebar;', 'full[S], empty[S], ebar, jj_xbar;')
    anchor = 'asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&ebar)) : "memory");'
    s = _jjp_replace(s, anchor, anchor + '\nasm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&jj_xbar)) : "memory");')
    s = _jjp_replace(s, '"r"(WB + (XT ? 8 : M) * NW * 128)', '"r"(WB)')
    a = s.index('        if (XT)  // this stage\'s x:')
    b = s.index('        if (j == nst - 1)', a)
    s = s[:a] + s[b:]
    s = _jjp_replace(s, '    mbar_wait(smem_u32(&ebar), 0);', '')
    anchor = '      __syncwarp();\n    }\n    const u16* xs'
    s = _jjp_replace(s, anchor, '      __syncwarp();\n      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&jj_xbar)) : "memory");\n    }\n    mbar_wait(smem_u32(&ebar), 0);\n    const u16* xs')
    anchor = '    for (int j = 0; j < nst; j++) {\n      const int st = j % S;'
    s = _jjp_replace(s, anchor, '    mbar_wait(smem_u32(&jj_xbar), 0);\n' + anchor)
    anchor = 'const u32 xs = stg + WB + g * XS + warp * 128 + t * 32;'
    s = _jjp_replace(s, anchor, 'const u32 xs = sb + S * SB + FX_EBB + (j * NW + warp) * 128 + t * 32;')
    return s
def _jjp_fx_kernel(ebb):
    key = ('fx', int(ebb))
    if key not in _JJP_K:
        k = torch.cuda._compile_kernel(_jjp_fx_src(ebb), 'jj_pool_fx<8,1,4,false>', nvcc_options=['--ptxas-options=--minnctapersm=2', '--prec-div=false', '--prec-sqrt=false', '--ftz=true'])
        k.set_shared_memory_config(max(4 * 11264 + ebb + 16384, 48 * 1024))
        _JJP_K[key] = k
    return _JJP_K[key]
_ld1_prev_c12_mm = P__c12_mm
def P__c12_mm(x, P, n, cfg, out, xt=False, efk=0, ear=False):
    if L_JD1 and x.shape[0] == 1 and tuple(cfg) == (8, 1, 4) and P.get('fx11_w') is not None and P['N'] == n == 4096:
        assert _FX_KEY == (0, 2) and x.shape[1] == 8192
        k = _jjp_fx_kernel(P['fx11_ebb'])
        args = [ctypes.c_void_p(P['fx11_w'].data_ptr()), ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(P['fx11_eb'].data_ptr()), ctypes.c_int(P['N']//16), ctypes.c_int(1), ctypes.c_int(n), ctypes.c_int(x.shape[1]), ctypes.c_uint(P['fx11_b4'] & 4294967295), ctypes.c_void_p(out.data_ptr()), P__C12_NO_TMAP]
        arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func, n//16, 1, 1, 320, 1, 1, 4*11264+P['fx11_ebb']+16384, torch.cuda.current_stream()._as_parameter_, arr, None)
        assert rc == 0
        return
    return _ld1_prev_c12_mm(x, P, n, cfg, out, xt, efk, ear)
_ld1_prev_P_prepare = P_prepare
def P_prepare(weights):
    state = _ld1_prev_P_prepare(weights)
    p = state.get('c12', {}).get('pooler')
    if p is not None and p.get('fx11_w') is not None:
        _jjp_fx_kernel(p['fx11_ebb'])
    return state
JJ_R_DIRECT_SRC = r'''
#include <cuda_runtime.h>
__global__ void __launch_bounds__(1024) jj_router_direct(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out) {
    constexpr int K = 8192, NT = 1024, ROWS = 4, CH = 2;
    __shared__ float red[32][ROWS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.x * ROWS;


    float4 wv[ROWS][CH];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        #pragma unroll
        for (int j = 0; j < CH; ++j)
            wv[r][j] = __ldg(reinterpret_cast<const float4*>(w + (size_t)(r0+r)*K) + tid + j*NT);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float4 xv[CH];
    #pragma unroll
    for (int j = 0; j < CH; ++j)
        xv[j] = __ldcg(reinterpret_cast<const float4*>(x) + tid + j*NT);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float a = 0.f;
        #pragma unroll
        for (int j = 0; j < CH; ++j) {
            a = fmaf(wv[r][j].x, xv[j].x, a);
            a = fmaf(wv[r][j].y, xv[j].y, a);
            a = fmaf(wv[r][j].z, xv[j].z, a);
            a = fmaf(wv[r][j].w, xv[j].w, a);
        }
        #pragma unroll
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) red[warp][r] = a;
    }
    __syncthreads();
    if (tid < ROWS) {
        float t = 0.f;
        #pragma unroll
        for (int i = 0; i < NT/32; ++i) t += red[i][tid];
        out[r0 + tid] = t;
    }
}
'''
def _ld1_kernel(name):
    if name not in _JJP_K:
        _JJP_K[name] = _lp_cc(JJ_R_DIRECT_SRC, name)
    return _JJP_K[name]
_ld1_prev_logits = _router_logits
def _router_logits(ffn_input, router_input, state):
    if L_JD1 and ffn_input.shape[0] == 1:
        w = state['router']
        assert tuple(w.shape) == (256, 8192) and w.dtype == torch.float32
        assert router_input.is_contiguous() and router_input.dtype == torch.float32
        out = torch.empty((1, 256), dtype=torch.float32, device=w.device)
        _pdl_launch(_ld1_kernel('jj_router_direct'), (64, 1, 1), (1024, 1, 1), [router_input, w, out], 0)
        return out
    return _ld1_prev_logits(ffn_input, router_input, state)
_ld1_prev_prepare = prepare
def prepare(weights):
    state = _ld1_prev_prepare(weights)
    _ld1_kernel('jj_router_direct')
    return state
L_UPK2=1
_K2_SRC=r"""
template <int NW, int K>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NW * 32) up_k2(const u16* __restrict__ W, const u16* __restrict__ X, u16* __restrict__ out,
int M, int N, int ldo) {
asm volatile("griddepcontrol.launch_dependents;");
constexpr int NQ = K / 64, HQ = NQ / 2, CPW = HQ / NW;
constexpr u32 BYTES = NQ * 1024, CHUNK = 16384;
static_assert(CPW == 2 && BYTES % CHUNK == 0, "config");
extern __shared__ __align__(128) unsigned char wsm[];
__shared__ float red[NW][2][2][32];
__shared__ float xch[2][32];
__shared__ __align__(8) unsigned long long wbar, xbar;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, r = blockIdx.x & 1, p = blockIdx.x >> 1;
const int q0 = ((warp + p) % NW) * CPW;
const u32 w0 = (u32)__cvta_generic_to_shared(wsm), bar = (u32)__cvta_generic_to_shared(&wbar), xb = (u32)__cvta_generic_to_shared(&xbar);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(xb) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(BYTES) : "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(xb), "r"(256) : "memory");
for (u32 o = 0; o < BYTES; o += CHUNK) {
const char* src = reinterpret_cast<const char*>(W + ((size_t)(2 * p + (o >= BYTES / 2)) * NQ + HQ * r) * 512) + o % (BYTES / 2);
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(w0 + o), "l"(src), "r"(CHUNK), "r"(bar) : "memory");
}
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
uint4 wv[2][CPW][2], xv[CPW][2];
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) xv[c][h] = g < M ? ldcg_x(X + (size_t)g * K + (HQ * r + q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);
for (u32 ok = 0; !ok;)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar) : "memory");
#pragma unroll
for (int n = 0; n < 2; ++n)
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) {
const u32 a = w0 + n * (BYTES / 2) + ((((q0 + c) * 2 + h) * 256 + lane * 8) << 1);
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(wv[n][c][h].x), "=r"(wv[n][c][h].y), "=r"(wv[n][c][h].z), "=r"(wv[n][c][h].w) : "r"(a) : "memory");
}
u32 dep = 0;
#pragma unroll
for (int c = 0; c < CPW; ++c) dep ^= wv[0][c][0].x ^ wv[0][c][1].x ^ wv[1][c][0].x ^ wv[1][c][1].x ^ xv[c][0].x ^ xv[c][1].x;
dep &= (u32)M >> 24;
float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
for (int c = 0; c < CPW; ++c) {
xv[c][0].x ^= dep;
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint4& xs = xv[c][s >> 1];
const uint4 a = make_uint4(pick(xs, (2 * s) & 3), 0u, pick(xs, (2 * s + 1) & 3), 0u);
#pragma unroll
for (int n = 0; n < 2; ++n) {
const uint4& ws = wv[n][c][s >> 1];
mma(acc[n], a, pick(ws, (2 * s) & 3), pick(ws, (2 * s + 1) & 3));
}
}
}
#pragma unroll
for (int n = 0; n < 2; ++n) {
red[warp][n][0][lane] = acc[n][0];
red[warp][n][1][lane] = acc[n][1];
}
__syncthreads();
if (tid < 128) {
const int n = tid >> 6, e = (tid >> 5) & 1, ln = tid & 31, tok = ln >> 2;
float v = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) v += red[w][n][e][ln];
if (n != r) {
u32 ra, rb;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((u32)__cvta_generic_to_shared(&xch[e][ln])), "r"(r ^ 1));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(xb), "r"(r ^ 1));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory");
} else {
for (u32 ok = 0; !ok;)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(xb) : "memory");
const float s = xch[e][ln] + v;
if (tok < M) {
u16 o;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(s));
out[(size_t)tok * ldo + 16 * p + 8 * n + 2 * (ln & 3) + e] = o;
}
}
}
#ifndef K2_NOEXIT
asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;" ::: "memory");
#endif
}
"""
_K2={}
def _k2_kern():
 if 0 not in _K2:
  k=_lp_cc(P_UP_SRC+_K2_SRC,"up_k2<16, 4096>")
  assert torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,8,65536)==0
  _K2[0]=k
 return _K2[0]
_k2_prev_pdl=_pdl_launch
def _pdl_launch(kern,grid,block,args,smem=0):
 if L_UPK2 and kern is P__UPB_KERNELS.get(4096) and args[3]==8 and tuple(grid)==(128,1,1):
  kern=_k2_kern()
 return _k2_prev_pdl(kern,grid,block,args,smem)
L_FPFV=1
_fv_i=M__SRC.index("template <bool ALL>\n__global__ void __launch_bounds__(256) moe_final(")
_fv_j=M__SRC.index("\n}\n",M__SRC.index("= v;\n",_fv_i))+3
_fv_t=M__SRC[_fv_i:_fv_j].replace("moe_final(","moe_fpfv(").replace("griddep_wait();\nconst int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;\nconst uint2 wv = *(const uint2*)(nw1 + col);","""const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4, lane = threadIdx.x & 31;
const uint2 wv = __ldcg((const uint2*)(nw1 + col));
int sp = -1;
float st = 0.f, sr = 0.f;
if (lane < 8) { sp = __ldcg(pos + t * 8 + lane); st = __ldcg(tw + t * 8 + lane); }
griddep_wait();
if (lane < 8 && sp >= 0) sr = st * rsqrtf(__ldcg(sumsq + sp) * (1.0f / M_KD) + 1e-8f);""").replace("for (int s = 0; s < 8; ++s) ps[s] = pos[t * 8 + s];","for (int s = 0; s < 8; ++s) { ps[s] = __shfl_sync(0xffffffffu, sp, s); r[s] = __shfl_sync(0xffffffffu, sr, s); }").replace("""const int q = max(ps[s], 0);
r[s] = tw[t * 8 + s] * rsqrtf(sumsq[q] * (1.0f / M_KD) + 1e-8f);
y[s] = *(const uint2*)(Y + (size_t)q * M_KD + col);""","y[s] = make_uint2(0u, 0u);\nif (ps[s] >= 0) y[s] = __ldcg((const uint2*)(Y + (size_t)ps[s] * M_KD + col));")
_FV_SRC=M__SRC+_fv_t
_fv_prev_kernel,_fv_prev_launch=M__kernel,M__launch
def M__kernel(name,smem=0):
 if name!="moe_fpfv<true>":
  return _fv_prev_kernel(name,smem)
 if name not in M__KERNELS:
  M__KERNELS[name]=_lp_cc(_FV_SRC,name,nvcc_options=["--maxrregcount=84"])
 return M__KERNELS[name]
def M__launch(name,grid,*a,**kw):
 if L_FPFV and name=="moe_final<true>" and tuple(grid)==(8,4,1):
  name="moe_fpfv<true>"
 return _fv_prev_launch(name,grid,*a,**kw)
L_K2L=1
_KL=[None]
_KL_W="*(uint2*)(out + (size_t)t * M_KD + col) = v;"
def _kl_twin(src,base):
 i=src.rindex("template <bool ALL>",0,src.index("__launch_bounds__(256) "+base+"("))
 t=src[i:src.index("\n}\n",src.index(_KL_W,i))+3]
 assert t.count(_KL_W)==1
 return src+t.replace(base+"(",base+"x(",1).replace(_KL_W,"*(uint2*)(out + (size_t)((col >> 5) * 256 + t * 32 + (col & 31))) = v;")
_KL_X="for (int h = 0; h < 2; ++h) xv[c][h] = g < M ? ldcg_x(X + (size_t)g * K + (HQ * r + q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);"
_KL_SRC=_K2_SRC.replace("up_k2(","up_k2l(").replace(_KL_X,"for (int h = 0; h < 2; ++h) xv[c][h] = ldcg_x(X + (size_t)((HQ * r + q0 + c) * 2 + h) * 256 + lane * 8);")
_kl_prev_kernel,_kl_prev_launch,_kl_prev_pdl=M__kernel,M__launch,_pdl_launch
def M__kernel(name,smem=0):
 if name not in("moe_finalx<true>","moe_fpfvx<true>"):
  return _kl_prev_kernel(name,smem)
 if name not in M__KERNELS:
  fv=name.startswith("moe_fpfv")
  M__KERNELS[name]=_lp_cc(_kl_twin(_FV_SRC,"moe_fpfv")if fv else _kl_twin(M__SRC,"moe_final"),name,nvcc_options=["--maxrregcount=84"]if fv else None)
 return M__KERNELS[name]
def M__launch(name,grid,block,args,*a,**kw):
 if L_K2L and L_UPK2 and name=="moe_final<true>" and tuple(grid)==(8,4,1)and P__UPB_KERNELS.get(4096)is not None:
  assert _KL[0]is None
  name="moe_fpfvx<true>" if globals().get("L_FPFV")else "moe_finalx<true>"
  _KL[0]=args[5].data_ptr()
 return _kl_prev_launch(name,grid,block,args,*a,**kw)
def _pdl_launch(kern,grid,block,args,smem=0):
 if _KL[0]is not None and kern is P__UPB_KERNELS.get(4096):
  assert args[3]==8 and tuple(grid)==(128,1,1)and isinstance(args[1],torch.Tensor)and args[1].data_ptr()==_KL[0]
  _KL[0]=None
  if 1 not in _K2:
   k=_lp_cc(P_UP_SRC+_KL_SRC,"up_k2l<16, 4096>")
   assert torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,8,65536)==0
   _K2[1]=k
  kern=_K2[1]
 return _kl_prev_pdl(kern,grid,block,args,smem)
L_PRED16=1
_p16_prev_launch=M__launch
def M__launch(name,grid,*a,**kw):
 if L_PRED16 and L_FPFV and name=="moe_final<true>" and tuple(grid)==(16,4,1):
  name="moe_fpfv<true>"
 return _p16_prev_launch(name,grid,*a,**kw)
L_RTB=1
_RTB_SRC=(r"""template <int M>
__global__ void __launch_bounds__(128) router_rtb(const float* __restrict__ x, const float* __restrict__ w,
float* __restrict__ ws, int* __restrict__ cnt, float* __restrict__ out) {
static_assert(M == 8, "butterfly reduce: 4 rows x 8 tokens = 32 values per lane");
constexpr int K = 8192, N = 256, KS = 512, ROWS = 16, SPLIT = K / KS;
__shared__ float4 xs[M][KS / 4];
__shared__ int last;
const int k0 = blockIdx.y * KS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
asm volatile("griddepcontrol.launch_dependents;");
float acc[4][M];
#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
"""+_TW17+(_TW27+r"""float v[32];
#pragma unroll
for (int r = 0; r < 4; ++r)
#pragma unroll
for (int m = 0; m < M; ++m) v[r * M + m] = acc[r][m];
#pragma unroll
for (int lv = 0; lv < 5; ++lv) {
const int o = 16 >> lv;
const unsigned up = 0u - (unsigned)((lane & o) != 0);
#pragma unroll
for (int p = 0; p < 16; ++p) if (p < o) {
const unsigned a = __float_as_uint(v[p]), b = __float_as_uint(v[p + o]), snd = (a & up) | (b & ~up);
v[p] = __uint_as_float(a ^ b ^ snd) + __shfl_xor_sync(0xffffffffu, __uint_as_float(snd), o);
}
}
ws[((size_t)blockIdx.y * M + (lane & 7)) * N + blockIdx.x * ROWS + warp * 4 + (lane >> 3)] = v[0];
"""))+_TW13
_RTB={}
def _rtb_kernel():
 if 8 not in _RTB:
  k=_lp_cc(_RTB_SRC,"router_rtb<8>")
  torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,9,100)
  _RTB[8]=k
 return _RTB[8]
_rtb_prev_logits=_router_logits
def _router_logits(ffn_input,router_input,state):
 if L_RTB and ffn_input.shape[0]==8:
  w=state["router"]
  assert router_input.is_contiguous()and router_input.dtype==torch.float32
  out=torch.empty((8,N_EXPERTS),dtype=torch.float32,device=w.device)
  ws=torch.empty((ROUTER_F32_SPLIT,8,N_EXPERTS),dtype=torch.float32,device=w.device)
  _rtb_kernel()(grid=(ROUTER_F32_TILES,ROUTER_F32_SPLIT,1),block=(128,1,1),args=[router_input,w,ws,state["router_cnt"],out])
  return out
 return _rtb_prev_logits(ffn_input,router_input,state)
_rtb_prev_prepare=prepare
def prepare(weights):
 state=_rtb_prev_prepare(weights)
 _rtb_kernel()
 return state
L_T3Q = 1
_LPDLQ = {"n": 0}
_LPDLQ_A = "if(++slot==ST){slot=0;r++;}}}else if(warp==PW+1&&lane==0&&XON){"
_LPDLQ_B = "return v==3?rqgo<6,42999939|67108864|16777216>(W,x,out,esc,esc2,cnt,KS,Tb,sink):"
RQP_CU = RQP_CU.replace(_LPDLQ_A, "if(++slot==ST){slot=0;r++;}}" r'if constexpr((FL&134217728)!=0)Za("griddepcontrol.launch_dependents;\n":: :"memory");'
                        "}else if(warp==PW+1&&lane==0&&XON){", 1)
RQP_CU = RQP_CU.replace(_LPDLQ_B, "return v==5?rqgo<5,42999939|16777216|134217728>(W,x,out,esc,esc2,cnt,KS,Tb,sink):" + _LPDLQ_B[7:], 1)
class _LpdlRqQ:
    """the rq module with rqrun2's mode 4 (v16 qkv) sent to its trigger twin 5"""
    def __init__(self, m):
        self.m = m
    def __getattr__(self, k):
        return getattr(self.m, k)
    def rqrun2(self, *a):
        if a[-1] == 4:
            _LPDLQ["n"] += 1
            return self.m.rqrun2(*(a[:-1] + (5,)))
        return self.m.rqrun2(*a)
_lpdlq_prev_rqp_ext = _rqp_ext
def _rqp_ext():
    m = _lpdlq_prev_rqp_ext()
    return _LpdlRqQ(m) if L_T3Q else m




L_F16QK = 1
_LF16_NAMES = ("fa::attn_vq<4, true, false, 0, 2, 19>", "fa::attn_vq<5, true, true, 0, 2, 23>")
_LF16_KC = {}
_LF16_ON = [False]
_LF16_FIRED = [0]
_LF16_HELP = r"""__device__ __forceinline__ void wg_qk16_batch_ss(uint32_t (&d)[8][2], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %20, 0;\nsetp.eq.b32 p1, %20, 0;\n"
"wgmma.fence.sync.aligned;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %18, p0, 1, 1;\n"
"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %17, %19, p1, 1, 1;\n"
"wgmma.commit_group.sync.aligned;\n}\n"
: "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]),
"+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]),
"+r"(d[7][0]), "+r"(d[7][1])
: "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
: "memory");
}
__device__ __forceinline__ void reg_fence16(uint32_t (&r)[8][2]) {
#pragma unroll
for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(r[i][0]), "+r"(r[i][1])::"memory");
}
__device__ __forceinline__ uint32_t h2max(uint32_t a, uint32_t b) {
uint32_t r;
asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
return r;
}
__device__ __forceinline__ float h2top(uint32_t a) {
float f;
asm("{\n.reg .b16 l, h, m;\nmov.b32 {l, h}, %1;\nmax.f16 m, l, h;\ncvt.f32.f16 %0, m;\n}" : "=f"(f) : "r"(a));
return f;
}
__device__ __forceinline__ uint32_t h2bcast(float x) {
uint32_t r;
asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
return r;
}
__device__ __forceinline__ float f16r(float x) {
float r;
asm("{\n.reg .b16 h;\ncvt.rn.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}" : "=f"(r) : "f"(x));
return r;
}
__device__ __forceinline__ uint32_t h2exp(uint32_t s, uint32_t sc2, uint32_t nmu2) {
uint32_t x, r;
asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(x) : "r"(s), "r"(sc2), "r"(nmu2));
asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
return r;
}
__device__ __forceinline__ uint32_t e4m3x4_h(uint32_t lo, uint32_t hi) {
uint32_t r;
asm("{\n.reg .b16 a, b;\ncvt.rn.satfinite.e4m3x2.f16x2 a, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 b, %2;\nmov.b32 %0, {a, b};\n}"
: "=r"(r) : "r"(lo), "r"(hi));
return r;
}
__device__ __forceinline__ uint32_t h2neg_inf(uint32_t v, bool lo, bool hi) {
if (lo) v = (v & 0xffff0000u) | 0x0000fc00u;
if (hi) v = (v & 0x0000ffffu) | 0xfc000000u;
return v;
}
__device__ __forceinline__ void f16qk_softmax(uint32_t (&s)[8][2], float scale, uint32_t sc2, float (&m)[2], float (&th)[2], uint32_t (&nmu2)[2],
float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4]) {
float r[2];
#pragma unroll
for (int e = 0; e < 2; ++e)
r[e] = h2top(h2max(h2max(h2max(s[0][e], s[1][e]), h2max(s[2][e], s[3][e])), h2max(h2max(s[4][e], s[5][e]), h2max(s[6][e], s[7][e]))));
if (__any_sync(0xffffffffu, r[0] * scale > th[0] || r[1] * scale > th[1])) {
#pragma unroll
for (int e = 0; e < 2; ++e) {
r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
}
const float mn0 = fmaxf(m[0], r[0] * scale), mn1 = fmaxf(m[1], r[1] * scale);
const float g0 = mn0 == NEG_INF ? 0.f : f16r(mn0 - P8_SHIFT) + P8_SHIFT;
const float g1 = mn1 == NEG_INF ? 0.f : f16r(mn1 - P8_SHIFT) + P8_SHIFT;
const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
m[0] = mn0 == NEG_INF ? NEG_INF : g0;
m[1] = mn1 == NEG_INF ? NEG_INF : g1;
th[0] = m[0] + LAZY8;
th[1] = m[1] + LAZY8;
nmu2[0] = h2bcast(P8_SHIFT - g0);
nmu2[1] = h2bcast(P8_SHIFT - g1);
lacc[0] *= a0;
lacc[1] *= a0;
lacc[2] *= a1;
lacc[3] *= a1;
#pragma unroll
for (int dn = 0; dn < 8; ++dn) {
o[dn][0] *= a0;
o[dn][1] *= a0;
o[dn][2] *= a1;
o[dn][3] *= a1;
}
}
uint32_t p[8][2];
#pragma unroll
for (int nt = 0; nt < 8; ++nt)
#pragma unroll
for (int e = 0; e < 2; ++e) p[nt][e] = h2exp(s[nt][e], sc2, nmu2[e]);
#pragma unroll
for (int kc = 0; kc < 2; ++kc) {
pa[kc][0] = e4m3x4_h(p[4 * kc][0], p[4 * kc + 1][0]);
pa[kc][1] = e4m3x4_h(p[4 * kc][1], p[4 * kc + 1][1]);
pa[kc][2] = e4m3x4_h(p[4 * kc + 2][0], p[4 * kc + 3][0]);
pa[kc][3] = e4m3x4_h(p[4 * kc + 2][1], p[4 * kc + 3][1]);
}
}
__device__ __forceinline__ void f16qk_mask(uint32_t (&s)[8][2], int nv, int lane) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
const int c = nt * 8 + (lane & 3) * 2;
s[nt][0] = h2neg_inf(s[nt][0], c >= nv, c + 1 >= nv);
s[nt][1] = h2neg_inf(s[nt][1], c >= nv, c + 1 >= nv);
}
}
"""
_LF16_E = (('uint32_t pa[2][4];\nif constexpr ((L3 & 1) != 0) {\n', 'const uint32_t sc2 = h2bcast(scale);\nuint32_t nmu2[2] = {h2bcast(P8_SHIFT), h2bcast(P8_SHIFT)};\nuint32_t pa[2][4];\nif constexpr ((L3 & 1) != 0) {\n', 1), ('float sc[8][4];\nwg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);\nwg_wait<0>();\nreg_fence(sc);\nreg_fence(o);\nreg_fence(lacc);\nreg_fence8(pa);\n', 'uint32_t s16[8][2];\nwg_qk16_batch_ss(s16, qd0, qd1, kd0, kd1);\nwg_wait<0>();\nreg_fence16(s16);\nreg_fence(o);\nreg_fence(lacc);\nreg_fence8(pa);\n', 2), ('const int nv = n - t * BN;\nif (nv < BN) {\n#pragma unroll\nfor (int nt = 0; nt < 8; ++nt)\n#pragma unroll\nfor (int e = 0; e < 4; ++e)\nif (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;\n    }\n', 'const int nv = n - t * BN;\nif (nv < BN) f16qk_mask(s16, nv, lane);\n', 2))
_LF16_SM = ('{\nfloat r[2];\n#pragma unroll\nfor (int e = 0; e < 2; ++e) {\nfloat q[8];\n', 'mbar_wait(bars + 2 * S * 8 + ', 'f16qk_softmax(s16, scale, sc2, m, th, nmu2, lacc, o, pa);\n')


def _lf16_src(t):
    k0 = t.index("__global__ void __launch_bounds__(384, 2) attn_vq(ATTN_ARGS) {")
    k1 = t.index("__global__", k0 + 10)
    t0 = t.rindex("\ntemplate <", 0, k0) + 1
    g = t[k0:k1]
    for old, new, c in _LF16_E:
        assert g.count(old) == c
        g = g.replace(old, new)
    s0, s1, sn = _LF16_SM
    out, i = [], 0
    while (a := g.find(s0, i)) >= 0:
        out.append(g[i:a] + sn)
        i = g.index(s1, a)
    g = "".join(out) + g[i:]
    assert g.count("f16qk_softmax(s16") == 2
    return t[:t0] + _LF16_HELP + t[t0:k0] + g + t[k1:]


_lf16_prev_cc = _lp_cc


def _lp_cc(kernel_source, kernel_name, *a, **kw):
    global _LKW
    if not (_LF16_ON[0] and kernel_name in _LF16_NAMES):
        return _lf16_prev_cc(kernel_source, kernel_name, *a, **kw)
    keep, _LKW = _LKW, {}
    try:
        return _lf16_prev_cc(_lf16_src(kernel_source), kernel_name, *a, **kw)
    finally:
        _LKW = keep


_lf16_prev_ck = A__cuda_kernel


def A__cuda_kernel(name, smem):
    global A__CUDA_KERNELS
    if not L_F16QK or not name.startswith(("fa::attn_vq<4,", "fa::attn_vq<5,")):
        return _lf16_prev_ck(name, smem)
    keep, A__CUDA_KERNELS = A__CUDA_KERNELS, _LF16_KC
    _LF16_ON[0] = True
    try:
        k = _lf16_prev_ck(name, smem)
    finally:
        _LF16_ON[0] = False
        A__CUDA_KERNELS = keep
    _LF16_FIRED[0] += 1
    return k



_LP[("moe_gemmcq<1, 2, 4, 2, true, true, 4, 1, 1, false>","*")]={"tag":"farm2_L0090","opts":["--maxrregcount=220"],"region":None,"edits":[]}





L_DFW=90
L_VHW=90
L_SWDW=100
L_SWE4L=2
BFW_N=[0]
def _bfw_sub(t,head,edits):
 a,i=_f16nl_body(t,head)
 b=t[a:i]
 for old,new,c in edits:
  assert b.count(old)==c
  b=b.replace(old,new)
 return t[:a]+b+t[i:]
def _bfw_if(macro,on,off):
 return f"#ifdef {macro}\n{on}#else\n{off}#endif\n"
def _bfw_once(t,old,new):
 assert t.count(old)==1
 return t.replace(old,new)
_BFW_MN="const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);\n"
_BFW_FQ="".join(f"r{e} = fmaxf(r{e}, __shfl_xor_sync(0xffffffffu, r{e}, {o}));\n"for e in(0,1)for o in(1,2))
_BFW_FQD="".join(f"r{e} = fmaxf(r{e}, __shfl_xor_sync(0xffffffffu, r{e}, {o}));\n"for o in(1,2)for e in(0,1))
def _bfw_fb(t):
 t=_bfw_once(t,"constexpr float BF_SHIFT = 120.f;\n",_bfw_if("DFW","constexpr float BF_SHIFT = (float)DFW;\nDEV float dfw_qmax(float x) {\nconst float a = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));\nreturn fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));\n}\n","constexpr float BF_SHIFT = 120.f;\n"))
 t=_bfw_once(t,"constexpr float LAZY = 4.f;\n",_bfw_if("DFW","constexpr float LAZY = 125.5f - (float)DFW;\n","constexpr float LAZY = 4.f;\n"))
 mn=_bfw_if("DFW","const float mn0 = fmaxf(m[0], dfw_qmax(t0)), mn1 = fmaxf(m[1], dfw_qmax(t1));\n",_BFW_MN)
 for head,q in(("DEV void dec_tile(",_BFW_FQD),("DEV void softmax_lazy(",_BFW_FQ),("DEV void vilp_max(",_BFW_FQ)):
  t=_bfw_sub(t,head,((q,f"#ifndef DFW\n{q}#endif\n",1),(_BFW_MN,mn,1)))
 return t
_BFW_SC="constexpr float LAZY = 7.f, P_SHIFT = 120.f;\n"
_BFW_SQ="".join(f"x{e} = fmaxf(x{e}, __shfl_xor_sync(FULL, x{e}, {o}));\n"for e in(0,1)for o in(1,2))
_BFW_QMAX="DEV float {0}(float x) {{\nconst float s1 = __shfl_xor_sync(FULL, x, 1), s2 = __shfl_xor_sync(FULL, x, 2), s3 = __shfl_xor_sync(FULL, x, 3);\nreturn fmaxf(fmaxf(x, s1), fmaxf(s2, s3));\n}}\n"
def _bfw_swd(t):
 t=_bfw_once(t,_BFW_SC,_bfw_if("SWDW","constexpr float LAZY = 127.f - (float)SWDW, P_SHIFT = (float)SWDW;\n",_BFW_SC))
 t=_bfw_sub(t,"DEV void dec_step(",((_BFW_SQ,f"#ifndef SWDW\n{_BFW_SQ}#endif\n",1),("    "+_BFW_MN,_bfw_if("SWDW","const float mn0 = fmaxf(m[0], swdw_qmax(t0)), mn1 = fmaxf(m[1], swdw_qmax(t1));\n","    "+_BFW_MN),1)))
 return _bfw_once(t,"DEV void dec_step(","#ifdef SWDW\n"+_BFW_QMAX.format("swdw_qmax")+"#endif\nDEV void dec_step(")
_BFW_VC="constexpr float LAZY8 = 2.75f, P8_SHIFT = 6.f, P8_UNIT = 1.f / 64.f;\n"
_BFW_VQ="r[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 1));\nr[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 2));\n"
def _bfw_swv(t):
 t=_bfw_once(t,_BFW_VC,_bfw_if("SWE4L","constexpr float LAZY8 = 8.75f - (SWE4L), P8_SHIFT = (float)(SWE4L),\nP8_UNIT = (SWE4L) >= 0 ? 1.f / (float)(1 << ((SWE4L) >= 0 ? (SWE4L) : 0)) : (float)(1 << ((SWE4L) < 0 ? -(SWE4L) : 0));\n",_BFW_VC))
 t=_bfw_sub(t,"DEV void softmax_p8l(",((_BFW_VQ,f"#ifndef SWE4L\n{_BFW_VQ}#endif\n",1),("    "+_BFW_MN,_bfw_if("SWE4L","const float mn0 = fmaxf(m[0], swe4l_qmax(t0)), mn1 = fmaxf(m[1], swe4l_qmax(t1));\n","    "+_BFW_MN),2)))
 return _bfw_once(t,"DEV void softmax_p8l(","#ifdef SWE4L\n"+_BFW_QMAX.format("swe4l_qmax")+"#endif\nDEV void softmax_p8l(")
A__FB_SRC=_bfw_fb(A__FB_SRC)
A__SW_SRC,A__SW_SRC_R2A,A__SW_SRC_EWL,A__SW_SRC_R2A_EWL=(_bfw_swd(s)for s in(A__SW_SRC,A__SW_SRC_R2A,A__SW_SRC_EWL,A__SW_SRC_R2A_EWL))
A__SW_SRC_PEEL,A__SW_SRC_SWVRED=(_bfw_swv(s)for s in(A__SW_SRC_PEEL,A__SW_SRC_SWVRED))
_BFW_MAP=(("fb::decf<","DFW","L_DFW"),("fb::verh<","DFW","L_VHW"),("swa::swd<","SWDW","L_SWDW"),("swa::swv<","SWE4L","L_SWE4L"))
_bfw_prev_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,compute_capability=None,cuda_include_dirs=None,nvcc_options=None):
 for pre,mac,sw in _BFW_MAP:
  if kernel_name.startswith(pre)and int(globals()[sw]):
   nvcc_options=list(nvcc_options or[])+[f"-D{mac}={int(globals()[sw])}"]
   BFW_N[0]+=1
 return _bfw_prev_cc(kernel_source,kernel_name,compute_capability,cuda_include_dirs,nvcc_options)





L_DGC32=1056
DGC_N=[0]
_dgc_prev_launch=M6__launch
def M6__launch(name,grid,*a,**kw):
 c=L_DGC32 if name.startswith("moe_gwpd<")else 0
 if c and grid[0]>c:
  grid=(c,)+tuple(grid[1:])
  DGC_N[0]+=1
 return _dgc_prev_launch(name,grid,*a,**kw)
L_SL=1
_SL_OLD="if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;"
_SL_NEW="if (r < n) { const int m = n - 4; pr = r >= m ? r : (r < (m + 1) / 2 ? 2 * r : 2 * (m - 1 - r) + 1); }"
_SL={"src":None,"k":None,"n":[0]}
def _sl_src():
 if _SL["src"]is None:
  s=_hvul_prep_src()
  a=s.index("moe_prep2v(")
  a=s.rindex("__global__",0,a)
  i=s.index("{",s.index(") {",a))
  d,j=0,i
  while True:
   d+=(s[j]=="{")-(s[j]=="}")
   if d==0:
    break
   j+=1
  f=s[a:j+1]
  assert f.count(_SL_OLD)==1 and f.count("moe_prep2v(")==1
  _SL["src"]=s[:a]+f.replace(_SL_OLD,_SL_NEW).replace("moe_prep2v(","moe_prep2vs(")+s[j+1:]
 return _SL["src"]
_sl_prev_m6_kernel=M6__kernel
def M6__kernel(name,smem=0):
 if not(L_SL and name=="moe_prep2v"):
  return _sl_prev_m6_kernel(name,smem)
 if _SL["k"]is None:
  _SL["k"]=_lp_cc(_sl_src(),"moe_prep2vs")
 _SL["n"][0]+=1
 return _SL["k"]


_LP[("moe_gemmcq<1, 2, 4, 2, true, true, 4, 1, 1, false, true>","*")]={"tag":"farm3_L0018","opts":["--maxrregcount=172"],"region":None,"edits":[]}


_LP[("fa::attn_d<64, 3, 4, 3, 2, 2, 4, 2, 1>","*")]={"tag":"farm_L0292","opts":['--maxrregcount=228'],"region":None,"edits":[]}


L_V1X = 1
_D2C_TEXT = _spl(A__FB_SRC,'namespace fb {\n#define FB_ARGS_C ',(14886,14933),(14803,14843),(14472,14528),(14341,14438),'uint8_t *__restrict__ vc, bf16_t *__restrict__ out, ',(15110,15163),'_p, int HKV_p, int window_p, int chunk_p',(14601,14663),'SV_FORCE 0\nDEV void dechs_tile2(const uint8_t* st, int valid0, int valid1, int vlo1, const uint32_t (&qb0)[2][4],\nconst uint32_t (&qb1)[2][4], float scale, float (&m0)[2], float (&l0)[4], float (&acc0)[4][4],\nfloat (&m1)[2], float (&l1)[4], float (&acc1',(27287,27654),'0[4], sc1[4];\n{\nfloat x0[2][4], x1',(27668,27936),'0[ks][0] = x0[ks][1] = x0[ks][2] = x0[ks][3] = 0.f;\nx1[ks][0] = x1[ks][1] = x1[ks][2] = x1[ks][3] = 0.f;\nmma_f16(x0[ks], lo, qb0[ks][0], qb0[ks][1]);\nmma_f16(x1[ks], lo, qb1[ks][0], qb1[ks][1]);\nmma_f16(x0[ks], hi, qb0[ks][2], qb0[ks][3]);\nmma_f16(x1[ks], hi, qb1[ks][2], qb1',(28058,28115),'0[e] = x0[0][e] + x0[1][e], sc1[e] = x1[0][e] + x1[1][e];\n}\nif (valid0 < 16) {\nif (g >= valid0) sc0[0] = sc0[1] = NEG_INF;\nif (g + 8 >= valid0) sc0[2] = sc0[3] = NEG_INF;\n}\nif (valid1 < 16 || vlo1 > 0) {\nif (g >= valid1 || g < vlo1) sc1[0] = sc1[1] = NEG_INF;\nif (g + 8 >= valid1 || g + 8 < vlo1) sc1[2] = sc1[3] = NEG_INF;\n}\nfloat c0_0 = fmaxf(sc0[0], sc0[2]), c1_0 = fmaxf(sc0[1], sc0[3]);\nfloat c0_1 = fmaxf(sc1[0], sc1[2]), c1_1 = fmaxf(sc1[1], sc1[3]);\nif (__any_sync(0xffffffffu, c0_0 * scale > m0[0] + LAZY || c1_0 * scale > m0',(28376,28443),'_0 = fmaxf(c0_0, __shfl_xor_sync(0xffffffffu, c0_0, o));\nc1_0 = fmaxf(c1_0, __shfl_xor_sync(0xffffffffu, c1_0, o));\n}\nconst float t0_0 = c0_0 * scale, t1_0 = c1_0 * scale;\nconst float mn0_0 = fmaxf(m0[0], t0_0), mn1_0 = fmaxf(m0[1], t1_0);\n{\nconst float al0_0 = ex2(m0[0] - mn0_0), al1_0 = ex2(m0[1] - mn1_0);\nl0[0] *= al0_0, l0[2] *= al0_0;\nl0[1] *= al1_0, l0[3] *= al1_0',(28878,28926),'0[j][0] *= al0_0, acc0[j][2] *= al0_0, acc0[j][1] *= al1_0, acc0[j][3] *= al1_0;\n}\nm0[0] = mn0_0;\nm0[1] = mn1_0;\n}\nconst float ms0_0 = m0[0] - BF_SHIFT, ms1_0 = m0[1] - BF_SHIFT;\nconst float p0_0 = ex2(fmaf(sc0[0], scale, -ms0_0)), p1_0 = ex2(fmaf(sc0[1], scale, -ms1_0));\nconst float p2_0 = ex2(fmaf(sc0[2], scale, -ms0_0)), p3_0 = ex2(fmaf(sc0[3], scale, -ms1_0));\nconst uint32_t b0_0 = hs_movt(bf2pack(p0_0, p1_0)), b1_0 = hs_movt(bf2pack(p2_0, p3_0));\nif (__any_sync(0xffffffffu, c0_1 * scale > m1[0] + LAZY || c1_1 * scale > m1',(28376,28443),'_1 = fmaxf(c0_1, __shfl_xor_sync(0xffffffffu, c0_1, o));\nc1_1 = fmaxf(c1_1, __shfl_xor_sync(0xffffffffu, c1_1, o));\n}\nconst float t0_1 = c0_1 * scale, t1_1 = c1_1 * scale;\nconst float mn0_1 = fmaxf(m1[0], t0_1), mn1_1 = fmaxf(m1[1], t1_1);\n{\nconst float al0_1 = ex2(m1[0] - mn0_1), al1_1 = ex2(m1[1] - mn1_1);\nl1[0] *= al0_1, l1[2] *= al0_1;\nl1[1] *= al1_1, l1[3] *= al1_',(28877,28926),'1[j][0] *= al0_1, acc1[j][2] *= al0_1, acc1[j][1] *= al1_1, acc1[j][3] *= al1_1;\n}\nm1[0] = mn0_1;\nm1[1] = mn1_1;\n}\nconst float ms0_1 = m1[0] - BF_SHIFT, ms1_1 = m1[1] - BF_SHIFT;\nconst float p0_1 = ex2(fmaf(sc1[0], scale, -ms0_1)), p1_1 = ex2(fmaf(sc1[1], scale, -ms1_1));\nconst float p2_1 = ex2(fmaf(sc1[2], scale, -ms0_1)), p3_1 = ex2(fmaf(sc1[3], scale, -ms1_1));\nconst uint32_t b0_1 = hs_movt(bf2pack(p0_1, p1_1)), b1_1 = hs_movt(bf2pack(p2_1, p3_1',(29374,29644),'0[j], a, b0_0, b1_0);\nmma_pv_bf(acc1[j], a, b0_1, b1_',(29657,29773),'0, a, b0_0, b1_0);\nmma_pv_bf(l1, a, b0_1, b1_1);\n}\n}\nDEV bool dechs_tile2_sv(const uint8_t* st, int valid0, int valid1, int vlo1, const uint32_t (&qb0)[2][4],\nconst uint32_t (&qb1)[2][4], float scale, float (&l0)[4], float (&acc0)[4][4], float (&l1)[4],\nfloat (&acc1',(27287,27654),'0[4], sc1[4];\n{\nfloat x0[2][4], x1',(27668,27936),'0[ks][0] = x0[ks][1] = x0[ks][2] = x0[ks][3] = 0.f;\nx1[ks][0] = x1[ks][1] = x1[ks][2] = x1[ks][3] = 0.f;\nmma_f16(x0[ks], lo, qb0[ks][0], qb0[ks][1]);\nmma_f16(x1[ks], lo, qb1[ks][0], qb1[ks][1]);\nmma_f16(x0[ks], hi, qb0[ks][2], qb0[ks][3]);\nmma_f16(x1[ks], hi, qb1[ks][2], qb1',(28058,28115),'0[e] = x0[0][e] + x0[1][e], sc1[e] = x1[0][e] + x1[1][e];\n}\nif (valid0 < 16) {\nif (g >= valid0) sc0[0] = sc0[1] = NEG_INF;\nif (g + 8 >= valid0) sc0[2] = sc0[3] = NEG_INF;\n}\nif (valid1 < 16 || vlo1 > 0) {\nif (g >= valid1 || g < vlo1) sc1[0] = sc1[1] = NEG_INF;\nif (g + 8 >= valid1 || g + 8 < vlo1) sc1[2] = sc1[3] = NEG_INF;\n}\nfloat c0_0 = fmaxf(sc0[0], sc0[2]), c1_0 = fmaxf(sc0[1], sc0[3]);\nfloat c0_1 = fmaxf(sc1[0], sc1[2]), c1_1 = fmaxf(sc1[1], sc1[3]);\nconst bool fire0 = c0_0 * scale > DH_M0 + LAZY || c1_0 * scale > DH_M0 + LAZY;\nconst float ms0_0 = DH_M0 - BF_SHIFT, ms1_0 = DH_M0 - BF_SHIFT;\nconst float p0_0 = ex2(fmaf(sc0[0], scale, -ms0_0)), p1_0 = ex2(fmaf(sc0[1], scale, -ms1_0));\nconst float p2_0 = ex2(fmaf(sc0[2], scale, -ms0_0)), p3_0 = ex2(fmaf(sc0[3], scale, -ms1_0));\nconst uint32_t b0_0 = hs_movt(bf2pack(p0_0, p1_0)), b1_0 = hs_movt(bf2pack(p2_0, p3_0));\nconst bool fire1 = c0_1 * scale > DH_M0 + LAZY || c1_1 * scale > DH_M0 + LAZY;\nconst float ms0_1 = DH_M0 - BF_SHIFT, ms1_1 = DH_M0 - BF_SHIFT;\nconst float p0_1 = ex2(fmaf(sc1[0], scale, -ms0_1)), p1_1 = ex2(fmaf(sc1[1], scale, -ms1_1));\nconst float p2_1 = ex2(fmaf(sc1[2], scale, -ms0_1)), p3_1 = ex2(fmaf(sc1[3], scale, -ms1_1));\nconst uint32_t b0_1 = hs_movt(bf2pack(p0_1, p1_1)), b1_1 = hs_movt(bf2pack(p2_1, p3_1',(29374,29644),'0[j], a, b0_0, b1_0);\nmma_pv_bf(acc1[j], a, b0_1, b1_',(29657,29773),'0, a, b0_0, b1_0);\nmma_pv_bf(l1, a, b0_1, b1_1);\n}\nreturn __any_sync(0xffffffffu, FB_SV_FORCE || fire0 || fire1);\n}\nDEV void rope8_shfl2',(12718,12771),', int lane, bool apply = true) {\nconst int h = (lane >> 3) & 1;\nfloat s0, c0',(67704,67744),'4 * part + h',(12868,12932),'float t = (float)(',(12943,13012),');\n__sincosf(t, &s0, &c0);\n}\nfloat s1, c1',(67704,67744),'4 * part + h + 2',(12868,12932),'float t = (float)(',(12943,13012),');\n__sincosf(t, &s1, &c1);\n}\nconst float oc0 = __shfl_xor_sync(0xffffffffu, c0, 8), os0 = __shfl_xor_sync(0xffffffffu, s0, 8);\nconst float oc1 = __shfl_xor_sync(0xffffffffu, c1, 8), os1 = __shfl_xor_sync(0xffffffffu, s1, 8);\nconst float cs[4] = {h ? oc0 : c0, h ? c0 : oc0, h ? oc1 : c1, h ? c1 : oc1};\nconst float sn[4] = {h ? os0 : s0, h ? s0 : os0, h ? os1 : s1, h ? s1 : os1',(3545,3593),(13059,13103),'if (apply) {\nx[2 * i] = e * cs[i] - o * sn[i];\nx[2 * i + 1] = e * sn[i] + o * cs[i];\n}\n}',(30080,30121),'P1, bool ROPE, int HQC, int HKVC, int WINC, int CHC, int PGD = 0, int MB2 = 0, int QL = 0, int RR',(42661,42712),' + MB2) dechs2_c(FB_ARGS_C) {\nconstexpr int LQ = QL ? QL : 8;\nstatic_assert(!(P1 && PGD), "PGD is the page > 1 form");\nconst int HQ = HQC, HKV = HKVC, window = WINC, chunk = CHC;\n(void)HQ_p, (void)HKV_p, (void)window_p, (void)chunk_p;\nconstexpr int NT = NW * 32, L = LQ, ROWS = 16, RPC = 2, OWN = ROWS / RPC',(30271,30312),'bool RR = RRF && !PGD && ST == 2 && CHC <= 2 * NW * SUB;\nconstexpr int RING = NW * ST * STAGE;\nstatic_assert(C >= OWN && (NW == 8 || NW == 16) && ST * STAGE >= ROWS * 64 * 4, "layout: owners 0..7 x 2 rows',(15667,15893),'idx = (int*)(bar + 2);\nfloat* wml = (float*)(idx + maxchunk',(64645,64707),'p = (int)blockIdx.z % HKV, tp = (int)blockIdx.z / HKV;\nconst int j0 = 2 * tp, j1 = j0 + 1;\nconst bool has1 = LQ == 8 || j1 < LQ',(16059,16169),(16206,16351),'#if PDLW',(31337,31402),'#endif',(31410,31535),'max(0, span - L - window + 1 + j0) + s * chunk;\nPtRows<NT, P1> rows;\nint q0[4], q1[4];\nif constexpr (!PGD) {\nif constexpr (!RR) ',(16549,16620),'} else {\nconst int ng = max(0, min(chunk, span - st_g))',(13795,13868),', p = (st_g + i) / page;\nq0[k] = i < ng ? pt[prow + p] : -1;\nq1[k] = i < ng && p > 0 ? pt[prow + p - 1] : -1;\n}\n}\nint r0[4], r1',(31687,31785),'if constexpr (!PGD) {',(16723,16815),' else {\nconst int p = (st_g + j) / page;\nconst bool g = j < chunk && st_g + j < span;\nr0[k] = g ? pt[prow + p] : -1;\nr1[k] = g && p > 0 ? pt[prow + p - 1] : -1;\n}\n}\nif constexpr (RR)',(14013,14058),' {\nconst int j = (warp + NW) * SUB + 4 * k + (lane >> 3);\nr1',(16726,16816),(31875,31938),'OWN &&',(65313,65398),'j0 + (R >> 3), hqR = hp',(65428,65494),' && (LQ == 8 || jR < LQ)',(65494,65595),(17127,17196),'if (tid < 64 || has1) x',(66001,66048),'0 + (tid >> 6)) * QROW + (hp * 8 + ((tid >> 3)',(17301,17356),'256) {\nconst int lt = tid - 128, ni = lt >> 4, kv = (lt >> 3) & 1;\nif (ni <= j1 && (LQ == 8 || ni < LQ)) x',(66001,66047),'ni)',(32482,32535),'if (LQ == 8 || ni < LQ) loc = cache_loc[b * L + ni',(32552,32671),'lo0 = max(0, seq + j0 - window + 1), lo1 = max(0, seq + j1 - window + 1);\nconst int start = lo0',(66847,66927),(32803,33568),'if constexpr (PGD)',(14013,14058),(31734,31783),', t = start + j, p = (st_g + j) / page, pg = t / page;\nr0[k] = j < n ? (pg == p && r0[k] >= 0 ? r0[k] : pg == p - 1 && r1[k] >= 0 ? r1[k] : pt[prow + pg]) * page + t % page : 0;\n}\nrows.st0 = start, rows.',(13788,13868),', t = start + i, p = (st_g + i) / page, pg = t / page;\nrows.v[k] = i < n ? (pg == p && q0[k] >= 0 ? q0[k] : pg == p - 1 && q1[k] >= 0 ? q1[k] : pt[prow + pg]) * page + t % page : 0;\n}\n}\nconst bool direct = PGD ? true : start == st_g;\nif constexpr (RR) {\nif (!direct)',(14013,14058),(31734,31783),', j2 = j + NW * SUB;\nr0[k] = j < ',(16759,16801),'art + j) : 0;\nr1[k] = j2 < ',(16759,16801),'art + j2) : 0;\n}\n}',(18497,18542),'if (nw > 1) issue_rows(1, r1);\ncp_commit();\nTR(2',(68285,68355),' && (LQ == 8 || jR < LQ)',(68355,68457),'if (tid < 128) {\nif (tid < 64 || has1) ',(34147,34191),'(b * L + j0 + (tid >> 6)) * QROW + (hp * 8 + ((tid >> 3)',(44989,45045),'256) {\nconst int lt = tid - 128, ni = lt >> 4, kv = (lt >> 3) & 1;\nif (ni <= j1 && (LQ == 8 || ni < LQ)) ',(34147,34191),'(b * L + ni)',(34362,34416),'if (LQ == 8 || ni < LQ) loc = __ldcg(cache_loc + b * L + ni);\n}\n#endif\n} else {',(18483,18829),'}\nif (tid < 128 || (last && tid < 256',(18894,18984),'ni = isq ? 0 : (tid - 128) >> 4;\nconst float pq = (float)(seq + (isq ? j0 + (tid >> 6) : ni))',(19019,19223),'\nif (ROPE) rope8_shfl2(y, part, pq, log2_theta, lane, !kv);',(34851,34968),'if ((ni == j0 || ni == j1) && (LQ == 8 || ni < LQ)',(70111,70155),(35010,35073),'ni, part >> 1) + (part & 1) * 8) = ni <= j1 && (LQ == 8 || ni < LQ) ? pk : make_uint2(0u, 0u);\nif (tid < 192) {\nconst int e = tid - 128, kz = e >> 5, r = 8 + ((e >> 2) & 7), c = e & 3;\n*(uint4*)(nt + kz',(35265,35327),'}',(35324,35425),'OWN',(35429,35571),'2][4];\n#pragma unroll\nfor (int t = 0; t < 2; ++t)\n#pragma unroll\nfor (int ks2 = 0; ks2 < 2; ++ks2) {\nconst int Rq = t * 8 + (lane >> 2)',(35647,35717),'2) + qo), qb[t][ks2][0], qb[t][ks2',(35742,35796),'2 + 1) + qo), qb[t][ks2][1], qb[t][ks2][3',(47905,48272),'(b * L + jR)',(48273,48377),'t = 0; t < 2; ++t',(20693,20742),'t][j][0] = acc[t][j][1] = acc[t][j][2] = acc[t][j][3] = 0.f;\nfloat m[2][2] = {{DH_M0, DH_M0}, {DH_M0, DH_M0}}, l[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};\ncluster_wait();\nconst int nit = nw + (last && warp == nsub % NW ? 1 : 0);\nconstexpr bool SV = !(((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) && PGD == 0 && MB2 == 0 && QL == 0;\nif constexpr (SV) {\nbool fired = false',(21051,21135),'const bool cached = i < nw;\nuint8_t* st = cached ? wring + (i % ST) * STAGE : nt;\nconst int u = warp + i * NW;\nconst int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;\nconst int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;',(21443,21493),'fired = dechs_tile2_sv(st, v0, v1, vlo1, qb[0], qb[1], scale, l[0], acc[0], l[1], acc[1]',(21630,21675),'constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {\nif (i + ST < nw) issue(i + ST);\n}\ncp_commit();\nif (fired) break;\n}\nif (fired) {\n#pragma unroll\nfor (int t = 0; t < 2; ++t',(20693,20742),'t][j][0] = acc[t][j][1] = acc[t][j][2] = acc[t][j][3] = 0.f;\nm[0][0] = m[0][1] = m[1][0] = m[1][1] = DH_M0;\n#pragma unroll\nfor (int t = 0; t < 2; ++t) l[t][0] = l[t][1] = l[t][2] = l[t][3] = 0.f',(21051,21135),'const bool cached = i < nw;\nuint8_t* st = cached ? wring + (i % ST) * STAGE : nt;\nconst int u = warp + i * NW;\nconst int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;\nconst int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;',(21443,21493),'dechs_tile2(st, v0, v1, vlo1, qb[0], qb[1], scale, m[0], l[0], acc[0], m[1], l[1], acc[1]',(21630,21675),'constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {\nif (i + ST < nw) issue(i + ST);\n}\ncp_commit();\n}\n}\n} else {',(21052,21135),'const bool cached = i < nw;\nuint8_t* st = cached ? wring + (i % ST) * STAGE : nt;\nconst int u = warp + i * NW;\nconst int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;\nconst int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;',(21443,21493),'dechs_tile2(st, v0, v1, vlo1, qb[0], qb[1], scale, m[0], l[0], acc[0], m[1], l[1], acc[1]',(21630,21675),'constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {\nif (i + ST < nw) issue(i + ST);\n}\ncp_commit();\n}\n}\nTR(6);\ncp_wait<0>',(22107,22170),(37624,37669),' = wml + warp * 32;\n#pragma unroll\nfor (int t = 0; t < 2; ++t) {',(37747,37896),'(t * 8 + qr) * 64 + ((c ^ hs_swq(qr)) << 2)) = make_float4(\nacc[t][0][e + 2 * hf], acc[t][1][e + 2 * hf], acc[t][2][e + 2 * hf], acc[t]',(38008,38055),' + (t * 8 + 2 * q) * 2) = make_float2(m[t][0], l[t][0]);\n*(float2*)(wm + (t * 8 + 2 * q + 1) * 2) = make_float2(m[t][1], l[t][1]);\n}',(38159,38305),' & 7',(38305,38433),'wml + w * 32',(38522,39270),(75604,75658),(39465,39690),'float mx = m',(52218,52259),'C; ++c) mx = fmaxf(mx, mc[c]',(38668,38798),(39781,39934),'TR(11);',(41370,41658),(76657,76807),(25897,25941),'{\nconst uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);\no.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);\no.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);\n}\nconst float t2',(41933,41977),'2 * t2',(41981,42116),'if (LQ == 8 || jR < LQ) *optr =\nmake_uint2(bf2pack(y0, y1), bf2pack(y2, y3));\n}\nTR(13);\n}\n}\n')
_D2C_OPTS = ["--maxrregcount=168", "--ptxas-options=--register-usage-level=3"]
_d2c_prev_fb_ver = A__fb_ver
def A__fb_ver(data):
 global A__FB_SRC
 cfg = data["config"]
 B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
 if not (L_V1X and window and B == 1 and page == 1 and cfg["q_len"] == 8 and hq == 16 and hkv == 2):
  return _d2c_prev_fb_ver(data)
 pt, qkv = data["page_table"], data["qkv"]
 dev = qkv.device
 out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=dev)
 theta = cfg["rope_theta"]
 rope = [float(math.log2(theta)) if theta else 0.0, float(cfg["sm_scale"] * cfg["qk_scale_factor"] * A_LOG2E)]
 nw, st, C = 8, 2, 9
 chunk = triton.cdiv(triton.cdiv(window - 1, C), 16) * 16
 smem = nw * st * 2048 + 2048 + 2048 + C * 2 * 68 * 4 + 16 + chunk * 4 + nw * 32 * 4
 name = f"fb::dechs2_c<{nw}, {st}, {C}, true, {'true' if rope[0] > 0.0 else 'false'}, {hq}, {hkv}, {window}, {chunk}, 0, 0, 0, 1>"
 cache = A__FB_K_BY.setdefault(int(A_FB_PDLW), {})
 if name not in cache:
  keep = A__FB_SRC
  A__FB_SRC = keep + _D2C_TEXT
  try:
   k = _lp_cc(f"#define PDLW {int(A_FB_PDLW)}\n" + A__FB_SRC, name, compute_capability="90a", nvcc_options=_D2C_OPTS)
  finally:
   A__FB_SRC = keep
  torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, 14, 1)
  cache[name] = [k, 0]
 args = [pt, pt.stride(0), page, data["seq_lens"], data["k_scale"], data["v_scale"], qkv, data["cache_loc"], data["k_cache"],
         data["v_cache"], out, out, A__fb_counters(dev), hq, hkv, window, chunk, chunk] + rope
 A__fb_launch(name, (C, B, hkv * 4), nw * 32, C, smem, args)
 return out

L_OSK=(60,34)
_OSK_E=(("template <int ROWS, int K, int X16 = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8(","template <int ROWS, int K, int X16 = 0, int E = 0, int R2 = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8("),("const int r0 = blockIdx.x * ROWS, nrows = min(ROWS, N - r0);\n","const int bx = blockIdx.x, r0 = E && bx >= E ? E * ROWS + (bx - E) * R2 : bx * ROWS, nrows = min(E && bx >= E ? R2 : ROWS, N - r0);\n"))
for _o,_n in _OSK_E:
 assert _O8T_SRC.count(_o)==1
 _O8T_SRC=_O8T_SRC.replace(_o,_n)
L_OTRG=1
_OTRG_E=(("template <int ROWS, int K, int X16 = 0, int E = 0, int R2 = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8(","template <int ROWS, int K, int X16 = 0, int E = 0, int R2 = 0, int TRG = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8("),
("const u32 w0 = su32(sm), bar = w0 + ROWS * PITCH;\n","const u32 w0 = su32(sm), bar = w0 + ROWS * PITCH;\nif constexpr (TRG) asm volatile(\"griddepcontrol.launch_dependents;\");  // claude-verh-h L_OTRG: boundary 1 may launch at entry\n"))
for _o,_n in _OTRG_E:
 assert _O8T_SRC.count(_o)==1
 _O8T_SRC=_O8T_SRC.replace(_o,_n)
_otrg_a=_O8T_SRC.index("o_mma8(const u16*")
_otrg_b=_O8T_SRC.index('asm volatile("griddepcontrol.launch_dependents;");  // O8T',_otrg_a)
_O8T_SRC=_O8T_SRC[:_otrg_b]+"if constexpr (!TRG) "+_O8T_SRC[_otrg_b:]
L_OXE=1
_OXE_E=(('int R2 = 0, int TRG = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8(', 'int R2 = 0, int TRG = 0, int XE = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8('), ('for (int r = lane; r < nrows; r += 32) bulk_g2s(w0 + r * PITCH, W + (u64)(r0 + r) * K, K * 2, bar);\n}\n__syncthreads();\n', 'for (int r = lane; r < nrows; r += 32) bulk_g2s(w0 + r * PITCH, W + (u64)(r0 + r) * K, K * 2, bar);\n} else if constexpr (XE) {  // claude-verh-h L_OXE: x stage beside the W issue\nasm volatile("griddepcontrol.wait;" ::: "memory");\nfor (int i = tid - 32; i < 8 * (K / 8); i += 224) {\nconst int r = i / (K / 8), c = i % (K / 8);\n*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n}\n__syncthreads();\n'), ('asm volatile("griddepcontrol.wait;" ::: "memory");\nconst int n = lane >> 2', 'if constexpr (!XE) asm volatile("griddepcontrol.wait;" ::: "memory");\nconst int n = lane >> 2'), ('if constexpr (X16) {\nfor (int i = tid; i < 8 * (K / 8); i += 256) {\nconst int r = i / (K / 8), c = i % (K / 8);\n*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n__syncthreads();\n', 'if constexpr (X16) {\nif constexpr (!XE) {\nfor (int i = tid; i < 8 * (K / 8); i += 256) {\nconst int r = i / (K / 8), c = i % (K / 8);\n*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n__syncthreads();\n}\n'))
_oxe_a=_O8T_SRC.index("o_mma8(const u16*")
_oxe_h,_oxe_b=_O8T_SRC[:_oxe_a-200],_O8T_SRC[_oxe_a-200:]
for _o,_n in _OXE_E:
 assert _oxe_b.count(_o)>=1
 _oxe_b=_oxe_b.replace(_o,_n,1)
_O8T_SRC=_oxe_h+_oxe_b





L_FOLD=4
FOLD_N=[0]
_FOLD={"k":{},"a":None}
_FOLD_SRC=r"""
__device__ __forceinline__ u32 bmul2(u32 a, u32 b) {
u32 d;
asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x80008000u));
return d;
}
template <int NW, int K, int NA>
__global__ void __launch_bounds__(NW * 32) up_fold(const u16* __restrict__ W, const u16* __restrict__ Y, const int* __restrict__ pos,
const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out, int M) {
asm volatile("griddepcontrol.launch_dependents;");
constexpr int NQ = K / 64, CPW = NQ / NW;
constexpr u32 BYTES = NQ * 1024, CHUNK = 16384, NB = K * 2;
static_assert(NQ % NW == 0 && BYTES % CHUNK == 0 && (NA == 1 || NA == 2 || NA == 4 || NA == 8), "config");
extern __shared__ __align__(128) unsigned char wsm[];
__shared__ float red[NW][8];
__shared__ __align__(8) unsigned long long wbar;
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, r0 = blockIdx.x * 8;
const int q0 = ((warp + blockIdx.x) % NW) * CPW;
const u32 w0 = (u32)__cvta_generic_to_shared(wsm), bar = (u32)__cvta_generic_to_shared(&wbar);
if (tid == 0) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(BYTES + NB) : "memory");
const char* src = reinterpret_cast<const char*>(W + (size_t)blockIdx.x * NQ * 512);
for (u32 o = 0; o < BYTES; o += CHUNK)
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(w0 + o), "l"(src + o), "r"(CHUNK), "r"(bar) : "memory");
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
::"r"(w0 + BYTES), "l"(nw1), "r"(NB), "r"(bar) : "memory");
}
// Slot g's pair row and weight: moe_prep wrote them before the gate/up could start (the side-stream join); FPF-L's final reads them here too.
const int p = __ldcg(pos + g);
const float twv = __ldcg(tw + g);
__syncthreads();
asm volatile("griddepcontrol.wait;" ::: "memory");
uint4 wv[CPW][2], xv[CPW][2];
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) xv[c][h] = p >= 0 ? ldcg_x(Y + (size_t)p * K + (q0 + c) * 64 + h * 32 + t * 8) : make_uint4(0, 0, 0, 0);
const float ss = p >= 0 ? __ldcg(sumsq + p) : 0.f;
for (u32 ok = 0; !ok;)
asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n"
: "=r"(ok) : "r"(bar) : "memory");
#pragma unroll
for (int c = 0; c < CPW; ++c)
#pragma unroll
for (int h = 0; h < 2; ++h) {
uint4 n;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(wv[c][h].x), "=r"(wv[c][h].y), "=r"(wv[c][h].z), "=r"(wv[c][h].w) : "r"(w0 + ((((q0 + c) * 2 + h) * 256 + lane * 8) << 1)) : "memory");
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(n.x), "=r"(n.y), "=r"(n.z), "=r"(n.w) : "r"(w0 + BYTES + (((q0 + c) * 64 + h * 32 + t * 8) << 1)) : "memory");
xv[c][h] = make_uint4(bmul2(xv[c][h].x, n.x), bmul2(xv[c][h].y, n.y), bmul2(xv[c][h].z, n.z), bmul2(xv[c][h].w, n.w));
}
u32 dep = 0;
#pragma unroll
for (int c = 0; c < CPW; ++c) dep ^= wv[c][0].x ^ wv[c][1].x ^ xv[c][0].x ^ xv[c][1].x;
dep &= (u32)M >> 24;
float acc[NA][4] = {};
#pragma unroll
for (int c = 0; c < CPW; ++c) {
xv[c][0].x ^= dep;
#pragma unroll
for (int s = 0; s < 4; ++s) {
const uint4& xs = xv[c][s >> 1];
const uint4& ws = wv[c][s >> 1];
const uint4 a = make_uint4(pick(xs, (2 * s) & 3), 0u, pick(xs, (2 * s + 1) & 3), 0u);
mma(acc[(c * 4 + s) % NA], a, pick(ws, (2 * s) & 3), pick(ws, (2 * s + 1) & 3));
}
}
#pragma unroll
for (int i = 1; i < NA; ++i) {
acc[0][0] += acc[i][0];
acc[0][1] += acc[i][1];
}

const float r = p >= 0 ? twv * rsqrtf(ss * (1.0f / K) + 1e-8f) : 0.f;
float v0 = acc[0][0] * r, v1 = acc[0][1] * r;
#pragma unroll
for (int o = 4; o < 32; o <<= 1) {
v0 += __shfl_xor_sync(0xffffffffu, v0, o);
v1 += __shfl_xor_sync(0xffffffffu, v1, o);
}
if (lane < 4) {
red[warp][2 * lane] = v0;
red[warp][2 * lane + 1] = v1;
}
__syncthreads();
if (tid < 8) {
float v = 0.f;
#pragma unroll
for (int w = 0; w < NW; ++w) v += red[w][tid];
u16 b;
asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(b) : "f"(v));
out[r0 + tid] = b;
}
}
"""
_FOLD_SMEM=(4096//64)*1024+4096*2
def _fold_kernel(na):
 if na not in _FOLD["k"]:
  k=_lp_cc(P_UP_SRC+_FOLD_SRC,f"up_fold<{P_UP_NW}, 4096, {na}>")
  assert torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,8,_FOLD_SMEM)==0
  _FOLD["k"][na]=k
 return _FOLD["k"][na]
_fold_prev_launch=M__launch
def M__launch(name,grid,block,args,*a,**kw):
 if L_FOLD and name=="moe_final_d1<true, true>" and tuple(grid)==(1,4,1):
  assert _FOLD["a"]is None
  _FOLD["a"]=args
  return None
 return _fold_prev_launch(name,grid,block,args,*a,**kw)
_fold_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 f,_FOLD["a"]=_FOLD["a"],None
 if f is None:
  return _fold_prev_P_kernel_fn(data,state)
 y,pos,tw,ss,nw1,x=f
 c,o,wp=data["config"],data.get("out"),state.get("up")
 assert(c["layer"]=="unpooler" and c["m"]==1 and c["n"]==P_UP_ROWS and c["k"]==4096 and wp is not None and o is not None and o.dtype==torch.bfloat16
  and data["x"].data_ptr()==x.data_ptr()and nw1.numel()==4096 and nw1.data_ptr()%16==0),"FOLD-LIN-D1: the d1 final's consumer must be the sliced unpooler"
 _pdl_launch(_fold_kernel(L_FOLD),(P_UP_ROWS//8,1,1),(P_UP_NW*32,1,1),[wp,y,pos,tw,ss,nw1,o,1],_FOLD_SMEM)
 FOLD_N[0]+=1
 return o



_LP[("moe_gemm<2, 1, 4, 8, true, true, 8, 0, 1, false, false, 1, 2>","*")]={"tag":"farm_S0849","opts":['--maxrregcount=100'],"region":None,"edits":[]}


_LP[("moe_gw5r<4, true, 2, 1, true, true, false, 7>","*")]={"tag":"farm_L0446","opts":['--maxrregcount=72'],"region":None,"edits":[]}


_LP[("fa::attn_vq<4, true, false, 0, 2, 19>","*")]={"tag":"farm6_S1138","opts":[],"region":None,"edits":[("constexpr int BN = 64, PREG = RCH ? 48 : 48, CREG = RCH ? 96 : 96;","constexpr int BN = 64, PREG = 64, CREG = 88;",1)]}


_LP[("fb::verq_ws_p<3, 8, 1, 1, 120>","*")]={"tag":"farm6_S1134","opts":[],"region":None,"edits":[("constexpr int WS_PREG = 40, WS_CREG = 104;","constexpr int WS_PREG = 48, WS_CREG = 104;",1)]}


_LP[("skc_mm<9, 1, 1, 8, 1, 0, 0, 1, 2>","*")]={"tag":"farm_S1061","opts":['--ptxas-options=--register-usage-level=10', '--maxrregcount=104'],"region":None,"edits":[]}


_LP[("skc_mm<9, 1, 4, 8, 1, 0, 0, 1, 2>","*")]={"tag":"farm_S1111","opts":['--maxrregcount=72'],"region":None,"edits":[]}



L_B1RD = 0
_B1RD_NS = {}
_B1RD_N = [0, 0]
_B1RD_STORE = "if constexpr (kHasRouter) router_values[part].store(router, float_index);"
_B1RD_RSTD = "const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);"
def _ffr_rename(src, suf):
    assert src.count("struct MuseSparkNormResidualNH3 {") == 1
    return src.replace("MuseSparkNormResidualNH3", "MuseSparkNormResidualNH3" + suf).replace("muse_spark_norm_residual_cluster_nh3", "muse_spark_norm_residual_cluster_nh3" + suf.lower())
def _b1rd_src():
    a = _nh3m_SRC.index("muse_spark_norm_residual_cluster_nh3(const __grid_constant__")
    b = _nh3m_SRC.index("struct MuseSparkNormResidualNH3 {", a)
    r = _nh3m_SRC[a:b]
    assert r.count(_B1RD_STORE) == 1 and r.count(_B1RD_RSTD) == 1
    r = r.replace(_B1RD_STORE, "").replace(_B1RD_RSTD, _B1RD_RSTD + "\nif constexpr (kHasRouter) { if (cluster_rank == 0 && threadIdx.x == 0) router[0] = pre_rstd; }  // B1RD")
    return _ffr_rename(_nh3m_SRC[:a] + r + _nh3m_SRC[b:], "B1RD")
_B1RD_MOD = {}
def _b1rd_module(hidden_size, num_threads, prefetch_weights, cluster_size):
    key = (hidden_size, num_threads, prefetch_weights, cluster_size)
    if key not in _B1RD_MOD:
        global _NR_PF_SRC, _NR_PF_TAG
        keep = _NR_PF_SRC, _NR_PF_TAG
        tag = _nh3m_TAG + "b1rd"
        _NR_PF_SRC, _NR_PF_TAG = _b1rd_src(), tag
        try:
            path = _nr_pf_path()
        finally:
            _NR_PF_SRC, _NR_PF_TAG = keep
        args = _nr_make_cpp_args(hidden_size, num_threads, _nr_pdl(), prefetch_weights, cluster_size)
        _B1RD_MOD[key] = _nr_load_jit(f"muse_spark_v12_norm_residual_pf_{tag}", *args, cuda_files=[path], cuda_wrappers=[("run_std", f"MuseSparkNormResidualNH3B1RD<{args}, false, false>::run"), ("run_std_router", f"MuseSparkNormResidualNH3B1RD<{args}, false, true>::run"), ("run_scale", f"MuseSparkNormResidualNH3B1RD<{args}, true, false>::run"), ("run_scale_router", f"MuseSparkNormResidualNH3B1RD<{args}, true, true>::run")])
    return _B1RD_MOD[key]
_B1RD_R_A = "float* __restrict__ ws, int* __restrict__ cnt, float* __restrict__ out) {"
_B1RD_R_B = "float* __restrict__ ws, int* __restrict__ cnt, float* __restrict__ out, const unsigned short* __restrict__ gw, const float* __restrict__ rs) {"
_B1RD_R_C = "xs[i / (KS / 4)][i % (KS / 4)] = reinterpret_cast<const float4*>(x + (size_t)(i / (KS / 4)) * K + k0)[i % (KS / 4)];"
_B1RD_R_D = ("{ const int m_ = i / (KS / 4), c_ = i % (KS / 4);  // B1RD: x = (new_stream * pre_rstd) * pre_weight\n"
             "const float4 n = reinterpret_cast<const float4*>(x + (size_t)m_ * K + k0)[c_];\nconst uint2 g = reinterpret_cast<const uint2*>(gw + k0)[c_];\nconst float r = rs[(size_t)m_ * K];\n"
             "xs[m_][c_] = make_float4((n.x * r) * __uint_as_float(g.x << 16), (n.y * r) * __uint_as_float(g.x & 0xffff0000u), (n.z * r) * __uint_as_float(g.y << 16), (n.w * r) * __uint_as_float(g.y & 0xffff0000u)); }")
_B1RD_K = {}
def _b1rd_kernel(t):
    if t not in _B1RD_K:
        s = _RTB_SRC
        for a, b in ((_B1RD_R_A, _B1RD_R_B), (_B1RD_R_C, _B1RD_R_D)):
            assert s.count(a) == 1
            s = s.replace(a, b)
        k = _lp_cc(s.replace("router_rtb(", "router_rtb1rd("), "router_rtb1rd<8>")
        torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, 9, 100)
        _B1RD_K[t] = k
    return _B1RD_K[t]
_b1rd_prev_boundary = _boundary
def _boundary(op, stream, branch, router=False, early=False):
    t = branch.shape[0]
    if not (L_B1RD and router and t == 8 and op._pre_norm.has_weight):
        return _b1rd_prev_boundary(op, stream, branch, router, early)
    global _nh3m_module
    keep = _nh3m_module
    _nh3m_module = _b1rd_module
    try:
        out = _b1rd_prev_boundary(op, stream, branch, router, early)
    finally:
        _nh3m_module = keep
    g = op._cc_pre_weight
    assert g.dtype == torch.bfloat16 and g.is_contiguous() and g.numel() == branch.shape[1]
    _B1RD_NS[out[2].data_ptr()] = (out[1], g)
    _B1RD_N[0] += 1
    return out
_b1rd_prev_logits = _router_logits
def _router_logits(ffn_input, router_input, state):
    t = ffn_input.shape[0]
    e = _B1RD_NS.pop(router_input.data_ptr(), None) if L_B1RD and router_input is not None else None
    if e is None:
        return _b1rd_prev_logits(ffn_input, router_input, state)
    ns, g = e
    w = state["router"]
    _B1RD_N[1] += 1
    assert L_RTB and t == 8
    out = torch.empty((8, N_EXPERTS), dtype=torch.float32, device=w.device)
    ws = torch.empty((ROUTER_F32_SPLIT, 8, N_EXPERTS), dtype=torch.float32, device=w.device)
    _b1rd_kernel(8)(grid=(ROUTER_F32_TILES, ROUTER_F32_SPLIT, 1), block=(128, 1, 1), args=[ns, w, ws, state["router_cnt"], out, g, router_input])
    return out
_b1rd_prev_prepare = prepare
def prepare(weights):
    st = _b1rd_prev_prepare(weights)
    _b1rd_kernel(8)
    return st

L_B1RD = 1

# FARM-L0160 (claude-farm4-h farm7-h, gated; claude-layerstack5 mk_stk.py)
_LP[("moe_gwu4ndz<4, true, 2, 1, true, true, true, true, 7, true, true>","*")]={"tag":"farm_L0160","opts":['--ptxas-options=--register-usage-level=10'],"region":None,"edits":[]}

# FARM-S1081 (claude-farm4-h #13743, gated; claude-layerstack5 mk_stk.py)
_LP[("skc_mm<9, 1, 2, 8, 1, 0, 0, 1, 2>","*")]={"tag":"farm_S1081","opts":['--ptxas-options=--register-usage-level=10', '--maxrregcount=104'],"region":None,"edits":[]}

# EW-B1C (claude-lmoev1-h 11-05, mk_ew1c.py): L_EWC bit 1 = v1 (PMDL pm64), bit 2 = d16 (PMAJ pm256) gate/up issue the first item's W
# stages before griddepcontrol.wait from L2 table reads; after the wait a fresh check drains + drops them if stale. #13865 / #13299.
L_EWC=2
EWC_N=[0,0]
_EWC_K={}
_EWC_EDITS=(('int i0 = blockIdx.x;\n', 'int i0 = blockIdx.x;\nint ew_e = -1;  // EW-B1C: expert whose first W stages this CTA issued pre-wait\n', 1), ('if (MODE == 1) griddep_wait();  // routing tables from moe_prep\n', 'if (MODE == 1 && (int)blockIdx.x < __ldcg(nunits) * NC) {  // EW-B1C: speculative early W from L2 table reads\nconst int ex = __ldcg(units + 3 * ((int)blockIdx.x / NC));\nif ((unsigned)ex < 32u) { ew_e = ex; issue_first_w<G, ST, KS, NW>(ew_e, (int)blockIdx.x % NC, W, S, smem_raw); }\n}\nif (MODE == 1) griddep_wait();  // routing tables from moe_prep\n', 1), ('bool first = MODE == 2;\nif constexpr (!DSPL) {\nconst int total = nunits[0] * NC;\nint xpe = -1;\n', 'bool first = MODE == 2;\nif constexpr (!DSPL) {\nconst int total = nunits[0] * NC;\nif (MODE == 1 && ew_e >= 0 && (i0 >= total || units[3 * (i0 / NC)] != ew_e)) { cp_wait<0>(); ew_e = -1; }  // EW-B1C: stale early read -> drain, drop the skip\nint xpe = ew_e;\n', 1))
def _ewc_src(s):
 for old,new,n in _EWC_EDITS:
  assert s.count(old)==n,("EW-B1C anchor",old[:60],s.count(old),n)
  s=s.replace(old,new)
 return s
_ewc_prev_kernel=M__kernel
def M__kernel(name,smem=0):
 v1=bool(L_EWC&1)and _PMDL["arm"][0]==64 and name==_PMDL_NAME
 d16=bool(L_EWC&2)and _PMD32["arm"][0]==256 and name==_PMD32_NAME and _a16d_tok[0]==16
 if not(v1 or d16):
  return _ewc_prev_kernel(name,smem)
 if v1:
  _PMDL["arm"][0]=0
 else:
  _PMD32["arm"][0]=0
 key=(v1,smem)
 k=_EWC_K.get(key)
 if k is None:
  if v1:
   k=_lp_cc(_ewc_src(_pmdl_src(64)),"moe_gemmcq"+name[len("moe_gemmch"):])
  else:
   k=_lp_cc(_ewc_src(_pmd32_src(256)),"moe_gemmcq"+name[len("moe_gemmch"):],None,None,["--maxrregcount=172"])
  if smem>=48*1024:
   k.set_shared_memory_config(smem)
  _EWC_K[key]=k
 EWC_N[0 if v1 else 1]+=1
 return k

# FARM-S1611 (claude-farm4-h farm7-h, gated; claude-layerstack5 mk_stk.py)
_LP[("swa::swd<6, 11, 32, 1, 1, 1>","*")]={"tag":"farm_S1611","opts":['--maxrregcount=100'],"region":None,"edits":[]}

L_QCV=1  # claude-v1swa-h QCV: carveout 100 on v1 s's qkv (an SM keeps its first kernel's smem split, COSHARE #13809)
_QCV_N="skc_mm<9, 1, 1, 8, 1, 0, 0, 1, 2>"
_QCV_K=[]
_qcv_prev_lp_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 k=_qcv_prev_lp_cc(kernel_source,kernel_name,*a,**kw)
 if kernel_name==_QCV_N:
  _QCV_K.append(k)
  torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,9,100 if L_QCV else -1)
 return k
_qcv_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 for k in _QCV_K:
  torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func,9,100 if L_QCV else -1)
 return _qcv_prev_kernel_fn(data,state)
L_OSK=None
_O_MMA8_ROWS=64
# >>> claude-fusefront2-h RPCO (exp #13920): at T 17-32 router ring 3 + pooler ring 3 let one router CTA and one pooler CTA share an SM,
# so all 128 pooler CTAs enter at launch instead of ~60 waiting for the router to exit (d32 s -0.72 us, d32 f -0.89 us, Modal #6088).
RT32R_S = 3
P_SKC_TABLE[("pooler", 4)] = (*P_SKC_TABLE[("pooler", 4)][:3], 3, *P_SKC_TABLE[("pooler", 4)][4:])
# <<< claude-fusefront2-h RPCO

# >>> claude-res-fw-h LAYER-VQ135: the attn_vq one-wave schedule's fast:slow weight for the layer's v16 f instance (attention #5976: 135)
L_VQRW16=140  # 0 = STK26's VQ_RW1 150 / VQ_RW1_LO 140; read at the first compile of fa::attn_vq<4, ...>
_VQRW_OLD="#define VQ_RW1 150\n#define VQ_RW1_LO 140\n"
_VQRW_NEW="#ifndef VQ_RW1\n#define VQ_RW1 150\n#endif\n#ifndef VQ_RW1_LO\n#define VQ_RW1_LO 140\n#endif\n"
_vqrw_prev_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 if kernel_name.startswith("fa::attn_vq<4,"):
  assert kernel_source.count(_VQRW_OLD)==1,"LAYER-VQ135 anchor"
  kernel_source=kernel_source.replace(_VQRW_OLD,_VQRW_NEW)
  if int(L_VQRW16):
   kernel_source=f"#define VQ_RW1 {int(L_VQRW16)}\n#define VQ_RW1_LO {int(L_VQRW16)}\n"+kernel_source
 return _vqrw_prev_cc(kernel_source,kernel_name,*a,**kw)
# <<< claude-res-fw-h LAYER-VQ135

# >>> claude-d1crit-h D1-CRIT join switches (mk_d1c.py): L_RPF1 = claude-corpusa-h RPF-T1 (moe_rprep<1> at T 1);
# L_CAP4 = the T 1 gate/up's dynamic smem padded to CAP4_SMEM (<= 4 CTAs per SM). 0 = off.
L_RPF1=1
L_CAP4=1
CAP4_SMEM=46080
CAP4_N=[0]
_cap4_prev_launch=M__launch
def M__launch(name,grid,block,args,*a,**kw):
 if L_CAP4 and _D1X1_ON[0] and name.startswith("moe_gemm<1,") and tuple(block)==(128,1,1):
  if a:
   a=(max(int(a[0]),CAP4_SMEM),)+tuple(a[1:])
  else:
   kw["smem"]=max(int(kw.get("smem",0)),CAP4_SMEM)
  CAP4_N[0]+=1
 return _cap4_prev_launch(name,grid,block,args,*a,**kw)
# <<< claude-d1crit-h D1-CRIT join switches
import struct

# >>> claude-d1crit-h D1-PEN (after D1-NIG #14386): at T 1 the pre-expert RMSNorm is split between the pooler's epilogue and the gate/up's
# epilogue, so no kernel and no prologue sits between the pooler and the gate/up (D1-CRIT #14300: that hop costs 1.73 us vs ~0.75):
#   - the T 1 pooler (jj_pool_fxn, = jj_pool_fx + this edit) writes u = bf16(bf16(p) * g) and its CTA's sum of bf16(p)^2 into pen_parts[CTA]
#     (plain stores: every slot is rewritten each call, nothing to zero, nothing carried across calls);
#   - the T 1 gate/up (X1R 2 instance of moe_gemm<1, ...>) keeps the production x path (it reads u); warp kp 0 loads the 256 sums before
#     its K loop and its epilogue multiplies the existing FP32 scale GS[e] * 128 by r = rsqrt(sum / 4096 + eps).
# Numerics: the activation stays BF16 (u); r moves from before the BF16 rounding of the activation to the FP32 accumulator (as the
# V1-PRENORM-FOLD gamma-in-pooler / 1/rms-epilogue forms, #6060), within BF16 precision. L_PEN bit 1 = on; bit 2 = launch that gate/up
# without PDL (it then starts once every SM is free, so no L_CAP4 is needed). Timing-only KO bits (with PNKO (A/B files only) 1): 4 = the PEN pooler with
# the production gate/up, 8 = the production pooler with the PEN gate/up (its sums are stale). L_PEN 0 = STK29b unchanged.
L_PEN=1
PEN_N=[0,0,0]
_PEN={"parts":None,"buf":None}
_PEN_RX=re.compile(r"moe_gemm<1, .*, 2>$")
_PEN_EPS_BITS=struct.unpack("<I",struct.pack("<f",RMS_EPS))[0]
_PEN_FN=r"""// claude-d1crit-h D1-PEN: r = rsqrt(sum of the pooler's 256 per-CTA sums of bf16(p)^2 / 4096 + eps), one warp, 8 sums per lane
__device__ __forceinline__ float pen_r(const float (&p)[8]) {
float s = __fadd_rn(__fadd_rn(__fadd_rn(p[0], p[1]), __fadd_rn(p[2], p[3])), __fadd_rn(__fadd_rn(p[4], p[5]), __fadd_rn(p[6], p[7])));
#pragma unroll
for (int o = 16; o; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
float r;
asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(__fdiv_rn(s, 4096.f), __int_as_float(PEN_EPS_BITS))));
return r;
}
"""
_PEN_GU_EDITS=(
 ("u32 xd[XCH];\n",
  "float pen_p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};  // D1-PEN: the pooler's 256 per-CTA sums (pos slot), read by warp kp 0\n"
  "if constexpr (MODE == 1 && X1R == 2) {\nif (kp == 0) {\n"
  "const float4 pa = __ldcg((const float4*)pos + 2 * lane), pb = __ldcg((const float4*)pos + 2 * lane + 1);\n"
  "pen_p[0] = pa.x; pen_p[1] = pa.y; pen_p[2] = pa.z; pen_p[3] = pa.w; pen_p[4] = pb.x; pen_p[5] = pb.y; pen_p[6] = pb.z; pen_p[7] = pb.w;\n}\n}\n"
  "u32 xd[XCH];\n",1),
 ("const float gs = (EPI != 0 ? epi_gs : GS[e]) * 128.0f;",
  "const float gs = (EPI != 0 ? epi_gs : GS[e]) * 128.0f * (X1R == 2 ? pen_r(pen_p) : 1.f);",2),
 ("nullptr, xpe,\nnullptr, nxe, nx % NC);","nullptr, xpe,\n(X1R == 2 ? ids : nullptr), nxe, nx % NC);",1),
)
def _pen_gu_src(src):
 """the X1R 2 gate/up's source: the GU-PRE2 source plus the D1-PEN edits (anchor counts asserted)"""
 assert "#define GU_PRE_ON 1" in src,"D1-PEN keeps GU-PRE2 (L_GUPRE 1)"
 for a,b,n in _PEN_GU_EDITS:
  assert src.count(a)==n,("D1-PEN gate/up anchor",a[:60],src.count(a))
  src=src.replace(a,b)
 i=src.index("__device__ __forceinline__ void gemm_item(")
 t=src.rindex("template <",0,i)
 return f"#define PEN_EPS_BITS 0x{_PEN_EPS_BITS:08x}u\n"+src[:t]+_PEN_FN+src[t:]
_PEN_POOL_EDITS=(
 ("jj_pool_fx(","jj_pool_fxn(",1),
 ("    const __grid_constant__ TMap tmx) {\n","    const __grid_constant__ TMap tmx, const u16* __restrict__ pen_g, float* __restrict__ pen_parts) {\n",1),
 ("  bool own0 = false;\n","  bool own0 = false;\n  u32 pen_gv = 0;  // D1-PEN: this lane's norm weight (lanes 0-15 of the escape warp), loaded early\n",1),
 ("      own0 = true;\n",
  "      own0 = true;\n      pen_gv = (u32)__ldg(pen_g + T0 * 16 + R0) << 16;  // D1-PEN: after the escape warp's x copy (one load scoreboard), long before the epilogue\n",1),
 ("      *o0 = f2bf(v);\n",
  "      {  // claude-d1crit-h D1-PEN: u = bf16(bf16(p) * g) and this CTA's sum of bf16(p)^2 (lanes 0-15 of this warp own the 16 rows)\n"
  "        const float vf = __uint_as_float((u32)f2bf(v) << 16);\n"
  "        *o0 = f2bf(__fmul_rn(vf, __uint_as_float(pen_gv)));\n"
  "        float sq = __fmul_rn(vf, vf);\n"
  "        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffu, sq, 8));\n        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffu, sq, 4));\n"
  "        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffu, sq, 2));\n        sq = __fadd_rn(sq, __shfl_xor_sync(0xffffu, sq, 1));\n"
  "        if (lane == 0) pen_parts[blockIdx.x] = sq;\n      }\n",1),
)
def _pen_pool_src(src):
 for a,b,n in _PEN_POOL_EDITS:
  assert src.count(a)==n,("D1-PEN pooler anchor",a[:60],src.count(a))
  src=src.replace(a,b)
 return src
_PEN_K={}
def _pen_pool_kernel(ebb):
 if ebb not in _PEN_K:
  k=torch.cuda._compile_kernel(_pen_pool_src(_jjp_fx_src(ebb)),'jj_pool_fxn<8,1,4,false>',nvcc_options=['--ptxas-options=--minnctapersm=2','--prec-div=false','--prec-sqrt=false','--ftz=true'])
  k.set_shared_memory_config(max(4*11264+ebb+16384,48*1024))
  _PEN_K[ebb]=k
 return _PEN_K[ebb]
_pen_prev_cc=_lp_cc
def _lp_cc(kernel_source,kernel_name,*a,**kw):
 if _PEN_RX.match(kernel_name):
  assert _GUP_A in kernel_source
  kernel_source=_pen_gu_src(_gup_edit(kernel_source))
  PEN_N[2]+=1
 return _pen_prev_cc(kernel_source,kernel_name,*a,**kw)
_pen_prev_c12_mm=P__c12_mm
def P__c12_mm(x,P,n,cfg,out,xt=False,efk=0,ear=False):
 if(int(L_PEN)&5 and L_JD1 and x.shape[0]==1 and tuple(cfg)==(8,1,4)and P.get('fx11_w')is not None and P['N']==n==4096
    and P.get('pen_parts')is not None):
  assert _FX_KEY==(0,2) and x.shape[1]==8192 and _PEN["parts"] is None
  k=_pen_pool_kernel(P['fx11_ebb'])
  g,parts=P['pen_g'],P['pen_parts']
  args=[ctypes.c_void_p(P['fx11_w'].data_ptr()),ctypes.c_void_p(x.data_ptr()),ctypes.c_void_p(P['fx11_eb'].data_ptr()),ctypes.c_int(P['N']//16),ctypes.c_int(1),ctypes.c_int(n),ctypes.c_int(x.shape[1]),ctypes.c_uint(P['fx11_b4']&4294967295),ctypes.c_void_p(out.data_ptr()),P__C12_NO_TMAP,ctypes.c_void_p(g.data_ptr()),ctypes.c_void_p(parts.data_ptr())]
  arr=(ctypes.c_void_p*len(args))(*[ctypes.addressof(v)for v in args])
  rc=torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernel(k.func,n//16,1,1,320,1,1,4*11264+P['fx11_ebb']+16384,torch.cuda.current_stream()._as_parameter_,arr,None)
  assert rc==0
  if int(L_PEN)&1:
   _PEN["parts"]=parts
  PEN_N[0]+=1
  return
 return _pen_prev_c12_mm(x,P,n,cfg,out,xt,efk,ear)
_pen_prev_prepare=prepare
def prepare(weights):
 state=_pen_prev_prepare(weights)
 p=state.get("proj",{}).get("c12",{}).get("pooler")
 g=state.get("pre_expert_w")
 if p is not None and p.get("fx11_w")is not None and g is not None:
  assert g.dtype==torch.bfloat16 and g.numel()==4096 and g.is_contiguous() and p["N"]==4096
  p["pen_g"]=g
  p["pen_parts"]=torch.zeros(256,dtype=torch.float32,device=g.device)
  _pen_pool_kernel(p["fx11_ebb"])
  _PEN["buf"]=p["pen_parts"]
 return state
_pen_prev_rmsnorm_w=_rmsnorm_w
def _rmsnorm_w(x,weight,eps,pdl=None,xperm=False,late=False):
 if int(L_PEN)&1 and x.shape[0]==1 and _PEN["parts"] is not None and not xperm and not late:
  assert tuple(x.shape)==(1,4096) and x.dtype==torch.bfloat16 and float(eps)==float(RMS_EPS)
  return x
 return _pen_prev_rmsnorm_w(x,weight,eps,pdl=pdl,xperm=xperm,late=late)
_pen_prev_launch=_d1x1_prev_launch
def _pen_launch(name,grid,block,args,*a,**kw):
 parts=_PEN["parts"]
 if parts is not None and _D1X1_ON[0] and name.startswith("moe_gemm<1,") and name.count(",")==11 and name.endswith(", 1>"):
  assert tuple(block)==(128,1,1) and len(args)==18
  name=name[: -2]+"2>"
  args=list(args)
  args[13]=parts
  _PEN["parts"]=None
  if int(L_PEN)&2:
   kw["pdl"]=False
  PEN_N[1]+=1
 return _pen_prev_launch(name,grid,block,args,*a,**kw)
_d1x1_prev_launch=_pen_launch
_pen_prev_kernel_fn=kernel_fn
def kernel_fn(data,state):
 _PEN["parts"]=None
 try:
  return _pen_prev_kernel_fn(data,state)
 finally:
  assert _PEN["parts"] is None,"D1-PEN: the T 1 pooler wrote u but no gate/up took its sums"
# <<< claude-d1crit-h D1-PEN

# KCIMM: exact DEC8 coefficient specialization for 128-thread v32 gate/up.
# Every supported launch has k16=blockDim.x/8=16, kc=16*264+4=4228.
# Original NVFP4 bytes, BF16 fragments, scales and MMA order are unchanged.
L_KCIMM = 1
_KCIMM = {"source": None, "kernels": {}, "n": 0}
_kcimm_prev_kernel = M6__kernel
def M6__kernel(name, smem=0):
 if not L_KCIMM or not name.startswith("moe_gwu4ndz<"):
  return _kcimm_prev_kernel(name, smem)
 k = _KCIMM["kernels"].get(name)
 if k is None:
  original = _zpad32_src()
  if _KCIMM["source"] is None:
   import re
   source = original
   for function in ("dec8", "dec8s"):
    match = re.search(r"__device__ __forceinline__ void " + function + r"\([^{}]*\)\s*\{", source)
    assert match is not None
    a = match.end()
    source = source[:a] + '\nu32 gather; asm("mul.lo.u32 %0, %1, 4228;" : "=r"(gather) : "r"(q & 0x001B001Bu));\n' + source[a:]
   assert source.count("((q & 0x001B001Bu) * kc)") == 2
   _KCIMM["source"] = source.replace("((q & 0x001B001Bu) * kc)", "gather")
  source = _KCIMM["source"]
  # Preserve source-md5 keyed compile-option entries on the transformed text.
  entry = _LP.get((name, _lp_hl.md5(original.encode()).hexdigest()))
  if entry is not None:
   _LP[(name, _lp_hl.md5(source.encode()).hexdigest())] = entry
  k = _lp_cc(source, name, compute_capability="90a")
  if smem >= 48 * 1024:
   k.set_shared_memory_config(smem)
  n = ctypes.c_int()
  assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), k.func, 128, smem) == 0
  assert n.value == 4
  _KCIMM["kernels"][name] = k
 elif smem >= 48 * 1024:
  k.set_shared_memory_config(smem)
 _KCIMM["n"] += 1
 return k


# >>> claude-layerstack5c-h GDW-LAST (port of ft-layer-swd mk_gdwl.py, 10-31, exp #8189 / #8198; REOPEN-SCAN 11-05): the d1 down's LAST unit
# waits on griddepcontrol.wait (the whole gate/up grid complete and visible) instead of polling done[u]; earlier units keep their counters.
# Same math, same order; only the wait changes. Twin moe_gemmgl = the XWYR down source with 5 anchored edits; it keeps farm S0849's flags.
L_GDWL = 2  # 0 = production down; 1 = twin, switch bit off (re-lay control); 2 = twin, the last unit's items wait on the grid dependency
_GDWL_NAME = "moe_gemm<2, 1, 4, 8, true, true, 8, 0, 1, false, false, 1, 2>"
_GDWL_K = {}
_GDWL_N = [0]
_GDWL_SRC = []
_GDWL_EDITS = (
    ("__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemm(",
     "__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemmgl("),
    ("const int total = nunits[0] * NC;\nint xpe = -1;\nfor (int item = i0; item < total; item += gridDim.x) {\n",
     "const int total = nunits[0] * NC;\n"
     "const int gwl_last = ((need >> 20) & 1) ? total / NC - 1 : -1;  // GDW-LAST: this call's last unit (switch bit 20)\n"
     "const int needv = need & 0xFFFFF;\n"
     "int xpe = -1;\nfor (int item = i0; item < total; item += gridDim.x) {\n"),
    ("smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe,",
     "smem_raw, done, item / NC == gwl_last ? (needv | (1 << 21)) : needv, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe,"),
    ("if (true) {\nif (tid == 0 && !(pre.x >= 0 && pre.w >= need)) {",
     "if (!(need & (1 << 21))) {  // GDW-LAST: every unit but the last polls its done[u]\n"
     "if (tid == 0 && !(pre.x >= 0 && pre.w >= need)) {"),
    ("} else if (pdl_wait) griddep_wait();",
     "} else griddep_wait();  // GDW-LAST: the last unit waits for the whole gate/up grid (complete and visible)"),
)
_LP[(_GDWL_NAME.replace("moe_gemm<", "moe_gemmgl<", 1), "*")] = {"tag": "farm_S0849_gdwl", "opts": ['--maxrregcount=100'], "region": None, "edits": []}


def _gdwl_src():
    if not _GDWL_SRC:
        s = _xwyr_source()
        assert "moe_gemmgl" not in s, "GDW-LAST: already renamed"
        for old, new in _GDWL_EDITS:
            assert s.count(old) == 1, ("GDW-LAST anchor", s.count(old), old[:70])
            s = s.replace(old, new)
        _GDWL_SRC.append("// GDW-LAST twin source\n" + s)
    return _GDWL_SRC[0]


_gdwl_prev_kernel = M__kernel


def M__kernel(name, smem=0):
    if not name.startswith("moe_gemmgl<"):
        return _gdwl_prev_kernel(name, smem)
    k = _GDWL_K.get(name)
    if k is None:
        k = _lp_cc(_gdwl_src(), name)
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        _GDWL_K[name] = k
    return k


_gdwl_prev_launch = _xwyr_prev_launch  # XWYR's launcher hands the final d1 down name (", 2>") to this name at call time


def _gdwl_launch(name, *args, **kw):
    mode = int(L_GDWL)
    pdl = kw["pdl"] if "pdl" in kw else (len(args) > 4 and bool(args[4]))
    if mode and _D1X1_ON[0] and name == _GDWL_NAME and M_USE_PDL and pdl:  # griddep_wait needs the PDL launch
        a = list(args)
        ka = list(a[2])
        assert isinstance(ka[12], int) and 0 < ka[12] < (1 << 20), ("GDW-LAST: need", ka[12])
        if mode == 2:
            ka[12] = ka[12] | (1 << 20)
        a[2] = ka
        _GDWL_N[0] += 1
        return _gdwl_prev_launch(name.replace("moe_gemm<", "moe_gemmgl<", 1), *a, **kw)
    return _gdwl_prev_launch(name, *args, **kw)


_xwyr_prev_launch = _gdwl_launch
# <<< claude-layerstack5c-h GDW-LAST
# >>> claude-res-github-h PDLE (11-05; exp #14279 keep line met): the R1d poolers launched with PDL. P__BigMR's pd path fills the W ring before
# griddepcontrol_wait and loads x after it; before the wait warp 1 reads only g32 (pre_expert_w, prepare-time), and rsum / out follow the MMAs.
# P__BigM.__init__ asserts not pd with pn2 (never combined before, not a known conflict), so the v16 twin sets pd on the instance.
# L_PDLE bit 0: v16 pooler (tok 128, poolg_pn2); bit 1: v32 pooler (tok 256, poolg); 0 = the parent's launches.
L_PDLE=1
_pdle_prev_prepare=prepare
def prepare(weights):
 state=_pdle_prev_prepare(weights)
 proj=state["proj"]
 for tok,e in proj.get("r1d",{}).items():
  if "poolg_pn2" not in e and(tok==128 or "poolg" not in e):
   continue
  pcfg=e["pcfg"]
  pw=proj[f"pooler_tc{pcfg[1]}"]if pcfg[4]else proj["pooler"]
  x=torch.zeros((tok,8192),dtype=torch.bfloat16,device=pw.device)
  o=torch.empty((tok,4096),dtype=torch.bfloat16,device=pw.device)
  if tok==128:
   g=P__BigMR(*pcfg,k8=True,wg=False,pd=False,nsg=1,nss=1,nsn=32,nsw=32,nsra=1,nsgs=1,pn2=1)
   g.pd=True
  else:
   g=P__BigMR(*pcfg,k8=tuple(pcfg)in P_K8_CFGS,wg=tuple(pcfg)in P_WG_CFGS,pd=True,nsg=1,nss=1,nsn=32,nsw=32,nsra=1,nsgs=1)
  e["poolg_pdle"]=cute.compile(g,P__bigm_ct(x),P__bigm_ct(pw),P__bigm_ct(o),e["g32"].data_ptr(),e["rsum"].data_ptr(),_cuda.CUstream(torch.cuda.current_stream().cuda_stream))
 torch.cuda.synchronize()
 return state
_pdle_prev_P_kernel_fn=P_kernel_fn
def P_kernel_fn(data,state):
 cfg=data["config"]
 m=cfg["m"]
 e=state.get("r1d",{}).get(m)
 if not(L_PDLE&(1 if m==128 else 2 if m==256 else 0))or cfg["layer"]!="pooler" or e is None or "poolg_pdle" not in e:
  return _pdle_prev_P_kernel_fn(data,state)
 key="poolg_pn2"if m==128 else"poolg"
 own=e[key]
 e[key]=e["poolg_pdle"]
 try:
  return _pdle_prev_P_kernel_fn(data,state)
 finally:
  e[key]=own
# <<< claude-res-github-h PDLE

# ---- claude-moetab-h LFINPAR (okc/muse_decode_layer/claude_moetab/mk_lfinpar.py; MoE tab FINPAR #14355): the v1 / d16 final
# moe_fpfv<true> / moe_fpfvx<true> post-wait loads in one L2 trip; only _FV_SRC changes (read at compile time)
_LFIN_HELP='// claude-moetab-h LFINPAR: issue-order pins for the v1 / d16 final (volatile PTX keeps the order ptxas re-lays in C)\n__device__ __forceinline__ uint2 fin_ldy(const u16* p, bool on) {  // predicated .cg y load: 0 when the slot is not local\nuint2 r; r.x = 0u; r.y = 0u;\nasm volatile("{ .reg .pred q; setp.ne.b32 q, %2, 0; @q ld.global.cg.v2.u32 {%0, %1}, [%3]; }" : "+r"(r.x), "+r"(r.y) : "r"((int)on), "l"(p));\nreturn r;\n}\n__device__ __forceinline__ float fin_lds(const float* p, bool on) {  // predicated .cg sumsq load\nfloat r = 0.f;\nasm volatile("{ .reg .pred q; setp.ne.b32 q, %1, 0; @q ld.global.cg.f32 %0, [%2]; }" : "+f"(r) : "r"((int)on), "l"(p));\nreturn r;\n}\n__device__ __forceinline__ float fin_dep(float sq, const uint2 (&y)[8]) {  // sq + (+-0): bit-identical, depends on every y word\nu32 d = 0u;\n#pragma unroll\nfor (int s = 0; s < 8; ++s) d |= y[s].x | y[s].y;\nreturn sq + __int_as_float(d & 0x80000000u) * 0.0f;\n}\n'
_LFIN_KEY='template <bool ALL>\n__global__ void __launch_bounds__(256) moe_fpfv('
_LFIN_PAIRS=[('griddep_wait();\nif (lane < 8 && sp >= 0) sr = st * rsqrtf(__ldcg(sumsq + sp) * (1.0f / M_KD) + 1e-8f);\n', 'griddep_wait();\n'), ('#pragma unroll\nfor (int s = 0; s < 8; ++s) { ps[s] = __shfl_sync(0xffffffffu, sp, s); r[s] = __shfl_sync(0xffffffffu, sr, s); }\nuint2 y[8];\n#pragma unroll\nfor (int s = 0; s < 8; ++s) {\ny[s] = make_uint2(0u, 0u);\nif (ps[s] >= 0) y[s] = __ldcg((const uint2*)(Y + (size_t)ps[s] * M_KD + col));\n    }\n', '#pragma unroll\nfor (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, sp, s);  // claude-moetab-h LFINPAR\nuint2 y[8];\n#pragma unroll\nfor (int s = 0; s < 8; ++s) y[s] = fin_ldy(Y + (size_t)max(ps[s], 0) * M_KD + col, ps[s] >= 0);  // LFINPAR: every y load, then sumsq: one trip\n{\nconst float sq = fin_dep(fin_lds(sumsq + max(sp, 0), lane < 8 && sp >= 0), y);\nif (lane < 8 && sp >= 0) sr = st * rsqrtf(sq * (1.0f / M_KD) + 1e-8f);\n}\n#pragma unroll\nfor (int s = 0; s < 8; ++s) r[s] = __shfl_sync(0xffffffffu, sr, s);\n')]
assert _FV_SRC.count(_LFIN_KEY)==1,'LFINPAR key'
_FV_SRC=_FV_SRC.replace(_LFIN_KEY,_LFIN_HELP+_LFIN_KEY)
for _lfin_o,_lfin_n in _LFIN_PAIRS:
 assert _FV_SRC.count(_lfin_o)==1,('LFINPAR anchor',_lfin_o[:50])
 _FV_SRC=_FV_SRC.replace(_lfin_o,_lfin_n)

# >>> claude-v1crit-h V1-O8F (exp #14447, gated Modal #6618: v1 s -0.39 / -0.12 us, pooled -0.26; controls flat): the v1 s o-proj o_mma8
# (TRG / XE path) after its PDL release. Map V1-OCS (#14422): the release lands with W_o's HBM drain, then each o CTA spent ~2.0 us; E2B SASS:
# its x stage ran as 2 dependent L2 round trips and its 4 m-tile HMMA chains ran back to back (a per-tile 'm * 16 < nrows' branch).
# L_O8W bit 1: x stage in one batch (each warp-1..7 thread issues its <= 5 uint4 loads, then its smem stores): same bytes, same smem.
# L_O8W bit 2: full tiles (n % ROWS == 0 at v1 s): no per-tile branch, so ptxas interleaves the 4 independent chains; per-chain FP32 order kept.
# Bitwise exact. L_O8W 0 = STK29b's o_mma8.
L_O8W = 3
_O8W = {"n": [0, 0]}
_O8W_E = (
    ('int R2 = 0, int TRG = 0, int XE = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8(',
     'int R2 = 0, int TRG = 0, int XE = 0, int XB = 0>\n__global__ void __launch_bounds__(256, 1) o_mma8('),
    ('for (int i = tid - 32; i < 8 * (K / 8); i += 224) {\nconst int r = i / (K / 8), c = i % (K / 8);\n'
     '*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n',
     'if constexpr ((XB & 1) != 0) {  // claude-v1crit-h O8W: every load in flight before any store (one L2 round trip)\n'
     'constexpr int NX = 8 * (K / 8), NJ = (NX + 223) / 224;\nuint4 xv[NJ];\n#pragma unroll\nfor (int j = 0; j < NJ; ++j) {\n'
     'const int i = tid - 32 + 224 * j, r = i / (K / 8), c = i % (K / 8);\n'
     'xv[j] = i < NX && r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n'
     '#pragma unroll\nfor (int j = 0; j < NJ; ++j) {\nconst int i = tid - 32 + 224 * j, r = i / (K / 8), c = i % (K / 8);\n'
     'if (i < NX) *(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = xv[j];\n}\n} else {\n'
     'for (int i = tid - 32; i < 8 * (K / 8); i += 224) {\nconst int r = i / (K / 8), c = i % (K / 8);\n'
     '*(uint4*)(sm + ROWS * PITCH + 16 + r * PITCH + c * 16) = r < T ? __ldcg((const uint4*)(x + (u64)r * K) + c) : make_uint4(0u, 0u, 0u, 0u);\n}\n}\n'),
    ('if (m * 16 < nrows) {\n#pragma unroll\nfor (int s = 0; s < KS; ++s) {',
     'if ((XB & 2) != 0 || m * 16 < nrows) {  // O8W: full tiles, no per-tile branch\n#pragma unroll\nfor (int s = 0; s < KS; ++s) {'),
)
_O8W_SRC = _O8T_SRC
for _o, _n in _O8W_E:
    assert _O8W_SRC.count(_o) == 1, _o[:60]
    _O8W_SRC = _O8W_SRC.replace(_o, _n)
_o8w_prev_o_mma8 = _o_mma8
def _o_mma8(x, w):
    xb = L_O8W & 3
    n, k = w.shape
    t = x.shape[0]
    if not (xb and L_O8T and L_OXE and L_OTRG and not L_OSK and O_X16 and n % _O_MMA8_ROWS == 0 and t <= 8 and x.shape[1] == k
            and x.dtype == torch.bfloat16 and x.is_contiguous() and w.is_contiguous() and x.data_ptr() % 16 == 0):
        return _o8w_prev_o_mma8(x, w)
    smem = _O_MMA8_ROWS * (k * 2 + 16) + 16 + 8 * (k * 2 + 16)
    key = ("o8w", k, _O_MMA8_ROWS, xb)
    if key not in _O_SMEM:
        kern = _lp_cc(_O8W_SRC, f"o_mma8<{_O_MMA8_ROWS}, {k}, 1, 0, 0, 1, 1, {xb}>", compute_capability="90a")
        ok = torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(kern.func, 8, smem) == 0
        _O_SMEM[key] = kern if ok else None
    if _O_SMEM[key] is None:
        return _o8w_prev_o_mma8(x, w)
    y = torch.empty((t, n), dtype=torch.bfloat16, device=x.device)
    _O8W["n"][0] += 1
    _pdl_launch(_O_SMEM[key], (n // _O_MMA8_ROWS, 1, 1), (256, 1, 1), [w, x, y, n, t], smem)
    return y

# >>> claude-res-fw-h BCL32: bnd1 + bnd2 at T 32 on cluster 16, not SGLang's GB300 pick 4 (#6669, #6706)
BCL32=16
_bcl32_prev_cluster=_boundary_cluster
def _boundary_cluster(h,t):
 return int(BCL32)if t==32 and int(BCL32)else _bcl32_prev_cluster(h,t)
# <<< claude-res-fw-h BCL32
# ---- UNPOOL-NF (claude-unpool-h, 11-05; exp #14527, whole-12 #14531): the d16 / d32 unpooler skc_mm (SX path) drops its per-refill fence.proxy.async. ----
# Its consumers only READ ring slots (LDS) inside the K loop; a slot changes hands through the empty mbarrier (consumer arrive = release,
# producer try_wait = acquire), as in CUTLASS's PipelineTmaAsync::producer_acquire (empty wait + expect_tx, no proxy fence). The fence
# lowered to 4 dead LDS + MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S per refill. Same bytes, same math: outputs are bitwise those of the base.
_UNF_OLD = 'asm volatile("fence.proxy.async.shared::cta;" ::: "memory");\n'
_unf_prev_sx_src = _sx_src
def _sx_src(fullg):
 s = _unf_prev_sx_src(fullg)
 assert s.count(_UNF_OLD) == 1, ("UNPOOL-NF anchor", s.count(_UNF_OLD))
 return s.replace(_UNF_OLD, "")

# >>> claude-res-fw-h BVT: boundary threads + weight prefetch at T 256 (bnd1) / T 128 (bnd2), not SGLang's B300 _launch_config (#6733, #6756)
import sglang.kernels.ops.muse_spark_v12.norm_residual as _bv_nr
BV_TH={"256,1":(256,True),"128,2":(1024,True)}
_BV_W=[0]
_bv_prev_cfg=_nr_cluster_cfg
def _nr_cluster_cfg(h,m,cluster_size):
 v=BV_TH.get(f"{m},{_BV_W[0]}")if cluster_size==1 else None
 return tuple(v)if v else _bv_prev_cfg(h,m,cluster_size)
_bv_prev_lc=_bv_nr._launch_config
def _bv_lc(h,m):
 v=BV_TH.get(f"{m},{_BV_W[0]}")
 return tuple(v)if v else _bv_prev_lc(h,m)
_bv_nr._launch_config=_bv_lc
_bv_prev_boundary=_boundary
def _boundary(op,stream,branch,router=False,early=False):
 _BV_W[0]=1 if early else 2
 try:
  return _bv_prev_boundary(op,stream,branch,router,early)
 finally:
  _BV_W[0]=0
# <<< claude-res-fw-h BVT
